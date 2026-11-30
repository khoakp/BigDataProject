"""EXP-03 CPU cost breakdown using the frozen EXP-01 graph APIs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import random
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import psutil

from src.benchmarking.common import RssSampler
from src.benchmarking.exp01 import TABLES, case_inputs, export_incremental, prepare_history
from src.graph.full_builder import file_sha256, rebuild
from src.graph.incremental import IncrementalGraph
from src.ingest.canonical import validate_events


ROOT = Path(__file__).resolve().parents[2]
GRID = tuple((h, d) for h in (100_000, 500_000, 1_000_000, 2_000_000,
                              3_000_000, 5_000_000) for d in (1_000, 10_000))
FIELDS = ("run_id", "history_events", "delta_events", "phase", "repetition", "method",
          "status", "failure_reason", "order_index", "processing_s", "export_s",
          "other_s", "boundary_wall_s", "cpu_s", "connection_setup_s",
          "connection_teardown_s", "input_hash_s", "copy_s", "prebuild_wall_s",
          "peak_rss_bytes", "os_read_bytes", "os_write_bytes", "app_bytes_read",
          "export_bytes_written", "db_growth_bytes", "events_processed",
          "positive_events", "inserted_edges", "total_edges", "users", "movies",
          "input_sha256", "history_sha256", "delta_sha256", "registry_sha256",
          "edges_sha256", "degrees_sha256", "correctness_pass", "receipt_path")


def _json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _bytes(output: Path) -> int:
    return sum((output / f"{name}.parquet").stat().st_size for name in TABLES) + (
        output / "manifest.json").stat().st_size


def measure(method: str, combined: Path, delta: Path, prebuilt: Path,
            output: Path, history: int) -> dict:
    """One clean process; prepared inputs and DB copy are outside the boundary."""
    if method not in ("full", "incremental") or output.exists():
        raise ValueError("Invalid method or nonfresh output")
    output.mkdir(parents=True)
    db = output / "working.duckdb"
    spill = output / "spill"
    spill.mkdir()
    copied = 0.0
    before_db = 0
    if method == "incremental":
        start = time.perf_counter()
        shutil.copy2(prebuilt, db)
        copied = time.perf_counter() - start
        before_db = db.stat().st_size
    process = psutil.Process()
    before_io = process.io_counters()
    phases: dict[str, float] = {}
    with RssSampler() as sampler:
        cpu_start, wall_start = time.process_time(), time.perf_counter()
        if method == "full":
            graph = rebuild(combined, output, validate=False, timings=phases,
                            duckdb_config={"memory_limit": "1GB", "temp_directory": str(spill)})
            result = {"events_processed": graph["events"],
                      "positive_events": graph["positive_events"],
                      "inserted_edges": None, "total_edges": graph["edges"],
                      "users": graph["users"], "movies": graph["movies"]}
        else:
            start = time.perf_counter()
            graph = IncrementalGraph(db)
            graph.con.execute("SET memory_limit='1GB'")
            graph.con.execute("SET temp_directory=?", [str(spill)])
            phases["connection_setup_s"] = time.perf_counter() - start
            try:
                start = time.perf_counter()
                applied = graph.apply_batch(1, delta)
                phases["processing_s"] = time.perf_counter() - start
                start = time.perf_counter()
                export_incremental(graph, output)
                phases["export_s"] = time.perf_counter() - start
            finally:
                start = time.perf_counter()
                graph.close()
                phases["connection_teardown_s"] = time.perf_counter() - start
            result = {"events_processed": applied["events_processed"],
                      "positive_events": applied["positive_events"],
                      "inserted_edges": applied["inserted_edges"]}
        wall = time.perf_counter() - wall_start
        cpu = time.process_time() - cpu_start
    after_io = process.io_counters()
    other = wall - phases["processing_s"] - phases["export_s"]
    if min(wall, other, phases["processing_s"], phases["export_s"]) < 0:
        raise AssertionError("Overlapping or negative phase timer")
    return {**result, "processing_s": phases["processing_s"],
            "export_s": phases["export_s"], "other_s": other,
            "boundary_wall_s": wall, "cpu_s": cpu,
            "connection_setup_s": phases.get("connection_setup_s", 0.0),
            "connection_teardown_s": phases.get("connection_teardown_s", 0.0),
            "input_hash_s": phases.get("input_hash_s", 0.0), "copy_s": copied,
            "peak_rss_bytes": sampler.peak, "os_read_bytes": after_io.read_bytes-before_io.read_bytes,
            "os_write_bytes": after_io.write_bytes-before_io.write_bytes,
            "app_bytes_read": (combined if method == "full" else delta).stat().st_size,
            "export_bytes_written": _bytes(output),
            "db_growth_bytes": db.stat().st_size-before_db if method == "incremental" else 0,
            "input_sha256": file_sha256(combined if method == "full" else delta),
            "status": "PASS"}


def worker(args: argparse.Namespace) -> int:
    try:
        result = measure(args.method, args.combined, args.delta, args.prebuilt,
                         args.output, args.history)
    except Exception as exc:
        result = {"status": "ERROR", "failure_reason": f"{type(exc).__name__}: {exc}"}
    _json(args.result, result)
    return 0 if result["status"] == "PASS" else 1


def equivalent(full: Path, incremental: Path) -> dict:
    """Byte equality is exact; SQL EXCEPT ALL handles different Parquet encodings."""
    checks = {}
    with duckdb.connect() as con:
        con.execute("SET threads=1")
        con.execute("SET memory_limit='1GB'")
        for name in TABLES:
            left, right = full / f"{name}.parquet", incremental / f"{name}.parquet"
            same_bytes = file_sha256(left) == file_sha256(right)
            if same_bytes:
                checks[name] = {"equal": True, "mode": "byte-identical"}
            else:
                sql = "SELECT count(*) FROM (SELECT * FROM read_parquet(?) EXCEPT ALL SELECT * FROM read_parquet(?))"
                a = con.execute(sql, [str(left), str(right)]).fetchone()[0]
                b = con.execute(sql, [str(right), str(left)]).fetchone()[0]
                checks[name] = {"equal": a == b == 0, "mode": "EXCEPT ALL", "left_only": a,
                                "right_only": b}
    checks["pass"] = all(checks[name]["equal"] for name in TABLES)
    return checks


def _discard_scratch(path: Path, scratch: Path) -> None:
    root, target = scratch.resolve(), path.resolve()
    if target.parent != root or path.is_symlink():
        raise ValueError("Unsafe scratch cleanup target")
    shutil.rmtree(target)


def core(source: Path, output: Path, grid=GRID) -> dict:
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("EXP-03 output must be fresh")
    output.mkdir(parents=True, exist_ok=True)
    source = source.resolve()
    count = validate_events(source)
    if count < max(h+d for h,d in grid):
        raise ValueError("Canonical source shorter than frozen grid")
    config = {"grid": grid, "seed": 7, "warmups": 1, "measured_pairs_per_case": 5,
              "threads": 1, "memory_limit": "1GB", "rss_interval_ms": 5,
              "temp_directory": "isolated output/spill per method",
              "cache_policy": "warm-cache-uncontrolled", "source": str(source),
              "source_sha256": file_sha256(source)}
    meta = {"schema": "exp03-core-v1", "status": "RUNNING", "config": config,
            "config_sha256": hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
            "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "code_sha256": file_sha256(Path(__file__)),
            "full_builder_sha256": file_sha256(ROOT / "src/graph/full_builder.py"),
            "exp01_export_sha256": file_sha256(ROOT / "src/benchmarking/exp01.py"),
            "environment": {"os": platform.platform(), "cpu": platform.processor(),
                            "python": platform.python_version(), "duckdb": duckdb.__version__,
                            "ram_bytes": psutil.virtual_memory().total,
                            "disk_free_bytes": shutil.disk_usage(output).free}}
    _json(output / "manifest.json", meta)
    scratch = ROOT / "data/processed/exp03/core_scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    raw = output / "core-raw.csv"
    rng = random.Random(7)
    histories = {}
    with raw.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for history, delta in grid:
            if history not in histories:
                histories[history] = prepare_history(source, scratch / f"h{history}", history)
            case = scratch / f"h{history}_d{delta}"
            combined, batch = case_inputs(source, case, history, delta)
            validate_events(combined)
            validate_events(batch, start_id=history)
            case_meta = {"history_events": history, "delta_events": delta,
                         "combined_sha256": file_sha256(combined),
                         "delta_sha256": file_sha256(batch),
                         "history_sha256": histories[history]["history_sha256"],
                         "prebuild_wall_s": histories[history]["prebuild_wall_s"],
                         "prebuild_db_bytes": histories[history]["prebuild_db_bytes"]}
            _json(output / "cases" / f"h{history}_d{delta}.json", case_meta)
            for phase, repetition in [("warmup", 0), *[("measured", i) for i in range(1, 6)]]:
                order = ["full", "incremental"]
                rng.shuffle(order)
                pair = {}
                paths = {}
                pending_rows = []
                for index, method in enumerate(order):
                    name = f"h{history}_d{delta}_{phase}_{repetition}_{method}"
                    target = scratch / name
                    receipt = output / "attempts" / f"{name}.json"
                    command = [sys.executable, "-m", "src.benchmarking.exp03", "worker",
                               "--method", method, "--history", str(history),
                               "--combined", str(combined), "--delta", str(batch),
                               "--prebuilt", str(histories[history]["db_path"]),
                               "--output", str(target), "--result", str(receipt)]
                    completed = subprocess.run(command, cwd=ROOT, check=False)
                    result = json.loads(receipt.read_text(encoding="utf-8")) if receipt.exists() else {
                        "status": "ERROR", "failure_reason": "Worker exited without receipt"}
                    if completed.returncode and result["status"] == "PASS":
                        result = {**result, "status": "ERROR", "failure_reason": "Nonzero worker exit"}
                    pair[method] = result
                    paths[method] = target
                    row = {k: result.get(k, "") for k in FIELDS}
                    row.update(run_id=output.name, history_events=history, delta_events=delta,
                               phase=phase, repetition=repetition, method=method, order_index=index,
                               prebuild_wall_s=histories[history]["prebuild_wall_s"],
                               history_sha256=histories[history]["history_sha256"],
                               delta_sha256=case_meta["delta_sha256"], receipt_path=str(receipt))
                    pending_rows.append(row)
                check = equivalent(paths["full"], paths["incremental"]) if all(
                    item["status"] == "PASS" for item in pair.values()) else {"pass": False,
                                                                            "reason": "Method failure"}
                pair_id = f"h{history}_d{delta}_{phase}_{repetition}"
                _json(output / "pairs" / f"{pair_id}.json", {"case": case_meta, "order": order,
                                                              "correctness": check})
                for row in pending_rows:
                    row["correctness_pass"] = check["pass"]
                    if row["status"] == "PASS" and not check["pass"]:
                        row["status"] = "CORRECTNESS_FAIL"
                    writer.writerow(row)
                stream.flush()
                if check["pass"]:
                    for method in order:
                        _discard_scratch(paths[method], scratch)
                print(json.dumps({"pair": pair_id, "pass": check["pass"],
                                  "wall_s": {m: pair[m].get("boundary_wall_s") for m in order}}), flush=True)
    meta["status"] = "COMPLETE" if len(list((output / "pairs").glob("*.json"))) == len(grid) * 6 and all(
        json.loads(path.read_text(encoding="utf-8"))["correctness"]["pass"] for path in
        (output / "pairs").glob("*.json")) else "PARTIAL"
    meta["completed_utc"] = datetime.now(timezone.utc).isoformat()
    _json(output / "manifest.json", meta)
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    w = sub.add_parser("worker")
    w.add_argument("--method", choices=("full", "incremental"), required=True)
    w.add_argument("--history", type=int, required=True)
    for name in ("combined", "delta", "prebuilt", "output", "result"):
        w.add_argument("--" + name, type=Path, required=True)
    c = sub.add_parser("core")
    c.add_argument("--source", type=Path, required=True)
    c.add_argument("--out", type=Path, default=ROOT / "results/exp03/core")
    s = sub.add_parser("scale10m")
    s.add_argument("--source", type=Path, required=True)
    s.add_argument("--out", type=Path, default=ROOT / "results/exp03/scale10m")
    args = parser.parse_args()
    if args.command == "worker":
        raise SystemExit(worker(args))
    grid = ((10_000_000, 1_000), (10_000_000, 10_000)) if args.command == "scale10m" else GRID
    print(json.dumps(core(args.source, args.out, grid), indent=2))


if __name__ == "__main__":
    main()
