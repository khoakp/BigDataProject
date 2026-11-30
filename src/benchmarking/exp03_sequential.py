"""EXP-03C: independent paired Full and persistent Incremental sequences."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import psutil

from src.benchmarking.common import RssSampler
from src.benchmarking.exp01 import export_incremental
from src.benchmarking.exp03 import ROOT, _bytes, _discard_scratch, _json, equivalent, measure
from src.graph.full_builder import file_sha256
from src.graph.incremental import IncrementalGraph
from src.ingest.canonical import validate_events
from src.ingest.replay import slice_events


FIELDS = ("run_id", "repetition", "method", "order_index", "boundary", "phase",
          "history_events", "batch_events", "processing_s", "export_s", "other_s",
          "boundary_wall_s", "cpu_s", "peak_rss_bytes", "os_read_bytes", "os_write_bytes",
          "positive_events", "inserted_edges", "export_bytes_written", "db_growth_bytes",
          "input_sha256", "correctness_pass", "receipt_path")


def incremental(db: Path, events: Path, batch_id: int, output: Path) -> dict:
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    spill = output / "spill"
    spill.mkdir()
    before_db = db.stat().st_size if db.exists() else 0
    process = psutil.Process()
    before_io = process.io_counters()
    with RssSampler() as sampler:
        cpu_start, wall_start = time.process_time(), time.perf_counter()
        open_start = time.perf_counter()
        graph = IncrementalGraph(db)
        graph.con.execute("SET memory_limit='1GB'")
        graph.con.execute("SET temp_directory=?", [str(spill)])
        setup = time.perf_counter() - open_start
        try:
            start = time.perf_counter()
            result = graph.apply_batch(batch_id, events)
            processing = time.perf_counter() - start
            start = time.perf_counter()
            export_incremental(graph, output)
            export = time.perf_counter() - start
        finally:
            graph.close()
        wall = time.perf_counter() - wall_start
        cpu = time.process_time() - cpu_start
    io = process.io_counters()
    other = wall - processing - export
    if other < 0 or result["status"] != "APPLIED":
        raise AssertionError("Invalid sequential update or phase accounting")
    return {"status": "PASS", "processing_s": processing, "export_s": export,
            "other_s": other, "connection_setup_s": setup,
            "boundary_wall_s": wall, "cpu_s": cpu, "peak_rss_bytes": sampler.peak,
            "os_read_bytes": io.read_bytes - before_io.read_bytes,
            "os_write_bytes": io.write_bytes - before_io.write_bytes,
            "positive_events": result["positive_events"],
            "inserted_edges": result["inserted_edges"],
            "export_bytes_written": _bytes(output),
            "db_growth_bytes": db.stat().st_size - before_db,
            "input_sha256": file_sha256(events)}


def run(source: Path, output: Path, *, history: int = 5_000_000,
        batch_size: int = 10_000, cycles: int = 20, repetitions: int = 5) -> dict:
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Sequential output must be fresh")
    output.mkdir(parents=True, exist_ok=True)
    source = source.resolve()
    if validate_events(source) < history + batch_size * cycles:
        raise ValueError("Source shorter than sequential workload")
    config = {"history_events": history, "batch_events": batch_size,
              "cycles": cycles, "measured_pairs": repetitions, "seed": 7,
              "threads": 1, "memory_limit": "1GB",
              "cache_policy": "warm-cache-uncontrolled", "source_sha256": file_sha256(source),
              "initial_cost": "Each repetition builds and exports H for both methods; no reused prebuilt DB"}
    manifest = {"schema": "exp03-sequential-v1", "status": "RUNNING", "config": config,
                "config_sha256": hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
                "code_sha256": file_sha256(Path(__file__)),
                "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                "ram_bytes": psutil.virtual_memory().total,
                "disk_free_bytes": shutil.disk_usage(output).free}
    _json(output / "manifest.json", manifest)
    scratch_id = hashlib.sha256(str(output.resolve()).encode()).hexdigest()[:12]
    scratch = ROOT / "data/processed/exp03/sequential_scratch" / f"{output.name}-{scratch_id}"
    if scratch.exists() and any(scratch.iterdir()):
        raise FileExistsError(f"Sequential scratch must be fresh: {scratch}")
    scratch.mkdir(parents=True, exist_ok=True)
    manifest["scratch"] = str(scratch)
    _json(output / "manifest.json", manifest)
    history_path = scratch / f"history_{history}.parquet"
    slice_events(source, history_path, 0, history)
    combined = {}
    batches = {}
    for k in range(1, cycles + 1):
        combined[k] = scratch / f"combined_{k}.parquet"
        batches[k] = scratch / f"batch_{k}.parquet"
        slice_events(source, combined[k], 0, history + batch_size * k)
        slice_events(source, batches[k], history + batch_size * (k-1), history + batch_size * k)
        validate_events(batches[k], start_id=history + batch_size * (k-1))
    _json(output / "input-manifest.json", {"history_sha256": file_sha256(history_path),
           "batches": {str(k): {"combined_sha256": file_sha256(combined[k]),
                                "batch_sha256": file_sha256(batches[k])} for k in batches}})
    rng = random.Random(7)
    raw = output / "sequential-raw.csv"
    with raw.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for rep in range(1, repetitions + 1):
            order = ["full", "incremental"]
            rng.shuffle(order)
            paths = {}
            rows = []
            sequence_times = {}
            for index, method in enumerate(order):
                sequence_start = time.perf_counter()
                db = scratch / f"rep{rep}_incremental.duckdb"
                for k in range(cycles + 1):
                    name = f"rep{rep}_{method}_v{k}"
                    target = scratch / name
                    events = history_path if k == 0 else combined[k]
                    if method == "full":
                        result = measure("full", events, batches.get(k, history_path),
                                         db, target, history)
                    else:
                        result = incremental(db, history_path if k == 0 else batches[k], k, target)
                    receipt = output / "attempts" / f"{name}.json"
                    _json(receipt, result)
                    row = {key: result.get(key, "") for key in FIELDS}
                    row.update(run_id=output.name, repetition=rep, method=method,
                               order_index=index, boundary=k,
                               phase="startup" if k == 0 else "measured",
                               history_events=history, batch_events=history if k == 0 else batch_size,
                               receipt_path=str(receipt))
                    rows.append(row)
                    paths[(method, k)] = target
                    print(json.dumps({"rep": rep, "method": method, "boundary": k,
                                      "wall_s": result["boundary_wall_s"]}), flush=True)
                sequence_times[method] = time.perf_counter() - sequence_start
            for k in range(cycles + 1):
                check = equivalent(paths[("full", k)], paths[("incremental", k)])
                _json(output / "pairs" / f"rep{rep}_v{k}.json", {"repetition": rep,
                      "boundary": k, "order": order, "correctness": check})
                for row in rows:
                    if row["boundary"] == k:
                        row["correctness_pass"] = check["pass"]
                if check["pass"]:
                    for method in order:
                        _discard_scratch(paths[(method, k)], scratch)
                else:
                    raise AssertionError(f"Graph mismatch at repetition {rep}, boundary {k}")
            for row in rows:
                writer.writerow(row)
            stream.flush()
            _json(output / "sequence-times" / f"rep{rep}.json", {"order": order,
                  "method_sequence_wall_s": sequence_times,
                  "boundary_sums": {method: sum(float(row["boundary_wall_s"]) for row in rows
                                                   if row["method"] == method) for method in order}})
    manifest["status"] = "COMPLETE"
    manifest["completed_utc"] = datetime.now(timezone.utc).isoformat()
    _json(output / "manifest.json", manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("core", "smoke"):
        p = sub.add_parser(command)
        p.add_argument("--source", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "core":
        result = run(args.source, args.out)
    else:
        result = run(args.source, args.out, history=100_000, batch_size=1_000,
                     cycles=2, repetitions=1)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
