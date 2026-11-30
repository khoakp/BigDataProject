"""Read-only final audit of EXP-03 scalar results and correctness receipts."""
from __future__ import annotations

import csv
import json
import math
import statistics
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/exp03"
TIMERS = ("processing_s", "export_s", "other_s", "boundary_wall_s")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def close(actual: float, expected: float, label: str) -> None:
    require(math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-7), label)


def timers(row: dict) -> float:
    values = [float(row[name]) for name in TIMERS]
    require(all(math.isfinite(value) and value >= 0 for value in values), "invalid timer")
    residual = values[3] - sum(values[:3])
    close(residual, 0, "phase timer residual")
    return abs(residual)


def core(folder: str, grid: list[list[int]]) -> dict:
    base = OUT / folder
    manifest = read_json(base / "manifest.json")
    require(manifest["status"] == "COMPLETE" and manifest["config"]["grid"] == grid,
            f"{folder}: manifest/grid")
    raw = read_csv(base / "core-raw.csv")
    require(len(raw) == 12 * len(grid), f"{folder}: raw count")
    cases = defaultdict(dict)
    unique = set()
    max_residual = 0.0
    for row in raw:
        h, d, rep = int(row["history_events"]), int(row["delta_events"]), int(row["repetition"])
        phase, method = row["phase"], row["method"]
        key = (h, d, phase, rep, method)
        require(key not in unique and [h, d] in grid, f"{folder}: duplicate/unknown key")
        unique.add(key)
        require((phase == "warmup" and rep == 0) or (phase == "measured" and 1 <= rep <= 5),
                f"{folder}: phase/repetition")
        require(method in ("full", "incremental") and row["status"] == "PASS" and
                row["correctness_pass"] == "True", f"{folder}: method/correctness")
        max_residual = max(max_residual, timers(row))
        receipt = read_json(ROOT / row["receipt_path"])
        require(receipt["status"] == "PASS", f"{folder}: failed attempt receipt")
        for name in TIMERS:
            close(float(row[name]), float(receipt[name]), f"{folder}: receipt {name}")
        cases[(h, d, phase, rep)][method] = row
    require(len(cases) == 6 * len(grid) and all(set(pair) == {"full", "incremental"}
                                                  for pair in cases.values()), f"{folder}: unpaired runs")
    for (h, d, phase, rep), pair in cases.items():
        name = f"h{h}_d{d}_{phase}_{rep}"
        proof = read_json(base / "pairs" / f"{name}.json")
        require(proof["correctness"]["pass"] is True and
                proof["case"]["history_events"] == h and proof["case"]["delta_events"] == d,
                f"{folder}: pair proof {name}")
        require(sorted(int(row["order_index"]) for row in pair.values()) == [0, 1],
                f"{folder}: method order {name}")
    summary = {(int(row["history_events"]), int(row["delta_events"]), row["method"]): row
               for row in read_csv(base / "core-summary.csv")}
    paired = {(int(row["history_events"]), int(row["delta_events"])): row
              for row in read_csv(base / "core-paired-summary.csv")}
    require(len(summary) == 2 * len(grid) and len(paired) == len(grid), f"{folder}: summary count")
    summary_json = read_json(base / "core-summary.json")
    require(summary_json["measured_pairs"] == 5 * len(grid) and
            summary_json["warmup_pairs"] == len(grid) and
            len(summary_json["cases"]) == 2 * len(grid) and
            len(summary_json["paired_cases"]) == len(grid), f"{folder}: JSON summary count")
    for item in summary_json["cases"]:
        row = summary[(item["history_events"], item["delta_events"], item["method"])]
        for name in TIMERS:
            close(float(item[f"{name}_median"]), float(row[f"{name}_median"]),
                  f"{folder}: JSON case {name}")
    for item in summary_json["paired_cases"]:
        row = paired[(item["history_events"], item["delta_events"])]
        close(float(item["boundary_wall_s_speedup_median"]),
              float(row["boundary_wall_s_speedup_median"]), f"{folder}: JSON paired speedup")
    for h, d in grid:
        measured = [cases[(h, d, "measured", rep)] for rep in range(1, 6)]
        for method in ("full", "incremental"):
            row = summary[(h, d, method)]
            require(int(row["n"]) == 5, f"{folder}: summary n")
            for name in (*TIMERS, "cpu_s", "peak_rss_bytes", "export_bytes_written"):
                values = [float(pair[method][name]) for pair in measured]
                for label, expected in (("median", statistics.median(values)),
                                        ("min", min(values)), ("max", max(values))):
                    close(float(row[f"{name}_{label}"]), expected, f"{folder}: {name}_{label}")
        pair_summary = paired[(h, d)]
        require(int(pair_summary["n"]) == 5, f"{folder}: paired n")
        for name in ("processing_s", "boundary_wall_s"):
            ratios = [float(pair["full"][name]) / float(pair["incremental"][name])
                      for pair in measured]
            for label, expected in (("median", statistics.median(ratios)),
                                    ("min", min(ratios)), ("max", max(ratios))):
                close(float(pair_summary[f"{name}_speedup_{label}"]), expected,
                      f"{folder}: paired {name}_{label}")
            require(int(pair_summary[f"{name}_incremental_wins"]) == sum(x > 1 for x in ratios),
                    f"{folder}: paired wins")
    return {"raw_rows": len(raw), "pairs": len(cases), "measured_pairs": 5 * len(grid),
            "all_equivalent": True, "max_abs_phase_residual_s": max_residual}


def sequential() -> dict:
    base = OUT / "sequential-v2"
    manifest = read_json(base / "manifest.json")
    require(manifest["status"] == "COMPLETE" and
            (manifest["config"]["history_events"], manifest["config"]["batch_events"],
             manifest["config"]["cycles"], manifest["config"]["measured_pairs"]) ==
            (5_000_000, 10_000, 20, 5), "sequential manifest")
    raw = read_csv(base / "sequential-raw.csv")
    require(len(raw) == 210, "sequential raw count")
    rows = {}
    max_residual = 0.0
    for row in raw:
        rep, k, method = int(row["repetition"]), int(row["boundary"]), row["method"]
        key = rep, k, method
        require(key not in rows and 1 <= rep <= 5 and 0 <= k <= 20 and
                method in ("full", "incremental"), "sequential duplicate/unknown key")
        require(row["correctness_pass"] == "True" and
                row["phase"] == ("startup" if k == 0 else "measured"), "sequential phase/correctness")
        max_residual = max(max_residual, timers(row))
        receipt = read_json(ROOT / row["receipt_path"])
        require(receipt["status"] == "PASS", "sequential method receipt")
        for name in TIMERS:
            close(float(row[name]), float(receipt[name]), "sequential receipt timer")
        rows[key] = row
    cumulative = {(int(row["repetition"]), int(row["boundary"]), row["method"]): row
                  for row in read_csv(base / "sequential-cumulative.csv")}
    ratios = {(int(row["repetition"]), int(row["boundary"])): row
              for row in read_csv(base / "sequential-paired-speedup.csv")}
    summary = read_json(base / "sequential-summary.json")
    require(summary["pairs"] == 5 and summary["cycles"] == 20 and summary["all_equivalent"] is True,
            "sequential JSON summary metadata")
    final = {(int(row["repetition"]), row["method"]): row
             for row in summary["final_costs"]}
    final_ratios = {int(row["repetition"]): row for row in summary["final_paired_speedups"]}
    require(len(rows) == len(cumulative) == 210 and len(ratios) == 105 and len(final) == 10,
            "sequential summary/paired count")
    require(len(final_ratios) == 5, "sequential final ratios count")
    for rep in range(1, 6):
        initial = read_json(base / "sequence-times" / f"rep{rep}.json")
        for method in ("full", "incremental"):
            startup = float(rows[(rep, 0, method)]["boundary_wall_s"])
            total = 0.0
            for k in range(21):
                total += float(rows[(rep, k, method)]["boundary_wall_s"])
                entry = cumulative[(rep, k, method)]
                close(float(entry["startup_s"]), startup, "startup charged once")
                close(float(entry["cumulative_with_startup_s"]), total, "cumulative with startup")
                close(float(entry["cumulative_without_startup_s"]), total-startup,
                      "cumulative without startup")
                proof = read_json(base / "pairs" / f"rep{rep}_v{k}.json")
                require(proof["correctness"]["pass"] is True, "sequential pair proof")
            close(float(initial["boundary_sums"][method]), total, "sequence boundary sum")
            require(float(initial["method_sequence_wall_s"][method]) >= total,
                    "outer sequence wall below measured boundaries")
            close(float(final[(rep, method)]["cumulative_with_startup_s"]), total,
                  "final per-repetition cumulative")
        for k in range(21):
            pair = ratios[(rep, k)]
            for include, label in ((True, "with"), (False, "without")):
                field = f"cumulative_{label}_startup_s"
                denominator = float(cumulative[(rep, k, "incremental")][field])
                cell = pair[f"cumulative_{label}_startup_speedup"]
                if denominator == 0:
                    require(cell == "", "undefined zero-denominator ratio")
                else:
                    expected = float(cumulative[(rep, k, "full")][field]) / denominator
                    close(float(cell), expected, "per-repetition paired cumulative ratio")
        for label in ("with", "without"):
            key = f"cumulative_{label}_startup_speedup"
            close(float(final_ratios[rep][key]), float(ratios[(rep, 20)][key]),
                  "sequential JSON final paired ratio")
    failure = read_json(OUT / "sequential/manifest.json")
    fail_log = json.loads((OUT / "failures.json").read_text(encoding="utf-8"))
    require(failure["status"] == "FAILED" and len(read_csv(OUT / "sequential/sequential-raw.csv")) == 0
            and len(list((OUT / "sequential/attempts").glob("*.json"))) == 21 and
            not (OUT / "sequential/pairs").exists() and fail_log[0]["accepted_pairs"] == 0,
            "scratch-collision exclusion not documented or included")
    return {"raw_rows": 210, "paired_states": 105, "repetitions": 5,
            "all_equivalent": True, "max_abs_phase_residual_s": max_residual,
            "excluded_attempt_reason": "scratch batch_id collision before Incremental startup",
            "excluded_accepted_pairs": 0}


def figures() -> dict:
    paths = [OUT / "core" / f"figure-{index}-{name}.svg" for index, name in
             ((1, "latency"), (2, "cost-breakdown"), (3, "paired-speedup"))]
    paths += [OUT / "sequential-v2/figure-4-sequential-cumulative.svg"]
    for path in paths:
        require(path.stat().st_size > 1000, f"empty figure: {path}")
        root = ET.parse(path).getroot()
        require(root.tag.endswith("svg") and len(root) > 2, f"invalid SVG: {path}")
    return {str(path.relative_to(ROOT)).replace("\\", "/"): path.stat().st_size
            for path in paths}


def audit() -> dict:
    return {"schema": "exp03-final-audit-v1", "status": "PASS",
            "core": core("core", [[h, d] for h in
                                  (100_000, 500_000, 1_000_000, 2_000_000, 3_000_000, 5_000_000)
                                  for d in (1_000, 10_000)]),
            "scale10m": core("scale10m", [[10_000_000, 1_000], [10_000_000, 10_000]]),
            "sequential": sequential(), "figures": figures()}


if __name__ == "__main__":
    result = audit()
    (OUT / "final-audit.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n",
                                         encoding="utf-8")
    print(json.dumps(result, indent=2))
