"""Read-only, hash-anchored aggregate evidence for the MovieGraph dashboard."""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

from src.artifacts import file_sha256


ROOT = Path(__file__).resolve().parents[2]
SPLITS = {"development": "goal04_d5", "holdout": "goal04_e"}


@dataclass(frozen=True)
class ResearchSplit:
    name: str
    summary: dict
    quality: list[dict]
    coverage: list[dict]
    resources: list[dict]
    paired: list[dict]
    bootstrap: dict


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def load_research(root: Path = ROOT) -> dict[str, ResearchSplit]:
    """Fail closed if a displayed aggregate differs from the accepted lock."""
    root = Path(root)
    e_meta = root / "results/goal04_e/meta"
    owner = _json(e_meta / "owner-acceptance.json")
    e_lock_path = e_meta / "final-lock.json"
    e_lock = _json(e_lock_path)
    d_lock_path = root / "results/goal04_d5/meta/development-lock.json"
    d_lock = _json(d_lock_path)
    if (owner["status"] != "GOAL04_COMPLETE" or
            file_sha256(e_lock_path) != owner["final_lock_sha256"] or
            file_sha256(d_lock_path) != e_lock["development_lock_sha256"] or
            file_sha256(e_meta / "forward-ledger-final.json") !=
            owner["forward_ledger_sha256"] or
            file_sha256(root / "docs/current/experiment-protocol.md") !=
            e_lock["protocol_sha256"]):
        raise ValueError("GOAL 04 lock hoặc protocol không khớp")
    result = {}
    for split, folder in SPLITS.items():
        summary_dir = root / "results" / folder / "summary"
        lock = d_lock if split == "development" else e_lock
        for name, digest in lock["summary_artifact_sha256"].items():
            if file_sha256(summary_dir / name) != digest:
                raise ValueError(f"Aggregate {split}/{name} không khớp lock")
        summary = _json(summary_dir / "summary.json")
        if (summary["aggregate"]["split"] != split or
                summary["bootstrap"]["replicates"] != 2000 or
                summary["bootstrap"]["seed"] != 7):
            raise ValueError(f"Aggregate {split} không đúng split/protocol")
        result[split] = ResearchSplit(
            split, summary,
            _csv(summary_dir / "monthly-quality.csv"),
            _csv(summary_dir / "monthly-coverage.csv"),
            _csv(summary_dir / "resource-costs.csv"),
            _csv(summary_dir / "paired-comparisons.csv"),
            _json(summary_dir / "bootstrap-confidence-intervals.json"),
        )
    if (file_sha256(root / "results/goal04_e/summary/summary.json") !=
            owner["summary_sha256"]):
        raise ValueError("Owner acceptance summary hash không khớp")
    return result


def rq1_grid(root: Path = ROOT) -> list[dict]:
    """Use the measured, tracked D12 summaries; keep the 2M run separate."""
    paths = [Path(root) / "results/raw/exp01_summary_d12.csv",
             Path(root) / "results/raw/exp01_scale2m_summary_d12.csv"]
    rows = []
    for path in paths:
        for row in _csv(path):
            rows.append({
                "H": int(row["history_events"]),
                "Δ": int(row["delta_events"]),
                "Full (s)": float(row["full_median_s"]),
                "Incremental (s)": float(row["incremental_median_s"]),
                "Full / Incremental": float(row["paired_speedup_median"]),
                "Incremental thắng / 5": int(row["incremental_wins"]),
                "Run": "D12 core" if path == paths[0] else "D12 2M riêng",
            })
    if len(rows) != 8:
        raise ValueError("RQ1 measured grid thiếu dòng")
    return rows
