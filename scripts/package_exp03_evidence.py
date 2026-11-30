"""Seal EXP-03 scalar evidence for reporting; never include private graph payloads."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import zipfile
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = ROOT.parent / "BigDataProject"
PROTOCOL = ROOT.parent / "prompts/goal06s-exp03-rq1.txt"
OUTPUT = ROOT / "data/processed/exp03_evidence_v1.zip"
ALLOWED = {".csv", ".json", ".md", ".svg", ".py", ".txt"}


def files() -> dict[str, Path]:
    chosen = {p.relative_to(ROOT).as_posix(): p for p in (ROOT / "results/exp03").rglob("*")
              if p.is_file()}
    paths = (
        "AGENTS.md",
        "docs/research/exp03-rq1-supplementary.md",
        "docs/research/exp03-rq1-reporting-handoff.md",
        "docs/research/d12-exp01-results.md",
        "docs/research/s06-exp01-audit.md",
        "docs/research/s07-exp01-engineering-conclusions.md",
        "scripts/audit_exp03_final.py",
        "scripts/verify_exp03.py",
        "scripts/package_exp03_evidence.py",
        "src/benchmarking/exp03.py",
        "src/benchmarking/exp03_sequential.py",
        "src/benchmarking/exp03_analysis.py",
        "src/benchmarking/exp01.py",
        "src/benchmarking/common.py",
        "src/graph/full_builder.py",
        "src/graph/incremental.py",
        "src/graph/equivalence.py",
        "src/ingest/canonical.py",
        "src/ingest/replay.py",
        "tests/test_exp03.py",
    )
    chosen.update({name: ROOT / name for name in paths})
    chosen["protocol/goal06s-exp03-rq1.txt"] = PROTOCOL
    historical = (
        "results/raw/exp01_scale2m_d12.csv",
        "results/raw/exp01_scale2m_summary_d12.csv",
        "data/processed/d12_exp01/D12-scale-2m/report.json",
    )
    chosen.update({"historical-exp01/" + name: ORIGINAL / name for name in historical})
    if any(path.suffix.lower() not in ALLOWED or not path.is_file() or path.is_symlink()
           for path in chosen.values()):
        raise ValueError("Missing, linked or disallowed evidence file")
    return chosen


def create() -> dict:
    if OUTPUT.exists() or OUTPUT.with_suffix(".zip.sha256").exists():
        raise FileExistsError("Evidence v1 is immutable; choose a new version")
    audit = json.loads((ROOT / "results/exp03/final-audit.json").read_text(encoding="utf-8"))
    if audit["status"] != "PASS":
        raise ValueError("Final audit must pass before packaging")
    chosen = files()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    temp = OUTPUT.with_suffix(".zip.partial")
    if temp.exists():
        raise FileExistsError(temp)
    members = {}
    try:
        with zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
            for name, path in sorted(chosen.items()):
                data = path.read_bytes()
                members[name] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
                info = zipfile.ZipInfo(name, date_time=(2026, 11, 30, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                archive.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED,
                                 compresslevel=9)
            manifest = {
                "schema": "exp03-evidence-v1", "status": "FINAL_READY_FOR_OWNER_ACCEPTANCE",
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "branch": subprocess.check_output(["git", "branch", "--show-current"],
                                                  cwd=ROOT, text=True).strip(),
                "base_head": subprocess.check_output(["git", "rev-parse", "HEAD"],
                                                     cwd=ROOT, text=True).strip(),
                "scope": {"core_measured_pairs": 60, "scale10m_measured_pairs": 10,
                          "sequential_repetitions": 5, "sequential_batches_each": 20},
                "excluded": ["private canonical Parquet", "graph DB/scratch", "GOAL 04/05 checkpoints",
                             "credentials and tokens", "optional 20M/32M workloads"],
                "members": members,
            }
            info = zipfile.ZipInfo("EVIDENCE-MANIFEST.json", date_time=(2026, 11, 30, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, json.dumps(manifest, indent=2, sort_keys=True).encode() + b"\n",
                             compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
        with zipfile.ZipFile(temp) as archive:
            if archive.testzip() is not None or len(archive.namelist()) != len(members) + 1:
                raise ValueError("ZIP CRC/member count failed")
        os.replace(temp, OUTPUT)
        digest = hashlib.sha256(OUTPUT.read_bytes()).hexdigest()
        sidecar = OUTPUT.with_suffix(".zip.sha256")
        sidecar.write_text(f"{digest}  {OUTPUT.name}\n", encoding="ascii")
        return {"path": str(OUTPUT), "sha256": digest, "bytes": OUTPUT.stat().st_size,
                "files": len(members) + 1, "source_files": len(members), "sidecar": str(sidecar)}
    finally:
        if temp.exists():
            temp.unlink()


if __name__ == "__main__":
    print(json.dumps(create(), indent=2))
