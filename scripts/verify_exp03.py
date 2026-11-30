"""Verify frozen inputs and EXP-03 results without rerunning graph benchmarks."""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import zipfile
from pathlib import Path

from src.benchmarking.exp03_analysis import core, sequential


ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT.parent / "BigDataProject"
RESULTS = ROOT / "results/exp03"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify() -> dict:
    expected = {
        "exp01_full_vs_incremental.csv": "fb0f83c6fd4415daa77e40275eeaea6d0393588bf3cc6ab35a9e5ea954ac260c",
        "exp01_scale2m_d12.csv": "4e95552d63dd3e006652dc31df5035bcefea921acaf6735ac1aa77634fc7ef35",
        "exp02_normalization.csv": "f7b57c8246405823d68b16834b06ce660af787ef31381df273eb31c19a9ccf30",
        "exp02_summary.json": "58a7f799e4a273d2fc78f4da71478611ed4e6d5ce6cbe09e5ae4925aedd87650",
    }
    for name, digest in expected.items():
        assert sha256(OLD / "results/raw" / name) == digest, name
    package = OLD / "data/processed/exp02_evidence_recovery_v1.zip"
    package_sha = sha256(package)
    assert package_sha == "5da8490f8acf99d62f18ef585672ca75bcd7222f5f42fa76914238593ae6712b"
    assert package_sha in package.with_suffix(".zip.sha256").read_text(encoding="utf-8")
    with zipfile.ZipFile(package) as archive:
        assert archive.testzip() is None
        names = archive.namelist()
        manifest = json.loads(archive.read("EVIDENCE-MANIFEST.json"))
        assert len(names) == 159 and len(manifest["members"]) == 158
        assert (manifest["snapshot_count"], manifest["snapshot_payload_files"],
                manifest["raw_rows"], manifest["common_boundary_comparisons_pass"]) == (48, 96, 80, 8)
        for name, metadata in manifest["members"].items():
            data = archive.read(name)
            assert len(data) == metadata["bytes"]
            assert hashlib.sha256(data).hexdigest() == metadata["sha256"], name
        assert set(names) == set(manifest["members"]) | {"EVIDENCE-MANIFEST.json"}
    core_manifest = json.loads((RESULTS / "core/manifest.json").read_text(encoding="utf-8"))
    assert sha256(RESULTS / "core/code-exp03-at-run.py") == core_manifest["code_sha256"]
    assert sha256(OLD / "data/processed/goal04_c3_kaggle_dataset/canonical_32000204.parquet") == (
        "494a1e70e67a2d750297872020b3919da9e557dd68cb631f53d2c5cb9570f73e")
    core(RESULTS / "core")
    core(RESULTS / "scale10m")
    sequential(RESULTS / "sequential-v2")
    figures = [RESULTS / "core" / f"figure-{index}-{name}.svg" for index, name in
               ((1, "latency"), (2, "cost-breakdown"), (3, "paired-speedup"))]
    figures.append(RESULTS / "sequential-v2/figure-4-sequential-cumulative.svg")
    assert all(path.stat().st_size > 1000 for path in figures)
    reports = [ROOT / "docs/research" / name for name in
               ("exp03-rq1-supplementary.md", "exp03-rq1-reporting-handoff.md")]
    links = [(report, link) for report in reports for link in
             re.findall(r"\]\(([^)]+)\)", report.read_text(encoding="utf-8"))]
    assert all((report.parent / link).exists() for report, link in links)
    assert subprocess.run(["git", "diff", "--check"], cwd=ROOT, capture_output=True).returncode == 0
    result = {"status": "PASS", "exp02_package_sha256": package_sha,
              "exp02_package_bytes": package.stat().st_size, "missing_exp02_evidence": [],
              "exp02_package_members": len(names), "exp02_member_sha256_verified": len(manifest["members"]),
              "historical_raw_sha256_verified": list(expected), "frozen_canonical_sha256_verified": True,
              "core_measured_pairs": 60, "p1_measured_pairs": 10,
              "sequential_sequences": 5, "sequential_equivalence_receipts": 105,
              "report_relative_links": len(links),
              "figures": {str(path.relative_to(ROOT)): path.stat().st_size for path in figures},
              "git_diff_check": "PASS"}
    (RESULTS / "verification.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n",
                                                encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
