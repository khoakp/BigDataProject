"""Prepare twelve private source-only D5 segment packages, all execution blocked."""
from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
import subprocess
import zipfile
from pathlib import Path

from scripts.prepare_kaggle_d4 import ROOT, SOURCES as D4_SOURCES
from src.artifacts import file_sha256
from src.benchmarking.goal04_development import segments
from scripts.kaggle_d5_runner import (JOB9, JOB9_KERNEL, JOB9_INPUT_SOURCE,
    JOB10, JOB10_TRANSFER_SOURCE, JOB11_PRIOR_KERNEL, NEXT_WAVE, FINAL_WAVE)


SOURCES = tuple(dict.fromkeys((*D4_SOURCES,
    'src/benchmarking/goal04_refresh.py',
    'src/benchmarking/goal04_development.py',
    'src/evaluation/refresh_results.py',
    'scripts/kaggle_d5_runner.py',
    'scripts/finalize_goal04_d5.py')))
DEV_COUNTS = 'results/goal04_protocol/development-only.csv'
D4 = ROOT / 'data/processed/goal04_d4_v5_review/goal04_d4'
D4_SHA = {
    'p0_manifest': '57696036dd11d1b2e9a5f1d8871967e9e787e9002b6e74377519129d870547c9',
    'p0_tensor': 'f928023efb425a40f272935063358d9663c60957a65c3f9a1db5b04dda04abea',
    's1_manifest': '4e5d4dc6890126a5596fa8a9362241a7dfa30aadc887b739f3e984a759d29321',
    's1_tensor': '8e80835779b28d908cebfcd0d1e30b8795d7ce58462097bce862fc1e075df93c',
    'snapshot_manifest': '7014a3ededc73820d434db96a793a75d21b8eb7fc018ff38f19eaf447a76d13d'}


def prepare(output: Path) -> dict:
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    files = {'p0_manifest': D4 / 'p0/manifest.json',
             'p0_tensor': D4 / 'p0/embeddings.pt',
             's1_manifest': D4 / 's1/manifest.json',
             's1_tensor': D4 / 's1/embeddings.pt',
             'snapshot_manifest': D4 / 'snapshot/manifest.json'}
    if any(file_sha256(path) != D4_SHA[key] for key, path in files.items()):
        raise ValueError('D4 v5 local artifact hashes changed')
    report_sha = file_sha256(D4 / 'report.json')
    source = io.BytesIO()
    hashes = {}
    with (ROOT / 'results/goal04_protocol/monthly.csv').open(newline='', encoding='utf-8') as stream:
        reader = csv.DictReader(stream)
        rows = [row for row in reader if '2021-01' <= row['window'] <= '2022-12']
        fields = reader.fieldnames
    if len(rows) != 24:
        raise ValueError('Frozen development count audit lacks 24 months')
    derived = io.StringIO()
    writer = csv.DictWriter(derived, fieldnames=fields, lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    source_files = {name: (ROOT / name).read_bytes() for name in SOURCES}
    source_files[DEV_COUNTS] = derived.getvalue().encode('utf-8')
    with zipfile.ZipFile(source, 'w', zipfile.ZIP_DEFLATED) as archive:
        for name, raw in source_files.items():
            hashes[name] = hashlib.sha256(raw).hexdigest()
            info = zipfile.ZipInfo(name, date_time=(2020, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, raw)
    bundle = source.getvalue()
    bundle_sha = hashlib.sha256(bundle).hexdigest()
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT,
                                   text=True).strip()
    plan = [dict(s, windows=[list(w) for w in s['windows']]) for s in segments()]
    plan_sha = hashlib.sha256(json.dumps(plan, sort_keys=True,
                            separators=(',', ':')).encode()).hexdigest()
    selection = json.loads((ROOT / 'results/goal04_training/selection.json').read_text(
        encoding='utf-8'))
    input_sha = dict(c0=selection['checkpoint']['sha256'],
        g0_manifest=selection['g0_snapshot_manifest_sha256'],
        canonical=selection['canonical_source_sha256'],
        cohort_manifest=selection['cohort_manifest_sha256'],
        d4_report=report_sha, **D4_SHA)
    manifest = dict(schema_version='goal04_d5_package_v1',
        status='BLOCKED_OWNER_APPROVAL', git_head=head,
        source_bundle_sha256=bundle_sha, source_sha256=hashes,
        plan_sha256=plan_sha, jobs=plan, input_sha256=input_sha,
        d4_consumed_forwards=2, d5_max_new_forwards=71,
        phase_e_reserved_forwards=27, owner_decision_reference=None,
        quality_evaluation_authorized=False, holdout_access=False,
        expected_device='cuda:0', expected_gpu='Tesla T4',
        wall_budget_s=dict(research_total=108000, phase_e_reserved=32400),
        job9_owner_approved_wall_budget_s=dict(research_total=115200,
                                                phase_e_reserved=32400),
        scheduled_full_graph_forwards=100,
        job9_forward_accounting_policy='scheduled_100_attempts_separate_no_hard_cap',
        owner_reported_quota_remaining_s=None,
        owner_reported_session_limit_s=43200,
        completion_policy_jobs=['d5-r1-j2', 'd5-r2-j1', 'd5-r1-j3', 'd5-r2-j2',
                                'd5-r3-j1', *sorted(NEXT_WAVE), *sorted(FINAL_WAVE)],
        completion_jobs_platform_limit_s=43200,
        next_wave_research_time_policy='planning_estimate_no_cumulative_stop',
        other_jobs_legacy_wall_caps_s=dict(rep1=6300, rep2=5400, rep3=5400),
        phase_thresholds_soft_for=['d5-r1-j2', 'd5-r2-j1',
                                   'd5-r1-j3', 'd5-r2-j2', 'd5-r3-j1',
                                   *sorted(NEXT_WAVE), *sorted(FINAL_WAVE)],
        phase_caps_s=dict(input_verification=900, propagation=60,
                          graph_setup=300, offline_quality=900,
                          serving_ranking=300),
        output_policy='private_fresh_output_independent_hash_verification')
    (output / 'execution-plan.json').write_text(json.dumps(plan, indent=2) + '\n',
                                                encoding='utf-8')
    for job in plan:
        folder = output / job['job_id']
        folder.mkdir()
        kernel_id = (JOB9_KERNEL if job['job_id'] == JOB9 else
                     f"khoakp/moviegraph-v2-{job['job_id']}")
        script = (
            '"""D5 private segment; approval gate runs before data or GPU work."""\n'
            'import base64, hashlib, os, runpy, sys, zipfile\n'
            'from pathlib import Path\n'
            f'payload = base64.b64decode({base64.b64encode(bundle).decode()!r})\n'
            f'assert hashlib.sha256(payload).hexdigest() == {bundle_sha!r}\n'
            "root = Path('/kaggle/working/goal04_d5_source')\n"
            "root.mkdir(parents=True, exist_ok=False)\n"
            "archive = root.with_suffix('.zip')\n"
            "archive.write_bytes(payload)\n"
            "with zipfile.ZipFile(archive) as z: z.extractall(root)\n"
            f"os.environ['GOAL04_D5_BUNDLE_SHA256'] = {bundle_sha!r}\n"
            f"os.environ['GOAL04_D5_GIT_HEAD'] = {head!r}\n"
            f"os.environ['GOAL04_D5_JOB_ID'] = {job['job_id']!r}\n"
            f"os.environ['GOAL04_D5_PLAN_SHA256'] = {plan_sha!r}\n"
            f"os.environ['GOAL04_D5_D4_REPORT_SHA256'] = {report_sha!r}\n"
            "sys.path.insert(0, str(root))\n"
            "runpy.run_module('scripts.kaggle_d5_runner', run_name='__main__')\n")
        (folder / 'runner.py').write_text(script, encoding='utf-8')
        metadata = dict(id=kernel_id, title=f"MovieGraph v2 {job['job_id']}",
            code_file='runner.py', language='python', kernel_type='script',
            is_private=True, enable_gpu=True, enable_internet=False,
            machine_shape='NvidiaTeslaT4',
            dataset_sources=([JOB9_INPUT_SOURCE] if job['job_id'] == JOB9 else
                ['khoakp/moviegraph-v2-feasibility-input',
                 'khoakp/moviegraph-v2-c3-canonical'] +
                ([JOB10_TRANSFER_SOURCE] if job['job_id'] == JOB10 else [])),
            kernel_sources=([] if job['job_id'] == JOB9 else
                ['khoakp/moviegraph-v2-c3-real-5m-preflight',
                 'khoakp/moviegraph-v2-c4-single-t4-training',
                 'khoakp/moviegraph-v2-d4-resource-preflight']),
            competition_sources=[], model_sources=[])
        if not job['job_id'].endswith('-j1') and job['job_id'] != JOB10:
            previous = job['job_id'][:-1] + str(int(job['job_id'][-1]) - 1)
            metadata['kernel_sources'].append(
                JOB11_PRIOR_KERNEL if job['job_id'] == 'd5-r3-j3' else
                f'khoakp/moviegraph-v2-{previous}')
        (folder / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n',
                                                     encoding='utf-8')
        (folder / 'package-manifest.json').write_text(json.dumps(dict(
            package=manifest, job=job, kernel_id=kernel_id,
            runner_sha256=file_sha256(folder / 'runner.py'),
            metadata_sha256=file_sha256(folder / 'kernel-metadata.json')),
            indent=2) + '\n', encoding='utf-8')
    (output / 'package-manifest.json').write_text(json.dumps(manifest, indent=2) + '\n',
                                                 encoding='utf-8')
    return manifest


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.output), indent=2))
