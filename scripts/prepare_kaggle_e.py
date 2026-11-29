"""Build three private Phase E packages with frozen source and count audit."""
from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
import shutil
import subprocess
import zipfile
from pathlib import Path

from scripts.kaggle_e_runner import (D4_HASHES, INPUT_SOURCES,
    INPUT_VERSIONS, LOCK_SHA, PREDECESSORS)
from scripts.prepare_kaggle_d5 import ROOT, SOURCES as D5_SOURCES
from src.artifacts import file_sha256
from src.benchmarking.goal04_development import holdout_segments


SOURCES = tuple(dict.fromkeys((*D5_SOURCES, 'scripts/kaggle_e_runner.py')))
LOCK = ROOT / 'results/goal04_d5/meta/development-lock.json'
ACCEPTANCE = ROOT / 'results/goal04_e/meta/development-acceptance.json'
COUNTS_FIELDS = ('window', 'rating_events', 'positive_events',
    'future_positive_pairs', 'positive_active_users',
    'within_window_repeat_events', 'cold_user_pairs', 'omitted_user_pairs',
    'cold_movie_pairs', 'omitted_movie_pairs', 'seen_pairs', 'eligible_pairs',
    'eligible_users', 'eligible_movies', 'pair_coverage', 'user_coverage')


def _counts(first: str, last: str, *, full: bool) -> bytes:
    with (ROOT / 'results/goal04_protocol/monthly.csv').open(
            newline='', encoding='utf-8') as stream:
        reader = csv.DictReader(stream)
        rows = [row for row in reader if first <= row['window'] <= last]
        fields = reader.fieldnames if full else COUNTS_FIELDS
    if len(rows) != (24 if full else 9) or any(row['partial'] != 'False' for row in rows):
        raise ValueError('Frozen monthly count audit is incomplete')
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=fields, lineterminator='\n',
                            extrasaction='ignore')
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode('utf-8')


def prepare(output: Path) -> dict:
    output = Path(output)
    if file_sha256(LOCK) != LOCK_SHA:
        raise ValueError('Frozen D5 lock changed')
    acceptance = json.loads(ACCEPTANCE.read_text(encoding='utf-8'))
    if (acceptance['status'] != 'OWNER_ACCEPTED_D5_FOR_PHASE_E' or
            acceptance['development_lock_sha256'] != LOCK_SHA):
        raise ValueError('D5 acceptance is unavailable')
    output.mkdir(parents=True, exist_ok=False)
    source_files = {name: (ROOT / name).read_bytes() for name in SOURCES}
    source_files.update({
        'results/goal04_protocol/development-only.csv':
            _counts('2021-01', '2022-12', full=True),
        'results/goal04_protocol/holdout-counts.csv':
            _counts('2023-01', '2023-09', full=False),
        'results/goal04_e/frozen/development-lock.json': LOCK.read_bytes(),
        'results/goal04_e/frozen/development-acceptance.json': ACCEPTANCE.read_bytes(),
        'docs/current/experiment-protocol.md':
            (ROOT / 'docs/current/experiment-protocol.md').read_bytes(),
    })
    hashes = {name: hashlib.sha256(raw).hexdigest()
              for name, raw in source_files.items()}
    archive_bytes = io.BytesIO()
    with zipfile.ZipFile(archive_bytes, 'w', zipfile.ZIP_DEFLATED) as archive:
        for name, raw in source_files.items():
            info = zipfile.ZipInfo(name, date_time=(2020, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, raw)
    bundle = archive_bytes.getvalue()
    bundle_sha = hashlib.sha256(bundle).hexdigest()
    plan = [dict(item, windows=[list(w) for w in item['windows']])
            for item in holdout_segments()]
    plan_sha = hashlib.sha256(json.dumps(plan, sort_keys=True,
        separators=(',', ':')).encode()).hexdigest()
    git_head = subprocess.check_output(['git', 'rev-parse', 'HEAD'],
                                       cwd=ROOT, text=True).strip()
    manifest = dict(schema='goal04_e_package_v1',
        status='READY_FOR_PRESUBMIT_VERIFICATION',
        baseline_git=git_head, source_bundle_sha256=bundle_sha,
        source_sha256=hashes, execution_plan_sha256=plan_sha,
        development_lock_sha256=LOCK_SHA,
        development_acceptance_sha256=file_sha256(ACCEPTANCE),
        scheduled_new_s1_forwards=27, p0_new_forwards=0,
        optimizer_updates=0, jobs=plan,
        count_audit_sha256=hashes['results/goal04_protocol/holdout-counts.csv'],
        private=True, internet=False, gpu='Tesla T4', device='cuda:0')
    (output / 'source-bundle.zip').write_bytes(bundle)
    (output / 'execution-plan.json').write_text(json.dumps(plan, indent=2) + '\n',
                                                encoding='utf-8')
    (output / 'package-manifest.json').write_text(json.dumps(manifest, indent=2) + '\n',
                                                 encoding='utf-8')
    for item in plan:
        rep = item['repetition']
        job_id = item['job_id']
        folder = output / job_id
        folder.mkdir()
        wrapper = (
            '"""Approved Phase E job; private approval gate runs before model calls."""\n'
            'import base64, hashlib, os, runpy, sys, zipfile\n'
            'from pathlib import Path\n'
            f'payload = base64.b64decode({base64.b64encode(bundle).decode()!r})\n'
            f'assert hashlib.sha256(payload).hexdigest() == {bundle_sha!r}\n'
            "root = Path('/kaggle/working/goal04_e_source')\n"
            "root.mkdir(parents=True, exist_ok=False)\n"
            "archive = root.with_suffix('.zip')\n"
            "archive.write_bytes(payload)\n"
            "with zipfile.ZipFile(archive) as z: z.extractall(root)\n"
            f"os.environ['GOAL04_E_BUNDLE_SHA256'] = {bundle_sha!r}\n"
            f"os.environ['GOAL04_E_JOB_ID'] = {job_id!r}\n"
            f"os.environ['GOAL04_E_PLAN_SHA256'] = {plan_sha!r}\n"
            f"os.environ['GOAL04_E_BASELINE_GIT'] = {git_head!r}\n"
            "sys.path.insert(0, str(root))\n"
            "runpy.run_module('scripts.kaggle_e_runner', run_name='__main__')\n")
        (folder / 'runner.py').write_text(wrapper, encoding='utf-8')
        predecessor = PREDECESSORS[rep][1]
        metadata = dict(id=f'khoakp/moviegraph-v2-{job_id}',
            title=f'MovieGraph v2 Phase E repetition {rep}',
            code_file='runner.py', language='python', kernel_type='script',
            is_private=True, enable_gpu=True, enable_internet=False,
            machine_shape='NvidiaTeslaT4',
            dataset_sources=['khoakp/moviegraph-v2-feasibility-input',
                             'khoakp/moviegraph-v2-c3-canonical'],
            kernel_sources=['khoakp/moviegraph-v2-c3-real-5m-preflight',
                            'khoakp/moviegraph-v2-c4-single-t4-training',
                            'khoakp/moviegraph-v2-d4-resource-preflight', predecessor],
            competition_sources=[], model_sources=[])
        (folder / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n',
                                                     encoding='utf-8')
        (folder / 'package-manifest.json').write_text(json.dumps(dict(
            package_manifest_sha256=file_sha256(output / 'package-manifest.json'),
            job=item, runner_sha256=file_sha256(folder / 'runner.py'),
            metadata_sha256=file_sha256(folder / 'kernel-metadata.json')),
            indent=2) + '\n', encoding='utf-8')
    return manifest


def stage_job(package: Path, job_id: str, output: Path, *, quota_s: int,
              quota_checked_utc: str, planned_job_s: int,
              safety_margin_s: int = 3600) -> dict:
    """Create one private approval dataset and metadata copy, never edit the bundle."""
    package, output = Path(package), Path(output)
    manifest_path = package / 'package-manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    plan = {item['job_id']: item for item in manifest['jobs']}
    if (job_id not in plan or manifest['status'] != 'READY_FOR_PRESUBMIT_VERIFICATION' or
            file_sha256(package / 'source-bundle.zip') !=
            manifest['source_bundle_sha256'] or
            quota_s < planned_job_s + safety_margin_s or
            not 0 < planned_job_s < 43200 or safety_margin_s < 3600):
        raise ValueError('Phase E package or current-workload quota gate failed')
    rep = plan[job_id]['repetition']
    prior, prior_kernel, prior_version = PREDECESSORS[rep]
    lock = json.loads(LOCK.read_text(encoding='utf-8'))
    frozen = lock['frozen_input_sha256']
    approval_id = f'khoakp/moviegraph-v2-{job_id}-approval'
    decision = dict(schema='goal04_e_owner_approval_v1',
        status='OWNER_APPROVED_PHASE_E',
        owner_decision_reference='GOAL 04 Phase E explicit execution authorization',
        approved_job_id=job_id,
        approved_kernel_id=f'khoakp/moviegraph-v2-{job_id}',
        approved_source_bundle_sha256=manifest['source_bundle_sha256'],
        approved_plan_sha256=manifest['execution_plan_sha256'],
        approved_baseline_git=manifest['baseline_git'],
        approved_development_lock_sha256=LOCK_SHA,
        approved_development_acceptance_sha256=file_sha256(ACCEPTANCE),
        approved_prior_job_id=prior,
        approved_prior_receipt_sha256=
            lock['terminal_by_repetition'][str(rep)]['receipt_sha256'],
        approved_prior_source_bundle_sha256=
            lock['source_bundle_sha256_by_job'][prior],
        approved_holdout_counts_sha256=manifest['count_audit_sha256'],
        approved_input_sha256=dict(c0=frozen['c0'],
            g0_manifest=frozen['g0_manifest'], canonical=frozen['canonical'],
            cohort_manifest=frozen['cohort_manifest'], d4_report=frozen['d4_report'],
            **D4_HASHES),
        approved_input_sources=INPUT_SOURCES + [prior_kernel],
        approved_input_versions={**INPUT_VERSIONS,
            'predecessor_kernel': prior_version, 'approval_dataset': 1},
        approved_device='cuda:0', approved_gpu='Tesla T4',
        approved_new_s1_forwards=9, approved_total_scheduled_forwards=100,
        quality_evaluation=rep == 1, holdout_access=True, optimizer_updates=0,
        retry_policy='no_automatic_retry',
        min_host_available_bytes=6 * 1024**3,
        min_disk_free_bytes=10 * 1024**3,
        min_gpu_free_fraction=.30,
        quota_account='khoakp', quota_checked_utc=quota_checked_utc,
        quota_remaining_s=quota_s, planned_job_s=planned_job_s,
        quota_safety_margin_s=safety_margin_s,
        platform_session_limit_s=43200)
    output.mkdir(parents=True, exist_ok=False)
    kernel = output / 'kernel'
    kernel.mkdir()
    shutil.copyfile(package / job_id / 'runner.py', kernel / 'runner.py')
    metadata = json.loads((package / job_id / 'kernel-metadata.json').read_text(
        encoding='utf-8'))
    metadata['dataset_sources'].append(approval_id)
    (kernel / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n',
                                                 encoding='utf-8')
    approval = output / 'approval'
    approval.mkdir()
    (approval / 'e-owner-approval.json').write_text(
        json.dumps(decision, sort_keys=True, indent=2) + '\n', encoding='utf-8')
    (approval / 'dataset-metadata.json').write_text(json.dumps(dict(
        title=f'MovieGraph Phase E {job_id} approval', id=approval_id,
        licenses=[dict(name='other')],
        description='Private exact job approval; no input data or credentials.'),
        indent=2) + '\n', encoding='utf-8')
    return dict(job_id=job_id, source_bundle_sha256=manifest['source_bundle_sha256'],
                kernel_metadata_sha256=file_sha256(kernel / 'kernel-metadata.json'),
                approval_sha256=file_sha256(approval / 'e-owner-approval.json'),
                approval_dataset_id=approval_id)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.output), sort_keys=True))
