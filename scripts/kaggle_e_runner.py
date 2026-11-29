"""Private Phase E runner; approval and provenance are checked before model calls."""
from __future__ import annotations

import csv
import json
import os
import shutil
import sys
import time
from pathlib import Path

import duckdb
import torch

from scripts.kaggle_d4_runner import available_ram
from scripts.kaggle_d5_runner import (_find, _verified_inputs,
                                      D4_HASHES, INPUT_SOURCES, INPUT_VERSIONS)
from src.artifacts import file_sha256
from src.benchmarking.common import PreflightSampler
from src.benchmarking.goal04_development import (_atomic_json,
    holdout_schedule, holdout_segments, run_segment)


ROOT = Path(__file__).resolve().parents[1]
INPUT = Path('/kaggle/input')
OUTPUT = Path('/kaggle/working/goal04_e')
LOCK = ROOT / 'results/goal04_e/frozen/development-lock.json'
ACCEPTANCE = ROOT / 'results/goal04_e/frozen/development-acceptance.json'
COUNTS = ROOT / 'results/goal04_protocol/holdout-counts.csv'
LOCK_SHA = '281c519701b88eb09ba60119c46e20803f937e20b43e3328ce84a295a1d39c92'
PREDECESSORS = {
    1: ('d5-r1-j4', 'khoakp/moviegraph-v2-d5-r1-j4', 2),
    2: ('d5-r2-j4', 'khoakp/moviegraph-v2-d5-r2-j4-telemetry-recovery', 3),
    3: ('d5-r3-j4', 'khoakp/moviegraph-v2-d5-r3-j4', 1),
}
SOFT_INPUT_VERIFICATION_S = 900


def approval_gate(root: Path = INPUT, *, bundle_sha256: str,
                  plan_sha256: str, job_id: str) -> tuple[dict, dict]:
    matches = list(root.rglob('e-owner-approval.json')) if root.is_dir() else []
    if len(matches) != 1:
        raise PermissionError('Phase E requires exactly one private job approval')
    decision = json.loads(matches[0].read_text(encoding='utf-8'))
    plans = {item['job_id']: item for item in holdout_segments()}
    if job_id not in plans:
        raise PermissionError('Unapproved Phase E job')
    rep = plans[job_id]['repetition']
    predecessor, kernel, version = PREDECESSORS[rep]
    if file_sha256(LOCK) != LOCK_SHA:
        raise PermissionError('D5 development lock changed')
    lock = json.loads(LOCK.read_text(encoding='utf-8'))
    acceptance_sha = file_sha256(ACCEPTANCE)
    acceptance = json.loads(ACCEPTANCE.read_text(encoding='utf-8'))
    prior_sha = lock['terminal_by_repetition'][str(rep)]['receipt_sha256']
    if (acceptance['status'] != 'OWNER_ACCEPTED_D5_FOR_PHASE_E' or
            acceptance['development_lock_sha256'] != LOCK_SHA or
            acceptance['terminal_receipts_sha256'][str(rep)] != prior_sha or
            acceptance['holdout_quality_accessed_at_acceptance'] is not False or
            lock['phase_e_reserved_scheduled_forwards'] != 27 or
            lock['optimizer_updates'] != 0 or
            file_sha256(ROOT / 'docs/current/experiment-protocol.md') !=
            lock['protocol_sha256'] or
            file_sha256(COUNTS) != decision.get('approved_holdout_counts_sha256')):
        raise PermissionError('Frozen D5 acceptance or count audit differs')
    sources = INPUT_SOURCES + [kernel]
    versions = {**INPUT_VERSIONS, 'predecessor_kernel': version,
                'approval_dataset': 1}
    expected = dict(c0=lock['frozen_input_sha256']['c0'],
        g0_manifest=lock['frozen_input_sha256']['g0_manifest'],
        canonical=lock['frozen_input_sha256']['canonical'],
        cohort_manifest=lock['frozen_input_sha256']['cohort_manifest'],
        d4_report=lock['frozen_input_sha256']['d4_report'], **D4_HASHES)
    if (decision.get('schema') != 'goal04_e_owner_approval_v1' or
            decision.get('status') != 'OWNER_APPROVED_PHASE_E' or
            decision.get('owner_decision_reference') !=
                'GOAL 04 Phase E explicit execution authorization' or
            decision.get('approved_job_id') != job_id or
            decision.get('approved_kernel_id') != f'khoakp/moviegraph-v2-{job_id}' or
            decision.get('approved_source_bundle_sha256') != bundle_sha256 or
            decision.get('approved_plan_sha256') != plan_sha256 or
            decision.get('approved_baseline_git') !=
                'e83d11def7e5bc5df4f0335022c0224a6c72f02e' or
            decision.get('approved_development_lock_sha256') != LOCK_SHA or
            decision.get('approved_development_acceptance_sha256') != acceptance_sha or
            decision.get('approved_prior_job_id') != predecessor or
            decision.get('approved_prior_receipt_sha256') != prior_sha or
            decision.get('approved_prior_source_bundle_sha256') !=
                lock['source_bundle_sha256_by_job'][predecessor] or
            decision.get('approved_input_sha256') != expected or
            decision.get('approved_input_sources') != sources or
            decision.get('approved_input_versions') != versions or
            decision.get('approved_device') != 'cuda:0' or
            decision.get('approved_gpu') != 'Tesla T4' or
            decision.get('approved_new_s1_forwards') != 9 or
            decision.get('approved_total_scheduled_forwards') != 100 or
            decision.get('quality_evaluation') is not (rep == 1) or
            decision.get('holdout_access') is not True or
            decision.get('optimizer_updates') != 0 or
            decision.get('retry_policy') != 'no_automatic_retry' or
            decision.get('min_host_available_bytes') != 6 * 1024**3 or
            decision.get('min_disk_free_bytes') != 10 * 1024**3 or
            decision.get('min_gpu_free_fraction') != .30):
        raise PermissionError('Phase E approval differs from frozen workload')
    return decision, lock


def run() -> dict:
    started = time.monotonic()
    job_id = os.environ.get('GOAL04_E_JOB_ID')
    decision, lock = approval_gate(bundle_sha256=os.environ.get('GOAL04_E_BUNDLE_SHA256'),
        plan_sha256=os.environ.get('GOAL04_E_PLAN_SHA256'), job_id=job_id)
    if (not torch.cuda.is_available() or torch.cuda.current_device() != 0 or
            torch.cuda.get_device_name(0) != 'Tesla T4'):
        raise ValueError('Phase E requires one Tesla T4 at cuda:0')
    if (sys.version.split()[0] != '3.13.16' or
            str(torch.__version__) != '2.11.0+cu130' or
            torch.version.cuda != '13.0' or duckdb.__version__ != '1.3.2'):
        raise ValueError('Phase E runtime differs from verified D5 cache environment')

    def resource_guard() -> None:
        free, total = torch.cuda.mem_get_info(0)
        if (available_ram() < decision['min_host_available_bytes'] or
                shutil.disk_usage(OUTPUT.parent).free < decision['min_disk_free_bytes'] or
                free / total < decision['min_gpu_free_fraction']):
            raise MemoryError('Phase E resource threshold reached')

    resource_guard()
    with PreflightSampler(interval=.01, device='cuda:0',
                          spill_dir=OUTPUT / 'spill') as sampler:
        tick = time.monotonic()
        inputs, checkpoint, d4, _ = _verified_inputs(
            lock['frozen_input_sha256']['d4_report'])
        prior_sha = decision['approved_prior_receipt_sha256']
        prior_path = _find('receipt.json', prior_sha)
        with COUNTS.open(newline='', encoding='utf-8') as stream:
            counts = {row['window']: row for row in csv.DictReader(stream)}
        if (len(counts) != 9 or set(counts) != {
                time.strftime('%Y-%m', time.gmtime(b)) for b, _ in holdout_schedule()}):
            raise ValueError('Nine-window holdout count audit changed')
        input_verification_s = time.monotonic() - tick
        plan = {item['job_id']: item for item in holdout_segments()}[job_id]
        result = run_segment(plan, cohort=Path(inputs['cohort_path']),
            events=Path(inputs['canonical_path']), checkpoint=checkpoint,
            p0_path=Path(d4['p0']), p0_identity=d4['p0_identity'],
            p0_manifest_sha256=d4['p0_manifest_sha256'], output=OUTPUT,
            device='cuda:0', prior_receipt=prior_path, prior_sha256=prior_sha,
            prior_source_bundle_sha256=decision['approved_prior_source_bundle_sha256'],
            source_bundle_sha256=os.environ['GOAL04_E_BUNDLE_SHA256'],
            resource_guard=resource_guard, counts_audit=counts)
    resources = sampler.record()
    resources.update(input_verification_s=input_verification_s,
        runner_total_elapsed_s=time.monotonic() - started,
        gpu_utilization_percent=None,
        gpu_utilization_unavailable_reason='No calibrated GPU utilization telemetry',
        performance_warnings=([dict(phase='input_verification',
            elapsed_s=input_verification_s, threshold_s=SOFT_INPUT_VERIFICATION_S)]
            if input_verification_s > SOFT_INPUT_VERIFICATION_S else []))
    if sampler.gpu_error or sampler.spill_error:
        result['status'] = 'INCOMPLETE'
        result['error'] = sampler.gpu_error or sampler.spill_error
        _atomic_json(OUTPUT / 'journal.json', result)
    _atomic_json(OUTPUT / 'resources.json', resources)
    receipt_path = OUTPUT / 'receipt.json'
    receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
    receipt.update(status=result['status'],
        journal_sha256=file_sha256(OUTPUT / 'journal.json'),
        resources_sha256=file_sha256(OUTPUT / 'resources.json'))
    _atomic_json(receipt_path, receipt)
    return result


if __name__ == '__main__':
    result = run()
    print(json.dumps(dict(status=result['status'], job_id=result['job_id'],
                          forward_attempts=result['forward_attempts'])))
    raise SystemExit(0 if result['status'] == 'COMPLETE' else 1)
