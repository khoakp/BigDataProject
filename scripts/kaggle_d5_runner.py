"""Private D5 segment entry point. Importing this module never runs an experiment."""
from __future__ import annotations

import json
import csv
import os
import shutil
import sys
import time
from pathlib import Path

import torch
import duckdb

from scripts.kaggle_c3_runner import verify_inputs
from scripts.kaggle_d4_runner import (_c0, _deadline, _unique_file,
                                      available_ram)
from src.artifacts import file_sha256
from src.benchmarking.goal04_development import run_segment, segments
from src.benchmarking.goal04_development import _atomic_json
from src.benchmarking.common import PreflightSampler
from src.graph.model_replay import load_projection_snapshot
from src.models.refresh_cache import load_verified


INPUT = Path('/kaggle/input')
OUTPUT = Path('/kaggle/working/goal04_d5')
SELECTION = Path(__file__).resolve().parents[1] / 'results/goal04_training/selection.json'
D4_HASHES = {
    'p0_manifest': '57696036dd11d1b2e9a5f1d8871967e9e787e9002b6e74377519129d870547c9',
    'p0_tensor': 'f928023efb425a40f272935063358d9663c60957a65c3f9a1db5b04dda04abea',
    's1_manifest': '4e5d4dc6890126a5596fa8a9362241a7dfa30aadc887b739f3e984a759d29321',
    's1_tensor': '8e80835779b28d908cebfcd0d1e30b8795d7ce58462097bce862fc1e075df93c',
    'snapshot_manifest': '7014a3ededc73820d434db96a793a75d21b8eb7fc018ff38f19eaf447a76d13d'}
INPUT_VERSIONS = dict(canonical_dataset=1, cohort_dataset=2,
                      c3_kernel=3, c4_kernel=4, d4_kernel=5)
INPUT_SOURCES = ['khoakp/moviegraph-v2-feasibility-input',
                 'khoakp/moviegraph-v2-c3-canonical',
                 'khoakp/moviegraph-v2-c3-real-5m-preflight',
                 'khoakp/moviegraph-v2-c4-single-t4-training',
                 'khoakp/moviegraph-v2-d4-resource-preflight']
WALL = dict(research_total=108000, phase_e_reserved=32400)
JOB9_WALL = dict(research_total=115200, phase_e_reserved=32400)
PHASE_CAPS_S = dict(input_verification=900, propagation=60,
                    graph_setup=300, offline_quality=900,
                    serving_ranking=300)
RECOVERY_CAP_S = 5400
RECOVERY_SOURCE = 'khoakp/moviegraph-v2-d5-r1-j1-v2-evidence'
EARLIER_PAIR = {'d5-r1-j2', 'd5-r2-j1'}
CURRENT_PAIR = {'d5-r1-j3', 'd5-r2-j2'}
JOB9 = 'd5-r3-j1'
JOB9_KERNEL = 'oanhlu/moviegraph-v2-d5-r3-j1'
JOB9_INPUT_SOURCE = 'oanhlu/moviegraph-v2-d5-job9-inputs'
JOB9_INPUT_VERSIONS = {'job9_dataset': 1}
NEXT_WAVE = {'d5-r1-j4', 'd5-r2-j3', 'd5-r3-j2'}
FINAL_WAVE = {'d5-r2-j4', 'd5-r3-j3', 'd5-r3-j4'}
FINAL_PRIORS = {
    'd5-r2-j4': (2, 'f89c3d59e9da6aee5ed51faab68aeeda910b848c03fed26f9b05494e8ad79f3b',
                  '1c5c1b4b862a3ed64c157cb24b567377a414b1f6bb2d02138ffe3f5f3d2882b0'),
    'd5-r3-j3': (3, 'b84cdb3743eb55b2b693e858b1c07a7cb93d80b8b57819af09fe2de91153cfea',
                  '6bc0decd772e44a8a775209975b5bb9c26bc7f50f2f68c6d6769c42d71242748')}
JOB11_PRIOR_KERNEL = 'oanhlu/moviegraph-v2-d5-r3-j2'
JOB10 = 'd5-r3-j2'
JOB10_TRANSFER_SOURCE = 'khoakp/moviegraph-v2-d5-job9-continuation'
COMPLETION_JOBS = EARLIER_PAIR | CURRENT_PAIR | {JOB9} | NEXT_WAVE | FINAL_WAVE
JOB1_SOURCE_SHA256 = 'e38af8fe4560e7bef439a67a3860732870df6f2641aeed651f372740f08a4902'
JOB1_RECEIPT_SHA256 = '56529009285e6b43f2a663b8e48da629cf2f363c295b36f49515c4d680c98f68'
JOB2_JOB5_SOURCE_SHA256 = '5f487e6e40d3ac1ad907ef2499219ddf3d07ffbc7f07f7bec2daf0283a1a978c'
CURRENT_PRIOR_RECEIPTS = {
    'd5-r1-j3': '5302a5f1b89490251e3c5950dde57f6890626cd72ff98d7014e435a5901ed7fc',
    'd5-r2-j2': 'ba1274a14b308ebb7a33227e474ffd60fa47f1ce602a74535d21f5fffc6aefb9'}
NEXT_PRIORS = {
    'd5-r1-j4': (2, '1b57fd80b6fb1f4869ed03186f904a03c0cf844aa5a979afab936e5b495872b8',
                  'af53cd2d9d1b7f2e3e4c68d9b453481e47b3d1b22e54c349c922749b1cb90094'),
    'd5-r2-j3': (1, '1491bc210d284ff6668672a4f550c85c1f2603e73460f827c7134c2022a3fa62',
                  'af53cd2d9d1b7f2e3e4c68d9b453481e47b3d1b22e54c349c922749b1cb90094'),
    JOB10: (1, '641ed6cd69b177cfaf33751332ce181b47886a5b7e9a79efafa20cdd422fadbc',
            '0f4632e1647fd06642116f72eaa9d5ce8c51f853d1ea261721ebe47d0d73a6c6')}


def approval_gate(root: Path | None = None, *, bundle_sha256: str | None = None,
                  git_head: str | None = None, job_id: str | None = None,
                  plan_sha256: str | None = None, report_sha256: str | None = None,
                  recovery_receipt_sha256: str | None = None) -> dict:
    root = INPUT if root is None else root
    matches = list(root.rglob('d5-owner-approval.json')) if root.is_dir() else []
    if len(matches) != 1:
        raise PermissionError('D5 blocked: exactly one private Owner approval required')
    decision = json.loads(matches[0].read_text(encoding='utf-8'))
    canonical = {s['job_id']: s for s in segments()}
    selection = json.loads(SELECTION.read_text(encoding='utf-8'))
    expected = dict(c0=selection['checkpoint']['sha256'],
        g0_manifest=selection['g0_snapshot_manifest_sha256'],
        canonical=selection['canonical_source_sha256'],
        cohort_manifest=selection['cohort_manifest_sha256'],
        d4_report=report_sha256, **D4_HASHES)
    previous = (JOB9_KERNEL if job_id == JOB10 else
                JOB11_PRIOR_KERNEL if job_id == 'd5-r3-j3' else
                None if job_id not in canonical or job_id.endswith('-j1') else
                f"khoakp/moviegraph-v2-{job_id[:-1]}{int(job_id[-1]) - 1}")
    expected_kernel = JOB9_KERNEL if job_id == JOB9 else f'khoakp/moviegraph-v2-{job_id}'
    expected_sources = ([JOB9_INPUT_SOURCE] if job_id == JOB9 else
        INPUT_SOURCES + ([JOB10_TRANSFER_SOURCE] if job_id == JOB10 else
                         [previous] if previous else []) +
        ([RECOVERY_SOURCE] if recovery_receipt_sha256 else []))
    expected_versions = (JOB9_INPUT_VERSIONS if job_id == JOB9 else {
        **INPUT_VERSIONS, **({'recovery_dataset': 1} if recovery_receipt_sha256 else {}),
        **({'job9_transfer_dataset': 1} if job_id == JOB10 else {})})
    completion_policy = job_id in COMPLETION_JOBS
    expected_wall = JOB9_WALL if job_id == JOB9 or job_id in NEXT_WAVE else WALL
    prior_version = decision.get('approved_prior_kernel_version')
    if (not bundle_sha256 or not git_head or not plan_sha256 or
            job_id not in canonical or not report_sha256 or
            decision.get('status') != 'OWNER_APPROVED_D5_B' or
            decision.get('owner_decision_reference') in (None, '') or
            decision.get('approved_source_bundle_sha256') != bundle_sha256 or
            decision.get('approved_git_head') != git_head or
            decision.get('approved_plan_sha256') != plan_sha256 or
            decision.get('approved_job_id') != job_id or
            decision.get('approved_kernel_id') != expected_kernel or
            decision.get('approved_input_sha256') != expected or
            decision.get('approved_input_versions') != expected_versions or
            decision.get('approved_input_sources') != expected_sources or
            decision.get('approved_prior_kernel_id') != previous or
            (prior_version is not None if previous is None else
             type(prior_version) is not int or prior_version < 1) or
            decision.get('approved_device') != 'cuda:0' or
            decision.get('approved_gpu') != 'Tesla T4' or
            decision.get('approved_job_count') != 12 or
            decision.get('approved_new_forward_attempts') != (
                1 if recovery_receipt_sha256 else canonical[job_id]['max_new_forwards']) or
            decision.get('approved_d5_total_new_forwards') != 71 or
            decision.get('d4_consumed_forwards') != 2 or
            decision.get('phase_e_reserved_forwards') != 27 or
            (job_id == JOB9 or job_id in NEXT_WAVE) and (
                decision.get('approved_forward_accounting_policy') !=
                'scheduled_100_attempts_separate_no_hard_cap' or
                decision.get('owner_forward_accounting_reference') in (None, '')) or
            (job_id not in FINAL_WAVE and decision.get('approved_wall_budget_s') != expected_wall) or
            (not completion_policy and decision.get('approved_job_wall_cap_s') != (
                RECOVERY_CAP_S if recovery_receipt_sha256 else canonical[job_id]['max_wall_s'])) or
            decision.get('approved_phase_caps_s') != PHASE_CAPS_S or
            (decision.get('approved_quota_plan_s') !=
             (None if completion_policy else 104400)) or
            decision.get('approved_session_limit_s') != 43200 or
            decision.get('failed_forward_counts') is not True or
            decision.get('retry_policy') != 'none' or
            decision.get('holdout_access') is not False or
            decision.get('quality_evaluation') is not (canonical[job_id]['repetition'] == 1) or
            decision.get('output_policy') != 'private_fresh_output_independent_hash_verification' or
            type(decision.get('min_host_available_bytes')) is not int or
            decision['min_host_available_bytes'] < 6 * 1024**3 or
            type(decision.get('min_disk_free_bytes')) is not int or
            decision['min_disk_free_bytes'] < 10 * 1024**3 or
            decision.get('min_gpu_free_fraction') != .30):
        raise PermissionError('D5 blocked: Owner approval does not match exact package, job or budget')
    if completion_policy:
        if job_id in FINAL_WAVE:
            planned = decision.get('approved_parallel_job_planned_s')
            quota_s = decision.get('approved_current_quota_s')
            margin_s = decision.get('approved_quota_safety_margin_s')
            prior = (prior_version, decision.get('prior_receipt_sha256'),
                     decision.get('approved_prior_source_bundle_sha256'))
            expected_prior = FINAL_PRIORS.get(job_id)
            authorized_jobs = ({'d5-r2-j4', 'd5-r3-j3'} if job_id != 'd5-r3-j4'
                               else {'d5-r3-j4'})
            if (decision.get('approved_research_time_policy') !=
                    'planning_estimate_no_cumulative_stop' or
                    decision.get('phase_caps_are_soft') is not True or
                    decision.get('approved_job_wall_cap_s') != 43200 or
                    decision.get('approved_session_limit_s') != 43200 or
                    not isinstance(planned, dict) or set(planned) != authorized_jobs or
                    any(type(value) is not int or not 0 < value <= 43200
                        for value in planned.values()) or
                    type(quota_s) is not int or type(margin_s) is not int or
                    margin_s < 3600 or quota_s < sum(planned.values()) + margin_s or
                    (expected_prior is not None and prior != expected_prior) or
                    (expected_prior is None and (prior_version is None or
                     any(not isinstance(value, str) or len(value) != 64
                         for value in prior[1:])))):
                raise PermissionError('D5 final-wave provenance, quota or platform gate mismatch')
            return decision
        planned = decision.get('approved_parallel_job_planned_s')
        historical_s = decision.get('approved_historical_charged_s')
        future_s = decision.get('approved_future_d5_reserve_s')
        quota_s = decision.get('approved_current_quota_s')
        margin_s = decision.get('approved_quota_safety_margin_s')
        time_waiver = job_id in CURRENT_PAIR and decision.get('owner_time_gate_waiver') is True
        planned_jobs = (EARLIER_PAIR if job_id in EARLIER_PAIR else
                        CURRENT_PAIR if job_id in CURRENT_PAIR else
                        CURRENT_PAIR | {JOB9} if job_id == JOB9 else NEXT_WAVE)
        required_quota_s = (planned.get(JOB9, 0) if job_id == JOB9 else
                            sum(planned.values())) if isinstance(planned, dict) else 0
        if (decision.get('phase_caps_are_soft') is not True or
                decision.get('approved_research_total_s') != expected_wall['research_total'] or
                ((job_id == JOB9 or job_id in NEXT_WAVE) and
                 decision.get('owner_research_cap_extension_reference') in (None, '')) or
                decision.get('approved_phase_e_time_reserve_s') != 32400 or
                decision.get('approved_job_wall_cap_s') != 43200 or
                not isinstance(planned, dict) or
                set(planned) != planned_jobs or
                any(type(v) is not int or not 0 < v <= 43200
                    for v in planned.values()) or
                type(historical_s) is not int or historical_s < (
                    10475 if job_id in EARLIER_PAIR else
                    44326 if job_id in NEXT_WAVE else 24137) or
                type(future_s) is not int or future_s < 0 or
                type(margin_s) is not int or margin_s < 3600 or
                (time_waiver and (
                    decision.get('owner_time_gate_waiver_reference') in (None, '') or
                    quota_s is not None or
                    decision.get('approved_future_quota_shortfall_s') is not None)) or
                (not time_waiver and (
                    (job_id not in NEXT_WAVE and
                     historical_s + sum(planned.values()) + future_s + 32400 >
                     expected_wall['research_total']) or
                    type(quota_s) is not int or quota_s <= 0 or
                    quota_s < required_quota_s + margin_s or
                    (decision.get('approved_future_quota_shortfall_s') is not None
                     if job_id == JOB9 else
                     decision.get('approved_future_quota_shortfall_s') != max(
                         0, sum(planned.values()) + future_s + 32400 - quota_s)))) or
                (job_id == 'd5-r1-j2' and (
                    prior_version != 3 or
                    decision.get('prior_receipt_sha256') != JOB1_RECEIPT_SHA256 or
                    decision.get('approved_prior_source_bundle_sha256') != JOB1_SOURCE_SHA256)) or
                (job_id == 'd5-r2-j1' and (
                    decision.get('prior_receipt_sha256') is not None or
                    decision.get('approved_prior_source_bundle_sha256') is not None)) or
                (job_id in CURRENT_PAIR and (
                    prior_version != 1 or
                    decision.get('prior_receipt_sha256') != CURRENT_PRIOR_RECEIPTS[job_id] or
                    decision.get('approved_prior_source_bundle_sha256') !=
                        JOB2_JOB5_SOURCE_SHA256)) or
                (job_id == JOB9 and (
                    decision.get('owner_time_gate_waiver') is True or
                    decision.get('prior_receipt_sha256') is not None or
                    decision.get('approved_prior_source_bundle_sha256') is not None)) or
                (job_id in NEXT_WAVE and (
                    (prior_version, decision.get('prior_receipt_sha256'),
                     decision.get('approved_prior_source_bundle_sha256')) !=
                    NEXT_PRIORS[job_id] or
                    decision.get('owner_time_gate_waiver') is True or
                    decision.get('approved_research_time_policy') !=
                        'planning_estimate_no_cumulative_stop' or
                    decision.get('owner_research_time_policy_reference') in (None, '')))):
            raise PermissionError('D5 completion policy or shared research budget mismatch')
    if recovery_receipt_sha256 and (job_id != 'd5-r1-j1' or
            decision.get('approved_recovery_receipt_sha256') != recovery_receipt_sha256 or
            decision.get('approved_recovery_source_bundle_sha256') !=
                'db9ef243c54d58e9358ece0528886d2fefc1186b516d724ceb533640cfcf3003' or
            decision.get('approved_recovery_forward_attempts_consumed') != 4 or
            decision.get('approved_recovery_extension_s') != RECOVERY_CAP_S or
            decision.get('approved_recovery_max_submissions') != 2):
        raise PermissionError('D5 recovery approval mismatch')
    return decision


def _find(name: str, sha256: str) -> Path:
    return _unique_file(name, sha256)


def _d4(report_sha256: str) -> dict:
    report_path = _find('report.json', report_sha256)
    snapshot_manifest = _find('manifest.json', D4_HASHES['snapshot_manifest'])
    p0_manifest = _find('manifest.json', D4_HASHES['p0_manifest'])
    s1_manifest = _find('manifest.json', D4_HASHES['s1_manifest'])
    if (file_sha256(p0_manifest.parent / 'embeddings.pt') != D4_HASHES['p0_tensor'] or
            file_sha256(s1_manifest.parent / 'embeddings.pt') != D4_HASHES['s1_tensor']):
        raise ValueError('D4 cache payload SHA mismatch')
    snapshot = json.loads(snapshot_manifest.read_text(encoding='utf-8'))
    load_projection_snapshot(snapshot_manifest.parent,
        expected_mapping=snapshot['mapping_sha256'], expected_version=1,
        expected_boundary=1609459200, expected_source=snapshot['source_sha256'],
        materialize=False)
    for manifest_path, key in ((p0_manifest, 'p0_manifest'),
                               (s1_manifest, 's1_manifest')):
        identity = json.loads(manifest_path.read_text(encoding='utf-8'))['identity']
        load_verified(manifest_path.parent, identity,
                      expected_manifest_sha256=D4_HASHES[key])
    return dict(report_path=str(report_path), report_sha256=report_sha256,
        report=json.loads(report_path.read_text(encoding='utf-8')),
        snapshot=str(snapshot_manifest.parent),
        snapshot_manifest_sha256=D4_HASHES['snapshot_manifest'],
        s1=str(s1_manifest.parent), s1_manifest_sha256=D4_HASHES['s1_manifest'],
        p0=str(p0_manifest.parent), p0_manifest_sha256=D4_HASHES['p0_manifest'],
        p0_identity=json.loads(p0_manifest.read_text(encoding='utf-8'))['identity'])


def _verified_inputs(report_sha: str):
    selection = json.loads(SELECTION.read_text(encoding='utf-8'))
    inputs = verify_inputs()
    if (inputs['canonical_sha256'] != selection['canonical_source_sha256'] or
            file_sha256(Path(inputs['cohort_path']) / 'manifest.json') !=
            selection['cohort_manifest_sha256']):
        raise ValueError('Canonical/cohort input SHA mismatch')
    g0_manifest = _find('manifest.json', selection['g0_snapshot_manifest_sha256'])
    c0_path = _find('candidate_1500.pt', selection['checkpoint']['sha256'])
    checkpoint = _c0(selection, c0_path, g0_manifest.parent)
    d4 = _d4(report_sha)
    with (SELECTION.parents[2] / 'results/goal04_protocol/development-only.csv').open(
            newline='', encoding='utf-8') as stream:
        counts_audit = {row['window']: row for row in csv.DictReader(stream)}
    if len(counts_audit) != 24:
        raise ValueError('Development-only audit source changed')
    return inputs, checkpoint, d4, counts_audit


def _execute_segment(decision: dict, start: float, job_id: str,
                     report_sha: str) -> tuple[dict, float]:
    recovery_sha = os.environ.get('GOAL04_D5_RECOVERY_RECEIPT_SHA256')
    cap = decision['approved_job_wall_cap_s']
    input_tick = time.monotonic()
    input_phase_limit = cap if job_id in COMPLETION_JOBS else 900
    with _deadline({'max_wall_s': cap}, start, input_phase_limit):
        inputs, checkpoint, d4, counts_audit = _verified_inputs(report_sha)
        recovery_root = _find('receipt.json', recovery_sha).parent if recovery_sha else None
    input_verification_s = time.monotonic() - input_tick
    prior = decision.get('prior_receipt_sha256')
    plan = {s['job_id']: s for s in segments()}[job_id]
    if job_id.endswith('-j1'):
        if prior is not None:
            raise ValueError('First segment has no prior receipt')
        prior_path = None
    else:
        if not prior or not isinstance(prior, str):
            raise ValueError('Subsequent segment needs a prior receipt SHA')
        prior_path = _find('receipt.json', prior)
    if recovery_sha and file_sha256(recovery_root / 'receipt.json') != recovery_sha:
        raise ValueError('Recovery receipt archive mismatch')
    def resource_guard():
        free, total = torch.cuda.mem_get_info(0)
        if (available_ram() < decision['min_host_available_bytes'] or
                shutil.disk_usage(OUTPUT.parent).free < decision['min_disk_free_bytes'] or
                free / total < decision['min_gpu_free_fraction']):
            raise MemoryError('D5 resource stop threshold reached')
    with _deadline({'max_wall_s': cap}, start, cap):
        result = run_segment(plan, cohort=Path(inputs['cohort_path']),
            events=Path(inputs['canonical_path']), checkpoint=checkpoint,
            p0_path=Path(d4['p0']), p0_identity=d4['p0_identity'],
            p0_manifest_sha256=d4['p0_manifest_sha256'],
            output=OUTPUT, device='cuda:0', d4=d4,
            prior_receipt=prior_path, prior_sha256=prior,
            prior_source_bundle_sha256=decision.get('approved_prior_source_bundle_sha256'),
            source_bundle_sha256=os.environ['GOAL04_D5_BUNDLE_SHA256'],
            resource_guard=resource_guard, counts_audit=counts_audit,
            recovery_root=recovery_root, recovery_receipt_sha256=recovery_sha,
            recovery_source_bundle_sha256=decision.get('approved_recovery_source_bundle_sha256'))
    return result, input_verification_s


def run() -> dict:
    start = time.monotonic()
    job_id = os.environ.get('GOAL04_D5_JOB_ID')
    report_sha = os.environ.get('GOAL04_D5_D4_REPORT_SHA256')
    decision = approval_gate(bundle_sha256=os.environ.get('GOAL04_D5_BUNDLE_SHA256'),
        git_head=os.environ.get('GOAL04_D5_GIT_HEAD'), job_id=job_id,
        plan_sha256=os.environ.get('GOAL04_D5_PLAN_SHA256'), report_sha256=report_sha,
        recovery_receipt_sha256=os.environ.get('GOAL04_D5_RECOVERY_RECEIPT_SHA256'))
    if (not torch.cuda.is_available() or torch.cuda.device_count() < 1 or
            torch.cuda.current_device() != 0 or
            torch.cuda.get_device_name(0) != 'Tesla T4'):
        raise ValueError('D5 requires Tesla T4 at cuda:0')
    if (sys.version.split()[0] != '3.13.16' or
            str(torch.__version__) != '2.11.0+cu130' or
            torch.version.cuda != '13.0' or duckdb.__version__ != '1.3.2'):
        raise ValueError('D5 runtime differs from D4 cache environment')
    free, total = torch.cuda.mem_get_info(0)
    if (available_ram() < decision['min_host_available_bytes'] or
            shutil.disk_usage(OUTPUT.parent).free < decision['min_disk_free_bytes'] or
            free / total < decision['min_gpu_free_fraction']):
        raise MemoryError('D5 initial resource threshold not met')
    with PreflightSampler(interval=.01, device='cuda:0', spill_dir=OUTPUT / 'spill') as sampler:
        result, input_verification_s = _execute_segment(decision, start, job_id,
                                                        report_sha)
    resources = sampler.record()
    resources['input_verification_s'] = input_verification_s
    resources['performance_warnings'] = ([dict(phase='input_verification',
        elapsed_s=input_verification_s,
        threshold_s=PHASE_CAPS_S['input_verification'])]
        if job_id in COMPLETION_JOBS and
           input_verification_s > PHASE_CAPS_S['input_verification'] else [])
    resources['runner_total_elapsed_s'] = time.monotonic() - start
    resources['gpu_utilization_percent'] = None
    resources['gpu_utilization_unavailable_reason'] = 'No calibrated GPU utilization telemetry'
    cap = decision['approved_job_wall_cap_s']
    if sampler.gpu_error or sampler.spill_error or resources['runner_total_elapsed_s'] > cap:
        result['status'] = 'INCOMPLETE'
        result['error'] = (sampler.gpu_error or sampler.spill_error or
                           'D5 total job wall cap exceeded')
        _atomic_json(OUTPUT / 'journal.json', result)
    _atomic_json(OUTPUT / 'resources.json', resources)
    receipt_path = OUTPUT / 'receipt.json'
    receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
    receipt['status'] = result['status']
    receipt['journal_sha256'] = file_sha256(OUTPUT / 'journal.json')
    receipt['resources_sha256'] = file_sha256(OUTPUT / 'resources.json')
    _atomic_json(receipt_path, receipt)
    return result


if __name__ == '__main__':
    try:
        result = run()
    except Exception as exc:
        print(json.dumps({'status': 'INCOMPLETE', 'error': f'{type(exc).__name__}: {exc}'}))
        raise
    print(json.dumps({'status': result['status'], 'job_id': result['job_id'],
                      'forward_attempts': result['forward_attempts']}))
    raise SystemExit(0 if result['status'] == 'COMPLETE' else 1)
