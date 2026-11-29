"""Lock verified Phase E outputs without altering the frozen D5 evidence."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.artifacts import file_sha256
from src.benchmarking.goal04_development import _atomic_json, holdout_segments


ROOT = Path(__file__).resolve().parents[1]
LOCK_SHA = '281c519701b88eb09ba60119c46e20803f937e20b43e3328ce84a295a1d39c92'
SOURCE_SHA = '80cb33ea12405cd722a65c929b3ccf03edb8e8ab27c72c107603e893644f96dd'
ARTIFACTS = ('monthly-quality.csv', 'monthly-coverage.csv',
    'paired-comparisons.csv', 'resource-costs.csv',
    'bootstrap-confidence-intervals.json', 'summary.json')


def lock(summary_dir: Path, meta_dir: Path, package_dir: Path) -> dict:
    summary_dir, meta_dir, package_dir = map(Path,
        (summary_dir, meta_dir, package_dir))
    d5_path = ROOT / 'results/goal04_d5/meta/development-lock.json'
    d5_ledger_path = ROOT / 'results/goal04_d5/meta/forward-ledger-development-final.json'
    acceptance_path = meta_dir / 'development-acceptance.json'
    canceled_path = meta_dir / 'canceled-v1-evidence.json'
    if file_sha256(d5_path) != LOCK_SHA:
        raise ValueError('D5 lock changed')
    d5 = json.loads(d5_path.read_text(encoding='utf-8'))
    if file_sha256(d5_ledger_path) != d5['attempt_ledger_sha256']:
        raise ValueError('D5 forward ledger changed')
    acceptance = json.loads(acceptance_path.read_text(encoding='utf-8'))
    if (acceptance['status'] != 'OWNER_ACCEPTED_D5_FOR_PHASE_E' or
            acceptance['development_lock_sha256'] != LOCK_SHA or
            file_sha256(ROOT / 'docs/current/experiment-protocol.md') !=
            d5['protocol_sha256']):
        raise ValueError('Frozen protocol or D5 acceptance changed')
    package = json.loads((package_dir / 'package-manifest.json').read_text(
        encoding='utf-8'))
    if (package['source_bundle_sha256'] != SOURCE_SHA or
            file_sha256(package_dir / 'source-bundle.zip') !=
            package['source_bundle_sha256'] or
            package['execution_plan_sha256'] !=
            'baf9b064afccd6843fca44a7c0d12c2313c735b371d1d7915e72416cb066d094'):
        raise ValueError('Approved Phase E source or plan changed')
    summary = json.loads((summary_dir / 'summary.json').read_text(encoding='utf-8'))
    if (summary['status'] != 'COMPLETE_HOLDOUT_VERIFIED' or
            summary['development_lock_sha256'] != LOCK_SHA or
            summary['development_acceptance_sha256'] != file_sha256(acceptance_path) or
            summary['holdout_boundaries'] != 27 or
            summary['serving_strategy_windows'] != 81 or
            summary['quality_strategy_windows'] != 27 or
            summary['new_s1_forwards'] != 27 or
            summary['cumulative_scheduled_forwards'] != 100 or
            summary['optimizer_updates'] != 0 or
            summary['bootstrap']['replicates'] != 2000 or
            summary['bootstrap']['seed'] != 7):
        raise ValueError('Phase E summary incomplete')
    canceled = json.loads(canceled_path.read_text(encoding='utf-8'))
    if (canceled['status'] != 'FORWARD_ATTEMPTS_UNCERTAIN' or
            len(canceled['versions']) != 3 or
            any(x['possible_forward_attempts'] != [0, 9] or
                x['observed_forward_attempts'] is not None
                for x in canceled['versions'])):
        raise ValueError('Canceled versions have been silently discounted')
    jobs = {}
    slots = []
    for item in holdout_segments():
        job_id = item['job_id']
        path = meta_dir / f'{job_id}-verification.json'
        evidence = json.loads(path.read_text(encoding='utf-8'))
        receipt_sha = summary['accepted_receipts_sha256'][job_id]
        if (evidence['status'] != 'PASS' or evidence['job_id'] != job_id or
                evidence['receipt_sha256'] != receipt_sha or
                evidence['source_bundle_sha256'] != package['source_bundle_sha256'] or
                evidence['completed_windows'] != 9 or
                evidence['new_s1_forwards'] != 9 or
                evidence['optimizer_updates'] != 0 or len(evidence['windows']) != 9):
            raise ValueError(f'Phase E job verifier incomplete: {job_id}')
        jobs[job_id] = dict(verifier_sha256=file_sha256(path),
            receipt_sha256=receipt_sha,
            replay_database_sha256=evidence['replay_database_sha256'])
        for index, row in enumerate(evidence['windows'], 25):
            if row['b'] != item['windows'][index-25][0]:
                raise ValueError('Phase E slot boundary changed')
            slots.append(dict(slot_id=f'r{item["repetition"]}-b{index}',
                b=row['b'], receipt_sha256=receipt_sha,
                cache_manifest_sha256=row['cache_manifest_sha256']))
    quality_path = meta_dir / 'e-r1-j1-quality-verification.json'
    quality = json.loads(quality_path.read_text(encoding='utf-8'))
    if (quality['status'] != 'PASS' or quality['windows'] != 9 or
            quality['strategy_windows'] != 27 or
            quality['receipt_sha256'] != jobs['e-r1-j1']['receipt_sha256'] or
            quality['per_user_strategy_rows'] != summary['quality_per_user_rows']):
        raise ValueError('Independent holdout metric verification incomplete')
    if len(slots) != 27 or len({s['slot_id'] for s in slots}) != 27:
        raise ValueError('Phase E scheduled slots duplicated')
    artifact_hashes = {name: file_sha256(summary_dir / name) for name in ARTIFACTS}
    ledger = dict(schema='goal04_e_forward_ledger_v1',
        status='VERIFIED', d5_ledger_sha256=file_sha256(d5_ledger_path),
        d5_accepted_scheduled_forwards=73, e_accepted_scheduled_forwards=27,
        cumulative_accepted_scheduled_forwards=100, optimizer_updates=0,
        e_accepted_slots=slots,
        e_canceled_uncertain_attempts_sha256=file_sha256(canceled_path),
        e_canceled_uncertain_version_count=3,
        historical_d5_uncertain_version_count=len(d5['uncertain_attempts']),
        physical_attempts_above_scheduled_not_assumed_zero=True)
    ledger_path = meta_dir / 'forward-ledger-final.json'
    final_path = meta_dir / 'final-lock.json'
    if ledger_path.exists() or final_path.exists():
        raise FileExistsError('Phase E ledger/lock already exists')
    _atomic_json(ledger_path, ledger)
    final = dict(schema='goal04_e_final_lock_v1',
        status='PREPARED_FOR_OWNER_REVIEW',
        development_lock_sha256=LOCK_SHA,
        development_acceptance_sha256=file_sha256(acceptance_path),
        protocol_sha256=d5['protocol_sha256'],
        frozen_input_sha256=d5['frozen_input_sha256'],
        package_manifest_sha256=file_sha256(package_dir / 'package-manifest.json'),
        source_bundle_sha256=package['source_bundle_sha256'],
        execution_plan_canonical_sha256=package['execution_plan_sha256'],
        execution_plan_raw_sha256=file_sha256(package_dir / 'execution-plan.json'),
        summary_artifact_sha256=artifact_hashes,
        forward_ledger_sha256=file_sha256(ledger_path),
        independent_quality_verification_sha256=file_sha256(quality_path),
        accepted_jobs=jobs, accepted_scheduled_forwards=100,
        phase_e_new_s1_forwards=27, optimizer_updates=0,
        october_2023_quality_windows=0)
    _atomic_json(final_path, final)
    return final


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--summary-dir', type=Path, required=True)
    parser.add_argument('--meta-dir', type=Path, required=True)
    parser.add_argument('--package-dir', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(lock(args.summary_dir, args.meta_dir, args.package_dir),
                     sort_keys=True))
