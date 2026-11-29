"""Prepare an auditable development lock from verified D5 outputs; no model calls."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from src.artifacts import file_sha256
from src.benchmarking.goal04_development import _atomic_json, segments


def prepare(inputs: dict[str, Path], summary_dir: Path, ledger_path: Path,
            package_dir: Path, protocol_path: Path, output: Path) -> dict:
    summary_dir, package_dir = Path(summary_dir), Path(package_dir)
    summary = json.loads((summary_dir / 'summary.json').read_text(encoding='utf-8'))
    ledger = json.loads(Path(ledger_path).read_text(encoding='utf-8'))
    package = json.loads((package_dir / 'package-manifest.json').read_text(encoding='utf-8'))
    plan = package['jobs']
    canonical_sha = hashlib.sha256(json.dumps(plan, sort_keys=True,
        separators=(',', ':')).encode()).hexdigest()
    if (summary['status'] != 'COMPLETE_DEVELOPMENT_VERIFIED' or
            set(inputs) != {item['job_id'] for item in plan} or
            canonical_sha != package['plan_sha256'] or
            summary['quality_strategy_windows'] != 72 or
            summary['serving_strategy_windows'] != 216 or
            summary['d5_new_forward_attempts'] != 71 or
            summary['phase_e_reserved_forwards'] != 27 or
            ledger['accepted_scheduled_forwards'] != 73 or
            ledger['optimizer_updates'] != 0):
        raise ValueError('Development lock inputs are incomplete or inconsistent')
    accepted = [dict(slot_id='d4-p0', b=1577836800, source='D4_v5'),
                dict(slot_id='r1-b1', b=1609459200, source='D4_v5')]
    terminal = {}
    for item in plan:
        job = item['job_id']
        root = Path(inputs[job])
        receipt_path, journal_path = root / 'receipt.json', root / 'journal.json'
        receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
        journal = json.loads(journal_path.read_text(encoding='utf-8'))
        if (receipt['status'] != 'COMPLETE' or journal['status'] != 'COMPLETE' or
                file_sha256(receipt_path) != summary['segment_receipts_sha256'][job] or
                file_sha256(journal_path) != receipt['journal_sha256'] or
                journal['source_bundle_sha256'] != summary['source_bundle_sha256_by_job'][job] or
                journal['optimizer_updates'] != 0):
            raise ValueError(f'Changed accepted output: {job}')
        for slot in journal['slots']:
            if slot['status'] == 'COMPLETE':
                accepted.append(dict(slot_id=slot['slot_id'], b=slot['b'],
                    source=job, cache_manifest_sha256=slot['cache_manifest_sha256'],
                    receipt_sha256=summary['segment_receipts_sha256'][job]))
        if job.endswith('-j4'):
            rep = item['repetition']
            if journal['terminal_replay']['observed_before_ts'] != 1672531200:
                raise ValueError(f'Terminal replay cutoff mismatch: {job}')
            terminal[str(rep)] = dict(job_id=job,
                receipt_sha256=summary['segment_receipts_sha256'][job],
                replay_database_sha256=file_sha256(root / 'replay.duckdb'),
                snapshot_24_manifest_sha256=file_sha256(root / 'snapshot-24/manifest.json'),
                terminal_replay=journal['terminal_replay'])
    if (len(accepted) != len({x['slot_id'] for x in accepted}) or
            len(accepted) != 73 or set(terminal) != {'1', '2', '3'} or
            ledger['accepted_slots'] != [item['slot_id'] for item in accepted]):
        raise ValueError('Accepted slot or terminal replay ledger mismatch')
    artifacts = {name: file_sha256(summary_dir / name) for name in (
        'summary.json', 'monthly-quality.csv', 'monthly-coverage.csv',
        'paired-comparisons.csv', 'bootstrap-confidence-intervals.json',
        'resource-costs.csv')}
    result = dict(schema='goal04_d5_development_lock_v1',
        status='PREPARED_FOR_OWNER_REVIEW', scientific_split='development_2021_2022_only',
        git_head=package['git_head'], protocol_sha256=file_sha256(protocol_path),
        execution_plan_canonical_json_sha256=canonical_sha,
        execution_plan_raw_file_sha256=file_sha256(package_dir / 'execution-plan.json'),
        frozen_input_sha256=package['input_sha256'],
        source_bundle_sha256_by_job=summary['source_bundle_sha256_by_job'],
        accepted_scheduled_forwards=73, phase_e_reserved_scheduled_forwards=27,
        optimizer_updates=0, accepted_slots=accepted,
        attempt_ledger_sha256=file_sha256(ledger_path),
        uncertain_attempts=ledger['uncertain_attempts'],
        technical_recovery_attempts=ledger['technical_recovery_attempts'],
        summary_artifact_sha256=artifacts, terminal_by_repetition=terminal,
        timing_caveats=['D4 inherited first boundary has mixed setup timing',
            'Job 1 quality and serving records span v2 and v3 execution',
            'Job 8 scientific output is v2; v3 recovery repairs only terminal telemetry status',
            'Concurrent jobs have overlapping wall intervals',
            'Job 10 used a separate collaborator environment',
            'GPU utilization telemetry unavailable; sampler may miss short peaks'],
        holdout_quality_accessed=False, phase_e_executed=False)
    _atomic_json(output, result)
    if json.loads(Path(output).read_text(encoding='utf-8')) != result:
        raise ValueError('Development lock write verification failed')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--inputs-json', type=Path, required=True)
    parser.add_argument('--summary-dir', type=Path, required=True)
    parser.add_argument('--ledger', type=Path, required=True)
    parser.add_argument('--package-dir', type=Path, required=True)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    paths = {key: Path(value) for key, value in json.loads(
        args.inputs_json.read_text(encoding='utf-8')).items()}
    result = prepare(paths, args.summary_dir, args.ledger, args.package_dir,
                     args.protocol, args.output)
    print(json.dumps({'status': result['status'],
                      'accepted_slots': len(result['accepted_slots'])}))
