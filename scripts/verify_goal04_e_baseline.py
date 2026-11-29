"""Verify frozen D5 evidence and record Owner acceptance before Phase E quality access."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import duckdb

from scripts.kaggle_d4_runner import _c0
from src.artifacts import file_sha256
from src.graph.model_replay import load_projection_snapshot
from src.models.refresh_cache import load_verified


ROOT = Path(__file__).resolve().parents[1]
LOCK_SHA = '281c519701b88eb09ba60119c46e20803f937e20b43e3328ce84a295a1d39c92'
INPUTS = ROOT / 'data/processed/goal04_d5_job9_input_dataset_v1'
D4 = ROOT / 'data/processed/goal04_d4_v5_review/goal04_d4'
PLAN = ROOT / 'data/processed/goal04_d5_final_wave_package_v1/execution-plan.json'
META = ROOT / 'results/goal04_d5/meta'
SUMMARY = ROOT / 'results/goal04_d5/summary'


def checked(path: Path, expected: str) -> str:
    actual = file_sha256(path)
    if actual != expected:
        raise ValueError(f'Frozen artifact changed: {path}')
    return actual


def verify() -> dict:
    lock_path = META / 'development-lock.json'
    checked(lock_path, LOCK_SHA)
    lock = json.loads(lock_path.read_text(encoding='utf-8'))
    checked(ROOT / 'docs/current/experiment-protocol.md', lock['protocol_sha256'])
    checked(PLAN, lock['execution_plan_raw_file_sha256'])
    plan = json.loads(PLAN.read_text(encoding='utf-8'))
    canonical_plan = hashlib.sha256(json.dumps(plan, sort_keys=True,
        separators=(',', ':')).encode()).hexdigest()
    if canonical_plan != lock['execution_plan_canonical_json_sha256']:
        raise ValueError('D5 execution plan changed')
    for name, digest in lock['summary_artifact_sha256'].items():
        checked(SUMMARY / name, digest)
    checked(META / 'forward-ledger-development-final.json',
            lock['attempt_ledger_sha256'])
    final = json.loads((META / 'development-final-verification.json').read_text(
        encoding='utf-8'))
    ledger = json.loads((META / 'forward-ledger-development-final.json').read_text(
        encoding='utf-8'))
    summary = json.loads((SUMMARY / 'summary.json').read_text(encoding='utf-8'))
    bootstrap = json.loads((SUMMARY / 'bootstrap-confidence-intervals.json').read_text(
        encoding='utf-8'))
    if (final['lock_sha256'] != LOCK_SHA or
            final['status'] != 'PHASE_D5_DEVELOPMENT_READY_FOR_OWNER_REVIEW' or
            final['holdout_quality_accessed'] or final['phase_e_executed'] or
            summary['status'] != 'COMPLETE_DEVELOPMENT_VERIFIED' or
            (final['jobs'], final['repetition_boundaries'],
             final['serving_strategy_windows'], final['quality_strategy_windows'],
             final['quality_per_user_rows'], final['user_windows'],
             final['distinct_users'], final['bootstrap_valid_replicates']) !=
            (12, 72, 216, 72, 64548, 21516, 4727, 2000) or
            len(lock['accepted_slots']) != 73 or
            ledger['accepted_scheduled_forwards'] != 73 or
            ledger['accepted_slots'] != [slot['slot_id'] for slot in lock['accepted_slots']] or
            len(ledger['uncertain_attempts']) != 13 or
            lock['optimizer_updates'] != 0 or ledger['optimizer_updates'] != 0 or
            lock['phase_e_reserved_scheduled_forwards'] != 27 or
            bootstrap['valid_replicates'] != 2000 or
            bootstrap['seed'] != 7):
        raise ValueError('D5 lock, ledger, statistics or verifier disagree')

    frozen = lock['frozen_input_sha256']
    selection = json.loads((ROOT / 'results/goal04_training/selection.json').read_text(
        encoding='utf-8'))
    checkpoint = INPUTS / 'c0/candidate_1500.pt'
    g0 = INPUTS / 'g0/base_snapshot'
    canonical = INPUTS / 'canonical/canonical_32000204.parquet'
    cohort = INPUTS / 'cohort/edges_5000000'
    checked(canonical, frozen['canonical'])
    checked(cohort / 'manifest.json', frozen['cohort_manifest'])
    cohort_manifest = json.loads((cohort / 'manifest.json').read_text(encoding='utf-8'))
    for name in ('nodes', 'edges'):
        checked(cohort / f'{name}.parquet', cohort_manifest[f'{name}_sha256'])
    _c0(selection, checkpoint, g0)  # Verifies C0 config/provenance and full G0 payload.
    checked(D4 / 'report.json', frozen['d4_report'])
    p0 = D4 / 'p0'
    checked(p0 / 'embeddings.pt', frozen['p0_tensor'])
    identity = json.loads((p0 / 'manifest.json').read_text(encoding='utf-8'))['identity']
    load_verified(p0, identity, expected_manifest_sha256=frozen['p0_manifest'])
    checked(D4 / 's1/manifest.json', frozen['s1_manifest'])
    checked(D4 / 's1/embeddings.pt', frozen['s1_tensor'])
    checked(D4 / 'snapshot/manifest.json', frozen['snapshot_manifest'])

    roots = json.loads((META / 'development-finalize-inputs.json').read_text(
        encoding='utf-8'))
    expected_jobs = {item['job_id'] for item in plan}
    if set(roots) != expected_jobs or len(expected_jobs) != 12:
        raise ValueError('D5 job inventory changed')
    jobs_by_id = {item['job_id']: item for item in plan}
    for job, rel in roots.items():
        folder = ROOT / rel
        checked(folder / 'receipt.json', final['receipts_sha256'][job])
        receipt = json.loads((folder / 'receipt.json').read_text(encoding='utf-8'))
        checked(folder / 'journal.json', receipt['journal_sha256'])
        checked(folder / 'resources.json', receipt['resources_sha256'])
        journal = json.loads((folder / 'journal.json').read_text(encoding='utf-8'))
        if (receipt['status'] != journal['status'] or receipt['status'] != 'COMPLETE' or
                journal['optimizer_updates'] != 0 or len(journal['completed_windows']) != 6):
            raise ValueError(f'D5 predecessor incomplete: {job}')
        first_month = 1 + (int(job.rsplit('-j', 1)[1]) - 1) * 6
        if [tuple(w) for w in jobs_by_id[job]['windows']] != [
                (done['b'], done['e']) for done in journal['completed_windows']]:
            raise ValueError(f'D5 job calendar changed: {job}')
        for offset, done in enumerate(journal['completed_windows']):
            number = first_month + offset
            row = folder / f'window-{number}.json'
            checked(row, done['row_sha256'])
            if journal['repetition'] == 1:
                payload = json.loads(row.read_text(encoding='utf-8'))
                checked(folder / f'quality-{number}.json', payload['quality_sha256'])

    terminal_sha = {}
    for rep, anchor in lock['terminal_by_repetition'].items():
        folder = ROOT / roots[anchor['job_id']]
        checked(folder / 'receipt.json', anchor['receipt_sha256'])
        checked(folder / 'replay.duckdb', anchor['replay_database_sha256'])
        with duckdb.connect(str(folder / 'replay.duckdb'), read_only=True) as con:
            actual = json.loads(con.execute(
                'SELECT payload FROM versions ORDER BY version DESC LIMIT 1').fetchone()[0])
        if actual != anchor['terminal_replay']:
            raise ValueError(f'Terminal replay database differs: repetition {rep}')
        snapshot = folder / 'snapshot-24'
        checked(snapshot / 'manifest.json', anchor['snapshot_24_manifest_sha256'])
        manifest, _, _ = load_projection_snapshot(snapshot,
            expected_mapping=actual['mapping_sha256'], expected_version=24,
            expected_boundary=1669852800, expected_source=frozen['canonical'],
            materialize=False)
        journal = json.loads((folder / 'journal.json').read_text(encoding='utf-8'))
        if (manifest['edges_sha256'] != json.loads((folder / 'window-24.json').read_text(
                encoding='utf-8'))['edges_sha256'] or
                journal['slots'][-1]['snapshot_manifest_sha256'] !=
                anchor['snapshot_24_manifest_sha256'] or
                actual['projection_version'] != 25 or
                actual['observed_before_ts'] != 1672531200 or
                actual['canonical_watermark_event_id'] != 31206149 or
                actual['edge_count'] != 5240273):
            raise ValueError(f'D5 terminal identity differs: repetition {rep}')
        terminal_sha[rep] = anchor['receipt_sha256']
    recovery = json.loads((META / 'job8-recovery-v3-independent-verification.json').read_text(
        encoding='utf-8'))
    if (recovery['status'] != 'INDEPENDENTLY_VERIFIED_RECOVERED' or
            recovery['receipt_sha256'] != terminal_sha['2'] or
            recovery['new_forward_attempts'] != 6 or
            recovery['resources']['spill_unavailable_reason'] is None):
        raise ValueError('Job 8 recovery provenance changed')
    return dict(schema='goal04_e_d5_owner_acceptance_v1',
                status='OWNER_ACCEPTED_D5_FOR_PHASE_E',
                owner_decision='Phase E goal authorization after D5 lock review',
                accepted_utc=datetime.now(timezone.utc).isoformat(),
                reviewed_baseline_git='e83d11def7e5bc5df4f0335022c0224a6c72f02e',
                development_lock_sha256=LOCK_SHA,
                development_verification_sha256=file_sha256(
                    META / 'development-final-verification.json'),
                protocol_sha256=lock['protocol_sha256'],
                development_plan_canonical_sha256=canonical_plan,
                summary_sha256=lock['summary_artifact_sha256']['summary.json'],
                terminal_receipts_sha256=terminal_sha,
                accepted_scheduled_forwards=73, phase_e_scheduled_forwards=27,
                holdout_quality_accessed_at_acceptance=False,
                optimizer_updates=0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path,
                        default=ROOT / 'results/goal04_e/meta/development-acceptance.json')
    args = parser.parse_args()
    record = verify()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(record, stream, sort_keys=True, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    print(json.dumps(record, sort_keys=True))
