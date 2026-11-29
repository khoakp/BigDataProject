"""Finalize nine frozen holdout windows from independently accepted raw outputs."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from src.artifacts import file_sha256
from src.benchmarking.goal04_development import (_atomic_json,
    holdout_schedule, holdout_segments, verify_development_counts)
from src.evaluation.refresh_results import (aggregate_split,
    bootstrap_holdout, paired_comparisons)
from src.graph.model_replay import load_projection_snapshot
from src.models.refresh_cache import load_verified


ROOT = Path(__file__).resolve().parents[1]
LOCK_SHA = '281c519701b88eb09ba60119c46e20803f937e20b43e3328ce84a295a1d39c92'


def _csv(path: Path, rows: list[dict], fields: tuple[str, ...] = ()) -> None:
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else fields)
        writer.writeheader()
        writer.writerows(rows)


def finalize(accepted: dict, destination: Path) -> dict:
    """accepted[job] has path, receipt_sha256 and source_bundle_sha256."""
    plans = {plan['job_id']: plan for plan in holdout_segments()}
    if set(accepted) != set(plans):
        raise ValueError('Phase E requires all three accepted repetitions')
    lock_path = ROOT / 'results/goal04_d5/meta/development-lock.json'
    acceptance_path = ROOT / 'results/goal04_e/meta/development-acceptance.json'
    if file_sha256(lock_path) != LOCK_SHA:
        raise ValueError('D5 lock changed')
    lock = json.loads(lock_path.read_text(encoding='utf-8'))
    acceptance = json.loads(acceptance_path.read_text(encoding='utf-8'))
    if (acceptance['status'] != 'OWNER_ACCEPTED_D5_FOR_PHASE_E' or
            acceptance['development_lock_sha256'] != LOCK_SHA):
        raise ValueError('D5 acceptance changed')
    p0_manifest_path = (ROOT / 'data/processed/goal04_d4_v5_review/'
                        'goal04_d4/p0/manifest.json')
    if file_sha256(p0_manifest_path) != lock['frozen_input_sha256']['p0_manifest']:
        raise ValueError('Original P0 manifest changed')
    parameter_sha = json.loads(p0_manifest_path.read_text(
        encoding='utf-8'))['parameter_before']
    with (ROOT / 'results/goal04_protocol/monthly.csv').open(
            newline='', encoding='utf-8') as stream:
        counts = {row['window']: row for row in csv.DictReader(stream)
                  if '2023-01' <= row['window'] <= '2023-09'}
    if len(counts) != 9:
        raise ValueError('Nine-window count audit unavailable')

    rows, quality_rows, per_user, coverages, resources = {}, [], [], [], {}
    terminal = {}
    for job, plan in plans.items():
        evidence = accepted[job]
        root = Path(evidence['path'])
        receipt_path, journal_path = root / 'receipt.json', root / 'journal.json'
        if file_sha256(receipt_path) != evidence['receipt_sha256']:
            raise ValueError(f'Accepted Phase E receipt changed: {job}')
        receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
        journal = json.loads(journal_path.read_text(encoding='utf-8'))
        resources_path = root / 'resources.json'
        if (receipt['journal_sha256'] != file_sha256(journal_path) or
                receipt['resources_sha256'] != file_sha256(resources_path) or
                receipt['status'] != journal['status'] or receipt['status'] != 'COMPLETE' or
                receipt['job_id'] != journal['job_id'] or receipt['job_id'] != job or
                journal['repetition'] != plan['repetition'] or
                journal['source_bundle_sha256'] != evidence['source_bundle_sha256'] or
                receipt['source_bundle_sha256'] != evidence['source_bundle_sha256'] or
                journal['checkpoint_sha256'] != lock['frozen_input_sha256']['c0'] or
                journal['source_sha256'] != lock['frozen_input_sha256']['canonical'] or
                journal['p0_manifest_sha256'] != lock['frozen_input_sha256']['p0_manifest'] or
                journal['prior_receipt_sha256'] !=
                    lock['terminal_by_repetition'][str(plan['repetition'])]['receipt_sha256'] or
                journal['forward_attempts'] != 9 or
                journal['actual_model_calls'] != 9 or
                journal['optimizer_updates'] != 0 or
                len(journal['completed_windows']) != 9 or
                len(journal['slots']) != 9):
            raise ValueError(f'Phase E job incomplete or incompatible: {job}')
        resources[job] = json.loads(resources_path.read_text(encoding='utf-8'))
        if (resources[job]['min_host_available_ram_bytes'] < 6 * 1024**3 or
                resources[job]['min_disk_free_bytes'] < 10 * 1024**3 or
                resources[job]['gpu_min_free_fraction'] < .30):
            raise ValueError(f'Phase E resource guard failed: {job}')
        terminal[job] = journal['terminal_replay']
        if (terminal[job]['observed_before_ts'] != 1696118400 or
                terminal[job]['projection_version'] != 34):
            raise ValueError(f'Phase E terminal advanced incorrectly: {job}')
        for i, ((b, e), done, slot) in enumerate(zip(plan['windows'],
                journal['completed_windows'], journal['slots']), 25):
            path = root / f'window-{i}.json'
            if (done['b'], done['e'], done['row_sha256']) != (b, e, file_sha256(path)):
                raise ValueError(f'Phase E window record changed: {job}/{i}')
            row = json.loads(path.read_text(encoding='utf-8'))
            if ((row['b'], row['e'], row['replay_version']) != (b, e, i) or
                    set(row['serving']) != {'S0', 'S1', 'S2'} or
                    row['snapshot_manifest_sha256'] != slot['snapshot_manifest_sha256'] or
                    slot['slot_id'] != f'r{plan["repetition"]}-b{i}' or
                    slot['status'] != 'COMPLETE' or slot['b'] != b or
                    slot['replay_version'] != i or
                    row['s1_forward_status'] != 'COMPLETE' or
                    not slot.get('cache_manifest_sha256') or
                    any(record['users'] != row['serving_selected_count'] or
                        not record.get('top20_sha256') or
                        record['status'] not in ('OK', 'NOT_APPLICABLE')
                        for record in row['serving'].values())):
                raise ValueError(f'Phase E fairness or forward slot invalid: {job}/{i}')
            snapshot = root / f'snapshot-{i}'
            cache = root / f's1-{i}'
            if (file_sha256(snapshot / 'manifest.json') !=
                    slot['snapshot_manifest_sha256'] or
                    file_sha256(cache / 'manifest.json') !=
                    slot['cache_manifest_sha256']):
                raise ValueError(f'Phase E manifest changed: {job}/{i}')
            graph, _, _ = load_projection_snapshot(snapshot,
                expected_mapping=lock['terminal_by_repetition'][
                    str(plan['repetition'])]['terminal_replay']['mapping_sha256'],
                expected_version=i, expected_boundary=b,
                expected_source=lock['frozen_input_sha256']['canonical'],
                materialize=False)
            identity = json.loads((cache / 'manifest.json').read_text(
                encoding='utf-8'))['identity']
            _, cache_manifest = load_verified(cache, identity,
                expected_manifest_sha256=slot['cache_manifest_sha256'])
            if (identity['strategy'] != 'S1' or
                    identity['checkpoint_sha256'] != lock['frozen_input_sha256']['c0'] or
                    identity['snapshot_sha256'] != slot['snapshot_manifest_sha256'] or
                    identity['projection_version'] != i or
                    identity['boundary'] != b or
                    identity['repetition'] != plan['repetition'] or
                    identity['mapping_sha256'] != graph['mapping_sha256'] or
                    identity['source_sha256'] != graph['source_sha256'] or
                    identity['edges_sha256'] != graph['edges_sha256'] or
                    identity['degrees_sha256'] != graph['degrees_sha256'] or
                    identity['coo_sha256'] != graph['coo_sha256'] or
                    identity['node_count'] != graph['shape'][0] or
                    identity['dim'] != 64 or identity['layers'] != 3 or
                    identity['dtype'] != 'torch.float32' or
                    identity['device'] != 'cuda:0' or
                    cache_manifest['parameter_before'] != parameter_sha or
                    graph['edge_count'] != row['graph_edges'] or
                    graph['edges_sha256'] != row['edges_sha256'] or
                    graph['degrees_sha256'] != row['degrees_sha256'] or
                    graph['coo_sha256'] != row['coo_sha256'] or
                    graph['canonical_watermark_event_id'] != row['watermark']):
                raise ValueError(f'Phase E S1 provenance differs: {job}/{i}')
            rows[plan['repetition'], b] = row
            if plan['repetition'] == 1:
                quality_path = root / f'quality-{i}.json'
                if row['quality_sha256'] != file_sha256(quality_path):
                    raise ValueError(f'Phase E quality payload changed: {i}')
                quality = json.loads(quality_path.read_text(encoding='utf-8'))
                if quality['coverage'] != row['coverage']:
                    raise ValueError(f'Phase E coverage differs: {i}')
                verify_development_counts(b, quality['coverage'], counts)
                quality_rows.extend(quality['windows'])
                per_user.extend(quality['per_user'])
                coverages.append(quality['coverage'])
            elif row.get('quality_sha256') is not None:
                raise ValueError(f'Quality appeared in serving-only job: {job}')
    if len(rows) != 27 or len(quality_rows) != 27:
        raise ValueError('Phase E window count incomplete')
    for b, _ in holdout_schedule():
        first = rows[1, b]
        for rep in (2, 3):
            other = rows[rep, b]
            for key in ('mapping_sha256', 'catalog_sha256', 'mask_sha256',
                        'serving_selected_sha256', 'serving_pool', 'graph_edges',
                        'edges_sha256', 'degrees_sha256', 'coo_sha256',
                        'watermark', 'replay_version'):
                if first[key] != other[key]:
                    raise ValueError(f'Phase E cross-repetition fairness differs: {key}/{b}')
    for key in ('mapping_sha256', 'source_sha256', 'cohort_manifest_sha256',
                'registry_sha256', 'edges_sha256', 'degrees_sha256', 'edge_count',
                'canonical_watermark_event_id', 'last_canonical_order_key'):
        if len({json.dumps(item[key], sort_keys=True) for item in terminal.values()}) != 1:
            raise ValueError(f'Phase E terminal replay differs: {key}')

    by_window = defaultdict(list)
    for row in per_user:
        if (row['split'] != 'holdout' or not row['full_window'] or
                row['relevant_count'] < 1 or len(row['top20']) > 20 or
                len(row['top20']) != len(set(row['top20']))):
            raise ValueError('Invalid holdout per-user quality row')
        by_window[row['b'], row['e'], row['strategy']].append(row)
    for window in quality_rows:
        users = by_window.pop((window['b'], window['e'], window['strategy']), [])
        if (len(users) != window['eligible_users'] or
                sum(row['relevant_count'] for row in users) != window['eligible_labels']):
            raise ValueError('Phase E quality denominator mismatch')
        for metric in ('recall', 'ndcg'):
            recomputed = (sum(row[f'{metric}_20'] for row in users) / len(users)
                          if users else None)
            stored = window[f'mean_{metric}_20']
            if ((recomputed is None) != (stored is None) or
                    (recomputed is not None and abs(recomputed - stored) > 1e-12)):
                raise ValueError('Phase E per-user mean differs from window')
            window[f'mean_{metric}_20'] = recomputed
    if by_window:
        raise ValueError('Unregistered Phase E per-user rows')
    paired = paired_comparisons(per_user)
    bootstrap = bootstrap_holdout(per_user, quality_rows)
    aggregate = aggregate_split(quality_rows, split='holdout')
    nonempty_windows = sum(row['eligible_users'] > 0 for row in quality_rows
                           if row['strategy'] == 'S0')
    if (paired['macro_denominator_windows'] != nonempty_windows or
            bootstrap['window_count'] != 9 or
            bootstrap['valid_replicates'] + bootstrap['invalid_replicates'] != 2000):
        raise ValueError('Phase E statistics incomplete')

    costs = []
    for (rep, b), row in sorted(rows.items()):
        for strategy in ('S0', 'S1', 'S2'):
            timing = row['strategy_timings'][strategy]
            costs.append(dict(repetition=rep, b=b, e=row['e'], strategy=strategy,
                graph_edges=row['graph_edges'], serving_users=row['serving_selected_count'],
                shared_boundary_s=row['boundary_preparation_s'],
                strategy_prepare_s=timing['prepare_wall_s'],
                s1_propagation_s=timing.get('propagation_s'),
                cache_io_s=timing.get('cache_io_s'),
                input_integrity_s=timing.get('input_integrity_s'),
                snapshot_reload_materialize_s=timing.get('snapshot_reload_materialize_s'),
                snapshot_verify_s=timing.get('snapshot_verify_s'),
                cpu_to_gpu_transfer_s=timing.get('cpu_to_gpu_transfer_s'),
                full_catalog_rank_s=timing.get('full_catalog_rank_s'),
                serving_rank_s=row['serving'][strategy]['measured_seconds'],
                fully_charged_if_alone_s=row['boundary_preparation_s'] +
                    timing['prepare_wall_s'] + row['serving'][strategy]['measured_seconds'],
                offline_rank_s=timing.get('offline_rank_s'),
                quality_bundle_s=row.get('quality_bundle_s'),
                quality_aggregation_s=row.get('quality_aggregation_s'),
                job_id=f'e-r{rep}-j1'))
    summary = dict(schema='goal04_e_holdout_summary_v1',
        status='COMPLETE_HOLDOUT_VERIFIED',
        development_lock_sha256=LOCK_SHA,
        development_acceptance_sha256=file_sha256(acceptance_path),
        checkpoint_sha256=lock['frozen_input_sha256']['c0'],
        p0_manifest_sha256=lock['frozen_input_sha256']['p0_manifest'],
        accepted_receipts_sha256={job: item['receipt_sha256']
                                  for job, item in accepted.items()},
        source_bundle_sha256_by_job={job: item['source_bundle_sha256']
                                     for job, item in accepted.items()},
        holdout_boundaries=27, serving_strategy_windows=81,
        quality_strategy_windows=27, quality_per_user_rows=len(per_user),
        new_s1_forwards=27, cumulative_scheduled_forwards=100,
        optimizer_updates=0, aggregate=aggregate, paired=paired,
        bootstrap=bootstrap, job_resources=resources,
        terminal_replay_by_job=terminal)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    _csv(destination / 'monthly-quality.csv', quality_rows)
    _csv(destination / 'monthly-coverage.csv', [dict(b=x['b'], e=x['e'],
        eligible_users=x['eligible_users'], eligible_pairs=x['eligible_pairs'],
        warm_pair_coverage=x['warm_pair_coverage'],
        warm_user_coverage=x['warm_user_coverage'],
        **x['exclusions']) for x in coverages])
    _csv(destination / 'paired-comparisons.csv', [dict(b=w['b'], e=w['e'],
        users=w['users'], contrast=label, **values)
        for w in paired['windows'] for label, values in w['deltas'].items()],
        ('b', 'e', 'users', 'contrast', 'recall_20', 'ndcg_20'))
    _csv(destination / 'resource-costs.csv', costs)
    _atomic_json(destination / 'bootstrap-confidence-intervals.json', bootstrap)
    _atomic_json(destination / 'summary.json', summary)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--accepted-json', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(finalize(json.loads(args.accepted_json.read_text(
        encoding='utf-8')), args.output), sort_keys=True))
