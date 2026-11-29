"""D5-B only: verify twelve private outputs and summarize completed development."""
from __future__ import annotations

import json
import csv
from collections import defaultdict
from pathlib import Path

from src.artifacts import file_sha256
from src.benchmarking.goal04_development import _atomic_json, segments
from src.evaluation.refresh_results import (aggregate_split,
    bootstrap_development, paired_comparisons)


def finalize(outputs: dict[str, Path], destination: Path) -> dict:
    jobs = {s['job_id']: s for s in segments()}
    job_by_boundary = {(plan['repetition'], b): job_id
                       for job_id, plan in jobs.items() for b, _ in plan['windows']}
    if set(outputs) != set(jobs):
        raise ValueError('D5 finalization requires exactly twelve segments')
    quality_windows, per_user, coverage_rows, rows = [], [], [], {}
    job_resources = {}
    checkpoint = p0 = None
    source_bundles = {}
    forwards = 0
    for job_id, plan in jobs.items():
        root = Path(outputs[job_id])
        journal_path, receipt_path = root / 'journal.json', root / 'receipt.json'
        journal = json.loads(journal_path.read_text(encoding='utf-8'))
        receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
        job_resources[job_id] = json.loads((root / 'resources.json').read_text(encoding='utf-8'))
        if (journal.get('status') != 'COMPLETE' or receipt.get('status') != 'COMPLETE' or
                receipt.get('journal_sha256') != file_sha256(journal_path) or
                receipt.get('job_id') != job_id or journal.get('job_id') != job_id or
                journal.get('repetition') != plan['repetition'] or
                len(journal.get('completed_windows', ())) != 6 or
                journal.get('forward_attempts') != plan['max_new_forwards'] or
                journal.get('actual_model_calls', 0) +
                journal.get('inherited_v2_model_calls', 0) != plan['max_new_forwards'] or
                journal.get('optimizer_updates') != 0 or
                receipt.get('resources_sha256') != file_sha256(root / 'resources.json')):
            raise ValueError(f'Incomplete or changed D5 segment: {job_id}')
        slots = journal.get('slots', ())
        if (len(slots) != 6 or len({slot['slot_id'] for slot in slots}) != 6 or
                [slot['b'] for slot in slots] != [b for b, _ in plan['windows']] or
                any(slot['status'] != ('INHERITED_D4' if plan['repetition'] == 1 and
                    job_id.endswith('-j1') and i == 0 else
                    'COMPLETE')
                    for i, slot in enumerate(slots))):
            raise ValueError('D5 forward slot ledger differs from approved schedule')
        if journal.get('terminal_replay', {}).get('observed_before_ts') != plan['windows'][-1][1]:
            raise ValueError('D5 terminal replay state mismatch')
        source_bundles[job_id] = journal['source_bundle_sha256']
        if checkpoint is None:
            checkpoint = journal['checkpoint_sha256']
            p0 = journal['p0_manifest_sha256']
        if (journal['checkpoint_sha256'] != checkpoint or
                journal['p0_manifest_sha256'] != p0):
            raise ValueError('D5 C0/P0 identity changed across jobs')
        if job_id.endswith('-j1'):
            if journal['prior_receipt_sha256'] is not None:
                raise ValueError('First segment cannot have prior receipt')
        else:
            previous = job_id[:-1] + str(int(job_id[-1]) - 1)
            if journal['prior_receipt_sha256'] != file_sha256(
                    Path(outputs[previous]) / 'receipt.json'):
                raise ValueError('D5 segment receipt chain changed')
        forwards += journal['forward_attempts']
        for index, ((b, e), completed) in enumerate(zip(plan['windows'],
                                                        journal['completed_windows'])):
            month = (int(job_id[-1]) - 1) * 6 + index + 1
            path = root / f'window-{month}.json'
            if ((completed['b'], completed['e'], completed['row_sha256']) !=
                    (b, e, file_sha256(path)) or
                    completed.get('artifact_write_s', -1) < 0):
                raise ValueError('D5 window output hash or calendar mismatch')
            row = json.loads(path.read_text(encoding='utf-8'))
            if (row['b'], row['e']) != (b, e):
                raise ValueError('D5 window timestamp mismatch')
            slot = slots[index]
            if (row['snapshot_manifest_sha256'] != slot['snapshot_manifest_sha256'] or
                    row['replay_version'] != slot['replay_version'] or
                    row['watermark'] != slot['watermark'] or
                    not slot.get('cache_manifest_sha256')):
                raise ValueError('D5 cache/snapshot/replay provenance differs')
            inherited = plan['repetition'] == 1 and month == 1
            if (set(row.get('serving', {})) != {'S0', 'S1', 'S2'} or
                    row.get('s1_forward_status') != ('INHERITED_D4' if inherited else
                        'RECOVERED_V2' if job_id == 'd5-r1-j1' and month == 5 and
                                          journal.get('inherited_v2_model_calls') == 4 else
                        'COMPLETE') or
                    any(record.get('users') != row.get('serving_selected_count') or
                        not record.get('top20_sha256') or
                        record.get('status') not in (('INHERITED_D4',) if inherited else
                                                     ('OK', 'NOT_APPLICABLE'))
                        for record in row['serving'].values())):
                raise ValueError('D5 serving evidence incomplete or inconsistent')
            key = (plan['repetition'], b)
            rows[key] = row
            if plan['repetition'] == 1:
                quality_path = root / f'quality-{month}.json'
                if row.get('quality_sha256') != file_sha256(quality_path):
                    raise ValueError('D5 quality payload hash changed')
                quality = json.loads(quality_path.read_text(encoding='utf-8'))
                if quality['coverage'] != row['coverage']:
                    raise ValueError('D5 coverage row differs from quality payload')
                quality_windows.extend(quality['windows'])
                per_user.extend(quality['per_user'])
                coverage_rows.append(quality['coverage'])
            elif row.get('quality_sha256') is not None:
                raise ValueError('Quality appeared in serving-only repetition')
    if forwards != 71 or len(quality_windows) != 72 or len(rows) != 72:
        raise ValueError('D5 result counts or forward budget mismatch')
    users_by_window = defaultdict(list)
    for user in per_user:
        users_by_window[user['b'], user['e'], user['strategy']].append(user)
    for window in quality_windows:
        key = window['b'], window['e'], window['strategy']
        users = users_by_window.pop(key, [])
        if len(users) != window['eligible_users'] or sum(
                user['relevant_count'] for user in users) != window['eligible_labels']:
            raise ValueError('D5 per-user quality support differs from monthly record')
        for metric in ('recall', 'ndcg'):
            value = (sum(user[f'{metric}_20'] for user in users) / len(users)
                     if users else None)
            stored = window[f'mean_{metric}_20']
            if (value is None) != (stored is None) or (value is not None and
                    abs(value - stored) > 1e-12):
                raise ValueError('D5 stored monthly quality differs from per-user rows')
            window[f'mean_{metric}_20'] = value
    if users_by_window:
        raise ValueError('D5 per-user quality contains unregistered windows')
    for b, _ in segments()[0]['windows'] + segments()[1]['windows'] + \
            segments()[2]['windows'] + segments()[3]['windows']:
        first = rows[1, b]
        for rep in (2, 3):
            other = rows[rep, b]
            for field in ('mapping_sha256', 'catalog_sha256', 'mask_sha256',
                          'serving_selected_sha256', 'serving_pool',
                          'graph_edges', 'edges_sha256', 'degrees_sha256',
                          'coo_sha256', 'watermark', 'replay_version'):
                if first[field] != other[field]:
                    raise ValueError(f'D5 strategy fairness differs across repetitions: {field}')
    summary = dict(status='COMPLETE_DEVELOPMENT_VERIFIED',
        source_bundle_sha256_by_job=source_bundles, checkpoint_sha256=checkpoint,
        p0_manifest_sha256=p0, d4_inherited_forwards=2,
        d5_new_forward_attempts=forwards, phase_e_reserved_forwards=27,
        segment_receipts_sha256={job_id: file_sha256(Path(outputs[job_id]) / 'receipt.json')
                                 for job_id in jobs},
        quality_strategy_windows=len(quality_windows),
        quality_per_user_rows=len(per_user),
        serving_strategy_windows=len(rows) * 3,
        aggregate=aggregate_split(quality_windows, split='development'),
        paired=paired_comparisons(per_user),
        bootstrap=bootstrap_development(per_user, quality_windows),
        job_resources=job_resources)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    def write_csv(name, records):
        with (destination / name).open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    write_csv('monthly-quality.csv', quality_windows)
    write_csv('monthly-coverage.csv', [dict(
        (('b', coverage['b']), ('e', coverage['e']),
         ('eligible_users', coverage['eligible_users']),
         ('eligible_pairs', coverage['eligible_pairs']),
         ('warm_pair_coverage', coverage['warm_pair_coverage']),
         ('warm_user_coverage', coverage['warm_user_coverage']),
         *sorted(coverage['exclusions'].items()))) for coverage in coverage_rows])
    write_csv('paired-comparisons.csv', [dict(b=window['b'], e=window['e'],
        users=window['users'], contrast=contrast, **values)
        for window in summary['paired']['windows']
        for contrast, values in window['deltas'].items()])
    costs = []
    for (rep, b), row in sorted(rows.items()):
        for strategy in ('S0', 'S1', 'S2'):
            timing = row['strategy_timings'][strategy]
            shared = row['boundary_preparation_s']
            prep = timing['prepare_wall_s']
            serving = row['serving'][strategy]['measured_seconds']
            inherited = rep == 1 and b == 1609459200
            recovered = row['s1_forward_status'] == 'RECOVERED_V2'
            costs.append(dict(repetition=rep, b=b, e=row['e'], strategy=strategy,
                graph_edges=row['graph_edges'], serving_users=row['serving_selected_count'],
                shared_boundary_s=shared, strategy_prepare_s=prep,
                s1_propagation_s=timing.get('propagation_s'),
                cache_io_s=timing.get('cache_io_s'),
                input_integrity_s=timing.get('input_integrity_s'),
                snapshot_reload_materialize_s=timing.get('snapshot_reload_materialize_s'),
                snapshot_verify_s=timing.get('snapshot_verify_s'),
                cpu_to_gpu_transfer_s=timing.get('cpu_to_gpu_transfer_s'),
                mask_seen_for_s=timing.get('mask_seen_for_s'),
                full_catalog_rank_s=timing.get('full_catalog_rank_s'),
                prepare_gpu_peak_allocated_bytes=timing.get('prepare_gpu_peak_allocated_bytes'),
                serving_gpu_peak_allocated_bytes=timing.get('serving_gpu_peak_allocated_bytes'),
                serving_rank_s=serving,
                fully_charged_if_alone_s=None if inherited or recovered else shared + prep + serving,
                timing_basis=('D4_INHERITED_MIXED_SETUP' if inherited else
                              'RECOVERED_CACHE_FROM_JOB1_V2' if recovered else
                              'FRAGMENTED_JOB1' if rep == 1 and b < 1625097600 else
                              'D5_SINGLE_JOB'),
                offline_rank_s=timing.get('offline_rank_s'),
                quality_bundle_s=row.get('quality_bundle_s'),
                quality_aggregation_s=row.get('quality_aggregation_s'),
                quality_artifact_write_s=row.get('quality_artifact_write_s'),
                job_id=job_by_boundary[rep, b]))
    write_csv('resource-costs.csv', costs)
    _atomic_json(destination / 'bootstrap-confidence-intervals.json', summary['bootstrap'])
    _atomic_json(destination / 'summary.json', summary)
    return summary


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--inputs-json', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    paths = {key: Path(value) for key, value in json.loads(
        args.inputs_json.read_text(encoding='utf-8')).items()}
    print(json.dumps(finalize(paths, args.output), indent=2))
