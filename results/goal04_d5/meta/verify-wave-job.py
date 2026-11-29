"""Independently verify one completed D5 wave job without invoking a model."""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

import duckdb

from src.artifacts import file_sha256 as sha
from src.benchmarking.goal04_development import (_atomic_json, schedule, segments,
    verify_development_counts)
from src.benchmarking.goal04_refresh import ORDERS
from src.graph.model_replay import load_projection_snapshot
from src.models.refresh_cache import load_verified


def verify(job: str, output: Path, source_sha: str, *, version: int,
           prior: Path | None = None, prior_sha: str | None = None,
           peer: Path | None = None, peer_sha: str | None = None,
           allow_sampler_spill: bool = False,
           original_output: Path | None = None) -> dict:
    plan = next(x for x in segments() if x['job_id'] == job)
    rep = plan['repetition']
    first = schedule().index(plan['windows'][0]) + 1
    root = Path(output) / 'goal04_d5'
    assert sha(output / 'goal04_d5_source.zip') == source_sha
    journal = json.loads((root / 'journal.json').read_text(encoding='utf-8'))
    receipt = json.loads((root / 'receipt.json').read_text(encoding='utf-8'))
    resources = json.loads((root / 'resources.json').read_text(encoding='utf-8'))
    recovered = journal.get('technical_recovery')
    if recovered:
        assert original_output is not None and job == 'd5-r2-j4'
        original_root = original_output / 'goal04_d5'
        attestation_path = root / 'recovery-attestation.json'
        assert sha(attestation_path) == recovered['attestation_sha256']
        attestation = json.loads(attestation_path.read_text(encoding='utf-8'))
        assert receipt['technical_recovery'] == recovered
        assert recovered['new_model_calls'] == attestation['recovery_model_calls'] == 0
        assert attestation['recovery_optimizer_updates'] == 0
        assert attestation['original_receipt_sha256'] == recovered['original_receipt_sha256'] == \
            sha(original_root / 'receipt.json')
        assert attestation['original_journal_sha256'] == sha(original_root / 'journal.json')
        assert attestation['original_resources_sha256'] == sha(original_root / 'resources.json')
        original_journal = json.loads((original_root / 'journal.json').read_text(encoding='utf-8'))
        assert original_journal['status'] == 'INCOMPLETE'
        assert original_journal['error'] == attestation['original_error']
        for name, digest in attestation['copied_file_sha256'].items():
            if name not in ('goal04_d5/journal.json', 'goal04_d5/receipt.json'):
                assert sha(output / name) == digest, name
        assert (original_output / 'moviegraph-v2-d5-r2-j4.log').is_file()
    spill_failure = (allow_sampler_spill and
        journal['status'] == receipt['status'] == 'INCOMPLETE' and
        journal.get('error', '').startswith('FileNotFoundError:') and
        '/spill/duckdb_temp_storage_' in journal['error'])
    assert spill_failure or journal['status'] == receipt['status'] == 'COMPLETE'
    assert journal['job_id'] == receipt['job_id'] == job and journal['repetition'] == rep
    assert journal['source_bundle_sha256'] == receipt['source_bundle_sha256'] == source_sha
    assert journal['checkpoint_sha256'] == receipt['checkpoint_sha256'] == \
        '2bf073f328551561bf21941ee9fa7f3d239080139922de348f86426862a25e66'
    assert journal['p0_manifest_sha256'] == receipt['p0_manifest_sha256'] == \
        '57696036dd11d1b2e9a5f1d8871967e9e787e9002b6e74377519129d870547c9'
    assert journal['source_sha256'] == \
        '494a1e70e67a2d750297872020b3919da9e557dd68cb631f53d2c5cb9570f73e'
    assert receipt['journal_sha256'] == sha(root / 'journal.json')
    assert receipt['resources_sha256'] == sha(root / 'resources.json')
    assert journal['forward_attempts'] == journal['actual_model_calls'] == \
        receipt['forward_attempts'] == 6
    assert journal['optimizer_updates'] == journal['inherited_v2_model_calls'] == 0
    assert len(journal['completed_windows']) == len(journal['slots']) == 6
    assert journal['terminal_replay'] == receipt['terminal_replay']
    assert journal['terminal_replay']['observed_before_ts'] == plan['windows'][-1][1]
    assert receipt['last_end'] == plan['windows'][-1][1]
    assert (prior is None) == (prior_sha is None)
    assert (peer is None) == (peer_sha is None)
    if prior:
        assert sha(prior / 'receipt.json') == prior_sha
    if peer:
        assert sha(peer / 'receipt.json') == peer_sha
    assert journal['prior_receipt_sha256'] == prior_sha
    assert resources['runner_total_elapsed_s'] <= 43200
    assert resources['min_host_available_ram_bytes'] >= 6 * 1024**3
    assert resources['min_disk_free_bytes'] >= 10 * 1024**3
    assert resources['gpu_min_free_fraction'] >= .30
    assert resources['gpu_total_bytes'] > 15 * 10**9
    assert resources['gpu_unavailable_reason'] is None
    assert (resources['spill_unavailable_reason'] == journal['error'] if spill_failure
            else resources['spill_unavailable_reason'] == attestation['original_error']
            if recovered else resources['spill_unavailable_reason'] is None)
    with duckdb.connect(str(root / 'replay.duckdb'), read_only=True) as con:
        last = con.execute('SELECT version, boundary, payload FROM versions '
                           'ORDER BY version DESC LIMIT 1').fetchone()
        assert last[0] == first + 6 and last[1] == plan['windows'][-1][1]
        assert json.loads(last[2]) == receipt['terminal_replay']
        assert con.execute('SELECT count(*) FROM edges').fetchone()[0] == \
            receipt['terminal_replay']['edge_count']
        assert con.execute('SELECT count(*) FROM nodes').fetchone()[0] == 90253
    with zipfile.ZipFile(output / 'goal04_d5_source.zip') as archive:
        counts = {row['window']: row for row in csv.DictReader(io.StringIO(
            archive.read('results/goal04_protocol/development-only.csv').decode('utf-8')))}
        assert len(counts) == 24
        assert tuple(ORDERS[rep]) == {1: ('S0', 'S1', 'S2'),
                                    2: ('S1', 'S2', 'S0'),
                                    3: ('S2', 'S0', 'S1')}[rep]
    windows = []
    user_rows = []
    for offset, ((b, e), slot, completed) in enumerate(zip(
            plan['windows'], journal['slots'], journal['completed_windows'])):
        month = first + offset
        assert slot['slot_id'] == f'r{rep}-b{month}' and slot['b'] == b
        assert slot['status'] == 'COMPLETE' and slot['inherited'] is False
        assert (completed['b'], completed['e']) == (b, e)
        window_path = root / f'window-{month}.json'
        assert sha(window_path) == completed['row_sha256']
        row = json.loads(window_path.read_text(encoding='utf-8'))
        assert (row['b'], row['e']) == (b, e) and row['s1_forward_status'] == 'COMPLETE'
        assert set(row['strategy_timings']) == set(ORDERS[rep])
        assert set(row['serving']) == {'S0', 'S1', 'S2'}
        assert row['replay_version'] == slot['replay_version'] == month
        assert row['watermark'] == slot['watermark']
        snapshot = root / f'snapshot-{month}'
        cache = root / f's1-{month}'
        assert sha(snapshot / 'manifest.json') == \
            slot['snapshot_manifest_sha256'] == row['snapshot_manifest_sha256']
        snap = json.loads((snapshot / 'manifest.json').read_text(encoding='utf-8'))
        assert snap['observed_before_ts'] == b and snap['projection_version'] == month
        assert snap['source_sha256'] == journal['source_sha256']
        assert snap['last_canonical_order_key'][0] < b
        for field in ('edge_count', 'edges_sha256', 'degrees_sha256', 'coo_sha256',
                      'mapping_sha256'):
            assert snap[field] == row['graph_edges' if field == 'edge_count' else field]
        for name, digest in snap['files_sha256'].items():
            assert sha(snapshot / name) == digest
        assert sha(cache / 'manifest.json') == slot['cache_manifest_sha256']
        identity = json.loads((cache / 'manifest.json').read_text(encoding='utf-8'))['identity']
        assert identity['boundary'] == b and identity['repetition'] == rep
        assert identity['strategy'] == 'S1'
        assert identity['checkpoint_sha256'] == journal['checkpoint_sha256']
        assert identity['source_sha256'] == journal['source_sha256']
        assert identity['snapshot_sha256'] == slot['snapshot_manifest_sha256']
        assert identity['mapping_sha256'] == row['mapping_sha256']
        assert identity['coo_sha256'] == row['coo_sha256']
        assert identity['dim'] == 64 and identity['layers'] == 3
        assert identity['node_count'] == 90253 and identity['device'] == 'cuda:0'
        tensor, checked = load_verified(cache, identity,
                                        expected_manifest_sha256=slot['cache_manifest_sha256'])
        assert tuple(tensor.shape) == (90253, 64) and checked['optimizer_updates'] == 0
        assert row['serving_selected_count'] <= 1000 <= row['serving_pool']
        assert {item.get('selected_sha256') for item in row['serving'].values()} == \
            {row['serving_selected_sha256']}
        for strategy, item in row['serving'].items():
            assert item['status'] in ('OK', 'NOT_APPLICABLE')
            assert item['users'] == row['serving_selected_count']
            assert len(item['top20_sha256']) == 64 and item['measured_seconds'] >= 0
            assert row['strategy_timings'][strategy]['serving_like_rank_s'] >= 0
        if peer:
            matching = json.loads((peer / f'window-{month}.json').read_text(encoding='utf-8'))
            for field in ('mapping_sha256', 'catalog_sha256', 'mask_sha256',
                          'serving_selected_sha256', 'serving_pool', 'graph_edges',
                          'edges_sha256', 'degrees_sha256', 'coo_sha256',
                          'watermark', 'replay_version'):
                assert row[field] == matching[field], (job, month, field)
            assert slot['cache_manifest_sha256'] != \
                json.loads((peer / 'journal.json').read_text(encoding='utf-8'))['slots'][offset]['cache_manifest_sha256']
        result = dict(month=datetime.fromtimestamp(b, timezone.utc).strftime('%Y-%m'),
                      b=b, e=e, graph_edges=row['graph_edges'],
                      serving_pool=row['serving_pool'],
                      serving_selected=row['serving_selected_count'],
                      serving_seconds={s: item['measured_seconds'] for s, item in row['serving'].items()},
                      snapshot_manifest_sha256=slot['snapshot_manifest_sha256'],
                      cache_manifest_sha256=slot['cache_manifest_sha256'])
        if rep == 1:
            quality_path = root / f'quality-{month}.json'
            assert sha(quality_path) == row['quality_sha256']
            quality = json.loads(quality_path.read_text(encoding='utf-8'))
            assert quality['coverage'] == row['coverage']
            assert quality['windows'] == row['quality_windows']
            verify_development_counts(b, quality['coverage'], counts)
            assert len(quality['windows']) == 3
            assert {item['strategy'] for item in quality['windows']} == {'S0', 'S1', 'S2'}
            by_user = defaultdict(dict)
            for item in quality['per_user']:
                assert item['b'] == b and item['e'] == e and item['relevant_count'] > 0
                assert len(item['top20']) == len(set(item['top20'])) == 20
                by_user[item['raw_user_id']][item['strategy']] = item
            assert len(by_user) == quality['coverage']['eligible_users']
            assert len(quality['per_user']) == 3 * len(by_user)
            for strategies in by_user.values():
                assert set(strategies) == {'S0', 'S1', 'S2'}
                assert len({(x['bundle_sha256'], x['labels_sha256'], x['relevant_count'])
                            for x in strategies.values()}) == 1
            for item in quality['windows']:
                users = [x[item['strategy']] for x in by_user.values()]
                assert item['eligible_users'] == len(users)
                assert item['eligible_labels'] == quality['coverage']['eligible_pairs']
                assert math.isclose(item['mean_recall_20'], mean(x['recall_20'] for x in users), abs_tol=1e-12)
                assert math.isclose(item['mean_ndcg_20'], mean(x['ndcg_20'] for x in users), abs_tol=1e-12)
            user_rows.extend(quality['per_user'])
            result['eligible_users'] = quality['coverage']['eligible_users']
            result['eligible_pairs'] = quality['coverage']['eligible_pairs']
            result['quality'] = {item['strategy']: dict(recall_20=item['mean_recall_20'],
                ndcg_20=item['mean_ndcg_20']) for item in quality['windows']}
        else:
            assert row.get('quality_sha256') is None
            assert not (root / f'quality-{month}.json').exists()
        windows.append(result)
    terminal = root / f'snapshot-{first+5}'
    load_projection_snapshot(terminal, expected_mapping=journal['terminal_replay']['mapping_sha256'],
        expected_version=first+5, expected_boundary=plan['windows'][-1][0],
        expected_source=journal['source_sha256'], materialize=False)
    log_path = ((original_output if recovered else output) /
                f'moviegraph-v2-{job}.log')
    log = json.loads(log_path.read_text(encoding='utf-8'))
    log_elapsed = max(x['time'] for x in log)
    record = dict(schema='goal04_d5_wave_job_independent_verification_v1',
        verified_utc=datetime.now(timezone.utc).isoformat(), status=(
            'SCIENTIFIC_RECORDS_VERIFIED_TELEMETRY_INCOMPLETE' if spill_failure else
            'INDEPENDENTLY_VERIFIED_RECOVERED' if recovered else
            'INDEPENDENTLY_VERIFIED'),
        job_id=job, kernel_version=version, source_bundle_sha256=source_sha,
        receipt_sha256=sha(root / 'receipt.json'), journal_sha256=sha(root / 'journal.json'),
        resources_sha256=sha(root / 'resources.json'), replay_database_sha256=sha(root / 'replay.duckdb'),
        prior_receipt_sha256=journal['prior_receipt_sha256'], new_forward_attempts=6,
        optimizer_updates=0, windows=windows, resources=resources,
        runner_elapsed_s=resources['runner_total_elapsed_s'],
        log_elapsed_lower_bound_s=log_elapsed,
        performance_warning_count=len(journal['performance_warnings']) +
                                  len(resources['performance_warnings']),
        terminal_replay=journal['terminal_replay'],
        quality_user_rows=len(user_rows),
        quality_strategy_windows=18 if rep == 1 else 0,
        serving_strategy_windows=18)
    return record


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--source-sha', required=True)
    parser.add_argument('--version', type=int, required=True)
    parser.add_argument('--prior', type=Path)
    parser.add_argument('--prior-sha')
    parser.add_argument('--peer', type=Path)
    parser.add_argument('--peer-sha')
    parser.add_argument('--record', type=Path, required=True)
    parser.add_argument('--allow-sampler-spill', action='store_true')
    parser.add_argument('--original-output', type=Path)
    args = parser.parse_args()
    result = verify(args.job, args.output, args.source_sha, version=args.version,
                    prior=args.prior, prior_sha=args.prior_sha,
                    peer=args.peer, peer_sha=args.peer_sha,
                    allow_sampler_spill=args.allow_sampler_spill,
                    original_output=args.original_output)
    _atomic_json(args.record, result)
    print(json.dumps({'status': result['status'], 'job_id': args.job,
                      'windows': len(result['windows']),
                      'new_forward_attempts': result['new_forward_attempts']}))
