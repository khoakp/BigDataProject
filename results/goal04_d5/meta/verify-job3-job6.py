"""Independent local checks for completed private D5 Job 3 and Job 6."""
import csv
import duckdb
import io
import json
import math
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

from src.artifacts import file_sha256 as sha
from src.benchmarking.goal04_development import segments, verify_development_counts
from src.benchmarking.goal04_refresh import ORDERS
from src.evaluation.refresh_results import paired_comparisons
from src.models.refresh_cache import load_verified


base = Path('results/goal04_d5')
package = Path('data/processed/goal04_d5_job3_job6_package_v2')
manifest = json.loads((package / 'package-manifest.json').read_text(encoding='utf-8'))
source = manifest['source_bundle_sha256']
c0 = manifest['input_sha256']['c0']
p0 = manifest['input_sha256']['p0_manifest']
canonical = manifest['input_sha256']['canonical']
priors = {
    'd5-r1-j3': base / 'raw/rep-1/job-2-v1/goal04_d5',
    'd5-r2-j2': base / 'raw/rep-2/job-1-v1/goal04_d5',
}
assert sha(priors['d5-r1-j3'] / 'receipt.json') == '5302a5f1b89490251e3c5950dde57f6890626cd72ff98d7014e435a5901ed7fc'
assert sha(priors['d5-r2-j2'] / 'receipt.json') == 'ba1274a14b308ebb7a33227e474ffd60fa47f1ce602a74535d21f5fffc6aefb9'
plans = {item['job_id']: item for item in segments()}
roots = {
    'd5-r1-j3': base / 'raw/rep-1/job-3-v1/goal04_d5',
    'd5-r2-j2': base / 'raw/rep-2/job-2-v1/goal04_d5',
}
records = {}
quality_user_rows = []
prior_journal = json.loads((priors['d5-r1-j3'] / 'journal.json').read_text(encoding='utf-8'))
for job, root in roots.items():
    plan = plans[job]
    rep = plan['repetition']
    first = 13 if rep == 1 else 7
    assert sha(root.parent / 'goal04_d5_source.zip') == source
    journal = json.loads((root / 'journal.json').read_text(encoding='utf-8'))
    receipt = json.loads((root / 'receipt.json').read_text(encoding='utf-8'))
    resources = json.loads((root / 'resources.json').read_text(encoding='utf-8'))
    assert journal['status'] == receipt['status'] == 'COMPLETE'
    assert journal['job_id'] == receipt['job_id'] == job and journal['repetition'] == rep
    assert journal['source_bundle_sha256'] == receipt['source_bundle_sha256'] == source
    assert journal['checkpoint_sha256'] == receipt['checkpoint_sha256'] == c0
    assert journal['p0_manifest_sha256'] == receipt['p0_manifest_sha256'] == p0
    assert journal['source_sha256'] == canonical
    assert receipt['journal_sha256'] == sha(root / 'journal.json')
    assert receipt['resources_sha256'] == sha(root / 'resources.json')
    assert journal['forward_attempts'] == journal['actual_model_calls'] == receipt['forward_attempts'] == 6
    assert journal['optimizer_updates'] == journal['inherited_v2_model_calls'] == 0
    assert len(journal['completed_windows']) == len(journal['slots']) == 6
    assert journal['terminal_replay'] == receipt['terminal_replay']
    assert journal['terminal_replay']['observed_before_ts'] == plan['windows'][-1][1]
    assert journal['terminal_replay']['source_sha256'] == canonical
    assert journal['prior_receipt_sha256'] == sha(priors[job] / 'receipt.json')
    assert resources['runner_total_elapsed_s'] <= 43200
    assert resources['min_host_available_ram_bytes'] >= 6 * 1024**3
    assert resources['min_disk_free_bytes'] >= 10 * 1024**3
    assert resources['gpu_min_free_fraction'] >= .30
    assert resources['gpu_total_bytes'] > 15 * 10**9
    assert resources['gpu_unavailable_reason'] is None
    assert resources['spill_unavailable_reason'] is None
    with duckdb.connect(str(root / 'replay.duckdb'), read_only=True) as connection:
        last = connection.execute(
            'SELECT version, boundary, payload FROM versions ORDER BY version DESC LIMIT 1').fetchone()
        assert last[0] == (19 if rep == 1 else 13)
        assert last[1] == plan['windows'][-1][1]
        assert json.loads(last[2]) == receipt['terminal_replay']
        assert connection.execute('SELECT count(*) FROM edges').fetchone()[0] == \
            receipt['terminal_replay']['edge_count']
        assert connection.execute('SELECT count(*) FROM nodes').fetchone()[0] == 90253
    with zipfile.ZipFile(root.parent / 'goal04_d5_source.zip') as archive:
        counts = {row['window']: row for row in csv.DictReader(io.StringIO(
            archive.read('results/goal04_protocol/development-only.csv').decode('utf-8')))}
    months = []
    for i, ((b, e), slot, completed) in enumerate(zip(
            plan['windows'], journal['slots'], journal['completed_windows'])):
        month = first + i
        assert slot['slot_id'] == f'r{rep}-b{month}' and slot['b'] == b
        assert slot['status'] == 'COMPLETE' and slot['inherited'] is False
        assert (completed['b'], completed['e']) == (b, e) and completed['artifact_write_s'] >= 0
        window_path = root / f'window-{month}.json'
        assert sha(window_path) == completed['row_sha256']
        row = json.loads(window_path.read_text(encoding='utf-8'))
        assert (row['b'], row['e']) == (b, e) and row['s1_forward_status'] == 'COMPLETE'
        # Artifact JSON sorts object keys; the runner source establishes execution order.
        assert set(row['strategy_timings']) == set(ORDERS[rep])
        assert set(row['serving']) == {'S0', 'S1', 'S2'}
        assert row['replay_version'] == slot['replay_version'] and row['watermark'] == slot['watermark']
        snapshot = root / f'snapshot-{month}'
        cache = root / f's1-{month}'
        assert sha(snapshot / 'manifest.json') == slot['snapshot_manifest_sha256'] == row['snapshot_manifest_sha256']
        snap = json.loads((snapshot / 'manifest.json').read_text(encoding='utf-8'))
        assert snap['observed_before_ts'] == b and snap['projection_version'] == slot['replay_version']
        assert snap['source_sha256'] == canonical and snap['last_canonical_order_key'][0] < b
        assert snap['edge_count'] == row['graph_edges'] and snap['edges_sha256'] == row['edges_sha256']
        assert snap['degrees_sha256'] == row['degrees_sha256'] and snap['coo_sha256'] == row['coo_sha256']
        assert snap['mapping_sha256'] == row['mapping_sha256']
        for name, digest in snap['files_sha256'].items():
            assert sha(snapshot / name) == digest, (job, month, name)
        assert sha(cache / 'manifest.json') == slot['cache_manifest_sha256']
        cache_manifest = json.loads((cache / 'manifest.json').read_text(encoding='utf-8'))
        identity = cache_manifest['identity']
        assert identity['boundary'] == b and identity['repetition'] == rep
        assert identity['strategy'] == 'S1' and identity['checkpoint_sha256'] == c0
        assert identity['source_sha256'] == canonical
        assert identity['snapshot_sha256'] == slot['snapshot_manifest_sha256']
        assert identity['mapping_sha256'] == row['mapping_sha256']
        assert identity['coo_sha256'] == row['coo_sha256']
        assert identity['dim'] == 64 and identity['layers'] == 3
        assert identity['node_count'] == 90253 and identity['device'] == 'cuda:0'
        tensor, checked = load_verified(cache, identity,
                                        expected_manifest_sha256=slot['cache_manifest_sha256'])
        assert tuple(tensor.shape) == (90253, 64) and checked['optimizer_updates'] == 0
        assert row['serving_selected_count'] <= 1000
        assert row['serving_pool'] >= row['serving_selected_count']
        assert {v.get('selected_sha256') for v in row['serving'].values()} == {
            row['serving_selected_sha256']}
        for strategy, item in row['serving'].items():
            assert item['status'] in ('OK', 'NOT_APPLICABLE')
            assert item['users'] == row['serving_selected_count']
            assert len(item['top20_sha256']) == 64 and item['measured_seconds'] >= 0
            assert row['strategy_timings'][strategy]['serving_like_rank_s'] >= 0
        result = dict(month=datetime.fromtimestamp(b, timezone.utc).strftime('%Y-%m'),
                      b=b, e=e, graph_edges=row['graph_edges'],
                      serving_pool=row['serving_pool'],
                      serving_selected=row['serving_selected_count'],
                      serving_seconds={s: v['measured_seconds'] for s, v in row['serving'].items()},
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
            assert {v['strategy'] for v in quality['windows']} == {'S0', 'S1', 'S2'}
            assert len({(v['bundle_sha256'], v['eligible_users'], v['eligible_labels'])
                        for v in quality['windows']}) == 1
            by_user = defaultdict(dict)
            for item in quality['per_user']:
                assert item['b'] == b and item['e'] == e and item['relevant_count'] > 0
                assert len(item['top20']) == len(set(item['top20'])) == 20
                by_user[item['raw_user_id']][item['strategy']] = item
            assert len(by_user) == quality['coverage']['eligible_users']
            assert len(quality['per_user']) == 3 * len(by_user)
            for user, strategies in by_user.items():
                assert set(strategies) == {'S0', 'S1', 'S2'}
                assert len({(v['bundle_sha256'], v['labels_sha256'], v['relevant_count'])
                            for v in strategies.values()}) == 1
            for item in quality['windows']:
                rows = [v[item['strategy']] for v in by_user.values()]
                assert item['eligible_users'] == len(rows)
                assert item['eligible_labels'] == quality['coverage']['eligible_pairs']
                assert math.isclose(item['mean_recall_20'], mean(v['recall_20'] for v in rows), abs_tol=1e-12)
                assert math.isclose(item['mean_ndcg_20'], mean(v['ndcg_20'] for v in rows), abs_tol=1e-12)
            quality_user_rows.extend(quality['per_user'])
            result['eligible_users'] = quality['coverage']['eligible_users']
            result['eligible_pairs'] = quality['coverage']['eligible_pairs']
            result['quality'] = {v['strategy']: dict(recall_20=v['mean_recall_20'],
                                                    ndcg_20=v['mean_ndcg_20'])
                                 for v in quality['windows']}
        else:
            assert row.get('quality_sha256') is None
            assert not (root / f'quality-{month}.json').exists()
            prior = json.loads((priors['d5-r1-j3'] / f'window-{month}.json').read_text(encoding='utf-8'))
            for field in ('mapping_sha256', 'catalog_sha256', 'mask_sha256',
                          'serving_selected_sha256', 'serving_pool', 'graph_edges',
                          'edges_sha256', 'degrees_sha256', 'coo_sha256',
                          'watermark', 'replay_version'):
                assert row[field] == prior[field], (month, field)
            assert slot['cache_manifest_sha256'] != prior_journal['slots'][i]['cache_manifest_sha256']
        months.append(result)
    records[job] = dict(status='INDEPENDENTLY_VERIFIED', kernel_version=1,
                        receipt_sha256=sha(root / 'receipt.json'),
                        journal_sha256=sha(root / 'journal.json'),
                        resources_sha256=sha(root / 'resources.json'),
                        replay_database_sha256=sha(root / 'replay.duckdb'),
                        new_forward_attempts=6, optimizer_updates=0,
                        runner_elapsed_s=resources['runner_total_elapsed_s'],
                        journal_elapsed_s=journal['elapsed_s'],
                        resources=resources, windows=months,
                        terminal_replay=journal['terminal_replay'])
    rows = [json.loads((root / f'window-{month}.json').read_text(encoding='utf-8'))
            for month in range(first, first + 6)]
    records[job]['timing_totals_s'] = {
        **{field: sum(row['boundary_phase_timings_s'].get(field, 0) for row in rows)
           for field in ('canonical_replay_s', 'mask_hash_s', 'snapshot_export_s',
                         'snapshot_verify_s')},
        's1_propagation_s': sum(row['strategy_timings']['S1']['propagation_s'] for row in rows),
        'serving_rank_all_s': sum(item['measured_seconds'] for row in rows
                                  for item in row['serving'].values()),
        'offline_rank_all_s': sum(row['strategy_timings'][strategy].get('offline_rank_s', 0)
                                  for row in rows for strategy in ORDERS[rep]),
        'quality_aggregation_s': sum(row.get('quality_aggregation_s', 0) for row in rows),
    }
    log_name = f'moviegraph-v2-{job}.log'
    records[job]['kaggle_log_lower_bound_s'] = max(item['time'] for item in json.loads(
        (root.parent / log_name).read_text(encoding='utf-8')))
    records[job]['performance_warning_count'] = len(journal['performance_warnings']) + \
        len(resources['performance_warnings'])
    print('VERIFIED', job, 'windows', len(months), 'forwards', journal['forward_attempts'], flush=True)

paired = paired_comparisons(quality_user_rows)
assert len(paired['windows']) == 6
assert len(quality_user_rows) == 3 * sum(x['eligible_users'] for x in records['d5-r1-j3']['windows'])
assert len({(x['b'], x['e']) for value in records.values() for x in value['windows']}) == 12
prior_record = json.loads((base / 'meta/job2-job5-verification.json').read_text(encoding='utf-8'))
assert prior_record['official_cumulative_forwards'] == 19
assert sha(base / 'meta/job2-job5-verification.json') == 'f17350404926482ff1d2aaa54e12b2a650ba075347e221e4664afb72cbdc0cd8'
historical = prior_record['execution_accounting']['cumulative_research_lower_bound_s']
charged = historical + sum(record['kaggle_log_lower_bound_s'] for record in records.values())
accounting = dict(historical_d4_job1_lower_bound_s=historical,
                  new_jobs_log_lower_bound_s=sum(x['kaggle_log_lower_bound_s']
                                                 for x in records.values()),
                  cumulative_research_lower_bound_s=charged,
                  former_30h_headroom_s=108000 - charged,
                  owner_time_gate_waiver=True,
                  phase_e_reserved_time_s=32400,
                  unknown_queue_and_teardown_s=None)
report = dict(schema='goal04_d5_job3_job6_independent_verification_v1',
              status='PHASE_D5_JOB3_JOB6_COMPLETE_READY_FOR_OWNER_REVIEW',
              verified_utc=datetime.now(timezone.utc).isoformat(),
              source_bundle_sha256=source,
              plan_canonical_sha256=manifest['plan_sha256'],
              prior_receipt_sha256={job: sha(root / 'receipt.json') for job, root in priors.items()},
              jobs=records, job3_paired_windows=paired['windows'],
              execution_accounting=accounting,
              official_cumulative_forwards=31, remaining_d5_forwards=42,
              phase_e_reserved_forwards=27, current_kaggle_quota_s=None,
              quota_note='No current account quota API; Owner waived time gate for Job 3/6.')
destination = base / 'meta/job3-job6-verification.json'
destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
print('VERIFICATION_RECORD', destination, sha(destination), flush=True)
