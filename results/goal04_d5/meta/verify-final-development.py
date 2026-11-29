"""Independent cross-artifact audit for the completed D5 development split."""
import csv
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from src.artifacts import file_sha256
from src.benchmarking.goal04_development import _atomic_json, segments


ROOT = Path(__file__).resolve().parents[3]
meta = ROOT / 'results/goal04_d5/meta'
summary_dir = ROOT / 'results/goal04_d5/summary'
inputs = {k: ROOT / v for k, v in json.loads(
    (meta / 'development-finalize-inputs.json').read_text(encoding='utf-8')).items()}
summary = json.loads((summary_dir / 'summary.json').read_text(encoding='utf-8'))
ledger = json.loads((meta / 'forward-ledger-development-final.json').read_text(encoding='utf-8'))
lock = json.loads((meta / 'development-lock.json').read_text(encoding='utf-8'))
wave = json.loads((meta / 'final-wave-completion.json').read_text(encoding='utf-8'))
cost = json.loads((meta / 'development-cost-analysis.json').read_text(encoding='utf-8'))
bootstrap = json.loads((summary_dir / 'bootstrap-confidence-intervals.json').read_text(encoding='utf-8'))
precheck = json.loads((meta / 'bootstrap24-precheck.json').read_text(encoding='utf-8'))['bootstrap']
assert bootstrap == precheck
assert summary['status'] == 'COMPLETE_DEVELOPMENT_VERIFIED'
assert summary['quality_strategy_windows'] == 72 and summary['quality_per_user_rows'] == 64548
assert summary['serving_strategy_windows'] == 216 and summary['d5_new_forward_attempts'] == 71
assert summary['phase_e_reserved_forwards'] == ledger['phase_e_reserved_scheduled_forwards'] == 27
assert ledger['accepted_scheduled_forwards'] == len(ledger['accepted_slots']) == 73
assert len(set(ledger['accepted_slots'])) == 73 and len(ledger['uncertain_attempts']) == 13
assert len(ledger['technical_recovery_attempts']) == 3
assert lock['status'] == 'PREPARED_FOR_OWNER_REVIEW'
assert lock['attempt_ledger_sha256'] == file_sha256(meta / 'forward-ledger-development-final.json')
assert lock['accepted_scheduled_forwards'] == 73 and not lock['phase_e_executed']
assert [x['slot_id'] for x in lock['accepted_slots']] == ledger['accepted_slots']
assert all(file_sha256(summary_dir / name) == digest
           for name, digest in lock['summary_artifact_sha256'].items())
assert cost['resource_csv_sha256'] == file_sha256(summary_dir / 'resource-costs.csv')
assert cost['monthly_quality_csv_sha256'] == file_sha256(summary_dir / 'monthly-quality.csv')
assert bootstrap['replicates'] == bootstrap['valid_replicates'] == 2000
assert bootstrap['invalid_replicates'] == 0 and bootstrap['seed'] == 7
assert bootstrap['distinct_users'] == 4727 and bootstrap['user_windows'] == 21516
assert set(inputs) == {x['job_id'] for x in segments()}
windows = set()
quality_rows = 0
serving_rows = 0
by_calendar = defaultdict(list)
receipts = {}
for plan in segments():
    job = plan['job_id']
    rep = plan['repetition']
    root = inputs[job]
    journal = json.loads((root / 'journal.json').read_text(encoding='utf-8'))
    receipt = json.loads((root / 'receipt.json').read_text(encoding='utf-8'))
    resources = json.loads((root / 'resources.json').read_text(encoding='utf-8'))
    digest = file_sha256(root / 'receipt.json')
    assert receipt['status'] == journal['status'] == 'COMPLETE'
    assert digest == summary['segment_receipts_sha256'][job]
    assert receipt['journal_sha256'] == file_sha256(root / 'journal.json')
    assert receipt['resources_sha256'] == file_sha256(root / 'resources.json')
    assert journal['optimizer_updates'] == 0
    assert resources['min_host_available_ram_bytes'] >= 6 * 1024**3
    assert resources['min_disk_free_bytes'] >= 10 * 1024**3
    assert resources['gpu_min_free_fraction'] >= .30
    assert (resources['spill_unavailable_reason'] is None) == (job != 'd5-r2-j4')
    receipts[job] = digest
    for offset, ((b, e), done) in enumerate(zip(plan['windows'], journal['completed_windows'])):
        month = (int(job[-1]) - 1) * 6 + offset + 1
        row_path = root / f'window-{month}.json'
        assert done['b'] == b and done['e'] == e and done['row_sha256'] == file_sha256(row_path)
        row = json.loads(row_path.read_text(encoding='utf-8'))
        assert (row['b'], row['e']) == (b, e) and set(row['serving']) == {'S0', 'S1', 'S2'}
        assert (rep, b) not in windows
        windows.add((rep, b))
        by_calendar[b].append(row)
        serving_rows += 3
        if rep == 1:
            quality_path = root / f'quality-{month}.json'
            assert row['quality_sha256'] == file_sha256(quality_path)
            quality = json.loads(quality_path.read_text(encoding='utf-8'))
            assert len(quality['windows']) == 3
            quality_rows += 3
        else:
            assert row.get('quality_sha256') is None
assert len(windows) == 72 and quality_rows == 72 and serving_rows == 216
assert len(by_calendar) == 24 and all(len(rows) == 3 for rows in by_calendar.values())
for rows in by_calendar.values():
    for field in ('mapping_sha256', 'catalog_sha256', 'mask_sha256',
                  'serving_selected_sha256', 'graph_edges', 'edges_sha256',
                  'degrees_sha256', 'coo_sha256', 'watermark', 'replay_version'):
        assert len({row[field] for row in rows}) == 1, field
for job in ('d5-r2-j4', 'd5-r3-j3', 'd5-r3-j4'):
    assert wave['jobs'][job]['receipt_sha256'] == receipts[job]
    assert wave['jobs'][job]['status'].startswith('INDEPENDENTLY_VERIFIED')
assert wave['new_scheduled_s1_forwards'] == 18 and wave['new_serving_strategy_windows'] == 54
terminal = [lock['terminal_by_repetition'][str(rep)]['terminal_replay'] for rep in (1, 2, 3)]
assert all(x['observed_before_ts'] == 1672531200 for x in terminal)
for field in ('edge_count', 'edges_sha256', 'degrees_sha256', 'mapping_sha256',
              'canonical_watermark_event_id', 'last_canonical_order_key'):
    assert len({json.dumps(x[field], sort_keys=True) for x in terminal}) == 1, field
with (summary_dir / 'monthly-quality.csv').open(newline='', encoding='utf-8') as stream:
    assert len(list(csv.DictReader(stream))) == 72
with (summary_dir / 'resource-costs.csv').open(newline='', encoding='utf-8') as stream:
    assert len(list(csv.DictReader(stream))) == 216
result = dict(schema='goal04_d5_development_final_verification_v1',
    verified_utc=datetime.now(timezone.utc).isoformat(),
    status='PHASE_D5_DEVELOPMENT_READY_FOR_OWNER_REVIEW',
    receipts_sha256=receipts, jobs=12, repetition_boundaries=72,
    quality_strategy_windows=72, serving_strategy_windows=216,
    quality_per_user_rows=64548, user_windows=21516, distinct_users=4727,
    accepted_scheduled_forwards=73, uncertain_cancelled_versions=13,
    phase_e_reserved_forwards=27, optimizer_updates=0,
    bootstrap_exact_precheck_match=True, bootstrap_valid_replicates=2000,
    summary_sha256=file_sha256(summary_dir / 'summary.json'),
    ledger_sha256=file_sha256(meta / 'forward-ledger-development-final.json'),
    lock_sha256=file_sha256(meta / 'development-lock.json'),
    cost_analysis_sha256=file_sha256(meta / 'development-cost-analysis.json'),
    final_wave_sha256=file_sha256(meta / 'final-wave-completion.json'),
    terminal_cutoff=1672531200, holdout_quality_accessed=False,
    phase_e_executed=False)
output = meta / 'development-final-verification.json'
_atomic_json(output, result)
assert json.loads(output.read_text(encoding='utf-8')) == result
print(json.dumps(dict(status=result['status'], jobs=12, boundaries=72,
                      serving=216, quality=72, forwards=73)))
