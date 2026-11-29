"""Independently verify one complete Phase E Kaggle output tree."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import duckdb

from src.artifacts import file_sha256
from src.benchmarking.goal04_development import holdout_segments
from src.graph.model_replay import _batches, _hash_batches, load_projection_snapshot
from src.models.refresh_cache import load_verified


ROOT = Path(__file__).resolve().parents[1]
LOCK_SHA = '281c519701b88eb09ba60119c46e20803f937e20b43e3328ce84a295a1d39c92'


def verify_replay_database(root: Path, journal: dict, frozen: dict,
                           expected_terminal: dict) -> str:
    database_path = Path(root) / 'replay.duckdb'
    with duckdb.connect(str(database_path), read_only=True,
                        config={'memory_limit': '1GB', 'threads': '1'}) as database:
        version, boundary, payload = database.execute(
            'SELECT version,boundary,payload FROM versions ORDER BY version DESC LIMIT 1'
        ).fetchone()
        meta = json.loads(database.execute('SELECT payload FROM metadata').fetchone()[0])
        if (version != 34 or boundary != 1696118400 or
                json.loads(payload) != journal['terminal_replay'] or
                meta['source_sha256'] != frozen['canonical'] or
                meta['mapping_sha256'] != expected_terminal['mapping_sha256'] or
                database.execute('SELECT count(*) FROM versions').fetchone()[0] != 35):
            raise ValueError('Durable replay database terminal differs')
        for table, query in (('registry', 'SELECT * FROM nodes ORDER BY node_id'),
                             ('edges', 'SELECT * FROM edges ORDER BY ALL'),
                             ('degrees', '''SELECT node_id,count(*) FROM (
                                  SELECT user_node_id AS node_id FROM edges UNION ALL
                                  SELECT movie_node_id FROM edges) GROUP BY 1 ORDER BY 1''')):
            actual = _hash_batches(_batches(database.execute(query)))
            if actual != journal['terminal_replay'][table + '_sha256']:
                raise ValueError(f'Durable replay {table} differs')
    return file_sha256(database_path)


def verify(root: Path, job_id: str, *, source_bundle_sha256: str) -> dict:
    root = Path(root)
    plans = {item['job_id']: item for item in holdout_segments()}
    if job_id not in plans:
        raise ValueError('Unapproved Phase E job')
    plan = plans[job_id]
    rep = plan['repetition']
    lock_path = ROOT / 'results/goal04_d5/meta/development-lock.json'
    if file_sha256(lock_path) != LOCK_SHA:
        raise ValueError('Frozen D5 lock changed')
    lock = json.loads(lock_path.read_text(encoding='utf-8'))
    frozen = lock['frozen_input_sha256']
    p0_path = ROOT / 'data/processed/goal04_d4_v5_review/goal04_d4/p0/manifest.json'
    if file_sha256(p0_path) != frozen['p0_manifest']:
        raise ValueError('Original P0 manifest changed')
    parameter_sha = json.loads(p0_path.read_text(encoding='utf-8'))['parameter_before']
    receipt_path = root / 'receipt.json'
    journal_path = root / 'journal.json'
    resources_path = root / 'resources.json'
    receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
    journal = json.loads(journal_path.read_text(encoding='utf-8'))
    resources = json.loads(resources_path.read_text(encoding='utf-8'))
    expected_prior = lock['terminal_by_repetition'][str(rep)]['receipt_sha256']
    expected_terminal = lock['terminal_by_repetition'][str(rep)]['terminal_replay']
    if (receipt['status'] != journal['status'] or receipt['status'] != 'COMPLETE' or
            receipt['job_id'] != journal['job_id'] or receipt['job_id'] != job_id or
            receipt['journal_sha256'] != file_sha256(journal_path) or
            receipt['resources_sha256'] != file_sha256(resources_path) or
            receipt['source_bundle_sha256'] != source_bundle_sha256 or
            journal['source_bundle_sha256'] != source_bundle_sha256 or
            journal['prior_receipt_sha256'] != expected_prior or
            journal['checkpoint_sha256'] != frozen['c0'] or
            journal['source_sha256'] != frozen['canonical'] or
            journal['p0_manifest_sha256'] != frozen['p0_manifest'] or
            journal['repetition'] != rep or journal['forward_attempts'] != 9 or
            journal['actual_model_calls'] != 9 or journal['optimizer_updates'] != 0 or
            len(journal['slots']) != 9 or len(journal['completed_windows']) != 9 or
            receipt['last_end'] != 1696118400 or
            journal['terminal_replay'] != receipt['terminal_replay'] or
            journal['terminal_replay']['observed_before_ts'] != 1696118400 or
            journal['terminal_replay']['projection_version'] != 34):
        raise ValueError('Incomplete or incompatible Phase E receipt/journal')
    for key in ('mapping_sha256', 'source_sha256', 'cohort_manifest_sha256',
                'registry_sha256'):
        if journal['terminal_replay'][key] != expected_terminal[key]:
            raise ValueError(f'Terminal replay changed {key}')
    if (resources['min_host_available_ram_bytes'] < 6 * 1024**3 or
            resources['min_disk_free_bytes'] < 10 * 1024**3 or
            resources['gpu_min_free_fraction'] < .30 or
            resources['gpu_unavailable_reason'] is not None or
            resources['spill_unavailable_reason'] is not None):
        raise ValueError('Resource guard or telemetry failed')
    records = []
    for i, ((b, e), done, slot) in enumerate(zip(plan['windows'],
            journal['completed_windows'], journal['slots']), 25):
        window_path = root / f'window-{i}.json'
        if (done['b'], done['e'], done['row_sha256']) != (b, e, file_sha256(window_path)):
            raise ValueError(f'Window hash or boundary differs: {i}')
        row = json.loads(window_path.read_text(encoding='utf-8'))
        snapshot = root / f'snapshot-{i}'
        cache = root / f's1-{i}'
        if (slot['slot_id'] != f'r{rep}-b{i}' or slot['status'] != 'COMPLETE' or
                slot['b'] != b or slot['replay_version'] != i or
                slot['snapshot_manifest_sha256'] != file_sha256(snapshot / 'manifest.json') or
                slot['cache_manifest_sha256'] != file_sha256(cache / 'manifest.json') or
                row['snapshot_manifest_sha256'] != slot['snapshot_manifest_sha256'] or
                (row['b'], row['e'], row['replay_version']) != (b, e, i) or
                row['s1_forward_status'] != 'COMPLETE' or
                set(row['serving']) != {'S0', 'S1', 'S2'} or
                row['serving_selected_count'] > 1000 or
                any(v['users'] != row['serving_selected_count'] or
                    not v.get('top20_sha256') or
                    v.get('selected_sha256') != row['serving_selected_sha256'] or
                    v['status'] not in ('OK', 'NOT_APPLICABLE')
                    for v in row['serving'].values())):
            raise ValueError(f'Window strategy/slot mismatch: {i}')
        graph, _, _ = load_projection_snapshot(snapshot,
            expected_mapping=expected_terminal['mapping_sha256'],
            expected_version=i, expected_boundary=b,
            expected_source=frozen['canonical'], materialize=False)
        identity = json.loads((cache / 'manifest.json').read_text(
            encoding='utf-8'))['identity']
        _, cache_manifest = load_verified(cache, identity,
            expected_manifest_sha256=slot['cache_manifest_sha256'])
        if (identity['strategy'] != 'S1' or
                identity['checkpoint_sha256'] != frozen['c0'] or
                identity['snapshot_sha256'] != slot['snapshot_manifest_sha256'] or
                identity['repetition'] != rep or identity['boundary'] != b or
                identity['projection_version'] != i or
                identity['node_count'] != 90253 or identity['dim'] != 64 or
                identity['layers'] != 3 or identity['dtype'] != 'torch.float32' or
                identity['device'] != 'cuda:0' or
                'Tesla T4' not in identity['environment'] or
                cache_manifest['parameter_before'] != parameter_sha or
                graph['mapping_sha256'] != row['mapping_sha256'] or
                graph['edges_sha256'] != row['edges_sha256'] or
                graph['degrees_sha256'] != row['degrees_sha256'] or
                graph['coo_sha256'] != row['coo_sha256'] or
                graph['edge_count'] != row['graph_edges'] or
                graph['canonical_watermark_event_id'] != row['watermark']):
            raise ValueError(f'Graph/cache provenance mismatch: {i}')
        if rep == 1:
            quality = root / f'quality-{i}.json'
            if row['quality_sha256'] != file_sha256(quality):
                raise ValueError(f'Quality payload changed: {i}')
        elif row.get('quality_sha256') is not None or (root / f'quality-{i}.json').exists():
            raise ValueError(f'Unexpected quality in serving-only repetition: {i}')
        records.append(dict(b=b, e=e, graph_edges=row['graph_edges'],
            eligible_pool=row['serving_pool'], selected_users=row['serving_selected_count'],
            mask_sha256=row['mask_sha256'], catalog_sha256=row['catalog_sha256'],
            selected_users_sha256=row['serving_selected_sha256'],
            snapshot_manifest_sha256=slot['snapshot_manifest_sha256'],
            cache_manifest_sha256=slot['cache_manifest_sha256']))
    expected_files = {f'{i}.json' for i in range(25, 34)}
    if ({p.name.removeprefix('window-') for p in root.glob('window-*.json')} !=
            expected_files or
            {p.name.removeprefix('quality-') for p in root.glob('quality-*.json')} !=
            (expected_files if rep == 1 else set()) or
            {p.name.removeprefix('s1-') for p in root.glob('s1-*')} !=
            {str(i) for i in range(25, 34)} or
            {p.name.removeprefix('snapshot-') for p in root.glob('snapshot-*')} !=
            {str(i) for i in range(25, 34)}):
        raise ValueError('Extra or missing Phase E window, cache, or October artifact')
    replay_sha = verify_replay_database(root, journal, frozen, expected_terminal)
    return dict(schema='goal04_e_job_verification_v1', status='PASS',
        job_id=job_id, receipt_sha256=file_sha256(receipt_path),
        journal_sha256=file_sha256(journal_path),
        resources_sha256=file_sha256(resources_path),
        source_bundle_sha256=source_bundle_sha256,
        replay_database_sha256=replay_sha,
        completed_windows=9, serving_strategy_windows=27,
        quality_strategy_windows=27 if rep == 1 else 0,
        new_s1_forwards=9, optimizer_updates=0,
        runner_total_elapsed_s=resources.get('runner_total_elapsed_s'),
        resources=resources, windows=records)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('job_id')
    parser.add_argument('root', type=Path)
    parser.add_argument('--source-bundle-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    evidence = verify(args.root, args.job_id,
        source_bundle_sha256=args.source_bundle_sha256)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(evidence, indent=2, sort_keys=True) + '\n',
                           encoding='utf-8')
    print(json.dumps(dict(status=evidence['status'], job_id=args.job_id,
                          receipt_sha256=evidence['receipt_sha256'])))
