"""Recompute frozen holdout labels and per-user metrics from canonical events."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from src.artifacts import file_sha256
from src.benchmarking.goal04_development import holdout_schedule, schedule
from src.evaluation.refresh_boundary import (inherit_verified_boundary,
    make_quality_bundle, stable_hash)
from src.evaluation.refresh_results import coverage
from src.evaluation.temporal import evaluate_topk
from src.graph.model_replay import ModelGraphReplay


ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / 'data/processed/goal04_d5_job9_input_dataset_v1'


def verify(root: Path, *, receipt_sha256: str, replay_db: Path) -> dict:
    root = Path(root)
    replay_db.parent.mkdir(parents=True, exist_ok=True)
    (replay_db.parent / 'spill').mkdir(exist_ok=True)
    if file_sha256(root / 'receipt.json') != receipt_sha256:
        raise ValueError('Untrusted Phase E quality receipt')
    journal = json.loads((root / 'journal.json').read_text(encoding='utf-8'))
    if (journal['job_id'] != 'e-r1-j1' or journal['status'] != 'COMPLETE' or
            len(journal['completed_windows']) != 9):
        raise ValueError('Phase E quality job incomplete')
    lock = json.loads((ROOT / 'results/goal04_d5/meta/development-lock.json').read_text(
        encoding='utf-8'))
    predecessor = lock['terminal_by_repetition']['1']['terminal_replay']
    checked = []
    with ModelGraphReplay.create(replay_db,
            INPUTS / 'cohort/edges_5000000',
            INPUTS / 'canonical/canonical_32000204.parquet',
            duckdb_config={'memory_limit': '1GB', 'threads': '1',
                           'temp_directory': str(replay_db.parent / 'spill')}) as replay:
        for b, _ in schedule():
            replay.advance(b)
        replay.advance(holdout_schedule()[0][0])
        if replay.current() != predecessor:
            raise ValueError('Independent replay differs from D5 terminal')
        for index, (b, e) in enumerate(holdout_schedule(), 25):
            row_path = root / f'window-{index}.json'
            quality_path = root / f'quality-{index}.json'
            row = json.loads(row_path.read_text(encoding='utf-8'))
            if (row['b'], row['e']) != (b, e) or row['quality_sha256'] != file_sha256(quality_path):
                raise ValueError(f'Holdout window/quality changed: {index}')
            quality = json.loads(quality_path.read_text(encoding='utf-8'))
            history = inherit_verified_boundary(replay, b,
                root / f'snapshot-{index}', row['snapshot_manifest_sha256'],
                expected_version=index)
            if len(history.user_ids) != 49587 or len(history.movie_ids) != 40666:
                raise ValueError('Fixed holdout cohort/catalog changed')
            bundle = make_quality_bundle(replay, history, e, split='holdout')
            if quality['coverage'] != coverage(bundle):
                raise ValueError(f'Holdout coverage differs from canonical data: {index}')
            relevant = defaultdict(set)
            for user, movie in bundle.eligible_label_pairs:
                relevant[user].add(movie)
            users = set(bundle.eligible_user_ids)
            catalog = {movie for movie, _ in history.movie_ids}
            seen = history.mask.seen_for(bundle.eligible_user_ids)
            by_strategy = defaultdict(dict)
            for item in quality['per_user']:
                strategy, user = item['strategy'], item['raw_user_id']
                if (strategy not in ('S0', 'S1', 'S2') or user not in users or
                        user in by_strategy[strategy] or item['b'] != b or item['e'] != e or
                        item['split'] != 'holdout' or item['bundle_sha256'] != bundle.digest or
                        item['labels_sha256'] != bundle.labels_sha256 or
                        item['relevant_count'] != len(relevant[user])):
                    raise ValueError(f'Unpaired or incompatible quality row: {index}')
                movies = item['top20']
                if (len(movies) != min(20, len(catalog - seen[user])) or
                        len(movies) != len(set(movies)) or
                        not set(movies) <= catalog or set(movies) & seen[user]):
                    raise ValueError(f'Invalid or observed-positive Top-20: {index}')
                metric = evaluate_topk({user: [(m, -rank) for rank, m in enumerate(movies)]},
                                       {user: relevant[user]}, 20)
                if (abs(metric['recall'] - item['recall_20']) > 1e-12 or
                        abs(metric['ndcg'] - item['ndcg_20']) > 1e-12):
                    raise ValueError(f'Per-user quality metric differs: {index}')
                by_strategy[strategy][user] = item
            if any(set(by_strategy[strategy]) != users for strategy in ('S0', 'S1', 'S2')):
                raise ValueError(f'Strategy user sets differ: {index}')
            windows = {item['strategy']: item for item in quality['windows']}
            if set(windows) != {'S0', 'S1', 'S2'} or len(quality['windows']) != 3:
                raise ValueError(f'Strategy quality windows differ: {index}')
            for strategy in windows:
                item = windows[strategy]
                if (item['b'], item['e'], item['eligible_users'], item['eligible_labels'],
                        item['bundle_sha256']) != (b, e, len(users),
                        len(bundle.eligible_label_pairs), bundle.digest):
                    raise ValueError(f'Quality denominator differs: {index}')
                for metric in ('recall', 'ndcg'):
                    actual = (sum(u[f'{metric}_20'] for u in by_strategy[strategy].values()) /
                              len(users) if users else None)
                    expected = item[f'mean_{metric}_20']
                    if ((actual is None) != (expected is None) or
                            (actual is not None and abs(actual - expected) > 1e-12)):
                        raise ValueError(f'Window mean differs: {index}')
            checked.append(dict(b=b, e=e, eligible_users=len(users),
                eligible_pairs=len(bundle.eligible_label_pairs),
                bundle_sha256=bundle.digest, labels_sha256=bundle.labels_sha256,
                user_ids_sha256=stable_hash(bundle.eligible_user_ids)))
    return dict(schema='goal04_e_independent_quality_verification_v1',
        status='PASS', receipt_sha256=receipt_sha256,
        windows=len(checked), strategy_windows=len(checked) * 3,
        per_user_strategy_rows=sum(x['eligible_users'] * 3 for x in checked),
        independent_replay=True, canonical_labels_recomputed=True,
        user_metrics_recomputed=True, windows_evidence=checked)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('--receipt-sha256', required=True)
    parser.add_argument('--replay-db', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.root, receipt_sha256=args.receipt_sha256,
                    replay_db=args.replay_db)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n',
                           encoding='utf-8')
    print(json.dumps(dict(status=result['status'], windows=result['windows'],
                          per_user_strategy_rows=result['per_user_strategy_rows'])))
