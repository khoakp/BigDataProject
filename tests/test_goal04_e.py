"""Phase E synthetic CPU continuation; no official holdout inputs or GPU calls."""
import json
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.kaggle_e_runner import approval_gate
from scripts.prepare_kaggle_e import ROOT, stage_job
from src.artifacts import file_sha256
from src.benchmarking.goal04_development import (holdout_schedule,
    holdout_segments, run_segment, schedule)
from src.evaluation.refresh_boundary import freeze_boundary
from src.evaluation.refresh_results import bootstrap_holdout
from src.evaluation.refresh_strategies import ForwardLedger, create_p0, prepare
from src.graph.model_replay import ModelGraphReplay
from tests.test_goal04_refresh_toy import toy, ts


class HoldoutTest(unittest.TestCase):
    def test_nine_month_cluster_bootstrap_is_paired_and_split_isolated(self):
        windows, users = [], []
        for i, (b, e) in enumerate(holdout_schedule()):
            active = (1, 2) if i == 0 else ((1,) if i == 1 else ())
            for strategy in ('S0', 'S1', 'S2'):
                score = {'S0': 0., 'S1': 1., 'S2': .5}[strategy]
                windows.append(dict(strategy=strategy, split='holdout',
                    full_window=True, b=b, e=e, bundle_sha256=f'b{i}',
                    eligible_users=len(active), eligible_labels=len(active),
                    mean_recall_20=score if active else None,
                    mean_ndcg_20=score if active else None))
                for user in active:
                    users.append(dict(strategy=strategy, split='holdout',
                        full_window=True, b=b, e=e, raw_user_id=user,
                        bundle_sha256=f'b{i}', labels_sha256=f'l{i}',
                        relevant_count=1, recall_20=score, ndcg_20=score))
        first = bootstrap_holdout(users, windows, replicates=100, seed=7)
        self.assertEqual(first, bootstrap_holdout(users, windows,
                                                   replicates=100, seed=7))
        self.assertEqual((first['window_count'], first['distinct_users'],
                          first['user_windows'], first['original_empty_windows']),
                         (9, 2, 3, 7))
        self.assertEqual(first['valid_replicates'] + first['invalid_replicates'], 100)
        self.assertEqual(first['intervals']['S1-S0']['recall_20']['estimate'], 1.)
        with self.assertRaises(ValueError):
            bootstrap_holdout(users, windows[:-3], replicates=1)
        with self.assertRaises(ValueError):
            bootstrap_holdout([dict(users[0], split='development')] + users[1:],
                              windows, replicates=1)

    def test_private_approval_rejects_tampering(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            package = root / 'package'
            job = 'e-r1-j1'
            (package / job).mkdir(parents=True)
            bundle = b'synthetic source bundle'
            bundle_sha = hashlib.sha256(bundle).hexdigest()
            (package / 'source-bundle.zip').write_bytes(bundle)
            (package / job / 'runner.py').write_text('pass\n', encoding='utf-8')
            (package / job / 'kernel-metadata.json').write_text(json.dumps(
                dict(id=f'khoakp/moviegraph-v2-{job}', dataset_sources=[])),
                encoding='utf-8')
            counts = root / 'holdout-counts.csv'
            counts.write_text('window\n2023-01\n', encoding='utf-8')
            manifest = dict(status='READY_FOR_PRESUBMIT_VERIFICATION',
                source_bundle_sha256=bundle_sha,
                execution_plan_sha256='a' * 64,
                count_audit_sha256=file_sha256(counts),
                baseline_git='e83d11def7e5bc5df4f0335022c0224a6c72f02e',
                jobs=[dict(job_id=job, repetition=1)])
            (package / 'package-manifest.json').write_text(json.dumps(manifest),
                                                           encoding='utf-8')
            stage = root / 'stage'
            stage_job(package, job, stage, quota_s=20000,
                      quota_checked_utc='synthetic', planned_job_s=10000)
            approval_path = stage / 'approval/e-owner-approval.json'
            with patch('scripts.kaggle_e_runner.LOCK',
                       ROOT / 'results/goal04_d5/meta/development-lock.json'), \
                 patch('scripts.kaggle_e_runner.ACCEPTANCE',
                       ROOT / 'results/goal04_e/meta/development-acceptance.json'), \
                 patch('scripts.kaggle_e_runner.COUNTS', counts), \
                 patch.dict('os.environ', GOAL04_E_BASELINE_GIT=manifest['baseline_git']):
                decision, _ = approval_gate(stage / 'approval',
                    bundle_sha256=bundle_sha, plan_sha256='a' * 64, job_id=job)
                self.assertTrue(decision['holdout_access'])
                with self.assertRaises(PermissionError):
                    approval_gate(stage / 'approval', bundle_sha256='0' * 64,
                                  plan_sha256='a' * 64, job_id=job)
                approval_path.write_text(json.dumps(dict(decision,
                    holdout_access=False)), encoding='utf-8')
                with self.assertRaises(PermissionError):
                    approval_gate(stage / 'approval', bundle_sha256=bundle_sha,
                                  plan_sha256='a' * 64, job_id=job)

    def test_frozen_nine_month_calendar(self):
        months = holdout_schedule()
        plans = holdout_segments()
        self.assertEqual((len(months), len(plans)), (9, 3))
        self.assertEqual((months[0][0], months[-1][1]),
                         (ts(2023, 1), ts(2023, 10)))
        self.assertEqual(sum(p['max_new_forwards'] for p in plans), 27)
        self.assertTrue(all(tuple(p['windows']) == months for p in plans))
        self.assertEqual(schedule()[-1][1], months[0][0])

    def test_cpu_holdout_continues_d5_without_future_leakage(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cohort, events, checkpoint, _, g0, _ = toy(root, through_holdout=True)
            p0_identity, p0_sha = create_p0(checkpoint, g0,
                base_boundary=ts(2020, 1),
                mapping_sha256=checkpoint.provenance['mapping_sha256'],
                source_sha256=checkpoint.provenance['source_sha256'],
                cache_path=root / 'p0', ledger=ForwardLedger())
            previous = root / 'd5-j4'
            previous.mkdir()
            with ModelGraphReplay.create(root / 'd5.duckdb', cohort, events) as replay:
                for b, _ in schedule():
                    replay.advance(b)
                history = freeze_boundary(replay, ts(2022, 12),
                                          previous / 'snapshot-19')
                self.assertEqual(history.projection_version, 24)
                s1 = prepare('S1', history, checkpoint, repetition=1,
                    cache_path=previous / 's1-19', ledger=ForwardLedger())
                replay.advance(ts(2023, 1))
                terminal = replay.current()
            quality_path = previous / 'quality-19.json'
            quality_path.write_text('{}', encoding='utf-8')
            row_path = previous / 'window-19.json'
            row_path.write_text(json.dumps(dict(b=ts(2022, 12), e=ts(2023, 1),
                snapshot_manifest_sha256=history.snapshot_sha256,
                quality_sha256=file_sha256(quality_path))), encoding='utf-8')
            journal = dict(status='COMPLETE', terminal_replay=terminal,
                completed_windows=[dict(b=ts(2022, 12), e=ts(2023, 1),
                    row_sha256=file_sha256(row_path))],
                slots=[dict(status='COMPLETE', b=ts(2022, 12),
                    replay_version=24,
                    snapshot_manifest_sha256=history.snapshot_sha256,
                    cache_manifest_sha256=s1.cache_manifest_sha256)])
            (previous / 'journal.json').write_text(json.dumps(journal), encoding='utf-8')
            (previous / 'resources.json').write_text('{}', encoding='utf-8')
            receipt = dict(status='COMPLETE', job_id='d5-r1-j4',
                journal_sha256=file_sha256(previous / 'journal.json'),
                resources_sha256=file_sha256(previous / 'resources.json'),
                terminal_replay=terminal, last_end=ts(2023, 1),
                checkpoint_sha256=checkpoint.sha256,
                source_bundle_sha256='toy-d5-bundle',
                p0_manifest_sha256=p0_sha)
            (previous / 'receipt.json').write_text(json.dumps(receipt), encoding='utf-8')
            result = run_segment(holdout_segments()[0], cohort=cohort, events=events,
                checkpoint=checkpoint, p0_path=root / 'p0',
                p0_identity=p0_identity, p0_manifest_sha256=p0_sha,
                output=root / 'phase-e', device='cpu',
                prior_receipt=previous / 'receipt.json',
                prior_sha256=file_sha256(previous / 'receipt.json'),
                prior_source_bundle_sha256='toy-d5-bundle',
                source_bundle_sha256='toy-phase-e')
            self.assertEqual(result['status'], 'COMPLETE', result['error'])
            self.assertEqual((result['forward_attempts'], result['actual_model_calls'],
                              result['optimizer_updates']), (9, 9, 0))
            self.assertEqual([s['slot_id'] for s in result['slots']],
                             [f'r1-b{i}' for i in range(25, 34)])
            self.assertEqual(result['terminal_replay']['observed_before_ts'],
                             ts(2023, 10))
            self.assertFalse((root / 'phase-e/s1-34').exists())
            jan = json.loads((root / 'phase-e/window-25.json').read_text())
            feb = json.loads((root / 'phase-e/window-26.json').read_text())
            quality = json.loads((root / 'phase-e/quality-25.json').read_text())
            self.assertEqual(quality['coverage']['eligible_pairs'], 1)
            self.assertEqual(quality['coverage']['within_window_repeat_events'], 1)
            self.assertEqual(jan['graph_edges'] + 1, feb['graph_edges'])
            self.assertNotEqual(jan['mask_sha256'], feb['mask_sha256'])
            self.assertEqual({row['split'] for row in quality['per_user']}, {'holdout'})
            self.assertEqual(len(quality['per_user']), 3)


if __name__ == '__main__':
    unittest.main()
