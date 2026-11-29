"""D5-A synthetic CPU and static gates; no real-data quality or CUDA call."""
import ast
import csv
import hashlib
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from scripts.kaggle_d5_runner import (D4_HASHES, INPUT_SOURCES, INPUT_VERSIONS,
    PHASE_CAPS_S, RECOVERY_CAP_S, RECOVERY_SOURCE, SELECTION, WALL, JOB9_WALL,
    JOB1_RECEIPT_SHA256, JOB1_SOURCE_SHA256, JOB2_JOB5_SOURCE_SHA256,
    CURRENT_PRIOR_RECEIPTS, JOB9_KERNEL, JOB9_INPUT_SOURCE,
    JOB9_INPUT_VERSIONS, JOB10, JOB10_TRANSFER_SOURCE, NEXT_PRIORS,
    NEXT_WAVE, FINAL_WAVE, FINAL_PRIORS, JOB11_PRIOR_KERNEL, approval_gate)
from scripts.finalize_goal04_d5 import finalize
from scripts.prepare_kaggle_d5 import ROOT, SOURCES, prepare as prepare_package
from scripts.verify_kaggle_d5 import verify as verify_package
from scripts.recover_d5_spill_terminal import recover as recover_sampler_terminal, sha256 as recovery_sha256
from scripts.lock_goal04_d5 import prepare as prepare_development_lock
from src.artifacts import file_sha256
from src.benchmarking.goal04_development import (schedule, segments, run_segment,
    verify_development_counts, verify_job1_recovery)
from src.evaluation.refresh_boundary import (freeze_boundary, inherit_boundary,
    select_serving_users)
from src.evaluation.refresh_results import bootstrap_development
from src.evaluation.refresh_strategies import (ForwardLedger, create_p0,
    inherit_d4_s1, prepare)
from src.graph.model_replay import ModelGraphReplay
from tests.test_goal04_refresh_toy import toy, ts


class D5Test(unittest.TestCase):
    def test_sampler_terminal_recovery_preserves_original_and_uses_zero_forwards(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / 'original'
            output = source / 'goal04_d5'
            output.mkdir(parents=True)
            error = "FileNotFoundError: /kaggle/working/goal04_d5/spill/duckdb_temp_storage_S160K-0.tmp"
            journal = dict(status='INCOMPLETE', job_id='d5-r2-j4', error=error,
                forward_attempts=6, actual_model_calls=6, optimizer_updates=0,
                completed_windows=[{} for _ in range(6)],
                slots=[{'status': 'COMPLETE'} for _ in range(6)],
                terminal_replay={'observed_before_ts': 1672531200})
            (output / 'journal.json').write_text(json.dumps(journal), encoding='utf-8')
            (output / 'resources.json').write_text(json.dumps(
                {'spill_unavailable_reason': error}), encoding='utf-8')
            receipt = dict(status='INCOMPLETE', job_id='d5-r2-j4',
                journal_sha256=recovery_sha256(output / 'journal.json'),
                resources_sha256=recovery_sha256(output / 'resources.json'),
                terminal_replay=journal['terminal_replay'], last_end=1672531200)
            (output / 'receipt.json').write_text(json.dumps(receipt), encoding='utf-8')
            (source / 'goal04_d5_source.zip').write_bytes(b'original bundle')
            inventory = {path.relative_to(source).as_posix(): recovery_sha256(path)
                         for path in source.rglob('*') if path.is_file()}
            original_sha = recovery_sha256(output / 'receipt.json')
            result = recover_sampler_terminal(source, root / 'accepted', inventory,
                original_receipt_sha256=original_sha, verification_sha256='a' * 64)
            self.assertEqual(result['status'], 'COMPLETE_RECOVERED')
            self.assertEqual(result['recovery_model_calls'], 0)
            self.assertEqual(recovery_sha256(output / 'receipt.json'), original_sha)
            accepted = root / 'accepted/goal04_d5'
            self.assertEqual(json.loads((accepted / 'journal.json').read_text())['status'],
                             'COMPLETE')
            self.assertEqual(json.loads((accepted / 'recovery-attestation.json').read_text())
                             ['original_receipt_sha256'], original_sha)
            (source / 'goal04_d5_source.zip').unlink()
            dataset_result = recover_sampler_terminal(source, root / 'dataset-accepted', inventory,
                original_receipt_sha256=original_sha, verification_sha256='a' * 64,
                source_bundle=b'original bundle')
            self.assertEqual(dataset_result['status'], 'COMPLETE_RECOVERED')
            with self.assertRaises(FileExistsError):
                recover_sampler_terminal(source, root / 'accepted', inventory,
                    original_receipt_sha256=original_sha, verification_sha256='a' * 64)

    def test_package_has_transitive_project_imports(self):
        packaged = set(SOURCES)
        for name in packaged:
            if not name.endswith('.py'):
                continue
            for node in ast.walk(ast.parse((ROOT / name).read_text(encoding='utf-8'))):
                modules = ([alias.name for alias in node.names] if isinstance(node, ast.Import)
                           else [node.module] if isinstance(node, ast.ImportFrom) and node.module
                           else [])
                for module in modules:
                    if module.startswith(('src.', 'scripts.')):
                        path = module.replace('.', '/') + '.py'
                        if (ROOT / path).exists():
                            self.assertIn(path, packaged, f'{name} imports {path}')


    def test_exact_calendar_budget_and_orders(self):
        months = schedule()
        jobs = segments()
        self.assertEqual((len(months), len(jobs)), (24, 12))
        self.assertEqual(sum(j['max_new_forwards'] for j in jobs), 71)
        self.assertEqual({j['job_id']: j['max_wall_s'] for j in jobs
                          if j['max_wall_s'] == 43200},
                         {'d5-r1-j2': 43200, 'd5-r2-j1': 43200,
                          'd5-r1-j3': 43200, 'd5-r2-j2': 43200,
                          'd5-r3-j1': 43200, 'd5-r1-j4': 43200,
                          'd5-r2-j3': 43200, 'd5-r3-j2': 43200,
                          'd5-r2-j4': 43200, 'd5-r3-j3': 43200,
                          'd5-r3-j4': 43200})
        self.assertEqual((months[0][0], months[-1][1]),
                         (ts(2021, 1), ts(2023, 1)))
        for rep in (1, 2, 3):
            self.assertEqual(tuple(w for j in jobs if j['repetition'] == rep
                                   for w in j['windows']), months)
        self.assertEqual(jobs[0]['max_new_forwards'], 5)

    def test_frozen_development_coverage_reconciliation(self):
        audit = dict(rating_events='8', positive_events='5',
            future_positive_pairs='4', positive_active_users='2',
            within_window_repeat_events='1', eligible_pairs='2',
            eligible_users='2', eligible_movies='2',
            cold_user_pairs='1', omitted_user_pairs='0',
            cold_movie_pairs='0', omitted_movie_pairs='0',
            seen_pairs='1', pair_coverage='0.5', user_coverage='1.0')
        coverage = dict(rating_events=8, positive_events=5,
            unique_positive_pairs=4, distinct_positive_users=2,
            within_window_repeat_events=1, eligible_pairs=2,
            eligible_users=2, eligible_movies=2,
            exclusions=dict(cold_user=1, omitted_user=0, cold_movie=0,
                            omitted_movie=0, seen=1, eligible=2),
            warm_pair_coverage=.5, warm_user_coverage=1.)
        verify_development_counts(ts(2021, 1), coverage, {'2021-01': audit})
        with self.assertRaises(ValueError):
            verify_development_counts(ts(2021, 1), coverage,
                {'2021-01': dict(audit, eligible_pairs='3')})
        with self.assertRaises(ValueError):
            verify_development_counts(ts(2021, 1), coverage, {})

    def test_d4_snapshot_and_cache_continuation_is_forward_free(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cohort, events, checkpoint, _, g0, _ = toy(root)
            with ModelGraphReplay.create(root / 'd4.duckdb', cohort, events) as graph:
                original = freeze_boundary(graph, ts(2021, 1), root / 'd4-snapshot')
            ledger = ForwardLedger()
            state = prepare('S1', original, checkpoint, repetition=1,
                cache_path=root / 'd4-s1', ledger=ledger)
            self.assertEqual(ledger.attempts, 1)
            with ModelGraphReplay.create(root / 'replay.duckdb', cohort, events) as graph:
                inherited = inherit_boundary(graph, ts(2021, 1), original.snapshot,
                                              original.snapshot_sha256)
                self.assertEqual(inherited.digest, original.digest)
                loaded = inherit_d4_s1(inherited, checkpoint, cache_path=root / 'd4-s1',
                    expected_manifest_sha256=state.cache_manifest_sha256, device='cpu')
                self.assertEqual((loaded.forward_attempts, ledger.attempts), (0, 1))
                self.assertEqual(loaded.cache_manifest_sha256, state.cache_manifest_sha256)
                with self.assertRaises(FileExistsError):
                    prepare('S1', inherited, checkpoint, repetition=2,
                            cache_path=root / 'd4-s1', ledger=ForwardLedger())
                with self.assertRaises(ValueError):
                    inherit_d4_s1(replace(inherited, b=ts(2021, 2)), checkpoint,
                        cache_path=root / 'd4-s1',
                        expected_manifest_sha256=state.cache_manifest_sha256, device='cpu')
                with self.assertRaises(ValueError):
                    inherit_boundary(graph, ts(2021, 1), original.snapshot, 'bad')
            (root / 'd4-s1' / 'embeddings.pt').write_bytes(b'corrupt')
            with self.assertRaises(ValueError):
                inherit_d4_s1(original, checkpoint, cache_path=root / 'd4-s1',
                    expected_manifest_sha256=state.cache_manifest_sha256, device='cpu')

    def test_cpu_segment_inherits_first_and_refreshes_second(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cohort, events, checkpoint, _, g0, _ = toy(root)
            p0_id, p0_sha = create_p0(checkpoint, g0,
                base_boundary=ts(2020, 1),
                mapping_sha256=checkpoint.provenance['mapping_sha256'],
                source_sha256=checkpoint.provenance['source_sha256'],
                cache_path=root / 'p0', ledger=ForwardLedger())
            with ModelGraphReplay.create(root / 'd4.duckdb', cohort, events) as graph:
                history = freeze_boundary(graph, ts(2021, 1), root / 'snapshot')
                benchmark = select_serving_users(graph, history)
            s1 = prepare('S1', history, checkpoint, repetition=1,
                cache_path=root / 's1', ledger=ForwardLedger())
            report = dict(status='COMPLETE_PREFLIGHT', forward_attempts=2,
                optimizer_updates=0, benchmark=dict(
                    eligible_pool=benchmark.eligible_pool_count,
                    selected_sha256=benchmark.selected_sha256),
                rankings={s: dict(top20_sha256=s, users=len(benchmark.selected))
                          for s in ('S0', 'S1', 'S2')},
                timings_s={s: dict(serving_like_rank_s=1.)
                           for s in ('S0', 'S1', 'S2')})
            report_path = root / 'd4-report.json'
            report_path.write_text(json.dumps(report), encoding='utf-8')
            d4 = dict(snapshot=str(history.snapshot),
                snapshot_manifest_sha256=history.snapshot_sha256,
                s1=str(root / 's1'), s1_manifest_sha256=s1.cache_manifest_sha256,
                report_path=str(report_path), report_sha256=file_sha256(report_path),
                report=report)
            plan = dict(job_id='toy-d5', repetition=1,
                        windows=((ts(2021, 1), ts(2021, 2)),
                                 (ts(2021, 2), ts(2021, 3))),
                        max_new_forwards=1, max_wall_s=6300)
            with patch('src.benchmarking.goal04_development.schedule',
                       return_value=plan['windows']), \
                 patch('src.benchmarking.goal04_development.segments',
                       return_value=(plan,)), \
                 patch.dict('src.benchmarking.goal04_development.SOFT_THRESHOLDS_S',
                            dict(propagation=0, graph_setup=0,
                                 offline_quality=0, serving_ranking=0)):
                result = run_segment(plan, cohort=cohort, events=events,
                    checkpoint=checkpoint, p0_path=root / 'p0', p0_identity=p0_id,
                    p0_manifest_sha256=p0_sha, output=root / 'd5', device='cpu', d4=d4)
            self.assertEqual(result['status'], 'COMPLETE', result.get('error'))
            self.assertEqual(result['forward_attempts'], 1)
            self.assertEqual(result['actual_model_calls'], 1)
            self.assertEqual([s['status'] for s in result['slots']],
                             ['INHERITED_D4', 'COMPLETE'])
            self.assertEqual(len(result['completed_windows']), 2)
            self.assertEqual(result['terminal_replay']['observed_before_ts'], ts(2021, 3))
            quality = json.loads((root / 'd5/quality-1.json').read_text())
            self.assertEqual({r['strategy'] for r in quality['windows']},
                             {'S0', 'S1', 'S2'})
            self.assertTrue((root / 'd5/quality-2.json').exists())
            self.assertTrue(result['performance_warnings'])
            self.assertIn('offline_quality',
                          {w['phase'] for w in result['performance_warnings']})

    def test_forward_intent_survives_failure_and_no_automatic_retry(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cohort, events, checkpoint, _, g0, _ = toy(root)
            p0_id, p0_sha = create_p0(checkpoint, g0,
                base_boundary=ts(2020, 1),
                mapping_sha256=checkpoint.provenance['mapping_sha256'],
                source_sha256=checkpoint.provenance['source_sha256'],
                cache_path=root / 'p0', ledger=ForwardLedger())
            plan = dict(job_id='toy-failure', repetition=2,
                        windows=((ts(2021, 1), ts(2021, 2)),),
                        max_new_forwards=1, max_wall_s=5400)
            with patch('src.benchmarking.goal04_development.schedule',
                       return_value=plan['windows']), \
                 patch('src.benchmarking.goal04_development.segments',
                       return_value=(plan,)), \
                 patch('src.benchmarking.goal04_development.prepare',
                       side_effect=RuntimeError('injected interruption')):
                result = run_segment(plan, cohort=cohort, events=events,
                    checkpoint=checkpoint, p0_path=root / 'p0', p0_identity=p0_id,
                    p0_manifest_sha256=p0_sha, output=root / 'failed', device='cpu')
                self.assertEqual(result['status'], 'INCOMPLETE')
                self.assertEqual(result['forward_attempts'], 1)
                self.assertEqual(result['actual_model_calls'], 0)
                self.assertEqual(result['slots'][0]['status'], 'ATTEMPTED')
                persisted = json.loads((root / 'failed/journal.json').read_text())
                self.assertEqual(persisted['forward_attempts'], 1)
                with self.assertRaises(FileExistsError):
                    run_segment(plan, cohort=cohort, events=events,
                        checkpoint=checkpoint, p0_path=root / 'p0', p0_identity=p0_id,
                        p0_manifest_sha256=p0_sha, output=root / 'failed', device='cpu')

    def test_job1_v2_continuation_uses_only_b6_forward(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cohort, events, checkpoint, _, g0, _ = toy(root, through_july=True)
            p0_id, p0_sha = create_p0(checkpoint, g0,
                base_boundary=ts(2020, 1),
                mapping_sha256=checkpoint.provenance['mapping_sha256'],
                source_sha256=checkpoint.provenance['source_sha256'],
                cache_path=root / 'p0', ledger=ForwardLedger())
            with ModelGraphReplay.create(root / 'd4.duckdb', cohort, events) as graph:
                history = freeze_boundary(graph, ts(2021, 1), root / 'd4-snapshot')
                benchmark = select_serving_users(graph, history)
            s1 = prepare('S1', history, checkpoint, repetition=1,
                         cache_path=root / 'd4-s1', ledger=ForwardLedger())
            report = dict(status='COMPLETE_PREFLIGHT', forward_attempts=2,
                optimizer_updates=0, benchmark=dict(
                    eligible_pool=benchmark.eligible_pool_count,
                    selected_sha256=benchmark.selected_sha256),
                rankings={s: dict(top20_sha256=s, users=len(benchmark.selected))
                          for s in ('S0', 'S1', 'S2')},
                timings_s={s: dict(serving_like_rank_s=1.)
                           for s in ('S0', 'S1', 'S2')})
            report_path = root / 'd4-report.json'
            report_path.write_text(json.dumps(report), encoding='utf-8')
            d4 = dict(snapshot=str(history.snapshot),
                snapshot_manifest_sha256=history.snapshot_sha256,
                s1=str(root / 'd4-s1'), s1_manifest_sha256=s1.cache_manifest_sha256,
                report_path=str(report_path), report_sha256=file_sha256(report_path),
                report=report)
            windows = tuple((ts(2021, m), ts(2021, m+1)) for m in range(1, 7))
            plan = dict(job_id='d5-r1-j1', repetition=1, windows=windows,
                        max_new_forwards=5, max_wall_s=6300)
            args = dict(cohort=cohort, events=events, checkpoint=checkpoint,
                        p0_path=root / 'p0', p0_identity=p0_id,
                        p0_manifest_sha256=p0_sha, device='cpu', d4=d4,
                        source_bundle_sha256='original-source')
            def interrupt_after_b5():
                if (root / 'partial/s1-5/manifest.json').exists():
                    raise RuntimeError('injected post-forward interruption')
            with patch('src.benchmarking.goal04_development.schedule',
                       return_value=windows), \
                 patch('src.benchmarking.goal04_development.segments',
                       return_value=(plan,)):
                partial = run_segment(plan, output=root / 'partial',
                    resource_guard=interrupt_after_b5, **args)
                self.assertEqual((partial['status'], partial['forward_attempts'],
                                  len(partial['completed_windows'])), ('INCOMPLETE', 4, 4))
                self.assertEqual(partial['slots'][4]['status'], 'COMPLETE')
                (root / 'partial/resources.json').write_text('{}')
                receipt_path = root / 'partial/receipt.json'
                receipt = json.loads(receipt_path.read_text())
                receipt['resources_sha256'] = file_sha256(root / 'partial/resources.json')
                receipt_path.write_text(json.dumps(receipt))
                sha = file_sha256(receipt_path)
                verify_job1_recovery(root / 'partial', sha, 'original-source',
                                     checkpoint, p0_sha, d4)
                with patch('src.benchmarking.goal04_development.load_completed_s1',
                           wraps=__import__('src.evaluation.refresh_strategies',
                                            fromlist=['load_completed_s1']).load_completed_s1) as loaded:
                    done = run_segment(plan, output=root / 'continued',
                        recovery_root=root / 'partial', recovery_receipt_sha256=sha,
                        recovery_source_bundle_sha256='original-source',
                        **dict(args, source_bundle_sha256='new-source'))
                    self.assertEqual(loaded.call_count, 1)
                self.assertEqual((done['status'], done['forward_attempts'],
                                  done['actual_model_calls'],
                                  done['inherited_v2_model_calls']), ('COMPLETE', 5, 1, 4))
                self.assertEqual(len(done['completed_windows']), 6)
                self.assertEqual(done['slots'][4], partial['slots'][4])
                self.assertEqual(file_sha256(root / 'continued/window-4.json'),
                                 file_sha256(root / 'partial/window-4.json'))
                self.assertEqual(done['terminal_replay']['observed_before_ts'], ts(2021, 7))
                with self.assertRaises(ValueError):
                    verify_job1_recovery(root / 'partial', 'bad', 'original-source',
                                         checkpoint, p0_sha, d4)

    def test_second_segment_requires_verified_prior_and_replays_history(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cohort, events, checkpoint, _, g0, _ = toy(root)
            p0_id, p0_sha = create_p0(checkpoint, g0,
                base_boundary=ts(2020, 1),
                mapping_sha256=checkpoint.provenance['mapping_sha256'],
                source_sha256=checkpoint.provenance['source_sha256'],
                cache_path=root / 'p0', ledger=ForwardLedger())
            windows = ((ts(2021, 1), ts(2021, 2)),
                       (ts(2021, 2), ts(2021, 3)))
            plans = tuple(dict(job_id=f'd5-r2-j{i+1}', repetition=2,
                windows=(window,), max_new_forwards=1, max_wall_s=5400)
                for i, window in enumerate(windows))
            args = dict(cohort=cohort, events=events, checkpoint=checkpoint,
                        p0_path=root / 'p0', p0_identity=p0_id,
                        p0_manifest_sha256=p0_sha, device='cpu',
                        source_bundle_sha256='toy-bundle')
            with patch('src.benchmarking.goal04_development.schedule',
                       return_value=windows), \
                 patch('src.benchmarking.goal04_development.segments',
                       return_value=plans):
                first = run_segment(plans[0], output=root / 'first', **args)
                self.assertEqual(first['status'], 'COMPLETE', first['error'])
                prior = root / 'first/receipt.json'
                resources = root / 'first/resources.json'
                resources.write_text('{}', encoding='utf-8')
                receipt = json.loads(prior.read_text(encoding='utf-8'))
                receipt['resources_sha256'] = file_sha256(resources)
                prior.write_text(json.dumps(receipt), encoding='utf-8')
                with self.assertRaises(ValueError):
                    run_segment(plans[1], output=root / 'missing-prior', **args)
                second = run_segment(plans[1], output=root / 'second',
                    prior_receipt=prior, prior_sha256=file_sha256(prior),
                    prior_source_bundle_sha256='toy-bundle',
                    **dict(args, source_bundle_sha256='corrected-bundle'))
            self.assertEqual(second['status'], 'COMPLETE', second['error'])
            self.assertEqual(second['actual_model_calls'], 1)
            self.assertEqual(second['terminal_replay']['projection_version'], 3)
            with (root / 'first/snapshot-1/edges.parquet').open('ab') as stream:
                stream.write(b'corrupt')
            with patch('src.benchmarking.goal04_development.schedule',
                       return_value=windows), \
                 patch('src.benchmarking.goal04_development.segments',
                       return_value=plans):
                with self.assertRaises(ValueError):
                    run_segment(plans[1], output=root / 'corrupt-prior',
                        prior_receipt=prior, prior_sha256=file_sha256(prior),
                        prior_source_bundle_sha256='toy-bundle',
                        **dict(args, source_bundle_sha256='corrected-bundle'))

    def test_bootstrap_pairing_macro_and_invalid_samples(self):
        months = schedule()
        windows, users = [], []
        for i, (b, e) in enumerate(months):
            active = (1, 2) if i == 0 else ((1,) if i == 1 else ())
            for strategy in ('S0', 'S1', 'S2'):
                windows.append(dict(strategy=strategy, split='development',
                    full_window=True, b=b, e=e, bundle_sha256=f'b{i}',
                    eligible_users=len(active), eligible_labels=len(active),
                    mean_recall_20=0.0 if active else None,
                    mean_ndcg_20=0.0 if active else None))
                for user in active:
                    score = {('S0', 1): 0., ('S0', 2): 0.,
                             ('S1', 1): 1., ('S1', 2): 0.,
                             ('S2', 1): 0., ('S2', 2): 1.}[strategy, user]
                    users.append(dict(strategy=strategy, split='development',
                        full_window=True, b=b, e=e, raw_user_id=user,
                        bundle_sha256=f'b{i}', labels_sha256=f'l{i}',
                        relevant_count=1, recall_20=score, ndcg_20=score))
        result = bootstrap_development(users, windows, replicates=100, seed=7)
        self.assertEqual(result['distinct_users'], 2)
        self.assertEqual(result['user_windows'], 3)
        self.assertEqual(result['window_count'], 24)
        self.assertEqual(result['original_empty_windows'], 22)
        self.assertAlmostEqual(result['intervals']['S1-S0']['recall_20']['estimate'], .75)
        self.assertEqual(result, bootstrap_development(users, windows,
                                                        replicates=100, seed=7))
        self.assertGreater(result['invalid_replicates'], 0)
        with self.assertRaises(ValueError):
            bootstrap_development(users, windows[:-3], replicates=1)
        with self.assertRaises(ValueError):
            bootstrap_development(users + [users[0]], windows, replicates=1)
        with self.assertRaises(ValueError):
            bootstrap_development(users[:-1], windows, replicates=1)
        with self.assertRaises(ValueError):
            bootstrap_development([dict(users[0], split='holdout')] + users[1:],
                                  windows, replicates=1)

    def test_package_blocked_and_tamper_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(PermissionError):
                approval_gate(root)
            folder = root / 'package'
            manifest = prepare_package(folder)
            self.assertEqual(verify_package(folder)['status'],
                             'PASS_BLOCKED_PENDING_OWNER')
            self.assertEqual(set(manifest['phase_thresholds_soft_for']),
                             {'d5-r1-j2', 'd5-r2-j1', 'd5-r1-j3', 'd5-r2-j2',
                              'd5-r3-j1', *NEXT_WAVE, *FINAL_WAVE})
            metadata = json.loads((folder / 'd5-r3-j1/kernel-metadata.json').read_text())
            self.assertEqual(metadata['id'], JOB9_KERNEL)
            self.assertEqual(metadata['dataset_sources'], [JOB9_INPUT_SOURCE])
            self.assertEqual(metadata['kernel_sources'], [])
            transfer = json.loads((folder / JOB10 / 'kernel-metadata.json').read_text())
            self.assertEqual(transfer['dataset_sources'][-1], JOB10_TRANSFER_SOURCE)
            self.assertNotIn(JOB9_KERNEL, transfer['kernel_sources'])
            self.assertFalse(any(name.endswith(('.pt', '.parquet'))
                                 for name in manifest['source_sha256']))
            bad = folder / 'd5-r1-j1' / 'runner.py'
            bad.write_text(bad.read_text() + '\n# changed\n')
            with self.assertRaises(ValueError):
                verify_package(folder)

    def test_d5_approval_cannot_reuse_d4_or_change_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            selection = json.loads(SELECTION.read_text(encoding='utf-8'))
            report_sha = 'a' * 64
            decision = dict(status='OWNER_APPROVED_D5_B',
                owner_decision_reference='owner-d5b-exact-job',
                approved_source_bundle_sha256='bundle', approved_git_head='head',
                approved_plan_sha256='plan', approved_job_id='d5-r1-j1',
                approved_kernel_id='khoakp/moviegraph-v2-d5-r1-j1',
                approved_input_sha256=dict(c0=selection['checkpoint']['sha256'],
                    g0_manifest=selection['g0_snapshot_manifest_sha256'],
                    canonical=selection['canonical_source_sha256'],
                    cohort_manifest=selection['cohort_manifest_sha256'],
                    d4_report=report_sha, **D4_HASHES),
                approved_input_versions=INPUT_VERSIONS,
                approved_input_sources=INPUT_SOURCES,
                approved_prior_kernel_id=None, approved_prior_kernel_version=None,
                approved_device='cuda:0', approved_gpu='Tesla T4',
                approved_job_count=12, approved_new_forward_attempts=5,
                approved_d5_total_new_forwards=71,
                d4_consumed_forwards=2, phase_e_reserved_forwards=27,
                approved_wall_budget_s=WALL, approved_job_wall_cap_s=6300,
                approved_phase_caps_s=PHASE_CAPS_S,
                approved_quota_plan_s=104400, approved_session_limit_s=43200,
                failed_forward_counts=True, retry_policy='none',
                holdout_access=False, quality_evaluation=True,
                output_policy='private_fresh_output_independent_hash_verification',
                min_host_available_bytes=6 * 1024**3,
                min_disk_free_bytes=10 * 1024**3,
                min_gpu_free_fraction=.30)
            path = root / 'd5-owner-approval.json'
            path.write_text(json.dumps(decision), encoding='utf-8')
            args = dict(bundle_sha256='bundle', git_head='head',
                        job_id='d5-r1-j1', plan_sha256='plan',
                        report_sha256=report_sha)
            self.assertEqual(approval_gate(root, **args), decision)
            for key, bad in (('status', 'OWNER_APPROVED_D4_B'),
                             ('approved_new_forward_attempts', 6),
                             ('phase_e_reserved_forwards', 26),
                             ('quality_evaluation', False)):
                changed = dict(decision, **{key: bad})
                path.write_text(json.dumps(changed), encoding='utf-8')
                with self.assertRaises(PermissionError):
                    approval_gate(root, **args)
            recovered = dict(decision,
                approved_input_versions=dict(INPUT_VERSIONS, recovery_dataset=1),
                approved_input_sources=INPUT_SOURCES + [RECOVERY_SOURCE],
                approved_new_forward_attempts=1,
                approved_job_wall_cap_s=RECOVERY_CAP_S,
                approved_recovery_receipt_sha256='r' * 64,
                approved_recovery_source_bundle_sha256=
                    'db9ef243c54d58e9358ece0528886d2fefc1186b516d724ceb533640cfcf3003',
                approved_recovery_forward_attempts_consumed=4,
                approved_recovery_extension_s=RECOVERY_CAP_S,
                approved_recovery_max_submissions=2)
            path.write_text(json.dumps(recovered), encoding='utf-8')
            self.assertEqual(approval_gate(root, **dict(args,
                recovery_receipt_sha256='r' * 64)), recovered)
            with self.assertRaises(PermissionError):
                approval_gate(root, **dict(args, recovery_receipt_sha256='x' * 64))
            allocations = {'d5-r1-j2': 9000, 'd5-r2-j1': 6000}
            completion = dict(decision,
                approved_job_id='d5-r1-j2',
                approved_kernel_id='khoakp/moviegraph-v2-d5-r1-j2',
                approved_input_sources=INPUT_SOURCES +
                    ['khoakp/moviegraph-v2-d5-r1-j1'],
                approved_prior_kernel_id='khoakp/moviegraph-v2-d5-r1-j1',
                approved_prior_kernel_version=3,
                prior_receipt_sha256=JOB1_RECEIPT_SHA256,
                approved_prior_source_bundle_sha256=JOB1_SOURCE_SHA256,
                approved_new_forward_attempts=6,
                approved_job_wall_cap_s=43200,
                approved_quota_plan_s=None,
                approved_parallel_job_planned_s=allocations,
                approved_historical_charged_s=10475,
                approved_future_d5_reserve_s=49000,
                approved_current_quota_s=100000,
                approved_quota_safety_margin_s=3600,
                approved_future_quota_shortfall_s=0,
                approved_research_total_s=108000,
                approved_phase_e_time_reserve_s=32400,
                phase_caps_are_soft=True)
            path.write_text(json.dumps(completion), encoding='utf-8')
            self.assertEqual(approval_gate(root, **dict(args, job_id='d5-r1-j2')),
                             completion)
            for changed in (dict(completion, phase_caps_are_soft=False),
                            dict(completion, approved_current_quota_s=18000,
                                 approved_future_quota_shortfall_s=78400),
                            dict(completion, approved_prior_source_bundle_sha256='x')):
                path.write_text(json.dumps(changed), encoding='utf-8')
                with self.assertRaises(PermissionError):
                    approval_gate(root, **dict(args, job_id='d5-r1-j2'))
            second = dict(completion,
                approved_job_id='d5-r2-j1',
                approved_kernel_id='khoakp/moviegraph-v2-d5-r2-j1',
                approved_input_sources=INPUT_SOURCES,
                approved_prior_kernel_id=None,
                approved_prior_kernel_version=None,
                prior_receipt_sha256=None,
                approved_prior_source_bundle_sha256=None,
                approved_job_wall_cap_s=43200,
                quality_evaluation=False)
            path.write_text(json.dumps(second), encoding='utf-8')
            self.assertEqual(approval_gate(root, **dict(args, job_id='d5-r2-j1')),
                             second)
            current_allocations = {'d5-r1-j3': 8500, 'd5-r2-j2': 5500}
            for job_id, prior_job, quality in (
                    ('d5-r1-j3', 'd5-r1-j2', True),
                    ('d5-r2-j2', 'd5-r2-j1', False)):
                current = dict(completion,
                    approved_job_id=job_id,
                    approved_kernel_id=f'khoakp/moviegraph-v2-{job_id}',
                    approved_input_sources=INPUT_SOURCES +
                        [f'khoakp/moviegraph-v2-{prior_job}'],
                    approved_prior_kernel_id=f'khoakp/moviegraph-v2-{prior_job}',
                    approved_prior_kernel_version=1,
                    prior_receipt_sha256=CURRENT_PRIOR_RECEIPTS[job_id],
                    approved_prior_source_bundle_sha256=JOB2_JOB5_SOURCE_SHA256,
                    approved_parallel_job_planned_s=current_allocations,
                    approved_historical_charged_s=24137,
                    approved_future_d5_reserve_s=36000,
                    quality_evaluation=quality)
                path.write_text(json.dumps(current), encoding='utf-8')
                self.assertEqual(approval_gate(root, **dict(args, job_id=job_id)),
                                 current)
                for changed in (
                        dict(current, approved_prior_kernel_version=2),
                        dict(current, prior_receipt_sha256='x' * 64),
                        dict(current, approved_historical_charged_s=24136),
                        dict(current, approved_parallel_job_planned_s=allocations)):
                    path.write_text(json.dumps(changed), encoding='utf-8')
                    with self.assertRaises(PermissionError):
                        approval_gate(root, **dict(args, job_id=job_id))

                waived = dict(current, owner_time_gate_waiver=True,
                    owner_time_gate_waiver_reference='Owner run Job 3/6 despite time estimate',
                    approved_current_quota_s=None,
                    approved_future_quota_shortfall_s=None,
                    approved_future_d5_reserve_s=39389)
                path.write_text(json.dumps(waived), encoding='utf-8')
                self.assertEqual(approval_gate(root, **dict(args, job_id=job_id)),
                                 waived)
                path.write_text(json.dumps(dict(waived,
                    owner_time_gate_waiver_reference='')), encoding='utf-8')
                with self.assertRaises(PermissionError):
                    approval_gate(root, **dict(args, job_id=job_id))

            job9_planned = {'d5-r1-j3': 8500, 'd5-r2-j2': 5500,
                            'd5-r3-j1': 5500}
            job9 = dict(completion,
                approved_job_id='d5-r3-j1',
                approved_kernel_id=JOB9_KERNEL,
                approved_input_sources=[JOB9_INPUT_SOURCE],
                approved_input_versions=JOB9_INPUT_VERSIONS,
                approved_prior_kernel_id=None,
                approved_prior_kernel_version=None,
                prior_receipt_sha256=None,
                approved_prior_source_bundle_sha256=None,
                approved_parallel_job_planned_s=job9_planned,
                approved_historical_charged_s=24137,
                approved_future_d5_reserve_s=30000,
                approved_current_quota_s=100000,
                approved_future_quota_shortfall_s=None,
                approved_wall_budget_s=JOB9_WALL,
                approved_research_total_s=115200,
                owner_research_cap_extension_reference='Owner approved 32 hours',
                approved_forward_accounting_policy='scheduled_100_attempts_separate_no_hard_cap',
                owner_forward_accounting_reference='Owner removed hard attempt cap',
                quality_evaluation=False)
            path.write_text(json.dumps(job9), encoding='utf-8')
            self.assertEqual(approval_gate(root, **dict(args, job_id='d5-r3-j1')),
                             job9)
            for bad in (
                    dict(job9, approved_parallel_job_planned_s={'d5-r3-j1': 5500}),
                    dict(job9, approved_current_quota_s=9000),
                    dict(job9, approved_future_d5_reserve_s=40000),
                    dict(job9, approved_job_wall_cap_s=5400),
                    dict(job9, approved_input_sources=INPUT_SOURCES),
                    dict(job9, owner_time_gate_waiver=True),
                    dict(job9, owner_research_cap_extension_reference=''),
                    dict(job9, approved_forward_accounting_policy='hard_cap_100'),
                    dict(job9, owner_forward_accounting_reference=''),
                    dict(job9, approved_research_total_s=108000),
                    dict(job9, prior_receipt_sha256='x' * 64)):
                path.write_text(json.dumps(bad), encoding='utf-8')
                with self.assertRaises(PermissionError):
                    approval_gate(root, **dict(args, job_id='d5-r3-j1'))

            planned = {job: seconds for job, seconds in
                       (('d5-r1-j4', 9000), ('d5-r2-j3', 6000), (JOB10, 6000))}
            for job_id in sorted(NEXT_WAVE):
                prior_kernel = (JOB9_KERNEL if job_id == JOB10 else
                    f"khoakp/moviegraph-v2-{job_id[:-1]}{int(job_id[-1])-1}")
                next_job = dict(job9,
                    approved_job_id=job_id,
                    approved_kernel_id=f'khoakp/moviegraph-v2-{job_id}',
                    approved_input_sources=INPUT_SOURCES +
                        ([JOB10_TRANSFER_SOURCE] if job_id == JOB10 else
                         [prior_kernel]),
                    approved_input_versions=dict(INPUT_VERSIONS,
                        **({'job9_transfer_dataset': 1} if job_id == JOB10 else {})),
                    approved_prior_kernel_id=prior_kernel,
                    approved_prior_kernel_version=NEXT_PRIORS[job_id][0],
                    prior_receipt_sha256=NEXT_PRIORS[job_id][1],
                    approved_prior_source_bundle_sha256=NEXT_PRIORS[job_id][2],
                    approved_parallel_job_planned_s=planned,
                    approved_historical_charged_s=44326,
                    approved_future_d5_reserve_s=50000,
                    approved_future_quota_shortfall_s=3400,
                    approved_research_time_policy='planning_estimate_no_cumulative_stop',
                    owner_research_time_policy_reference='Owner removed D/E time ceiling',
                    quality_evaluation=job_id == 'd5-r1-j4')
                path.write_text(json.dumps(next_job), encoding='utf-8')
                self.assertEqual(approval_gate(root, **dict(args, job_id=job_id)),
                                 next_job)
                for bad in (dict(next_job, prior_receipt_sha256='x' * 64),
                            dict(next_job, approved_research_time_policy='hard_cap'),
                            dict(next_job, approved_current_quota_s=24000),
                            dict(next_job, approved_job_wall_cap_s=5400)):
                    path.write_text(json.dumps(bad), encoding='utf-8')
                    with self.assertRaises(PermissionError):
                        approval_gate(root, **dict(args, job_id=job_id))

            final_planned = {'d5-r2-j4': 8000, 'd5-r3-j3': 8000}
            for job_id in final_planned:
                prior_kernel = (JOB11_PRIOR_KERNEL if job_id == 'd5-r3-j3' else
                                'khoakp/moviegraph-v2-d5-r2-j3')
                final = dict(job9,
                    approved_job_id=job_id,
                    approved_kernel_id=f'khoakp/moviegraph-v2-{job_id}',
                    approved_input_sources=INPUT_SOURCES + [prior_kernel],
                    approved_input_versions=INPUT_VERSIONS,
                    approved_prior_kernel_id=prior_kernel,
                    approved_prior_kernel_version=FINAL_PRIORS[job_id][0],
                    prior_receipt_sha256=FINAL_PRIORS[job_id][1],
                    approved_prior_source_bundle_sha256=FINAL_PRIORS[job_id][2],
                    approved_parallel_job_planned_s=final_planned,
                    approved_current_quota_s=21000,
                    approved_quota_safety_margin_s=3600,
                    approved_job_wall_cap_s=43200,
                    approved_quota_plan_s=None,
                    approved_research_time_policy='planning_estimate_no_cumulative_stop',
                    phase_caps_are_soft=True,
                    quality_evaluation=False)
                path.write_text(json.dumps(final), encoding='utf-8')
                self.assertEqual(approval_gate(root, **dict(args, job_id=job_id)), final)
                for bad in (dict(final, approved_current_quota_s=18000),
                            dict(final, prior_receipt_sha256='x' * 64),
                            dict(final, approved_parallel_job_planned_s={job_id: 8000}),
                            dict(final, approved_job_wall_cap_s=5400)):
                    path.write_text(json.dumps(bad), encoding='utf-8')
                    with self.assertRaises(PermissionError):
                        approval_gate(root, **dict(args, job_id=job_id))

    def test_synthetic_finalizer_checks_all_receipts_and_macro(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            outputs = {}
            for plan in segments():
                job_id, rep = plan['job_id'], plan['repetition']
                folder = root / job_id
                folder.mkdir()
                outputs[job_id] = folder
                (folder / 'resources.json').write_text('{}')
                done = []
                for i, (b, e) in enumerate(plan['windows']):
                    month = (int(job_id[-1]) - 1) * 6 + i + 1
                    row = dict(b=b, e=e, mapping_sha256='mapping',
                        catalog_sha256='catalog', mask_sha256=f'mask-{month}',
                        snapshot_manifest_sha256=f'snapshot-{rep}-{month}',
                        replay_version=month, watermark=month,
                        graph_edges=month, edges_sha256=f'edges-{month}',
                        degrees_sha256=f'degrees-{month}',
                        coo_sha256=f'coo-{month}',
                        serving_selected_sha256=f'users-{month}', serving_pool=1,
                        serving_selected_count=1, boundary_preparation_s=1.0,
                        strategy_timings={s: dict(prepare_wall_s=2.0)
                                          for s in ('S0', 'S1', 'S2')},
                        serving={s: dict(users=1, measured_seconds=3.0,
                            top20_sha256='digest',
                            status='INHERITED_D4' if rep == 1 and month == 1 else 'OK')
                            for s in ('S0', 'S1', 'S2')},
                        s1_forward_status='INHERITED_D4' if rep == 1 and month == 1
                                          else 'COMPLETE')
                    if rep == 1:
                        quality = dict(windows=[], per_user=[])
                        for strategy, score in (('S0', .2), ('S1', .4), ('S2', .1)):
                            quality['windows'].append(dict(strategy=strategy,
                                split='development', full_window=True, b=b, e=e,
                                bundle_sha256=f'bundle-{month}', eligible_users=1,
                                eligible_labels=1, mean_recall_20=score,
                                mean_ndcg_20=score))
                            quality['per_user'].append(dict(strategy=strategy,
                                split='development', full_window=True, b=b, e=e,
                                raw_user_id=42, bundle_sha256=f'bundle-{month}',
                                labels_sha256=f'labels-{month}', relevant_count=1,
                                recall_20=score, ndcg_20=score))
                        quality_path = folder / f'quality-{month}.json'
                        row['coverage'] = dict(b=b, e=e, eligible_users=1,
                            eligible_pairs=1, warm_pair_coverage=1.0,
                            warm_user_coverage=1.0,
                            exclusions=dict(eligible=1))
                        quality['coverage'] = row['coverage']
                        quality_path.write_text(json.dumps(quality))
                        row['quality_sha256'] = file_sha256(quality_path)
                    path = folder / f'window-{month}.json'
                    path.write_text(json.dumps(row))
                    done.append(dict(b=b, e=e, row_sha256=file_sha256(path),
                                     artifact_write_s=.001))
                prior = None
                if not job_id.endswith('-j1'):
                    previous = job_id[:-1] + str(int(job_id[-1]) - 1)
                    prior = file_sha256(outputs[previous] / 'receipt.json')
                journal = dict(status='COMPLETE', job_id=job_id, repetition=rep,
                    source_bundle_sha256=f'source-{job_id}', checkpoint_sha256='c0',
                    p0_manifest_sha256='p0', prior_receipt_sha256=prior,
                    forward_attempts=plan['max_new_forwards'],
                    actual_model_calls=plan['max_new_forwards'], optimizer_updates=0,
                    slots=[dict(slot_id=f'r{rep}-b{(int(job_id[-1])-1)*6+i+1}',
                        b=b, status='INHERITED_D4' if rep == 1 and
                        job_id.endswith('-j1') and i == 0 else 'COMPLETE',
                        snapshot_manifest_sha256=f'snapshot-{rep}-{(int(job_id[-1])-1)*6+i+1}',
                        replay_version=(int(job_id[-1])-1)*6+i+1,
                        watermark=(int(job_id[-1])-1)*6+i+1,
                        cache_manifest_sha256='cache')
                        for i, (b, _) in enumerate(plan['windows'])],
                    completed_windows=done,
                    terminal_replay=dict(observed_before_ts=plan['windows'][-1][1]))
                journal_path = folder / 'journal.json'
                journal_path.write_text(json.dumps(journal))
                receipt = dict(status='COMPLETE', job_id=job_id,
                    journal_sha256=file_sha256(journal_path),
                    resources_sha256=file_sha256(folder / 'resources.json'))
                (folder / 'receipt.json').write_text(json.dumps(receipt))
            result = finalize(outputs, root / 'summary')
            self.assertEqual(result['d5_new_forward_attempts'], 71)
            self.assertEqual(result['quality_strategy_windows'], 72)
            self.assertEqual(result['serving_strategy_windows'], 216)
            self.assertEqual(len(result['source_bundle_sha256_by_job']), 12)
            self.assertAlmostEqual(result['paired']['macro']['S1-S0']['recall_20'], .2)
            self.assertEqual(result['bootstrap']['valid_replicates'], 2000)
            for name, expected in (('resource-costs.csv', 216),
                                   ('monthly-quality.csv', 72)):
                with (root / 'summary' / name).open(encoding='utf-8') as stream:
                    records = list(csv.DictReader(stream))
                    self.assertEqual(len(records), expected)
                    if name == 'resource-costs.csv':
                        self.assertEqual(records[0]['timing_basis'], 'D4_INHERITED_MIXED_SETUP')
                        self.assertEqual(records[0]['fully_charged_if_alone_s'], '')
            plan = [dict(s, windows=[list(w) for w in s['windows']]) for s in segments()]
            package = root / 'package'
            package.mkdir()
            (package / 'package-manifest.json').write_text(json.dumps(dict(jobs=plan,
                plan_sha256=hashlib.sha256(json.dumps(plan, sort_keys=True,
                    separators=(',', ':')).encode()).hexdigest(),
                git_head='toy', input_sha256={})))
            (package / 'execution-plan.json').write_text(json.dumps(plan))
            accepted = ['d4-p0', 'r1-b1']
            for item in segments():
                folder = outputs[item['job_id']]
                accepted.extend(slot['slot_id'] for slot in json.loads(
                    (folder / 'journal.json').read_text())['slots']
                    if slot['status'] == 'COMPLETE')
                if item['job_id'].endswith('-j4'):
                    (folder / 'replay.duckdb').write_bytes(b'toy replay')
                    (folder / 'snapshot-24').mkdir()
                    (folder / 'snapshot-24/manifest.json').write_text('{}')
            ledger_path = root / 'ledger.json'
            ledger_path.write_text(json.dumps(dict(accepted_scheduled_forwards=73,
                optimizer_updates=0, accepted_slots=accepted, uncertain_attempts=[],
                technical_recovery_attempts=[])))
            protocol = root / 'protocol.md'
            protocol.write_text('toy protocol')
            locked = prepare_development_lock(outputs, root / 'summary', ledger_path,
                package, protocol, root / 'development-lock.json')
            self.assertEqual(len(locked['accepted_slots']), 73)
            self.assertEqual(set(locked['terminal_by_repetition']), {'1', '2', '3'})
            (outputs['d5-r2-j1'] / 'resources.json').write_text('changed')
            with self.assertRaises(ValueError):
                finalize(outputs, root / 'other-summary')


if __name__ == '__main__':
    unittest.main()
