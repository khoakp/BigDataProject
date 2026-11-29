"""Approval-gated D5 segment coordinator; each call is one fresh job, not a repetition."""
from __future__ import annotations

import json
import os
import shutil
import torch
import duckdb
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Callable

from src.artifacts import file_sha256
from src.benchmarking.goal04_refresh import ORDERS, _next_month
from src.evaluation.refresh_boundary import (RankRequest, freeze_boundary,
    inherit_boundary, inherit_verified_boundary, make_quality_bundle,
    select_serving_users)
from src.evaluation.refresh_results import evaluate_quality
from src.evaluation.refresh_strategies import (ForwardLedger, VerifiedC0,
    inherit_d4_s1, load_completed_s1, prepare, rank_users)
from src.graph.model_replay import ModelGraphReplay, load_projection_snapshot
from src.models.refresh_cache import load_verified


FIRST = 1609459200
END = 1672531200
HOLDOUT_END = 1696118400
SOFT_THRESHOLDS_S = dict(propagation=60, graph_setup=300,
                         offline_quality=900, serving_ranking=300)


def schedule() -> tuple[tuple[int, int], ...]:
    months = []
    b = FIRST
    while b < END:
        e = _next_month(b)
        months.append((b, e))
        b = e
    if len(months) != 24 or months[-1][1] != END:
        raise AssertionError('Development calendar changed')
    return tuple(months)


def segments() -> tuple[dict, ...]:
    months = schedule()
    return tuple(dict(job_id=f'd5-r{rep}-j{part+1}', repetition=rep,
                      windows=months[part*6:(part+1)*6],
                      max_new_forwards=5 if rep == 1 and part == 0 else 6,
                      max_wall_s=(43200 if (rep, part) in ((1, 1), (2, 0),
                                                          (1, 2), (2, 1), (3, 0),
                                                          (1, 3), (2, 2), (3, 1),
                                                          (2, 3), (3, 2), (3, 3)) else
                                  6300 if rep == 1 else 5400))
                 for rep in (1, 2, 3) for part in range(4))


def holdout_schedule() -> tuple[tuple[int, int], ...]:
    months = []
    b = END
    while b < HOLDOUT_END:
        e = _next_month(b)
        months.append((b, e))
        b = e
    if len(months) != 9 or months[-1][1] != HOLDOUT_END:
        raise AssertionError('Final holdout calendar changed')
    return tuple(months)


def holdout_segments() -> tuple[dict, ...]:
    months = holdout_schedule()
    return tuple(dict(job_id=f'e-r{rep}-j1', repetition=rep,
                      phase='E', windows=months, max_new_forwards=9)
                 for rep in (1, 2, 3))


def _atomic_json(path: Path, payload: dict) -> None:
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', encoding='utf-8') as stream:
        json.dump(payload, stream, sort_keys=True, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)
    if os.name != 'nt':
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)


def verify_development_counts(b: int, coverage: dict, counts_audit: dict) -> None:
    month = datetime.fromtimestamp(b, timezone.utc).strftime('%Y-%m')
    audit = counts_audit.get(month)
    if audit is None:
        raise ValueError('Development count audit row missing')
    fields = dict(rating_events='rating_events',
        positive_events='positive_events',
        unique_positive_pairs='future_positive_pairs',
        distinct_positive_users='positive_active_users',
        within_window_repeat_events='within_window_repeat_events',
        eligible_pairs='eligible_pairs', eligible_users='eligible_users',
        eligible_movies='eligible_movies')
    excluded = dict(cold_user='cold_user_pairs',
        omitted_user='omitted_user_pairs', cold_movie='cold_movie_pairs',
        omitted_movie='omitted_movie_pairs', seen='seen_pairs',
        eligible='eligible_pairs')
    def differs(key: str, value: str) -> bool:
        expected = None if audit[value] in ('', None) else float(audit[value])
        actual = coverage[key]
        return ((actual is None) != (expected is None) or
                (actual is not None and abs(actual - expected) > 1e-12))
    if (any(coverage[key] != int(audit[value]) for key, value in fields.items()) or
            any(coverage['exclusions'][key] != int(audit[value])
                for key, value in excluded.items()) or
            any(differs(key, value)
                for key, value in (('warm_pair_coverage', 'pair_coverage'),
                                   ('warm_user_coverage', 'user_coverage')))):
        raise ValueError('Development coverage differs from frozen count audit')


def verify_job1_recovery(root: Path, receipt_sha256: str,
                         source_bundle_sha256: str, checkpoint: VerifiedC0,
                         p0_manifest_sha256: str, d4: dict) -> dict:
    """Verify all durable v2 slots before any resumed model call."""
    root = Path(root)
    if file_sha256(root / 'receipt.json') != receipt_sha256:
        raise ValueError('Recovery receipt changed')
    receipt = json.loads((root / 'receipt.json').read_text(encoding='utf-8'))
    journal_path = root / 'journal.json'
    resources_path = root / 'resources.json'
    if (file_sha256(journal_path) != receipt.get('journal_sha256') or
            file_sha256(resources_path) != receipt.get('resources_sha256')):
        raise ValueError('Recovery journal or resources changed')
    journal = json.loads(journal_path.read_text(encoding='utf-8'))
    if (receipt.get('status') != journal.get('status') or journal['status'] != 'INCOMPLETE' or
            receipt['job_id'] != journal['job_id'] or journal['job_id'] != 'd5-r1-j1' or
            receipt['source_bundle_sha256'] != source_bundle_sha256 or
            journal['source_bundle_sha256'] != source_bundle_sha256 or
            journal['checkpoint_sha256'] != checkpoint.sha256 or
            journal['source_sha256'] != checkpoint.provenance['source_sha256'] or
            journal['p0_manifest_sha256'] != p0_manifest_sha256 or
            journal['forward_attempts'] != 4 or journal['actual_model_calls'] != 4 or
            journal['optimizer_updates'] != 0 or len(journal['completed_windows']) != 4 or
            len(journal['slots']) != 5 or receipt['forward_attempts'] != 4):
        raise ValueError('Recovery ledger/provenance mismatch')
    if (journal['slots'][0]['status'] != 'INHERITED_D4' or
            journal['slots'][0]['cache_manifest_sha256'] != d4['s1_manifest_sha256'] or
            journal['slots'][0]['snapshot_manifest_sha256'] != d4['snapshot_manifest_sha256']):
        raise ValueError('Recovery D4 inherited slot mismatch')
    for index in range(1, 6):
        slot = journal['slots'][index-1]
        b, e = schedule()[index-1]
        if (slot['slot_id'] != f'r1-b{index}' or slot['b'] != b or
                slot['replay_version'] != index or
                slot['status'] != ('INHERITED_D4' if index == 1 else 'COMPLETE')):
            raise ValueError('Recovery slot order mismatch')
        if index <= 4:
            completed = journal['completed_windows'][index-1]
            row_path = root / f'window-{index}.json'
            quality_path = root / f'quality-{index}.json'
            if (completed['b'] != b or completed['e'] != e or
                    file_sha256(row_path) != completed['row_sha256']):
                raise ValueError('Completed recovery window changed')
            row = json.loads(row_path.read_text(encoding='utf-8'))
            if (row['b'] != b or row['e'] != e or
                    row['snapshot_manifest_sha256'] != slot['snapshot_manifest_sha256'] or
                    file_sha256(quality_path) != row['quality_sha256']):
                raise ValueError('Completed recovery quality changed')
        if index == 1:
            continue
        snapshot = root / f'snapshot-{index}'
        cache = root / f's1-{index}'
        if file_sha256(snapshot / 'manifest.json') != slot['snapshot_manifest_sha256']:
            raise ValueError('Recovery snapshot manifest changed')
        manifest, _, _ = load_projection_snapshot(snapshot,
            expected_mapping=checkpoint.provenance['mapping_sha256'],
            expected_version=index, expected_boundary=b,
            expected_source=checkpoint.provenance['source_sha256'], materialize=False)
        if manifest['canonical_watermark_event_id'] != slot['watermark']:
            raise ValueError('Recovery watermark mismatch')
        identity = json.loads((cache / 'manifest.json').read_text(encoding='utf-8'))['identity']
        if (identity['repetition'] != 1 or identity['strategy'] != 'S1' or
                identity['checkpoint_sha256'] != checkpoint.sha256 or
                identity['snapshot_sha256'] != slot['snapshot_manifest_sha256'] or
                identity['projection_version'] != index or identity['boundary'] != b):
            raise ValueError('Recovery cache identity mismatch')
        load_verified(cache, identity,
                      expected_manifest_sha256=slot['cache_manifest_sha256'])
    return journal


def run_segment(plan: dict, *, cohort: Path, events: Path, checkpoint: VerifiedC0,
                p0_path: Path, p0_identity: dict, p0_manifest_sha256: str,
                output: Path, device: str = 'cuda:0',
                d4: dict | None = None, prior_receipt: Path | None = None,
                prior_sha256: str | None = None,
                prior_source_bundle_sha256: str | None = None,
                source_bundle_sha256: str | None = None,
                resource_guard: Callable[[], None] | None = None,
                counts_audit: dict | None = None,
                recovery_root: Path | None = None,
                recovery_receipt_sha256: str | None = None,
                recovery_source_bundle_sha256: str | None = None) -> dict:
    """Never retries a forward. A fresh invocation needs a fresh output directory."""
    holdout = plan.get('phase') == 'E'
    canonical = {s['job_id']: s for s in (holdout_segments() if holdout else segments())}
    if plan.get('job_id') not in canonical or {
            **plan, 'windows': tuple(tuple(w) for w in plan.get('windows', ()))
            } != canonical[plan['job_id']]:
        raise ValueError('Unapproved experiment segment')
    rep, windows = plan['repetition'], tuple(tuple(w) for w in plan['windows'])
    all_windows = schedule() + holdout_schedule() if holdout else schedule()
    first_index = all_windows.index(windows[0])
    recovery = None
    recovery_verify_s = 0.0
    if recovery_root is not None:
        if (plan['job_id'] != 'd5-r1-j1' or d4 is None or
                not recovery_receipt_sha256 or not recovery_source_bundle_sha256):
            raise ValueError('Recovery applies only to verified Job 1 v2')
        recovery_tick = perf_counter()
        recovery = verify_job1_recovery(recovery_root, recovery_receipt_sha256,
            recovery_source_bundle_sha256, checkpoint, p0_manifest_sha256, d4)
        recovery_verify_s = perf_counter() - recovery_tick
    if rep == 1 and first_index == 0:
        if (d4 is None or file_sha256(Path(d4['report_path'])) != d4['report_sha256'] or
                json.loads(Path(d4['report_path']).read_text(encoding='utf-8')) != d4['report'] or
                d4['report'].get('status') != 'COMPLETE_PREFLIGHT' or
                d4['report'].get('forward_attempts') != 2 or
                d4['report'].get('optimizer_updates') != 0):
            raise ValueError('Original D4 v5 report is unavailable or changed')
    previous = None
    if first_index:
        if prior_receipt is None or prior_sha256 is None or file_sha256(prior_receipt) != prior_sha256:
            raise ValueError('Verified previous segment receipt required')
        previous = json.loads(prior_receipt.read_text(encoding='utf-8'))
        prior_root = prior_receipt.parent
        prior_journal = json.loads((prior_root / 'journal.json').read_text(encoding='utf-8'))
        if (previous.get('journal_sha256') != file_sha256(prior_root / 'journal.json') or
                previous.get('resources_sha256') != file_sha256(prior_root / 'resources.json') or
                prior_journal.get('status') != 'COMPLETE' or
                prior_journal.get('terminal_replay') != previous.get('terminal_replay') or
                (len(prior_journal.get('completed_windows', ())) != 6 and
                 not checkpoint.toy_cpu)):
            raise ValueError('Prior segment evidence is incomplete or changed')
        for i, completed in enumerate(prior_journal['completed_windows']):
            month = (int(previous['job_id'][-1]) - 1) * 6 + i + 1
            window_path = prior_root / f'window-{month}.json'
            if file_sha256(window_path) != completed['row_sha256']:
                raise ValueError('Prior segment window output changed')
            window_row = json.loads(window_path.read_text(encoding='utf-8'))
            if rep == 1 and file_sha256(prior_root / f'quality-{month}.json') != window_row['quality_sha256']:
                raise ValueError('Prior segment quality output changed')
            slot = prior_journal['slots'][i]
            if slot['status'] == 'INHERITED_D4':
                continue
            if slot['status'] != 'COMPLETE':
                raise ValueError('Prior S1 slot is not complete')
            cache = prior_root / f's1-{month}'
            manifest_path = cache / 'manifest.json'
            if (file_sha256(manifest_path) != slot['cache_manifest_sha256'] or
                    file_sha256(prior_root / f'snapshot-{month}' / 'manifest.json') !=
                    slot['snapshot_manifest_sha256']):
                raise ValueError('Prior S1 cache or snapshot manifest changed')
            load_projection_snapshot(prior_root / f'snapshot-{month}',
                expected_mapping=checkpoint.provenance['mapping_sha256'],
                expected_version=slot['replay_version'],
                expected_boundary=slot['b'],
                expected_source=checkpoint.provenance['source_sha256'],
                materialize=False)
            identity = json.loads(manifest_path.read_text(encoding='utf-8'))['identity']
            load_verified(cache, identity,
                          expected_manifest_sha256=slot['cache_manifest_sha256'])
        expected_prior = (f'd5-r{rep}-j4' if holdout else
                          f'd5-r{rep}-j{int(plan["job_id"][-1])-1}')
        if (previous.get('status') != 'COMPLETE' or
                previous.get('job_id') != expected_prior or
                previous.get('last_end') != windows[0][0] or
                previous.get('checkpoint_sha256') != checkpoint.sha256 or
                previous.get('source_bundle_sha256') != (
                    prior_source_bundle_sha256 or source_bundle_sha256) or
                previous.get('p0_manifest_sha256') != p0_manifest_sha256):
            raise ValueError('Previous segment chain mismatch')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'spill').mkdir()
    journal_path = output / 'journal.json'
    journal = dict(status='INCOMPLETE', job_id=plan['job_id'], repetition=rep,
                   checkpoint_sha256=checkpoint.sha256,
                   source_bundle_sha256=source_bundle_sha256,
                   source_sha256=checkpoint.provenance['source_sha256'],
                   p0_manifest_sha256=p0_manifest_sha256,
                   prior_receipt_sha256=prior_sha256,
                   slots=[], forward_attempts=0, optimizer_updates=0,
                   completed_windows=[], performance_warnings=[], error=None)
    if recovery is not None:
        copy_tick = perf_counter()
        journal['slots'] = recovery['slots'].copy()
        journal['forward_attempts'] = 4
        journal['completed_windows'] = recovery['completed_windows'].copy()
        journal['recovery_receipt_sha256'] = recovery_receipt_sha256
        journal['recovery_source_bundle_sha256'] = recovery_source_bundle_sha256
        for index in range(1, 6):
            if index <= 4:
                for name in (f'window-{index}.json', f'quality-{index}.json'):
                    shutil.copy2(Path(recovery_root) / name, output / name)
            if index >= 2:
                for prefix in ('snapshot', 's1'):
                    shutil.copytree(Path(recovery_root) / f'{prefix}-{index}',
                                    output / f'{prefix}-{index}')
        journal['recovery_verify_s'] = recovery_verify_s
        journal['recovery_copy_s'] = perf_counter() - copy_tick
    _atomic_json(journal_path, journal)
    def progress(phase: str) -> None:
        journal['phase'] = phase
        journal['phase_utc'] = datetime.now(timezone.utc).isoformat()
        _atomic_json(journal_path, journal)
    started = perf_counter()
    ledger = ForwardLedger()
    try:
        replay_tick = perf_counter()
        with ModelGraphReplay.create(output / 'replay.duckdb', cohort, events,
                                     duckdb_config={'memory_limit': '1GB', 'threads': '1',
                                                    'temp_directory': str(output / 'spill')}) as replay:
            journal['replay_initialization_s'] = perf_counter() - replay_tick
            resume_index = 4 if recovery is not None else first_index
            reconstruct_tick = perf_counter()
            for b, _ in all_windows[:resume_index]:
                replay.advance(b)
            if recovery is not None:
                journal['recovery_replay_s'] = perf_counter() - reconstruct_tick
                _atomic_json(journal_path, journal)
            if replay.current()['projection_version'] != resume_index:
                raise ValueError('Replay version reconstruction mismatch')
            if previous is not None:
                replay.advance(windows[0][0])
                if replay.current() != previous['terminal_replay']:
                    different = [key for key, value in replay.current().items()
                                 if value != previous['terminal_replay'].get(key)]
                    raise ValueError(f'Reconstructed replay differs from prior segment: {different}')
            for offset, (b, e) in enumerate(windows[resume_index-first_index:],
                                             start=resume_index-first_index):
                progress(f'{b}:boundary')
                if resource_guard:
                    resource_guard()
                index = first_index + offset
                inherited = rep == 1 and index == 0
                recovered = recovery is not None and index == 4
                tick = perf_counter()
                graph_timing = {}
                if recovered:
                    history = inherit_verified_boundary(replay, b,
                        output / 'snapshot-5', recovery['slots'][4]['snapshot_manifest_sha256'],
                        expected_version=5)
                elif inherited:
                    if d4 is None:
                        raise ValueError('D4 evidence required for inherited slot')
                    history = inherit_boundary(replay, b, Path(d4['snapshot']),
                                               d4['snapshot_manifest_sha256'])
                else:
                    history = freeze_boundary(replay, b, output / f'snapshot-{index+1}',
                                              profile_timings=graph_timing)
                replay_s = perf_counter() - tick
                if history.projection_version != index + 1 or history.b != b:
                    raise ValueError('Boundary/version mismatch')
                benchmark = select_serving_users(replay, history)
                if inherited and (benchmark.selected_sha256 != d4['report']['benchmark']['selected_sha256']
                                  or benchmark.eligible_pool_count != d4['report']['benchmark']['eligible_pool']):
                    raise ValueError('D4 serving cohort differs from reconstructed history')
                states, serving, scopes = {}, {}, {}
                for strategy in ORDERS[rep]:
                    progress(f'{b}:{strategy}:prepare')
                    scoped = {}
                    prepare_tick = perf_counter()
                    if device == 'cuda:0':
                        torch.cuda.reset_peak_memory_stats(0)
                    if strategy == 'S1' and recovered:
                        state = load_completed_s1(history, checkpoint,
                            cache_path=output / 's1-5',
                            expected_manifest_sha256=recovery['slots'][4]['cache_manifest_sha256'],
                            device=device, timings=scoped)
                    elif strategy == 'S1' and inherited:
                        state = inherit_d4_s1(history, checkpoint,
                            cache_path=Path(d4['s1']),
                            expected_manifest_sha256=d4['s1_manifest_sha256'],
                            device=device, timings=scoped)
                        journal['slots'].append(dict(slot_id='r1-b1', b=b,
                            status='INHERITED_D4', inherited=True,
                            cache_manifest_sha256=d4['s1_manifest_sha256'],
                            snapshot_manifest_sha256=history.snapshot_sha256,
                            replay_version=history.projection_version,
                            watermark=history.canonical_watermark_event_id))
                        _atomic_json(journal_path, journal)
                    else:
                        if strategy == 'S1':
                            slot = dict(slot_id=f'r{rep}-b{index+1}', b=b,
                                        status='ATTEMPTED', inherited=False,
                                        snapshot_manifest_sha256=history.snapshot_sha256,
                                        replay_version=history.projection_version,
                                        watermark=history.canonical_watermark_event_id)
                            journal['slots'].append(slot)
                            journal['forward_attempts'] += 1
                            _atomic_json(journal_path, journal)  # durable intent before model call
                        state = prepare(strategy, history, checkpoint, repetition=rep,
                            cache_path=output / f's1-{index+1}' if strategy == 'S1' else None,
                            p0_path=p0_path, p0_identity=p0_identity,
                            p0_manifest_sha256=p0_manifest_sha256,
                            ledger=ledger, timings=scoped, device=device)
                        if strategy == 'S1':
                            if scoped.get('propagation_s', 0) > SOFT_THRESHOLDS_S['propagation']:
                                journal['performance_warnings'].append(dict(
                                    b=b, strategy='S1', phase='propagation',
                                    elapsed_s=scoped['propagation_s'],
                                    threshold_s=SOFT_THRESHOLDS_S['propagation']))
                            slot.update(status='COMPLETE', cache_manifest_sha256=state.cache_manifest_sha256)
                            _atomic_json(journal_path, journal)
                    scoped['prepare_wall_s'] = perf_counter() - prepare_tick
                    if device == 'cuda:0':
                        scoped['prepare_gpu_peak_allocated_bytes'] = torch.cuda.max_memory_allocated(0)
                        scoped['prepare_gpu_peak_reserved_bytes'] = torch.cuda.max_memory_reserved(0)
                    if resource_guard:
                        resource_guard()
                    states[strategy] = state
                    if inherited:
                        original = d4['report']['rankings'][strategy]
                        serving[strategy] = dict(status='INHERITED_D4',
                            top20_sha256=original['top20_sha256'], users=original['users'],
                            measured_seconds=d4['report']['timings_s'][strategy]['serving_like_rank_s'])
                    else:
                        progress(f'{b}:{strategy}:serving')
                        tick = perf_counter()
                        if device == 'cuda:0':
                            torch.cuda.reset_peak_memory_stats(0)
                        ranked = rank_users(state, RankRequest(history, benchmark.selected,
                                                                 'serving_like'), timings=scoped)
                        scoped['serving_like_rank_s'] = perf_counter() - tick
                        if device == 'cuda:0':
                            scoped['serving_gpu_peak_allocated_bytes'] = torch.cuda.max_memory_allocated(0)
                            scoped['serving_gpu_peak_reserved_bytes'] = torch.cuda.max_memory_reserved(0)
                        if scoped['serving_like_rank_s'] > SOFT_THRESHOLDS_S['serving_ranking']:
                            journal['performance_warnings'].append(dict(
                                b=b, strategy=strategy, phase='serving_ranking',
                                elapsed_s=scoped['serving_like_rank_s'],
                                threshold_s=SOFT_THRESHOLDS_S['serving_ranking']))
                        from src.evaluation.refresh_boundary import stable_hash
                        serving[strategy] = dict(status=benchmark.status,
                            selected_sha256=benchmark.selected_sha256,
                            top20_sha256=stable_hash(ranked), users=len(ranked),
                            measured_seconds=scoped['serving_like_rank_s'])
                    if resource_guard:
                        resource_guard()
                    scopes[strategy] = scoped
                graph_setup_s = ((0.0 if recovered else replay_s) +
                        sum(scopes['S1'].get(k, 0.0)
                        for k in ('snapshot_reload_materialize_s',
                                  'sparse_materialization_s',
                                  'cpu_to_gpu_transfer_s')))
                if not inherited and graph_setup_s > SOFT_THRESHOLDS_S['graph_setup']:
                    journal['performance_warnings'].append(dict(
                        b=b, strategy=None, phase='graph_setup',
                        elapsed_s=graph_setup_s,
                        threshold_s=SOFT_THRESHOLDS_S['graph_setup']))
                row = dict(b=b, e=e, history_sha256=history.digest,
                    snapshot_manifest_sha256=history.snapshot_sha256,
                    replay_version=history.projection_version,
                    watermark=history.canonical_watermark_event_id,
                    graph_edges=replay.current()['edge_count'],
                    edges_sha256=history.edges_sha256,
                    degrees_sha256=history.degrees_sha256,
                    coo_sha256=history.coo_sha256,
                    mapping_sha256=history.mapping_sha256,
                    catalog_sha256=history.catalog_sha256,
                    mask_sha256=history.mask.pairs_sha256,
                    serving_pool=benchmark.eligible_pool_count,
                    serving_selected_count=len(benchmark.selected),
                    serving_selected_sha256=benchmark.selected_sha256,
                    serving=serving, strategy_timings=scopes,
                    boundary_preparation_s=0.0 if recovered else replay_s,
                    boundary_phase_timings_s=graph_timing,
                    continuation_verify_s=replay_s if inherited or recovered else None,
                    s1_forward_status=('INHERITED_D4' if inherited else
                                       'RECOVERED_V2' if recovered else 'COMPLETE'),
                    performance_warnings=[w for w in journal['performance_warnings']
                                          if w['b'] == b])
                try:
                    row['duckdb_memory'] = replay.con.execute(
                        'SELECT * FROM duckdb_memory()').fetchall()
                    row['duckdb_memory_unavailable_reason'] = None
                except duckdb.Error as exc:
                    row['duckdb_memory'] = None
                    row['duckdb_memory_unavailable_reason'] = str(exc)
                if rep == 1:
                    tick = perf_counter()
                    bundle = make_quality_bundle(replay, history, e,
                                                 split='holdout' if holdout else 'development')
                    row['quality_bundle_s'] = perf_counter() - tick
                    ranks = {}
                    for strategy in ORDERS[rep]:
                        progress(f'{b}:{strategy}:offline_quality')
                        tick = perf_counter()
                        if device == 'cuda:0':
                            torch.cuda.reset_peak_memory_stats(0)
                        ranks[strategy] = rank_users(states[strategy], RankRequest(
                            history, bundle.eligible_user_ids, 'offline_quality'))
                        scopes[strategy]['offline_rank_s'] = perf_counter() - tick
                        if device == 'cuda:0':
                            scopes[strategy]['offline_gpu_peak_allocated_bytes'] = (
                                torch.cuda.max_memory_allocated(0))
                            scopes[strategy]['offline_gpu_peak_reserved_bytes'] = (
                                torch.cuda.max_memory_reserved(0))
                        if scopes[strategy]['offline_rank_s'] > SOFT_THRESHOLDS_S['offline_quality']:
                            journal['performance_warnings'].append(dict(
                                b=b, strategy=strategy, phase='offline_ranking',
                                elapsed_s=scopes[strategy]['offline_rank_s'],
                                threshold_s=SOFT_THRESHOLDS_S['offline_quality']))
                        if resource_guard:
                            resource_guard()
                    tick = perf_counter()
                    quality = evaluate_quality(bundle, ranks)
                    row['quality_aggregation_s'] = perf_counter() - tick
                    for strategy in ORDERS[rep]:
                        total_s = scopes[strategy]['offline_rank_s'] + row['quality_aggregation_s']
                        if total_s > SOFT_THRESHOLDS_S['offline_quality']:
                            journal['performance_warnings'].append(dict(
                                b=b, strategy=strategy, phase='offline_quality',
                                elapsed_s=total_s,
                                threshold_s=SOFT_THRESHOLDS_S['offline_quality']))
                    row['performance_warnings'] = [w for w in journal['performance_warnings']
                                                   if w['b'] == b]
                    row['coverage'] = quality['coverage']
                    if counts_audit is not None:
                        verify_development_counts(b, quality['coverage'], counts_audit)
                    row['quality_windows'] = quality['windows']
                    write_tick = perf_counter()
                    _atomic_json(output / f'quality-{index+1}.json', quality)
                    row['quality_artifact_write_s'] = perf_counter() - write_tick
                    row['quality_sha256'] = file_sha256(output / f'quality-{index+1}.json')
                output_tick = perf_counter()
                _atomic_json(output / f'window-{index+1}.json', row)
                journal['completed_windows'].append(dict(b=b, e=e,
                    row_sha256=file_sha256(output / f'window-{index+1}.json'),
                    artifact_write_s=perf_counter() - output_tick))
                _atomic_json(journal_path, journal)
            terminal_tick = perf_counter()
            progress('terminal_replay')
            replay.advance(windows[-1][1])
            journal['terminal_replay'] = replay.current()
            journal['terminal_replay_s'] = perf_counter() - terminal_tick
        if (ledger.attempts != plan['max_new_forwards'] - (4 if recovery else 0) or
                journal['forward_attempts'] != plan['max_new_forwards'] or
                ledger.optimizer_updates != 0 or
                len(journal['completed_windows']) != len(windows)):
            raise ValueError('D5 segment count mismatch')
        progress('finalizing')
        journal['status'] = 'COMPLETE'
        journal['last_end'] = windows[-1][1]
    except Exception as exc:
        journal['error'] = f'{type(exc).__name__}: {exc}'
        progress('INCOMPLETE')
    journal['elapsed_s'] = perf_counter() - started
    journal['actual_model_calls'] = ledger.attempts
    journal['inherited_v2_model_calls'] = 4 if recovery is not None else 0
    _atomic_json(journal_path, journal)
    receipt = dict(status=journal['status'], job_id=plan['job_id'],
        checkpoint_sha256=checkpoint.sha256, last_end=journal.get('last_end'),
        source_bundle_sha256=source_bundle_sha256,
        p0_manifest_sha256=p0_manifest_sha256,
        journal_sha256=file_sha256(journal_path),
        forward_attempts=journal['forward_attempts'],
        terminal_replay=journal.get('terminal_replay'),
        completed_windows=journal['completed_windows'])
    _atomic_json(output / 'receipt.json', receipt)
    return journal
