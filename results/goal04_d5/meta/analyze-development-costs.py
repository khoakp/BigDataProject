"""Descriptive development cost summary; no model or quality computation."""
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from src.artifacts import file_sha256
from src.benchmarking.goal04_development import _atomic_json


ROOT = Path(__file__).resolve().parents[3]
source = ROOT / 'results/goal04_d5/summary/resource-costs.csv'
summary = json.loads((source.parent / 'summary.json').read_text(encoding='utf-8'))
rows = list(csv.DictReader(source.open(newline='', encoding='utf-8')))
assert len(rows) == 216 and summary['serving_strategy_windows'] == 216


def describe(values):
    values = [float(x) for x in values if x not in ('', None)]
    return dict(n=len(values), mean_s=mean(values) if values else None,
                median_s=median(values) if values else None,
                min_s=min(values) if values else None,
                max_s=max(values) if values else None,
                sum_s=sum(values))


by_rep_strategy = {}
for rep in (1, 2, 3):
    by_rep_strategy[str(rep)] = {}
    for strategy in ('S0', 'S1', 'S2'):
        selected = [r for r in rows if int(r['repetition']) == rep and
                    r['strategy'] == strategy]
        assert len(selected) == 24
        by_rep_strategy[str(rep)][strategy] = dict(
            serving_rank=describe(r['serving_rank_s'] for r in selected),
            prepare=describe(r['strategy_prepare_s'] for r in selected),
            fully_charged_if_alone=describe(r['fully_charged_if_alone_s']
                                            for r in selected),
            timing_basis={basis: sum(r['timing_basis'] == basis for r in selected)
                          for basis in sorted({r['timing_basis'] for r in selected})})
shared = {(int(r['repetition']), int(r['b'])): r['shared_boundary_s'] for r in rows}
assert len(shared) == 72
s1 = [r for r in rows if r['strategy'] == 'S1']
assert len(s1) == 72
propagation = describe(r['s1_propagation_s'] for r in s1)
offline = describe(r['offline_rank_s'] for r in rows if r['repetition'] == '1')
assert propagation['n'] in (70, 71) and offline['n'] == 72
graph = {int(r['b']): int(r['graph_edges']) for r in rows if r['repetition'] == '1'
         and r['strategy'] == 'S0'}
assert len(graph) == 24
terminal = json.loads((ROOT / 'results/goal04_d5/raw/rep-1/job-4-v2/goal04_d5/journal.json')
                      .read_text(encoding='utf-8'))['terminal_replay']['edge_count']
quality = list(csv.DictReader((source.parent / 'monthly-quality.csv').open(
    newline='', encoding='utf-8')))
signs = {}
for metric in ('recall_20', 'ndcg_20'):
    monthly = defaultdict(dict)
    for row in quality:
        monthly[int(row['b'])][row['strategy']] = float(row[f'mean_{metric}'])
    assert len(monthly) == 24 and all(set(x) == {'S0', 'S1', 'S2'} for x in monthly.values())
    deltas = [x['S1'] - x['S0'] for _, x in sorted(monthly.items())]
    signs[metric] = dict(positive=sum(x > 1e-15 for x in deltas),
                         negative=sum(x < -1e-15 for x in deltas),
                         zero=sum(abs(x) <= 1e-15 for x in deltas))
result = dict(schema='goal04_d5_development_cost_analysis_v1',
    resource_csv_sha256=file_sha256(source),
    monthly_quality_csv_sha256=file_sha256(source.parent / 'monthly-quality.csv'),
    by_repetition_strategy=by_rep_strategy,
    shared_boundary=describe(shared.values()),
    s1_propagation=propagation, offline_full_catalog_rank=offline,
    graph_edges_first=graph[min(graph)], graph_edges_last_boundary=graph[max(graph)],
    graph_edges_last_terminal=terminal,
    s1_minus_s0_monthly_signs=signs,
    timing_limitations=['Shared boundary timer repeated in strategy rows; counted once here',
        'D4 inherited and fragmented Job 1 rows have different timing basis',
        'Job 10 used collaborator environment; Kaggle sessions overlapped',
        'Recovery and canceled-version costs are outside accepted serving timers'])
output = ROOT / 'results/goal04_d5/meta/development-cost-analysis.json'
_atomic_json(output, result)
assert json.loads(output.read_text(encoding='utf-8')) == result
print(json.dumps(dict(status='PASS', rows=len(rows), propagation=propagation['n'],
                      offline=offline['n'])))
