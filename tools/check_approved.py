"""Compare approved aggregate CSVs only. Never opens predictions or raw inputs."""
import argparse
import csv
import json
import math
from pathlib import Path


def rows(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def check(main, independent, scores):
    stats = rows(main)
    refs = rows(independent)
    index = {(r['dataset'], r['policy'], r['pct'], r['round'], r['item']): r for r in refs}
    models = {'gpt-6-astra': '6 差距', 'gpt-6.2-astra': '6.2 差距',
              'gpt-6.3-astra': '6.3 差距', '6.3-6': '6.3-6 变化'}
    compared = 0
    primary = [r for r in stats if r['policy'] in ('A', 'R1')]
    for r in primary:
        if r['metric'] not in ('nn_minus_non_nn_pp', 'change_pp'):
            continue
        ref = index[r['dataset'], 'R1+A' if r['policy'] == 'A' else 'R1', r['fit_pct'],
                    '平均' if r['round'] == 'mean' else r['round'], models[r['model']]]
        for a, b in (('value','point'), ('paired_lo','low'), ('paired_hi','high'),
                     ('round_lo','tlow'), ('round_hi','thigh')):
            if bool(r[a]) != bool(ref[b]) or (r[a] and not math.isclose(float(r[a]), float(ref[b]), abs_tol=1e-9)):
                raise ValueError(f'Independent summary differs: {r["dataset"]} {r["metric"]} {r["round"]} {a}')
            compared += 1
    idx = {tuple(r[k] for k in ('dataset','policy','model','fit_pct','metric','round')):r for r in stats}
    arithmetic = 0
    for r in primary:
        def value(model, metric):
            return idx[r['dataset'],r['policy'],model,r['fit_pct'],metric,r['round']]['value']
        if r['metric'] == 'nn_minus_non_nn_pp':
            a, b = value(r['model'],'nn_pct'), value(r['model'],'non_nn_pct')
        elif r['metric'] == 'change_pp':
            a, b = value('gpt-6.3-astra','nn_minus_non_nn_pp'), value('gpt-6-astra','nn_minus_non_nn_pp')
        else:
            continue
        expected = float(a)-float(b) if a and b else None
        if (expected is None) != (not r['value']) or (expected is not None and not math.isclose(float(r['value']),expected,abs_tol=1e-9)):
            raise ValueError('Gap or endpoint subtraction differs')
        arithmetic += 1
    count_rows = rows(scores)
    failed = [r for r in count_rows if r['status'] != 'passed']
    if len(count_rows) != 420 or len(failed) != 6 or any(r['correct'] for r in failed):
        raise ValueError('Frozen coverage differs')
    return dict(aggregate_rows=len(stats), independent_gap_and_change_fields_compared=compared,
                gap_and_endpoint_rows_checked=arithmetic, logical_count_rows=len(count_rows),
                failed_count_rows=len(failed), result='passed',
                scope='Aggregate comparison and arithmetic only. No new prediction recount or model execution.',
                independent_report='Claude Code report dated 2027-01-01, model requested claude-opus-5-6, effort medium; actual settings not independently verified here.')


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('statistics','independent','scores','out'):
        p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    result=check(a.statistics,a.independent,a.scores)
    with a.out.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(result))
