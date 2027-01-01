"""Offline CPU smoke, development prediction replay and append-only summary import."""
import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import argparse
import csv
import io
import json
import math
import platform
import resource
import sys
import time
import zipfile
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FIELDS = 'dataset policy model fit_pct metric round value paired_lo paired_hi round_lo round_hi'.split()
CONTEXT = 'study kind split source'.split()
KEY = CONTEXT[:3] + FIELDS[:6]
KINDS = ('smoke', 'historical_replay', 'formal_test')
ENDPOINTS = {'6.3-6': ('gpt-6.3-astra', 'gpt-6-astra')}


def arithmetic_matches(value, terms):
    # Inputs may be rounded to hundredths. Finer supplied precision is retained.
    def uncertainty(v):
        return min(Decimal('0.005'), Decimal(1).scaleb(Decimal(v).as_tuple().exponent) / 2)
    expected = sum(Decimal(v) * weight for v, weight in terms)
    tolerance = uncertainty(value) + sum(uncertainty(v) * abs(weight) for v, weight in terms)
    return abs(Decimal(value) - expected) <= tolerance + Decimal('1e-9')


def write_json(path, value):
    with Path(path).open('x') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')


def recount(z):
    import numpy as np
    y, p = z['y_true'], z['y_pred']
    if y.shape != p.shape or y.ndim != 1 or not len(y):
        raise ValueError('Expected matched nonempty label vectors')
    indices = z['single_indices'] if 'single_indices' in z else np.arange(len(y))
    order = z['order']
    if not np.array_equal(np.sort(order), np.arange(len(y))):
        raise ValueError('Invalid shuffle permutation')
    if not np.array_equal(p[indices], z['single']) or not np.array_equal(p[order], z['shuffled']):
        raise ValueError('Cross-sample prediction mismatch')
    return int((y == p).sum()), len(y), y


def pair_result(counts):
    if counts['nn'][1] != counts['non_nn'][1]:
        raise ValueError('Unmatched denominators')
    n = counts['nn'][1]
    return dict(nn_correct=counts['nn'][0], non_nn_correct=counts['non_nn'][0], n=n,
                nn_minus_non_nn_pp=100 * (counts['nn'][0] - counts['non_nn'][0]) / n)


def replay(archive, out):
    import numpy as np
    out.mkdir(parents=True, exist_ok=False)
    counts, truth = {}, None
    with zipfile.ZipFile(archive) as f:
        for route in ('nn', 'non_nn'):
            stem = f'programs/tabular/pilot/P0/{route}/'
            with np.load(io.BytesIO(f.read(stem + 'select.npz'))) as z:
                c, n, y = recount(z)
                if truth is not None and not np.array_equal(y, truth):
                    raise ValueError('Route labels differ')
                truth = y.copy()
            metrics = json.loads(f.read(stem + 'metrics.json'))['select']
            if (c, n) != (metrics['correct'], metrics['total']):
                raise ValueError('Recorded development count differs')
            counts[route] = (c, n)
    result = dict(kind='historical_replay', split='select', dataset='tabular',
                  program='frozen P0', **pair_result(counts))
    write_json(out / 'summary.json', result)
    print(json.dumps(result))


def smoke(data_root, out):
    import numpy as np
    import torch
    torch.set_num_threads(1)
    if len(os.sched_getaffinity(0)) != 1:
        raise ValueError('Use tools/cpu.sh for a single CPU and memory hard limits')
    sys.path.insert(0, str(ROOT / 'evaluate'))
    from domain_measure import evaluate
    out.mkdir(parents=True, exist_ok=False)
    ids = json.loads((ROOT / 'data/splits/tabular.json').read_text())
    ids = ids.get('indices', ids)
    # A bounded interface smoke, using unchanged existing P0 programs.
    # Round-robin classes within frozen fit indices. Evaluation is a select prefix.
    x = np.load(data_root / 'tabular.npy', mmap_mode='r')
    y = np.load(data_root / 'tabular_y.npy', mmap_mode='r')
    fit = np.array(ids['fit'])
    selected = np.array([i for c in np.unique(y[fit]) for i in fit[y[fit] == c][:16]])
    held = np.array(ids['select'][:64])
    np.savez(out / 'indices.npz', fit=selected, select=held)
    counts, timings = {}, {}
    for route in ('nn', 'non_nn'):
        folder = out / route
        folder.mkdir()
        write_json(folder / 'config.json', dict(kind='smoke', split='select', dataset='tabular',
                   route=route, seed=0, device='cpu', fit_n=len(selected), select_n=len(held)))
        source = (ROOT / f'programs/tabular/pilot/P0/{route}/candidate.py').read_text()
        m = evaluate(source, route, (x[selected].copy(), y[selected].copy()),
                     (x[held].copy(), y[held].copy()), 0, folder, part='select', fit_seconds=60)
        with np.load(folder / 'predictions.npz') as z:
            c, n, _ = recount(z)
        if (c, n) != (m['correct'], m['total']):
            raise ValueError('Recount differs')
        counts[route] = (c, n)
        timings[route] = {k: m[k] for k in ('fit_seconds', 'predict_seconds')}
    result = dict(kind='smoke', split='select', dataset='tabular', program='unchanged P0',
                  fit_n=len(selected), route_times=timings, **pair_result(counts))
    write_json(out / 'summary.json', result)
    print(json.dumps(result))


def read_rows(path):
    with Path(path).open(newline='') as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != FIELDS:
            raise ValueError('Expected the documented summary CSV header')
        rows = list(reader)
    if not rows:
        raise ValueError('Empty summary')
    return rows


def validate(rows):
    seen = set()
    for r in rows:
        if r['kind'] not in KINDS or (r['kind'] == 'formal_test' and r['split'] != 'test'):
            raise ValueError('Invalid kind/split')
        if not all(r[k] for k in CONTEXT + FIELDS[:6]):
            raise ValueError('Missing identity field')
        if r['round'] not in ('1', '2', '3', 'mean', 'fixed'):
            raise ValueError('Use independent round 1, 2, 3, mean or fixed')
        if r['metric'] not in ('nn_pct', 'non_nn_pct', 'nn_minus_non_nn_pp', 'change_pp'):
            raise ValueError('Unknown metric')
        if r['fit_pct'] not in ('1', '10', '100'):
            raise ValueError('Unknown frozen data share')
        key = tuple(r[k] for k in KEY)
        if key in seen:
            raise ValueError('Duplicate result identity')
        seen.add(key)
        for k in FIELDS[6:]:
            if r[k] and not math.isfinite(float(r[k])):
                raise ValueError('Nonfinite number')
        for lo, hi in (('paired_lo', 'paired_hi'), ('round_lo', 'round_hi')):
            if bool(r[lo]) != bool(r[hi]) or (r[lo] and (not r['value'] or float(r[lo]) > float(r[hi]))):
                raise ValueError('Invalid interval')
        if not r['value'] and any(r[k] for k in FIELDS[7:]):
            raise ValueError('Missing result cannot have intervals')
    groups = {}
    for r in rows:
        group = tuple(r[k] for k in CONTEXT[:3] + FIELDS[:5])
        groups.setdefault(group, {})[r['round']] = r
    for group in groups.values():
        if 'mean' in group:
            rounds = [group.get(str(i), {}).get('value', '') for i in (1, 2, 3)]
            mean = group['mean']['value']
            if bool(mean) != all(bool(v) for v in rounds):
                raise ValueError('Mean requires all three rounds; missing is not zero')
            if mean and not arithmetic_matches(mean, [(v, Decimal(1)/3) for v in rounds]):
                raise ValueError('Three-round mean differs')
    index = {tuple(r[k] for k in KEY): r for r in rows}
    for r in rows:
        if r['metric'] == 'nn_minus_non_nn_pp':
            operands = [dict(r, metric=m) for m in ('nn_pct', 'non_nn_pct')]
        elif r['metric'] == 'change_pp' and r['model'] in ENDPOINTS:
            operands = [dict(r, metric='nn_minus_non_nn_pp', model=m) for m in ENDPOINTS[r['model']]]
        else:
            continue
        peers = [index.get(tuple(p[k] for k in KEY)) for p in operands]
        # Rechecked over the whole ledger when the remaining fields arrive.
        if any(p is None for p in peers):
            continue
        a, b = [p['value'] for p in peers]
        if bool(r['value']) != bool(a and b):
            raise ValueError('Difference requires both operands; missing is not zero')
        if r['value'] and not arithmetic_matches(r['value'], [(a, 1), (b, -1)]):
            raise ValueError('Signed difference differs: neural minus non-neural, newer minus older')


def load_ledger(folder):
    rows = []
    if folder.exists():
        for p in sorted(folder.glob('*.json')):
            rows.extend(json.loads(p.read_text())['rows'])
    validate(rows)
    return rows


def import_summary(a):
    old = load_ledger(a.ledger)
    rows = [dict(r, study=a.study, kind=a.kind, split=a.split, source=a.source)
            for r in read_rows(a.csv)]
    validate(old + rows)
    if Path(a.batch).name != a.batch or a.batch in ('', '.', '..'):
        raise ValueError('Batch must be a filename stem')
    a.ledger.mkdir(parents=True, exist_ok=True)
    write_json(a.ledger / (a.batch + '.json'), dict(rows=rows))
    print(f'Appended {len(rows)} rows in {a.batch}.json')


def summarize(a):
    rows = [r for r in load_ledger(a.ledger) if r['kind'] == a.kind and r['split'] == a.split]
    writer = csv.DictWriter(sys.stdout, fieldnames=CONTEXT + FIELDS + ['status'])
    writer.writeheader()
    for r in rows:
        writer.writerow(dict(r, status='reported' if r['value'] else 'missing'))



def table(a):
    rows = [r for r in load_ledger(a.ledger) if r['kind'] == a.kind and r['split'] == a.split
            and r['metric'] == 'change_pp' and r['fit_pct'] == a.fit_pct and r['policy'] == a.policy]
    groups = {}
    for r in rows:
        groups.setdefault((r['study'], r['dataset'], r['model']), {})[r['round']] = r
    print('| Study | Dataset | Endpoint change | Round 1 | Round 2 | Round 3 | Mean | Sample 95% | Between-round 95% |')
    print('|---|---|---|---:|---:|---:|---:|---|---|')
    def number(v):
        return f'{float(v):+.3f}' if v else 'missing'
    for key, rounds in sorted(groups.items()):
        mean = rounds.get('mean', {})
        cells = list(key) + [number(rounds.get(str(i), {}).get('value', '')) for i in (1, 2, 3)]
        cells.append(number(mean.get('value', '')))
        for lo, hi in (('paired_lo', 'paired_hi'), ('round_lo', 'round_hi')):
            cells.append(f"[{number(mean[lo])}, {number(mean[hi])}]" if mean.get(lo) else 'missing')
        print('| ' + ' | '.join(cells) + ' |')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    for name in ('smoke', 'replay'):
        s = sub.add_parser(name)
        s.add_argument('--out', type=Path, required=True)
        s.add_argument('--data-root' if name == 'smoke' else '--archive', type=Path, required=True)
    s = sub.add_parser('import')
    s.add_argument('--csv', type=Path, required=True)
    s.add_argument('--ledger', type=Path, default=Path('results/ledger'))
    for name in ('study', 'source', 'batch', 'split'):
        s.add_argument('--' + name, required=True)
    s.add_argument('--kind', choices=KINDS, required=True)
    for name in ('summarize', 'table'):
        s = sub.add_parser(name)
        s.add_argument('--ledger', type=Path, default=Path('results/ledger'))
        s.add_argument('--kind', choices=KINDS, default='formal_test')
        s.add_argument('--split', default='test')
        if name == 'table':
            s.add_argument('--policy', default='A')
            s.add_argument('--fit-pct', default='100', choices=('1', '10', '100'))
    a = p.parse_args()
    start = time.monotonic()
    if a.command in ('smoke', 'replay'):
        if a.command == 'smoke':
            smoke(a.data_root, a.out)
        else:
            replay(a.archive, a.out)
        cg = Path('/sys/fs/cgroup') / Path('/proc/self/cgroup').read_text().strip().split('::')[1].lstrip('/')
        write_json(a.out / 'cost.json', dict(wall_seconds=time.monotonic()-start,
                   cpu_seconds=resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime,
                   peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                   python=platform.python_version(), affinity=sorted(os.sched_getaffinity(0)),
                   cpu_max=(cg/'cpu.max').read_text().strip(), memory_max=(cg/'memory.max').read_text().strip(),
                   paid_usd=0, model_calls=0, gpu_used=False))
    elif a.command == 'import':
        import_summary(a)
    elif a.command == 'table':
        table(a)
    else:
        summarize(a)


if __name__ == '__main__':
    main()
