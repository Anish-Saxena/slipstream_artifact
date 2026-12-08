#!/usr/bin/env python3
"""Compare your results with the paper's: every run's cycle count, then each figure's numbers.

  python3 analysis/compare.py --set key [--out results/compare_report.txt]

Needs results/results.csv (python3 analysis/collect.py). A figure is compared once all of its runs finished.
Writes the report and results/figure_values.csv (figure, quantity, yours, paper, rel_diff_pct). The paper's
numbers of every figure are in analysis/paper_data/figure_values.csv (made with --paper-csv; not rewritten otherwise).
"""
import argparse
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from figdata import AE, FIGS, MODELS, MOE, SHORT, Data, exp, set_figs, use_models  # noqa: E402


def fig_numbers(D, f):
    """(label, value) pairs that summarize figure f."""
    out = []
    if f == 2:
        d = D.fig2()
        for us in (5, 10, 20):
            out += [(f'(a) HBF-naive {us}us: geomean slowdown', d['a'][us]['gm']),
                    (f'(a) HBF-naive {us}us: max slowdown', d['a'][us]['hi'])]
        for (m, o), v in d['c'].items():
            out.append((f'(c) H3-40MB {o:6s} {SHORT[m]}: exec. time (x ideal)', v['ratio']))
            for k in ('stallfree', 'access', 'capacity', 'order'):
                out.append((f'(c) H3-40MB {o:6s} {SHORT[m]}: {k}', v[k]))
        for o in ('va', 'demand'):
            for mb, v in zip((40, 80, 160, 320), d['d'][o]):
                out.append((f'(d) H3 {o:6s} {mb}MB: geomean exec. time', v))
    elif f == 8:
        d = D.fig8()
        for name, v in d['bars'].items():
            out.append((f'{name}: geomean perf', v[-1]))
            out += [(f'{name}: {SHORT[m]} perf', x) for m, x in zip(MODELS, v)]
        for name, pts in d['sweep'].items():
            out += [(f'sweep {name} {mb:.2f}MB: geomean perf', v) for mb, v in pts]
    elif f == 9:
        for (m, name), v in D.fig9().items():
            out += [(f'{SHORT[m]} {name}: {k} %', x) for k, x in v.items()]
    elif f == 10:
        for name, v in D.fig10().items():
            out += [(f'{name}: {SHORT[m]} HBF BW util', x) for m, x in zip(MODELS, v)]
    elif f == 11:
        for m, v in D.fig11().items():
            out += [(f'{SHORT[m]}: {k} (us)', x) for k, x in v.items()]
    elif f == 12:
        for name, a, b in D.fig12():
            n = name.replace('\n', ' ')
            out.append((f'{n}: 40MB geomean perf', a))
            if b is not None:
                out.append((f'{n}: 16MB geomean perf', b))
    elif f == 13:
        for (us, mb), v in D.fig13().items():
            out.append((f'SlipStream {mb}MB @{us}us: geomean perf', v[-1]))
            out += [(f'SlipStream {mb}MB @{us}us: {SHORT[m]} perf', x) for m, x in zip(MODELS, v)]
    elif f == 14:
        for d, v in D.fig14().items():
            out.append((f'MoE {d}: geomean perf', v[-1]))
            out += [(f'MoE {d}: {c} perf', x) for c, x in zip(MOE, v)]
    return out


PAPER_CSV = os.path.join(AE, 'analysis', 'paper_data', 'figure_values.csv')


def write_paper_csv():
    """Ground truth: every figure's numbers computed from the paper's runs (analysis/paper_data/run_metrics.csv)."""
    paper = Data('paper')
    with open(PAPER_CSV, 'w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['figure', 'quantity', 'value'])
        n = 0
        for fig in FIGS:
            for lab, v in fig_numbers(paper, fig):
                w.writerow([fig, ' '.join(lab.split()), f'{v:.6f}'])
                n += 1
    print(f'{n} numbers of Figs. {", ".join(map(str, FIGS))} -> {os.path.relpath(PAPER_CSV, AE)}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--set', default='key')
    ap.add_argument('--out', default=os.path.join(AE, 'results', 'compare_report.txt'))
    ap.add_argument('--models', default=None, help='comma-separated subset of models (default: all; key-lite: all but llama405b)')
    ap.add_argument('--paper-csv', action='store_true', help='(re)write analysis/paper_data/figure_values.csv and exit')
    a = ap.parse_args()
    if a.paper_csv:
        write_paper_csv()
        return
    note = use_models(a.set, a.models)
    table = []
    mine, paper = Data('results'), Data('paper')
    lines = []
    p = lines.append

    rows = [r for r in exp.rows() if exp.in_set(r, a.set)]
    cnt = {}
    if note:
        p(note)
    p(f'== Runs of set {a.set}: cycles vs the paper\'s runs (exact match expected)')
    for r in rows:
        st = mine.m.get(r['id'], {}).get('state', 'PENDING')
        cnt[st] = cnt.get(st, 0) + 1
        if st == 'MATCH':
            continue
        if st == 'DIFF':
            c, e = mine.cyc(r['id']), float(r['expected_cycles'])
            p(f'  DIFF    {r["id"]:28s} {int(c):>12,} vs {int(e):>12,}  ({100 * (c - e) / e:+.3f}%)')
        elif st == 'NEW':
            p(f'  NEW     {r["id"]:28s} {int(mine.cyc(r["id"])):>12,} (no expected value)')
        else:
            p(f'  {st:7s} {r["id"]}')
    p('  ' + '  '.join(f'{k}={cnt.get(k, 0)}' for k in ('MATCH', 'DIFF', 'NEW', 'FAILED', 'RUNNING', 'PENDING')))

    for f in set_figs(a.set):
        ids = getattr(mine, f'fig{f}_ids')()
        miss = mine.missing(ids)
        p('')
        if miss:
            p(f'== Fig. {f}: not compared, {len(miss)} of its runs are not finished (e.g. {miss[0]})')
            continue
        ours, ref = fig_numbers(mine, f), fig_numbers(paper, f)
        worst = max(abs(x - y) / abs(y) if y else abs(x - y) for (_, x), (_, y) in zip(ours, ref))
        p(f'== Fig. {f}: {len(ours)} numbers, largest relative difference {100 * worst:.3f}%')
        p(f'  {"quantity":58s} {"yours":>10s} {"paper":>10s}')
        for (lab, x), (_, y) in zip(ours, ref):
            flag = '' if abs(x - y) <= 1e-9 * max(1, abs(y)) else '  *'
            p(f'  {lab:58s} {x:10.4f} {y:10.4f}{flag}')
            table.append([f, ' '.join(lab.split()), f'{x:.6f}', f'{y:.6f}', f'{100 * (x - y) / y:+.3f}' if y else ''])
    text = '\n'.join(lines) + '\n'
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    open(a.out, 'w').write(text)
    vals = os.path.join(os.path.dirname(a.out), 'figure_values.csv')
    with open(vals, 'w', newline='') as fh:
        w = csv.writer(fh, lineterminator='\n')
        w.writerow(['figure', 'quantity', 'yours', 'paper', 'rel_diff_pct'])
        w.writerows(table)
    summary = [l for l in lines if l.startswith(('==', 'NOTE', '  MATCH=', '  DIFF', '  NEW'))]
    print('\n'.join(summary))
    print(f'full report: {os.path.relpath(a.out, AE)}; numbers: {os.path.relpath(vals, AE)}')


if __name__ == '__main__':
    main()
