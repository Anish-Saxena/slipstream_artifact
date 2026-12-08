#!/usr/bin/env python3
"""Plot the paper's figures from your results (or from the paper's own runs) and print their headline numbers.

  python3 analysis/plot_all.py --set key          # Figs. 2 and 8, plus 9-11 (same runs)  -> figures/
  python3 analysis/plot_all.py --fig 8            # one figure
  python3 analysis/plot_all.py --set all          # every figure whose runs are complete
  python3 analysis/plot_all.py --set key-lite     # Figs. 2, 8-11 without Llama-405B
  python3 analysis/plot_all.py --expected         # all figures from the paper's runs -> analysis/expected_figures/

Run python3 analysis/collect.py first (it parses runs/ into results/results.csv).
"""
import argparse
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from figdata import AE, FIGS, MODELS, Data, gm, set_figs, use_models  # noqa: E402
import plots  # noqa: E402

# headline numbers printed next to the paper's: (label, function of Data)
HEAD = {
    2: [('(a) HBF-naive 20us geomean slowdown (paper 10.8x)', lambda D: D.fig2()['a'][20]['gm']),
        ('(a) HBF-naive 20us max slowdown (paper 12.8x)', lambda D: D.fig2()['a'][20]['hi']),
        ('(c) H3-40MB VA order 8B / 70B (paper 4.8x / 10.2x)',
         lambda D: (D.fig2()['c'][('llama8b', 'va')]['ratio'], D.fig2()['c'][('llama70b', 'va')]['ratio'])),
        ('(c) H3-40MB demand order 8B / 70B (paper 1.2x / 5.9x)',
         lambda D: (D.fig2()['c'][('llama8b', 'demand')]['ratio'], D.fig2()['c'][('llama70b', 'demand')]['ratio'])),
        ('(d) H3 demand order at 320MB, geomean (paper 1.48x)', lambda D: D.fig2()['d']['demand'][3])],
    8: [('SlipStream 40MB geomean perf (paper 92.4%)', lambda D: D.fig8()['bars']['SlipStream 40 MB'][-1]),
        ('SlipStream 16MB geomean perf (paper 88.8%)', lambda D: D.fig8()['bars']['SlipStream 16 MB'][-1]),
        ('H3 40MB / 320MB geomean perf (paper 10.6% / 43.1%)',
         lambda D: (D.fig8()['bars']['H3 40 MB'][-1], D.fig8()['bars']['H3 320 MB'][-1])),
        ('HBF-naive geomean perf (paper 9.2%)', lambda D: D.fig8()['bars']['HBF-naive'][-1]),
        ('SlipStream 8MB geomean perf (paper 81.4%)', lambda D: D.fig8()['sweep']['SlipStream'][0][1])],
    9: [('H3-40MB VA order: order stall share, min-max over models',
         lambda D: (min(D.fig9()[(m, D.FIG9[0][0])]['order'] for m in MODELS) / 100,
                    max(D.fig9()[(m, D.FIG9[0][0])]['order'] for m in MODELS) / 100)),
        ('SlipStream 40MB: access stall share, min-max over models',
         lambda D: (min(D.fig9()[(m, D.FIG9[2][0])]['access'] for m in MODELS) / 100,
                    max(D.fig9()[(m, D.FIG9[2][0])]['access'] for m in MODELS) / 100))],
    10: [('SlipStream 40MB HBF BW util, min-max over models (paper 49.2-81.2%)',
          lambda D: (min(D.fig10()['SlipStream 40 MB']), max(D.fig10()['SlipStream 40 MB']))),
         ('H3 40MB HBF BW util, min-max over models (paper 7.3-12.3%)',
          lambda D: (min(D.fig10()['H3 40 MB']), max(D.fig10()['H3 40 MB'])))],
    11: [('16MB: install->last use, mean over pages, min-max over models (us; paper 1.1-1.7)',
          lambda D: (min(v['need_avg'] for v in D.fig11().values()), max(v['need_avg'] for v in D.fig11().values()))),
         ('16MB: install->evict, mean, min-max over models (us; paper 9.8-24.7)',
          lambda D: (min(v['held_avg'] for v in D.fig11().values()), max(v['held_avg'] for v in D.fig11().values())))],
    12: [(f'{n.replace(chr(10), " ")}: geomean perf 40MB / 16MB', (lambda k: lambda D: D.fig12()[k][1:])(k))
         for k, n in enumerate(['H3-40MB', 'H3-40MB + SlipStream-SW', '+SSHR staging (FIFO buffer)',
                                '+demand-paced admit', '+consume-aware evict (SlipStream)'])],
    13: [(f'SlipStream {mb}MB @{us}us geomean perf', (lambda us, mb: lambda D: D.fig13()[(us, mb)][-1])(us, mb))
         for us in (20, 10, 5) for mb in (40, 16)],
    14: [('MoE SlipStream 40MB / 16MB geomean perf (paper 91.2% / 87.3%)',
          lambda D: (D.fig14()['ss40'][-1], D.fig14()['ss16'][-1]))],
}


UNIT = {2: 'x', 11: 'us'}   # all other figures: fractions shown as %


def fmt(v, unit):
    if isinstance(v, tuple):
        return ' / '.join(fmt(x, unit) for x in v if x is not None)
    return {'x': f'{v:.2f}x', 'us': f'{v:.2f} us'}.get(unit, f'{100 * v:.1f}%')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--set', default=None, help='key | key-lite | opt12 | opt13 | opt14 | all, or a list: key,opt12')
    ap.add_argument('--fig', type=int, action='append', choices=FIGS, help='figure number (repeatable)')
    ap.add_argument('--expected', action='store_true', help="plot from the paper's runs")
    ap.add_argument('--models', default=None, help='comma-separated subset of models (default: all; key-lite: all but llama405b)')
    a = ap.parse_args()
    note = use_models(a.set, a.models)
    if note:
        print(note)
    figs = a.fig or set_figs(a.set or ('all' if a.expected else 'key'))
    D = Data('paper' if a.expected else 'results')
    P = None if a.expected else Data('paper')
    outdir = os.path.join(AE, 'analysis', 'expected_figures') if a.expected else os.path.join(AE, 'figures')
    for f in figs:
        miss = D.missing(getattr(D, f'fig{f}_ids')())
        if miss:
            print(f'Fig. {f}: skipped, {len(miss)} runs not finished (e.g. {miss[0]}); '
                  f'see experiments/status.sh')
            continue
        plots.DRAW[f](D, os.path.join(outdir, f'fig{f}'))
        print(f'Fig. {f}: {os.path.relpath(os.path.join(outdir, f"fig{f}.pdf"), AE)}')
        for lab, fn in HEAD.get(f, []):
            if note:   # the paper's numbers are 7-model values; compare with [paper runs] instead
                lab = re.sub(r';? ?paper [^)]*\)', ')', lab).replace(' ()', '')
            mine = fn(D)
            u = UNIT.get(f, '%')
            ref = '' if P is None else f'   [paper runs: {fmt(fn(P), u)}]'
            print(f'    {lab}: {fmt(mine, u)}{ref}')


if __name__ == '__main__':
    main()
