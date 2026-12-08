#!/usr/bin/env python3
"""Figure drawing for the SlipStream artifact (used by plot_all.py). One function per paper figure;
each takes a figdata.Data object and an output path (without extension) and writes .pdf and .png."""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from figdata import AE, LABEL, MODELS, SHORT  # noqa: E402

matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
matplotlib.rc('font', size=8)

# palette of the paper's figures
SALMON, GREEN, BLUE, BLUE_L, INK = '#fa8072', '#34a853', '#3db2ff', '#a9dcff', '#222222'
RED, YELLOW, YELLOW_DK = '#d94b45', '#fbd148', '#e6a817'
F_FREE, F_ACC, F_ORD, F_CAP = '#59a14f', '#4e79a7', '#e15759', '#f2c14e'
EDGE = dict(edgecolor='black', linewidth=0.5)
F9_LABEL = {'llama8b': 'L-8B', 'mistral24b': 'M-24B', 'qwen25_32b': 'Q-32B', 'deepseek67b': 'DS-67B',
            'llama70b': 'L-70B', 'qwen25_72b': 'Q-72B', 'llama405b': 'L-405B'}


def save(fig, out):
    os.makedirs(os.path.dirname(out), exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(f'{out}.{ext}', dpi=200, bbox_inches='tight')
    plt.close(fig)


def grid(ax):
    ax.grid(axis='y', linestyle=':', alpha=0.6)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------------------------------------- Fig. 2
def fig2(D, out):
    d = D.fig2()
    hm = pd.read_csv(os.path.join(AE, 'analysis', 'paper_data', 'order_heatmap_real.csv.gz'))
    fig = plt.figure(figsize=(10, 2.2))
    B, H, SQ = 0.34, 0.615, 0.47
    SQW, BX = SQ * 0.22, 0.300
    axa = fig.add_axes([0.047, B, 0.19, H])
    axb1 = fig.add_axes([BX, B, SQW, SQ])
    axb2 = fig.add_axes([BX + SQW + 0.011, B, SQW, SQ])
    cax = fig.add_axes([BX, B + SQ + 0.075, 2 * SQW + 0.011, 0.05])
    axc = fig.add_axes([0.578, B, 0.19, H])
    axd = fig.add_axes([0.842, B, 0.155, H])

    # (a) on-demand fetch at 5/10/20 us: geomean bar, min-max whiskers over the 7 models
    g = [d['a'][u]['gm'] for u in (5, 10, 20)]
    lo = [d['a'][u]['lo'] for u in (5, 10, 20)]
    hi = [d['a'][u]['hi'] for u in (5, 10, 20)]
    axa.bar(range(3), g, 0.55, color=BLUE, yerr=[np.maximum(0, np.subtract(g, lo)), np.maximum(0, np.subtract(hi, g))],
            error_kw=dict(ecolor=INK, elinewidth=0.8, capsize=2.2, capthick=0.8), **EDGE)
    axa.text(2, hi[2] + 0.35, f'{hi[2]:.1f}x', ha='center', fontweight='bold', fontsize=8)
    axa.set_xticks(range(3), ['5', '10', '20'])
    axa.set(ylabel='Norm. execution time', ylim=(0, 14), yticks=[0, 4, 8, 12])
    axa.set_xlabel('HBF access latency ($\\mu$s)', labelpad=2)

    # (b) real-GPU profiled access order (replotted from the shipped data)
    cmap = LinearSegmentedColormap.from_list('b', plt.get_cmap('Blues')(np.linspace(0.35, 1.0, 256)))
    pc = None
    for ax, kern, name in ((axb1, 'marlin_qkv', 'QKV-proj'), (axb2, 'fp16_lm_head', 'LM-head')):
        k = hm[hm['kernel'] == kern]
        xn, yn = k['x_plot'] / k['x_plot'].max(), k['va_mb'] / k['va_mb'].max()
        h2, _, _ = np.histogram2d(xn, yn, bins=[min(int(k['x_plot'].max()) + 1, 200), 56])
        pc = ax.imshow(np.ma.masked_where(h2.T == 0, h2.T), origin='lower', extent=[0, 1, 0, 1], aspect='auto',
                       cmap=cmap, norm=LogNorm(vmin=1), interpolation='nearest', rasterized=True)
        ax.plot([0, 1], [0, 1], 'k--', linewidth=1.0)
        ax.set(xlim=(0, 1), ylim=(0, 1), xticks=[0, 1])
        ax.tick_params(labelsize=7, pad=1.5)
        ax.text(0.055, 0.93, name, transform=ax.transAxes, va='top', fontsize=7,
                bbox=dict(facecolor='white', alpha=0.9, edgecolor='none', pad=1.2))
    axb1.set_yticks([0, 1])
    axb2.set_yticks([])
    axb1.set_ylabel('Tensor offset\n(norm.)', fontsize=8, labelpad=-4)
    fig.text(BX + SQW + 0.0055, B - 0.155, 'Stream position (norm.)', ha='center', fontsize=9)
    cb = fig.colorbar(pc, cax=cax, orientation='horizontal')
    cax.xaxis.set_ticks_position('top')
    cb.set_label('accesses', fontsize=7.5, labelpad=1.5)
    cb.ax.tick_params(labelsize=5.5, pad=0.5)

    # (c) H3 at 40 MB, VA vs demand order: stall attribution of execution time
    bx = [0, 0.75, 2.0, 2.75]
    keys = [('llama8b', 'va'), ('llama70b', 'va'), ('llama8b', 'demand'), ('llama70b', 'demand')]
    for x, key in zip(bx, keys):
        v = d['c'][key]
        bot = 0.0
        for seg, col in ((v['stallfree'], 'black'), (v['access'], BLUE), (v['capacity'], YELLOW),
                         (v['order'], RED)):
            if seg > 0:
                axc.bar(x, seg, 0.6, bottom=bot, color=col, **EDGE)
            bot += seg
        t = v['ratio']
        axc.text(x, t + 0.3, f'{t:.2g}x' if t < 10 else f'{t:.1f}x', ha='center', fontweight='bold', fontsize=7.5)
    axc.legend(handles=[Patch(facecolor=RED, label='Order stall', **EDGE),
                        Patch(facecolor=YELLOW, label='Capacity stall', **EDGE),
                        Patch(facecolor=BLUE, label='Access stall', **EDGE),
                        Patch(facecolor='black', label='Ideal-HBF', **EDGE)],
               frameon=False, fontsize=6.5, loc='upper right', handlelength=1.1, labelspacing=0.35)
    axc.text(0.03, 0.965, '40 MB buffer', transform=axc.transAxes, va='top', fontsize=7, color='#555555')
    axc.set_xticks(bx, ['8B', '70B', '8B', '70B'], fontsize=7.5)
    axc.text(0.375, -0.25, 'VA-order', transform=axc.get_xaxis_transform(), ha='center', fontsize=8)
    axc.text(2.375, -0.25, 'Demand-order', transform=axc.get_xaxis_transform(), ha='center', fontsize=8)
    axc.set(xlim=(-0.6, 3.35), ylabel='Norm. execution time', ylim=(0, 13.5), yticks=[0, 4, 8, 12])

    # (d) H3 seven-model geomean execution time vs buffer size
    axd.plot(range(4), d['d']['va'], '-o', color=RED, linewidth=2.0, markersize=5, markeredgecolor='black',
             markeredgewidth=0.4, label='$H^3$')
    axd.plot(range(4), d['d']['demand'], '-o', color=YELLOW_DK, linewidth=2.0, markersize=5,
             markeredgecolor='black', markeredgewidth=0.4, label='$H^3$ with\ndemand order')
    axd.plot([0], [1.0], '*', color=GREEN, markersize=13, markeredgecolor='black', markeredgewidth=0.4, zorder=5)
    axd.legend(frameon=False, fontsize=7, loc='upper right', handlelength=1.6, labelspacing=0.4)
    axd.text(0.25, 0.72, 'goal', color=GREEN, fontsize=7.5, fontweight='bold',
             bbox=dict(facecolor='white', edgecolor='none', pad=1.0))
    axd.set_xticks(range(4), ['40', '80', '160', '320'])
    axd.set(xlim=(-0.35, 3.35), ylabel='Norm. execution time', ylim=(0, 10.5), yticks=[0, 2, 4, 6, 8, 10])
    axd.set_xlabel('Staging Buffer (MB)', labelpad=2)
    for ax in (axa, axc, axd):
        ax.axhline(1.0, color='black', linestyle='--', linewidth=1)
        grid(ax)
    for x, ha, txt in ((0.142, 'center', '(a) HBF on-demand fetch slowdown'),
                       (BX + SQW + 0.0055, 'center', '(b) LLM kernel access order'),
                       (0.673, 'center', '(c) Limitations of $H^3$'),
                       (0.999, 'right', '(d) Goal: low overheads for HBF')):
        fig.text(x, 0.055, txt, ha=ha, va='bottom', fontsize=8.5, fontweight='bold')
    save(fig, out)


# ---------------------------------------------------------------------------------------------------- Fig. 8
def fig8(D, out):
    d = D.fig8()
    fig = plt.figure(figsize=(10, 1.9))
    ax = fig.add_axes([0.05, 0.22, 0.53, 0.72])
    ar = fig.add_axes([0.66, 0.22, 0.30, 0.72])
    style = {'HBF-naive': dict(color='black'), 'H3 40 MB': dict(color=BLUE_L, hatch='///'),
             'H3 160 MB': dict(color=BLUE, hatch='..'), 'H3 320 MB': dict(color=BLUE),
             'SlipStream 40 MB': dict(color=SALMON), 'SlipStream 16 MB': dict(color=GREEN)}
    names = list(d['bars'])
    w = 0.8 / len(names)
    x = np.arange(len(MODELS) + 1)
    for j, n in enumerate(names):
        lab = n.replace('H3', '$H^3$')
        ax.bar(x - 0.4 + w * (j + 0.5), d['bars'][n], w, label=lab, **style[n], **EDGE)
    ax.axhline(1.0, color='black', linewidth=1.2)
    ax.set_xticks(x, [LABEL[m] for m in MODELS] + ['Geomean'])
    ax.get_xticklabels()[-1].set_fontweight('bold')
    ax.set(ylim=(0, 1.2), yticks=np.arange(0, 1.21, 0.2), ylabel='Norm. Performance', xlim=(-0.5, len(x) - 0.5))
    ax.legend(ncol=6, fontsize=6.5, loc='lower center', bbox_to_anchor=(0.5, 0.98), frameon=True,
              handlelength=1.4, columnspacing=0.8, borderpad=0.3)
    grid(ax)
    ss, h3 = d['sweep']['SlipStream'], d['sweep']['H3']
    ar.plot([p[0] for p in h3], [p[1] for p in h3], '-o', color=BLUE, markersize=4, markeredgecolor='black',
            markeredgewidth=0.4, label='$H^3$')
    ar.plot([p[0] for p in ss], [p[1] for p in ss], '-o', color='black', markersize=4, label='SlipStream')
    for mbx, v, col, txt, off in ((ss[2][0], ss[2][1], GREEN, '16 MB', (-6, -14)),
                                  (ss[-1][0], ss[-1][1], SALMON, '40 MB', (8, -3))):
        ar.plot([mbx], [v], 'X', color=col, markersize=9, markeredgecolor='black', markeredgewidth=0.5, zorder=5)
        ar.annotate(txt, (mbx, v), textcoords='offset points', xytext=off, fontsize=7)
    ar.axhline(1.0, color='black', linewidth=1.2)
    ar.set_xscale('log', base=2)
    ar.set_xticks([4, 8, 16, 32, 64, 128, 256, 512], ['4', '8', '16', '32', '64', '128', '256', '512'])
    ar.set(xlim=(4, 512), ylim=(0, 1.2), yticks=np.arange(0, 1.21, 0.2), ylabel='Norm. Performance',
           xlabel='Staging SRAM Buffer (MB)')
    ar.legend(handles=[Line2D([], [], color=BLUE, marker='o', markeredgecolor='black', label='$H^3$'),
                       Line2D([], [], color='black', marker='X', label='SlipStream')],
              ncol=2, fontsize=7, loc='lower center', bbox_to_anchor=(0.35, 0.98), frameon=True)
    ar.grid(linestyle=':', alpha=0.6)
    save(fig, out)


# ---------------------------------------------------------------------------------------------------- Fig. 9
def fig9(D, out):
    d = D.fig9()
    fig, ax = plt.subplots(figsize=(3.6, 1.55))
    names = [n for n, _, _ in D.FIG9]
    w, gap = 0.2, 0.25
    xs, labels = [], []
    for i, m in enumerate(MODELS):
        for j, n in enumerate(names):
            x = i * (len(names) * w + gap) + j * w
            v = d[(m, n)]
            bot = 0
            for k, col in (('stallfree', F_FREE), ('access', F_ACC), ('order', F_ORD), ('capacity', F_CAP)):
                ax.bar(x, v[k], w * 0.9, bottom=bot, color=col, edgecolor='black', linewidth=0.3)
                bot += v[k]
        xs.append(i * (len(names) * w + gap) + 1.5 * w)
        labels.append(F9_LABEL[m])
    ax.set_xticks(xs, labels, fontsize=6)
    ax.set_yticks([0, 25, 50, 75, 100], ['0%', '25%', '50%', '75%', '100%'], fontsize=6)
    ax.set_ylabel('Execution time', fontsize=6.5)
    ax.set_ylim(0, 100)
    ax.legend(handles=[Patch(facecolor=c, label=l, edgecolor='black', linewidth=0.3) for c, l in
                       ((F_FREE, 'Stall-free'), (F_ACC, 'Access stall'), (F_ORD, 'Order stall'),
                        (F_CAP, 'Capacity stall'))], ncol=4, fontsize=6, frameon=False, loc='lower center',
              bbox_to_anchor=(0.5, 1.0), handlelength=1.2, columnspacing=1.0)
    save(fig, out)


# --------------------------------------------------------------------------------------------------- Fig. 10
def fig10(D, out):
    d = D.fig10()
    fig, ax = plt.subplots(figsize=(3.6, 1.5))
    cols = {'Ideal-HBF reference': 'black', 'H3 40 MB': BLUE, 'SlipStream 40 MB': SALMON, 'SlipStream 16 MB': GREEN}
    w = 0.2
    x = np.arange(len(MODELS))
    for j, (n, v) in enumerate(d.items()):
        ax.bar(x - 0.3 + j * w, [100 * u for u in v], w, color=cols[n], label=n.replace('H3', '$H^3$'), **EDGE)
    ax.set_xticks(x, [SHORT[m] for m in MODELS], fontsize=6.5)
    ax.set_yticks([0, 25, 50, 75, 100], ['0%', '25%', '50%', '75%', '100%'], fontsize=6.5)
    ax.set(ylim=(0, 100))
    ax.set_ylabel('HBF bandwidth util.', fontsize=7)
    ax.legend(ncol=4, fontsize=5.5, loc='lower center', bbox_to_anchor=(0.5, 0.98), handlelength=1.2,
              columnspacing=0.7)
    grid(ax)
    save(fig, out)


# --------------------------------------------------------------------------------------------------- Fig. 11
def fig11(D, out):
    d = D.fig11()
    fig, ax = plt.subplots(figsize=(3.6, 1.6))
    x = np.arange(len(MODELS))
    w = 0.3
    for off, pre, col, lab in ((-w / 2, 'need', GREEN, 'Min. req. residence (install$\\rightarrow$last use)'),
                               (w / 2, 'held', SALMON, 'Page lifetime (install$\\rightarrow$evict)')):
        avg = [d[m][f'{pre}_avg'] for m in MODELS]
        p95 = [d[m][f'{pre}_p95'] for m in MODELS]
        mx = [d[m][f'{pre}_max'] for m in MODELS]
        ax.bar(x + off, avg, w, color=col, label=lab, **EDGE)
        ax.errorbar(x + off, avg, yerr=[np.zeros(len(avg)), np.subtract(p95, avg)], fmt='none', ecolor='black',
                    elinewidth=0.8, capsize=2)
        ax.plot(x + off, mx, 'D', color=col, markersize=3.5, markeredgecolor='black', markeredgewidth=0.4)
    ax.set_yscale('log')
    ax.set(ylim=(0.5, 400))
    ax.set_xticks(x, [SHORT[m] for m in MODELS], fontsize=6.5)
    ax.set_ylabel('Page lifetime ($\\mu$s)', fontsize=7)
    h, l = ax.get_legend_handles_labels()
    h += [Line2D([], [], color='black', linewidth=0.8), Line2D([], [], marker='D', color='white',
                                                                markeredgecolor='black', markersize=4)]
    l += ['p95', 'Max']
    ax.legend(h, l, ncol=2, fontsize=5.5, loc='upper right', handlelength=1.2, columnspacing=0.8)
    grid(ax)
    save(fig, out)


# --------------------------------------------------------------------------------------------------- Fig. 12
def fig12(D, out):
    d = D.fig12()
    fig, ax = plt.subplots(figsize=(4.0, 1.6))
    w = 0.35
    for i, (name, a, b) in enumerate(d):
        if b is None:
            ax.bar(i, a, w, color=BLUE, **EDGE)
        else:
            ax.bar(i - w / 2, a, w, color=SALMON, label='40 MB' if i == 2 else None, **EDGE)
            ax.bar(i + w / 2, b, w, color=GREEN, label='16 MB' if i == 2 else None, **EDGE)
    ax.axhline(1.0, color='black', linewidth=1.2)
    ax.set_xticks(range(len(d)), [n.replace('H3', '$H^3$') for n, _, _ in d], fontsize=5)
    ax.set(ylim=(0, 1.2), yticks=np.arange(0, 1.21, 0.2))
    ax.set_ylabel('Norm. Performance', fontsize=7)
    ax.legend(fontsize=6, loc='upper left')
    grid(ax)
    save(fig, out)


# --------------------------------------------------------------------------------------------------- Fig. 13
def fig13(D, out):
    d = D.fig13()
    fig, ax = plt.subplots(figsize=(3.6, 1.6))
    w = 0.38
    n = len(MODELS) + 1
    ticks, labels = [], []
    for g, us in enumerate((5, 10, 20)):
        base = g * (n + 1)
        for k in range(n):
            ax.bar(base + k - w / 2, d[(us, 40)][k], w, color=SALMON, label='SlipStream 40 MB' if g == k == 0 else None,
                   **EDGE)
            ax.bar(base + k + w / 2, d[(us, 16)][k], w, color=GREEN, label='SlipStream 16 MB' if g == k == 0 else None,
                   **EDGE)
            ticks.append(base + k)
            labels.append(SHORT[MODELS[k]] if k < len(MODELS) else 'GM')
        ax.text(base + (n - 1) / 2, -0.42, f'{us} $\\mu$s', ha='center', fontsize=6.5,
                transform=ax.get_xaxis_transform())
    ax.axhline(1.0, color='black', linewidth=1.2)
    ax.set_xticks(ticks, labels, rotation=50, fontsize=5)
    for t in ax.get_xticklabels():
        if t.get_text() == 'GM':
            t.set_fontweight('bold')
    ax.set(ylim=(0, 1.3), yticks=np.arange(0, 1.21, 0.2), xlim=(-1, 3 * (n + 1) - 1))
    ax.set_ylabel('Norm. Performance', fontsize=7)
    ax.legend(ncol=2, fontsize=6, loc='lower center', bbox_to_anchor=(0.5, 0.98))
    grid(ax)
    save(fig, out)


# --------------------------------------------------------------------------------------------------- Fig. 14
def fig14(D, out):
    d = D.fig14()
    fig, axs = plt.subplots(1, 2, figsize=(3.6, 1.5), sharey=True)
    w = 0.3
    for ax, title, idx in ((axs[0], 'Qwen3-30B-A3B', (0, 1)), (axs[1], 'Qwen3-235B-A22B', (2, 3))):
        for k, i in enumerate(idx):
            ax.bar(k, d['ss40'][i], w, color=SALMON, label='SlipStream 40MB' if k == 0 else None, **EDGE)
            ax.bar(k + w, d['ss16'][i], w, color=GREEN, label='SlipStream 16MB' if k == 0 else None, **EDGE)
            ax.plot([k - w], [0.0], 'X', color=BLUE, markersize=7, markeredgecolor='black', markeredgewidth=0.4,
                    clip_on=False, label='$H^3$ (unsupported)' if k == 0 else None)
        ax.axhline(1.0, color='black', linewidth=1.2)
        ax.set_xticks([w / 2 - 0.1, 1 + w / 2 - 0.1], ['Batch = 8', 'Batch = 64'], fontsize=6.5)
        ax.set_title(title, fontsize=7)
        grid(ax)
    axs[0].set(ylim=(0, 1.1), yticks=np.arange(0, 1.01, 0.2))
    axs[0].set_ylabel('Norm. Performance', fontsize=7)
    h, l = axs[0].get_legend_handles_labels()
    want = ['$H^3$ (unsupported)', 'SlipStream 40MB', 'SlipStream 16MB']
    fig.legend([h[l.index(x)] for x in want], want, ncol=3, fontsize=5.5, loc='lower center',
               bbox_to_anchor=(0.5, 0.98))
    save(fig, out)


DRAW = {2: fig2, 8: fig8, 9: fig9, 10: fig10, 11: fig11, 12: fig12, 13: fig13, 14: fig14}
