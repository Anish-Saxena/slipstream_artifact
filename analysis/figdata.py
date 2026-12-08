#!/usr/bin/env python3
"""The numbers behind each figure, computed from run metrics (results/results.csv or the paper's
analysis/paper_data/run_metrics.csv). Used by compare.py and plot_all.py (drawing: plots.py).

All performance values are normalized to ideal-HBF of the same model: perf = ideal cycles / cycles
(execution time = the inverse). Geometric means are over the seven dense models.
"""
import csv
import json
import math
import os
import sys

AE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(AE, 'experiments'))
import exp  # noqa: E402

MODELS = ['llama8b', 'mistral24b', 'qwen25_32b', 'deepseek67b', 'llama70b', 'qwen25_72b', 'llama405b']
LABEL = {'llama8b': 'Llama-\n8B', 'mistral24b': 'Mistral-\n24B', 'qwen25_32b': 'Qwen2.5-\n32B',
         'deepseek67b': 'DeepSeek-\n67B', 'llama70b': 'Llama-\n70B', 'qwen25_72b': 'Qwen2.5-\n72B',
         'llama405b': 'Llama-\n405B'}
SHORT = {'llama8b': 'L8', 'mistral24b': 'M24', 'qwen25_32b': 'Q32', 'deepseek67b': 'D67', 'llama70b': 'L70',
         'qwen25_72b': 'Q72', 'llama405b': 'L405'}
MOE = ['q30_trt_b8', 'q30_trt_b64', 'q235_trt_b8', 'q235_trt_b64']
H3_MB = [40, 80, 160, 320]
SS_MB = [8, 12, 16, 20, 24, 32, 40]
CORE_HZ, DRAM_HZ = 1.41e9, 1.512e9   # GPU core clock; DRAM clock (LHB_RESIDENCE cycles)
HBF_PEAK = 247e9                      # bytes/s of the scaled system (5 channels x 49.4 GB/s)
FLIGHT = 20e-6 * CORE_HZ              # one 20 us HBF flight, in GPU cycles


def gm(v):
    v = list(v)
    return math.exp(sum(math.log(x) for x in v) / len(v))


class Data:
    """Run metrics keyed by experiment id. source='results' (your runs) or 'paper' (the paper's runs)."""

    def __init__(self, source='results'):
        self.source = source
        f = (os.path.join(AE, 'results', 'results.csv') if source == 'results'
             else os.path.join(AE, 'analysis', 'paper_data', 'run_metrics.csv'))
        if not os.path.exists(f):
            sys.exit(f'{f} not found: run python3 analysis/collect.py first')
        with open(f) as fh:
            self.m = {r['id']: r for r in csv.DictReader(l for l in fh if not l.startswith('#'))}
        self.rows = {r['id']: r for r in exp.rows()}

    # ---- access --------------------------------------------------------------------------------------
    def has(self, *ids):
        return all(self.m.get(i, {}).get('state') in exp.FINISHED for i in ids)

    def missing(self, ids):
        return [i for i in ids if not self.has(i)]

    def cyc(self, i):
        return float(self.m[i]['cycles'])

    def num(self, i, k):
        return float(self.m[i][k])

    def spans(self, i):
        return [int(x) for x in self.m[i]['spans'].split(';')]

    def ideal(self, model):
        return self.cyc(f'moe.{model}.ideal' if model in MOE else f'ideal.{model}')

    def perf(self, i, model):
        return self.ideal(model) / self.cyc(i)

    def slow(self, i, model):
        return self.cyc(i) / self.ideal(model)

    # ---- stall attribution (Figs. 2(c) and 9) ---------------------------------------------------------
    def weight_sks(self, model):
        """Sub-kernels that read weights from HBF (those with a SlipStream staging stream)."""
        stream = os.path.join(AE, 'traces', model, 'stream.txt')
        if not os.path.exists(stream):   # traces not unpacked: the same list, saved from the traces
            with open(os.path.join(AE, 'analysis', 'paper_data', 'weight_subkernels.json')) as f:
                return set(json.load(f)[model])
        sks = set()
        with open(stream) as f:
            for line in f:
                q = line.split()
                if len(q) >= 3 and not line.startswith('#'):
                    sks.add(int(q[1]))
        return sks

    def decompose(self, i, model):
        """Per sub-kernel k: delta_k = span_k(design) - span_k(ideal-HBF).
        cold start (access stall) = min(max(delta_k, 0), one HBF flight) of each weight-reading sub-kernel;
        stall = the rest of a positive delta_k; gain = negative delta_k (sub-kernel faster than ideal-HBF).
        Returned in units of the ideal-HBF execution time."""
        sd, si = self.spans(i), self.spans(f'ideal.{model}')
        assert len(sd) == len(si), (i, len(sd), len(si))
        wsk = self.weight_sks(model)
        ideal = float(sum(si))
        cold = stall = gain = 0.0
        for k, (a, b) in enumerate(zip(sd, si)):
            dk = a - b
            c = min(max(dk, 0), FLIGHT) if k in wsk else 0.0
            rest = dk - c
            cold += c
            if rest >= 0:
                stall += rest
            else:
                gain -= rest
        return dict(ratio=sum(sd) / ideal, cold=cold / ideal, stall=stall / ideal, gain=gain / ideal)

    # ---- figures -------------------------------------------------------------------------------------
    def fig2(self):
        a = {}
        for us in (5, 10, 20):
            v = [self.slow(f'naive.{m}.{us}us', m) for m in MODELS]
            a[us] = dict(gm=gm(v), lo=min(v), hi=max(v))
        c = {}
        for m in ('llama8b', 'llama70b'):
            for order, pre in (('va', 'h3va'), ('demand', 'h3dem')):
                d = self.decompose(f'{pre}.{m}.40mb', m)
                c[(m, order)] = dict(ratio=d['ratio'], stallfree=1 - d['gain'], access=d['cold'],
                                     capacity=d['stall'] if order == 'demand' else 0.0,
                                     order=d['stall'] if order == 'va' else 0.0)
        dd = {order: [gm(self.slow(f'{pre}.{m}.{mb}mb', m) for m in MODELS) for mb in H3_MB]
              for order, pre in (('va', 'h3va'), ('demand', 'h3dem'))}
        return dict(a=a, c=c, d=dd)

    def fig2_ids(self):
        return ([f'ideal.{m}' for m in MODELS] + [f'naive.{m}.{u}us' for m in MODELS for u in (5, 10, 20)] +
                [f'{p}.{m}.{mb}mb' for p in ('h3va', 'h3dem') for m in MODELS for mb in H3_MB])

    def fig8(self):
        bars = {}
        series = [('HBF-naive', 'naive.{}.20us'), ('H3 40 MB', 'h3va.{}.40mb'), ('H3 160 MB', 'h3va.{}.160mb'),
                  ('H3 320 MB', 'h3va.{}.320mb'), ('SlipStream 40 MB', 'ss.{}.40mb'),
                  ('SlipStream 16 MB', 'ss.{}.16mb')]
        for name, pat in series:
            v = [self.perf(pat.format(m), m) for m in MODELS]
            bars[name] = v + [gm(v)]
        sweep = {}
        for name, pre, sizes in (('SlipStream', 'ss', SS_MB), ('H3', 'h3va', H3_MB)):
            pts = []
            for mb in sizes:
                mb_exact = float(self.rows[f'{pre}.llama8b.{mb}mb']['lhb_kb']) * 8 / 1024
                pts.append((mb_exact, gm(self.perf(f'{pre}.{m}.{mb}mb', m) for m in MODELS)))
            sweep[name] = pts
        return dict(bars=bars, sweep=sweep)

    def fig8_ids(self):
        return ([f'ideal.{m}' for m in MODELS] + [f'naive.{m}.20us' for m in MODELS] +
                [f'h3va.{m}.{mb}mb' for m in MODELS for mb in H3_MB] +
                [f'ss.{m}.{mb}mb' for m in MODELS for mb in SS_MB])

    FIG9 = [('H3-40MB (VA order)', 'h3va.{}.40mb', 'order'), ('H3-40MB (demand order)', 'h3dem.{}.40mb', 'capacity'),
            ('SlipStream 40 MB', 'ss.{}.40mb', 'access'), ('SlipStream 16 MB', 'ss.{}.16mb', 'access')]

    def fig9(self):
        out = {}
        for m in MODELS:
            for name, pat, cls in self.FIG9:
                d = self.decompose(pat.format(m), m)
                r = d['ratio']
                acc = d['cold'] + (d['stall'] if cls == 'access' else 0.0)
                out[(m, name)] = dict(stallfree=100 * (r - d['cold'] - d['stall']) / r, access=100 * acc / r,
                                      order=100 * d['stall'] / r if cls == 'order' else 0.0,
                                      capacity=100 * d['stall'] / r if cls == 'capacity' else 0.0)
        return out

    def fig9_ids(self):
        return [f'ideal.{m}' for m in MODELS] + [p.format(m) for m in MODELS for _, p, _ in self.FIG9]

    FIG10 = [('Ideal-HBF reference', 'ideal.{}'), ('H3 40 MB', 'h3va.{}.40mb'), ('SlipStream 40 MB', 'ss.{}.40mb'),
             ('SlipStream 16 MB', 'ss.{}.16mb')]

    def weight_time(self, i, model):
        """Core cycles run i spends in the sub-kernels that read weights from HBF (GRID_BARRIER spans).
        Equals the whole run for every model except Llama-8B, whose trace also holds three attention
        sub-kernels that read no HBF weights."""
        sp = self.spans(i)
        return sum(sp[k] for k in self.weight_sks(model))

    def fig10(self):
        """Sustained HBF read bandwidth as a fraction of peak while weights stream:
        pages x 4 KB / (peak x time in the weight-reading sub-kernels).
        Ideal-HBF serves weights outside the HBF model (it reads no HBF pages), so its reference is the same
        weight bytes (SlipStream-40MB's page count) delivered within ideal-HBF's weight-reading time."""
        def util(pages_id, time_id, model):
            return self.num(pages_id, 'hbf_pages') * 4096 / (HBF_PEAK * self.weight_time(time_id, model) / CORE_HZ)
        out = {}
        for name, pat in self.FIG10:
            out[name] = [util(f'ss.{m}.40mb' if name.startswith('Ideal') else pat.format(m), pat.format(m), m)
                         for m in MODELS]
        return out

    def fig10_ids(self):
        return [p.format(m) for _, p in self.FIG10 for m in MODELS]

    def fig11(self):
        """16 MB buffer, microseconds: install -> last demand (PAGE_IV) vs install -> eviction (LHB_RESIDENCE)."""
        out = {}
        for m in MODELS:
            i = f'ss.{m}.16mb'
            out[m] = dict(need_avg=self.num(i, 'resid_avg') / CORE_HZ * 1e6,
                          need_p95=self.num(i, 'resid_p95') / CORE_HZ * 1e6,
                          need_max=self.num(i, 'resid_max') / CORE_HZ * 1e6,
                          held_avg=self.num(i, 'held_avg') / DRAM_HZ * 1e6,
                          held_p95=self.num(i, 'held_p95') / DRAM_HZ * 1e6,
                          held_max=self.num(i, 'held_max') / DRAM_HZ * 1e6)
        return out

    def fig11_ids(self):
        return [f'ss.{m}.16mb' for m in MODELS]

    FIG12 = [('H3-40MB', 'h3va.{}.40mb', None), ('H3-40MB +\nSlipStream-SW', 'h3dem.{}.40mb', None),
             ('+SSHR staging\n(FIFO buffer)', 'abl2.{}.40mb', 'abl2.{}.16mb'),
             ('+demand-paced\nadmit', 'abl3.{}.40mb', 'abl3.{}.16mb'),
             ('+consume-aware\nevict (SlipStream)', 'ss.{}.40mb', 'ss.{}.16mb')]

    def fig12(self):
        return [(name, gm(self.perf(p40.format(m), m) for m in MODELS),
                 gm(self.perf(p16.format(m), m) for m in MODELS) if p16 else None) for name, p40, p16 in self.FIG12]

    def fig12_ids(self):
        return [f'ideal.{m}' for m in MODELS] + [p.format(m) for _, a, b in self.FIG12 for p in (a, b) if p
                                                  for m in MODELS]

    def fig13(self):
        out = {}
        for us in (5, 10, 20):
            for mb in (40, 16):
                ids = [(f'ss.{m}.{mb}mb' if us == 20 else f'sslat.{m}.{mb}mb.{us}us') for m in MODELS]
                v = [self.perf(i, m) for i, m in zip(ids, MODELS)]
                out[(us, mb)] = v + [gm(v)]
        return out

    def fig13_ids(self):
        return ([f'ideal.{m}' for m in MODELS] + [f'ss.{m}.{mb}mb' for m in MODELS for mb in (40, 16)] +
                [f'sslat.{m}.{mb}mb.{us}us' for m in MODELS for mb in (40, 16) for us in (5, 10)])

    def fig14(self):
        out = {}
        for d in ('ss40', 'ss16'):
            v = [self.perf(f'moe.{c}.{d}', c) for c in MOE]
            out[d] = v + [gm(v)]
        return out

    def fig14_ids(self):
        return [f'moe.{c}.{d}' for c in MOE for d in ('ideal', 'ss40', 'ss16')]


FIGS = [2, 8, 9, 10, 11, 12, 13, 14]
SET_FIGS = {'key': [2, 8, 9, 10, 11], 'key-lite': [2, 8, 9, 10, 11], 'pilot': [], 'gate': [], 'opt12': [12], 'opt13': [13], 'opt14': [14],
            'all': FIGS}


def set_figs(s):
    """Figures covered by a set name or a comma-separated list of sets."""
    return sorted(set().union(*(SET_FIGS.get(x, FIGS) for x in s.split(','))))


def use_models(sets, models=None):
    """Restrict every figure to a subset of the dense models (in place, so all modules see it).
    --models wins; set key-lite (without key/all) drops Llama-405B. Returns a note for the output, or ''."""
    ss = (sets or '').split(',')
    if models:
        keep = models.split(',')
        bad = [m for m in keep if m not in MODELS]
        if bad:
            sys.exit(f'unknown model(s) {bad}; choose from {",".join(MODELS)}')
    elif 'key-lite' in ss and not ({'key', 'all'} & set(ss)):
        keep = [m for m in MODELS if m != 'llama405b']
    else:
        return ''
    MODELS[:] = [m for m in MODELS if m in keep]
    return (f'NOTE: models restricted to {",".join(MODELS)}; geomeans cover these models only, and the '
            f'[paper runs] values are computed over the same models.')
