#!/usr/bin/env python3
"""Parse every finished simulation in runs/ into results/results.csv (one row per run).

  python3 analysis/collect.py [--runs-dir DIR] [--out FILE]

Columns (raw simulator units; the figure scripts convert them):
  id, state            MATCH / DIFF / NEW / FAILED / RUNNING / PENDING (see experiments/exp.py)
  cycles               final gpu_tot_sim_cycle (GPU core clock, 1410 MHz)
  spans                GPU cycles of each sub-kernel (operator) of the stitched decode layer, ';'-separated,
                       from the GRID_BARRIER arrival cycles (used by the stall attribution, Figs. 2(c) and 9)
  hbf_pages            4 KB pages read from HBF, summed over the 5 memory partitions (Fig. 10)
  held_avg/p95/max     staging-buffer residence of evicted pages, install -> eviction, in DRAM cycles
                       (1512 MHz), from LHB_RESIDENCE (p95 = upper edge of its 1K-cycle histogram bucket)
  piv_pages, resid_avg/p95/max   per-page install -> last demand access, in GPU cycles, from the PAGE_IV
                       lines that 16 MB SlipStream runs print (Fig. 11)
"""
import argparse
import csv
import glob
import os
import re
import statistics
import sys

AE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(AE, 'experiments'))
import exp  # noqa: E402

FIELDS = ['id', 'state', 'cycles', 'spans', 'hbf_pages', 'held_avg', 'held_p95', 'held_max',
          'piv_pages', 'resid_avg', 'resid_p95', 'resid_max']


def hist_pct(buckets, q):
    """Upper edge (cycles) of the 1K-cycle histogram bucket holding the q-quantile."""
    tot = sum(c for _, c in buckets)
    cum = 0
    for lo, c in sorted(buckets):
        cum += c
        if cum >= q * tot:
            return (lo + 1) * 1000
    return None


def quantile(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(p * len(v)))]


def parse_run(d):
    """Metrics of one run directory (the directory that holds sim_output.txt)."""
    out = {}
    so = os.path.join(d, 'sim_output.txt')
    barriers, finals, piv = [], [], []
    held = None
    hist = []
    with open(so, errors='replace') as f:
        for line in f:
            if line.startswith('GRID_BARRIER '):
                m = re.match(r'GRID_BARRIER \d+: all \d+ SMs arrived at cycle (\d+)', line)
                if m:
                    barriers.append(int(m.group(1)))
            elif line.startswith('gpu_tot_sim_cycle'):
                finals.append(int(line.split('=')[1]))
            elif line.startswith('PAGE_IV '):
                m = re.search(r'present=(\d+) first=(\d+) last=(\d+)', line)
                if m:
                    p, fi, la = (int(x) for x in m.groups())
                    if p and fi >= p:            # pages that were never install-notified are skipped
                        piv.append(la - p)
            elif 'LHB_RESIDENCE Stack' in line and held is None:
                m = re.search(r'evictions=(\d+) avg=(\d+) min=(\d+) max=(\d+)', line)
                if m:
                    held = [int(x) for x in m.groups()]
            elif 'LHB_RESIDENCE_HIST (1K-cycle buckets, all)' in line and not hist:
                hist = [(int(a), int(c)) for a, c in re.findall(r'\[(\d+)K-\d+K\)=(\d+)', line)]
    if finals:
        out['cycles'] = finals[-1]
        if barriers:
            pts = [0] + barriers + [finals[-1]]
            out['spans'] = ';'.join(str(pts[i + 1] - pts[i]) for i in range(len(pts) - 1))
    st = os.path.join(d, 'ramulator2_stats.txt')
    if os.path.exists(st):
        pages = [int(m.group(1)) for m in re.finditer(r'hbf_pages=(\d+)', open(st).read())]
        if pages:
            out['hbf_pages'] = sum(pages)
    if held:
        out.update(held_avg=held[1], held_max=held[3])
        if hist:
            out['held_p95'] = hist_pct(hist, 0.95)
    if piv:
        out.update(piv_pages=len(piv), resid_avg=round(statistics.mean(piv), 1),
                   resid_p95=quantile(piv, 0.95), resid_max=max(piv))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--runs-dir', default=None)
    ap.add_argument('--out', default=os.path.join(AE, 'results', 'results.csv'))
    a = ap.parse_args()
    rd = exp.runs_dir(a.runs_dir)
    rows = []
    for r in exp.rows():
        st, _ = exp.check(r, rd)
        row = dict(id=r['id'], state=st)
        if st in exp.FINISHED:
            row.update(parse_run(os.path.join(rd, r['id'])))
        rows.append(row)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    n = sum(1 for r in rows if r['state'] in exp.FINISHED)
    print(f'collected {n} finished runs (of {len(rows)}) from {rd} -> {os.path.relpath(a.out, AE)}')


if __name__ == '__main__':
    main()
