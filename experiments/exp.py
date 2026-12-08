#!/usr/bin/env python3
"""Helper for the experiment scripts (Python 3.6+, standard library only).

  exp.py list   --set SET [--shard I/K] [--pending] [--runs-dir D]   ids, longest first, with est. hours and GB
  exp.py get    ID FIELD                                             one field of experiments.csv
  exp.py config ID                                                   the full gpgpusim.config for a run
  exp.py check  ID [--runs-dir D]                                    MATCH/DIFF/NEW/FAILED/RUNNING/PENDING for one run
  exp.py status --set SET [--runs-dir D] [-v]                        summary table for a set (exit 0 iff all MATCH/NEW)

States: MATCH/DIFF = finished with/without the expected cycle count; NEW = finished, no expected value
(expected_cycles 0, e.g. a configuration you added); FAILED; RUNNING; PENDING = not started.
  exp.py sets                                                        the sets and their sizes

Every simulation is defined by one row of experiments.csv: the design template in designs/<design>.flags,
filled in with the row's buffer size (lhb_kb), HBF latency (hbf_latency_ns), the model's input files in
traces/<model>/, and any extra_flags. The base GPU configuration (scaled A100) is
sim/accel-sim-framework/gpu-simulator/configs/tested-cfgs/SM80_A100_scaled8/{trace,gpgpusim}.config.
"""
import argparse
import csv
import os
import re
import sys

EXP = os.path.dirname(os.path.abspath(__file__))
AE = os.path.dirname(EXP)
CFG = os.path.join(AE, 'sim', 'accel-sim-framework', 'gpu-simulator', 'configs')
BASE = os.path.join(CFG, 'tested-cfgs', 'SM80_A100_scaled8')
YAML = os.path.join(CFG, 'ramulator2', 'A100_HBM2e.yaml')
FINAL = re.compile(rb'^gpu_tot_sim_cycle = (\d+)', re.M)
FINISHED = ('MATCH', 'DIFF', 'NEW')
FAIL = re.compile(rb'(Assertion|Segmentation fault|ICNT_ROUTE_ERR|underflow|GPGPU-Sim: \*\* ERROR|terminate called)')


def rows():
    with open(os.path.join(EXP, 'experiments.csv')) as f:
        return list(csv.DictReader(f))


def row(eid):
    for r in rows():
        if r['id'] == eid:
            return r
    sys.exit(f'exp.py: unknown experiment id {eid!r} (see experiments/experiments.csv)')


def in_set(r, s):
    """s: one set name, 'all', or a comma-separated list (e.g. key,opt12)."""
    return any(x == 'all' or x in r['sets'].split() for x in s.split(','))


def runs_dir(a):
    return os.path.abspath(a or os.environ.get('RUNS_DIR') or os.path.join(AE, 'runs'))


def config(r):
    """Full gpgpusim.config text for one experiment."""
    tdir = os.path.join(AE, 'traces', r['model'])
    vals = {'HBF_LAT_NS': r['hbf_latency_ns'], 'LHB_KB': r['lhb_kb'],
            'WEIGHTS': os.path.join(tdir, 'weights.json'), 'PAGES': os.path.join(tdir, 'pages.json'),
            'PAGES_VA': os.path.join(tdir, 'pages_va.json'), 'STREAM': os.path.join(tdir, 'stream.txt'),
            'CTA_STREAMS': os.path.join(tdir, 'cta_streams.txt')}
    tmpl = open(os.path.join(EXP, 'designs', r['design'] + '.flags')).read()

    def sub(m):
        if not vals.get(m.group(1)):
            sys.exit(f'exp.py: {r["id"]}: design {r["design"]} needs ${{{m.group(1)}}} but the row has no value')
        return vals[m.group(1)]

    flags = re.sub(r'\$\{(\w+)\}', sub, tmpl)
    for line in flags.splitlines():
        for p in re.findall(r'(/\S+\.(?:json|txt))', line.split('#')[0]):
            if not os.path.exists(p):
                sys.exit(f'exp.py: {r["id"]}: input file missing: {p} (run ./download_traces.sh)')
    parts = [open(os.path.join(BASE, 'trace.config')).read(), open(os.path.join(BASE, 'gpgpusim.config')).read(),
             f'# ---- SlipStream artifact: experiment {r["id"]} ----',
             f'-gpgpu_ramulator2_config {YAML}', flags]
    if r['extra_flags']:
        parts.append('# per-experiment extra flags (experiments.csv: extra_flags)\n' + r['extra_flags'])
    return '\n'.join(p.rstrip('\n') for p in parts) + '\n'


def check(r, rd):
    """(state, cycles) of one run directory."""
    d = os.path.join(rd, r['id'])
    out = os.path.join(d, 'sim_output.txt')
    st = os.path.join(d, 'STATUS')
    if not os.path.exists(out):
        return ('PENDING', None)
    status = open(st).read().split() if os.path.exists(st) else []
    if status and status[0] == 'RUNNING':
        return ('RUNNING', None)
    if status and status[0] == 'FAILED':
        return ('FAILED', None)
    with open(out, 'rb') as f:
        f.seek(0, 2)
        size = f.tell()
        f.seek(max(0, size - 2_000_000))
        cyc = FINAL.findall(f.read())
        if not cyc and size > 2_000_000:   # e.g. a PAGE_IV dump printed after the final cycle count
            f.seek(0)
            cyc = FINAL.findall(f.read())
    if not cyc:
        return ('FAILED', None)
    c = int(cyc[-1])
    e = int(r['expected_cycles'] or 0)
    return ('NEW' if e == 0 else 'MATCH' if c == e else 'DIFF', c)


def shard(rs, spec):
    """Longest-processing-time assignment of runs to K shards (deterministic, balances est_hours)."""
    i, k = (int(x) for x in spec.split('/'))
    assert 1 <= i <= k, '--shard I/K needs 1 <= I <= K'
    load = [0.0] * k
    mine = []
    for r in sorted(rs, key=lambda r: (-float(r['est_hours']), r['id'])):
        j = min(range(k), key=lambda j: (load[j], j))
        load[j] += float(r['est_hours'])
        if j == i - 1:
            mine.append(r)
    return mine


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['list', 'get', 'config', 'check', 'status', 'sets'])
    ap.add_argument('args', nargs='*')
    ap.add_argument('--set', default=None)
    ap.add_argument('--shard', default=None)
    ap.add_argument('--pending', action='store_true', help='list: skip runs that already finished (MATCH/DIFF/NEW)')
    ap.add_argument('--runs-dir', default=None)
    ap.add_argument('-v', '--verbose', action='store_true')
    a = ap.parse_args()
    rd = runs_dir(a.runs_dir)

    if a.cmd == 'sets':
        cnt = {}
        for r in rows():
            for s in r['sets'].split():
                n, h = cnt.get(s, (0, 0.0))
                cnt[s] = (n + 1, h + float(r['est_hours']))
        for s, (n, h) in sorted(cnt.items()):
            print(f'{s:10s} {n:4d} simulations  ~{h:6.1f} core-hours')
        return
    need = {'get': 2, 'config': 1, 'check': 1}.get(a.cmd, 0)
    if len(a.args) < need:
        sys.exit(f'usage: exp.py {a.cmd} ID' + (' FIELD' if a.cmd == 'get' else '') + '  (see: exp.py --help)')
    if a.cmd == 'get':
        print(row(a.args[0])[a.args[1]])
        return
    if a.cmd == 'config':
        sys.stdout.write(config(row(a.args[0])))
        return
    if a.cmd == 'check':
        st, c = check(row(a.args[0]), rd)
        print(st, c if c is not None else '')
        return

    if not a.set:
        sys.exit('exp.py: --set is required (see: exp.py sets)')
    rs = [r for r in rows() if in_set(r, a.set)]
    if not rs:
        sys.exit(f'exp.py: no experiments in set {a.set!r} (see: exp.py sets)')
    if a.shard:
        rs = shard(rs, a.shard)

    if a.cmd == 'list':
        rs.sort(key=lambda r: (-float(r['est_hours']), r['id']))
        for r in rs:
            if a.pending and check(r, rd)[0] in FINISHED:
                continue
            print(r['id'], r['est_hours'], r['est_mem_gb'])
        return

    # status
    counts = {}
    lines = []
    for r in rs:
        st, c = check(r, rd)
        counts[st] = counts.get(st, 0) + 1
        if st in ('DIFF', 'FAILED') or a.verbose:
            extra = ''
            if st == 'DIFF':
                e = int(r['expected_cycles'])
                extra = f'cycles {c:,} vs expected {e:,} ({100.0 * (c - e) / e:+.3f}%)'
            elif st == 'FAILED':
                extra = f'see {os.path.join(rd, r["id"], "sim_output.txt")}'
            elif c is not None:
                extra = f'cycles {c:,}'
            lines.append(f'  {st:8s} {r["id"]:28s} {extra}')
    order = ['MATCH', 'DIFF', 'NEW', 'FAILED', 'RUNNING', 'PENDING']
    print(f'set {a.set}{" shard " + a.shard if a.shard else ""}: {len(rs)} runs in {rd}')
    print('  ' + '  '.join(f'{k}={counts.get(k, 0)}' for k in order))
    if lines:
        print('\n'.join(lines))
    sys.exit(0 if counts.get('MATCH', 0) + counts.get('NEW', 0) == len(rs) else 1)


if __name__ == '__main__':
    main()
