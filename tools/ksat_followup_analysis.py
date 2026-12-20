#!/usr/bin/env python3
"""The four tests of docs/ksat_followup.md.

    python tools/ksat_followup_analysis.py [--dir checkpoint/kbody]

A  <dir>/ksat_time/*.npz     steps at which the overlaps with the pair couplings (t2) and the three-spin part (t3)
                             first exceed 0.5, pairwise MLP on XORSAT and K-SAT
B  <dir>/ksat_steps.csv      N3 for the teachers with one order removed
C  <dir>/ksat_weight.csv     N3, N2 for the weights of the lower-order terms
D  <dir>/ksat_search.csv     samples at which the gated search keeps half of the true triples
F  <dir>/ksat_decoy.csv      N3, N2 for the teacher with the pair couplings moved to decoy triples
I  <dir>/xorsat_budget.csv   the same for the XORSAT teacher at n = 32 ... 96
H  <dir>/ksat_budget2.csv    N3, N2 at n = 96 ... 256 for 1, 4, 16 times the training steps
G  <dir>/ksat_budget.csv     overlaps at n = 256 with four times the training steps, against ksat_large.csv
E  <dir>/ksat_large.csv      N3, N2 of the pairwise MLP on the K-SAT teacher at n = 128, 192, 256
The reference sweep docs/data/ksat.csv (XORSAT, K-SAT) is read for B and C.
"""
import argparse
import collections
import csv
import glob
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ksat_analysis import crossing                        # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def gm(x):
    return float(np.exp(np.mean(np.log(x))))


def thresholds(paths, field, level, students=None, scale=None):
    """{teacher: {n: [(flag, N) per realization]}}: N at which `field` first exceeds `level`"""
    runs = collections.defaultdict(dict)
    for path in paths:
        if not os.path.isfile(path):
            continue
        for r in csv.DictReader(open(path)):
            if students and r['student'] not in students:
                continue
            if r.get(field, '') == '':
                continue
            t, _, real = r['teacher'].partition('#')
            v = float(r[field]) / (float(r[scale]) if scale else 1.0)
            runs[(t, int(r['n']), real or '0')][int(r['N'])] = v
    out = collections.defaultdict(lambda: collections.defaultdict(list))
    for (t, n, _), q in sorted(runs.items()):
        Ns = sorted(q)
        out[t][n].append(crossing(Ns, [q[N] for N in Ns], level))
    return out


def table(th, order, title):
    print(title)
    for t in order:
        if t not in th:
            continue
        cells, pts = [], []
        for n in sorted(th[t]):
            x = np.array([v for _, v in th[t][n]])
            fl = ''.join(sorted({f for f, _ in th[t][n]}))
            cells.append('n={}: {}{:.0f}'.format(n, fl, gm(x)))
            if fl == '':
                pts.append((n, gm(x)))
        a = np.polyfit(np.log([p[0] for p in pts]), np.log([p[1] for p in pts]), 1)[0] if len(pts) >= 2 else np.nan
        loc = ['{:.1f}'.format(np.log(q[1] / p[1]) / np.log(q[0] / p[0])) for p, q in zip(pts, pts[1:])]
        print('  {:<10s} exponent {:+.2f}  (between sizes: {})'.format(t, a, ', '.join(loc)))
        print('             ' + ';  '.join(cells))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default=os.path.join(ROOT, 'checkpoint/kbody'))
    a = ap.parse_args()
    ref = os.path.join(ROOT, 'docs/data/ksat.csv')
    mlp = {'pairwise_x4_long'}

    files = sorted(glob.glob(os.path.join(a.dir, 'ksat_time', '*.npz')))
    if files:
        print('A  overlaps during training: steps t2, t3 at which the overlaps with the pair couplings and the three-spin part exceed 0.5')
        T = {}
        for f in files:
            m = re.match(r'(xorsat|ksat)(?:r(\d+))?_pairwise_x4_long_n(\d+)_N(\d+)_s\d+\.npz', os.path.basename(f))
            if not m:
                continue
            z = np.load(f)
            tr, orders = z['traj'], z['orders'].tolist()

            def first(d):
                if d not in orders:
                    return np.nan
                v = tr[:, 1 + orders.index(d)]
                i = np.flatnonzero(v >= 0.5)
                return float(tr[i[0], 0]) if len(i) else np.inf
            T[(m.group(1), int(m.group(3)), m.group(2) or '0')] = (first(2), first(3), int(m.group(4)))
        print('   {:>4s} {:>8s} {:>4s} {:>9s} {:>9s} {:>12s} {:>18s}'.format('n', 'N', 'real', 't2(KSAT)', 't3(KSAT)', 't3(XORSAT)', 't3(KSAT)/t3(XOR)'))
        for (t, n, real), (t2, t3, N) in sorted(T.items(), key=lambda kv: (kv[0][1], kv[0][2])):
            if t != 'ksat' or ('xorsat', n, real) not in T:
                continue
            x3 = T[('xorsat', n, real)][1]
            print('   {:>4d} {:>8d} {:>4s} {:>9.0f} {:>9.0f} {:>12.0f} {:>18.2f}   {}'.format(
                n, N, real, t2, t3, x3, t3 / x3, 't3 > t2' if t3 > t2 else 't3 <= t2'))
        print()

    steps, weight = os.path.join(a.dir, 'ksat_steps.csv'), os.path.join(a.dir, 'ksat_weight.csv')
    if os.path.isfile(steps):
        th = thresholds([ref, steps], 'ov3', 0.7, mlp)
        table(th, ['xorsat', 'ksat13', 'ksat23', 'ksat'], 'B  one step removed: N3 of the pairwise MLP (geometric mean over realizations)')
        for t, lo, hi in (('ksat13', 168000, None), ('ksat23', 68000, 153000)):
            if 96 in th.get(t, {}):
                x = gm([v for _, v in th[t][96]]); fl = ''.join(sorted({f for f, _ in th[t][96]}))
                ok = (x > lo or '>' in fl) if hi is None else (lo <= x <= hi and fl == '')
                print('  {} at n = 96: {}{:.0f}  -> {}'.format(t, fl, x, 'as predicted' if ok else 'NOT as predicted'))
        print()
    if os.path.isfile(weight):
        order = ['xorsat', 'ksatw0.25', 'ksatw0.5', 'ksat', 'ksatw2']
        th3 = thresholds([ref, weight], 'ov3', 0.7, mlp)
        table(th3, order, 'C  weight of the lower-order terms: N3 of the pairwise MLP')
        th2 = thresholds([ref, weight], 'ov2', 0.7, mlp)
        table(th2, order[1:], '   N2 (pair couplings)')
        seq = [(t, gm([v for _, v in th3[t][96]]), ''.join(sorted({f for f, _ in th3[t][96]}))) for t in order[:4] if 96 in th3.get(t, {})]
        if len(seq) == 4:
            mono = all(x > y for (_, x, _), (_, y, _) in zip(seq, seq[1:]))
            print('  N3 at n = 96 for w = 0, 0.25, 0.5, 1: ' + ', '.join('{}{:.0f}'.format(f, x) for _, x, f in seq)
                  + '  -> ' + ('monotonic, as predicted' if mono else 'NOT monotonic'))
        print()
    search = os.path.join(a.dir, 'ksat_search.csv')
    if os.path.isfile(search):
        th = thresholds([search], 'hits', 0.5, {'gated23_long'}, scale='m')
        table(th, ['xorsat', 'ksat'], 'D  gated search over pairs and triples: Nc, samples at which half of the true triples are kept')
        for n in sorted(th.get('ksat', {})):
            if n in th.get('xorsat', {}):
                r = [k[1] / x[1] for k, x in zip(th['ksat'][n], th['xorsat'][n]) if k[0] == x[0] == '']
                if r:
                    g = gm(r)
                    print('  n = {}: Nc(K-SAT) / Nc(XORSAT) = {:.1f} ({})  -> {}'.format(
                        n, g, ', '.join('{:.1f}'.format(v) for v in r), 'as predicted (3 to 15)' if 3 <= g <= 15 else 'NOT as predicted'))
        last = collections.defaultdict(list)
        for r in csv.DictReader(open(search)):
            t = r['teacher'].partition('#')[0]
            last[(t, int(r['n']), int(r['N']))].append((int(r['hits']), int(r['m']), int(r['M'])))
        for t in ('xorsat', 'ksat'):
            for n in sorted({k[1] for k in last if k[0] == t}):
                N = max(k[2] for k in last if k[:2] == (t, n))
                print('  {} n = {} at N = {}: true triples kept {} of {}, open gates {}'.format(
                    t, n, N, [h for h, _, _ in last[(t, n, N)]], last[(t, n, N)][0][1], [M for _, _, M in last[(t, n, N)]]))

    large = os.path.join(a.dir, 'ksat_large.csv')
    if os.path.isfile(large):
        print()
        th3 = thresholds([ref, large], 'ov3', 0.7, mlp); th2 = thresholds([ref, large], 'ov2', 0.7, mlp)
        table({'ksat': th3['ksat']}, ['ksat'], 'E  larger systems, K-SAT teacher: N3 of the pairwise MLP (reference sweep and ksat_large together)')
        table({'ksat': th2['ksat']}, ['ksat'], '   N2 (pair couplings)')
        only = thresholds([large], 'ov3', 0.7, mlp)['ksat']
        if 128 in only and 256 in only and all(f == '' for n in (128, 256) for f, _ in only[n]):
            e = np.log(gm([v for _, v in only[256]]) / gm([v for _, v in only[128]])) / np.log(2)
            per = [np.log(y[1] / x[1]) / np.log(2) for x, y in zip(only[128], only[256])]
            print('  exponent of N3 between n = 128 and 256 (this sweep alone): {:.2f} ({})  -> {}'.format(
                e, ', '.join('{:.2f}'.format(v) for v in per),
                'as predicted (below 2.3)' if e < 2.3 else ('against the reading (2.6 or more)' if e >= 2.6 else 'between')))
        for n in sorted(only):
            if n in th2['ksat'] and all(f == '' for f, _ in only[n] + th2['ksat'][n]):
                print('  n = {}: N3 / N2 = {:.1f}'.format(n, gm([v for _, v in only[n]]) / gm([v for _, v in th2['ksat'][n]])))

    decoy = os.path.join(a.dir, 'ksat_decoy.csv')
    if os.path.isfile(decoy):
        print()
        th3 = thresholds([ref, decoy], 'ov3', 0.7, mlp); th2 = thresholds([ref, decoy], 'ov2', 0.7, mlp)
        table(th3, ['xorsat', 'ksatd', 'ksat'], 'F  decoy pairs: N3 of the pairwise MLP')
        table(th2, ['ksatd', 'ksat'], '   N2 (pair couplings)')
        if 96 in th3.get('ksatd', {}):
            x = gm([v for _, v in th3['ksatd'][96]]); fl = ''.join(sorted({f for f, _ in th3['ksatd'][96]}))
            verdict = ('guidance, as predicted' if (x > 168000 or '>' in fl) else
                       'removal of variance (against the prediction)' if 68000 <= x <= 153000 else 'undecided')
            print('  ksatd at n = 96: {}{:.0f}  -> {}'.format(fl, x, verdict))
    budget = os.path.join(a.dir, 'ksat_budget.csv')
    if os.path.isfile(budget):
        print()
        print('G  training budget at n = 256: overlaps with the pair couplings (ov2) and the three-spin part (ov3)')
        rows = collections.defaultdict(dict)
        for path, tag in ((os.path.join(a.dir, 'ksat_large.csv'), 'x1'), (budget, 'x4')):
            if os.path.isfile(path):
                for r in csv.DictReader(open(path)):
                    if int(r['n']) == 256:
                        rows[(int(r['N']), r['teacher'])][tag] = (float(r['ov2']), float(r['ov3']))
        for (N, t), q in sorted(rows.items()):
            if 'x4' in q:
                print('   N = {:>8d} {:8s}  steps x1: ov2 {:.3f} ov3 {:.3f}   steps x4: ov2 {:.3f} ov3 {:.3f}'.format(
                    N, t, *(q.get('x1', (float('nan'),) * 2)), *q['x4']))
        top = [q['x4'] for (N, t), q in rows.items() if N == 1024000 and 'x4' in q]
        if len(top) == 3:
            print('  ov2 > 0.97 in {} of 3; ov3 < 0.7 in {} of 3  -> {}'.format(
                sum(v[0] > 0.97 for v in top), sum(v[1] < 0.7 for v in top),
                'as predicted' if all(v[0] > 0.97 for v in top) and sum(v[1] < 0.7 for v in top) >= 2 else 'NOT as predicted'))
    b2 = os.path.join(a.dir, 'ksat_budget2.csv')
    if os.path.isfile(b2):
        print()
        print('H  training budget: N3 (N2) of the pairwise MLP on the K-SAT teacher, by the multiple of the training steps')
        studs = [('x1', 'pairwise_x4_long'), ('x4', 'pairwise_x4_long_x4'), ('x16', 'pairwise_x4_long_x16')]
        res = {}
        for tag, st in studs:
            t3 = thresholds([b2], 'ov3', 0.7, {st}).get('ksat', {}); t2 = thresholds([b2], 'ov2', 0.7, {st}).get('ksat', {})
            for n in t3:
                res[(n, tag)] = (''.join(sorted({f for f, _ in t3[n]})), gm([v for _, v in t3[n]]),
                                 ''.join(sorted({f for f, _ in t2[n]})), gm([v for _, v in t2[n]]))
        for n in sorted({k[0] for k in res}):
            cells = ['{}: {}{:.0f} ({}{:.0f})'.format(tag, *res[(n, tag)]) for tag, _ in studs if (n, tag) in res]
            line = '   n = {:>3d}   '.format(n) + ';  '.join(cells)
            for lo, hi in (('x1', 'x4'), ('x4', 'x16')):
                if (n, lo) in res and (n, hi) in res and res[(n, lo)][0] == res[(n, hi)][0] == '':
                    r = res[(n, lo)][1] / res[(n, hi)][1]
                    line += '   {}/{} = {:.2f}{}'.format(lo, hi, r, '' if r < 1.25 else ' (' + lo + ' not sufficient)')
            print(line)
    b3 = os.path.join(a.dir, 'xorsat_budget.csv')
    if os.path.isfile(b3):
        print()
        print('I  training budget: N3 of the pairwise MLP on the XORSAT teacher, by the multiple of the training steps')
        studs = [('x1', 'pairwise_x4_long'), ('x4', 'pairwise_x4_long_x4'), ('x16', 'pairwise_x4_long_x16')]
        res = {}
        for tag, st in studs:
            t3 = thresholds([b3], 'ov3', 0.7, {st}).get('xorsat', {}); t2 = t3
            for n in t3:
                res[(n, tag)] = (''.join(sorted({f for f, _ in t3[n]})), gm([v for _, v in t3[n]]),
                                 ''.join(sorted({f for f, _ in t2[n]})), gm([v for _, v in t2[n]]))
        for n in sorted({k[0] for k in res}):
            cells = ['{}: {}{:.0f} ({}{:.0f})'.format(tag, *res[(n, tag)]) for tag, _ in studs if (n, tag) in res]
            line = '   n = {:>3d}   '.format(n) + ';  '.join(cells)
            for lo, hi in (('x1', 'x4'), ('x4', 'x16')):
                if (n, lo) in res and (n, hi) in res and res[(n, lo)][0] == res[(n, hi)][0] == '':
                    r = res[(n, lo)][1] / res[(n, hi)][1]
                    line += '   {}/{} = {:.2f}{}'.format(lo, hi, r, '' if r < 1.25 else ' (' + lo + ' not sufficient)')
            print(line)
        for tag, _ in studs:
            pts = [(n, res[(n, tag)][1]) for n in sorted({k[0] for k in res}) if (n, tag) in res and res[(n, tag)][0] == '']
            if len(pts) >= 3:
                e = np.polyfit(np.log([p[0] for p in pts]), np.log([p[1] for p in pts]), 1)[0]
                print('   exponent of N3 at steps {} over n = {} ... {}: {:.2f}'.format(tag, pts[0][0], pts[-1][0], e))

if __name__ == '__main__':
    main()
