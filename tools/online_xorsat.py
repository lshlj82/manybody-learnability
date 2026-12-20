#!/usr/bin/env python3
"""The pairwise MLP on the spin teacher (k = 3, m = n / 2 groups) in larger systems, trained online (kbody/online.py).

    python tools/online_xorsat.py --run [--jobs 12]     # the sweep: checkpoint/online_xorsat.csv (hours at n = 256)
    python tools/online_xorsat.py                       # the table from docs/data/online_xorsat.csv

A fresh batch of 128 samples at every step, each sample seen once, so that the number of samples is the training
time and no training budget has to be chosen. Two hidden layers of 4 n units (8 n as a control), AdamW at a constant
learning rate scanned at each size, three teacher realizations. The threshold N* is the number of samples after which
the overlap of the output with the three-spin part of the target stays above 0.7 (kbody.online.threshold). The teacher
is the hypergraph teacher under its other name, xorsat (kbody/teacher.py).
"""
import argparse
import collections
import csv
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
DATA = os.path.join(ROOT, 'docs/data/online_xorsat.csv')
FIELDS = ['teacher', 'n', 'k', 'm', 'lr', 'bs', 'seed', 'mult', 'wn', 'wabs', 'width', 'samples', 'seconds',
          'N1', 'N2', 'N3', 'N4', 'ov1', 'ov2', 'ov3', 'ov4']
TEACHERS = ['xorsat', 'xorsat#1', 'xorsat#2']
# (width per spin, n): learning rates
GRID = {(4, 32): [1e-4, 3e-4, 1e-3, 3e-3], (4, 64): [1e-4, 3e-4, 1e-3, 3e-3], (4, 128): [1e-4, 3e-4, 1e-3, 3e-3],
        (4, 256): [1e-4, 3e-4, 1e-3], (8, 64): [3e-4, 1e-3], (8, 128): [3e-4, 1e-3]}


def _job(a):
    sys.path.insert(0, ROOT)
    from kbody.online import run_online
    t, n, lr, wn = a
    return run_online(t, n, lr, width_per_spin=wn)


def run(out, jobs):
    from kbody.pool import run_pool
    os.makedirs(os.path.dirname(out), exist_ok=True)
    done = set()
    if os.path.isfile(out):
        done = {(r['teacher'], int(r['n']), float(r['lr']), int(r['wn'])) for r in csv.DictReader(open(out))}
    todo = [(t, n, lr, wn) for (wn, n), rates in GRID.items() for lr in rates for t in TEACHERS]
    todo = sorted((x for x in todo if x not in done), key=lambda x: -x[1])
    print('{} runs to do ({} done)'.format(len(todo), len(done)), flush=True)
    new = not os.path.isfile(out)
    with open(out, 'a', newline='') as f:
        w = csv.DictWriter(f, FIELDS)
        if new:
            w.writeheader()
        for i, r in enumerate(run_pool(_job, todo, jobs), 1):
            w.writerow({k: r.get(k, '') for k in FIELDS}); f.flush()
            print('  {}/{} done'.format(i, len(todo)), flush=True)


def table(path):
    runs = collections.defaultdict(list)
    for r in csv.DictReader(open(path)):
        runs[(int(r['wn']), int(r['n']), float(r['lr']))].append(float(r['N3']) if r['N3'] else None)
    best = {}
    for (wn, n, lr), v in sorted(runs.items()):
        gm = float(np.exp(np.mean(np.log(v)))) if all(v) else None
        print('width {} n, n = {:3d}, rate {:g}: {}'.format(wn, n, lr, '{:,.0f}'.format(gm) if gm else 'not learned'))
        if gm and (wn, n) not in best or gm and gm < best[(wn, n)][0]:
            best[(wn, n)] = (gm, lr)
    ns = sorted(n for wn, n in best if wn == 4)
    y = [best[(4, n)][0] for n in ns]
    print('\nwidth 4 n, best rate: ' + ', '.join('n = {}: {:,.0f} ({:g})'.format(n, *best[(4, n)]) for n in ns))
    print('exponent {:.2f} (between successive sizes: {})'.format(
        np.polyfit(np.log(ns), np.log(y), 1)[0], ', '.join('{:.2f}'.format(np.log2(b / a)) for a, b in zip(y, y[1:]))))
    for n in sorted(n for wn, n in best if wn == 8):
        print('width 8 n against 4 n at n = {}, best rate of each: threshold lower by a factor {:.2f}'.format(
            n, best[(4, n)][0] / best[(8, n)][0]))

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', action='store_true')
    ap.add_argument('--jobs', type=int, default=8)
    ap.add_argument('--out', default=os.path.join(ROOT, 'checkpoint/online_xorsat.csv'))
    a = ap.parse_args()
    run(a.out, a.jobs) if a.run else table(DATA)
