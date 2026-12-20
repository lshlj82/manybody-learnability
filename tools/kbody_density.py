#!/usr/bin/env python3
"""Does the selection threshold depend on the density of the groups? The gated search (gated_long_closed_slow,
hypergraph teacher, k = 3) at m = n/4 and m = n (sweeps density_lo, density_hi) against m = n/2 (sweep fss3).

    python tools/kbody_density.py                         # reads docs/data/kbody_{density_lo,fss3,density_hi}.csv
    python tools/kbody_density.py a.csv b.csv ...
    python tools/kbody_density.py --teacher kuramoto checkpoint/kbody/kuramoto_density_*.csv     # oscillators
    python tools/kbody_density.py --student gated_long_closed_nomlp docs/data/kbody_density_nomlp_lo.csv \
        docs/data/kbody_nomlp_low.csv docs/data/kbody_mlpctrl.csv docs/data/kbody_density_nomlp_hi.csv    # without MLP

For each density m/n and size n: the recall R (true triples kept / m), averaged over the teachers, against
x = N / [m ln(E/m)], E = C(n, 3), and the threshold x_c where R crosses 1/2 (linear in ln x between grid points, the
definition of the manuscript). Also the mean number of false triples kept. The number of groups m is read from the
file.
"""
import argparse
import collections
import csv
import os
from math import comb, log

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT = [os.path.join(ROOT, 'docs/data', f) for f in
           ('kbody_density_lo.csv', 'kbody_fss3.csv', 'kbody_density_hi.csv')]


def crossing(xs, ys, level=0.5):
    for i in range(1, len(xs)):
        if ys[i - 1] < level <= ys[i]:
            t = (level - ys[i - 1]) / (ys[i] - ys[i - 1])
            return float(np.exp(np.log(xs[i - 1]) + t * np.log(xs[i] / xs[i - 1])))
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('csv', nargs='*', default=DEFAULT)
    ap.add_argument('--teacher', default='hypergraph', help='teacher (with its realizations); kuramoto for the '
                    'oscillator sweeps of tools/kuramoto_density.sh')
    ap.add_argument('--student', default='gated_long_closed_slow',
                    help='e.g. gated_long_closed_nomlp for the sweeps density_nomlp_lo/hi and nomlp_low')
    a = ap.parse_args()
    by = collections.defaultdict(list)
    for f in a.csv:
        if not os.path.isfile(f):
            print('missing: ' + f); continue
        for r in csv.DictReader(open(f)):
            if r['student'] == a.student and r['teacher'].split('#')[0] == a.teacher:
                by[(int(r['m']) / int(r['n']), int(r['n']), int(r['m']), int(r['N']))].append(r)
    cells = sorted({k[:3] for k in by})
    print('{:>5s} {:>4s} {:>4s} {:>8s}   recall against x (teachers)'.format('m/n', 'n', 'm', 'x_c'))
    for rho, n, m in cells:
        scale = m * log(comb(n, 3) / m)
        Ns = sorted(k[3] for k in by if k[:3] == (rho, n, m))
        xs = [N / scale for N in Ns]
        rec = [np.mean([int(r['hits']) / m for r in by[(rho, n, m, N)]]) for N in Ns]
        fp = [np.mean([int(r['M']) - int(r['hits']) for r in by[(rho, n, m, N)]]) for N in Ns]
        nt = min(len(by[(rho, n, m, N)]) for N in Ns)
        xc = crossing(xs, rec)
        print('{:>5.2f} {:>4d} {:>4d} {:>8s}   '.format(rho, n, m, '{:.1f}'.format(xc) if xc else '-')
              + ' '.join('{:.0f}:{:.2f}'.format(x, y) for x, y in zip(xs, rec)) + '  ({})'.format(nt))
        print('{:>24s}   '.format('false kept') + ' '.join('{:.0f}:{:.1f}'.format(x, y) for x, y in zip(xs, fp)))


if __name__ == '__main__':
    main()
