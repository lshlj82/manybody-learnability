#!/usr/bin/env python3
"""Finite-size scaling of the learning transition (sweep fss: hypergraph teacher, k = 3, n = 16, 32, 64, N in steps
of sqrt 2, three seeds; students with units on the true groups, and the gated search over all C(n, 3) triples).

    python tools/kbody_fss.py                                  # checkpoint/kbody/fss.csv
    python tools/kbody_fss.py docs/data/kbody_fss.csv --out docs/figures/kbody_fss

Prints, for each student and n, the sample sizes where the mean test FVU crosses 0.5 and 0.1 and the width of the
transition (their ratio), and, for the gated search, the open gates per run (true groups kept, false groups kept).
Figure: (a) test FVU against N; (b) false groups still open in the gated search; (c) FVU of the gated search against
N / N_c(n), N_c = N at FVU 0.3: the transition sharpens with n.
"""

import argparse
import collections
import csv
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NCOL = {16: '#9ab8e8', 32: '#2a78d6', 64: '#123d7a'}


def cross(xs, ys, thr):
    """N where the curve first falls below thr (log-log interpolation)"""
    for i in range(1, len(xs)):
        if ys[i - 1] >= thr > ys[i]:
            t = (np.log(ys[i - 1]) - np.log(thr)) / (np.log(ys[i - 1]) - np.log(ys[i]))
            return float(np.exp(np.log(xs[i - 1]) + t * (np.log(xs[i]) - np.log(xs[i - 1]))))
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('csv', nargs='?', default=os.path.join(ROOT, 'checkpoint/kbody/fss.csv'))
    ap.add_argument('--out', default=None, help='figure path without extension (default: next to the CSV)')
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.csv)))
    by = collections.defaultdict(list)
    for r in rows:
        by[(r['student'], int(r['n']), int(r['N']))].append(r)
    Ns = sorted({int(r['N']) for r in rows})
    ns = sorted({int(r['n']) for r in rows})
    mean = {(st, n): np.array([np.mean([float(r['test_fvu']) for r in by[(st, n, N)]]) for N in Ns])
            for st in ('oracle', 'gated_long') for n in ns}

    print('N where the mean test FVU crosses 0.5 and 0.1; width = N(0.1) / N(0.5)')
    nc = {}
    for st in ('oracle', 'gated_long'):
        for n in ns:
            c5, c3, c1 = (cross(Ns, mean[(st, n)], t) for t in (0.5, 0.3, 0.1))
            nc[(st, n)] = c3
            print('  {:<11s} n={:<3d} N(0.5) {:>7s}  N(0.1) {:>7s}  width {}'.format(
                st, n, '{:.0f}'.format(c5) if c5 else '<{}'.format(Ns[0]), '{:.0f}'.format(c1) if c1 else '-',
                '{:.2f}'.format(c1 / c5) if c5 and c1 else '-'))
    print('\ngated search: false groups still open (per seed) and test FVU')
    for n in ns:
        print('  n = {}'.format(n))
        for N in Ns:
            rs = by[('gated_long', n, N)]
            fp = [int(r['M']) - int(r['hits']) for r in rs]
            true = [int(r['hits']) for r in rs]
            print('    N={:>6d}  FVU {}  true kept {}  false kept {}'.format(
                N, ' '.join('{:.3f}'.format(float(r['test_fvu'])) for r in rs), true, fp))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    for n in ns:
        ax[0].plot(Ns, mean[('oracle', n)], 'D--', color=NCOL.get(n), ms=4, lw=1.1, label='true groups, n = {}'.format(n))
        ax[0].plot(Ns, mean[('gated_long', n)], 'P-', color=NCOL.get(n), ms=5, lw=1.4, label='gated search, n = {}'.format(n))
        fp = [np.mean([int(r['M']) - int(r['hits']) for r in by[('gated_long', n, N)]]) for N in Ns]
        ax[1].plot(Ns, np.array(fp) + 1, 'P-', color=NCOL.get(n), ms=5, lw=1.4, label='n = {} ({} candidates)'.format(
            n, n * (n - 1) * (n - 2) // 6))
        if n > 16 and nc[('gated_long', n)]:
            ax[2].plot(np.array(Ns) / nc[('gated_long', n)], mean[('gated_long', n)], 'P-', color=NCOL.get(n), ms=5,
                       lw=1.4, label='n = {} (N_c = {:.0f})'.format(n, nc[('gated_long', n)]))
    for x in ax:
        x.set_xscale('log'); x.set_yscale('log')
        for sp in ('top', 'right'):
            x.spines[sp].set_visible(False)
    ax[0].axhline(0.01 / 1.01, color='0.6', lw=0.8, ls=':')
    ax[0].set_xlabel('training samples N'); ax[0].set_ylabel('test FVU'); ax[0].set_title('(a) error', fontsize=11)
    ax[0].legend(fontsize=8, frameon=False, ncol=2, loc='upper center', bbox_to_anchor=(0.5, -0.17))
    ax[1].set_xlabel('training samples N'); ax[1].set_ylabel('false groups kept + 1 (mean over seeds)')
    ax[1].set_title('(b) gated search: false groups kept', fontsize=11); ax[1].legend(fontsize=8, frameon=False)
    ax[2].set_xlabel('N / N_c(n),  N_c: FVU = 0.3'); ax[2].set_ylabel('test FVU')
    ax[2].set_title('(c) gated search: the transition sharpens with n', fontsize=11)
    ax[2].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    out = a.out or os.path.splitext(a.csv)[0]
    fig.savefig(out + '.pdf', bbox_inches='tight')
    fig.savefig(out + '.png', dpi=130, bbox_inches='tight')
    print('\nfigure: {}.pdf'.format(out))


if __name__ == '__main__':
    main()
