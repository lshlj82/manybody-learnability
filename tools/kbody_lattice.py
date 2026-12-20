#!/usr/bin/env python3
"""Lattice teachers (sweep lattice): error relative to the noise floor, per temperature, against N.

    python tools/kbody_lattice.py                                         # checkpoint/kbody/lattice.csv
    python tools/kbody_lattice.py docs/data/kbody_lattice.csv --out docs/figures/kbody_lattice_floor

The noise floor depends on the temperature: the noise (sd 0.1) is fixed, but the energy's variance grows near T_c,
so a threshold on the FVU (e.g. 0.1) means different things at T = infinity and at T_c. This tool measures each
student's test FVU in units of the floor noise^2 / (var E + noise^2), estimated from fresh samples of the teacher, and
lists the groups kept open by the gated searches.
"""

import argparse
import collections
import csv
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from kbody.lattice import T_C_BAXTER_WU                 # noqa: E402
from kbody.teacher import Teacher                       # noqa: E402

STUDENTS = ['oracle', 'gated_local_long', 'gated_long', 'gated_long_closed_slow', 'kan_x4_long', 'pairwise_x4_long',
            'triangles']
LABELS = {'oracle': 'units on the true triangles', 'gated_local_long': 'local gated search',
          'gated_long': 'gated search, all triples', 'gated_long_closed_slow': 'gated search, all triples (closed + slow)',
          'kan_x4_long': r'KAN ($4\times$, $5\times$)',
          'pairwise_x4_long': r'pairwise MLP ($4\times$, $5\times$)', 'triangles': 'triangles of the estimated graph'}
COLORS = {'oracle': '0.15', 'gated_local_long': '#5bbfbf', 'gated_long': '#0f8a8a', 'gated_long_closed_slow': '#174f6b', 'kan_x4_long': '#8a1f55',
          'pairwise_x4_long': '#4b2f8f', 'triangles': '#1baf7a'}
STYLE = {'oracle': 'D-', 'gated_local_long': 'P:', 'gated_long': 'P--', 'gated_long_closed_slow': 'v-', 'kan_x4_long': 'X-',
         'pairwise_x4_long': 'h-', 'triangles': '^-'}


def floor(teacher, n, noise=0.1, samples=8000):
    kind, _, temp = teacher.partition('@')
    from kbody.train import parse_temperature
    T = Teacher(n=n, kind=kind, noise=0.0, temperature=parse_temperature(temp))
    _, y = T.sample(samples, seed=7)
    return noise ** 2 / (y.var() + noise ** 2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('csv', nargs='?', default=os.path.join(ROOT, 'checkpoint/kbody/lattice.csv'))
    ap.add_argument('--out', default=None)
    ap.add_argument('--n', nargs='+', type=int, default=[36, 64])
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.csv)))
    by = collections.defaultdict(list)
    for r in rows:
        by[(r['teacher'], r['student'], int(r['n']), int(r['N']))].append(r)
    teachers = sorted({r['teacher'] for r in rows}, key=lambda t: ('@' in t, t))
    Ns = sorted({int(r['N']) for r in rows})
    fl = {(t, n): floor(t, n) for t in teachers for n in a.n}

    for t in teachers:
        print('== {}'.format(t))
        for n in a.n:
            print('  n = {}: noise floor {:.4f}; test FVU / floor at N = {}:'.format(n, fl[(t, n)], Ns[-1]))
            for s in STUDENTS:
                f = [float(r['test_fvu']) for r in by[(t, s, n, Ns[-1])]]
                if f:
                    kept = ' '.join('{}/{}'.format(r['hits'], r['M']) for r in by[(t, s, n, Ns[-1])])
                    print('    {:<34s} {:7.1f}   true/open groups: {}'.format(LABELS[s], np.mean(f) / fl[(t, n)],
                                                                              kept))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(a.n), len(teachers), figsize=(5.6 * len(teachers), 4.0 * len(a.n)), squeeze=False)
    for i, n in enumerate(a.n):
        for j, t in enumerate(teachers):
            ax = axes[i][j]
            for s in [s for s in STUDENTS if any(k[1] == s for k in by)]:
                ys = [np.mean([float(r['test_fvu']) for r in by[(t, s, n, N)]]) / fl[(t, n)] if by[(t, s, n, N)]
                      else np.nan for N in Ns]
                ax.plot(Ns, ys, STYLE[s], color=COLORS[s], ms=5, lw=1.3, label=LABELS[s])
            ax.axhline(1, color='0.6', lw=0.8, ls=':')
            ax.set_xscale('log'); ax.set_yscale('log')
            ax.set_xlabel('training samples N'); ax.set_ylabel('test FVU / noise floor')
            name = 'T = infinity' if '@' not in t else ('T = T_c' if t.endswith('Tc') else 'T = ' + t.split('@')[1])
            ax.set_title('Baxter-Wu, {}, n = {} (L = {})'.format(name, n, int(round(np.sqrt(n)))), fontsize=11)
            for sp in ('top', 'right'):
                ax.spines[sp].set_visible(False)
    fig.tight_layout()
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False, fontsize=9)
    out = a.out or os.path.splitext(a.csv)[0] + '_floor'
    fig.savefig(out + '.pdf', bbox_inches='tight')
    fig.savefig(out + '.png', dpi=130, bbox_inches='tight')
    print('\nfigure: {}.pdf'.format(out))


if __name__ == '__main__':
    main()
