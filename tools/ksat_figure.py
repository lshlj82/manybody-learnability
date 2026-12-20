#!/usr/bin/env python3
"""Figure of the K-SAT against XORSAT sweep (docs/ksat_plan.md): docs/figures/ksat.{pdf,png}.

    PAPER_FIGS=1 python tools/ksat_figure.py [docs/data/ksat.csv]

(a) samples at which the overlap of a student with the three-spin part of the teacher (or with the pair couplings
of the K-SAT teacher) first exceeds 0.7, against the number of spins; (b) for the pairwise MLP on the K-SAT teacher,
the ratio of the samples needed for the three-spin part and for the pair couplings.
"""
import collections
import csv
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figstyle                                           # noqa: E402
from ksat_analysis import LEVEL, crossing                 # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
C = {'oracle': '#14213D', 'pairwise_x4_long': '#C4572B'}
MK = {'oracle': 'D', 'pairwise_x4_long': 'o'}


def load(path):
    ov = collections.defaultdict(lambda: collections.defaultdict(dict))
    for r in csv.DictReader(open(path)):
        t, _, real = r['teacher'].partition('#')
        for d in (2, 3):
            if r.get('ov%d' % d):
                ov[(t, r['student'], d)][(int(r['n']), real or '0')][int(r['N'])] = float(r['ov%d' % d])
    out = {}
    for key, runs in ov.items():
        per = collections.defaultdict(list)
        for (n, _), q in sorted(runs.items()):
            Ns = sorted(q)
            per[n].append(crossing(Ns, [q[N] for N in Ns]))
        out[key] = per
    return out


def main():
    figstyle.apply()
    X = load(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, 'docs/data/ksat.csv'))
    fig, ax = plt.subplots(1, 2, figsize=(5.4, 2.5), gridspec_kw={'width_ratios': [1.45, 1]})
    a = ax[0]
    series = (('xorsat', 'pairwise_x4_long', 3, '-', True), ('ksat', 'pairwise_x4_long', 3, '--', False),
              ('ksat', 'pairwise_x4_long', 2, ':', False), ('xorsat', 'oracle', 3, '-', True), ('ksat', 'oracle', 3, '--', False))
    for t, s, d, ls, fill in series:
        pts = []
        for n, per in sorted(X[(t, s, d)].items()):
            if all(f == '' for f, _ in per):
                x = np.array([v for _, v in per])
                pts.append((n, np.exp(np.log(x).mean()), x.min(), x.max()))
        p = np.array(pts)
        a.errorbar(p[:, 0], p[:, 1], yerr=[p[:, 1] - p[:, 2], p[:, 3] - p[:, 1]], fmt=('^' if d == 2 else MK[s]) + ls,
                   color=C[s], ms=4, lw=1.1, elinewidth=0.8, capsize=1.5, mfc=C[s] if fill else 'white')
    for x0, x1, y0, sl, lab in ((40, 120, 5e4, 3, r'$\propto n^{3}$'), (40, 120, 1.25e3, 2, r'$\propto n^{2}$'),
                                (40, 120, 420, 1, r'$\propto n$')):
        a.plot([x0, x1], [y0, y0 * (x1 / x0) ** sl], '-', color='0.6', lw=0.7, zorder=0)
        a.text(x1 * 1.04, y0 * (x1 / x0) ** sl, lab, fontsize=7, color='0.35', va='center')
    ns = [16, 32, 48, 64, 96, 128]
    a.set_xscale('log', base=2); a.set_yscale('log')
    a.set_xticks(ns); a.set_xticklabels([str(n) for n in ns]); a.xaxis.set_minor_formatter(NullFormatter())
    a.set_xlim(13, 190); a.set_ylim(200, 2.2e6)
    a.set_xlabel('spins $n$'); a.set_ylabel('samples needed')
    a.text(0.0, 1.03, '(a)', transform=a.transAxes, ha='left', va='bottom', fontsize=10)
    b = ax[1]
    k3, k2 = X[('ksat', 'pairwise_x4_long', 3)], X[('ksat', 'pairwise_x4_long', 2)]
    pts = []
    for n in sorted(k3):
        if all(f == '' for f, _ in k3[n]) and all(f == '' for f, _ in k2[n]):
            r = np.array([u[1] / v[1] for u, v in zip(k3[n], k2[n])])
            pts.append((n, np.exp(np.log(r).mean()), r.min(), r.max()))
    p = np.array(pts)
    b.errorbar(p[:, 0], p[:, 1], yerr=[p[:, 1] - p[:, 2], p[:, 3] - p[:, 1]], fmt='o--', color=C['pairwise_x4_long'],
               ms=4, lw=1.1, elinewidth=0.8, capsize=1.5, mfc='white')
    b.set_xscale('log', base=2)
    b.set_xticks(ns[1:]); b.set_xticklabels([str(n) for n in ns[1:]]); b.xaxis.set_minor_formatter(NullFormatter())
    b.set_xlim(26, 160); b.set_ylim(0, 10)
    b.set_xlabel('spins $n$'); b.set_ylabel('three-spin part / pair couplings')
    b.text(0.0, 1.03, '(b)', transform=b.transAxes, ha='left', va='bottom', fontsize=10)
    figstyle.finish(fig, textwidth=5.4, w_pad=1.0)
    h = [Line2D([], [], color=C['pairwise_x4_long'], marker='o', ms=4, lw=1.1, label='pairwise MLP'),
         Line2D([], [], color=C['oracle'], marker='D', ms=4, lw=1.1, label='units on the true groups'),
         Line2D([], [], color='0.25', marker='s', ms=4, lw=1.1, label='XORSAT, three-spin part'),
         Line2D([], [], color='0.25', marker='s', mfc='white', ms=4, lw=1.1, ls='--', label='K-SAT, three-spin part'),
         Line2D([], [], color=C['pairwise_x4_long'], marker='^', mfc='white', ms=4, lw=1.1, ls=':', label='K-SAT, pair couplings')]
    fig.legend(handles=h, loc='upper center', bbox_to_anchor=(0.5, 0.03), ncol=3, frameon=False, fontsize=8,
               columnspacing=1.2, handlelength=2.2)
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(ROOT, 'docs/figures', 'ksat.' + ext), dpi=300, bbox_inches='tight', pad_inches=0.02)
    print('wrote docs/figures/ksat.pdf')


if __name__ == '__main__':
    main()
