#!/usr/bin/env python3
"""The search one layer up: true triples found against the sample size, by how the first layer starts.

    python tools/kbody_hidden_figure.py            # docs/figures/kbody_hidden.{pdf,png}

Reads docs/data/kbody_hidden.csv (random first layer and the input-level search), kbody_hidden_id.csv (first layer
started at the identity plus eps times the random initialization) and, when present, kbody_hidden_ica.csv (first layer
from an unsupervised ICA of the training inputs). One panel per n: the share of the m true triples that are the dominant
spin triple of an open unit, against x = N / (m ln(E/m)); an open marker where more false units than true ones are
open (the gates open without selecting). Several seeds are averaged.
"""
import csv
import math
import os
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER = '--paper' in sys.argv        # manuscript: brackets outside parentheses in the axis label, output under the names used in the manuscript
sys.path.insert(0, os.path.join(ROOT, 'tools'))
D = os.path.join(ROOT, 'docs', 'data')
# student -> (label, color, line style, marker)
SERIES = [('gated_long_closed_slow', 'on the inputs', '#14213D', '-', 'o'),
          ('gated_hidden_ica_long_closed_slow', 'one layer up: first layer from ICA of the inputs', '#2E9C83', '-', 'D'),
          ('gated_hidden_id0_long_closed_slow', r'one layer up: $W=I$ at the start', '#E08A00', '-', 's'),
          ('gated_hidden_id05_long_closed_slow', r'$W=I+0.5\,R$', '#E08A00', '--', '^'),
          ('gated_hidden_id1_long_closed_slow', r'$W=I+R$', '#C8465E', ':', 'v'),
          ('gated_hidden_long_closed_slow', r'$W=R$ (random)', '#7A7A7A', '-', 'x')]


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import figstyle
    figstyle.apply()
    rows = []
    for f in ('kbody_hidden.csv', 'kbody_hidden_id.csv', 'kbody_hidden_ica.csv'):
        if os.path.isfile(os.path.join(D, f)):
            rows += list(csv.DictReader(open(os.path.join(D, f))))
    ns = sorted({int(r['n']) for r in rows})
    fig, axes = plt.subplots(1, len(ns), figsize=(12, 3.4), sharey=True)
    for j, n in enumerate(ns):
        ax = axes[j]
        for st, lab, col, ls, mk in SERIES:
            g = defaultdict(list)
            for r in rows:
                if r['student'] == st and int(r['n']) == n:
                    m, N = int(r['m']), int(r['N'])
                    x = N / (m * math.log(math.comb(n, int(r['k'])) / m))
                    g[round(x, 2)].append((int(r['hits']) / m, int(r['M']) - int(r['hits']), int(r['hits'])))
            if not g:
                continue
            xs = sorted(g)
            y = [np.mean([v[0] for v in g[x]]) for x in xs]
            ax.plot(xs, y, ls, color=col, marker=mk, ms=4.5, lw=1.4, label=lab)
            bad = [(x, yy) for x, yy in zip(xs, y) if np.mean([v[1] for v in g[x]]) > max(np.mean([v[2] for v in g[x]]), 0.5)]
            if bad:                                  # more false units than true ones open
                ax.plot([b[0] for b in bad], [b[1] for b in bad], 'o', ms=10, mfc='none', mec=col, mew=1.2)
        ax.set_xscale('log', base=2)
        ax.set_xticks([4, 8, 16, 32]); ax.set_xticklabels(['4', '8', '16', '32'])
        ax.set_ylim(-0.05, 1.08)
        ax.set_xlabel(r'$x = N/[m\ln(E/m)]$' if PAPER else r'$x = N/(m\ln(E/m))$')
        ax.text(0.05, 0.86, '$n = %d$' % n, transform=ax.transAxes)
        figstyle.title(ax, '({})'.format('abc'[j]))
        if j == 0:
            ax.set_ylabel('true triples found (share of $m$)')
    figstyle.finish(fig)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False,
               fontsize=8 * figstyle.scale(fig), columnspacing=1.4, handlelength=2.2)
    out = os.path.join(ROOT, 'docs', 'figures', 'search_hidden' if PAPER else 'kbody_hidden')
    fig.savefig(out + '.pdf', bbox_inches='tight')
    fig.savefig(out + '.png', dpi=150, bbox_inches='tight')
    print('wrote', out + '.pdf')


if __name__ == '__main__':
    main()
