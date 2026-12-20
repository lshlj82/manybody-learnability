#!/usr/bin/env python3
"""Temperature scan of the Baxter-Wu teachers at one size: error relative to the noise floor against T / T_c.

    python tools/kbody_tscan.py docs/data/kbody_tscan.csv docs/data/kbody_lattice3.csv --n 81 --out docs/figures/kbody_tscan

Reads one or more sweep CSVs (tscan, and lattice3 for T_c and T = infinity), keeps the Baxter-Wu runs at size n,
and plots, at the largest N and at a smaller one: (a) test FVU / noise floor against T / T_c (T = infinity at the
right edge), (b) the groups kept open by the searches (true and false). The floor sigma^2 / (var E + sigma^2) is
estimated from fresh Monte Carlo samples of each teacher.
"""

import argparse
import collections
import csv
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'tools'))

from kbody.lattice import T_C_BAXTER_WU                 # noqa: E402
from kbody.train import parse_temperature               # noqa: E402
from kbody_lattice import COLORS, LABELS, STYLE, floor  # noqa: E402

STUDENTS = ['oracle', 'gated_local_long', 'gated_long_closed_slow', 'pairwise_x4_long', 'kan_x4_long', 'triangles']
X_INF = 3.0                                              # where T = infinity is drawn (T / T_c axis)


def ratio(teacher):
    t = parse_temperature(teacher.partition('@')[2])
    return X_INF if t is None else t / T_C_BAXTER_WU


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('csv', nargs='+')
    ap.add_argument('--n', type=int, default=81)
    ap.add_argument('--N', nargs='+', type=int, default=[8000, 64000], help='sample sizes to show')
    ap.add_argument('--out', default=None)
    ap.add_argument('--paper', action='store_true', help='manuscript (baxter_wu): symbols and lines twice as large, '
                    'since the figure is shrunk to less than half its size in print')
    a = ap.parse_args()
    by = collections.defaultdict(list)
    for path in a.csv:
        for r in csv.DictReader(open(path)):
            if r['teacher'].startswith('baxterwu') and int(r['n']) == a.n:
                by[(r['teacher'], r['student'], int(r['N']))].append(r)
    teachers = sorted({k[0] for k in by}, key=ratio)
    students = [s for s in STUDENTS if any(k[1] == s for k in by)]
    fl = {t: floor(t, a.n) for t in teachers}

    for N in a.N:
        print('== N = {}: test FVU / noise floor (n = {})'.format(N, a.n))
        print('{:<36s}'.format('student \\ T/T_c') + ''.join('{:>9s}'.format(
            'inf' if ratio(t) == X_INF else '{:.2f}'.format(ratio(t))) for t in teachers))
        for s in students:
            cells = []
            for t in teachers:
                f = [float(r['test_fvu']) for r in by[(t, s, N)]]
                cells.append('{:>9.1f}'.format(np.mean(f) / fl[t]) if f else '{:>9s}'.format('-'))
            print('{:<36s}'.format(LABELS[s]) + ''.join(cells))
        for s in ('gated_local_long', 'gated_long_closed_slow'):
            if s in students:
                print('  {}: true / open groups: '.format(LABELS[s]) + '  '.join(
                    '{}: {}'.format('inf' if ratio(t) == X_INF else '{:.2f}'.format(ratio(t)),
                                    ','.join('{}/{}'.format(r['hits'], r['M']) for r in by[(t, s, N)]))
                    for t in teachers))
    print('noise floor: ' + '  '.join('{}: {:.4f}'.format('inf' if ratio(t) == X_INF else '{:.2f}'.format(ratio(t)),
                                                          fl[t]) for t in teachers))

    import matplotlib
    matplotlib.use('Agg')
    import figstyle
    figstyle.apply()
    import matplotlib.pyplot as plt
    big = 2.0 if a.paper else 1.0
    fig, ax = plt.subplots(1, len(a.N) + 1, figsize=(5.2 * (len(a.N) + 1), 4.2))
    xs = [ratio(t) for t in teachers]
    for i, N in enumerate(a.N):
        for s in students:
            ys = [np.mean([float(r['test_fvu']) for r in by[(t, s, N)]]) / fl[t] if by[(t, s, N)] else np.nan
                  for t in teachers]
            ax[i].plot(xs, ys, STYLE[s], color=COLORS[s], ms=5 * big, lw=1.3 * big ** 0.5, label=LABELS[s])
        ax[i].set_yscale('log'); ax[i].axhline(1, color='0.6', lw=0.8, ls=':')
        ax[i].set_ylabel('test FVU / noise floor'); figstyle.title(ax[i], '({}) error, N = {:,}'.format('abc'[i], N))
    for s, mk in (('gated_local_long', 'P'), ('gated_long_closed_slow', 'v')):
        if s not in students:
            continue
        N = a.N[-1]
        fp = [np.mean([int(r['M']) - int(r['hits']) for r in by[(t, s, N)]]) + 1 if by[(t, s, N)] else np.nan
              for t in teachers]
        ax[-1].plot(xs, fp, mk + '-', color=COLORS[s], ms=6 * big, lw=1.3 * big ** 0.5, label=LABELS[s])
    ax[-1].set_yscale('log'); ax[-1].set_ylabel('false groups kept + 1')
    figstyle.title(ax[-1], '({}) searches: false groups kept, N = {:,}'.format('abc'[len(a.N)], a.N[-1]))
    for x in ax:
        x.axvline(1.0, color='0.7', lw=0.8, ls='--')
        x.set_xticks([1, 1.5, 2, X_INF]); x.set_xticklabels(['1', '1.5', '2', r'$\infty$'])
        x.set_xlabel(r'$T / T_c$')
        for sp in ('top', 'right'):
            x.spines[sp].set_visible(False)
    figstyle.suptitle(fig, 'Baxter-Wu, n = {} (L = {}): learnability against temperature'.format(a.n, int(round(np.sqrt(a.n)))),
                 fontsize=11)
    figstyle.finish(fig)
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False, fontsize=8 * figstyle.scale(fig) if figstyle.PAPER else 9)
    out = a.out or os.path.splitext(a.csv[0])[0]
    fig.savefig(out + '.pdf', bbox_inches='tight')
    fig.savefig(out + '.png', dpi=130, bbox_inches='tight')
    print('figure: {}.pdf'.format(out))


if __name__ == '__main__':
    main()
