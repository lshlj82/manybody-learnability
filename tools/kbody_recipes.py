#!/usr/bin/env python3
"""The recovery transition under three training recipes, same ten teachers and grid (sweeps fss3, lrctrl, fss3open).

    python tools/kbody_recipes.py --out docs/figures/kbody_recipes

  fss3      gates start closed, learning-rate factor 1 (n <= 64)          order parameter: recall
  lrctrl    gates start closed, learning-rate factor 0.35 (that of n=128)  order parameter: recall
  fss3open  gates start half open (the first recipe)                       order parameters: false open triples, FVU

Prints, per recipe and n, the threshold x = N / (m ln(E/m)) of the averaged recall (closed recipes), and for the
open recipe the FVU crossings (0.5 and 0.1) per teacher and the width N(0.1) / N(0.5), and where the false open
triples fall below 10% of E and below m. Figure: (a) averaged recall of the closed recipes, with n = 128 from
fss2q / budget128; (b) false open triples of the open recipe, single teachers; (c) FVU of the open recipe.
"""

import argparse
import csv
import os
from math import comb, log

import numpy as np

from kbody_fss_recall import crossing

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'docs', 'data')
NCOL = {16: '#b0dd2f', 32: '#5ec962', 48: '#1f9f88', 64: '#2a788e', 96: '#3c4f8a', 128: '#481769'}   # = figstyle.SIZE_COLORS


def load(name, student):
    return [r for r in csv.DictReader(open(os.path.join(DATA, name))) if r['student'] == student]


def table(rows, n):
    """{teacher: {N: row}} for size n"""
    out = {}
    for r in rows:
        if int(r['n']) == n:
            out.setdefault(r['teacher'] + '/' + r['seed'], {})[int(r['N'])] = r
    return out


def scale(n):
    m = n // 2
    return m * log(comb(n, 3) / m)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=None)
    ap.add_argument('--paper', action='store_true', help='manuscript: N / [m ln(E/m)] in the axis labels, '
                    'output search_recipes')
    a = ap.parse_args()
    XLAB = r'$N / [m \ln(E/m)]$' if a.paper else r'$N / (m \ln(E/m))$'
    closed = {'factor 1 (fss3)': load('kbody_fss3.csv', 'gated_long_closed_slow'),
              'factor 0.35 (lrctrl)': load('kbody_lrctrl.csv', 'gated_long_closed_lr035')}
    opened = load('kbody_fss3open.csv', 'gated_long')
    n128 = {'1x': load('kbody_fss2.csv', 'gated_long_closed_slow') + load('kbody_fss2q.csv', 'gated_long_closed_slow'),
            '4x': load('kbody_budget128.csv', 'gated_long_closed_slow_x4')}

    import matplotlib
    matplotlib.use('Agg')
    import figstyle
    figstyle.apply()
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))

    print('closed gates: threshold x_c of the averaged recall (recall 1/2)')
    for (lab, rows), style in zip(closed.items(), ('o-', 's--')):
        for n in (32, 48, 64):
            t = table(rows, n)
            if not t:
                continue
            m = n // 2
            Ns = sorted(set.intersection(*[set(v) for v in t.values()]))
            rec = np.mean([[int(v[N]['hits']) / m for N in Ns] for v in t.values()], axis=0)
            xc = crossing(Ns, rec, 0.5)
            print('  {:<22s} n = {:3d}: x_c = {:.1f}'.format(lab, n, xc / scale(n)))
            ax[0].plot(np.array(Ns) / scale(n), rec, style, color=NCOL[n], ms=4, lw=1.3,
                       label=r'$n = {}$, {}'.format(n, lab.split(' (')[0].replace('factor', 'rate factor') if figstyle.PAPER else lab))
    for lab, rows, style in (('1x', n128['1x'], 'D-'), ('4x', n128['4x'], 'D:')):
        t = table(rows, 128)
        Ns = sorted({N for v in t.values() for N in v})
        Ns = [N for N in Ns if sum(N in v for v in t.values()) >= 5]
        rec = [np.mean([int(v[N]['hits']) / 64 for v in t.values() if N in v]) for N in Ns]
        ax[0].plot(np.array(Ns) / scale(128), rec, style, color=NCOL[128], ms=4, lw=1.3,
                   label=r'$n = 128$, rate factor 0.35, ${}\times$ steps'.format(lab[0]))
    ax[0].set_xscale('log'); ax[0].set_xlim(8, 60); ax[0].set_xlabel(XLAB); ax[0].set_ylabel('recall')
    figstyle.title(ax[0], '(a) gates closed: recall, two learning rates')

    print('gates half open (first recipe)')
    for n in (32, 48, 64):
        t = table(opened, n)
        E, m, sc = comb(n, 3), n // 2, scale(n)
        Ns = sorted(set.intersection(*[set(v) for v in t.values()]))
        c5, c1, g10, gm = [], [], [], []
        for v in t.values():
            fv = np.array([float(v[N]['test_fvu']) for N in Ns])
            fp = np.array([int(v[N]['M']) - int(v[N]['hits']) for N in Ns])
            c5.append(crossing(Ns, -np.log(fv), -np.log(0.5)))
            c1.append(crossing(Ns, -np.log(fv), -np.log(0.1)))
            g10.append(next((N for N, f in zip(Ns, fp) if f < 0.1 * E), np.nan) / sc)
            gm.append(next((N for N, f in zip(Ns, fp) if f <= m), np.nan) / sc)
            ax[1].plot(np.array(Ns) / sc, fp + 1, '-', color=NCOL[n], lw=0.7, alpha=0.6)
        if not figstyle.PAPER:
            ax[1].plot([], [], '-', color=NCOL[n], label=r'$n = {}$ ($E = {}$)'.format(n, figstyle.num(E)))
        ax[1].axhline(E, color=NCOL[n], lw=0.6, ls=':')
        fv = np.exp(np.mean([[np.log(float(v[N]['test_fvu'])) for N in Ns] for v in t.values()], axis=0))
        ax[2].plot(np.array(Ns) / sc, fv, 'o-', color=NCOL[n], ms=4, lw=1.3, label=r'$n = {}$'.format(n))
        w = np.array(c1) / np.array(c5)
        print('  n = {:3d}: FVU 0.5 at x = {:.1f} +- {:.1f}, 0.1 at x = {:.1f}; width N(0.1)/N(0.5) = {:.2f} +- {:.2f}; '
              'false < 0.1 E from x = {:.1f}-{:.1f}, false <= m from x = {}'.format(
                  n, np.mean(c5) / sc, np.std(c5) / sc, np.mean(c1) / sc, w.mean(), w.std(), np.nanmin(g10),
                  np.nanmax(g10), ' '.join('{:.1f}'.format(v) for v in sorted(gm) if np.isfinite(v)) or '-'))
    ax[1].set_xscale('log'); ax[1].set_yscale('log'); ax[1].set_xlabel(XLAB)
    ax[1].set_ylabel('false triples open + 1'); figstyle.title(ax[1], r'(b) gates half open: false triples (dotted: $E$)')
    ax[2].set_xscale('log'); ax[2].set_yscale('log'); ax[2].set_xlabel(XLAB)
    ax[2].set_ylabel('test FVU (geometric mean)'); figstyle.title(ax[2], '(c) gates half open: error')
    for x, loc in zip(ax, ('upper left', 'lower left', 'lower left')):
        for sp in ('top', 'right'):
            x.spines[sp].set_visible(False)
        if figstyle.PAPER and x is not ax[2]:
            continue  # the long recipe legend goes below the figure
        figstyle.legend(x, fontsize=7.5, loc=loc)
    figstyle.finish(fig)
    if figstyle.PAPER:
        h, l = ax[0].get_legend_handles_labels()
        fig.legend(h, l, loc='upper center', bbox_to_anchor=(0.5, 0.0), ncol=4, frameon=False,
                   fontsize=8 * figstyle.scale(fig))
    out = a.out or os.path.join(ROOT, 'docs', 'figures', 'search_recipes' if a.paper else 'kbody_recipes')
    fig.savefig(out + '.pdf', bbox_inches='tight')
    fig.savefig(out + '.png', dpi=130, bbox_inches='tight')
    print('figure: {}.pdf'.format(out))


if __name__ == '__main__':
    main()
