"""Three-panel effective-dimension figure (docs/figures/ho_dim_paper; the version in the manuscript is images_all): the pixel sweep (a, b) and the
whitened sweep (c). Run after tools/ho_dim_analysis.py and tools/ho_dim_white_analysis.py.

    python tools/ho_dim_paper_figure.py
"""
import collections
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figstyle
figstyle.apply()
import matplotlib.pyplot as plt
import matplotlib.ticker

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'tools'))
from ho_dim_white_analysis import n_star                             # noqa: E402


def load(name, whitened):
    rows = [json.loads(l) for l in open(os.path.join(ROOT, 'docs/data', name))]
    D = collections.defaultdict(dict)
    for r in rows:
        if not whitened or r['whiten'] == r['d']:
            D[(r['d'], r['seed'])][r['N']] = r['test_fvu']
    return D


def panel(ax, D, ds, ref):
    for thr, mk in ((0.2, 'o'), (0.3, 's'), (0.5, '^')):
        ns = []
        for d in ds:
            v = [n_star(D[(d, s)], thr) for s in (1, 2) if (d, s) in D]
            ns.append(np.exp(np.nanmean(np.log(v))) if not np.all(np.isnan(v)) else np.nan)
        ns = np.array(ns)
        ok = ~np.isnan(ns)
        a, b = np.polyfit(np.log(np.array(ds)[ok]), np.log(ns[ok]), 1)
        ax.plot(np.array(ds)[ok], ns[ok], mk, color='#2A63B8', label='FVU %.1f: $d^{%.2f}$' % (thr, a))
        xx = np.array([ds[0] * 0.8, ds[-1] * 1.25])
        ax.plot(xx, np.exp(b) * xx ** a, '-', color='#2A63B8', lw=0.7)
    xx = np.array([ds[0], ds[-1]])
    ax.plot(xx, ref * (xx / ds[0]) ** 2, '--', color='#C4572B', lw=1)  # d^{k-1}: named in the caption
    ax.axhline(45000, color='#8A8F98', ls=':', lw=1)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xticks(ds)
    ax.set_xticklabels([str(x) for x in ds])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel('$d$')
    ax.set_ylabel('$N^*$')
    ax.set_ylim(top=ax.get_ylim()[1] * 6.0)  # room for the legend above the fit lines
    figstyle.legend(ax, fontsize=7, loc='upper left')


def main():
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2) if figstyle.PAPER else (15, 4))
    D = load('ho_dim.jsonl', False)
    ds = sorted({d for d, s in D})
    cmap = plt.get_cmap('viridis')
    for i, d in enumerate(ds):
        Ns = sorted(D[(d, 1)])
        f = [np.mean([D[(d, s)][N] for s in (1, 2)]) for N in Ns]
        axes[0].plot(Ns, f, 'o-', color=figstyle.seq(i / (len(ds) - 1)), label=r'$d = %d$' % d, ms=4)
    axes[0].set_xscale('log')
    axes[0].set_yscale('log')
    axes[0].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axes[0].set_xticks([2000, 5000, 10000, 20000, 50000])
    axes[0].set_xticklabels(['2', '5', '10', '20', '50'])
    axes[0].set_xlabel(r'training images $N$ ($10^3$)')
    axes[0].set_ylabel('test FVU')
    figstyle.title(axes[0], '(a) target among the top $d$ components (pixels)')
    if not figstyle.PAPER:
        figstyle.legend(axes[0], fontsize=6, ncol=2)
    panel(axes[1], D, [8, 12, 16, 24, 32], 3000)
    figstyle.title(axes[1], '(b) pixels: $N^*$ against $d$')
    panel(axes[2], load('ho_dim_white.jsonl', True), [8, 16, 32, 64], 1347)
    figstyle.title(axes[2], '(c) $d$ whitened components: $N^*$ against $d$')
    figstyle.finish(fig)
    if figstyle.PAPER:   # legend of (a) below the figure, as in the other figures of the paper
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc='upper center', bbox_to_anchor=(0.5, 0.0), ncol=8, frameon=False,
                   fontsize=8 * figstyle.scale(fig), columnspacing=1.2, handlelength=1.5)
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(ROOT, 'docs/figures/ho_dim_paper.' + ext), dpi=200, bbox_inches='tight')


if __name__ == '__main__':
    main()
