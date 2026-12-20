"""Figure of the group-identification thresholds and the weight readout (tools/ho_thresholds.py,
tools/ho_weight_readout.py, tools/ho_weight_vs_gated.py, tools/ho_weight_screen.py).

    python tools/ho_readout_analysis.py      # -> docs/figures/ho_readout.pdf/png
"""
import collections
import csv
import math
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figstyle
figstyle.apply()
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER = '--paper' in sys.argv        # manuscript: brackets outside parentheses in the axis label, output under the names used in the manuscript
D = os.path.join(ROOT, 'docs/data')
COL = {16: '#9DB4D6', 24: '#2A63B8', 32: '#14213D'}


def load(f):
    return list(csv.DictReader(open(os.path.join(D, f))))


def mean_by(rows, key, val):
    g = collections.defaultdict(list)
    for r in rows:
        g[key(r)].append(val(r))
    return {k: float(np.mean(v)) for k, v in sorted(g.items())}


def main():
    thr = [r for r in load('ho_thresholds.csv') if r['student'] == 'gated']
    scr = load('ho_thresholds_screen.csv')
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.4))
    ax = axes[0]
    for n in (16, 24, 32):
        rr = [r for r in thr if int(r['n']) == n]
        s = mean_by([r for r in scr if int(r['n']) == n], lambda r: float(r['mult']), lambda r: float(r['screen']))
        k = mean_by(rr, lambda r: float(r['mult']), lambda r: float(r['rank']))
        c = mean_by(rr, lambda r: float(r['mult']), lambda r: int(r['hits']) / max(1, int(r['kept'])))
        # the grid is in multiples of m ln E; plot in the paper's units x = N / (m ln(E/m)), E = C(n, 3), m = n / 2
        E, m = math.comb(n, 3), n // 2
        f = math.log(E) / math.log(E / m)
        ax.plot([f * v for v in s], list(s.values()), ':', color=COL[n], marker='^', ms=4)
        ax.plot([f * v for v in k], list(k.values()), '-', color=COL[n], marker='o', ms=4)
        ax.plot([f * v for v in c], list(c.values()), '--', color=COL[n], marker='s', ms=4, label=r'$n = %d$' % n)
    ax.plot([], [], 'k:', marker='^', ms=4, label='screen (no network)')
    ax.plot([], [], 'k-', marker='o', ms=4, label='gated search: unit ranking')
    ax.plot([], [], 'k--', marker='s', ms=4, label='gated search: gates kept')
    ax.set_xscale('log', base=2)
    ax.set_xlabel(r'$x = N/[m\ln(E/m)]$' if PAPER else r'$x = N/(m\ln(E/m))$')
    ax.set_ylabel('precision (top $m$ / kept gates)')
    figstyle.title(ax, '(a) three thresholds of identification, hypergraph teacher')
    if not figstyle.PAPER:
        figstyle.legend(ax, fontsize=7, loc='center right')
    ax = axes[1]
    ro = load('ho_weight_readout.csv')
    auc = mean_by(ro, lambda r: int(r['N']), lambda r: float(r['auc']))
    pre = mean_by(ro, lambda r: int(r['N']), lambda r: float(r['precision']))
    fv = mean_by(ro, lambda r: int(r['N']), lambda r: min(float(r['test_fvu']), 1.2))
    ax.plot(list(auc), list(auc.values()), 'o-', color='#C4572B', label='MLP weights: AUC')
    ax.plot(list(pre), list(pre.values()), 's--', color='#C4572B', label='MLP weights: precision (top 12)')
    ax.plot(list(fv), list(fv.values()), 'd-', color='#8A8F98', label='MLP test FVU')
    ax.axhline(0.5, color='#C4572B', lw=0.6, ls=':')
    ax.set_xscale('log')
    ax.set_xlabel('training samples $N$')
    figstyle.title(ax, '(b) pairwise MLP, $n=24$: groups in the weights before generalization')
    if not figstyle.PAPER:
        figstyle.legend(ax, fontsize=7)
    figstyle.finish(fig)
    if figstyle.PAPER:   # the legends below the laid-out panels (after finish, which scales the text), one under each panel
        y0 = figstyle.below_labels(fig)
        for ax in axes:
            box = ax.get_position()
            h, l = ax.get_legend_handles_labels()
            fig.legend(h, l, loc='upper center', bbox_to_anchor=(box.x0 + box.width / 2, y0), ncol=2, frameon=False,
                       fontsize=8 * figstyle.scale(fig), columnspacing=1.2, handlelength=1.8)
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(ROOT, 'docs/figures/' + ('mlp_readout.' if PAPER else 'ho_readout.') + ext), dpi=200, bbox_inches='tight')


if __name__ == '__main__':
    main()
