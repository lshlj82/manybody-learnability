#!/usr/bin/env python3
"""The gated search step by step, on recorded runs (docs/data/kbody_absorb): what happens inside the network during
training, at three training-set sizes across the selection threshold.

    python tools/kbody_learning_steps.py --out docs/figures/kbody_learning_steps

Top row: open gates against the training step, false ones (overlap classes 0-2 with the true triples) and true ones.
Bottom row: the MLP's absorbed share of the true three-spin terms on the training samples (solid) and on held-out
samples (dotted), and the share the units carry (dashed). Columns: N below, near and above the threshold of the
hypergraph teacher at n = 64 (first recipe, gates starting half open).
"""
import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'tools'))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dir', default=os.path.join(ROOT, 'docs', 'data', 'kbody_absorb'))
    ap.add_argument('--n', type=int, default=64)
    ap.add_argument('--N', nargs='+', type=int, default=[2797, 3956, 5595])
    ap.add_argument('--teacher', default='hypergraph')
    ap.add_argument('--out', default=os.path.join(ROOT, 'docs', 'figures', 'kbody_learning_steps'))
    a = ap.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import figstyle
    figstyle.apply()
    fig, ax = plt.subplots(2, len(a.N), figsize=(12, 5.2), sharex=True)
    for j, N in enumerate(a.N):
        z = np.load(os.path.join(a.dir, '{}_gated_long_n{}_N{}_s0.npz'.format(a.teacher, a.n, N)))
        tr, ab, cs = z['traj'], z['absorb'], z['class_size']
        step = tr[:, 0]
        t, f = tr[:, 4], tr[:, 1:4].sum(1)
        t_open = max(tr[:, 4].max(), 1)
        ax[0][j].plot(step, f / cs[:3].sum(), '-', color='#C8465E', lw=1.3, label='false gates (share of $E-m$)')
        ax[0][j].plot(step, t / cs[3], '-', color='#14213D', lw=1.6, label='true gates (share of $m$)')
        ax[0][j].set_ylim(-0.03, 1.08)
        ax[1][j].plot(ab[:, 0], np.clip(ab[:, 1], -0.1, 1.2), '-', color='#7A7A7A', lw=1.4, label='MLP, training samples')
        ax[1][j].plot(ab[:, 0], np.clip(ab[:, 2], -0.1, 1.2), ':', color='#7A7A7A', lw=1.4, label='MLP, held-out samples')
        ax[1][j].plot(ab[:, 0], np.clip(ab[:, 3], -0.1, 1.2), '--', color='#E08A00', lw=1.4, label='units')
        ax[1][j].set_ylim(-0.08, 1.15)
        ax[1][j].set_xlabel('training step')
        ax[0][j].set_xscale('log')
        x = N / (a.n // 2 * np.log(__import__('math').comb(a.n, 3) / (a.n // 2)))
        figstyle.title(ax[0][j], '({}) $N={:,}$ ($x={:.0f}$): {}'.format('abc'[j], N, x,
                       'the true gates close' if t[-1] < cs[3] // 2 else 'the true gates stay open'))
        figstyle.title(ax[1][j], '({})'.format('def'[j]))
        if j == 0:
            ax[0][j].set_ylabel('gates open')
            ax[1][j].set_ylabel('share of the three-spin terms')
    figstyle.finish(fig)
    h0, l0 = ax[0][0].get_legend_handles_labels()
    h1, l1 = ax[1][0].get_legend_handles_labels()
    fig.legend(h0 + h1, l0 + l1, loc='upper center', bbox_to_anchor=(0.5, 0.0), ncol=5, frameon=False,
               fontsize=8 * figstyle.scale(fig), columnspacing=1.2, handlelength=1.8)
    fig.savefig(a.out + '.pdf', bbox_inches='tight')
    fig.savefig(a.out + '.png', dpi=150, bbox_inches='tight')
    print('wrote', a.out + '.pdf')


if __name__ == '__main__':
    main()
