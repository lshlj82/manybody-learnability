#!/usr/bin/env python3
"""The gates of the oscillator search in time (tools/kuramoto_sweep_gates.sh, KBODY_SAVE_OPEN): the race model of
the spins run in reverse, with the gates opening instead of closing.

    python tools/kuramoto_gates.py --out docs/figures/kuramoto_gates

Reads docs/data/kuramoto_gates/<teacher>_<student>_n64_D<D>_N<N>_s<seed>.npz: 'traj' (step, open gates per overlap
class 0-3 with the true triangles, every 200 steps), 'absorb' (step, the MLP's absorption of the triadic terms on the
training and on the validation snapshots, the true units' share), 'class_size'. Per run: the step at which half and
all of the true gates are open, the false gates ever open, the absorption at the end. Per configuration (teacher, D,
with or without MLP): the opening speed 1/t_half against the penalty lambda = 2 ln E / N_train, a straight line
1/t = c (lambda_c - lambda) in the race model (d alpha / d tau = A (lambda* - lambda), nothing competing), whose zero
lambda_c is the threshold; N_c = 2 ln E / (0.8 lambda_c) is compared with the bracket of the sweep.
Figure: (a) fraction of true gates open against the step, triadic-only teacher, D = infinity, with and without MLP;
(b) 1/t_half against lambda with the fits; (c) the ordered simplicial teacher with MLP: true gates and the MLP's
absorption (training, validation) against the step.
"""

import argparse
import glob
import os
import re
import sys
from collections import defaultdict
from math import comb, log

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'tools'))

TEACH = {'kuramoto': 'triadic only', 'kuramoto_pairs': 'simplicial'}
DLAB = {'inf': r'$D\to\infty$', '0.5': r'$D=0.5$'}


def load(d):
    runs = []
    for f in sorted(glob.glob(os.path.join(d, '*.npz'))):
        mt = re.match(r'(.+?)_(gated\w*?)_n(\d+)_D([\w.]+)_N(\d+)_s(\d+)\.npz', os.path.basename(f))
        if not mt:
            continue
        z = np.load(f)
        tr, ab, cs = z['traj'], z['absorb'], z['class_size']
        m = int(cs[3])
        t3 = tr[:, 4]

        def first(k):
            i = np.nonzero(t3 >= k)[0]
            return int(tr[i[0], 0]) if len(i) else np.inf
        runs.append(dict(teacher=mt.group(1), mlp=not mt.group(2).endswith('nomlp'), n=int(mt.group(3)), D=mt.group(4),
                         N=int(mt.group(5)), seed=int(mt.group(6)), m=m, traj=tr, absorb=ab, t_half=first(-(-m // 2)),
                         t_all=first(m), end=int(t3[-1]), false_max=int(tr[:, 1:4].sum(1).max()),
                         a_tr=float(ab[-1, 1]), a_v=float(ab[-1, 2]), wz=float(ab[-1, 3])))
    return runs


def lam(n, N):
    return 2 * log(comb(n, 3)) / (0.8 * N)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dir', default=os.path.join(ROOT, 'docs', 'data', 'kuramoto_gates'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'docs', 'figures', 'kuramoto_gates'))
    a = ap.parse_args()
    runs = load(a.dir)
    key = lambda r: (r['teacher'], r['D'], r['mlp'])
    by = defaultdict(list)
    for r in runs:
        by[key(r)].append(r)
    fits = {}
    for k in sorted(by, key=lambda k: (k[0], k[1] != 'inf', not k[2])):
        rs = sorted(by[k], key=lambda r: (r['N'], r['seed']))
        n = rs[0]['n']
        print('\n=== {} teacher, {}, {} ==='.format(TEACH[k[0]], DLAB[k[1]], 'with MLP' if k[2] else 'no MLP'))
        for r in rs:
            print('  N={:5d} s{}  lambda={:.4f}  half open at {:>6}  all at {:>6}  end {:2d}/{}  false max {:3d}  '
                  'absorb tr {:+.2f} val {:+.2f}  unit share {:.2f}'.format(
                      r['N'], r['seed'], lam(n, r['N']), r['t_half'], r['t_all'], r['end'], r['m'], r['false_max'],
                      r['a_tr'], r['a_v'], r['wz']))
        pts = [(lam(n, r['N']), 1.0 / r['t_half']) for r in rs if np.isfinite(r['t_half']) and r['t_half'] > 200]
        if len({round(x, 6) for x, _ in pts}) >= 2:   # 1/t = c (lambda_c - lambda); the 200-step resolution left out
            x, y = np.array(pts).T
            c, b = np.polyfit(x, y, 1)
            lc = -b / c
            Nc = 2 * log(comb(n, 3)) / (0.8 * lc)
            fits[k] = (c, lc, Nc)
            print('  fit 1/t_half = c (lambda_c - lambda): c = {:.3f}, lambda_c = {:.4f} -> N_c = {:.0f}'.format(-c, lc, Nc))
        none = [r['N'] for r in rs if r['end'] < r['m'] // 2]
        some = [r['N'] for r in rs if r['end'] >= r['m'] // 2]
        print('  sweep: fewer than half the true gates at the end for N <= {}, at least half from N = {}'.format(
            max(none) if none else '-', min(some) if some else '-'))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import figstyle
    figstyle.apply()
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
    Ns = sorted({r['N'] for r in runs})
    cmap = plt.get_cmap('viridis')
    col = {N: figstyle.seq(i / max(1, len(Ns) - 1)) for i, N in enumerate(Ns)}
    # (a) true gates against the step, triadic only, D = inf
    for r in sorted(runs, key=lambda r: r['N']):
        if r['teacher'] == 'kuramoto' and r['D'] == 'inf' and r['seed'] == 0:
            ax[0].plot(r['traj'][:, 0], r['traj'][:, 4] / r['m'], '-' if r['mlp'] else '--', color=col[r['N']], lw=1.1,
                       label='$N={}$'.format(figstyle.num(r['N'])) if r['mlp'] else None)
    ax[0].set_xscale('log'); ax[0].set_xlabel('training step'); ax[0].set_ylabel('true gates open')
    ax[0].set_ylim(-0.03, 1.05)
    figstyle.title(ax[0], '(a) triadic only, $D\\to\\infty$ (solid: MLP; dashed: none)')
    # (b) opening speed against the penalty
    mk = {('kuramoto', 'inf'): 'o', ('kuramoto', '0.5'): 's', ('kuramoto_pairs', 'inf'): 'D', ('kuramoto_pairs', '0.5'): '^'}
    cl = {'inf': '#9DB4D6', '0.5': '#14213D'}
    for k, rs in by.items():
        n = rs[0]['n']
        x = [lam(n, r['N']) for r in rs if np.isfinite(r['t_half'])]
        y = [1.0 / r['t_half'] for r in rs if np.isfinite(r['t_half'])]
        ax[1].plot(x, y, mk[k[:2]], color=cl[k[1]], mfc=cl[k[1]] if k[2] else 'white', ms=4.5, lw=0,
                   label='{}, {}'.format(TEACH[k[0]], DLAB[k[1]]) if k[2] else None)
        if k in fits:
            c, lc, _ = fits[k]
            xx = np.linspace(0, lc, 50)
            ax[1].plot(xx, -c * (lc - xx), '-' if k[2] else '--', color=cl[k[1]], lw=0.9)
    ax[1].set_xlabel(r'$\lambda = 2\ln E / N_{\mathrm{train}}$'); ax[1].set_ylabel(r'$1/t_{1/2}$ (1/step)')
    ax[1].set_ylim(bottom=0)
    ax[1].set_xticks([0, 0.02, 0.04, 0.06])
    figstyle.title(ax[1], '(b) opening speed of the true gates (open markers: no MLP)')
    # (c) ordered simplicial teacher with MLP: gates and absorption
    for r in sorted(runs, key=lambda r: r['N']):
        if r['teacher'] == 'kuramoto_pairs' and r['D'] == '0.5' and r['mlp'] and r['seed'] == 0 and r['N'] >= 1000:
            ax[2].plot(r['traj'][:, 0], r['traj'][:, 4] / r['m'], '-', color=col[r['N']], lw=1.1)
            ab = r['absorb']
            ax[2].plot(ab[:, 0], np.clip(ab[:, 3], 0, 1.5), ':', color=col[r['N']], lw=1.0)
    ax[2].set_xscale('log'); ax[2].set_xlabel('training step'); ax[2].set_ylabel("true gates open;\nunits' share of the terms")
    ax[2].set_ylim(-0.03, 1.2)
    figstyle.title(ax[2], '(c) simplicial, $D=0.5$, with MLP (solid: gates; dotted: share)')
    figstyle.finish(fig)
    h0, l0 = ax[0].get_legend_handles_labels()
    h1, l1 = ax[1].get_legend_handles_labels()
    fig.legend(h0 + h1, l0 + l1, loc='upper center', bbox_to_anchor=(0.5, 0.0), ncol=5, frameon=False,
               fontsize=8 * figstyle.scale(fig), columnspacing=1.2, handlelength=1.8)
    fig.savefig(a.out + '.pdf', bbox_inches='tight')
    fig.savefig(a.out + '.png', dpi=150, bbox_inches='tight')
    print('\nwrote', a.out + '.pdf')


if __name__ == '__main__':
    main()
