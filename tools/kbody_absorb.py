#!/usr/bin/env python3
"""The MLP absorbs the true terms on the training set (sweep absorb): memorization against the explicit units.

    python tools/kbody_absorb.py docs/data/kbody_absorb --out docs/figures/kbody_absorb

Every 200 steps each run recorded: the open gates per overlap class (traj) and, for the true three-spin terms g,
  a_train = mean_g E_train[MLP(sigma) phi_g] / J_g    (the MLP's share of the term on the training samples)
  a_val   = the same on the validation samples
  wz      = mean_g |w_g z_g| / |J_g|                   (the explicit units' share)
Force balance for a true gate whose term the MLP has partly absorbed: the gate's value to the training loss is
1.46 (J - a)^2 per unit penalty slope (hard-concrete parameters of kbody/gated.py), so it starts to close once
a > a_c = 1 - sqrt(lambda m / 1.46), lambda = 2 ln C(n, 3) / N_train. Prints, per student, n and N (mean over the
teachers): the onset of closing (first step with fewer than 90% of the true gates open), a_train, a_val and wz at the
onset, and a_c; for runs whose true gates never close, the values at the end. Figure: (a) n = 64, one teacher: a_train
(solid), a_val (dotted), wz (dashed) and the fraction of true gates open (thin) against step, three N; (b) a_train at
the onset against a_c.
"""

import argparse
import collections
import glob
import os
import re
from math import comb, log

import numpy as np

LABELS = {'gated_long': 'all candidates', 'gated_long_true': 'true candidates only'}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dir')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    runs = collections.defaultdict(list)
    for f in sorted(glob.glob(os.path.join(a.dir, '*.npz'))):
        mt = re.match(r'(.+?)_(gated\w*?)_n(\d+)_N(\d+)_s(\d+)\.npz', os.path.basename(f))
        if not mt or mt.group(2) not in LABELS:
            continue
        z = np.load(f)
        runs[(mt.group(2), int(mt.group(3)), int(mt.group(4)))].append(dict(
            teacher=mt.group(1), traj=z['traj'], size=z['class_size'], ab=z['absorb']))
    pts = []
    print('{:<22s} {:>3s} {:>5s} {:>6s} | {:>7s} {:>7s} {:>6s} {:>6s} | {}'.format(
        'candidates', 'n', 'N', 'a_c', 'onset', 'a_train', 'a_val', 'wz', 'end: a_train a_val wz (never closing)'))
    for key in sorted(runs, key=lambda k: (k[0], k[1], k[2])):
        s, n, N = key
        m = n // 2
        lam = 2 * log(comb(n, 3)) / (0.8 * N)
        ac = 1 - np.sqrt(lam * m / 1.46)
        on, at, av, wz, end = [], [], [], [], []
        for r in runs[key]:
            tru = r['traj'][:, 4] / r['size'][3]
            i = np.where(tru < 0.9)[0]
            if len(i):
                k = i[0]
                on.append(r['traj'][k, 0]); at.append(r['ab'][k, 1]); av.append(r['ab'][k, 2]); wz.append(r['ab'][k, 3])
                pts.append((s, n, ac, r['ab'][k, 1]))
            else:
                end.append(r['ab'][-1, 1:])
        print('{:<22s} {:>3d} {:>5d} {:>6.2f} | {:>7s} {:>7s} {:>6s} {:>6s} | {}'.format(
            LABELS[s], n, N, ac, '{:.0f}'.format(np.mean(on)) if on else '-',
            '{:.2f}'.format(np.mean(at)) if at else '-', '{:.2f}'.format(np.mean(av)) if av else '-',
            '{:.2f}'.format(np.mean(wz)) if wz else '-',
            ' '.join('{:.2f}'.format(v) for v in np.mean(end, axis=0)) + ' ({} of {})'.format(len(end), len(runs[key]))
            if end else ''))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.3), gridspec_kw=dict(width_ratios=[1.6, 1]))
    Ns = sorted(N for (s, n, N) in runs if s == 'gated_long' and n == 64)
    for N, col in zip([Ns[0], Ns[2], Ns[-1]], ('#b04a2f', '#d8a03a', '#2a5fae')):
        r = runs[('gated_long', 64, N)][0]
        ab, t = r['ab'], r['traj']
        ax[0].plot(ab[:, 0], ab[:, 1], '-', color=col, lw=1.6, label='N = {:,}: MLP share, training set'.format(N))
        ax[0].plot(ab[:, 0], ab[:, 2], ':', color=col, lw=1.4)
        ax[0].plot(ab[:, 0], ab[:, 3], '--', color=col, lw=1.2)
        ax[0].plot(t[:, 0], t[:, 4] / r['size'][3], '-', color=col, lw=0.6, alpha=0.6)
    ax[0].plot([], [], 'k:', label='MLP share, validation set')
    ax[0].plot([], [], 'k--', label='explicit units |w z| / |J|')
    ax[0].plot([], [], 'k-', lw=0.6, alpha=0.6, label='true gates open')
    ax[0].set_xscale('log'); ax[0].set_xlabel('training step'); ax[0].set_ylabel('share of the true terms (units of J)')
    ax[0].set_title('(a) n = 64, all candidates, one teacher', fontsize=10)
    ax[0].legend(fontsize=7, frameon=False, loc='center left')
    for s, mk in (('gated_long', 'o'), ('gated_long_true', 's')):
        for n, col in ((48, '#5b97df'), (64, '#0e2f63')):
            p = [(q[2], q[3]) for q in pts if q[0] == s and q[1] == n]
            if p:
                ax[1].plot(*zip(*p), mk, color=col, ms=5, mfc='none' if s == 'gated_long_true' else col,
                           label='n = {}, {}'.format(n, LABELS[s]))
    ax[1].plot([0, 1], [0, 1], ':', color='0.5', lw=0.8)
    ax[1].set_xlim(0.2, 0.75); ax[1].set_ylim(0, 1.05)
    ax[1].set_xlabel('a_c = 1 - sqrt(lambda m / 1.46)'); ax[1].set_ylabel('MLP share (training set) at the onset')
    ax[1].set_title('(b) when the true gates start to close', fontsize=10)
    ax[1].legend(fontsize=7, frameon=False, loc='upper left')
    for x in ax:
        for sp in ('top', 'right'):
            x.spines[sp].set_visible(False)
    fig.tight_layout()
    out = a.out or os.path.join(a.dir, 'absorb')
    fig.savefig(out + '.pdf', bbox_inches='tight')
    fig.savefig(out + '.png', dpi=130, bbox_inches='tight')
    print('figure: {}.pdf'.format(out))


if __name__ == '__main__':
    main()
