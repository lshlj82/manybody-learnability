#!/usr/bin/env python3
"""Which gates stay open when they start half open (sweep shells): occupation of the overlap classes.

    python tools/kbody_shells.py checkpoint/kbody/shells --out docs/figures/kbody_shells

Each candidate triple is classed by its overlap with the teacher's triples: 3 = true, 2 = shares a pair of spins with
a true triple, 1 = shares a single spin, 0 = disjoint. Every run (one .npz from KBODY_SAVE_OPEN) holds
  traj        open gates per class every 200 training steps (columns: step, class 0, 1, 2, 3)
  open        the open triples of the returned model, i.e. of the checkpoint with the best validation error
  class_size  the number of candidates in each class
The returned model is the best-validation checkpoint, not the last step; the step of that checkpoint is found as the
trajectory point whose class counts equal those of the returned open set. Prints, per n and N (mean over teachers):
the occupation rho_q = open / class size of the returned model, the step of the best checkpoint, and the occupations
at the end of training. Figure: (a) returned rho_q against N / (m ln(E/m)); (b) rho_q of the true triples and of all
false triples against training step, one teacher per N at n = 64, the best checkpoint marked.
"""

import argparse
import collections
import glob
import os
import re
import sys
from math import comb, log

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from kbody.teacher import Teacher                       # noqa: E402
from kbody.train import overlap_classes                  # noqa: E402

NAMES = {3: 'true', 2: 'shares a pair', 1: 'shares a spin', 0: 'disjoint'}
QCOL = {3: '0.15', 2: '#b04a2f', 1: '#d8a03a', 0: '#5b97df'}
NSTY = {32: ':', 48: '--', 64: '-'}
NCOL = {32: '#9ab8e8', 48: '#5b97df', 64: '#2a5fae', 80: '#174f6b'}


def returned_counts(teacher, n, open_groups):
    seed = int(teacher[len('hypergraphr'):]) if teacher.startswith('hypergraphr') else 0
    T = Teacher(n=n, k=3, m=n // 2, kind='hypergraph', seed=seed)
    if len(open_groups) == 0:
        return np.zeros(4, dtype=int)
    return np.bincount(overlap_classes(open_groups, T.groups), minlength=4)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dir')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    runs = collections.defaultdict(list)                # (n, N) -> [dict]
    for f in sorted(glob.glob(os.path.join(a.dir, '*.npz'))):
        mt = re.match(r'(.+)_(gated\w*?)_n(\d+)_N(\d+)_s(\d+)\.npz', os.path.basename(f))
        if not mt:
            continue
        d = np.load(f)
        n, N = int(mt.group(3)), int(mt.group(4))
        cnt = returned_counts(mt.group(1), n, d['open'])
        traj, size = d['traj'], d['class_size']
        match = np.where((traj[:, 1:] == cnt).all(1))[0]
        best = int(traj[match[0], 0]) if len(match) else -1
        runs[(n, N)].append(dict(teacher=mt.group(1), traj=traj, size=size, cnt=cnt, best=best))
    ns = sorted({k[0] for k in runs})
    final = {}
    for n in ns:
        m = n // 2
        sc = m * log(comb(n, 3) / m)
        size = np.mean([r['size'] for k in runs if k[0] == n for r in runs[k]], axis=0)
        print('n = {}: class sizes (mean over teachers) {}'.format(
            n, '  '.join('{}: {:.0f}'.format(NAMES[q], size[q]) for q in (3, 2, 1, 0))))
        for N in sorted(N for (nn, N) in runs if nn == n):
            rs = runs[(n, N)]
            rho = np.array([r['cnt'] / np.maximum(r['size'], 1) for r in rs])
            end = np.array([r['traj'][-1, 1:] / np.maximum(r['size'], 1) for r in rs])
            final[(n, N)] = (N / sc, rho.mean(0))
            print('  N = {:5d} (x = {:4.1f}, {} teachers)  returned: '.format(N, N / sc, len(rs)) + '  '.join(
                '{} {:.3f}'.format(NAMES[q], rho[:, q].mean()) for q in (3, 2, 1, 0)) +
                '   best step {}   end of training: true {:.3f}, false {:.4f}'.format(
                    ','.join(str(r['best']) for r in rs), end[:, 3].mean(), np.mean(
                        [r['traj'][-1, 1:4].sum() / r['size'][:3].sum() for r in rs])))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2))
    for n in ns:
        keys = sorted(k for k in final if k[0] == n)
        x = [final[k][0] for k in keys]
        for q in (3, 2, 1, 0):
            ax[0].plot(x, [final[k][1][q] for k in keys], 'o' + NSTY.get(n, '-'), color=QCOL[q], ms=4, lw=1.2,
                       label=('{}'.format(NAMES[q]) if n == ns[-1] else None))
    for n in ns[:0]:
        pass
    n = ns[-1]
    for N in sorted(N for (nn, N) in runs if nn == n):
        r = runs[(n, N)][0]
        t = r['traj']
        col = figstyle.seq((N - 2500) / 4500)
        ax[1].plot(t[:, 0], t[:, 4] / max(r['size'][3], 1), '-', color=col, lw=1.5,
                   label='N = {:,}: true'.format(N))
        ax[1].plot(t[:, 0], t[:, 1:4].sum(1) / r['size'][:3].sum(), '--', color=col, lw=1.1)
        if r['best'] > 0:
            ax[1].axvline(r['best'], color=col, lw=0.6, ls=':')
    ax[1].plot([], [], 'k--', lw=1.1, label='all false (dashed)')
    ax[0].set_xscale('log'); ax[0].set_xlabel('N / (m ln(E/m))'); ax[0].set_ylabel('fraction of the class open')
    ax[0].set_title('(a) returned model: occupation of the overlap classes\n(n = 32 dotted, 48 dashed, 64 solid)',
                    fontsize=10)
    ax[1].set_xscale('log'); ax[1].set_xlabel('training step'); ax[1].set_ylabel('fraction open')
    ax[1].set_title('(b) n = {}, one teacher: during training (dotted: best checkpoint)'.format(n), fontsize=10)
    for x in ax:
        for sp in ('top', 'right'):
            x.spines[sp].set_visible(False)
        x.legend(fontsize=7, frameon=False, loc='lower left')
    fig.tight_layout()
    out = a.out or os.path.join(a.dir, 'shells')
    fig.savefig(out + '.pdf', bbox_inches='tight')
    fig.savefig(out + '.png', dpi=130, bbox_inches='tight')
    print('figure: {}.pdf'.format(out))


if __name__ == '__main__':
    main()
