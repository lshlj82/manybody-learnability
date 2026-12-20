#!/usr/bin/env python3
"""What holds a true gate open (sweep force, compared with shells): the closing speed of the true gates.

    python tools/kbody_force.py docs/data/kbody_shells docs/data/kbody_force --out docs/figures/kbody_force

Under Adam a gate's log-odds moves by eta * s per step (s: signal-to-noise ratio of its gradient, |s| <= 1); a gate
starts at alpha = 0 and is closed below ln(1/11), so it closes after the integrated learning rate tau = 2.40 / s.
From the step at which half of the true (false) gates are closed, s_t (s_f) follows; a fit s_t = A (lambda - lambda*)
over N, lambda = 2 ln C(n, 3) / N_train, gives the restoring force lambda* on a true gate, in units of J^2 = 1/m.
Students: gated_long (all candidates, MLP), and the variants of the sweep force (no MLP; only the true triples, with
and without MLP; the true triples plus 4,000 false ones). An isolated true gate with its optimal weight has
lambda* m = 1.46 (hard-concrete parameters of kbody/gated.py).
"""

import argparse
import collections
import glob
import os
import re
from math import comb, log, pi

import numpy as np

LR, T, DA = 3e-3, 20000, np.log(11.0)
LABELS = {'gated_long': 'all candidates, MLP', 'gated_long_nomlp': 'all candidates, no MLP',
          'gated_long_true4k': 'true + 4,000 false, MLP', 'gated_long_true': 'true only, MLP',
          'gated_long_true_nomlp': 'true only, no MLP'}
ORDER = list(LABELS)
COLORS = {'gated_long': '0.15', 'gated_long_nomlp': '#2a5fae', 'gated_long_true4k': '#d8a03a',
          'gated_long_true': '#b04a2f', 'gated_long_true_nomlp': '#1baf7a'}


def tau(t):
    """integrated learning rate after t steps of the cosine schedule"""
    return LR * (t / 2 + T / (2 * pi) * np.sin(pi * t / T))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dirs', nargs='+')
    ap.add_argument('--n', type=int, default=64)
    ap.add_argument('--teachers', default='hypergraph,hypergraphr1,hypergraphr2')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    keep = set(a.teachers.split(','))
    data = collections.defaultdict(list)                # (student, N) -> [(s_t, s_f)]
    for d in a.dirs:
        for f in sorted(glob.glob(os.path.join(d, '*.npz'))):
            mt = re.match(r'(.+?)_(gated\w*?)_n(\d+)_N(\d+)_s(\d+)\.npz', os.path.basename(f))
            if not mt or int(mt.group(3)) != a.n or mt.group(1) not in keep or mt.group(2) not in LABELS:
                continue
            z = np.load(f)
            t, size = z['traj'], z['class_size']
            st = t[:, 0]
            tru = t[:, 4] / size[3]
            i = np.where(tru < 0.5)[0]
            s_t = DA / tau(st[i[0]]) if len(i) else np.nan
            s_f = np.nan
            if size[:3].sum():
                j = np.where(t[:, 1:4].sum(1) / size[:3].sum() < 0.5)[0]
                s_f = DA / tau(st[j[0]]) if len(j) else np.nan
            data[(mt.group(2), int(mt.group(4)))].append((s_t, s_f))
    n, m = a.n, a.n // 2
    E = comb(n, 3)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 1, figsize=(6.4, 4.3))
    print('n = {}, J^2 = 1/m = {:.4f}; s_t (mean over teachers; "-" = the true gates never close, s_t < {:.3f})'.format(
        n, 1 / m, DA / tau(T)))
    for s in ORDER:
        Ns = sorted(N for (st_, N) in data if st_ == s)
        if not Ns:
            continue
        lam = np.array([2 * log(E) / (0.8 * N) for N in Ns])
        st = np.array([np.nanmean([v[0] for v in data[(s, N)]]) if not all(np.isnan(v[0]) for v in data[(s, N)])
                       else np.nan for N in Ns])
        sf = np.array([np.nanmean([v[1] for v in data[(s, N)]]) if not all(np.isnan(v[1]) for v in data[(s, N)])
                       else np.nan for N in Ns])
        ok = np.isfinite(st)
        fit = ''
        if ok.sum() >= 2:
            A, b = np.polyfit(lam[ok], st[ok], 1)
            ls = -b / A
            fit = 'A = {:.0f}, lambda* m = {:.3f} (x* = {:.1f})'.format(A, ls * m, 2 * log(E) / (0.8 * ls) / (m * log(E / m)))
            xx = np.linspace(min(ls, lam.min()) * 0.95, lam.max() * 1.02, 50)
            ax.plot(xx * m, A * (xx - ls), ':', color=COLORS[s], lw=0.9)
        print('  {:<26s} '.format(LABELS[s]) + '  '.join(
            'N {}: {}'.format(N, '{:.3f}'.format(v) if np.isfinite(v) else '-') for N, v in zip(Ns, st)) + '   ' + fit +
            ('   s_f ' + ' '.join('{:.2f}'.format(v) for v in sf) if np.isfinite(sf).any() else ''))
        ax.plot(lam[ok] * m, st[ok], 'o-', color=COLORS[s], ms=5, lw=1.3, label=LABELS[s])
        if (~ok).any():
            ax.plot(lam[~ok] * m, np.full((~ok).sum(), -0.012 * ORDER.index(s)), 'v', color=COLORS[s], ms=6, mfc='none')
    ax.set_xlim(0, 0.36)
    ax.annotate('isolated gate with optimal\nweight: lambda* m = 1.46', xy=(0.36, 0.02), xytext=(0.245, 0.06),
                fontsize=8, color='0.35', arrowprops=dict(arrowstyle='->', color='0.5', lw=0.8))
    ax.set_xlabel('penalty in units of J^2:  lambda m'); ax.set_ylabel('closing speed of the true gates s_t')
    ax.set_title('n = {}: closing speed of the true gates (triangles: never close)'.format(n), fontsize=10)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    ax.legend(fontsize=8, frameon=False, loc='upper left', bbox_to_anchor=(0.0, 1.0))
    fig.tight_layout()
    out = a.out or os.path.join(a.dirs[-1], 'force')
    fig.savefig(out + '.pdf', bbox_inches='tight')
    fig.savefig(out + '.png', dpi=130, bbox_inches='tight')
    print('figure: {}.pdf'.format(out))


if __name__ == '__main__':
    main()
