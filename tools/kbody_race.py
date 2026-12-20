#!/usr/bin/env python3
"""A race model of the true gates of the gated search, tested on the absorb runs.

    python tools/kbody_race.py --out docs/figures/kbody_race

Kinematics. Under Adam a gate's log-odds alpha moves by eta * s per step; it starts at 0 (gates half open) and is
closed at ln(1/11) = -2.40, i.e. after the integrated learning rate tau = int eta dt has carried it 2.40 down. A true
gate's speed is linear in the penalty in excess of its holding force (the drift law of the shells and force sweeps):
    d alpha / d tau = -A max(0, lambda - lambda*(tau)),   lambda = 2 ln C(n, 3) / N_train,   J^2 = 1/m.
Holding force, two forms:
    static   lambda* = 1.46 J^2 (1 - a)^2   the isolated gate with its optimal weight (1.46 from the hard-concrete
                                            parameters), reduced by the MLP's absorbed share a of the term
    learned  lambda* = 1.46 J^2 u           proportional to the share u = |w z| / |J| that the unit actually carries
Memorization law (fitted on the runs with only the true candidates, n = 48 and 64): a(tau) = 1 - exp(-k tau) with
k = k0 (N_train / P)^(-gamma), P the MLP's number of parameters.
Mobility A per configuration, calibrated at n = 64 (53 with only the true candidates, from the force sweep; 91 with
all candidates, from the shells sweep).
Tests: (1) true candidates only, static force with the predicted a(tau): no input from the run itself; (2) both
configurations, learned force with the measured u(tau). Prints, per run, the predicted and measured closing step
(half of the true gates closed); figure: (a) memorization rate against N_train / P, (b) test 1, (c) test 2.
"""

import argparse
import glob
import os
import re
import sys
from math import comb, log, pi

import numpy as np
from scipy.optimize import curve_fit

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from kbody.student import mlp_params                     # noqa: E402

LR, T, DA = 3e-3, 20000, np.log(11.0)
A = {'gated_long_true': 53.0, 'gated_long': 91.0}
LABEL = {'gated_long_true': 'true candidates only', 'gated_long': 'all candidates'}
if __import__('os').environ.get('PAPER_FIGS', '') not in ('', '0'):
    LABEL = {'gated_long_true': 'true only', 'gated_long': 'all'}   # short, so that the legend stays below the diagonal
NCOL = {48: '#5b97df', 64: '#0e2f63'}


def tau(t):
    return LR * (t / 2 + T / (2 * pi) * np.sin(pi * t / T))


def closing(n, N, A_, force):
    """step at which alpha reaches -2.40 for the holding force force(tt) (units of J^2) on the step grid tt"""
    m, E = n // 2, comb(n, 3)
    lam = 2 * log(E) / (0.8 * N)
    tt = np.arange(0, T + 1, 10.0)
    sp = A_ * np.maximum(0.0, lam - 1.46 * force(tt) / m)
    ta = tau(tt)
    cum = np.concatenate([[0], np.cumsum(0.5 * (sp[1:] + sp[:-1]) * np.diff(ta))])
    i = np.where(cum > DA)[0]
    return tt[i[0]] if len(i) else np.inf


def interp(ab, col, start):
    st = np.concatenate([[0], ab[:, 0]])
    v = np.concatenate([[start], ab[:, col]])
    return lambda tt: np.clip(np.interp(tt, st, v), 0, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dir', default=os.path.join(ROOT, 'docs', 'data', 'kbody_absorb'))
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    runs = []
    for f in sorted(glob.glob(os.path.join(a.dir, '*.npz'))):
        mt = re.match(r'(.+?)_(gated\w*?)_n(\d+)_N(\d+)_s(\d+)\.npz', os.path.basename(f))
        if not mt or mt.group(2) not in A:
            continue
        z = np.load(f)
        tr = z['traj'][:, 4] / z['class_size'][3]
        k = np.where(tr < 0.5)[0]
        runs.append(dict(s=mt.group(2), n=int(mt.group(3)), N=int(mt.group(4)), ab=z['absorb'],
                         meas=z['traj'][k[0], 0] if len(k) else np.inf))
    # memorization law
    rate = []
    for r in runs:
        if r['s'] == 'gated_long_true':
            (k,), _ = curve_fit(lambda x, k: 1 - np.exp(-k * x), tau(r['ab'][:, 0]), r['ab'][:, 1], p0=(0.1,))
            rate.append((r['n'], 0.8 * r['N'] / mlp_params(r['n'], 64, 2), k))
    q, K = np.array([v[1] for v in rate]), np.array([v[2] for v in rate])
    (k0, g), _ = curve_fit(lambda q, k0, g: k0 * q ** (-g), q, K, p0=(0.06, 1.8))
    print('memorization: a = 1 - exp(-k tau), k = {:.4f} (N_train / P)^-{:.2f}'.format(k0, g))
    # test 1: true candidates only, static force, predicted a
    t1 = []
    for r in runs:
        if r['s'] != 'gated_long_true':
            continue
        kk = k0 * (0.8 * r['N'] / mlp_params(r['n'], 64, 2)) ** (-g)
        pred = closing(r['n'], r['N'], A[r['s']], lambda tt: (np.exp(-kk * tau(tt))) ** 2)
        t1.append((r['n'], r['N'], pred, r['meas']))
    # test 2: learned force, measured u
    t2 = []
    for r in runs:
        pred = closing(r['n'], r['N'], A[r['s']], interp(r['ab'], 3, r['ab'][0, 3]))
        t2.append((r['s'], r['n'], r['N'], pred, r['meas']))

    def summary(rows):
        fin = np.array([np.log(m_ / p) for *_, p, m_ in rows if np.isfinite(p) and np.isfinite(m_)])
        agree = sum(np.isinf(p) == np.isinf(m_) for *_, p, m_ in rows)
        return 'log(measured / predicted) = {:+.2f}, rms {:.2f}; kept or lost as predicted in {} of {} runs'.format(
            fin.mean(), np.sqrt((fin ** 2).mean()), agree, len(rows))
    print('test 1 (true candidates only, static force, predicted memorization): ' + summary(t1))
    for s in A:
        print('test 2 ({}, learned force, measured u): '.format(LABEL[s]) + summary([v for v in t2 if v[0] == s]))
    for v in sorted(t2, key=lambda v: (v[0], v[1], v[2])):
        print('   {:<22s} n = {} N = {:5d}: predicted {:>6s}, measured {:>6s}'.format(
            LABEL[v[0]], v[1], v[2], *['never' if np.isinf(x) else '{:.0f}'.format(x) for x in v[3:]]))

    import matplotlib
    matplotlib.use('Agg')
    import figstyle
    figstyle.apply()
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    for n in (48, 64):
        ax[0].plot([v[1] for v in rate if v[0] == n], [v[2] for v in rate if v[0] == n], 'o', color=NCOL[n], ms=5,
                   label=r'$n = {}$ ($P = {}$)'.format(n, figstyle.num(mlp_params(n, 64, 2))))
    xx = np.linspace(q.min() * 0.95, q.max() * 1.05, 50)
    ax[0].plot(xx, k0 * xx ** (-g), 'k:', lw=1, label=r'$k = {:.3f}\,(N_{{\rm train}}/P)^{{-{:.2f}}}$'.format(k0, g))
    ax[0].set_xscale('log'); ax[0].set_yscale('log'); ax[0].set_xlabel(r'$N_{\rm train} / P$')
    ax[0].set_ylabel(r'memorization rate $k$ (per unit of $\tau$)')
    figstyle.title(ax[0], r'(a) MLP memorization: $a = 1 - e^{-k\tau}$')
    top = 2.4e4
    for n in (48, 64):
        ax[1].plot([min(v[2], top) for v in t1 if v[0] == n], [min(v[3], top) for v in t1 if v[0] == n], 's',
                   color=NCOL[n], ms=5, label=r'$n = {}$'.format(n))
        for s, mk in (('gated_long_true', 's'), ('gated_long', 'o')):
            rr = [v for v in t2 if v[0] == s and v[1] == n]
            ax[2].plot([min(v[3], top) for v in rr], [min(v[4], top) for v in rr], mk, color=NCOL[n], ms=5,
                       mfc=NCOL[n] if s == 'gated_long_true' else 'none', label=r'$n = {}$, {}'.format(n, LABEL[s]))
    figstyle.title(ax[1], '(b) only true candidates: static force,\npredicted memorization (no input from the run)')
    figstyle.title(ax[2], r'(c) holding force from the learned share $u$' + '\n(edge: never close, predicted and measured)')
    for x in ax[1:]:
        x.plot([500, top], [500, top], ':', color='0.5', lw=0.8)
        x.set_xscale('log'); x.set_yscale('log'); x.set_xlim(500, top * 1.1)
        x.set_ylim(500, top * (6.0 if figstyle.PAPER else 1.1))   # paper: room above the diagonal for the legend
        x.set_xlabel('predicted closing step'); x.set_ylabel('measured: half the true gates closed')
    for x in ax:
        for sp in ('top', 'right'):
            x.spines[sp].set_visible(False)
        figstyle.legend(x, fontsize=7, loc='upper left' if x is not ax[0] else 'lower left')
    figstyle.finish(fig)
    out = a.out or os.path.join(ROOT, 'docs', 'figures', 'kbody_race')
    fig.savefig(out + '.pdf', bbox_inches='tight')
    fig.savefig(out + '.png', dpi=130, bbox_inches='tight')
    print('figure: {}.pdf'.format(out))


if __name__ == '__main__':
    main()
