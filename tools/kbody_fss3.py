#!/usr/bin/env python3
"""Finite-size scaling of the recovery transition with quenched disorder at a fixed recipe (sweep fss3:
gated_long_closed_slow, hypergraph teachers, k = 3, n = 32, 48, 64, ten teacher realizations, N in steps of 2^(1/4)
from 12 to 41 times m ln(E/m)).

    python tools/kbody_fss3.py docs/data/kbody_fss3.csv --out docs/figures/kbody_fss3

Every curve (one teacher) and the disorder average are fitted with a logistic in ln N,
    recall = 1 / (1 + exp(-(ln x - ln x_c) / w)),   x = N / (m ln(E/m)),
giving the threshold x_c and the width w (in ln N). Prints, per n: the fit of the averaged curve, the mean and the
spread of the single-teacher thresholds (sd of ln x_c: the teacher-to-teacher fluctuation of the threshold) and the
mean single-teacher width. Figure: (a) recall against x (single teachers thin, average thick, logistic fit dashed);
(b) recall of the average against (ln x - ln x_c) / w (collapse of the shapes); (c) the widths and the threshold
spread against n.
"""

import argparse
import collections
import csv
import os
from math import comb, log

import numpy as np
from scipy.optimize import curve_fit

NCOL = {32: '#5b97df', 48: '#3a78c4', 64: '#2a5fae', 128: '#0e2f63'}


def logistic(lx, lxc, w):
    return 1.0 / (1.0 + np.exp(-(lx - lxc) / w))


def fit(lx, y):
    p, _ = curve_fit(logistic, lx, y, p0=(np.log(20.0), 0.2), bounds=((0.0, 0.01), (6.0, 3.0)))
    return p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('csv', nargs='+')
    ap.add_argument('--student', default='gated_long_closed_slow')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    curves = collections.defaultdict(dict)
    for path in a.csv:
        for r in csv.DictReader(open(path)):
            if r['student'] == a.student:
                curves[(int(r['n']), r['teacher'], int(r['seed']))][int(r['N'])] = r
    ns = sorted({k[0] for k in curves})
    st = {}
    print('{:>4s} {:>7s} {:>7s} {:>7s} | {:>8s} {:>8s} {:>8s} {:>7s}  false'.format(
        'n', 'curves', 'x_c', 'w', 'mean x_c', 'sd ln xc', 'mean w', 'sd w'))
    for n in ns:
        m, E = n // 2, comb(n, 3)
        scale = m * log(E / m)
        keys = sorted(k for k in curves if k[0] == n)
        Ns = np.array(sorted(set.intersection(*[set(curves[k]) for k in keys])))
        lx = np.log(Ns / scale)
        rec = np.array([[int(curves[k][N]['hits']) / m for N in Ns] for k in keys])
        false = sum(int(curves[k][N]['M']) - int(curves[k][N]['hits']) for k in keys for N in Ns)
        avg = rec.mean(0)
        pa = fit(lx, avg)
        pk = np.array([fit(lx, y) for y in rec])
        st[n] = dict(lx=lx, rec=rec, avg=avg, pa=pa, pk=pk)
        print('{:>4d} {:>7d} {:>7.2f} {:>7.3f} | {:>8.2f} {:>8.3f} {:>8.3f} {:>7.3f}  {}'.format(
            n, len(keys), np.exp(pa[0]), pa[1], np.exp(pk[:, 0].mean()), pk[:, 0].std(ddof=1), pk[:, 1].mean(),
            pk[:, 1].std(ddof=1), false))
    if len(ns) >= 2:
        print('width of the average ~ n^{:.2f}; single-teacher width ~ n^{:.2f}; threshold spread ~ n^{:.2f}'.format(
            np.polyfit(np.log(ns), np.log([st[n]['pa'][1] for n in ns]), 1)[0],
            np.polyfit(np.log(ns), np.log([st[n]['pk'][:, 1].mean() for n in ns]), 1)[0],
            np.polyfit(np.log(ns), np.log([st[n]['pk'][:, 0].std(ddof=1) for n in ns]), 1)[0]))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for n in ns:
        s, c = st[n], NCOL.get(n)
        x = np.exp(s['lx'])
        for y in s['rec']:
            ax[0].plot(x, y, '-', color=c, lw=0.5, alpha=0.35)
        ax[0].plot(x, s['avg'], 'o', color=c, ms=5, label='n = {} (E = {:,})'.format(n, comb(n, 3)))
        xf = np.linspace(s['lx'][0], s['lx'][-1], 200)
        ax[0].plot(np.exp(xf), logistic(xf, *s['pa']), '--', color=c, lw=1.2)
        ax[1].plot((s['lx'] - s['pa'][0]) / s['pa'][1], s['avg'], 'o-', color=c, ms=4, lw=1.2,
                   label='n = {}'.format(n))
    z = np.linspace(-6, 6, 200)
    ax[1].plot(z, 1 / (1 + np.exp(-z)), ':', color='0.5', lw=1.0, label='logistic')
    ax[0].set_xscale('log'); ax[0].set_xlabel('N / (m ln(E/m))'); ax[0].set_ylabel('recall')
    ax[0].set_title('(a) recall: ten teachers (thin), average, logistic fit', fontsize=11)
    ax[1].set_xlabel('(ln x - ln x_c) / w'); ax[1].set_ylabel('recall (disorder average)')
    ax[1].set_title('(b) shape of the transition', fontsize=11)
    ax[2].plot(ns, [st[n]['pa'][1] for n in ns], 'ko-', ms=5, lw=1.3, label='width w of the average')
    ax[2].plot(ns, [st[n]['pk'][:, 1].mean() for n in ns], 's--', color='0.4', ms=5, lw=1.2,
               label='mean width of single teachers')
    ax[2].plot(ns, [st[n]['pk'][:, 0].std(ddof=1) for n in ns], 'D:', color='#b04a2f', ms=5, lw=1.2,
               label='sd of ln x_c over teachers')
    ax[2].set_xscale('log', base=2); ax[2].set_yscale('log'); ax[2].set_xticks(ns); ax[2].set_xticklabels(ns)
    ax[2].set_xlabel('number of spins n'); ax[2].set_ylabel('in units of ln N')
    ax[2].set_title('(c) width and threshold spread', fontsize=11)
    for x, loc in zip(ax, ('upper left', 'upper left', 'lower left')):
        for sp in ('top', 'right'):
            x.spines[sp].set_visible(False)
        x.legend(fontsize=8, frameon=False, loc=loc)
    fig.tight_layout()
    out = a.out or os.path.splitext(a.csv[-1])[0]
    fig.savefig(out + '.pdf', bbox_inches='tight')
    fig.savefig(out + '.png', dpi=130, bbox_inches='tight')
    print('figure: {}.pdf'.format(out))


if __name__ == '__main__':
    main()
