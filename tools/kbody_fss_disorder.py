#!/usr/bin/env python3
"""Quenched-disorder average of the recovery transition (sweeps fss2 and fss2q: gated_long_closed_slow, hypergraph
teachers, k = 3, n = 32, 64, 128, N in steps of sqrt 2).

    python tools/kbody_fss_disorder.py docs/data/kbody_fss2.csv docs/data/kbody_fss2q.csv --out docs/figures/kbody_fss2q

Each teacher realization r (a random hypergraph with random couplings; 'hypergraph' = 'hypergraph#0') and seed
gives one recall curve and one crossing N_sel (recall = 1/2). Prints, per n, the crossings of all curves in units of
the sparse-selection count m ln(E/m), their disorder average and spread (sd / mean: does the transition point
self-average, i.e. does the spread shrink with n?), and, for realization 0 with two seeds, the spread from the
training sample alone. Figure: (a) recall against N / (m ln(E/m)) for every curve and the disorder average,
(b) the disorder-averaged test FVU against N, (c) the standard deviation of the recall over the curves at each N,
a susceptibility-like measure that peaks at the transition (the crossings themselves are limited by the sqrt 2 grid).
"""

import argparse
import collections
import csv
import os
from math import comb, log

import numpy as np

from kbody_fss_recall import NCOL, crossing


def realization(teacher):
    return int(teacher.partition('#')[2] or 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('csv', nargs='+')
    ap.add_argument('--student', default='gated_long_closed_slow')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    curves = collections.defaultdict(dict)              # (n, r, seed) -> {N: row}
    for path in a.csv:
        for r in csv.DictReader(open(path)):
            if r['student'] == a.student and r['teacher'].startswith('hypergraph'):
                curves[(int(r['n']), realization(r['teacher']), int(r['seed']))][int(r['N'])] = r
    ns = sorted({k[0] for k in curves})
    stats = {}
    for n in ns:
        m, E = n // 2, comb(n, 3)
        scale = m * log(E / m)
        keys = sorted(k for k in curves if k[0] == n)
        Ns = sorted(set.intersection(*[set(curves[k]) for k in keys]))
        rec = {k: np.array([int(curves[k][N]['hits']) / m for N in Ns]) for k in keys}
        fvu = {k: np.array([float(curves[k][N]['test_fvu']) for N in Ns]) for k in keys}
        x = {k: crossing(Ns, rec[k], 0.5) for k in keys}
        xs = np.array([v / scale for v in x.values() if v])
        avg = np.mean([rec[k] for k in keys], axis=0)
        same = [x[k] / scale for k in keys if k[1] == 0 and x[k]]
        stats[n] = dict(Ns=np.array(Ns), scale=scale, keys=keys, rec=rec, avg=avg, x=x,
                        fvu=np.exp(np.mean([np.log(fvu[k]) for k in keys], axis=0)),
                        mean=xs.mean(), sd=xs.std(ddof=1) if len(xs) > 1 else np.nan,
                        avgx=crossing(Ns, avg, 0.5) / scale, same=same)
        print('n = {:3d}: {} curves ({} realizations); N_sel / (m ln E/m) = {}'.format(
            n, len(keys), len({k[1] for k in keys}),
            '  '.join('r{}s{}: {:.2f}'.format(k[1], k[2], x[k] / scale) if x[k] else 'r{}s{}: -'.format(k[1], k[2])
                      for k in keys)))
        print('          mean {:.2f}, sd {:.2f} (sd/mean {:.2f}); crossing of the averaged recall {:.2f}{}'.format(
            stats[n]['mean'], stats[n]['sd'], stats[n]['sd'] / stats[n]['mean'], stats[n]['avgx'],
            '; realization 0, two seeds: {}'.format(', '.join('{:.2f}'.format(v) for v in same)) if len(same) > 1
            else ''))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for n in ns:
        st, c = stats[n], NCOL.get(n)
        lab = 'n = {} (E = {:,})'.format(n, comb(n, 3))
        for k in st['keys']:
            ax[0].plot(st['Ns'] / st['scale'], st['rec'][k], '-', color=c, lw=0.6, alpha=0.45)
        ax[0].plot(st['Ns'] / st['scale'], st['avg'], 'o-', color=c, ms=4, lw=1.6, label=lab)
        ax[1].plot(st['Ns'], st['fvu'], 'o-', color=c, ms=4, lw=1.4, label=lab)
    ax[0].set_xscale('log'); ax[0].set_xlabel('N / (m ln(E/m))'); ax[0].set_ylabel('recall')
    ax[0].set_title('(a) recall: single teachers and seeds, disorder average', fontsize=11)
    ax[1].set_xscale('log'); ax[1].set_yscale('log'); ax[1].set_xlabel('training samples N')
    ax[1].set_ylabel('test FVU (geometric mean)'); ax[1].set_title('(b) disorder-averaged error', fontsize=11)
    for n in ns:
        st = stats[n]
        sd = np.std([st['rec'][k] for k in st['keys']], axis=0, ddof=1)
        ax[2].plot(st['Ns'] / st['scale'], sd, 'o-', color=NCOL.get(n), ms=4, lw=1.4,
                   label='n = {}'.format(n))
    ax[2].set_xscale('log'); ax[2].set_xlabel('N / (m ln(E/m))'); ax[2].set_ylabel('sd of the recall over curves')
    ax[2].set_title('(c) teacher-to-teacher fluctuations of the recall', fontsize=11)
    for x, loc in zip(ax, ('upper left', 'upper right', 'upper left')):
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
