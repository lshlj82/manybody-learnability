#!/usr/bin/env python3
"""Recovery transition of the gated search (sweep fss2: gated_long_closed_slow, hypergraph teacher, k = 3,
n = 32, 64, 128, N in steps of sqrt 2, two seeds).

    python tools/kbody_fss_recall.py docs/data/kbody_fss2.csv --out docs/figures/kbody_fss2

Order parameters: recall (true triples kept / m) and the number of false triples kept; and the test error.
Prints the sample size N_sel where the recall crosses 1/2 and compares it with the sparse-selection count
m ln(E/m) (m true groups among E candidates). Figure: (a) test FVU, (b) recall, against N; (c) recall against
N / (m ln(E/m)).
"""

import argparse
import collections
import csv
import os
from math import comb, log

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NCOL = {16: '#9ab8e8', 32: '#5b97df', 64: '#2a5fae', 128: '#0e2f63'}


def crossing(xs, ys, level):
    """N where ys first rises through level (linear in ln N)"""
    for i in range(1, len(xs)):
        if ys[i - 1] < level <= ys[i]:
            t = (level - ys[i - 1]) / (ys[i] - ys[i - 1])
            return float(np.exp(np.log(xs[i - 1]) + t * np.log(xs[i] / xs[i - 1])))
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('csv', nargs='?', default=os.path.join(ROOT, 'checkpoint/kbody/fss2.csv'))
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.csv)))
    by = collections.defaultdict(list)
    for r in rows:
        by[(int(r['n']), int(r['N']))].append(r)
    Ns = sorted({int(r['N']) for r in rows})
    ns = sorted({int(r['n']) for r in rows})
    stats = {}
    print('{:>4s} {:>9s} {:>9s} {:>10s} {:>8s}   N(FVU 0.5) N(FVU 0.1)'.format('n', 'E', 'N_sel', 'm ln(E/m)', 'ratio'))
    for n in ns:
        m, E = n // 2, comb(n, 3)
        rec = np.array([np.mean([int(r['hits']) / m for r in by[(n, N)]]) for N in Ns])
        fp = np.array([np.mean([int(r['M']) - int(r['hits']) for r in by[(n, N)]]) for N in Ns])
        fvu = np.array([np.mean([float(r['test_fvu']) for r in by[(n, N)]]) for N in Ns])
        ns_ = crossing(Ns, rec, 0.5)
        c5 = crossing(Ns, -np.log(fvu), -np.log(0.5))
        c1 = crossing(Ns, -np.log(fvu), -np.log(0.1))
        scale = m * log(E / m)
        stats[n] = dict(rec=rec, fp=fp, fvu=fvu, scale=scale, nsel=ns_)
        print('{:>4d} {:>9d} {:>9.0f} {:>10.0f} {:>8.1f}   {:>9.0f} {:>9.0f}  (width {:.2f})'.format(
            n, E, ns_, scale, ns_ / scale, c5, c1, c1 / c5))
        print('      recall    ' + ' '.join('{:.2f}'.format(x) for x in rec))
        print('      false kept ' + ' '.join('{:.0f}'.format(x) for x in fp))
    sel = [n for n in ns if stats[n]['nsel']]
    if len(sel) >= 2:
        print('N_sel ~ n^{:.2f};  m ln(E/m) ~ n^{:.2f}'.format(
            np.polyfit(np.log(sel), np.log([stats[n]['nsel'] for n in sel]), 1)[0],
            np.polyfit(np.log(sel), np.log([stats[n]['scale'] for n in sel]), 1)[0]))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for n in ns:
        st, c = stats[n], NCOL.get(n)
        lab = 'n = {} (E = {:,})'.format(n, comb(n, 3))
        ax[0].plot(Ns, st['fvu'], 'o-', color=c, ms=4, lw=1.4, label=lab)
        ax[1].plot(Ns, st['rec'], 'o-', color=c, ms=4, lw=1.4, label=lab)
        ax[2].plot(np.array(Ns) / st['scale'], st['rec'], 'o-', color=c, ms=4, lw=1.4, label=lab)
    ax[0].set_xscale('log'); ax[0].set_yscale('log')
    ax[0].set_ylabel('test FVU'); ax[0].set_title('(a) error', fontsize=11)
    ax[1].set_xscale('log'); ax[1].set_ylabel('true triples kept / m (recall)')
    ax[1].set_title('(b) recovery of the true triples', fontsize=11)
    ax[2].set_xscale('log'); ax[2].set_ylabel('recall')
    ax[2].set_xlabel('N / (m ln(E/m))'); ax[2].set_title('(c) recall against the sparse-selection count', fontsize=11)
    for x in ax[:2]:
        x.set_xlabel('training samples N')
    for x, loc, anchor in zip(ax, ('upper right', 'center right', 'center left'), (None, (1.0, 0.45), None)):
        for sp in ('top', 'right'):
            x.spines[sp].set_visible(False)
        x.legend(fontsize=8, frameon=False, loc=loc, bbox_to_anchor=anchor)
    fig.tight_layout()
    out = a.out or os.path.splitext(a.csv)[0]
    fig.savefig(out + '.pdf', bbox_inches='tight')
    fig.savefig(out + '.png', dpi=130, bbox_inches='tight')
    print('figure: {}.pdf'.format(out))


if __name__ == '__main__':
    main()
