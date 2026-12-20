#!/usr/bin/env python3
"""Does limiting the MLP's memorization help the gated search? (sweep mlpctrl, against fss3open and fss3)

    python tools/kbody_mlpctrl.py --out docs/figures/kbody_mlpctrl

Same three teachers (hypergraph, #1, #2) and fss3 grid at n = 48 and 64. Students:
  gated_long               first recipe (gates half open), MLP of width 64      (fss3open)
  gated_long_mlp_quarter   the same with a quarter of the MLP's parameters      (mlpctrl)
  gated_long_mlp_wd        the same with weight decay 0.1 on the MLP             (mlpctrl)
  gated_long_nomlp         the same without MLP                                  (mlpctrl)
  gated_long_closed_slow   closed recipe (gates start closed), MLP              (fss3; learning-rate factor 1 here)
  gated_long_closed_nomlp  closed recipe without MLP                             (mlpctrl)
Prints, per student and n, the x = N / (m ln(E/m)) at which the mean test FVU crosses 0.5 and 0.1 and the mean recall
and false triples at each grid point; figure: test FVU and recall against x.
"""

import argparse
import collections
import csv
import os
from math import comb, log

import numpy as np

from kbody_fss_recall import crossing

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'docs', 'data')
TEACHERS = {'hypergraph', 'hypergraph#1', 'hypergraph#2'}
STUDENTS = [('gated_long', 'kbody_fss3open.csv', 'gates open, MLP 64', '0.15', 'o-'),
            ('gated_long_mlp_quarter', 'kbody_mlpctrl.csv', 'gates open, MLP 1/4', '#d8a03a', 's-'),
            ('gated_long_mlp_wd', 'kbody_mlpctrl.csv', 'gates open, MLP weight decay 0.1', '#b04a2f', 'v-'),
            ('gated_long_nomlp', 'kbody_mlpctrl.csv', 'gates open, no MLP', '#2a5fae', 'D-'),
            ('gated_long_closed_slow', 'kbody_fss3.csv', 'gates closed, MLP 64', '0.55', 'o--'),
            ('gated_long_closed_nomlp', 'kbody_mlpctrl.csv', 'gates closed, no MLP', '#1baf7a', 'D--')]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    by = collections.defaultdict(list)
    for s, f, *_ in STUDENTS:
        path = os.path.join(DATA, f)
        if not os.path.isfile(path):
            continue
        for r in csv.DictReader(open(path)):
            if r['student'] == s and r['teacher'] in TEACHERS:
                by[(s, int(r['n']), int(r['N']))].append(r)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True)
    for j, n in enumerate((48, 64)):
        m = n // 2
        sc = m * log(comb(n, 3) / m)
        print('== n = {} (m ln(E/m) = {:.0f})'.format(n, sc))
        for s, _, lab, col, sty in STUDENTS:
            Ns = sorted(N for (ss, nn, N) in by if ss == s and nn == n)
            if not Ns:
                continue
            fvu = np.array([np.exp(np.mean([np.log(float(r['test_fvu'])) for r in by[(s, n, N)]])) for N in Ns])
            rec = np.array([np.mean([int(r['hits']) / m for r in by[(s, n, N)]]) for N in Ns])
            fal = np.array([np.mean([int(r['M']) - int(r['hits']) for r in by[(s, n, N)]]) for N in Ns])
            c5 = crossing(Ns, -np.log(fvu), -np.log(0.5))
            c1 = crossing(Ns, -np.log(fvu), -np.log(0.1))
            print('  {:<34s} FVU 0.5 at x = {:>5s}, 0.1 at x = {:>5s} | recall {} | false {}'.format(
                lab, '{:.1f}'.format(c5 / sc) if c5 else '-', '{:.1f}'.format(c1 / sc) if c1 else '-',
                ' '.join('{:.2f}'.format(v) for v in rec), ' '.join('{:.0f}'.format(v) for v in fal)))
            x = np.array(Ns) / sc
            ax[0][j].plot(x, fvu, sty, color=col, ms=4, lw=1.3, label=lab)
            ax[1][j].plot(x, rec, sty, color=col, ms=4, lw=1.3, label=lab)
        ax[0][j].set_yscale('log'); ax[0][j].set_title('n = {}: test FVU (geometric mean, 3 teachers)'.format(n),
                                                       fontsize=10)
        ax[1][j].set_title('n = {}: recall (true triples kept / m)'.format(n), fontsize=10)
        ax[1][j].set_xlabel('N / (m ln(E/m))')
        for i in (0, 1):
            ax[i][j].set_xscale('log')
            for sp in ('top', 'right'):
                ax[i][j].spines[sp].set_visible(False)
    ax[0][0].set_ylabel('test FVU'); ax[1][0].set_ylabel('recall')
    h, l = ax[0][1].get_legend_handles_labels()
    fig.tight_layout()
    fig.legend(h, l, loc='upper center', bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False, fontsize=9)
    out = a.out or os.path.join(ROOT, 'docs', 'figures', 'kbody_mlpctrl')
    fig.savefig(out + '.pdf', bbox_inches='tight')
    fig.savefig(out + '.png', dpi=130, bbox_inches='tight')
    print('figure: {}.pdf'.format(out))


if __name__ == '__main__':
    main()
