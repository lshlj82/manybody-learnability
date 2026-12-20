#!/usr/bin/env python3
"""The gated search without MLP (sweeps nomlp_low and mlpctrl): where is its threshold?

    python tools/kbody_nomlp.py --out docs/figures/kbody_nomlp

Students gated_long_nomlp (gates half open) and gated_long_closed_nomlp (gates closed), n = 32, 48, 64, three teachers;
at n = 96 and 128 (sweep nomlp_big, five teachers) the closed recipe with the candidates' rate scaled by sqrt(E_REF / E),
which trains there (gated_long_closed_slow_nomlp);
x = N / (m ln(E/m)) from 2.6 to 41. Prints, per student and n, the x at which the mean recall (closed gates) and the
mean test FVU cross 1/2 and 0.1, and the comparisons with the selection criterion (x = 2.5 ln E / ln(E/m), about 3.7) and with
N / (m (ln E)^2). Figure: recall (gates closed) and test FVU (both) against x; dotted: the selection criterion.
"""

import argparse
import csv
import os
from math import comb, log

import numpy as np

from kbody_fss_recall import NCOL, crossing

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'docs', 'data')
NCOL = {16: '#b0dd2f', 32: '#5ec962', 48: '#1f9f88', 64: '#2a788e', 96: '#3c4f8a', 128: '#481769'}   # = figstyle.SIZE_COLORS
SLOW = {96: 'gated_long_closed_slow_nomlp', 128: 'gated_long_closed_slow_nomlp'}   # the rate that trains there


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=None)
    ap.add_argument('--column', action='store_true', help='one-column version for the manuscript (search_nomlp): '
                    'the two panels stacked, at the size at which it is printed')
    a = ap.parse_args()
    XLAB = r'$N / [m \ln(E/m)]$' if a.column else r'$N / (m \ln(E/m))$'
    rows = [r for f in ('kbody_nomlp_low.csv', 'kbody_mlpctrl.csv', 'kbody_nomlp_big.csv') for r in csv.DictReader(open(os.path.join(DATA, f)))]
    import matplotlib
    matplotlib.use('Agg')
    import figstyle
    figstyle.apply()
    import matplotlib.pyplot as plt
    import matplotlib.ticker
    fig, ax = plt.subplots(2, 1, figsize=(3.4, 4.6)) if a.column else plt.subplots(1, 2, figsize=(11, 4.2))
    for st, sty, lab in (('gated_long_closed_nomlp', 'o-', 'closed' if figstyle.PAPER else 'gates closed'), ('gated_long_nomlp', 's--', 'open' if figstyle.PAPER else 'gates open')):
        print(lab + ', no MLP')
        for n in (32, 48, 64, 96, 128):
            m, E = n // 2, comb(n, 3)
            sc = m * log(E / m)
            s_ = SLOW.get(n, st) if st == 'gated_long_closed_nomlp' else st
            Ns = sorted({int(r['N']) for r in rows if r['student'] == s_ and int(r['n']) == n})
            if not Ns:
                continue
            sel = {N: [r for r in rows if r['student'] == s_ and int(r['n']) == n and int(r['N']) == N] for N in Ns}
            rec = np.array([np.mean([int(r['hits']) / m for r in sel[N]]) for N in Ns])
            fvu = np.array([np.exp(np.mean([np.log(float(r['test_fvu'])) for r in sel[N]])) for N in Ns])
            xr = crossing(Ns, rec, 0.5) if st == 'gated_long_closed_nomlp' else None
            x5, x1 = crossing(Ns, -np.log(fvu), -np.log(0.5)), crossing(Ns, -np.log(fvu), -np.log(0.1))
            ref = xr or x5                     # recall 1/2 where available (gates closed), else FVU 1/2
            print('  n = {}: recall 1/2 at x = {}, FVU 0.5 at x = {}, 0.1 at x = {}; selection criterion x = {:.1f}; '
                  'N_sel / (m (ln E)^2) = {:.2f}'.format(
                      n, '{:.1f}'.format(xr / sc) if xr else '-', '{:.1f}'.format(x5 / sc) if x5 else '-',
                      '{:.1f}'.format(x1 / sc) if x1 else '-', 2.5 * log(E) / log(E / m), ref / (m * log(E) ** 2)))
            x = np.array(Ns) / sc
            if st == 'gated_long_closed_nomlp':
                ax[0].plot(x, rec, sty, color=NCOL[n], ms=4, lw=1.3,
                           label=r'$n = {}${}'.format(n, ('*' if figstyle.PAPER else r' (rate $\times\,{:.2f}$)'.format((41664 / E) ** 0.5)) if n in SLOW else ''))
            ax[1].plot(x, fvu, sty, color=NCOL[n], ms=4, lw=1.3, label=r'$n = {}$, {}'.format(n, lab))
    for x in ax:
        x.axvline(3.7, color='0.5', lw=0.9, ls=':')
        x.set_xscale('log'); x.set_xlabel(XLAB)
        x.set_xticks([2, 5, 10, 20, 50]); x.set_xticklabels(['2', '5', '10', '20', '50'])
        x.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        for sp in ('top', 'right'):
            x.spines[sp].set_visible(False)
    ax[0].text(3.9, 0.42 if figstyle.PAPER else 0.9, 'selection\ncriterion', fontsize=8, color='0.4')
    ax[0].set_ylabel('recall'); figstyle.title(ax[0], '(a) no MLP, gates closed: recall')
    ax[1].set_yscale('log'); ax[1].set_ylabel('test FVU (geometric mean)')
    figstyle.title(ax[1], '(b) no MLP: error (solid: gates closed, dashed: open)')
    if a.column:      # (b): one entry per size and one per line style, so that the legend stays small
        from matplotlib.lines import Line2D
        ax[0].legend(fontsize=7, loc='lower right', frameon=False, handlelength=1.6)
        h = [Line2D([], [], color=NCOL[n], lw=1.3, label=r'$n={}$'.format(n)) for n in (32, 48, 64, 96, 128)]
        h += [Line2D([], [], color='0.4', marker='o', ms=3, lw=1.1, label='closed'),
              Line2D([], [], color='0.4', marker='s', ms=3, lw=1.1, ls='--', label='half open')]
        ax[1].legend(handles=h, fontsize=7, loc='lower left', frameon=False, ncol=2, handlelength=1.6)
        figstyle.finish(fig, textwidth=3.4)
    else:
        figstyle.legend(ax[0], fontsize=8, loc='upper left', frameon=True, framealpha=1, edgecolor='none')
        figstyle.legend(ax[1], fontsize=7, loc='lower left', frameon=True, framealpha=1, edgecolor='none')
        figstyle.finish(fig)
    out = a.out or os.path.join(ROOT, 'docs', 'figures', 'kbody_nomlp')
    fig.savefig(out + '.pdf', bbox_inches='tight')
    fig.savefig(out + '.png', dpi=130, bbox_inches='tight')
    print('figure: {}.pdf'.format(out))


if __name__ == '__main__':
    main()
