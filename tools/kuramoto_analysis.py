#!/usr/bin/env python3
"""Analysis of the Kuramoto scan (kbody/kuramoto.py, tools/kuramoto_sweep.py): learning the drift of phase
oscillators with hidden triadic couplings across the noise strength D.

    python tools/kuramoto_analysis.py docs/data/kuramoto.csv --out docs/figures/kuramoto
    python tools/kuramoto_analysis.py docs/data/kuramoto.csv docs/data/kuramoto2.csv --chains 512 ...

Prints, per teacher and D: the test FVU of every student against N and n, the samples N* at which the FVU falls
below the threshold (interpolated log-log; '> N_max' when not reached), the search's recall and false triangles, and
the share of the drift variance the pairwise student leaves unexplained. Figure: (a, b) test FVU against N at n = 64
for the pure triadic and the simplicial teacher, every student at every D; (c) N* against n for the oracle and the
search (open markers: pairwise MLP beyond the largest N); (d) recall of the search against N / (m ln(E/m)) for every
n and D.
"""

import argparse
import csv
import os
import sys
from collections import defaultdict
from math import comb, log

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'tools'))

LABEL = {'pairwise_x4_long': r'pairwise MLP ($4\times$, $5\times$)', 'pairwise_x16_long': r'pairwise MLP ($16\times$, $10\times$)',
         'pairwise_deep4': r'pairwise MLP (4 layers, $4\times$, $5\times$)', 'oracle': 'units on the true triangles',
         'gated_long_closed_slow': 'gated search', 'gated_long_closed_slow_nomlp': 'gated search, no MLP'}
STYLE = {'pairwise_x4_long': 'o-', 'pairwise_x16_long': 'o:', 'pairwise_deep4': 'o-.', 'oracle': 'D-', 'gated_long_closed_slow': 's--', 'gated_long_closed_slow_nomlp': 's:'}
FIGURE_STUDENTS = ('pairwise_x4_long', 'oracle', 'gated_long_closed_slow')   # the figure; the tables list every student
DCOL = {'inf': '#9DB4D6', '1.0': '#2A63B8', '0.7': '#1F4A8C', '0.5': '#14213D'}
DLAB = {'inf': r'$D\to\infty$', '1.0': r'$D=1$', '0.7': r'$D=0.7$', '0.5': r'$D=0.5$'}
FIGURE_DS = ('inf', '1.0', '0.5')   # the figure; the tables list every D present
TEACH = {'kuramoto': 'triadic only', 'kuramoto_pairs': 'triadic + pairwise (simplicial)'}


def dkey(v):
    return 'inf' if v == 'inf' else '{:g}'.format(float(v)) if float(v) != 1.0 else '1.0'


def crossing(Ns, f, thr):
    """N at which f (mean over seeds, as a function of N) first falls below thr, log-log interpolation"""
    Ns, f = np.asarray(Ns, float), np.asarray(f, float)
    for i in range(len(Ns)):
        if f[i] < thr:
            if i == 0:
                return Ns[0], '<='
            x0, x1, y0, y1 = np.log(Ns[i - 1]), np.log(Ns[i]), np.log(f[i - 1]), np.log(f[i])
            return float(np.exp(x0 + (np.log(thr) - y0) * (x1 - x0) / (y1 - y0))), ''
    return Ns[-1], '>'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('csv', nargs='+')
    ap.add_argument('--out', default=os.path.join(ROOT, 'docs/figures/kuramoto'))
    ap.add_argument('--threshold', type=float, default=0.1)
    ap.add_argument('--chains', type=int, default=64, help='keep the rows sampled from this many chains')
    ap.add_argument('--gamma', type=float, default=0.0, help='keep the rows with this frequency dispersion')
    ap.add_argument('--no-realizations', action='store_true', help='teacher realization 0 only (default: all, averaged)')
    ap.add_argument('--students', nargs='+', default=None, help='students to tabulate (default: all present)')
    a = ap.parse_args()
    rows = []
    for p in a.csv:
        rows += list(csv.DictReader(open(p)))
    by = defaultdict(list)
    rows = [r for r in rows if int(r.get('chains') or 64) == a.chains and float(r.get('gamma') or 0) == a.gamma]
    if a.no_realizations:
        rows = [r for r in rows if '#' not in r['teacher']]
    for r in rows:   # teacher realizations ('kuramoto#2') and training seeds are averaged together
        by[(r['teacher'].split('#')[0], r['student'], int(r['n']), dkey(r['D']), int(r['N']))].append(r)
    teachers = [t for t in TEACH if any(k[0] == t for k in by)]
    students = [s for s in LABEL if any(k[1] == s for k in by) and (a.students is None or s in a.students)]
    fig_students = [s for s in students if s in FIGURE_STUDENTS]
    ns = sorted({k[2] for k in by})
    Ds = [d for d in DCOL if any(k[3] == d for k in by)]
    fig_Ds = [d for d in Ds if d in FIGURE_DS]

    def mean(key, field='test_fvu'):
        return np.mean([float(r[field]) for r in by[key]])

    def Ns_of(t, s, n, d):
        return sorted({k[4] for k in by if k[:4] == (t, s, n, d)})

    # tables
    nstar = {}
    for t in teachers:
        for d in Ds:
            print('\n=== {} teacher, D = {} ==='.format(TEACH[t], d))
            for s in students:
                for n in ns:
                    Ns = Ns_of(t, s, n, d)
                    if not Ns:
                        continue
                    f = [mean((t, s, n, d, N)) for N in Ns]
                    x, flag = crossing(Ns, f, a.threshold)
                    nstar[(t, s, n, d)] = (x, flag)
                    extra = ''
                    if s.startswith('gated'):
                        extra = '  hits/M: ' + ' '.join('{:.0f}/{:.0f}'.format(mean((t, s, n, d, N), 'hits'),
                                                                            mean((t, s, n, d, N), 'M')) for N in Ns)
                    runs = sum(len(by[(t, s, n, d, N)]) for N in Ns)
                    print('{:24s} n={:3d}  FVU: {}  N*({}) {}{:.0f}{}  [{} runs]'.format(
                        LABEL[s], n, ' '.join('{:.3f}'.format(v) for v in f), a.threshold, flag, x, extra, runs))
            # drift variance left by the pairwise student at the largest N (its plateau)
    # power-law fits of N*
    print('\nN* ~ n^a (interpolated points only):')
    for t in teachers:
        for s in students:
            for d in Ds:
                pts = [(n, nstar[(t, s, n, d)][0]) for n in ns if (t, s, n, d) in nstar and not nstar[(t, s, n, d)][1]]
                if len(pts) >= 2:
                    x, y = np.log([p[0] for p in pts]), np.log([p[1] for p in pts])
                    print('  {:16s} {:24s} D={:4s}: a = {:.2f} ({} points)'.format(t, LABEL[s], d, np.polyfit(x, y, 1)[0], len(pts)))

    # figure
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import figstyle
    figstyle.apply()
    fig, ax = plt.subplots(2, 2, figsize=(11.5, 8.4))
    for j, t in enumerate(teachers[:2]):
        axx = ax[0][j]
        n = 64
        for s in fig_students:
            for d in fig_Ds:
                Ns = Ns_of(t, s, n, d)
                if not Ns:
                    continue
                axx.plot(Ns, [mean((t, s, n, d, N)) for N in Ns], STYLE[s], color=DCOL[d], ms=4, lw=1.2)
        axx.axhline(0.01, color='0.6', lw=0.8, ls=':')
        axx.set_xscale('log'); axx.set_yscale('log')
        axx.set_xlabel('training snapshots $N$'); axx.set_ylabel('test FVU of the drift')
        figstyle.title(axx, '({}) {}, $n = {}$'.format('ab'[j], TEACH[t], n))
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color='0.3', ls=STYLE[s][1:], marker=STYLE[s][0], ms=4, lw=1.2, label=LABEL[s])
               for s in fig_students] + [Line2D([], [], color=DCOL[d], lw=2.5, label=DLAB[d]) for d in fig_Ds]
    # (c) N* against n
    axx = ax[1][0]
    for t, mk in zip(teachers, ('-', '--')):
        for s in fig_students:
            for d in fig_Ds:
                pts = [(n,) + nstar[(t, s, n, d)] for n in ns if (t, s, n, d) in nstar]
                if not pts:
                    continue
                xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
                reached = [p[2] == '' for p in pts]
                axx.plot(np.array(xs)[reached], np.array(ys)[reached], STYLE[s][0] + mk, color=DCOL[d], ms=5, lw=1.2,
                         mfc=DCOL[d] if t == 'kuramoto' else 'white')
                for xx, yy, fl in pts:
                    if fl == '>':
                        axx.annotate('', (xx, yy * 1.6), (xx, yy), arrowprops=dict(arrowstyle='->', color=DCOL[d], lw=0.8))
                        axx.plot([xx], [yy], STYLE[s][0], color=DCOL[d], mfc='white', ms=5)
    axx.set_xscale('log'); axx.set_yscale('log')
    axx.set_xticks(ns); axx.set_xticklabels([str(v) for v in ns])
    axx.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axx.set_xlabel('number of oscillators $n$ ($m = n/2$ triangles)')
    axx.set_ylabel('$N^*$ for test FVU $< {}$'.format(a.threshold))
    figstyle.title(axx, '(c) samples needed (filled: triadic only; open: simplicial; arrows: beyond the sweep)')
    # (d) recall of the search against x
    axx = ax[1][1]
    s = 'gated_long_closed_slow'
    for t, mk in zip(teachers, ('-', '--')):
        for d in fig_Ds:
            for n, ms in zip(ns, (2.5, 3.5, 4.5, 5.5, 6.5, 7.5)):
                Ns = Ns_of(t, s, n, d)
                if not Ns:
                    continue
                m = n // 2
                sc = m * log(comb(n, 3) / m)
                axx.plot(np.array(Ns) / sc, [mean((t, s, n, d, N), 'hits') / m for N in Ns], 'o' + mk, color=DCOL[d],
                         ms=ms, lw=1.0, mfc=DCOL[d] if t == 'kuramoto' else 'white')
    axx.set_xscale('log')
    axx.set_xlabel(r'$N / (m \ln(E/m))$'); axx.set_ylabel('recall of the true triangles')
    axx.set_ylim(-0.05, 1.05)
    figstyle.title(axx, '(d) search: recall (marker size: $n$ = {})'.format(', '.join(str(v) for v in ns)))
    figstyle.finish(fig)
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 0.0), ncol=len(handles), frameon=False,
               fontsize=8 * figstyle.scale(fig))
    fig.savefig(a.out + '.pdf', bbox_inches='tight')
    fig.savefig(a.out + '.png', dpi=150, bbox_inches='tight')
    print('\nwrote', a.out + '.pdf')


if __name__ == '__main__':
    main()
