#!/usr/bin/env python3
"""Line B: how the number of training samples each student needs grows with problem size.

    python tools/kbody_scaling.py                                 # checkpoint/kbody/scaling.csv
    python tools/kbody_scaling.py checkpoint/kbody/scaling.csv --threshold 0.1
    python tools/kbody_scaling.py checkpoint/kbody/scaling.csv checkpoint/kbody/baselines.csv
    python tools/kbody_scaling.py checkpoint/kbody/scaling.csv checkpoint/kbody/baselines.csv checkpoint/kbody/kan.csv

For every teacher, student, number of spins n and order k: N* = the number of training samples at which the mean
test FVU (over seeds) falls below the threshold, interpolated log-log between the sampled N; "> N_max" when it is not
reached; "<= N_min" when already reached at the smallest N. Fits N* ~ n^a where at least three interpolated points
exist. Writes <csv>.pdf: N* against n, one panel per teacher
and order k; open markers with arrows = not reached within the largest N.
"""

import argparse
import csv
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


FIELDS = ['teacher', 'student', 'n', 'k', 'm', 'N', 'seed', 'steps', 'test_fvu', 'train_fvu', 'val_fvu', 'params', 'width', 'hits', 'M', 'seconds']


def read_rows(path):
    """rows of a sweep CSV as dicts; files without a header line are read with the standard columns"""
    with open(path) as f:
        first = f.readline()
        f.seek(0)
        return list(csv.DictReader(f) if first.startswith('teacher,') else csv.DictReader(f, fieldnames=FIELDS))


def save_fig(fig, path, dpi=130):
    """write the figure as PDF (for LaTeX documents) and as PNG next to it (for the README and quick viewing)"""
    base = os.path.splitext(path)[0]
    fig.savefig(base + '.pdf', bbox_inches='tight')
    fig.savefig(base + '.png', dpi=dpi, bbox_inches='tight')
STUDENTS = ['pairwise', 'pairwise_deep', 'pairwise_x4', 'pairwise_long', 'pairwise_x4_long', 'pairwise_deep_x4_long',
            'kan', 'kan_smooth', 'kan_x4_long', 'gated', 'gated_long', 'gated23_long', 'gated_local_long', 'gated_long_closed', 'gated_long_slow',
            'gated_long_closed_slow', 'random', 'wedges', 'triangles', 'mixed50', 'oracle']
LABELS = {'pairwise': 'pairwise MLP', 'pairwise_deep': 'pairwise MLP, 4 layers',
          'pairwise_x4': r'pairwise, $4\times$ parameters', 'pairwise_long': r'pairwise, $5\times$ training',
          'pairwise_x4_long': r'pairwise, $4\times$ params, $5\times$ training', 'pairwise_deep_x4_long': r'pairwise, 4 layers, $4\times$, $5\times$', 'random': 'k-body on random sets',
          'wedges': 'k-body on open stars (est. graph)', 'triangles': 'k-body on cliques (est. graph)',
          'mixed50': 'k-body, half on true groups', 'oracle': 'k-body on true groups',
          'kan': 'KAN', 'kan_smooth': 'KAN, curvature penalty', 'kan_x4_long': r'KAN, $4\times$ params, $5\times$ training',
          'gated': 'k-body on all groups, gated (search)', 'gated_long': r'gated search, $5\times$ training',
          'gated23_long': r'gated search incl. pairs, $5\times$ training',
          'gated_local_long': r'local gated search, $5\times$ training',
          'gated_long_closed': 'gated search, gates start closed', 'gated_long_slow': 'gated search, slow weights',
          'gated_long_closed_slow': 'gated search, closed + slow'}
COLORS = {'pairwise': '#2a78d6', 'pairwise_deep': '#2a78d6', 'pairwise_x4': '#7a5cc4', 'pairwise_long': '#7a5cc4',
          'pairwise_x4_long': '#4b2f8f', 'pairwise_deep_x4_long': '#4b2f8f', 'random': '#eb6834', 'wedges': '#eda100',
          'triangles': '#1baf7a', 'mixed50': '0.55', 'oracle': '0.15',
          'kan': '#c2387a', 'kan_smooth': '#c2387a', 'kan_x4_long': '#8a1f55',
          'gated': '#0f8a8a', 'gated_long': '#0f8a8a', 'gated23_long': '#06504f', 'gated_local_long': '#5bbfbf', 'gated_long_closed': '#3aa0a0', 'gated_long_slow': '#2b7f9e',
          'gated_long_closed_slow': '#174f6b'}
STYLE = {'pairwise': 'o-', 'pairwise_deep': 'o--', 'pairwise_x4': 'p-', 'pairwise_long': 'p--', 'pairwise_x4_long': 'h-',
         'pairwise_deep_x4_long': 'h--', 'random': 's-', 'wedges': 'v-', 'triangles': '^-',
         'mixed50': 'D--', 'oracle': 'D-', 'kan': '*-', 'kan_smooth': '*--', 'kan_x4_long': 'X-',
         'gated': 'P-', 'gated_long': 'P--', 'gated23_long': 'd-', 'gated_local_long': 'P:', 'gated_long_closed': 'P-.', 'gated_long_slow': 'v--', 'gated_long_closed_slow': 'v-'}


def n_star(Ns, means, thr):
    """log-log interpolated N where the mean error first falls below thr; None if never"""
    for i, (N, m) in enumerate(zip(Ns, means)):
        if m < thr:
            if i == 0:
                return -float(N)                                  # reached already at the smallest N: N* <= N
            N0, m0 = Ns[i - 1], means[i - 1]
            t = (np.log(m0) - np.log(thr)) / (np.log(m0) - np.log(m))
            return float(np.exp(np.log(N0) + t * (np.log(N) - np.log(N0))))
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('csv', nargs='*', default=[os.path.join(ROOT, 'checkpoint/kbody/scaling.csv')],
                    help='one or more sweep CSVs (e.g. scaling.csv baselines.csv)')
    ap.add_argument('--threshold', type=float, default=0.1)
    ap.add_argument('--students', nargs='+', choices=STUDENTS, default=None,
                    help='only these students (table and figure; default: all in the CSVs)')
    ap.add_argument('--out', default=None, help='figure path without extension (default: from the CSV names)')
    a = ap.parse_args()
    data = {}
    rows = [r for path in a.csv for r in read_rows(path)]
    for r in rows:
        key = (r['teacher'], r['student'], int(r.get('n') or 32), int(r.get('k') or 3))
        data.setdefault(key, {}).setdefault(int(r['N']), []).append(float(r['test_fvu']))
    order = {'hypergraph': 0, 'simplicial': 1}
    teachers = sorted({k[0] for k in data}, key=lambda t: (order.get(t, 2), t))
    ks = sorted({k[3] for k in data})
    ns = sorted({k[2] for k in data})
    students = [s for s in STUDENTS if any(k[1] == s for k in data) and (a.students is None or s in a.students)]

    res = {}
    for key, byN in data.items():
        Ns = sorted(byN)
        means = [np.mean(byN[N]) for N in Ns]
        res[key] = (n_star(Ns, means, a.threshold), max(Ns))

    for t in teachers:
        for k in ks:
            print('\n=== {} teacher, k = {}: N* (training samples for test FVU < {}) ==='.format(t, k, a.threshold))
            print('{:<36s}'.format('student \\ n') + ''.join('{:>10d}'.format(n) for n in ns) + '   N* ~ n^a')
            for s in students:
                cells, pts = [], []
                for n in ns:
                    if (t, s, n, k) not in res:
                        cells.append('{:>10s}'.format('-')); continue
                    v, Nmax = res[(t, s, n, k)]
                    if v is None:
                        cells.append('{:>10s}'.format('>{}'.format(Nmax)))
                    elif v < 0:
                        cells.append('{:>10s}'.format('<={:.0f}'.format(-v)))
                    else:
                        cells.append('{:>10.0f}'.format(v)); pts.append((n, v))
                fit = ''
                if len(pts) >= 3:
                    x, y = np.log([p[0] for p in pts]), np.log([p[1] for p in pts])
                    fit = 'a = {:.2f}'.format(np.polyfit(x, y, 1)[0])
                print('{:<36s}'.format(LABELS[s]) + ''.join(cells) + '   ' + fit)

    import matplotlib
    matplotlib.use('Agg')
    import figstyle
    figstyle.apply()
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(teachers), len(ks), figsize=(5.6 * len(ks), 4.3 * len(teachers)), squeeze=False)
    for i, t in enumerate(teachers):
        for j, k in enumerate(ks):
            ax = axes[i][j]
            for s in students:
                xs, ys, cx, cy = [], [], [], []
                for n in ns:
                    if (t, s, n, k) in res:
                        v, Nmax = res[(t, s, n, k)]
                        (xs if v else cx).append(n); (ys if v else cy).append(abs(v) if v else Nmax)
                if xs:
                    ax.plot(xs, ys, STYLE[s], color=COLORS[s], ms=6, lw=1.3, label=LABELS[s])
                if cx:
                    ax.plot(cx, cy, STYLE[s][0], color=COLORS[s], ms=7, mfc='none', mew=1.3,
                            label=None if xs else LABELS[s])
                    for x0, y0 in zip(cx, cy):
                        ax.annotate('', xy=(x0, y0 * 1.6), xytext=(x0, y0),
                                    arrowprops=dict(arrowstyle='->', color=COLORS[s], lw=1))
            ax.set_xscale('log', base=2); ax.set_yscale('log')
            ax.set_xticks(ns); ax.set_xticklabels([str(n) for n in ns])
            ax.set_xlabel(r'number of spins $n$' + (r' ($m = n/2$ true groups)' if t in order else ''))
            ax.set_ylabel('samples needed for test FVU < {}'.format(a.threshold))
            figstyle.title(ax, '({}) {} teacher, k = {}'.format('abcd'[i * len(ks) + j], t, k))
            ax.grid(axis='y', color='#e5e4df', lw=.6)
            for sp in ('top', 'right'):
                ax.spines[sp].set_visible(False)
    figstyle.suptitle(fig, 'Sample complexity against problem size (open markers: not reached within the largest N)',
                      fontsize=11)
    figstyle.finish(fig)
    # legend below the laid-out axes (anchored at the bottom of the figure, under the x labels), so that it never
    # overlaps them however many students there are; bbox_inches='tight' then includes it in the saved figure
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False, fontsize=8 * figstyle.scale(fig) if figstyle.PAPER else 9)
    out = a.out + '.pdf' if a.out else os.path.splitext(a.csv[0])[0] + ('_with_' + '_'.join(os.path.splitext(os.path.basename(c))[0]
                                                               for c in a.csv[1:]) if len(a.csv) > 1 else '') + '.pdf'
    save_fig(fig, out)
    print('\nfigure: {}'.format(out))


if __name__ == '__main__':
    main()
