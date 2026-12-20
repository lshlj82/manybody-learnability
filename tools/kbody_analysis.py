#!/usr/bin/env python3
"""Analyze a Line A sweep: test error against training-set size for each teacher and student.

    python tools/kbody_analysis.py                                # checkpoint/kbody/pilot.csv
    python tools/kbody_analysis.py checkpoint/kbody/pilot.csv
    python tools/kbody_analysis.py checkpoint/kbody/scaling.csv --n 64 --k 4     # one (n, k) of a scaling sweep

Prints, per teacher, the mean test FVU (fraction of variance unexplained; noise floor ~0.01) of each student at each
N, the number of planted groups each placement found, and the smallest N at which each student reaches FVU < 0.1
(sample complexity). Writes <csv>.pdf next to the CSV.
"""

import csv
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def save_fig(fig, path, dpi=130):
    """write the figure as PDF (for LaTeX documents) and as PNG next to it (for the README and quick viewing)"""
    base = os.path.splitext(path)[0]
    fig.savefig(base + '.pdf', bbox_inches='tight')
    fig.savefig(base + '.png', dpi=dpi, bbox_inches='tight')
ORDER = ['pairwise', 'pairwise_deep', 'random', 'wedges', 'triangles', 'mixed50', 'oracle']
LABELS = {'pairwise': 'pairwise MLP', 'pairwise_deep': 'pairwise MLP, 4 layers', 'random': '3-body on random triples',
          'wedges': '3-body on open wedges (est. graph)', 'triangles': '3-body on triangles (est. graph)',
          'mixed50': '3-body, half on true groups', 'oracle': '3-body on true groups'}
COLORS = {'pairwise': '#2a78d6', 'pairwise_deep': '#2a78d6', 'random': '#eb6834', 'wedges': '#eda100',
          'triangles': '#1baf7a', 'mixed50': '0.55', 'oracle': '0.15'}
STYLE = {'pairwise': 'o-', 'pairwise_deep': 'o--', 'random': 's-', 'wedges': 'v-', 'triangles': '^-',
         'mixed50': 'D--', 'oracle': 'D-'}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('csv', nargs='?', default=os.path.join(ROOT, 'checkpoint/kbody/pilot.csv'))
    ap.add_argument('--n', type=int, default=32)
    ap.add_argument('--k', type=int, default=3)
    a = ap.parse_args()
    path = a.csv
    rows = [r for r in csv.DictReader(open(path))
            if int(r.get('n') or 32) == a.n and int(r.get('k') or 3) == a.k]
    data = {}
    for r in rows:
        data.setdefault((r['teacher'], r['student'], int(r['N'])), []).append(
            (float(r['test_fvu']), float(r['train_fvu']), int(r['hits']), int(r['M'])))
    teachers = [t for t in ('hypergraph', 'simplicial') if any(k[0] == t for k in data)]
    Ns = sorted({k[2] for k in data})

    for t in teachers:
        students = [s for s in ORDER if any(k[:2] == (t, s) for k in data)]
        print('\n=== {} teacher: test FVU (mean over seeds; noise floor ~0.01) ==='.format(t))
        print('{:<34s}'.format('student \\ N') + ''.join('{:>8d}'.format(N) for N in Ns) + '   N for FVU<0.1')
        for s in students:
            means = [np.mean([x[0] for x in data[(t, s, N)]]) if (t, s, N) in data else np.nan for N in Ns]
            reach = next((N for N, m in zip(Ns, means) if m < 0.1), None)
            print('{:<34s}'.format(LABELS[s]) + ''.join('{:>8.3f}'.format(m) for m in means) +
                  '   {}'.format(reach if reach else '> {}'.format(Ns[-1])))
        print('true groups found by the placement (of M):')
        for s in students:
            if s in ('pairwise', 'pairwise_deep'):
                continue
            hits = [np.mean([x[2] for x in data[(t, s, N)]]) if (t, s, N) in data else np.nan for N in Ns]
            M = data[next(k for k in data if k[:2] == (t, s))][0][3]
            print('  {:<32s}'.format(LABELS[s]) + ''.join('{:>8.1f}'.format(h) for h in hits) + '   (M = {})'.format(M))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(teachers), figsize=(6.2 * len(teachers), 4.6), squeeze=False)
    for ax, t in zip(axes[0], teachers):
        for s in [s for s in ORDER if any(k[:2] == (t, s) for k in data)]:
            pts = [(N, np.mean([x[0] for x in data[(t, s, N)]]),
                    np.std([x[0] for x in data[(t, s, N)]], ddof=1) / np.sqrt(len(data[(t, s, N)]))
                    if len(data[(t, s, N)]) > 1 else 0) for N in Ns if (t, s, N) in data]
            x, m, e = map(np.array, zip(*pts))
            ax.errorbar(x, np.clip(m, 1e-3, None), yerr=e, fmt=STYLE[s], color=COLORS[s], ms=5, lw=1.3, capsize=2,
                        label=LABELS[s])
        ax.set_xscale('log'); ax.set_yscale('log')
        ax.axhline(0.1, color='0.7', lw=0.8, ls=':')
        ax.set_xlabel('training samples N'); ax.set_ylabel('test error (fraction of variance unexplained)')
        ax.set_title('{} teacher'.format(t), fontsize=11)
        ax.grid(axis='y', color='#e5e4df', lw=.6)
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=4, frameon=False, fontsize=9)
    m = rows[0].get('m') or 16
    fig.suptitle('Planted {}-body teacher (n = {} spins, m = {} groups): students with equal parameter counts'.format(
        a.k, a.n, m), fontsize=11)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    out = os.path.splitext(path)[0] + ('' if (a.n, a.k) == (32, 3) else '_n{}_k{}'.format(a.n, a.k)) + '.pdf'
    save_fig(fig, out)
    print('\nfigure: {}'.format(os.path.relpath(out, ROOT)))


if __name__ == '__main__':
    main()
