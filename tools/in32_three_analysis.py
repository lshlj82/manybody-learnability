#!/usr/bin/env python3
"""The registered test on the larger ImageNet 32x32 set (docs/imagenet32_three.md): the contrasts D, W and P from
the runs of one machine (several result files are merged), and their comparison with the registered test on the
smaller set (docs/data/in32_test24.jsonl).

    python tools/in32_three_analysis.py docs/data/in32_width_big_node26.jsonl docs/data/in32_three_big_node26.jsonl
"""
import collections
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from in32_test_analysis import MARGIN, ROOT, load  # noqa: E402

VARIANTS = ('pairwise', 'tri', 'rand', 'narrow')


def contrasts(runs, graphs):
    m = {(g, v): np.mean(list(runs[(g, v)].values())) for g in graphs for v in VARIANTS}
    three = np.array([0.5 * (m[(g, 'tri')] + m[(g, 'rand')]) for g in graphs])
    pw, na = (np.array([m[(g, v)] for g in graphs]) for v in ('pairwise', 'narrow'))
    P = np.array([m[(g, 'tri')] - m[(g, 'rand')] for g in graphs])
    return dict(D=three - pw, W=three - na, P=P, G=na - pw), m


def line(name, d, tost=True):
    n = len(d)
    m, se = d.mean(), d.std(ddof=1) / np.sqrt(n)
    lo, hi = stats.t.interval(0.95, n - 1, loc=m, scale=se)
    s = '{:<36s} {:+.3f} +- {:.3f}  [{:+.3f}, {:+.3f}]  t-test p = {:.3g}'.format(name, m, se, lo, hi, stats.ttest_1samp(d, 0).pvalue)
    if tost:
        s += '  TOST p = {:.3g}'.format(max(stats.t.sf((m + MARGIN) / se, n - 1), stats.t.cdf((m - MARGIN) / se, n - 1)))
    print(s)
    return m, se, lo, hi


def main():
    runs = collections.defaultdict(dict)
    for path in sys.argv[1:]:
        for k, v in load(path).items():
            runs[k].update(v)
    graphs = sorted({g for g, _ in runs})
    counts = {v: collections.Counter(len(runs[(g, v)]) for g in graphs) for v in VARIANTS}
    print('{} graphs; seeds per graph: {}'.format(len(graphs), {v: dict(c) for v, c in counts.items()}))
    if len(graphs) != 24 or any(set(c) != {3} for c in counts.values()):
        print('incomplete (24 graphs and 3 seeds of every variant are needed): not analysed')
        return
    big, m = contrasts(runs, graphs)
    small, _ = contrasts(load(os.path.join(ROOT, 'docs/data/in32_test24.jsonl')), graphs)
    print('mean test error (%): ' + ', '.join('{} {:.2f}'.format(v, np.mean([m[(g, v)] for g in graphs])) for v in VARIANTS))
    print('\nlarger set (percentage points, paired over the graphs)')
    D = line('D  three-body - pairwise', big['D'])
    W = line('W  three-body - narrow pairwise', big['W'])
    line('P  triangles - random', big['P'])
    line('   narrow pairwise - pairwise', big['G'])
    print('\nchange from the smaller set')
    dd = big['D'] - small['D']
    line('D_big - D_small', dd, tost=False)
    pd = stats.t.sf(dd.mean() / (dd.std(ddof=1) / np.sqrt(len(dd))), len(dd) - 1)
    print('   one-sided p = {:.3g}'.format(pd))
    line('W_big - W_small', big['W'] - small['W'], tost=False)
    print('\ndecisions (docs/imagenet32_three.md)')
    print('   D: ' + ('predicted: a loss at equal FLOPs' if D[2] > 0 else 'refuted: the gain at equal FLOPs persists' if D[3] < 0
                       else 'neither a loss nor a gain') + ('; D_big - D_small > 0' if pd < 0.05 else '; change not significant'))
    n = len(graphs)
    tw = max(stats.t.sf((W[0] + MARGIN) / W[1], n - 1), stats.t.cdf((W[0] - MARGIN) / W[1], n - 1))
    print('   W: ' + ('term: the products help at equal width' if W[3] < 0 else 'width: no effect of the terms' if tw < 0.05
                       else 'inconclusive') + ('; BELOW -0.15: the statement of the paper is refuted' if W[3] < -MARGIN else ''))
    ws = small['W']
    est = [(-0.071, 0.038), (ws.mean(), ws.std(ddof=1) / np.sqrt(len(ws))), (W[0], W[1])]
    w = np.array([1 / s ** 2 for _, s in est])
    mean, se = (w * np.array([e for e, _ in est])).sum() / w.sum(), 1 / np.sqrt(w.sum())
    print('\nW over the three conditions (CIFAR-10, 500 per class, all images), inverse-variance weighted: '
          '{:+.3f} +- {:.3f}  [{:+.3f}, {:+.3f}]'.format(mean, se, mean - 1.96 * se, mean + 1.96 * se))
    import csv
    C = {}
    for r in csv.DictReader(open(os.path.join(ROOT, 'docs/data/ho_deg8x24_summary.csv'))):
        C['s{:.6f}_p{:.6f}_g{}'.format(float(r['sparsity']), float(r['p']), r['graph_seed'])] = float(r['C'])
    if all(g in C for g in graphs):
        rho, p = stats.spearmanr([C[g] for g in graphs], big['D'])
        print('Spearman correlation of D with clustering: {:+.2f} (p = {:.2f})'.format(rho, p))


if __name__ == '__main__':
    main()
