#!/usr/bin/env python3
"""The registered test on ImageNet 32x32 (docs/imagenet32_test.md): tables of the contrasts D (three-body against
pairwise), W (three-body against the narrow pairwise network) and P (triangles against random triples).

    python tools/in32_test_analysis.py [docs/data/in32_test24.jsonl]
"""
import collections
import csv
import json
import os
import re
import sys

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MARGIN = 0.15
PILOT = ('s0.125000_p0.006443_g28', 's0.126496_p0.078925_g7', 's0.129515_p0.163768_g5',
         's0.125000_p0.382826_g27')                 # the four graphs of the descriptive check


def load(path):
    runs = collections.defaultdict(dict)
    for line in open(path):
        r = json.loads(line)
        g = re.search(r'_(s[0-9.]+_p[0-9.]+_g\d+)_ho_', r['cfg']).group(1)
        if '_pairwise_w' in r['cfg']:
            v = 'narrow'
        elif r['order'] == 1:
            v = 'pairwise'
        else:
            v = re.search(r'_ho_([a-z]+)_', r['cfg']).group(1)
        runs[(g, v)][r['seed']] = r['test_err']
    return runs


def contrast(name, d):
    n = len(d)
    m, se = d.mean(), d.std(ddof=1) / np.sqrt(n)
    lo, hi = stats.t.interval(0.95, n - 1, loc=m, scale=se)
    p = stats.ttest_1samp(d, 0).pvalue
    tost = max(stats.t.sf((m + MARGIN) / se, n - 1), stats.t.cdf((m - MARGIN) / se, n - 1))
    print('{:<34s} {:+.3f}  [{:+.3f}, {:+.3f}]  t-test p = {:.3g}  TOST p = {:.3g}  (n = {})'.format(name, m, lo, hi, p, tost, n))
    return m, lo, hi, p, tost


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, 'docs/data/in32_test24.jsonl')
    runs = load(path)
    graphs = sorted({g for g, _ in runs})
    variants = ('pairwise', 'tri', 'rand', 'narrow')
    counts = collections.Counter(len(runs[(g, v)]) for g in graphs for v in variants)
    print('{} graphs, runs per graph and variant: {}'.format(len(graphs), dict(counts)))
    mean = {(g, v): np.mean(list(runs[(g, v)].values())) for g in graphs for v in variants}
    sd = np.mean([np.std(list(runs[(g, v)].values()), ddof=1) for g in graphs for v in variants])
    print('mean test error (%): ' + ', '.join('{} {:.2f}'.format(v, np.mean([mean[(g, v)] for g in graphs])) for v in variants))
    print('seed-to-seed standard deviation of a run: {:.2f} points\n'.format(sd))
    C = {}
    for r in csv.DictReader(open(os.path.join(ROOT, 'docs/data/ho_deg8x24_summary.csv'))):
        C['s{:.6f}_p{:.6f}_g{}'.format(float(r['sparsity']), float(r['p']), r['graph_seed'])] = float(r['C'])

    def arr(f, gs=graphs):
        return np.array([f(g) for g in gs])
    three = lambda g: 0.5 * (mean[(g, 'tri')] + mean[(g, 'rand')])
    print('contrast (percentage points)        mean   95% CI              paired over graphs')
    D = arr(lambda g: three(g) - mean[(g, 'pairwise')])
    contrast('D  three-body - pairwise', D)
    contrast('W  three-body - narrow pairwise', arr(lambda g: three(g) - mean[(g, 'narrow')]))
    contrast('P  triangles - random', arr(lambda g: mean[(g, 'tri')] - mean[(g, 'rand')]))
    print('\nreported without a decision')
    contrast('triangles - pairwise', arr(lambda g: mean[(g, 'tri')] - mean[(g, 'pairwise')]))
    contrast('random - pairwise', arr(lambda g: mean[(g, 'rand')] - mean[(g, 'pairwise')]))
    contrast('narrow pairwise - pairwise', arr(lambda g: mean[(g, 'narrow')] - mean[(g, 'pairwise')]))
    if all(g in C for g in graphs):
        rho, p = stats.spearmanr([C[g] for g in graphs], D)
        print('Spearman correlation of D with clustering: {:+.2f} (p = {:.2f})'.format(rho, p))
    rest = [g for g in graphs if g not in PILOT]
    print('\nthe {} graphs not used in the descriptive check'.format(len(rest)))
    contrast('D  three-body - pairwise', arr(lambda g: three(g) - mean[(g, 'pairwise')], rest))
    contrast('W  three-body - narrow pairwise', arr(lambda g: three(g) - mean[(g, 'narrow')], rest))
    contrast('P  triangles - random', arr(lambda g: mean[(g, 'tri')] - mean[(g, 'rand')], rest))


if __name__ == '__main__':
    main()
