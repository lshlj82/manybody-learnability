#!/usr/bin/env python3
"""The width follow-up on the larger ImageNet 32x32 set (docs/imagenet32_width.md): the gain of the narrow pairwise
network, G = e(narrow pairwise) - e(pairwise) per graph, with all training images of each class (G_big) against the
registered test with 500 images per class (G_small, docs/data/in32_test24.jsonl).

    python tools/in32_width_analysis.py [docs/data/in32_width_big.jsonl ...]

Several files (the registered run and its repetitions on other machines) are analysed one after the other; at the
end the per-graph G_big of the files are compared.
"""
import collections
import json
import os
import re
import sys

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MARGIN = 0.15


def load(path):
    runs = collections.defaultdict(dict)
    secs = []
    for line in open(path):
        r = json.loads(line)
        if r['order'] != 1:
            continue
        g = re.search(r'_(s[0-9.]+_p[0-9.]+_g\d+)_ho_', r['cfg']).group(1)
        runs[(g, 'narrow' if '_pairwise_w' in r['cfg'] else 'pairwise')][r['seed']] = r['test_err']
        secs.append(r.get('seconds', np.nan))
    return runs, secs


def gain(runs, graphs):
    return np.array([np.mean(list(runs[(g, 'narrow')].values())) - np.mean(list(runs[(g, 'pairwise')].values()))
                     for g in graphs])


def line(name, d):
    n = len(d)
    m, se = d.mean(), d.std(ddof=1) / np.sqrt(n)
    lo, hi = stats.t.interval(0.95, n - 1, loc=m, scale=se)
    print('{:<30s} {:+.3f} +- {:.3f}  [{:+.3f}, {:+.3f}]'.format(name, m, se, lo, hi), end='')
    return m, se, lo, hi, n


def main():
    paths = sys.argv[1:] or [os.path.join(ROOT, 'docs/data/in32_width_big.jsonl')]
    small, _ = load(os.path.join(ROOT, 'docs/data/in32_test24.jsonl'))
    big = {}
    for path in paths:
        runs, secs = load(path)
        graphs = sorted({g for g, _ in runs})
        counts = collections.Counter(len(runs[(g, v)]) for g in graphs for v in ('pairwise', 'narrow'))
        print('== {}: {} graphs, runs per graph and network {}, {:.1f} min per run'.format(
            os.path.basename(path), len(graphs), dict(counts), np.nanmean(secs) / 60))
        if len(graphs) != 24 or set(counts) != {2}:
            print('   incomplete: not analysed\n')
            continue
        for v in ('pairwise', 'narrow'):
            e = [np.mean(list(runs[(g, v)].values())) for g in graphs]
            sd = np.mean([np.std(list(runs[(g, v)].values()), ddof=1) for g in graphs])
            print('   mean test error, {:<8s} {:.2f}%  (seed-to-seed SD of a run {:.2f})'.format(v, np.mean(e), sd))
        Gs, Gb = gain(small, graphs), gain(runs, graphs)
        big[os.path.basename(path)] = (graphs, Gb)
        line('   G_small (500 per class)', Gs); print()
        m, se, lo, hi, n = line('   G_big (all images)', Gb)
        tost = max(stats.t.sf((m + MARGIN) / se, n - 1), stats.t.cdf((m - MARGIN) / se, n - 1))
        print('  t-test p = {:.3g}, TOST(+-{}) p = {:.3g}'.format(stats.ttest_1samp(Gb, 0).pvalue, MARGIN, tost))
        m, se, lo, hi, n = line('   G_big - G_small', Gb - Gs)
        p = stats.t.sf(m / se, n - 1)
        print('  one-sided p = {:.3g}'.format(p))
        if p < 0.05:
            verdict = 'predicted outcome: the gain shrinks'
        elif hi < 0.10 and stats.t.interval(0.95, n - 1, loc=Gb.mean(), scale=Gb.std(ddof=1) / np.sqrt(n))[1] < 0:
            verdict = 'refuted: the narrow network gains as much with more data'
        else:
            verdict = 'neither confirmed nor refuted'
        print('   -> ' + verdict + '\n')
    names = list(big)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = big[names[i]][1], big[names[j]][1]
            print('per-graph G_big, {} against {}: Pearson r = {:+.2f}, mean difference {:+.3f} +- {:.3f}'.format(
                names[i], names[j], np.corrcoef(a, b)[0, 1], (a - b).mean(), (a - b).std(ddof=1) / np.sqrt(len(a))))
    if len(names) > 1:
        pooled = np.mean([big[k][1] for k in names], axis=0)
        print('mean over the {} files, per graph (not independent tests: same graphs and seeds):'.format(len(names)))
        line('   G_big', pooled); print()
        line('   G_big - G_small', pooled - gain(small, big[names[0]][0])); print()


if __name__ == '__main__':
    main()
