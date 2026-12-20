#!/usr/bin/env python3
"""More seeds for the contrast W of the registered test on ImageNet 32x32 (docs/imagenet32_more.md): three-body
networks against the pairwise network of their width, seeds 4-6 (docs/data/in32_test24.jsonl) and the new seeds
(docs/data/in32_test24_more_*.jsonl, or the files given).

    python tools/in32_more_analysis.py [files of the new seeds]
"""
import collections
import glob
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from in32_test_analysis import MARGIN, ROOT, load  # noqa: E402


def per_graph(runs, graphs, seeds):
    """W and P of every graph, averaged over the seeds."""
    W = np.array([np.mean([0.5 * (runs[(g, 'tri')][s] + runs[(g, 'rand')][s]) - runs[(g, 'narrow')][s] for s in seeds])
                  for g in graphs])
    P = np.array([np.mean([runs[(g, 'tri')][s] - runs[(g, 'rand')][s] for s in seeds]) for g in graphs])
    return W, P


def line(name, d):
    n = len(d)
    m, se = d.mean(), d.std(ddof=1) / np.sqrt(n)
    lo, hi = stats.t.interval(0.95, n - 1, loc=m, scale=se)
    tost = max(stats.t.sf((m + MARGIN) / se, n - 1), stats.t.cdf((m - MARGIN) / se, n - 1))
    print('{:<40s} {:+.3f} +- {:.3f}  [{:+.3f}, {:+.3f}]  t-test p = {:.3g}  TOST p = {:.3g}'.format(
        name, m, se, lo, hi, stats.ttest_1samp(d, 0).pvalue, tost))
    return m, se, lo, hi, tost


def main():
    old = load(os.path.join(ROOT, 'docs/data/in32_test24.jsonl'))
    files = sys.argv[1:] or sorted(glob.glob(os.path.join(ROOT, 'docs/data/in32_test24_more*.jsonl')))
    graphs = sorted({g for g, _ in old})
    runs = collections.defaultdict(dict)
    for k, v in old.items():
        runs[k].update(v)
    new_seeds, by_file = [], {}
    for f in files:
        r = load(f)
        seeds = sorted({s for v in r.values() for s in v})
        done = [s for s in seeds if all(s in r.get((g, v), {}) for g in graphs for v in ('tri', 'rand', 'narrow'))]
        print('{}: seeds {} ({} complete on the 24 graphs), {} runs'.format(os.path.basename(f), seeds, done,
                                                                            sum(len(v) for v in r.values())))
        for k, v in r.items():
            runs[k].update({s: e for s, e in v.items() if s in done})
        new_seeds += done
        by_file[os.path.basename(f)] = done
    if not new_seeds:
        print('no complete new seed: nothing to analyse')
        return
    print('\nW = three-body - narrow pairwise (percentage points, paired over the 24 graphs)')
    line('seeds 4-6 (registered test)', per_graph(runs, graphs, [4, 5, 6])[0])
    for f, seeds in by_file.items():
        if seeds:
            line('seeds {} ({})'.format(seeds, f.replace('in32_test24_more_', '').replace('.jsonl', '')), per_graph(runs, graphs, seeds)[0])
    line('new seeds {} alone'.format(new_seeds), per_graph(runs, graphs, new_seeds)[0])
    allseeds = [4, 5, 6] + new_seeds
    W, P = per_graph(runs, graphs, allseeds)
    m, se, lo, hi, tost = line('all seeds {}'.format(allseeds), W)
    verdict = [t for c, t in ((tost < 0.05, 'no effect beyond the margin of 0.15'), (hi < 0, 'a small effect of the terms')) if c]
    print('   -> ' + (' and '.join(verdict) if verdict else 'inconclusive')
          + ('; BELOW -0.15: the statement of the paper is refuted' if hi < -MARGIN else ''))
    w = np.array([1 / 0.038 ** 2, 1 / se ** 2])
    pm, ps = (w * np.array([-0.071, m])).sum() / w.sum(), 1 / np.sqrt(w.sum())
    print('with CIFAR-10 (-0.071 +- 0.038), inverse-variance weighted: {:+.3f} +- {:.3f}  [{:+.3f}, {:+.3f}]'.format(
        pm, ps, pm - 1.96 * ps, pm + 1.96 * ps))
    print('\nP = triangles - random triples')
    line('all seeds {}'.format(allseeds), P)


if __name__ == '__main__':
    main()
