"""Three thresholds of group identification against n (spin hypergraph teacher, k = 3, m = n/2):

  screen   rank every candidate triple by |correlation| of its spin product with the target (training split);
  rank     rank them by the size of the gated search's units, |w| sigmoid(log_alpha), after training;
  close    the gates the search keeps open (hard-concrete, L0 penalty), as in the selection-threshold sweeps.

For each, the precision among the top m (screen, rank) or among the kept gates (close), and whether all m true
groups are found. Sample sizes are multiples of m ln E. The screen has a simple estimate: a true group
(correlation 1/sqrt(m)) beats the largest of E false ones (noise sqrt(2 ln E / N_train)) and the smallest of m true
ones keeps its sign when N_train > m (sqrt(2 ln E) + sqrt(2 ln m))^2.

    python tools/ho_thresholds.py --ns 16,24,32 --seeds 2       # -> docs/data/ho_thresholds.csv (appends)
"""
import argparse
import csv
import itertools
import json
import math
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from kbody.teacher import Teacher                                    # noqa: E402
from kbody.train import run                                          # noqa: E402


def topm(S, is_true, m):
    return float(is_true[np.argsort(-S)[:m]].mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ns', default='16,24,32')
    ap.add_argument('--mults', default='1,2,4,8,16,32,64', help='N in units of m ln E')
    ap.add_argument('--seeds', type=int, default=2)
    ap.add_argument('--out', default=os.path.join(ROOT, 'docs/data/ho_thresholds.csv'))
    ap.add_argument('--no_gated', action='store_true')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--student', default='gated', help="'gated_long' (5x training) is the recipe of the selection-"
                    "threshold sweeps (fss3open)")
    a = ap.parse_args()
    torch.set_num_threads(1)
    done = set()
    if os.path.exists(a.out):
        done = {(int(r['n']), int(r['N']), int(r['seed']), r.get('student', 'gated'))
                for r in csv.DictReader(open(a.out))}
    for n in map(int, a.ns.split(',')):
        m = n // 2
        T = Teacher(n=n, k=3, m=m, kind='hypergraph', noise=0.1, seed=0)
        cand = np.array(list(itertools.combinations(range(n), 3)))
        E = len(cand)
        true = {tuple(sorted(g)) for g in T.groups.tolist()}
        is_true = np.array([tuple(c) in true for c in cand.tolist()])
        base = m * math.log(E)
        for mult in map(float, a.mults.split(',')):
            N = int(round(mult * base))
            for seed in range(a.seeds):
                if (n, N, seed, a.student) in done:
                    continue
                s, y = T.sample(N, seed=1000 + seed)
                tr = np.random.default_rng([seed, 4]).permutation(N)[max(N // 5, 20):]
                yc = y[tr] - y[tr].mean()
                st = s[tr]
                S = np.concatenate([np.abs(np.prod(st[:, cand[i:i + 20000]], axis=2).T @ yc)
                                    for i in range(0, len(cand), 20000)])     # chunked: n = 128 is 80 GB at once
                row = dict(n=n, m=m, E=E, N=N, mult=mult, seed=seed, student=a.student, screen=topm(S, is_true, m))
                if not a.no_gated:
                    r = run('hypergraph', a.student, N, seed, n=n, m=m, return_model=True, device=a.device)
                    model = r['model']
                    assert np.array_equal(model.H.cpu().numpy(), cand)
                    la = model.log_alpha.detach().cpu().numpy()
                    size = np.abs(model.w.detach().cpu().numpy()) / (1 + np.exp(-la))
                    row.update(rank=topm(size, is_true, m), kept=r['M'], hits=r['hits'],
                               close=r['hits'] / max(1, r['M']) if r['M'] else 0.0,
                               close_exact=int(r['hits'] == m and r['M'] == m), test_fvu=r['test_fvu'],
                               seconds=r['seconds'])
                print(json.dumps(row), flush=True)
                new = not os.path.exists(a.out)
                with open(a.out, 'a', newline='') as fh:
                    w = csv.DictWriter(fh, fieldnames=list(row))
                    if new:
                        w.writeheader()
                    w.writerow(row)


if __name__ == '__main__':
    main()
