"""Baseline for reading the groups: rank every candidate triple by |correlation| of its spin product with the
target on the training split (as run() makes it), the statistic a gated unit starts from. Same teacher and metrics as
tools/ho_weight_readout.py and tools/ho_weight_vs_gated.py.

    python tools/ho_weight_screen.py      # -> docs/data/ho_weight_screen.csv
"""
import csv
import itertools
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from kbody.teacher import Teacher                                    # noqa: E402

T = Teacher(n=24, k=3, m=12, kind='hypergraph', noise=0.1, seed=0)
cand = np.array(list(itertools.combinations(range(24), 3)))
true = {tuple(sorted(g)) for g in T.groups.tolist()}
is_true = np.array([tuple(c) in true for c in cand.tolist()])
rows = []
for N in (50, 100, 250, 500, 1000, 2000):
    for seed in range(2):
        s, y = T.sample(N, seed=1000 + seed)
        tr = np.random.default_rng([seed, 4]).permutation(N)[max(N // 5, 20):]
        S = np.abs(np.prod(s[tr][:, cand], axis=2).T @ (y[tr] - y[tr].mean()))
        rank = S.argsort().argsort()
        nt, nf = is_true.sum(), (~is_true).sum()
        rows.append(dict(N=N, seed=seed, precision=float(is_true[np.argsort(-S)[:12]].mean()),
                         auc=float((rank[is_true].sum() - nt * (nt - 1) / 2) / (nt * nf))))
        print(rows[-1])
with open(os.path.join(ROOT, 'docs/data/ho_weight_screen.csv'), 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
