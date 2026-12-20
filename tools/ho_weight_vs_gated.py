"""Reading the groups off the weights against the network's own selection (spin hypergraph teacher, n = 24, m = 12):
the gated search on the same teachers and sample sizes as tools/ho_weight_readout.py. Besides the gates it keeps
open, its candidates are ranked by their gate log-odds and by the size of their gated unit, |w| sigmoid(log_alpha),
for the same precision-among-top-m and AUC as the readout of the pairwise MLP.

    python tools/ho_weight_vs_gated.py      # -> docs/data/ho_weight_gated.csv
"""
import csv
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kbody.train import run                                         # noqa: E402


def rank_scores(S, is_true, m):
    prec = is_true[np.argsort(-S)[:m]].mean()
    rank = S.argsort().argsort()
    nt, nf = is_true.sum(), (~is_true).sum()
    return float(prec), float((rank[is_true].sum() - nt * (nt - 1) / 2) / (nt * nf))


def main():
    torch.set_num_threads(1)
    rows = []
    for N in (250, 500, 1000, 2000, 4000, 8000):
        for seed in range(2):
            r = run('hypergraph', 'gated', N, seed, n=24, m=12, return_model=True)
            model, T = r['model'], r['teacher_obj']
            cand = model.H.cpu().numpy()
            true = {tuple(sorted(g)) for g in T.groups.tolist()}
            is_true = np.array([tuple(c) in true for c in cand.tolist()])
            la = model.log_alpha.detach().cpu().numpy()
            size = np.abs(model.w.detach().cpu().numpy()) / (1 + np.exp(-la))
            p_la, a_la = rank_scores(la + 1e-9 * np.random.default_rng(0).standard_normal(len(la)), is_true, 12)
            p_w, a_w = rank_scores(size, is_true, 12)
            rows.append(dict(N=N, seed=seed, test_fvu=r['test_fvu'], hits=r['hits'], open=r['M'],
                             precision_open=r['hits'] / max(1, r['M']), precision_logodds=p_la, auc_logodds=a_la,
                             precision_unit=p_w, auc_unit=a_w))
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'docs/data/ho_weight_gated.csv')
    with open(out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == '__main__':
    main()
