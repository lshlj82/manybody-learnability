"""Can the hidden groups be read off the weights of a pairwise MLP? (spin teachers)

A ReLU unit computes a three-spin product of +-1 spins only if it reads all three spins (the product is a function of
their sum), so a pairwise MLP that has learned the hypergraph teacher should have first-layer units concentrated on
the true triples. Each candidate triple g is scored by S(g) = sum_u o_u prod_{a in g} |W1[u, a]|, with o_u the norm
of unit u's outgoing weights, and the ranking is compared with the planted groups: precision among the top m
triples (chance m/E) and AUC (probability that a true triple outscores a false one; chance 0.5). Read against the
test FVU: is the structure in the weights before the network generalizes?

    python tools/ho_weight_readout.py          # -> docs/data/ho_weight_readout.csv
"""
import argparse
import csv
import itertools
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kbody.train import run                                         # noqa: E402


def readout(model, groups, n, k=3):
    lin = [m for m in model.mlp if isinstance(m, torch.nn.Linear)]
    W1 = lin[0].weight.detach().abs().numpy()                     # (width, n)
    o = np.linalg.norm(lin[1].weight.detach().numpy(), axis=0)    # outgoing weight norm of each first-layer unit
    cand = np.array(list(itertools.combinations(range(n), k)))
    S = (o[:, None] * np.prod(W1[:, cand], axis=2)).sum(0)        # (E,)
    true = {tuple(sorted(g)) for g in groups}
    is_true = np.array([tuple(c) in true for c in cand.tolist()])
    m = len(true)
    top = np.argsort(-S)[:m]
    prec = is_true[top].mean()
    rank = S.argsort().argsort()                                  # 0 = lowest
    nt, nf = is_true.sum(), (~is_true).sum()
    auc = (rank[is_true].sum() - nt * (nt - 1) / 2) / (nt * nf)
    # concentration: share of a unit's squared input weight on its top-3 spins, averaged with weights o_u
    W1s = np.sort(W1 ** 2, axis=1)[:, ::-1]
    conc = float((o * W1s[:, :k].sum(1) / W1s.sum(1)).sum() / o.sum())
    return float(prec), float(auc), conc, m / len(cand)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=24)
    ap.add_argument('--teacher', default='hypergraph')
    ap.add_argument('--students', default='pairwise')
    ap.add_argument('--Ns', default='250,500,1000,2000,4000,8000,16000,32000')
    ap.add_argument('--seeds', type=int, default=2)
    ap.add_argument('--out', default='docs/data/ho_weight_readout.csv')
    a = ap.parse_args()
    torch.set_num_threads(1)
    rows = []
    for student in a.students.split(','):
        for N in map(int, a.Ns.split(',')):
            for seed in range(a.seeds):
                r = run(a.teacher, student, N, seed, n=a.n, m=a.n // 2, return_model=True)
                T = r['teacher_obj']
                prec, auc, conc, chance = readout(r['model'], T.groups.tolist(), a.n)
                rows.append(dict(teacher=a.teacher, student=student, n=a.n, N=N, seed=seed, test_fvu=r['test_fvu'],
                                 train_fvu=r['train_fvu'], precision=prec, auc=auc, concentration=conc,
                                 chance=chance))
                print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == '__main__':
    main()
