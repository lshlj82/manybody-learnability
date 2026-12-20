"""Read-then-select: does reading the gated search's ranking cut its sample cost?

Stage 1 trains the gated search over all E = C(n, 3) candidates (recipe 'gated', gates starting half open; from
n = 96 'gated_long_closed_slow', the recipe of the selection sweeps at n = 96-128) and ranks
them by the size of their gated units, |w| sigmoid(log_alpha) (paper, section 'What the network knows before it
decides'). Stage 2 trains a fresh gated search on the top K = keep * m candidates only (keep = 1, 2, 4), with the penalty for
that smaller set. Compared with the one-stage search at the same N (hypergraph teacher, m = n/2).

    python tools/read_then_select.py --ns 64 --device cuda      # -> docs/data/read_then_select.csv (appends)
"""
import argparse
import csv
import json
import math
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from kbody.train import run                                          # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ns', default='64')
    ap.add_argument('--mults', default='4,8,16,32,64', help='N in units of m ln E')
    ap.add_argument('--seeds', type=int, default=2)
    ap.add_argument('--keeps', default='1,2,4', help='stage 2 keeps keep * m top-ranked candidates (one row each)')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--out', default=os.path.join(ROOT, 'docs/data/read_then_select.csv'))
    ap.add_argument('--student', default='', help="stage-1 recipe; default 'gated' for n < 96 and "
                    "'gated_long_closed_slow' from n = 96 on")
    a = ap.parse_args()
    torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
    done = set()
    if os.path.exists(a.out):
        done = {(int(r['n']), int(r['N']), int(r['seed']), int(r['keep'])) for r in csv.DictReader(open(a.out))}
    for n in map(int, a.ns.split(',')):
        m = n // 2
        E = math.comb(n, 3)
        # n >= 96: the recipe validated at n = 96-128 in the selection sweeps (5x training, gates starting closed,
        # candidate rate scaled by sqrt(41664/E)); the 1x recipes do not settle there (FVU rising with N)
        student = a.student or ('gated' if n < 96 else 'gated_long_closed_slow')
        for mult in map(float, a.mults.split(',')):
            N = int(round(mult * m * math.log(E)))
            for seed in range(a.seeds):
                keeps = [int(round(float(q) * m)) for q in a.keeps.split(',')]
                if all((n, N, seed, K) in done for K in keeps):
                    continue
                t0 = time.time()
                r1 = run('hypergraph', student, N, seed, n=n, m=m, return_model=True, device=a.device)
                model, T = r1['model'], r1['teacher_obj']
                cand = model.H.cpu().numpy()
                la = model.log_alpha.detach().cpu().numpy()
                size = np.abs(model.w.detach().cpu().numpy()) / (1 + np.exp(-la))
                order = np.argsort(-size)
                true = {tuple(sorted(g)) for g in T.groups.tolist()}
                t1 = time.time() - t0
                for K in keeps:
                    if (n, N, seed, K) in done:
                        continue
                    t0 = time.time()
                    top = cand[order[:K]]
                    in_top = sum(tuple(g) in true for g in top.tolist())
                    r2 = run('hypergraph', 'gated', N, seed, n=n, m=m, candidates=top, device=a.device)
                    # (stage 2 has few candidates: the full rate)
                    row = dict(n=n, m=m, E=E, N=N, mult=mult, seed=seed, keep=K, student=student,
                               one_hits=r1['hits'], one_kept=r1['M'],
                               one_exact=int(r1['hits'] == m and r1['M'] == m), one_fvu=r1['test_fvu'],
                               true_in_top=in_top, two_hits=r2['hits'], two_kept=r2['M'],
                               two_exact=int(r2['hits'] == m and r2['M'] == m), two_fvu=r2['test_fvu'],
                               seconds_one=round(t1, 1), seconds_two=round(time.time() - t0, 1))
                    print(json.dumps(row), flush=True)
                    new = not os.path.exists(a.out)
                    with open(a.out, 'a', newline='') as fh:
                        w = csv.DictWriter(fh, fieldnames=list(row))
                        if new:
                            w.writeheader()
                        w.writerow(row)


if __name__ == '__main__':
    main()
