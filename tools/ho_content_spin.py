"""Calibration of the interaction-order diagnostic (ho_content/superset.py) on the spin teachers.

For the hypergraph teacher all the variance is in three-spin terms (f_3 = D_3/Var = 1); for the simplicial teacher
a fraction pair_frac is in pairs. A trained student is probed the same way, with the spins as
blocks: does the order of the learned function reveal the order of the target, and when does it not?

    python tools/ho_content_spin.py                    # -> docs/data/ho_content_spin.csv
"""
import argparse
import csv
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kbody.train import run                                         # noqa: E402
from kbody.teacher import Teacher                                   # noqa: E402
from ho_content.superset import order_spectrum, fractions          # noqa: E402


def probe(f, n, B, seed, n_sets=None):
    rng = np.random.default_rng([seed, 77])
    s = torch.from_numpy(rng.choice([-1.0, 1.0], (4 * B, n)).astype(np.float32))
    return order_spectrum(f, s, [np.array([i]) for i in range(n)], n_sets=n_sets, seed=seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=24)
    ap.add_argument('--teachers', default='hypergraph,simplicial')
    ap.add_argument('--students', default='pairwise,kan,oracle')
    ap.add_argument('--Ns', default='500,2000,8000,32000')
    ap.add_argument('--seeds', type=int, default=1)
    ap.add_argument('--B', type=int, default=2000)
    ap.add_argument('--out', default='docs/data/ho_content_spin.csv')
    a = ap.parse_args()
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    rows = []
    n, m = a.n, a.n // 2
    for teacher in a.teachers.split(','):
        # the target itself (noiseless energy)
        T = Teacher(n=n, k=3, m=m, kind=teacher, noise=0.1, seed=0)     # as run() builds it (teacher_seed 0)
        f = lambda s: torch.from_numpy(T.energy(s.numpy().astype(np.float64)).astype(np.float32))
        mo = probe(f, n, a.B, 0)
        rows.append(dict(teacher=teacher, student='target', N=0, seed=0, test_fvu=0.0, **summ(mo)))
        print(rows[-1], flush=True)
        for student in a.students.split(','):
            for N in map(int, a.Ns.split(',')):
                for seed in range(a.seeds):
                    res = run(teacher, student, N, seed, n=n, m=m, return_model=True)
                    model = res['model'].eval()
                    f = lambda s: model(s).reshape(len(s), -1)
                    mo = probe(f, n, a.B, seed + 1)
                    rows.append(dict(teacher=teacher, student=student, N=N, seed=seed, test_fvu=res['test_fvu'],
                                     **summ(mo)))
                    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print('wrote', a.out)


def summ(o):
    out = {k: o[k] for k in ('V', 'D1', 'D2', 'D3', 'Dhigh', 'D3_se')}
    out.update(fractions(o))
    return out


if __name__ == '__main__':
    main()
