#!/usr/bin/env python3
"""Checks for Line A (planted k-body teachers and students). Runs on the CPU in about a minute.

    python tools/check_kbody.py

1. teacher energy equals the literal formula; noiseless target has unit variance
2. hypergraph teacher: no pairwise statistic E[y s_a s_b] carries signal (all at the sampling-noise level)
3. simplicial teacher: the planted pairs stand out with the expected strength
4. placements: triangles of the estimated graph find the planted groups for the simplicial teacher, not for the
   hypergraph teacher; open wedges and random triples do not; oracle finds all
5. a k-body unit represents the product s_a s_b s_c exactly
6. students have equal parameter counts (within 2.5%; 4x for the 4x baselines); KAN basis, penalty, and a KAN unit
   on the sum of a group represents the group's product exactly
7. learning: the oracle student fits the hypergraph teacher; the pairwise student does not at the same N
   7b. the gated student finds the planted groups among all candidates
"""

import itertools
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from kbody.kan import KANStudent, kan_width_for                         # noqa: E402
from kbody.placement import place                                      # noqa: E402
from kbody.student import Student, mlp_params, unit_params, width_for   # noqa: E402
from kbody.teacher import Teacher                                      # noqa: E402
from kbody.train import STUDENTS, run                                  # noqa: E402

_ok = {'pass': True}


def report(good, msg):
    print('  [{}] {}'.format('OK' if good else 'FAIL', msg))
    _ok['pass'] &= bool(good)


def main():
    print('1. teacher energy')
    for kind in ('hypergraph', 'simplicial'):
        T = Teacher(kind=kind)
        s, _ = T.sample(2000, seed=1)
        lit = np.array([sum(J * np.prod(x[list(g)]) for g, J in zip(T.groups, T.J)) +
                        sum(K * x[a] * x[b] for (a, b), K in zip(T.pairs, T.K)) for x in s[:200]])
        report(np.allclose(lit, T.energy(s[:200]), atol=1e-5), '{}: energy equals the literal formula'.format(kind))
        report(abs(T.energy(s).var() - 1) < 0.1, '{}: noiseless variance {:.3f} (expected 1)'.format(
            kind, T.energy(s).var()))

    N = 200000
    print('2./3. pairwise statistics E[y s_a s_b] ({} samples; sampling noise ~{:.4f})'.format(N, 1 / np.sqrt(N)))
    for kind in ('hypergraph', 'simplicial'):
        T = Teacher(kind=kind)
        s, y = T.sample(N, seed=2)
        C = (s * y[:, None]).T @ s / N
        planted = {tuple(p) for p in T.pairs.tolist()}
        iu = list(zip(*np.triu_indices(T.n, 1)))
        pl = np.array([abs(C[a, b]) for a, b in iu if (a, b) in planted])
        other = np.array([abs(C[a, b]) for a, b in iu if (a, b) not in planted])
        if kind == 'hypergraph':
            report(max(pl.max(), other.max()) < 5 / np.sqrt(N),
                   'hypergraph: largest |E[y s_a s_b]| = {:.4f}, at the noise level (true pairs carry no signal)'
                   .format(max(pl.max(), other.max())))
        else:
            k_exp = abs(T.K[0])
            report(abs(pl.mean() - k_exp) < 0.01 and other.max() < 5 / np.sqrt(N),
                   'simplicial: true pairs {:.3f} (expected {:.3f}), others below {:.4f}'.format(
                       pl.mean(), k_exp, other.max()))

    print('4. placements (M = 16 units, 16000 samples)')
    for kind in ('hypergraph', 'simplicial'):
        T = Teacher(kind=kind)
        s, y = T.sample(16000, seed=3)
        hits = {p: place(p, T, s, y, 16, 0)[1] for p in ('oracle', 'triangles', 'wedges', 'random')}
        if kind == 'simplicial':
            good = hits['oracle'] == 16 and hits['triangles'] >= 14 and hits['wedges'] <= 2 and hits['random'] <= 1
        else:
            good = hits['oracle'] == 16 and hits['triangles'] <= 1 and hits['wedges'] <= 1 and hits['random'] <= 1
        report(good, '{}: true groups found: {}'.format(kind, hits))

    T = Teacher(n=64, k=4, m=32, kind='simplicial')
    s, y = T.sample(32000, seed=3)
    hits = {p: place(p, T, s, y, 32, 0)[1] for p in ('oracle', 'triangles', 'wedges', 'random')}
    report(hits['oracle'] == 32 and hits['triangles'] >= 20 and hits['wedges'] <= 2 and hits['random'] <= 1,
           'k = 4, n = 64, simplicial: true groups found (4-cliques, open stars): {}'.format(hits))

    print('5. k-body unit')
    stu = Student(8, 4, 2, np.array([[1, 3, 6]]), channels=1)
    with torch.no_grad():
        for mod in stu.mlp:
            if isinstance(mod, torch.nn.Linear):
                mod.weight.zero_(); mod.bias.zero_()
        stu.alpha.fill_(1.0); stu.beta.zero_(); stu.w.fill_(1.0)
    x = torch.from_numpy(np.random.default_rng(0).choice([-1.0, 1.0], (50, 8)).astype(np.float32))
    report(torch.allclose(stu(x), x[:, 1] * x[:, 3] * x[:, 6]), 'unit with alpha = 1, beta = 0 gives s_1 s_3 s_6')

    print('6. equal parameter counts')
    counts, ok = {}, True
    for name, (kind, depth, mult, _) in STUDENTS.items():
        budget = mult * mlp_params(32, 64, 2)
        if kind == 'kan':
            c = KANStudent(32, kan_width_for(budget, 32)).n_params()
        else:
            extra = unit_params(16, 3, 4) if kind else 0
            w = width_for(budget, 32, depth, extra)
            c = Student(32, w, depth, np.zeros((16, 3), int) if kind else None, 4).n_params()
        counts[name] = c
        ok &= abs(c - budget) / budget < 0.025          # deep MLPs: one unit of width = about 2% at 4x
    report(ok, 'within 2.5% of the budget (1x or 4x {}): {}'.format(mlp_params(32, 64, 2), counts))

    print('6b. KAN student')
    kan = KANStudent(8, 3)
    z = torch.linspace(-2.9, 2.9, 50).repeat(3, 1).T
    report(torch.allclose(kan.basis(z).sum(-1), torch.ones(50, 3), atol=1e-5),
           'B-spline basis sums to 1 inside the grid (partition of unity)')
    with torch.no_grad():
        kan.coef.copy_(torch.linspace(-1, 1, kan.coef.shape[1]).repeat(3, 1))
    report(float(kan.penalty().detach()) < 1e-10, 'curvature penalty vanishes for linear spline coefficients')
    # a KAN unit on the sum of a planted group represents its product: fit psi to (s^3 - 7s)/6 on the 4 values
    kan = KANStudent(3, 1)
    with torch.no_grad():
        kan.lin.weight.fill_(1.0); kan.lin.bias.zero_(); kan.base.zero_()
    kan.norm.eval(); kan.norm.running_mean.zero_(); kan.norm.running_var.fill_(1.0)
    x = torch.tensor(list(itertools.product([-1.0, 1.0], repeat=3)))
    opt = torch.optim.Adam([kan.coef, kan.bias], lr=0.05)
    kan.eval()
    for _ in range(2000):
        loss = ((kan(x) - x.prod(1)) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    report(float(loss.detach()) < 1e-4, 'one KAN unit on s_1+s_2+s_3 fits s_1 s_2 s_3 exactly (MSE {:.1e})'.format(float(loss.detach())))

    print('7. learning (hypergraph teacher, N = 4000, short training)')
    r_or = run('hypergraph', 'oracle', 4000, 0, steps=1500)
    r_pw = run('hypergraph', 'pairwise', 4000, 0, steps=1500)
    report(r_or['test_fvu'] < 0.1, 'oracle student: test FVU {:.3f}'.format(r_or['test_fvu']))
    report(r_pw['test_fvu'] > 0.3, 'pairwise student: test FVU {:.3f} (no true structure to use)'.format(
        r_pw['test_fvu']))
    print('7b. gated search (n = 16, k = 3, all 560 groups as candidates, N = 4000)')
    r_g = run('hypergraph', 'gated', 4000, 0, n=16, k=3, m=8, steps=4000)
    report(r_g['hits'] == 8 and r_g['M'] <= 12 and r_g['test_fvu'] < 0.1,
           'gates keep {} groups, {} of the 8 true groups; test FVU {:.3f}'.format(r_g['M'], r_g['hits'], r_g['test_fvu']))
    print('\nRESULT: {}'.format('all checks passed' if _ok['pass'] else 'some checks FAILED'))
    sys.exit(0 if _ok['pass'] else 1)


if __name__ == '__main__':
    main()
