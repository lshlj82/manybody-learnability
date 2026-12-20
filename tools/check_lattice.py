#!/usr/bin/env python3
"""Checks of the lattice teachers (kbody/lattice.py): geometry, local candidates, Monte Carlo against exact
enumeration, and the Teacher interface.

    python tools/check_lattice.py
"""

import itertools
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from kbody import lattice                               # noqa: E402
from kbody.teacher import Teacher                      # noqa: E402

_ok = {'pass': True}


def report(ok, msg):
    print('  [{}] {}'.format('OK' if ok else 'FAIL', msg))
    _ok['pass'] &= bool(ok)


def main():
    print('1. geometry (L = 6)')
    L = 6
    tri, pl = lattice.triangles(L), lattice.plaquettes(L)
    deg_t = np.bincount(tri.ravel(), minlength=L * L)
    deg_p = np.bincount(pl.ravel(), minlength=L * L)
    report(len(tri) == 2 * L * L and (deg_t == 6).all(), 'Baxter-Wu: {} triangles, every site in {} of them'.format(
        len(tri), set(deg_t.tolist())))
    report(len(pl) == L * L and (deg_p == 4).all(), 'plaquette: {} plaquettes, every site in {} of them'.format(
        len(pl), set(deg_p.tolist())))
    Dt, Ds = lattice.distances(L, 'triangular'), lattice.distances(L, 'square')
    report(((Dt == 1).sum(1) == 6).all() and ((Ds == 1).sum(1) == 4).all(), '6 neighbors (triangular), 4 (square)')

    print('2. local candidates')
    c1 = lattice.local_candidates(L, 'triangular', 3, 1)
    report({tuple(g) for g in c1.tolist()} == {tuple(g) for g in tri.tolist()},
           'triangular, k = 3, r = 1: exactly the {} triangles'.format(len(tri)))
    for Lc, lat, k, r in ((8, 'triangular', 3, 2), (8, 'square', 4, 2)):
        c = lattice.local_candidates(Lc, lat, k, r)
        true = lattice.triangles(Lc) if lat == 'triangular' else lattice.plaquettes(Lc)
        inside = {tuple(g) for g in true.tolist()} <= {tuple(g) for g in c.tolist()}
        n = Lc * Lc
        report(inside, '{}, k = {}, r = {}, n = {}: {} candidates (all C(n,k) = {}), true groups included'.format(
            lat, k, r, n, len(c), len(list(itertools.combinations(range(n), k)))))

    print('3. Monte Carlo against exact enumeration (Baxter-Wu, L = 3, 512 states)')
    L3 = 3
    g3 = lattice.triangles(L3)
    n3 = L3 * L3
    allS = np.array(list(itertools.product([-1.0, 1.0], repeat=n3)))
    E = lattice.energy(allS, g3, np.ones(len(g3)))
    for beta in (0.2, 0.6):
        w = np.exp(-beta * (E - E.min()))
        levels = np.unique(E)
        exact = np.array([w[E == e].sum() for e in levels]) / w.sum()
        S = lattice.metropolis(g3, np.ones(len(g3)), n3, beta, 40000, seed=1, chains=400, burn=200, thin=2)
        Es = lattice.energy(S, g3, np.ones(len(g3)))
        mc = np.array([(Es == e).mean() for e in levels])
        tv = 0.5 * np.abs(mc - exact).sum()
        report(tv < 0.02, 'beta = {}: energy distribution, total variation distance {:.4f} (mean E: MC {:.3f}, '
               'exact {:.3f})'.format(beta, tv, Es.mean(), (exact * levels).sum()))

    print('4. temperature dependence (Baxter-Wu, L = 6)')
    g6 = lattice.triangles(6)
    e = {}
    for T in (1.5, lattice.T_C_BAXTER_WU, 5.0, None):
        if T is None:
            S = np.random.default_rng(0).choice([-1.0, 1.0], size=(4000, 36))
        else:
            S = lattice.metropolis(g6, np.ones(len(g6)), 36, 1.0 / T, 4000, seed=2, chains=400, burn=300, thin=5)
        e[T] = lattice.energy(S, g6, np.ones(len(g6))).mean() / len(g6)
    vals = [e[1.5], e[lattice.T_C_BAXTER_WU], e[5.0], e[None]]
    report(vals[0] < -0.9 and vals[0] < vals[1] < vals[2] < 0.1 and abs(vals[3]) < 0.05,
           'energy per triangle: T = 1.5: {:.3f}, T_c = {:.3f}: {:.3f}, T = 5: {:.3f}, T = inf: {:.3f}'.format(
               vals[0], lattice.T_C_BAXTER_WU, vals[1], vals[2], vals[3]))

    print('5. Teacher interface')
    for kind, n in (('baxterwu', 64), ('plaquette', 64)):
        T = Teacher(n=n, kind=kind, noise=0.0)
        s, y = T.sample(20000, seed=0)
        ok = abs(y.var() - 1) < 0.05 and abs(y.mean()) < 0.05
        report(ok, '{} at T = infinity: k = {}, m = {} groups, target mean {:.3f}, variance {:.3f}'.format(
            kind, T.k, T.m, y.mean(), y.var()))
    os.environ['KBODY_MC_CACHE'] = __import__('tempfile').mkdtemp()
    T = Teacher(n=36, kind='baxterwu', noise=0.0, temperature=lattice.T_C_BAXTER_WU)
    s, y = T.sample(2000, seed=0)
    report(s.shape == (2000, 36) and np.allclose(y, T.energy(s)),
           'baxterwu at T_c: samples {}, target = energy (mean {:.3f}, variance {:.3f})'.format(s.shape, y.mean(),
                                                                                              y.var()))

    print('6. Monte Carlo sample cache and thinning')
    import tempfile, time
    os.environ['KBODY_MC_CACHE'] = tempfile.mkdtemp()
    T = Teacher(n=36, kind='baxterwu', noise=0.1, temperature=lattice.T_C_BAXTER_WU)
    t0 = time.time(); s1, y1 = T.sample(500, seed=3); t1 = time.time() - t0
    t0 = time.time(); s2, y2 = T.sample(500, seed=3); t2 = time.time() - t0
    report(np.array_equal(s1, s2) and np.array_equal(y1, y2) and t2 < t1,
           'L = 6: identical samples from the cache ({:.1f} s, then {:.2f} s); thinning {} sweeps (2 tau)'.format(
               t1, t2, max(10, int(np.ceil(2 * lattice.tau_tc(6))))))
    try:
        Teacher(n=64, kind='baxterwu', temperature=lattice.T_C_BAXTER_WU).sample(10, seed=0)
        report(False, 'L = 8 at T_c should be refused (L not divisible by 3)')
    except ValueError:
        report(True, 'L = 8 at T_c refused (L not divisible by 3)')

    print('\nRESULT: {}'.format('all checks passed' if _ok['pass'] else 'some checks FAILED'))
    sys.exit(0 if _ok['pass'] else 1)


if __name__ == '__main__':
    main()
