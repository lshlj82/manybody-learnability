"""Teachers with planted k-body interactions.

Inputs are n Ising spins sigma_a = +-1, drawn independently and uniformly (infinite temperature). The target is the
energy of a spin model with couplings on a planted set H* of m groups of k spins,

    y = sum_{g in H*} J_g prod_{a in g} sigma_a  +  sum_{(a,b) in E*} K_ab sigma_a sigma_b  +  noise,

normalized so that the noiseless part has unit variance. Couplings have equal magnitude and random signs, so every
planted group (and, for the simplicial teacher, every planted pair) is equally strong.

  hypergraph teacher   E* empty: pure k-body. Products of distinct spins are orthonormal under uniform inputs, so
                       E[y sigma_a sigma_b] = 0 for every pair: no pairwise statistic points to the groups.
  simplicial teacher   E* = all pairs inside the planted groups (filled simplices), carrying a fraction pair_frac of
                       the variance: the groups appear as triangles (cliques) of the pairwise interaction graph.
  xorsat, ksat         constraint-satisfaction teachers on the same random groups as the hypergraph teacher of the
                       same seed. xorsat is the hypergraph teacher under another name (each term is a parity
                       constraint; the energy of a random k-XORSAT instance or of a diluted k-spin model). ksat counts
                       the violated clauses of a random k-SAT formula, one OR clause with random literal signs per
                       group: prod_a (1 - s_a sigma_a) / 2 = 2^-k sum_{S subset g} (-1)^|S| prod_{a in S} s_a sigma_a,
                       so that every clause has terms of all orders 1 ... k of equal magnitude (for k = 3: three
                       fields, three pair couplings and one three-spin coupling). Both report, besides the error,
                       the overlap of the student with each order of the teacher (Teacher.parts).
                       Variants of ksat (docs/ksat_followup.md): 'ksat13' and 'ksat23' keep only the orders named
                       (fields and three-spin terms; pair and three-spin terms); 'ksatw0.5' multiplies the terms
                       below order k by 0.5 (w = 0 would be xorsat, w = 1 is ksat); 'ksatd' moves the pair couplings of
                       every clause to a decoy triple that shares at most one spin with any group. All are normalized to unit
                       variance.
  baxterwu, plaquette  physical models with local couplings (kbody/lattice.py): n = L^2 spins, the groups are all
                       triangles of the triangular lattice (k = 3, m = 2n) or all plaquettes of the square lattice
                       (k = 4, m = n), J equal (ferromagnetic). temperature=None samples uniformly (T = infinity);
                       a finite temperature (in units of J) samples exp(-H/T) by Metropolis Monte Carlo.
"""

import itertools

import os

import numpy as np


LATTICE = ('baxterwu', 'plaquette')


class Teacher:
    def __init__(self, n=32, k=3, m=16, kind='hypergraph', pair_frac=0.5, noise=0.1, seed=0, temperature=None):
        assert kind in ('hypergraph', 'simplicial', 'xorsat') + LATTICE or kind.startswith('ksat')
        self.temperature = temperature
        if kind in LATTICE:
            self._lattice(n, kind, noise)
            return
        assert temperature is None, 'finite temperature only for the lattice teachers'
        rng = np.random.default_rng([seed, 1])
        self.n, self.k, self.m, self.kind, self.noise = n, k, m, kind, noise
        groups = set()
        while len(groups) < m:
            groups.add(tuple(sorted(rng.choice(n, k, replace=False).tolist())))
        self.groups = np.array(sorted(groups))                      # (m, k)
        self.J = rng.choice([-1.0, 1.0], m)                   # equal-magnitude couplings, random signs
        pairs = sorted({p for g in self.groups for p in itertools.combinations(g.tolist(), 2)})
        self.pairs = np.array(pairs, dtype=int).reshape(-1, 2)
        if kind == 'simplicial':
            K = rng.choice([-1.0, 1.0], len(pairs))
            # variance of each part = sum of squared couplings (monomials are orthonormal)
            K *= np.sqrt(pair_frac / (1 - pair_frac) * (self.J ** 2).sum() / (K ** 2).sum())
            self.K = K
        else:
            self.K = np.zeros(len(pairs))
        scale = np.sqrt((self.J ** 2).sum() + (self.K ** 2).sum())
        self.J, self.K = self.J / scale, self.K / scale
        if kind == 'xorsat' or kind.startswith('ksat'):
            self._terms(rng)

    def _terms(self, rng):
        """self.terms: {order d: (index array (T_d, d), coefficients (T_d,))}, the monomials of the energy, normalized
        to unit variance; self.J becomes the coefficient of the k-spin term of every group"""
        if self.kind == 'xorsat':
            self.terms = {self.k: (self.groups.copy(), self.J.copy())}
            return
        signs = rng.choice([-1.0, 1.0], self.groups.shape)          # literal a of clause g is true iff sigma_a = s_ga
        variant = self.kind[len('ksat'):]                           # '', '13', '23', 'w0.5', ...
        decoy = None
        if variant == 'd':                                          # decoy pairs: the pair couplings of every clause
            variant = ''                                            # moved to a triple of spins that shares at most
            member = [set(g) for g in self.groups.tolist()]         # one spin with any group (docs/ksat_followup.md, F)
            decoy = []
            while len(decoy) < len(member):
                t = sorted(rng.choice(self.n, self.k, replace=False).tolist())
                if all(len(set(t) & g) <= 1 for g in member) and t not in decoy:
                    decoy.append(t)
        keep = set(range(1, self.k + 1)) if not variant or variant.startswith('w') else {int(c) for c in variant}
        assert self.k in keep and keep <= set(range(1, self.k + 1)), 'unknown K-SAT variant ' + self.kind
        weight = float(variant[1:]) if variant.startswith('w') else 1.0
        coef = {}
        for ig, (g, sg) in enumerate(zip(self.groups.tolist(), signs)):
            for d in range(1, self.k + 1):
                if d not in keep:
                    continue
                for sub in itertools.combinations(range(self.k), d):
                    src = decoy[ig] if decoy is not None and 1 < d < self.k else g
                    key = tuple(sorted(src[i] for i in sub))
                    coef[key] = coef.get(key, 0.0) + (1.0 if d == self.k else weight) * (-1.0) ** d * \
                        np.prod(sg[list(sub)]) / 2 ** self.k
        scale = np.sqrt(sum(c * c for c in coef.values()))        # the monomials are orthonormal for uniform spins
        self.terms = {}
        for d in sorted(keep):
            keys = sorted(key for key in coef if len(key) == d and coef[key] != 0.0)
            self.terms[d] = (np.array(keys, dtype=int).reshape(-1, d), np.array([coef[key] for key in keys]) / scale)
        self.J = np.array([coef[tuple(g)] for g in self.groups.tolist()]) / scale
        self.signs = signs

    def _lattice(self, n, kind, noise):
        from kbody import lattice
        L = int(round(np.sqrt(n)))
        assert L * L == n, 'lattice teachers need n = L^2 spins'
        self.L, self.n, self.kind, self.noise = L, n, kind, noise
        self.groups = lattice.triangles(L) if kind == 'baxterwu' else lattice.plaquettes(L)
        self.m, self.k = self.groups.shape
        # y = -sum_g prod_g s (the energy for J = 1), normalized to unit variance at T = infinity
        self.J = -np.ones(self.m) / np.sqrt(self.m)
        pairs = sorted({p for g in self.groups for p in itertools.combinations(g.tolist(), 2)})
        self.pairs = np.array(pairs, dtype=int).reshape(-1, 2)
        self.K = np.zeros(len(pairs))

    def _mc_samples(self, N, seed):
        """Metropolis samples, every 2 tau sweeps (tau at T_c for this L), cached on disk: the students of a sweep
        share the samples of each (teacher, N, seed). Cache: $KBODY_MC_CACHE, default checkpoint/kbody/mc_cache."""
        import os
        from kbody import lattice
        if self.kind == 'baxterwu' and self.L % 3:
            raise ValueError('Baxter-Wu at finite temperature needs L divisible by 3 (got L = {})'.format(self.L))
        tau = lattice.tau_tc(self.L)
        thin, burn = max(10, int(np.ceil(2 * tau))), max(1000, int(20 * tau))
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        cache = os.environ.get('KBODY_MC_CACHE', os.path.join(root, 'checkpoint', 'kbody', 'mc_cache'))
        path = os.path.join(cache, '{}_L{}_T{:.6f}_N{}_seed{}_thin{}_burn{}.npy'.format(
            self.kind, self.L, self.temperature, N, seed, thin, burn))
        if os.path.isfile(path):
            return np.load(path).astype(np.float64)
        s = lattice.metropolis(self.groups, np.ones(self.m), self.n, 1.0 / self.temperature, N, seed,
                               burn=burn, thin=thin)
        os.makedirs(cache, exist_ok=True)
        tmp = '{}.{}.tmp.npy'.format(path[:-4], os.getpid())
        np.save(tmp, s.astype(np.int8))
        os.replace(tmp, path)                   # atomic: parallel runs never read a half-written file
        return s

    def energy(self, s):
        """noiseless target for spins s (N, n) in {-1, +1}"""
        if self.kind.startswith('ksat'):
            return sum(self.parts(s).values())
        y = (np.prod(s[:, self.groups], axis=2) * self.J).sum(1)
        if self.kind == 'simplicial':
            y += (s[:, self.pairs[:, 0]] * s[:, self.pairs[:, 1]] * self.K).sum(1)
        return y

    def parts(self, s):
        """{order d: the part of the noiseless target carried by products of exactly d spins} (xorsat, ksat)"""
        return {d: (np.prod(s[:, idx], axis=2) * c).sum(1) for d, (idx, c) in self.terms.items()}

    def sample(self, N, seed):
        rng = np.random.default_rng([seed, 2])
        if self.temperature is not None:
            s = self._mc_samples(N, seed)
        elif os.environ.get('KBODY_LEAN'):
            # KBODY_LEAN=1: draw the samples in blocks and keep them in single precision, for N of ten million and
            # more (the default draws all spins in double precision and gathers them over the groups at once, which
            # takes about 10 kB per sample at n = 512). The random stream differs from the default one.
            s, y = np.empty((N, self.n), dtype=np.float32), np.empty(N, dtype=np.float32)
            for i in range(0, N, 100000):
                blk = rng.choice(np.array([-1.0, 1.0]), size=(min(100000, N - i), self.n))
                s[i:i + len(blk)] = blk
                y[i:i + len(blk)] = self.energy(blk) + self.noise * rng.standard_normal(len(blk))
            return s, y
        else:
            s = rng.choice(np.array([-1.0, 1.0]), size=(N, self.n))
        y = self.energy(s) + self.noise * rng.standard_normal(N)
        return s.astype(np.float32), y.astype(np.float32)
