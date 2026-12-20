"""Physical spin models with local many-spin interactions, and Monte Carlo samples of them.

    Baxter-Wu model   L x L triangular lattice (periodic), three-spin couplings on all 2 L^2 triangles,
                      H = -J sum_{triangles} s_i s_j s_k. Exactly solved (Baxter and Wu 1973): T_c = 2 / ln(1 + sqrt 2),
                      the 2D Ising value, but in the universality class of the 4-state Potts model.
    plaquette model   L x L square lattice (periodic), four-spin couplings on all L^2 plaquettes,
                      H = -J sum_{plaquettes} s_i s_j s_k s_l.

The triangular lattice is drawn as a square lattice with one diagonal: site (x, y) = x + L y has the six neighbors
(x+-1, y), (x, y+-1), (x+1, y+1), (x-1, y-1); its triangles are {(x,y), (x+1,y), (x+1,y+1)} and
{(x,y), (x,y+1), (x+1,y+1)}. The Baxter-Wu ordered states have three sublattices, so L must be a multiple of 3 for
any finite temperature: other L frustrate the order near T_c (L = 8 had an energy autocorrelation time of 75 sweeps
at T_c, against 10, 22, 41 for L = 6, 9, 12). At T = infinity any L works.

Thinning: at a finite temperature the Metropolis samples are taken every 2 tau sweeps, with tau the integrated
autocorrelation time of the energy at T_c (measured: tau = 9.8, 21.6, 40.5 sweeps for L = 6, 9, 12, i.e. tau ~ L^2.05,
the dynamic exponent of local dynamics; used at all temperatures: at L = 9, tau = 1.7, 5.7, 21.5, 17.3, 3.0, 0.9, 0.5
sweeps for T / T_c = 0.8, 0.9, 1, 1.1, 1.25, 1.5, 2, so T_c is the maximum).

Local candidates: all groups of k sites whose pairwise lattice (graph) distances are at most r. With r = 1 these are
exactly the triangles (Baxter-Wu) or contain the plaquettes; r = 2 gives a geometric prior that does not single out
the true groups.
"""

import itertools

import numpy as np

T_C_BAXTER_WU = 2.0 / np.log(1.0 + np.sqrt(2.0))          # 2.2692
TAU_TC = {6: 9.8, 9: 21.6, 12: 40.5}                      # energy autocorrelation time at T_c (Metropolis sweeps)


def tau_tc(L):
    """autocorrelation time at T_c: measured values, else the fit tau = 9.8 (L / 6)^2.05"""
    return TAU_TC.get(L, 9.8 * (L / 6.0) ** 2.05)


def site(x, y, L):
    return (x % L) + L * (y % L)


def triangles(L):
    g = set()
    for x in range(L):
        for y in range(L):
            g.add(tuple(sorted((site(x, y, L), site(x + 1, y, L), site(x + 1, y + 1, L)))))
            g.add(tuple(sorted((site(x, y, L), site(x, y + 1, L), site(x + 1, y + 1, L)))))
    return np.array(sorted(g), dtype=np.int64)


def plaquettes(L):
    g = {tuple(sorted((site(x, y, L), site(x + 1, y, L), site(x, y + 1, L), site(x + 1, y + 1, L))))
         for x in range(L) for y in range(L)}
    return np.array(sorted(g), dtype=np.int64)


def distances(L, lattice):
    """all-pairs graph distance on the periodic lattice ('triangular': 6 neighbors, 'square': 4)"""
    steps = [(1, 0), (-1, 0), (0, 1), (0, -1)] + ([(1, 1), (-1, -1)] if lattice == 'triangular' else [])
    n = L * L
    D = np.full((n, n), -1, dtype=np.int64)
    for a in range(n):
        D[a, a] = 0
        front = [a]
        while front:
            nxt = []
            for b in front:
                x, y = b % L, b // L
                for dx, dy in steps:
                    c = site(x + dx, y + dy, L)
                    if D[a, c] < 0:
                        D[a, c] = D[a, b] + 1
                        nxt.append(c)
            front = nxt
    return D


def local_candidates(L, lattice, k, r):
    """all k-sets of sites with pairwise distances <= r"""
    D = distances(L, lattice)
    n = L * L
    out = set()
    for a in range(n):
        near = [b for b in range(n) if b > a and D[a, b] <= r]
        for rest in itertools.combinations(near, k - 1):
            if all(D[i, j] <= r for i, j in itertools.combinations(rest, 2)):
                out.add((a,) + rest)
    return np.array(sorted(out), dtype=np.int64)


def metropolis(groups, J, n, beta, N, seed, chains=512, burn=1000, thin=10):
    """N configurations (N, n) in {-1, +1} from exp(-beta H), H = -sum_g J_g prod_{a in g} s_a, by single-spin
    Metropolis on `chains` independent chains (random sweeps), after `burn` sweeps, one sample every `thin` sweeps"""
    rng = np.random.default_rng([seed, 5])
    groups = np.asarray(groups)
    J = np.asarray(J, dtype=np.float64)
    # for every site: the groups that contain it, and the other sites of each such group
    inc = [[(gi, [b for b in g if b != a]) for gi, g in enumerate(groups.tolist()) if a in g] for a in range(n)]
    others = [np.array([o for _, o in inc[a]], dtype=np.int64) for a in range(n)]      # (deg, k-1)
    Ja = [J[[gi for gi, _ in inc[a]]] for a in range(n)]                               # (deg,)
    C = min(chains, N)
    s = rng.choice(np.array([-1.0, 1.0]), size=(C, n))
    per_chain = -(-N // C)
    out = []
    total = burn + per_chain * thin
    for sweep in range(total):
        for a in rng.permutation(n):
            h = (np.prod(s[:, others[a]], axis=2) * Ja[a]).sum(1)          # local field from the groups of a
            dE = 2.0 * s[:, a] * h                                         # energy change of flipping s_a
            flip = (dE <= 0) | (rng.random(C) < np.exp(-beta * np.clip(dE, 0, None)))
            s[flip, a] *= -1
        if sweep >= burn and (sweep - burn + 1) % thin == 0:
            out.append(s.copy())
    S = np.concatenate(out)[:N]
    return S[rng.permutation(len(S))]


def energy(s, groups, J):
    return -(np.prod(s[:, groups], axis=2) * J).sum(1)
