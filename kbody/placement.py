"""Where a student places its M k-body units (groups of k inputs).

  oracle     the planted groups H*
  mixed      a fraction rho of the planted groups, the rest random
  triangles  k-cliques (triangles for k = 3) of a graph estimated from the training data, strongest first
  wedges     open k-stars: a center and k-1 of its neighbors that are not all adjacent to each other (for k = 3 an
             open wedge: a-b, a-c edges, no b-c edge), strongest first
  random     random k-sets

The estimated graph: edge weight |mean(y sigma_a sigma_b)| over the training set (the pairwise coupling a linear
regression on spin pairs would find), keeping the strongest E edges, E = number of planted pairs. For the hypergraph
teacher these weights are pure noise; for the simplicial teacher the planted pairs stand out.
"""

import itertools

import numpy as np


def estimated_graph(s, y, n_edges):
    w = np.abs((s * y[:, None]).T @ s) / len(y)                  # |E[y s_a s_b]|
    iu = np.triu_indices(s.shape[1], 1)
    order = np.argsort(-w[iu])[:n_edges]
    edges = [(int(iu[0][i]), int(iu[1][i])) for i in order]
    return edges, w


def _adjacency(n, edges):
    nb = [set() for _ in range(n)]
    for a, b in edges:
        nb[a].add(b); nb[b].add(a)
    return nb


def cliques(n, edges, w, k=3):
    """all k-cliques, strongest (sum of edge weights) first"""
    nb = _adjacency(n, edges)
    out = []

    def extend(cl, cand):
        if len(cl) == k:
            out.append((tuple(cl), sum(w[a, b] for a, b in itertools.combinations(cl, 2))))
            return
        for v in sorted(cand):
            if v > cl[-1]:
                extend(cl + [v], cand & nb[v])

    for a in range(n):
        extend([a], nb[a])
    return [t for t, _ in sorted(out, key=lambda x: -x[1])]


def open_stars(n, edges, w, k=3):
    """center + k-1 neighbors that are not all mutually adjacent, strongest (sum of center edges) first"""
    nb = _adjacency(n, edges)
    out = {}
    for a in range(n):
        for leaves in itertools.combinations(sorted(nb[a]), k - 1):
            if all(c in nb[b] for b, c in itertools.combinations(leaves, 2)):
                continue                                          # closed: a clique
            t = tuple(sorted((a,) + leaves))
            score = sum(w[a, b] for b in leaves)
            out[t] = max(out.get(t, -1), score)
    return [t for t, _ in sorted(out.items(), key=lambda x: -x[1])]


# names used up to now (k = 3)
triangles = cliques
open_wedges = open_stars


def random_sets(n, k, M, rng, exclude=()):
    out, seen = [], set(map(tuple, exclude))
    while len(out) < M:
        t = tuple(sorted(rng.choice(n, k, replace=False).tolist()))
        if t not in seen:
            seen.add(t); out.append(t)
    return out


def random_triples(n, M, rng, exclude=()):
    return random_sets(n, 3, M, rng, exclude)


def place(kind, teacher, s, y, M, seed, rho=0.5):
    """returns (M, k) array of groups and the number of planted groups among them"""
    rng = np.random.default_rng([seed, 3])
    n, k, planted = teacher.n, teacher.k, [tuple(g) for g in teacher.groups.tolist()]
    if kind == 'oracle':
        H = planted[:M] + random_sets(n, k, max(0, M - len(planted)), rng, planted)
    elif kind == 'mixed':
        H = planted[:int(round(rho * M))]
        H += random_sets(n, k, M - len(H), rng, planted)
    elif kind in ('triangles', 'wedges'):
        edges, w = estimated_graph(s, y, len(teacher.pairs))
        cand = cliques(n, edges, w, k) if kind == 'triangles' else open_stars(n, edges, w, k)
        H = cand[:M]
        H += random_sets(n, k, M - len(H), rng, H)                # too few candidates: fill randomly
    elif kind == 'random':
        H = random_sets(n, k, M, rng)
    else:
        raise ValueError(kind)
    hits = len(set(H) & set(planted))
    return np.array(H, dtype=int), hits
