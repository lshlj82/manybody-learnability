#!/usr/bin/env python3

# Relational graphs with community structure, following
#   Y. Arya and S. H. Lee, "Effects of relational graph modularity and depth on
#   the learning performance of neural networks", J. Korean Phys. Soc. (2026),
#   https://doi.org/10.1007/s40042-026-01730-5
#
# Independent implementation from the paper's description (Sec. 3); released
# under this repository's MIT license.

"""Modular (community-structured) relational graph generators.

All generators return an undirected networkx.Graph on nodes 0..n-1 (every node
present, even if isolated) with node attribute 'community'. Communities are
contiguous, equal-sized blocks of node ids (sizes differ by at most one).

Mixing parameter mu (paper Sec. 3.1): the fraction of each node's degree that
goes to *other* communities, mu = k_inter / k. With L total edges this means
L_inter = mu * L and L_intra = (1 - mu) * L, and the Newman-Girvan modularity of
the planted partition is Q ~ (1 - mu) - 1/c. The total number of edges (hence
of trainable weights) is fixed by the intra-community model (p or m) and does
not change with mu: varying mu only redistributes edges between and within
communities.

  modular_er(n, c, p, mu)        ER communities: L = sum_s p * C(n_s, 2)
  modular_sf(n, c, gamma, m, mu) static scale-free model (Goh, Kahng & Kim,
                                 PRL 87, 278701 (2001)) in each community:
                                 L = m * n / 2 (average degree m), node weights
                                 w_i ~ i^(-1/(gamma-1)) within each community;
                                 inter-community edges also pick endpoints
                                 proportionally to w, keeping heterogeneity.
  from_file(path, subsample)     any network from a file (e.g. C. elegans),
                                 optionally a random induced subgraph.
"""

import os

import networkx as nx
import numpy as np


def community_sizes(n, c):
    base, extra = divmod(n, c)
    return [base + (1 if s < extra else 0) for s in range(c)]


def _blocks(n, c):
    sizes = community_sizes(n, c)
    starts = np.cumsum([0] + sizes[:-1])
    return [np.arange(st, st + sz) for st, sz in zip(starts, sizes)]


def _new_graph(n, blocks):
    g = nx.Graph()
    for s, b in enumerate(blocks):
        g.add_nodes_from(((int(i), {'community': s}) for i in b))
    assert g.number_of_nodes() == n
    return g


def _split(total, weights):
    """Integer split of `total` proportional to `weights` (largest remainder)."""
    w = np.asarray(weights, dtype=float)
    if total <= 0 or w.sum() == 0:
        return [0] * len(w)
    raw = total * w / w.sum()
    out = np.floor(raw).astype(int)
    for i in np.argsort(-(raw - out))[:total - out.sum()]:
        out[i] += 1
    return out.tolist()


def _sample_pairs(rng, pick_i, pick_j, want, ok, max_pairs, g):
    """Add `want` new distinct edges (i, j) with i ~ pick_i(), j ~ pick_j(i)."""
    want = min(want, max_pairs)
    added, tries = 0, 0
    limit = 200 * max(want, 1) + 10000
    while added < want and tries < limit:
        tries += 1
        i = pick_i()
        j = pick_j(i)
        if i == j or not ok(i, j) or g.has_edge(i, j):
            continue
        g.add_edge(int(i), int(j))
        added += 1
    if added < want:
        raise RuntimeError('could only place {}/{} edges; parameters too dense'.format(added, want))


def modular_er(n, c, p, mu, seed=1):
    """c equal ER communities with intra density p; mixing parameter mu."""
    rng = np.random.default_rng(seed)
    c = max(1, int(c))
    mu = 0.0 if c == 1 else float(mu)
    blocks = _blocks(n, c)
    g = _new_graph(n, blocks)
    pairs_in = [len(b) * (len(b) - 1) // 2 for b in blocks]
    L = int(round(p * sum(pairs_in)))
    L_inter = int(round(mu * L))
    L_intra = L - L_inter
    # intra: G(n_s, m_s) in each community (exact edge count, matches ER on average)
    for b, m_s, maxp in zip(blocks, _split(L_intra, pairs_in), pairs_in):
        _sample_pairs(rng, lambda b=b: rng.choice(b), lambda i, b=b: rng.choice(b),
                      m_s, lambda i, j: True, maxp, g)
    # inter: uniform over node pairs in different communities
    comm = np.concatenate([[s] * len(b) for s, b in enumerate(blocks)])
    max_inter = n * (n - 1) // 2 - sum(pairs_in)
    _sample_pairs(rng, lambda: rng.integers(n), lambda i: rng.integers(n),
                  L_inter, lambda i, j: comm[i] != comm[j], max_inter, g)
    return g


def modular_sf(n, c, gamma, m, mu, seed=1):
    """c equal static scale-free communities (exponent gamma, average degree m)."""
    rng = np.random.default_rng(seed)
    c = max(1, int(c))
    mu = 0.0 if c == 1 else float(mu)
    blocks = _blocks(n, c)
    g = _new_graph(n, blocks)
    alpha = 1.0 / (gamma - 1.0)
    # static-model weights, ranked within each community
    w = np.zeros(n)
    for b in blocks:
        w[b] = np.arange(1, len(b) + 1) ** (-alpha)
    comm = np.concatenate([[s] * len(b) for s, b in enumerate(blocks)])
    L = int(round(m * n / 2.0))
    L_inter = int(round(mu * L))
    L_intra = L - L_inter
    pairs_in = [len(b) * (len(b) - 1) // 2 for b in blocks]
    for b, m_s, maxp in zip(blocks, _split(L_intra, [len(b) for b in blocks]), pairs_in):
        pb = w[b] / w[b].sum()
        _sample_pairs(rng, lambda b=b, pb=pb: rng.choice(b, p=pb),
                      lambda i, b=b, pb=pb: rng.choice(b, p=pb),
                      m_s, lambda i, j: True, maxp, g)
    pw = w / w.sum()
    max_inter = n * (n - 1) // 2 - sum(pairs_in)
    _sample_pairs(rng, lambda: rng.choice(n, p=pw), lambda i: rng.choice(n, p=pw),
                  L_inter, lambda i, j: comm[i] != comm[j], max_inter, g)
    return g


def _read_network(path):
    """0/1 adjacency matrix (text, e.g. 0110... rows or whitespace/comma separated),
    or an edge list ("u v" per line). Returns an undirected graph."""
    with open(path) as f:
        lines = [l.strip() for l in f if l.strip() and not l.startswith('#')]
    if all(set(l) <= {'0', '1'} for l in lines) and len(lines[0]) == len(lines) > 2:
        a = np.array([[int(ch) for ch in l] for l in lines])                   # compact 0101 rows
    else:
        toks = [l.replace(',', ' ').split() for l in lines]
        if all(len(t) == len(lines) for t in toks) and len(lines) > 2:          # square matrix
            a = np.array([[float(x) for x in t] for t in toks])
        else:                                                                   # edge list
            g = nx.Graph()
            g.add_edges_from((t[0], t[1]) for t in toks)
            return nx.convert_node_labels_to_integers(g, ordering='sorted')
    assert a.shape[0] == a.shape[1], 'adjacency matrix in {} is not square'.format(path)
    return nx.from_numpy_array(((a + a.T) > 0).astype(int))


def from_file(path, subsample=0, seed=1):
    if not os.path.isabs(path) and not os.path.exists(path):
        here = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'datasets', path)
        path = here if os.path.exists(here) else path
    g = _read_network(path)
    g.remove_edges_from(list(nx.selfloop_edges(g)))
    if subsample:
        rng = np.random.default_rng(seed)
        keep = sorted(rng.choice(sorted(g.nodes()), size=int(subsample), replace=False).tolist())
        g = g.subgraph(keep).copy()
    g = nx.convert_node_labels_to_integers(g, ordering='sorted')
    nx.set_node_attributes(g, 0, 'community')
    return g


def build(message_type, n, rg, seed):
    """Dispatch used by relation_graph.generate_index; rg = cfg.RGRAPH."""
    if message_type == 'mod_er':
        return modular_er(n, rg.COMMUNITIES, rg.P, rg.MU, seed)
    if message_type == 'mod_sf':
        return modular_sf(n, rg.COMMUNITIES, rg.GAMMA, rg.AVG_DEGREE, rg.MU, seed)
    if message_type == 'file':
        g = from_file(rg.GRAPH_FILE, rg.SUBSAMPLE, seed)
        assert g.number_of_nodes() == n, (
            '{} has {} nodes; set RGRAPH.GROUP_NUM {} to use it'.format(
                rg.GRAPH_FILE, g.number_of_nodes(), g.number_of_nodes()))
        return g
    raise NotImplementedError(message_type)


def stats(g):
    """Summary used for logging/analysis: edges, mean degree, mixing, modularity."""
    comm = nx.get_node_attributes(g, 'community')
    parts = {}
    for v, s in comm.items():
        parts.setdefault(s, set()).add(v)
    L = g.number_of_edges()
    inter = sum(1 for u, v in g.edges() if comm[u] != comm[v])
    q = nx.algorithms.community.modularity(g, list(parts.values())) if L else 0.0
    lcc = [len(max(nx.connected_components(g.subgraph(p)), key=len)) if len(p) else 0
           for p in parts.values()]
    return {'nodes': g.number_of_nodes(), 'edges': L, 'mean_degree': 2.0 * L / g.number_of_nodes(),
            'mu_empirical': inter / L if L else 0.0, 'modularity': q,
            'communities': len(parts), 'community_lcc_sizes': lcc,
            'connected': nx.is_connected(g)}
