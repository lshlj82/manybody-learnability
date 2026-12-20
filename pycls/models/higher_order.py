#!/usr/bin/env python3

"""Higher-order (3-body) relational-graph layers.

A relational-graph layer (graph2nn) updates node i with pairwise messages,

    x_i' = sigma( sum_j  W_ij x_j ),             (i, j) an edge of the relational graph

where a node is a block of channels and W_ij a weight block. The higher-order
layer adds 3-body messages over a set of hyperedges (i; j, k):

    x_i' = sigma( sum_j W_ij x_j  +  sum_{(i;j,k)} T_ijk (x_j * x_k) ),

with x_j * x_k the channel-wise product of the two source nodes and T_ijk a weight
block per hyperedge (zero-padded where node sizes differ). This is the 3-body
analog of graph2nn's per-edge weight block, cf. the sum_jk g(x_j, x_k) term of
x_i^(r+1) = sigma[ sum_j f(x_j) + sum_jk g(x_j, x_k) + ... ].

Hyperedge sets (HO.HYPEREDGES):
  'triangles'  every triangle {a, b, c} of the pairwise relational graph gives the
               three hyperedges (a; b, c), (b; a, c), (c; a, b)
  'random'     the same number of node triples, drawn uniformly from all triples
               (control: same number of 3-body terms, no relation to the graph)
  'wedges'     open wedges of the graph: (i; j, k) with j and k neighbors of i but not of
               each other (same neighborhoods as the graph, no closed structure), count-matched
               to the oriented triangle hyperedges
HO.DENSITY keeps that fraction of the triangles (and the other sets match the count).

HO.PER_NODE c > 0 instead gives every node i the same number c_i of hyperedges with target i in
all three sets, c_i = min(c, #triangles at i, #open wedges at i), so the sets differ only in
which pair (j, k) feeds node i: a pair of adjacent neighbors (triangles), a pair of non-adjacent
neighbors (wedges), or any pair of other nodes (random).

HO.GATE multiplies the 3-body term by a learned per-channel gate initialized at zero, so training
starts from the pairwise model.

HO.SENDERS 3 (with HO.PER_NODE > 0) gives every node three senders instead of two: messages
T_ijkl (x_j * x_k * x_l), a product of order three, the four-node interaction that matches a three-spin coupling
(the "h(x_j, x_k, x_l)" term; see the paragraph "Three senders" of the paper's CIFAR-10 section). The hyperedge sets keep their names:
  'triangles'  j, k, l are neighbors of i that form a triangle, so {i, j, k, l} is a 4-clique of the graph
  'wedges'     j, k, l are neighbors of i that do not form a triangle (open: the same neighborhood, no closed
               structure)
  'random'     any three other nodes
with the same per-node counts c_i = min(c, #closed triples at i, #open triples at i) in all three sets.
"""

import itertools
import math

import numpy as np
import torch
import torch.nn as nn

from pycls.models.relation_graph import compute_size


def undirected_edges(edge_index):
    """edge_index (with self-loops / both directions) -> set of (a, b), a < b."""
    return {(int(min(a, b)), int(max(a, b))) for a, b in edge_index if a != b}


def triangles(edges, n):
    nbr = [set() for _ in range(n)]
    for a, b in edges:
        nbr[a].add(b)
        nbr[b].add(a)
    tri = []
    for a in range(n):
        for b in nbr[a]:
            if b <= a:
                continue
            for c in nbr[a] & nbr[b]:
                if c > b:
                    tri.append((a, b, c))
    return tri


def _neighbors(edges, n):
    nbr = [set() for _ in range(n)]
    for a, b in edges:
        nbr[a].add(b)
        nbr[b].add(a)
    return nbr


def _local_pairs(nbr, i):
    """Pairs of neighbors of i, split into adjacent (triangles) and non-adjacent (open wedges)."""
    nb = sorted(nbr[i])
    closed, open_ = [], []
    for x in range(len(nb)):
        for y in range(x + 1, len(nb)):
            (closed if nb[y] in nbr[nb[x]] else open_).append((nb[x], nb[y]))
    return closed, open_


KINDS = {'triangles': 0, 'wedges': 1, 'random': 2}


def make_hyperedges(edge_index, n, kind='triangles', density=1.0, seed=1, per_node=0, senders=2):
    """Return ((E, 1 + senders) int array of hyperedges (target i, sources j < k [< l]), number of triangles)."""
    if kind not in KINDS:
        raise NotImplementedError('HO.HYPEREDGES {}'.format(kind))
    und = undirected_edges(edge_index)
    tri = triangles(und, n)
    if senders == 3:
        assert per_node > 0, 'HO.SENDERS 3 needs HO.PER_NODE > 0'
        return _per_node_hyperedges3(und, n, kind, per_node, seed), len(tri)
    assert senders == 2, 'HO.SENDERS {}'.format(senders)
    if per_node:
        return _per_node_hyperedges(und, n, kind, per_node, seed), len(tri)
    rng = np.random.default_rng(seed)
    m = int(round(density * len(tri)))
    if kind == 'triangles':
        idx = np.sort(rng.choice(len(tri), size=m, replace=False)) if m < len(tri) else np.arange(len(tri))
        sets = [tri[i] for i in idx]
    elif kind == 'random':
        total = n * (n - 1) * (n - 2) // 6
        m = min(m, total)
        chosen = set()
        while len(chosen) < m:
            s = tuple(sorted(rng.choice(n, size=3, replace=False).tolist()))
            chosen.add(s)
        sets = sorted(chosen)
    else:   # wedges: oriented by their center, matched to the 3m oriented triangle hyperedges
        nbr = _neighbors(und, n)
        wedges = [(i, j, k) for i in range(n) for j, k in _local_pairs(nbr, i)[1]]
        size = min(3 * m, len(wedges))
        idx = np.sort(rng.choice(len(wedges), size=size, replace=False))
        return np.array([wedges[t] for t in idx], dtype=np.int64).reshape(-1, 3), len(tri)
    he = []
    for a, b, c in sets:
        he += [(a, b, c), (b, a, c), (c, a, b)]
    return np.array(he, dtype=np.int64).reshape(-1, 3), len(tri)


def _per_node_hyperedges(und, n, kind, c, seed):
    nbr = _neighbors(und, n)
    he = []
    for i in range(n):
        closed, open_ = _local_pairs(nbr, i)
        ci = min(c, len(closed), len(open_))
        if ci == 0:
            continue
        rng = np.random.default_rng([seed, i, KINDS[kind]])
        if kind == 'random':
            others = [v for v in range(n) if v != i]
            pairs = set()
            while len(pairs) < ci:
                j, k = sorted(rng.choice(others, size=2, replace=False).tolist())
                pairs.add((j, k))
            pairs = sorted(pairs)
        else:
            pool = closed if kind == 'triangles' else open_
            pairs = [pool[t] for t in np.sort(rng.choice(len(pool), size=ci, replace=False))]
        he += [(i, j, k) for j, k in pairs]
    return np.array(he, dtype=np.int64).reshape(-1, 3)


def _local_triples(nbr, i):
    """Triples of neighbors of i, split into closed (a triangle: with i a 4-clique) and open (not a triangle)."""
    nb = sorted(nbr[i])
    closed, open_ = [], []
    for x, y, z in itertools.combinations(nb, 3):
        (closed if (y in nbr[x] and z in nbr[x] and z in nbr[y]) else open_).append((x, y, z))
    return closed, open_


def _per_node_hyperedges3(und, n, kind, c, seed):
    nbr = _neighbors(und, n)
    he = []
    for i in range(n):
        closed, open_ = _local_triples(nbr, i)
        ci = min(c, len(closed), len(open_))
        if ci == 0:
            continue
        rng = np.random.default_rng([seed, i, KINDS[kind], 3])
        if kind == 'random':
            others = [v for v in range(n) if v != i]
            trip = set()
            while len(trip) < ci:
                trip.add(tuple(sorted(rng.choice(others, size=3, replace=False).tolist())))
            trip = sorted(trip)
        else:
            pool = closed if kind == 'triangles' else open_
            trip = [pool[t] for t in np.sort(rng.choice(len(pool), size=ci, replace=False))]
        he += [(i,) + t for t in trip]
    return np.array(he, dtype=np.int64).reshape(-1, 4)


def _node_index(channels, n):
    """Channel indices of each node (same contiguous blocks as graph2nn's masks),
    padded with `channels` (index of an appended zero column)."""
    sizes = compute_size(channels, n)
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    dmax = int(sizes.max())
    idx = np.full((n, dmax), channels, dtype=np.int64)
    for i, (s, z) in enumerate(zip(starts, sizes)):
        idx[i, :z] = np.arange(s, s + z)
    return idx, sizes


class HyperTalkLinear(nn.Module):
    """3-body relational-graph term for MLPs: y_i = sum_(i;j,k) T_ijk (x_j * x_k).

    form 'hadamard' (default): the channel-wise product of the two source nodes' channels.
    form 'projected': y_i = sum T_ijk ((U x_j) * (V x_k)) with learned d x d projections U, V shared by all nodes of
    the layer (low-rank bilinear form): the network learns which features to multiply. U and V start as identities,
    so the layer starts as the Hadamard form.
    """

    def __init__(self, in_channels, out_channels, group_num, hyperedges, init_std=0.01, gate=False, form='hadamard'):
        super(HyperTalkLinear, self).__init__()
        self.in_features, self.out_features, self.group_num = in_channels, out_channels, group_num
        idx_in, s_in = _node_index(in_channels, group_num)
        idx_out, s_out = _node_index(out_channels, group_num)
        he = np.asarray(hyperedges, dtype=np.int64)
        he = he.reshape(-1, he.shape[1] if he.ndim == 2 else 3)
        self.senders = he.shape[1] - 1              # 2: x_j * x_k; 3: x_j * x_k * x_l
        self.num_hyperedges = len(he)
        assert len(he) == 0 or (he.min() >= 0 and he.max() < group_num), \
            'hyperedges refer to nodes outside 0..{}'.format(group_num - 1)
        E, din, dout = len(he), idx_in.shape[1], idx_out.shape[1]
        # effective sizes: the product of the senders exists on the smallest sender's channels
        d_eff = s_in[he[:, 1:]].min(1) if E else np.zeros(0, dtype=int)
        o_eff = s_out[he[:, 0]] if E else np.zeros(0, dtype=int)
        tmask = np.zeros((E, dout, din), dtype=np.float32)
        for e in range(E):
            tmask[e, :o_eff[e], :d_eff[e]] = 1.0
        self.register_buffer('idx_in', torch.from_numpy(idx_in), persistent=False)
        self.register_buffer('idx_out', torch.from_numpy(idx_out.reshape(-1)), persistent=False)
        self.register_buffer('he', torch.from_numpy(he), persistent=False)
        self.register_buffer('tmask', torch.from_numpy(tmask), persistent=False)
        self.weight = nn.Parameter(torch.randn(E, dout, din) * init_std)
        # bookkeeping used by params_count / flops_count (effective, unpadded sizes)
        eff_params = int((d_eff * o_eff).sum())
        self.params_scale = eff_params / max(1, self.weight.numel())
        self.flops = int(((self.senders - 1) * d_eff + d_eff * o_eff).sum())   # products + weighted sums, per sample
        # optional per-output-channel gate, initialized at zero (training starts from the pairwise model)
        self.gate = nn.Parameter(torch.zeros(out_channels)) if gate else None
        if gate:
            self.flops += out_channels
        self.num_params = eff_params + (out_channels if gate else 0)
        assert form in ('hadamard', 'projected'), form
        assert form == 'hadamard' or self.senders == 2, 'the projected form is for two senders only' 
        self.form = form
        if form == 'projected':
            self.U = nn.Parameter(torch.eye(din))
            self.V = nn.Parameter(torch.eye(din))
            d_mean = float(s_in.mean())
            # two projections of every node's state: 2 * n * d^2 multiply-adds per sample
            self.flops += int(round(2 * group_num * d_mean * d_mean))
            self.num_params += 2 * din * din

    def forward(self, x):
        B = x.shape[0]
        if self.num_hyperedges == 0:
            return x.new_zeros(B, self.out_features)   # (a gate, if any, then receives no gradient)
        xp = torch.cat([x, x.new_zeros(B, 1)], dim=1)                 # padded input
        X = xp[:, self.idx_in]                                         # B x n x din
        if self.form == 'projected':
            P = (X @ self.U.t())[:, self.he[:, 1]] * (X @ self.V.t())[:, self.he[:, 2]]
        else:
            P = X[:, self.he[:, 1]] * X[:, self.he[:, 2]]              # B x E x din
            if self.senders == 3:
                P = P * X[:, self.he[:, 3]]
        Y = torch.einsum('bei,eoi->beo', P, self.weight * self.tmask)  # B x E x dout
        # accumulate in Y's dtype (float16/bfloat16 under autocast)
        S = Y.new_zeros(B, self.group_num, Y.shape[2]).index_add_(1, self.he[:, 0], Y)
        out = Y.new_zeros(B, self.out_features + 1).index_add_(1, self.idx_out, S.reshape(B, -1))
        out = out[:, :self.out_features]
        return out * self.gate if self.gate is not None else out

    def extra_repr(self):
        return 'in_features={}, out_features={}, nodes={}, hyperedges={}, senders={}, gate={}, form={}'.format(
            self.in_features, self.out_features, self.group_num, self.num_hyperedges, self.senders,
            self.gate is not None, self.form)


# --------------------------------------------------------------------------------------------------------------------
# Searching for useful triples (HO.HYPEREDGES 'search'): every node triple is a candidate, behind a gate
# --------------------------------------------------------------------------------------------------------------------
_BETA, _GAMMA, _ZETA = 2.0 / 3.0, -0.1, 1.1      # hard-concrete gates (Louizos, Welling and Kingma, ICLR 2018)


class GatedTripleSearch(nn.Module):
    """3-body term over all C(n, 3) node triples, each behind a hard-concrete gate (an L0 penalty, applied by the
    training loop through l0_penalty(), keeps a triple only when it pays for itself):

        y_i = A ( sum_{j<k} z_{ijk} w_{i;jk} (x_j * x_k) ),     z_{ijk} = gate of the unordered triple {i, j, k},

    with one scalar weight per oriented triple (i; j, k), one gate per unordered triple (shared by its three
    orientations), and one channel-mixing matrix A per layer (d_out x d_in, padded node blocks as in
    HyperTalkLinear). The weight block of a triple is thus w_{i;jk} A: a scalar per triple instead of a full
    T_ijk block, which keeps the search affordable (n^3 scalars instead of n^3 d^2 weights). All triples are
    computed at once as a quadratic form over nodes, S[b,i,c] = sum_{j,k} W[i,j,k] X[b,j,c] X[b,k,c].

    Not FLOPs-matched: the search runs on top of a pairwise network of the reference width, and its compute
    (about n^3 d multiply-adds per sample) is reported separately (search_flops), like the gated students of Line B.
    A per-output-channel gate initialized at zero (as HO.GATE) makes training start from the pairwise network.
    """

    def __init__(self, in_channels, out_channels, group_num, init_std=0.01, init_open=0.5, out_init=0.0):
        super(GatedTripleSearch, self).__init__()
        n = group_num
        self.in_features, self.out_features, self.group_num = in_channels, out_channels, n
        idx_in, s_in = _node_index(in_channels, n)
        idx_out, s_out = _node_index(out_channels, n)
        self.register_buffer('idx_in', torch.from_numpy(idx_in), persistent=False)
        self.register_buffer('idx_out', torch.from_numpy(idx_out.reshape(-1)), persistent=False)
        din, dout = idx_in.shape[1], idx_out.shape[1]
        tri = np.array(list(itertools.combinations(range(n), 3)), dtype=np.int64)          # (T, 3), a < b < c
        self.register_buffer('triples', torch.from_numpy(tri), persistent=False)
        T = len(tri)
        # tensor positions of the three orientations of each triple: (i; j, k) with j < k
        a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
        flat = np.concatenate([a * n * n + b * n + c, b * n * n + a * n + c, c * n * n + a * n + b])
        self.register_buffer('flat', torch.from_numpy(flat), persistent=False)
        self.register_buffer('gate_of', torch.from_numpy(np.tile(np.arange(T), 3)), persistent=False)
        self.w = nn.Parameter(torch.randn(3 * T) * init_std)
        self.log_alpha = nn.Parameter(torch.full((T,), math.log(init_open / (1 - init_open))))
        self.A = nn.Parameter(torch.eye(dout, din))
        self.out_gate = nn.Parameter(torch.full((out_channels,), float(out_init)))
        self.num_candidates = T
        self.search_flops = int(n ** 3 * float(s_in.mean()) + n * din * dout)
        self.flops, self.num_params = 0, 0           # not counted in FLOPs / parameter matching (see above)

    def gates(self):
        if self.training:
            u = torch.rand_like(self.log_alpha).clamp(1e-6, 1 - 1e-6)
            s = torch.sigmoid((torch.log(u) - torch.log(1 - u) + self.log_alpha) / _BETA)
        else:
            s = torch.sigmoid(self.log_alpha)
        return (s * (_ZETA - _GAMMA) + _GAMMA).clamp(0.0, 1.0)

    def expected_open(self):
        return torch.sigmoid(self.log_alpha - _BETA * math.log(-_GAMMA / _ZETA)).sum()

    def diagnostics(self):
        """RMS of the output gate and of the triple weights, and the spread (std) of the gate log-odds: if the data act
        on the gates, the spread grows; if only the L0 penalty does, all gates move together"""
        with torch.no_grad():
            return (float(self.out_gate.pow(2).mean().sqrt()), float(self.w.pow(2).mean().sqrt()),
                    float(self.log_alpha.std()))

    def open_triples(self):
        with torch.no_grad():
            was = self.training
            self.eval()
            z = self.gates()
            self.train(was)
        return self.triples[z > 0].cpu().numpy()

    def forward(self, x):
        B, n = x.shape[0], self.group_num
        xp = torch.cat([x, x.new_zeros(B, 1)], dim=1)
        X = xp[:, self.idx_in]                                              # B x n x din
        coef = self.w * self.gates()[self.gate_of]
        W = x.new_zeros(n * n * n).index_put((self.flat,), coef.to(x.dtype)).view(n, n, n)
        Z = torch.einsum('ijk,bkc->bijc', W, X)                             # B x n x n x din
        S = (Z * X[:, None]).sum(2)                                          # B x n x din
        Y = S @ self.A.t()                                                   # B x n x dout
        out = Y.new_zeros(B, self.out_features + 1).index_add_(1, self.idx_out, Y.reshape(B, -1))
        return out[:, :self.out_features] * self.out_gate

    def extra_repr(self):
        return 'in_features={}, out_features={}, nodes={}, candidate triples={}, search flops={}'.format(
            self.in_features, self.out_features, self.group_num, self.num_candidates, self.search_flops)


def l0_penalty(model, n_train, c=1.0):
    """L0 penalty of all GatedTripleSearch modules: c * log(#candidates) / n_train per expected open gate, in
    nats per sample (the risk-inflation criterion for selecting among that many candidates)"""
    total = None
    for m in model.modules():
        if isinstance(m, GatedTripleSearch):
            p = c * math.log(m.num_candidates) / n_train * m.expected_open()
            total = p if total is None else total + p
    return total
