"""A student that searches for the planted groups itself: k-body units on all candidate groups, behind gates.

Every group of k spins is a candidate. Its unit contributes w_e z_e prod_{a in e} sigma_a, where z_e in [0, 1] is a
hard-concrete gate (Louizos, Welling and Kingma, ICLR 2018): during training z_e is a stretched, clipped sample of a
relaxed Bernoulli variable with a learned log-odds log_alpha_e, so the gates are differentiable but explore
stochastically and settle exactly at 0 or 1; at test time z_e is deterministic. An L0 penalty, lambda times the
expected number of open gates, makes each kept group pay for itself. An MLP of the reference width carries the
pairwise (and lower-order) part, as in the other students.

On +-1 spins the product monomial is the only genuinely k-body function of a group (the lower monomials are left to
the MLP), so one weight per candidate suffices. The number of candidates, C(n, k), is the search the other students
face implicitly; here it is explicit: 560 (n = 16), 4,960 (32), 41,664 (64) for k = 3.
"""

import itertools
import math

import numpy as np
import torch
import torch.nn as nn

BETA, GAMMA, ZETA = 2.0 / 3.0, -0.1, 1.1          # hard-concrete temperature and stretch (Louizos et al.)


def all_groups(n, k):
    return np.array(list(itertools.combinations(range(n), k)), dtype=np.int64)


class GatedStudent(nn.Module):
    def __init__(self, n, width, k=3, depth=2, init_open=0.5, chunk=2048, orders=None, candidates=None, mlp=True):
        super().__init__()
        self.use_mlp = mlp                         # False: the k-body units alone (no MLP on the spins)
        layers, d_in = [], n
        for _ in range(depth):
            layers += [nn.Linear(d_in, width), nn.ReLU()]
            d_in = width
        layers.append(nn.Linear(d_in, 1))
        self.mlp = nn.Sequential(*layers)
        # candidate groups of each order (default: only k); e.g. orders (2, 3) also searches two-spin products,
        # which an MLP otherwise has to construct itself
        self.orders = tuple(orders) if orders else (k,)
        self.k = k
        # candidate groups: all C(n, o) by default, or a given set per order (e.g. local groups of a lattice)
        given = candidates or {}
        for o in self.orders:
            H = given[o] if o in given else all_groups(n, o)
            self.register_buffer('H{}'.format(o), torch.as_tensor(np.asarray(H, dtype=np.int64)))
        self.H = getattr(self, 'H{}'.format(k)) if k in self.orders else None
        E = sum(len(getattr(self, 'H{}'.format(o))) for o in self.orders)
        self.n_candidates = E
        self.w = nn.Parameter(torch.zeros(E))
        self.log_alpha = nn.Parameter(torch.full((E,), math.log(init_open / (1 - init_open))))
        self.chunk = chunk

    def gates(self):
        if self.training:
            u = torch.rand_like(self.log_alpha).clamp(1e-6, 1 - 1e-6)
            s = torch.sigmoid((torch.log(u) - torch.log(1 - u) + self.log_alpha) / BETA)
        else:
            s = torch.sigmoid(self.log_alpha)
        return (s * (ZETA - GAMMA) + GAMMA).clamp(0.0, 1.0)

    def expected_open(self):
        """L0 penalty: expected number of open gates"""
        return torch.sigmoid(self.log_alpha - BETA * math.log(-GAMMA / ZETA)).sum()

    def _blocks(self, coef):
        i = 0
        for o in self.orders:
            H = getattr(self, 'H{}'.format(o))
            yield H, coef[i:i + len(H)]
            i += len(H)

    def forward(self, s):
        out = self.mlp(s).squeeze(-1) if self.use_mlp else s.new_zeros(len(s))
        coef = self.w * self.gates()
        for H, c in self._blocks(coef):
            if not self.training:                  # evaluation: only open gates, in chunks of samples
                keep = c != 0
                H, c = H[keep], c[keep]
                if len(c) == 0:
                    continue
                # samples per chunk: at most self.chunk, and at most ~4e7 gathered spins (large n: many open gates)
                rows = max(16, min(self.chunk, int(4e7 // (len(c) * H.shape[1]))))
                out = out + torch.cat([s[i:i + rows][:, H].prod(-1) @ c for i in range(0, len(s), rows)])
            else:
                out = out + s[:, H].prod(-1) @ c
        return out

    def open_groups(self, order=None):
        """open candidate groups of the given order (default: k); n_open() counts all orders"""
        order = order or self.k
        with torch.no_grad():
            was = self.training
            self.eval()
            z = self.gates()
            self.train(was)
        for (H, zz), o in zip(self._blocks(z), self.orders):
            if o == order:
                return H[zz > 0].cpu().numpy()
        return torch.zeros((0, order), dtype=torch.long).numpy()

    def n_open(self):
        with torch.no_grad():
            was = self.training
            self.eval()
            z = self.gates()
            self.train(was)
        return int((z > 0).sum())

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


def ica_first_layer(S, steps=300, seed=0, lr=0.02):
    """Unsupervised first layer for the search one layer up: an orthogonal W that makes the hidden units u = W s as
    non-Gaussian as possible on the training inputs S (N x n), by minimizing the mean fourth moment of u (independent
    component analysis with a kurtosis contrast; spins have the smallest fourth moment a unit-variance variable can
    have, mixtures of independent spins a larger one). No targets are used. Starts from a random orthogonal matrix;
    returns W (n x n, rows = hidden units) and its alignment with the input axes, the mean over hidden units of the
    largest squared weight (1 = every hidden unit is one input, 1/n-ish = random mixtures)."""
    g = torch.Generator().manual_seed(seed)
    S = torch.as_tensor(S, dtype=torch.float32)
    S = S - S.mean(0)
    n = S.shape[1]
    W = torch.linalg.qr(torch.randn(n, n, generator=g))[0].clone().requires_grad_(True)
    opt = torch.optim.Adam([W], lr=lr)
    for _ in range(steps):                          # projected gradient: a step, then back to the nearest orthogonal W
        loss = ((S @ W.T) ** 4).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            U, _, Vh = torch.linalg.svd(W, full_matrices=False)
            W.copy_(U @ Vh)
    W = W.detach()
    align = float((W ** 2).max(1).values.mean())
    return W, align


class HiddenGatedStudent(GatedStudent):
    """The gated search one layer up: the k-body units multiply hidden units u = W s (a dense linear layer of width
    h, learned, with no knowledge of the spins' groups) instead of input spins, as the three-body terms of the image
    networks act on hidden node groups. Candidates are all C(h, k) hidden k-tuples; the MLP on the spins carries the
    pairwise part as before. A product of k linear forms is a degree-k polynomial in the spins, so a hidden unit can
    learn to be one spin (and the search reduces to the input version) or any mixture; which it does is the question."""

    def __init__(self, n, width, k=3, depth=2, init_open=0.5, hidden=None, chunk=2048, mlp=True, identity=None):
        h = hidden or n
        super().__init__(n, width, k=k, depth=depth, init_open=init_open, chunk=chunk,
                         candidates={k: all_groups(h, k)}, mlp=mlp)
        self.first = nn.Linear(n, h, bias=False)
        nn.init.normal_(self.first.weight, std=1.0 / math.sqrt(n))
        if identity is not None:
            # start the first layer at the identity (each hidden unit one spin; h >= n, extra rows stay random) plus
            # `identity` times the random initialization: identity = 0 is the input-level search in disguise, 1 is a
            # random layer displaced by the identity; how far from the identity the search still works is the question
            with torch.no_grad():
                W = self.first.weight
                W.mul_(identity)
                W[:n, :n] += torch.eye(n)
        self.hidden = h
        self.identity = identity

    def forward(self, s):
        out = self.mlp(s).squeeze(-1) if self.use_mlp else s.new_zeros(len(s))
        u = self.first(s)
        coef = self.w * self.gates()
        for H, c in self._blocks(coef):
            if not self.training:
                keep = c != 0
                H, c = H[keep], c[keep]
                if len(c) == 0:
                    continue
                out = out + u[:, H].prod(-1) @ c
            else:
                out = out + u[:, H].prod(-1) @ c
        return out

    def spin_triples(self, top=1):
        """for each open hidden k-tuple, the spin k-tuples that dominate its polynomial: the coefficient of
        s_i s_j s_l in u_a u_b u_c is sum over the k! assignments of W_a,i W_b,j W_c,l (distinct i, j, l);
        returns, per open unit, the (coefficient share on its top spin tuple, that tuple) and the share of its
        weight on all distinct-spin monomials of degree k (the rest: lower-degree terms from repeated spins)"""
        import itertools
        W = self.first.weight.detach().cpu().numpy()
        n = W.shape[1]
        out = []
        for g in self.open_groups().tolist():
            rows = W[g]                                     # (k, n)
            # full tensor of products over spin indices
            T = rows[0]
            for r in rows[1:]:
                T = np.multiply.outer(T, r)
            k = len(g)
            # symmetrize over the assignment of hidden units to spin slots and keep distinct indices
            total = float(np.abs(T).sum() ** 1)  # total polynomial mass (all monomials, incl. repeated spins)
            coef = {}
            for idx in itertools.combinations(range(n), k):
                v = 0.0
                for perm in itertools.permutations(idx):
                    v += T[perm]
                coef[idx] = v
            mass = sum(abs(v) for v in coef.values())
            best = max(coef.items(), key=lambda kv: abs(kv[1]))
            out.append((abs(best[1]) / mass if mass > 0 else 0.0, best[0], mass / total if total > 0 else 0.0))
        return out

