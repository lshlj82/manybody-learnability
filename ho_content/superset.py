"""Interaction order of a function of d input variables (blocks).

For independent inputs, f has the ANOVA (Hoeffding/Sobol) decomposition f = sum_T f_T into orthogonal terms, each
depending on exactly the blocks in T, with variances sigma^2_T. The variance carried by terms of order k is
D_k = sum_{|T| = k} sigma^2_T, and Var f = sum_k D_k.

The difference operator over a set u, with the blocks outside u taken from a sample w,

    Delta_u(x, z; w) = sum_{v <= u} (-1)^{|u|-|v|} f(x_v : z_{u-v} : w_{-u}),

keeps only the terms f_T with T >= u. Two evaluations that share x_u, z_u but take the remaining blocks from
independent samples w, w' keep, in expectation, only T = u (a term with T > u averages to zero over a block outside
u). Hence

    pure   sigma^2_u = 2^-|u| E[ Delta_u(x, z; w) Delta_u(x, z; w') ]       (this module: D_r = sum_{|u|=r})
    superset  Y^2_u  = 2^-|u| E[ Delta_u(x, z; z)^2 ] = sum_{T >= u} sigma^2_T   (Hooker 2004; Liu and Owen 2006)

D_3 / Var f is the fraction of the variance in interactions of exactly three blocks; D_{>3} = Var f - D_1 - D_2 -
D_3 collects everything of higher order. All D_k and Var f refer to the product measure; for dependent blocks the
variance of f on the data (V_data, also returned) differs from it.

Hybrid points are drawn from the product of the marginals: for dependent blocks (image patches, hidden units of a
network) they leave the data distribution, and the decomposition describes the function there.
"""

import itertools
from math import comb

import numpy as np
import torch


def _eval_delta(f, x, z, w, blocks, u):
    """Delta_u(x, z; w) for each pair, outputs flattened: (B, n_out)."""
    r = len(u)
    delta = 0
    for size in range(r + 1):
        for v in itertools.combinations(u, size):
            h = w.clone()
            for b in u:
                h[:, blocks[b]] = (x if b in v else z)[:, blocks[b]]
            delta = delta + (-1) ** (r - size) * f(h).reshape(len(x), -1)
    return delta


@torch.no_grad()
def pure_importance(f, x, z, w, w2, blocks, u):
    """per-sample estimates of sigma^2_u (B,), summed over outputs"""
    a = _eval_delta(f, x, z, w, blocks, u)
    b = _eval_delta(f, x, z, w2, blocks, u)
    return (a * b).sum(1) / 2 ** len(u)


@torch.no_grad()
def order_spectrum(f, samples, blocks, max_order=3, n_sets=None, seed=0, scramble=True):
    """D_1..D_max_order and Var f. samples: (4B, D) rows from the data (or any distribution), split into the
    independent sets x, z, w, w'; with scramble (default) every block of every point is drawn from a different
    sample, so that all evaluations are on the product of the block marginals, where the decomposition is defined
    (for independent blocks this changes nothing but the noise). For order r, all C(d, r) sets are used when n_sets is None or larger, otherwise a
    uniform random sample of n_sets sets scaled to the full sum. Standard errors combine the sampling of the pairs
    (independent) and of the sets (finite-population corrected)."""
    B = len(samples) // 4
    x, z, w, w2 = (samples[i * B:(i + 1) * B] for i in range(4))
    d = len(blocks)
    rng = np.random.default_rng(seed)
    fx, fz = f(x).reshape(B, -1), f(z).reshape(B, -1)
    var_data = ((fx - fz) ** 2).sum(1).double() / 2
    # the decomposition lives on the product of the block marginals: its total variance, from points whose every
    # block comes from a different sample (equal to the data variance only for independent blocks)
    g = torch.Generator().manual_seed(seed)

    def scrambled(pool):
        h = pool.clone()
        for b in blocks:
            h[:, b] = pool[torch.randperm(B, generator=g)][:, b]
        return h
    if scramble:
        x, z, w, w2 = (scrambled(p) for p in (x, z, w, w2))
    var = ((f(w).reshape(B, -1) - f(w2).reshape(B, -1)) ** 2).sum(1).double() / 2
    out = {'d': d, 'B': B, 'V': float(var.mean()), 'V_se': float(var.std() / np.sqrt(B)),
           'V_data': float(var_data.mean()), 'sets': {}}
    for r in range(1, max_order + 1):
        total = comb(d, r)
        if n_sets is None or n_sets >= total:
            us = list(itertools.combinations(range(d), r))
        else:
            us = set()
            while len(us) < n_sets:
                us.add(tuple(sorted(rng.choice(d, r, replace=False).tolist())))
            us = sorted(us)
        vals = torch.stack([pure_importance(f, x, z, w, w2, blocks, u) for u in us]).double()   # (n_u, B)
        per_pair = vals.mean(0) * total
        set_means = vals.mean(1).cpu().numpy()
        se = per_pair.std().item() / np.sqrt(B)
        if len(us) < total:
            se = np.hypot(se, total * set_means.std(ddof=1) / np.sqrt(len(us)) * np.sqrt(1 - len(us) / total))
        out['D%d' % r] = float(per_pair.mean())
        out['D%d_se' % r] = float(se)
        out['sets'][r] = (np.array(us), set_means)
    out['Dhigh'] = out['V'] - sum(out['D%d' % r] for r in range(1, max_order + 1))
    return out


def fractions(o, max_order=3):
    """D_r / Var f, and the remainder of higher order"""
    fr = {'f%d' % r: o['D%d' % r] / o['V'] for r in range(1, max_order + 1)}
    fr['fhigh'] = o['Dhigh'] / o['V']
    return fr


def concentration(o, r=3, top=None):
    """share of D_r carried by the `top` largest sets (default: as many as needed is not known; give top)"""
    v = np.sort(o['sets'][r][1])[::-1]
    return float(v[:top].sum() / v.sum()) if top else None


@torch.no_grad()
def pure_for_sets(f, samples, blocks, sets, seed=0, scramble=True):
    """sigma^2_u for each given set u (same estimator and product measure as order_spectrum); returns the per-set
    means (n_sets,), their standard errors over sample pairs, and Var f on the product measure"""
    B = len(samples) // 4
    x, z, w, w2 = (samples[i * B:(i + 1) * B] for i in range(4))
    g = torch.Generator().manual_seed(seed)

    def scrambled(pool):
        h = pool.clone()
        for b in blocks:
            h[:, b] = pool[torch.randperm(B, generator=g)][:, b]
        return h
    if scramble:
        x, z, w, w2 = (scrambled(p) for p in (x, z, w, w2))
    var = ((f(w).reshape(B, -1) - f(w2).reshape(B, -1)) ** 2).sum(1).double() / 2
    vals = torch.stack([pure_importance(f, x, z, w, w2, blocks, tuple(u)) for u in sets]).double()   # (n_u, B)
    return vals.mean(1).cpu().numpy(), (vals.std(1) / np.sqrt(B)).cpu().numpy(), float(var.mean())
