"""A Kolmogorov-Arnold network (KAN) student for the k-body teachers.

A KAN [n, H, 1] (Liu et al. 2024) puts a learnable univariate function on every edge and only adds at the nodes:

    hidden h:  z_h = sum_a phi_ha(sigma_a),        output:  y = sum_h psi_h(z_h) + b.

On +-1 spins every function of one spin is affine, phi_ha(sigma) = u_ha + w_ha sigma, so the first layer is exactly
a linear layer, z = W sigma + u, and nothing is lost by writing it as one. The second layer keeps the KAN form: each
psi_h is a cubic B-spline on a grid plus a SiLU base term,

    psi_h(z) = a_h silu(z~) + sum_j c_hj B_j(z~),     z~ = standardized z_h (batch statistics, as BatchNorm),

so a hidden unit that adds the spins of a planted group and applies psi_h = (s^3 - 7s)/6 represents the group's
product exactly: the network is built to turn sums into products, the strongest pairwise-wired baseline we know of
for these teachers. The optional curvature penalty of Bagrow (2026), lambda * sum_h ||D2 c_h||^2 (second differences of
the spline coefficients), keeps the psi_h smooth.

Parameters: n H + H (linear layer) + H (G + order) (spline coefficients) + H (base weights) + 1 (output bias).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def kan_params(n, H, G=8, order=3):
    return n * H + H + H * (G + order) + H + 1


def kan_width_for(budget, n, G=8, order=3):
    """largest H with kan_params <= budget"""
    H = 1
    while kan_params(n, H + 1, G, order) <= budget:
        H += 1
    return H


class KANStudent(nn.Module):
    def __init__(self, n, H, G=8, order=3, grid_range=3.0):
        super().__init__()
        self.lin = nn.Linear(n, H)
        self.norm = nn.BatchNorm1d(H, affine=False)
        h = 2 * grid_range / G
        # uniform knots, extended by `order` on each side (Cox-de Boor)
        grid = torch.arange(-order, G + order + 1, dtype=torch.float32) * h - grid_range
        self.register_buffer('grid', grid)
        self.order = order
        self.coef = nn.Parameter(torch.randn(H, G + order) * 0.1)
        self.base = nn.Parameter(torch.randn(H) * 0.1)
        self.bias = nn.Parameter(torch.zeros(1))

    def basis(self, z):
        """B-spline basis values, (N, H, G + order)"""
        g = self.grid
        x = z.unsqueeze(-1)
        B = ((x >= g[:-1]) & (x < g[1:])).to(z.dtype)
        for p in range(1, self.order + 1):
            B = ((x - g[:-(p + 1)]) / (g[p:-1] - g[:-(p + 1)]) * B[..., :-1]
                 + (g[p + 1:] - x) / (g[p + 1:] - g[1:-p]) * B[..., 1:])
        return B

    def forward(self, s):
        z = self.norm(self.lin(s))
        spline = (self.basis(z) * self.coef).sum(-1)                            # (N, H)
        return (self.base * F.silu(z) + spline).sum(-1) + self.bias

    def penalty(self):
        """curvature penalty: squared second differences of the spline coefficients"""
        d2 = self.coef[:, 2:] - 2 * self.coef[:, 1:-1] + self.coef[:, :-2]
        return (d2 ** 2).sum()

    def n_params(self):
        return sum(p.numel() for p in self.parameters())
