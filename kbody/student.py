"""Students: an MLP (pairwise interactions, the complete relational graph of You et al., ICML 2020) plus optional k-body units.

A k-body unit on a group e = (a, b, c) of inputs is a channel-wise product, the input-level analog of the 3-body
layer's x_j * x_k:

    u_e(sigma) = sum_c w_ec prod_{a in e} (alpha_eac sigma_a + beta_eac),

whose expansion contains every monomial of the group up to sigma_a sigma_b sigma_c. All students have the same number
of parameters: the MLP width is chosen so that MLP + units match the budget of the reference pairwise MLP.
"""

import torch
import torch.nn as nn


def mlp_params(n, width, depth):
    return n * width + width + (depth - 1) * (width * width + width) + width + 1


def unit_params(M, k, C):
    return M * (2 * k * C + C)


def width_for(budget, n, depth, extra=0):
    """largest MLP width with mlp_params + extra <= budget"""
    w = 1
    while mlp_params(n, w + 1, depth) + extra <= budget:
        w += 1
    return w


class Student(nn.Module):
    def __init__(self, n, width, depth=2, hyperedges=None, channels=4):
        super().__init__()
        layers, d_in = [], n
        for _ in range(depth):
            layers += [nn.Linear(d_in, width), nn.ReLU()]
            d_in = width
        layers.append(nn.Linear(d_in, 1))
        self.mlp = nn.Sequential(*layers)
        self.has_units = hyperedges is not None and len(hyperedges) > 0
        if self.has_units:
            H = torch.as_tensor(hyperedges, dtype=torch.long)
            M, k = H.shape
            self.register_buffer('H', H)
            self.alpha = nn.Parameter(torch.randn(M, k, channels) * 0.5)
            self.beta = nn.Parameter(torch.randn(M, k, channels) * 0.5)
            self.w = nn.Parameter(torch.zeros(M, channels))      # units start switched off

    def forward(self, s):
        out = self.mlp(s).squeeze(-1)
        if self.has_units:
            x = s[:, self.H]                                      # (N, M, k)
            f = torch.prod(x[..., None] * self.alpha + self.beta, dim=2)   # (N, M, C)
            out = out + (f * self.w).sum((1, 2))
        return out

    def n_params(self):
        return sum(p.numel() for p in self.parameters())
