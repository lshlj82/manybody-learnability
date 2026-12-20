#!/usr/bin/env python3

# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Optimizer."""

import torch

from pycls.config import cfg

import pycls.utils.lr_policy as lr_policy


def construct_optimizer(model):
    """Constructs the optimizer.

    Note that the momentum update in PyTorch differs from the one in Caffe2.
    In particular,

        Caffe2:
            V := mu * V + lr * g
            p := p - V

        PyTorch:
            V := mu * V + g
            p := p - lr * V

    where V is the velocity, mu is the momentum factor, lr is the learning rate,
    g is the gradient and p are the parameters.

    Since V is defined independently of the learning rate in PyTorch,
    when the learning rate is changed there is no need to perform the
    momentum correction by scaling V (unlike in the Caffe2 case).
    """
    # gate log-odds of GatedTripleSearch (HO.HYPEREDGES 'search') get no weight decay: decay would pull every gate
    # towards half open; the L0 penalty is their regularizer
    # The other parameters of the search path (triple weights, channel matrix, output gate) get HO.SEARCH_WEIGHT_DECAY
    # (default 0): the path is a product of these factors, and L2 decay on the factors of a product acts as an L1
    # penalty on the product, a second, uncalibrated selection rule that otherwise switches the path off before the
    # L0 penalty decides (seen in the search6 diagnostics: the path shrank at exactly the weight-decay rate).
    from pycls.models.higher_order import GatedTripleSearch
    search = {id(p) for m in model.modules() if isinstance(m, GatedTripleSearch)
              for n, p in m.named_parameters() if n != 'log_alpha'}
    gated = [p for n, p in model.named_parameters() if n.endswith('log_alpha')]
    path = [p for n, p in model.named_parameters() if id(p) in search]
    rest = [p for n, p in model.named_parameters() if not n.endswith('log_alpha') and id(p) not in search]
    groups = [{'params': rest, 'lr_mult': 1.0}] + \
        ([{'params': gated, 'weight_decay': 0.0, 'lr_mult': cfg.HO.GATE_LR_MULT}] if gated else []) + \
        ([{'params': path, 'weight_decay': cfg.HO.SEARCH_WEIGHT_DECAY, 'lr_mult': 1.0}] if path else [])
    return torch.optim.SGD(
        groups,
        lr=cfg.OPTIM.BASE_LR,
        momentum=cfg.OPTIM.MOMENTUM,
        weight_decay=cfg.OPTIM.WEIGHT_DECAY,
        dampening=cfg.OPTIM.DAMPENING,
        nesterov=cfg.OPTIM.NESTEROV
    )


def get_epoch_lr(cur_epoch):
    """Retrieves the lr for the given epoch (as specified by the lr policy)."""
    return lr_policy.get_epoch_lr(cur_epoch)


def set_lr(optimizer, new_lr):
    """Sets the optimizer lr to the specified value (times the group's lr_mult, if any)."""
    for param_group in optimizer.param_groups:
        param_group['lr'] = new_lr * param_group.get('lr_mult', 1.0)