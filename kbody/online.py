"""Online training on the XORSAT and K-SAT teachers: a fresh batch of samples at every step, each sample seen once.

The number of samples and the training time are then the same quantity, N = steps x batch, and no training budget
has to be chosen: a run goes on until the three-spin part of the teacher is learned or a cap is reached, and the
thresholds N_d are read from the trajectory of the overlaps

    ov_d = <f y_d> / <y_d^2>      (y_d: the part of the teacher of order d, on a fixed test set)

as the number of samples after which ov_d stays above 0.7. The student is the pairwise MLP of the offline sweeps
(two hidden layers, four times the reference parameters; kbody.train 'pairwise_x4_long'), trained with AdamW at a
constant learning rate, the one free parameter of the protocol.
"""

import os
import time

import numpy as np
import torch

from kbody.student import Student, mlp_params, width_for
from kbody.teacher import Teacher

LEVEL = 0.7


def threshold(samples, ov, level=LEVEL):
    """samples after which ov stays at or above `level` (interpolated in log N); None if it does not at the end"""
    ov = np.asarray(ov, dtype=float)
    if len(ov) == 0 or ov[-1] < level:
        return None
    below = np.nonzero(ov < level)[0]
    if len(below) == 0:
        return float(samples[0])
    i = below[-1]                                          # the last evaluation below the level
    x0, x1 = np.log(samples[i]), np.log(samples[i + 1])
    return float(np.exp(x0 + (level - ov[i]) / (ov[i + 1] - ov[i]) * (x1 - x0)))


def run_online(teacher_kind, n, lr, seed=0, k=3, m=None, max_samples=2 * 10 ** 8, bs=128, wd=1e-4, noise=0.1,
               ref_width=64, budget_mult=4, width_per_spin=None, width=None, depth=2, n_test=10000, growth=1.08, done_level=0.9, done_evals=4,
               save_dir=None):
    """one online run; returns a row with the thresholds N1, N2, N3 (samples) and the final overlaps"""
    torch.set_num_threads(1)
    t0 = time.time()
    base, _, realization = teacher_kind.partition('#')
    fixed_m = m is not None and m != n // 2
    m = m or n // 2
    T = Teacher(n=n, k=k, m=m, kind=base, noise=noise, seed=int(realization) if realization else 0)
    assert hasattr(T, 'terms'), 'online training needs an xorsat or ksat teacher'
    terms = [(torch.as_tensor(idx, dtype=torch.long), torch.as_tensor(c, dtype=torch.float32))
             for _, (idx, c) in sorted(T.terms.items())]
    st, _ = T.sample(n_test, seed=999999)
    parts = {d: v for d, v in T.parts(st.astype(np.float64)).items()}
    xt = torch.from_numpy(st)

    # hidden width: from a budget of parameters (as in the offline sweeps), or proportional to the system
    wabs = width                                           # a given width, the same at every size
    width = wabs or (width_per_spin * n if width_per_spin else width_for(budget_mult * mlp_params(n, ref_width, 2), n, depth))
    torch.manual_seed(seed)
    model = Student(n, width, depth, None)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    g = torch.Generator().manual_seed(1000 + seed)

    max_steps = max_samples // bs
    next_eval, traj, high = 5, [], 0
    for step in range(1, max_steps + 1):
        s = torch.randint(0, 2, (bs, n), generator=g).float() * 2 - 1
        y = sum((s[:, idx].prod(-1) * c).sum(1) for idx, c in terms) + noise * torch.randn(bs, generator=g)
        loss = ((model(s) - y) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if step >= next_eval or step == max_steps:
            next_eval = max(step + 5, int(step * growth))
            with torch.no_grad():
                model.eval(); pr = model(xt).numpy().reshape(-1).astype(np.float64); model.train()
            ov = {d: float((pr * v).mean() / (v ** 2).mean()) for d, v in parts.items()}
            traj.append([step * bs] + [ov[d] for d in sorted(parts)])
            high = high + 1 if ov[k] >= done_level else 0
            if high >= done_evals:                         # the highest order is learned and stays learned
                break
    traj = np.array(traj)
    orders = sorted(parts)
    row = dict(teacher=teacher_kind, n=n, k=k, m=m, lr=lr, bs=bs, seed=seed, mult='' if (width_per_spin or wabs) else budget_mult,
               wn='' if wabs else (width_per_spin or ''), wabs=wabs or '', width=width,
               samples=int(traj[-1, 0]),
               seconds=round(time.time() - t0, 1))
    for j, d in enumerate(orders):
        th = threshold(traj[:, 0], traj[:, 1 + j])
        row['N%d' % d] = '' if th is None else int(round(th))
        row['ov%d' % d] = round(float(traj[-1, 1 + j]), 4)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        np.savez_compressed(os.path.join(save_dir, '{}_n{}{}_lr{:g}{}_s{}.npz'.format(
            teacher_kind.replace('#', 'r'), n, '_m{}'.format(m) if fixed_m else '', lr, ('_k{}'.format(k) if k != 3 else '') + '_w{}'.format(wabs) if wabs else '_w{}n'.format(width_per_spin) if width_per_spin else ('' if budget_mult == 4 else '_x{}'.format(budget_mult)), seed)), traj=traj, orders=np.array(orders))
    return row
