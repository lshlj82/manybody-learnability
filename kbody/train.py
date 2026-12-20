"""One run: teacher, N training samples, a student, training with a validation split, test error.

Error = fraction of variance unexplained (FVU) on 10,000 fresh test samples: 0 is perfect, 1 is predicting the mean;
the noise floor is noise^2 / (1 + noise^2) (about 0.01 for noise 0.1).
"""

import itertools
from math import comb
import os
import time

import numpy as np
import torch

from kbody.placement import place
from kbody.gated import GatedStudent
from kbody.kan import KANStudent, kan_width_for
from kbody.student import Student, mlp_params, unit_params, width_for
from kbody.lattice import T_C_BAXTER_WU, local_candidates
from kbody.teacher import LATTICE, Teacher

# students: (placement or None, MLP depth, parameter budget multiple, training-length multiple)
STUDENTS = {
    'pairwise': (None, 2, 1, 1),
    'pairwise_deep': (None, 4, 1, 1),
    'oracle': ('oracle', 2, 1, 1),
    'mixed50': ('mixed', 2, 1, 1),
    'triangles': ('triangles', 2, 1, 1),
    'wedges': ('wedges', 2, 1, 1),
    'random': ('random', 2, 1, 1),
    # stronger pairwise baselines (Line B): 4x the parameters, 5x the training, or both
    'pairwise_x4': (None, 2, 4, 1),
    'pairwise_long': (None, 2, 1, 5),
    'pairwise_x4_long': (None, 2, 4, 5),
    'pairwise_x4_long_x4': (None, 2, 4, 20),               # four times the training steps (docs/ksat_followup.md, G)
    'pairwise_x4_long_x16': (None, 2, 4, 80),              # sixteen times (docs/ksat_followup.md, H)
    'pairwise_deep_x4_long': (None, 4, 4, 5),
    # KAN students (kbody/kan.py): placement 'kan', depth unused; curvature penalty strength in KAN_LAMBDA
    'kan': ('kan', 1, 1, 1),
    'kan_smooth': ('kan', 1, 1, 1),
    'kan_x4_long': ('kan', 1, 4, 5),
}
# gated students (kbody/gated.py): k-body units on all E = C(n, k) candidate groups behind hard-concrete gates,
# with an L0 penalty of GATED_C * log(E) / N_train per expected open gate (in units of the target variance; the
# risk-inflation criterion for selecting among E candidates: a group is kept only when it explains more than chance
# would among E candidates)
STUDENTS['gated'] = ('gated', 2, 1, 1)
STUDENTS['gated_long'] = ('gated', 2, 1, 5)
# also searching all two-spin products (the MLP otherwise has to construct the pair terms of the simplicial teacher)
STUDENTS['gated23'] = ('gated', 2, 1, 1)
STUDENTS['gated23_long'] = ('gated', 2, 1, 5)
GATED_ORDERS = {'gated23': (2, 'k'), 'gated23_long': (2, 'k')}
# lattice teachers only: gated search restricted to local groups (all pairwise lattice distances <= LOCAL_RADIUS):
# the student knows the geometry, not which local groups interact
STUDENTS['gated_local_long'] = ('gated_local', 2, 1, 5)
LOCAL_RADIUS = 2
# training recipe for many candidates (n = 128: 341,376): with half the gates open at the start and Adam, every
# candidate's weight takes full-size noisy steps and their sum swamps the output (training error > 1). Variants:
#   _closed  gates start mostly closed (initial probability 0.1 instead of 0.5; at 0.02 they never open, and even at
#            0.1 learning is slow: n = 32, N = 3000 selects exactly the 16 true triples but ends at FVU 1.05)
#   _slow    learning rate of the candidate weights scaled by sqrt(E_REF / E) (1 at n = 64, 0.35 at n = 128)
for v in ('closed', 'slow', 'closed_slow'):
    STUDENTS['gated_long_' + v] = ('gated', 2, 1, 5)
# the n = 128 recipe with 2x and 4x the training steps (is the threshold at n = 128 limited by the reduced rate?)
STUDENTS['gated_long_closed_slow_x2'] = ('gated', 2, 1, 10)
STUDENTS['gated_long_closed_slow_x4'] = ('gated', 2, 1, 20)
# sixteen times: is the cost of the search at n = 320 (8.1 times the units, 6-7 times at n <= 256) training time?
STUDENTS['gated_long_closed_slow_x16'] = ('gated', 2, 1, 80)
# control for the n = 128 threshold shift: the factor that n = 128 gets (sqrt(41664 / 341376) = 0.349) at every n
STUDENTS['gated_long_closed_lr035'] = ('gated', 2, 1, 5)
GATED_LR_FIXED = {'gated_long_closed_lr035': float(np.sqrt(41664 / 341376))}
GATED_INIT_OPEN = {'gated_long_closed': 0.1, 'gated_long_closed_slow': 0.1, 'gated_long_closed_slow_x2': 0.1,
                   'gated_long_closed_slow_x4': 0.1, 'gated_long_closed_slow_x16': 0.1, 'gated_long_closed_lr035': 0.1}
# the first recipe (gates half open, 1x training) with the candidate rate scaled by sqrt(E_REF / E): the one-stage
# search of tools/read_then_select.py at n >= 96, where the full rate diverges
STUDENTS['gated_slow'] = ('gated', 2, 1, 1)
GATED_SLOW = ('gated_slow', 'gated_long_slow', 'gated_long_closed_slow', 'gated_long_closed_slow_x2',
              'gated_long_closed_slow_x4', 'gated_long_closed_slow_x16')
# what holds a true gate open? Variants of the first recipe (gates half open): no MLP, and candidates restricted to the
# true triples plus `extra` random false ones; the penalty keeps ln C(n, k), so only the open population changes
GATED_VARIANTS = {'gated_long_nomlp': dict(mlp=False), 'gated_long_true': dict(extra=0),
                  'gated_long_true_nomlp': dict(extra=0, mlp=False), 'gated_long_true4k': dict(extra=4000),
                  # does limiting the MLP's memorization let the search succeed at smaller N? A quarter of the MLP's
                  # parameter budget (width 64 -> 23-24 at n = 48-64), weight decay 0.1 on the MLP only (1e-4
                  # elsewhere), and the closed-gate recipe without MLP
                  'gated_long_mlp_quarter': dict(mlp_budget=0.25), 'gated_long_mlp_wd': dict(mlp_wd=0.1),
                  'gated_long_closed_nomlp': dict(mlp=False),
                  # the same with the candidates' learning rate scaled by sqrt(E_REF / E) (needed at n = 128 with MLP)
                  'gated_long_closed_slow_nomlp': dict(mlp=False)}
GATED_INIT_OPEN['gated_long_closed_nomlp'] = 0.1
GATED_INIT_OPEN['gated_long_closed_slow_nomlp'] = 0.1
GATED_SLOW = GATED_SLOW + ('gated_long_closed_slow_nomlp',)
for v in GATED_VARIANTS:
    STUDENTS[v] = ('gated', 2, 1, 5)
# the search one layer up (kbody.gated.HiddenGatedStudent): k-body units on triples of h learned linear hidden
# units instead of input spins; the closed-start, slow-candidate recipe; h = n and h = 2n
STUDENTS['gated_hidden_long_closed_slow'] = ('gated_hidden', 2, 1, 5)
STUDENTS['gated_hidden2x_long_closed_slow'] = ('gated_hidden', 2, 1, 5)
STUDENTS['gated_hidden_long'] = ('gated_hidden', 2, 1, 5)          # gates half open at the start, full rate
GATED_HIDDEN = {'gated_hidden_long_closed_slow': 1, 'gated_hidden2x_long_closed_slow': 2, 'gated_hidden_long': 1}
GATED_INIT_OPEN['gated_hidden_long_closed_slow'] = 0.1
GATED_INIT_OPEN['gated_hidden2x_long_closed_slow'] = 0.1
GATED_SLOW = GATED_SLOW + ('gated_hidden_long_closed_slow', 'gated_hidden2x_long_closed_slow')
# first layer started at the identity plus eps times the random initialization (eps = 0, 0.5, 1), closed start, h = n
GATED_HIDDEN_ID = {'gated_hidden_id0_long_closed_slow': 0.0, 'gated_hidden_id05_long_closed_slow': 0.5,
                   'gated_hidden_id1_long_closed_slow': 1.0}
for _s in GATED_HIDDEN_ID:
    STUDENTS[_s] = ('gated_hidden', 2, 1, 5)
    GATED_HIDDEN[_s] = 1
    GATED_INIT_OPEN[_s] = 0.1
GATED_SLOW = GATED_SLOW + tuple(GATED_HIDDEN_ID)
# two-stage recipe: the first layer from an unsupervised independent component analysis of the training inputs
# (kbody.gated.ica_first_layer, no targets, random orthogonal start), then the closed-start search on hidden triples
GATED_HIDDEN_ICA = ('gated_hidden_ica_long_closed_slow',)
for _s in GATED_HIDDEN_ICA:
    STUDENTS[_s] = ('gated_hidden', 2, 1, 5)
    GATED_HIDDEN[_s] = 1
    GATED_INIT_OPEN[_s] = 0.1
GATED_SLOW = GATED_SLOW + GATED_HIDDEN_ICA
E_REF = 41664                                   # C(64, 3): the largest search that trained with the default recipe
GATED_C = 2.0
KAN_LAMBDA = {'kan': 0.0, 'kan_smooth': 1e-3, 'kan_x4_long': 0.0}


def overlap_classes(groups, true_groups):
    """overlap class of each candidate group with the teacher's groups: 3 = a true group, 2 = shares a pair of spins
    with a true group, 1 = shares a single spin, 0 = disjoint from all true groups (k = 3)"""
    true = {tuple(sorted(g)) for g in np.asarray(true_groups).tolist()}
    pairs = {p for g in true for p in itertools.combinations(g, 2)}
    spins = {a for g in true for a in g}
    out = np.zeros(len(groups), dtype=np.int8)
    for i, h in enumerate(np.asarray(groups).tolist()):
        h = tuple(sorted(h))
        out[i] = 3 if h in true else 2 if any(p in pairs for p in itertools.combinations(h, 2)) else \
            1 if any(a in spins for a in h) else 0
    return out


def parse_temperature(temp):
    """'' -> None (T = infinity); 'Tc' -> T_c; '0.9Tc' -> 0.9 T_c; '3.0' -> 3.0 (units of J)"""
    if not temp:
        return None
    if temp.endswith('Tc'):
        return (float(temp[:-2]) if temp[:-2] else 1.0) * T_C_BAXTER_WU
    return float(temp)


def fvu(model, s, y, device='cpu', chunk=4096):
    """error in chunks of samples (the KAN's spline basis for 200,000 samples does not fit in GPU memory at once)"""
    was = model.training
    model.eval()                                # BatchNorm (KAN) uses its running statistics
    with torch.no_grad():
        p = torch.cat([model(torch.from_numpy(s[i:i + chunk]).to(device)).cpu() for i in range(0, len(s), chunk)])
    model.train(was)
    return float(((p.numpy() - y) ** 2).mean() / y.var())


def fvu_t(model, S, Y, chunk=4096):
    """the same for samples that are already tensors on the device of the model"""
    was = model.training
    model.eval()
    with torch.no_grad():
        num = sum(float(((model(S[i:i + chunk]).reshape(-1) - Y[i:i + chunk]) ** 2).sum()) for i in range(0, len(Y), chunk))
    model.train(was)
    return num / len(Y) / float(Y.var(unbiased=False))


def run(teacher_kind, student, N, seed, n=32, k=3, m=16, M=None, channels=4, ref_width=64, pair_frac=0.5,
        noise=0.1, steps=4000, min_epochs=10, lr=3e-3, wd=1e-4, n_test=10000, teacher_seed=0, device='cpu',
        return_model=False, candidates=None):
    """teacher_kind: 'hypergraph', 'simplicial', or a lattice model 'baxterwu' / 'plaquette', optionally at a finite
    temperature: 'baxterwu@Tc' (the exact T_c), 'baxterwu@0.9Tc' (a multiple of it) or 'baxterwu@3.0' (units of J); for lattice teachers n
    must be a square, and k and m follow from the lattice. A suffix '#r' selects the teacher realization r (the random
    hypergraph and its couplings; default 0), e.g. 'hypergraph#3'"""
    # one training run; steps is raised so that every training sample is seen at least min_epochs times; device
    # 'cuda' or 'mps' trains on the GPU (useful for the gated students at large n: C(128, 3) = 341,376 candidates)
    torch.set_num_threads(1)
    t0 = time.time()
    base, _, realization = teacher_kind.partition('#')      # 'hypergraph#3': teacher realization 3 (quenched disorder)
    if realization:
        teacher_seed = int(realization)
    kind_t, _, temp = base.partition('@')
    temperature = parse_temperature(temp)
    T = Teacher(n=n, k=k, m=m, kind=kind_t, pair_frac=pair_frac, noise=noise, seed=teacher_seed,
                temperature=temperature)
    k, m = T.k, T.m                             # fixed by the lattice for the lattice teachers
    s, y = T.sample(N, seed=1000 + seed)
    st, yt = T.sample(n_test, seed=999999)
    rng = np.random.default_rng([seed, 4])
    idx = rng.permutation(N)
    nv = max(N // 5, 20)
    sv, yv, s_tr, y_tr = s[idx[:nv]], y[idx[:nv]], s[idx[nv:]], y[idx[nv:]]
    lean = bool(os.environ.get('KBODY_LEAN'))   # free the copies of the samples as soon as they are not needed
    if lean:
        del s
    # KBODY_VAL_CAP=<number>: use at most that many of the held-out samples for the checks during training (every 200
    # steps). Without it all N / 5 are used, whose cost grows as N^2 and exceeds the training itself for N of millions
    cap = int(os.environ.get('KBODY_VAL_CAP', 0))
    sv_c, yv_c = (sv[:cap], yv[:cap]) if cap and len(yv) > cap else (sv, yv)

    kind, depth, budget_mult, train_mult = STUDENTS[student]
    M = M or m
    budget = budget_mult * mlp_params(n, ref_width, 2)
    H, hits = (None, 0)
    lam = 0.0
    if kind in ('gated', 'gated_local'):
        width = width_for(budget * GATED_VARIANTS.get(student, {}).get('mlp_budget', 1.0), n, depth)
        torch.manual_seed(seed)
        orders = tuple(k if o == 'k' else o for o in GATED_ORDERS.get(student, ('k',)))
        cand = None
        if kind == 'gated_local':
            assert kind_t in LATTICE, 'gated_local needs a lattice teacher'
            cand = {k: local_candidates(T.L, 'triangular' if kind_t == 'baxterwu' else 'square', k, LOCAL_RADIUS)}
        var = GATED_VARIANTS.get(student, {})
        if 'extra' in var:                      # the true groups plus `extra` random false groups
            from kbody.gated import all_groups
            true = {tuple(sorted(g)) for g in T.groups.tolist()}
            false = np.array([g for g in all_groups(n, k).tolist() if tuple(g) not in true], dtype=np.int64)
            pick = np.random.default_rng([seed, 9]).choice(len(false), size=min(var['extra'], len(false)),
                                                           replace=False)
            cand = {k: np.concatenate([np.array(sorted(true), dtype=np.int64).reshape(-1, k), false[pick]])}
        if candidates is not None:              # a given candidate set (read-then-select: the top-ranked groups)
            cand = {k: np.asarray(candidates, dtype=np.int64).reshape(-1, k)}
        model = GatedStudent(n, width, k=k, depth=depth, orders=orders, candidates=cand,
                             init_open=GATED_INIT_OPEN.get(student, 0.5), mlp=var.get('mlp', True))
        pen_E = comb(n, k) if var else model.n_candidates
    elif kind == 'gated_hidden':
        from kbody.gated import HiddenGatedStudent
        width = width_for(budget, n, depth)
        torch.manual_seed(seed)
        model = HiddenGatedStudent(n, width, k=k, depth=depth, init_open=GATED_INIT_OPEN.get(student, 0.5),
                                   hidden=GATED_HIDDEN[student] * n, identity=GATED_HIDDEN_ID.get(student))
        pen_E = model.n_candidates
        if student in GATED_HIDDEN_ICA:         # stage 1: unsupervised first layer from the training inputs
            from kbody.gated import ica_first_layer
            W_ica, ica_align = ica_first_layer(s_tr, seed=seed)
            with torch.no_grad():
                model.first.weight.copy_(W_ica)
    elif kind == 'kan':
        width = kan_width_for(budget, n)
        torch.manual_seed(seed)
        model = KANStudent(n, width)
        lam = KAN_LAMBDA[student]
    else:
        if kind is not None:
            H, hits = place(kind, T, s_tr, y_tr, M, seed)        # placement uses the training part only
        extra = unit_params(M, k, channels) if H is not None else 0
        width = width_for(budget, n, depth, extra)
        torch.manual_seed(seed)
        model = Student(n, width, depth, H, channels)

    model = model.to(device)
    if student in GATED_SLOW or student in GATED_LR_FIXED:
        # candidate weights: learning rate scaled by sqrt(E_REF / E), or by a fixed factor
        f = GATED_LR_FIXED.get(student, min(1.0, np.sqrt(E_REF / model.n_candidates)))
        rest = [p for nm, p in model.named_parameters() if nm != 'w']
        opt = torch.optim.AdamW([{'params': rest}, {'params': [model.w], 'lr': lr * f}], lr=lr, weight_decay=wd)
    elif 'mlp_wd' in GATED_VARIANTS.get(student, {}):       # weight decay on the MLP only
        mlp_p = list(model.mlp.parameters())
        ids = {id(p) for p in mlp_p}
        opt = torch.optim.AdamW([{'params': [p for p in model.parameters() if id(p) not in ids]},
                                 {'params': mlp_p, 'weight_decay': GATED_VARIANTS[student]['mlp_wd']}],
                                lr=lr, weight_decay=wd)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    S, Y = torch.from_numpy(s_tr).to(device), torch.from_numpy(y_tr).to(device)
    if lean and device != 'cpu':                # the training samples now live on the GPU only
        s_tr = None
    bs = min(128, len(Y))
    steps = train_mult * max(steps, -(-min_epochs * len(Y) // bs))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    g = torch.Generator().manual_seed(seed)
    best, best_state = np.inf, None
    # KBODY_SAVE_OPEN=<dir>: record, every 200 steps, the open gates per overlap class with the true groups (gated
    # students, k = 3) and save the trajectory and the final open groups as <dir>/<teacher>_<student>_n_N_seed.npz
    save_dir = os.environ.get('KBODY_SAVE_OPEN') if kind == 'gated' and k == 3 else None
    if save_dir:
        cand = model.H3.cpu().numpy()
        cls = torch.from_numpy(overlap_classes(cand, T.groups).astype(np.int64)).to(device)
        traj, absorb = [], []
        # absorption: projection of the MLP's output on each true k-spin product, in units of its coupling J_g, on the
        # training samples and on the validation samples; and the explicit units' share w_g z_g / J_g
        tg = torch.as_tensor(np.asarray(T.groups), device=device)
        Jg = torch.as_tensor(np.asarray(T.J, dtype=np.float32), device=device)
        phi_tr, phi_v = S[:, tg].prod(-1), torch.from_numpy(sv).to(device)[:, tg].prod(-1)
        true_idx = torch.nonzero(cls == 3).squeeze(1)
    # KBODY_SAVE_OVERLAP=<dir>: for the xorsat and ksat teachers, record every 50 steps the overlap of the student
    # with each order of the teacher on 4,000 test configurations: <dir>/<teacher>_<student>_n_N_seed.npz
    ov_dir = os.environ.get('KBODY_SAVE_OVERLAP') if (kind_t == 'xorsat' or kind_t.startswith('ksat')) else None
    if ov_dir:
        ov_x = torch.from_numpy(st[:4000]).to(device)
        ov_parts = {d: v for d, v in T.parts(st[:4000].astype(np.float64)).items()}
        ov_traj = []
    for step in range(steps):
        b = torch.randint(len(Y), (bs,), generator=g).to(device)
        loss = ((model(S[b]) - Y[b]) ** 2).mean()
        if lam:
            loss = loss + lam * model.penalty()
        if kind in ('gated', 'gated_local', 'gated_hidden'):
            loss = loss + GATED_C * np.log(pen_E) / len(Y) * model.expected_open()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if ov_dir and (step + 1) % 50 == 0:
            with torch.no_grad():
                was = model.training; model.eval()
                pr = model(ov_x).cpu().numpy().reshape(-1).astype(np.float64); model.train(was)
            ov_traj.append([step + 1] + [float((pr * v).mean() / (v ** 2).mean()) for _, v in sorted(ov_parts.items())])
        if (step + 1) % 200 == 0:
            if save_dir:
                with torch.no_grad():
                    was = model.training; model.eval()
                    z = model.gates()[-len(cls):] > 0
                    model.train(was)
                traj.append([step + 1] + torch.bincount(cls[z], minlength=4).tolist())
                with torch.no_grad():
                    was = model.training; model.eval()
                    mtr = model.mlp(S).squeeze(-1) if model.use_mlp else torch.zeros(len(S), device=device)
                    mv = model.mlp(torch.from_numpy(sv).to(device)).squeeze(-1) if model.use_mlp else \
                        torch.zeros(len(sv), device=device)
                    g_all = model.gates(); model.train(was)
                    a_tr = ((mtr[:, None] * phi_tr).mean(0) / Jg).mean().item()
                    a_v = ((mv[:, None] * phi_v).mean(0) / Jg).mean().item()
                    wz = (model.w[-len(cls):][true_idx] * g_all[-len(cls):][true_idx]).abs().mean().item() / \
                        Jg.abs().mean().item() if len(true_idx) else float('nan')
                absorb.append([step + 1, a_tr, a_v, wz])
            v = fvu(model, sv_c, yv_c, device)
            if v < best:
                best, best_state = v, {kk: vv.clone() for kk, vv in model.state_dict().items()}
    model.load_state_dict(best_state)
    if ov_dir:
        os.makedirs(ov_dir, exist_ok=True)
        np.savez_compressed(os.path.join(ov_dir, '{}_{}_n{}_N{}_s{}.npz'.format(
            teacher_kind.replace('#', 'r'), student, n, N, seed)), traj=np.array(ov_traj), orders=np.array(sorted(ov_parts)))
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        np.savez_compressed(os.path.join(save_dir, '{}_{}_n{}_N{}_s{}.npz'.format(
            teacher_kind.replace('#', 'r'), student, n, N, seed)), traj=np.array(traj),
            open=model.open_groups(), class_size=np.bincount(cls.cpu().numpy(), minlength=4), absorb=np.array(absorb))
    hidden_info = {}
    if kind in ('gated', 'gated_local'):
        found = {tuple(g) for g in model.open_groups().tolist()}
        hits, M = len(found & {tuple(g) for g in T.groups.tolist()}), model.n_open()
    elif kind == 'gated_hidden':
        # hits: true spin k-tuples that are the dominant monomial of some open hidden unit; M: open hidden units
        true = {tuple(g) for g in T.groups.tolist()}
        spin = model.spin_triples()
        hits, M = len({t for _, t, _ in spin if t in true}), model.n_open()
        hidden_info = dict(top_share=float(np.mean([a for a, _, _ in spin])) if spin else 0.0,
                           degree_share=float(np.mean([c for _, _, c in spin])) if spin else 0.0)
        if student in GATED_HIDDEN_ICA:
            hidden_info['ica_align'] = round(ica_align, 4)
    if kind_t == 'xorsat' or kind_t.startswith('ksat'):
        # overlap of the student with each order of the teacher on the test set: 1 if that part is learned, 0 if not;
        # and the share of the teacher's variance that each order carries
        with torch.no_grad():
            pred = np.concatenate([model(torch.from_numpy(st[i:i + 4096]).to(device)).cpu().numpy().reshape(-1)
                                   for i in range(0, len(st), 4096)]).astype(np.float64)
        for d, part in T.parts(st.astype(np.float64)).items():
            hidden_info['ov%d' % d] = round(float((pred * part).mean() / (part ** 2).mean()), 4)
            hidden_info['var%d' % d] = round(float((part ** 2).mean()), 4)
    out = dict(teacher=teacher_kind, student=student, n=n, k=k, m=m, N=N, seed=seed, steps=steps,
                test_fvu=fvu(model, st, yt, device), train_fvu=fvu(model, s_tr, y_tr, device) if s_tr is not None else fvu_t(model, S, Y), val_fvu=best, params=model.n_params(), width=width,
                hits=hits, M=M if (H is not None or kind in ('gated', 'gated_local', 'gated_hidden')) else 0,
                seconds=round(time.time() - t0, 1), **hidden_info)
    if return_model:                            # tools/ho_content.py measures the interaction order of the trained model
        out.update(model=model, teacher_obj=T)
    return out
