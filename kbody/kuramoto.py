"""Phase oscillators with hidden triadic couplings: the Kuramoto analogue of the k-body spin teachers.

Teacher. n phase oscillators theta_i on a sparse set of m hidden triangles G* (the hypergraph), with the symmetrized
triadic coupling of Skardal and Arenas (2019) [sin(theta_j + theta_k - 2 theta_i) on every node of a triangle] and,
for the simplicial teacher, pairwise Kuramoto couplings on the edges of the triangles. The dynamics is the gradient
flow of a potential plus natural frequencies and phase noise,

    d theta_i / dt = omega_i - dV / d theta_i + sqrt(2 D) xi_i(t),
    V(theta) = - K2 sum_{(a,b,c) in G*} [cos(a + b - 2c) + cos(b + c - 2a) + cos(c + a - 2b)]
               - K1 sum_{(a,b) in edges of G*} cos(theta_a - theta_b),

so that for identical oscillators (omega = 0, the rotating frame) the snapshots are Boltzmann samples exp(-V / D): the
noise strength D plays the part of the temperature of the lattice teachers (D = infinity: uniform phases, the T =
infinity case; small D: the triangles synchronize). Lorentzian frequencies of width gamma make the sampling
non-equilibrium; the target stays the deterministic drift.

Task. From snapshots theta(t) of the dynamics, predict the drift F(theta) = omega - grad V (an n-vector) plus noise:
the inverse problem of inferring the interaction structure of a dynamical system from observations. Every student is
a scalar potential network f(theta) with a learnable frequency vector, whose prediction is omega - grad f (automatic
differentiation; trained by double backpropagation), so that the students are the same objects as for the spins:

  pairwise   an MLP on the features (cos theta_i, sin theta_i) of every node: pairwise wiring, no group structure
  oracle     the MLP plus one unit per hidden triangle with the exact triadic basis function phi_g(theta) =
             sum of the three cosines above (the oracle knows the groups and the form of the coupling)
  gated      the MLP plus w_e phi_e(theta) on all C(n, 3) candidate triangles behind hard-concrete gates with the L0
             penalty of kbody.gated: the search knows the form of the coupling, not the triangles.
The error is the fraction of variance unexplained of the drift over all nodes (FVU), on fresh snapshots.
"""

import math
import os
import time

import numpy as np
import torch
import torch.nn as nn

from kbody.gated import GatedStudent, all_groups
from kbody.student import mlp_params, width_for

KINDS = ('kuramoto', 'kuramoto_pairs')


def triads(groups):
    """for triangles (m, 3): the three (a, b, c) rotations with c the distinguished node; (3m, 3)"""
    g = np.asarray(groups)
    return np.concatenate([g[:, [0, 1, 2]], g[:, [1, 2, 0]], g[:, [2, 0, 1]]])


def triadic_basis(theta, groups):
    """phi_g(theta) = sum over the rotations of cos(theta_a + theta_b - 2 theta_c): torch, theta (N, n), groups (m, 3)
    as a LongTensor on the same device; returns (N, m)"""
    g = groups
    out = 0.0
    for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        out = out + torch.cos(theta[:, g[:, a]] + theta[:, g[:, b]] - 2 * theta[:, g[:, c]])
    return out


class KuramotoTeacher:
    def __init__(self, n=32, m=16, kind='kuramoto', K2=1.0, K1=1.0, D=None, gamma=0.0, noise=0.1, seed=0,
                 dt=0.01, burn=50.0, thin=5.0, chains=64):
        assert kind in KINDS
        rng = np.random.default_rng([seed, 1])
        self.n, self.m, self.kind, self.k = n, m, kind, 3
        self.K2, self.K1 = K2, (K1 if kind == 'kuramoto_pairs' else 0.0)
        self.D, self.gamma, self.noise = D, gamma, noise
        self.dt, self.burn, self.thin, self.chains = dt, burn, thin, chains
        groups = set()
        while len(groups) < m:
            groups.add(tuple(sorted(rng.choice(n, 3, replace=False).tolist())))
        self.groups = np.array(sorted(groups))
        pairs = sorted({(int(a), int(b)) for g in self.groups for a, b in ((g[0], g[1]), (g[1], g[2]), (g[0], g[2]))})
        self.pairs = np.array(pairs, dtype=int).reshape(-1, 2)
        self.J = np.full(m, K2)
        # natural frequencies: Lorentzian of width gamma (0: identical oscillators, equilibrium sampling)
        self.omega = gamma * np.tan(np.pi * (rng.random(n) - 0.5)) if gamma > 0 else np.zeros(n)
        self.seed = seed

    def potential(self, theta):
        """V(theta) for theta (N, n), torch"""
        g = torch.as_tensor(self.groups, device=theta.device)
        V = -self.K2 * triadic_basis(theta, g).sum(1)
        if self.K1:
            p = torch.as_tensor(self.pairs, device=theta.device)
            V = V - self.K1 * torch.cos(theta[:, p[:, 0]] - theta[:, p[:, 1]]).sum(1)
        return V

    def drift(self, theta):
        """F(theta) = omega - grad V, torch (N, n)"""
        theta = theta.detach().requires_grad_(True)
        with torch.enable_grad():
            V = self.potential(theta).sum()
            grad, = torch.autograd.grad(V, theta)
        return torch.as_tensor(self.omega, dtype=theta.dtype, device=theta.device) - grad

    def _simulate(self, N, seed):
        """Euler-Maruyama snapshots: `chains` independent runs from uniform phases, after `burn` time units, one
        snapshot every `thin` time units; cached under $KBODY_MC_CACHE (default checkpoint/kbody/mc_cache)"""
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        cache = os.environ.get('KBODY_MC_CACHE', os.path.join(root, 'checkpoint', 'kbody', 'mc_cache'))
        path = os.path.join(cache, '{}_n{}_m{}_K{:g}_{:g}_D{:g}_g{:g}_t{}_N{}_seed{}{}.npy'.format(
            self.kind, self.n, self.m, self.K2, self.K1, self.D, self.gamma, self.seed, N, seed,
            '' if self.chains == 64 else '_c{}'.format(self.chains)))
        if os.path.isfile(path):
            return np.load(path)
        gen = torch.Generator().manual_seed(int(np.random.SeedSequence([seed, 7]).generate_state(1)[0]))
        C = min(self.chains, N)
        per_chain = -(-N // C)
        th = torch.rand(C, self.n, generator=gen, dtype=torch.float64) * 2 * math.pi
        steps_burn, steps_thin = int(round(self.burn / self.dt)), int(round(self.thin / self.dt))
        out = []
        s2D = math.sqrt(2 * self.D * self.dt)
        for step in range(steps_burn + per_chain * steps_thin):
            th = th + self.dt * self.drift(th) + s2D * torch.randn(C, self.n, generator=gen, dtype=torch.float64)
            th = torch.remainder(th, 2 * math.pi)
            if step >= steps_burn and (step - steps_burn + 1) % steps_thin == 0:
                out.append(th.clone())
        S = torch.cat(out)[:N].numpy()
        S = S[np.random.default_rng([seed, 8]).permutation(len(S))]
        os.makedirs(cache, exist_ok=True)
        tmp = '{}.{}.tmp.npy'.format(path[:-4], os.getpid())
        np.save(tmp, S.astype(np.float32))
        os.replace(tmp, path)
        return S.astype(np.float32)

    def sample(self, N, seed):
        """snapshots theta (N, n) and noisy drift y (N, n), both float32; the noise is `noise` times the standard
        deviation of the drift components (as the 0.1 of the spin teachers, whose target has unit variance)"""
        rng = np.random.default_rng([seed, 2])
        if self.D is None:
            theta = rng.random((N, self.n)) * 2 * np.pi
        else:
            theta = self._simulate(N, seed)
        y = self.drift(torch.from_numpy(np.asarray(theta, dtype=np.float64))).numpy()
        y = y + self.noise * y.std() * rng.standard_normal(y.shape)
        return theta.astype(np.float32), y.astype(np.float32)


class PotentialStudent(nn.Module):
    """f(theta) = MLP(cos theta, sin theta) + sum_g w_g phi_g(theta) on the given triangles [+ sum_e u_e cos(theta_a -
    theta_b) on the given edges]; predicts omega - grad f"""

    def __init__(self, n, width, depth=2, groups=None, pairs=None):
        super().__init__()
        layers, d_in = [], 2 * n
        for _ in range(depth):
            layers += [nn.Linear(d_in, width), nn.ReLU()]
            d_in = width
        layers.append(nn.Linear(d_in, 1))
        self.mlp = nn.Sequential(*layers)
        self.omega = nn.Parameter(torch.zeros(n))
        self.has_units = groups is not None and len(groups) > 0
        if self.has_units:
            self.register_buffer('H', torch.as_tensor(np.asarray(groups), dtype=torch.long))
            self.w = nn.Parameter(torch.zeros(len(groups)))
        self.has_pairs = pairs is not None and len(pairs) > 0
        if self.has_pairs:
            self.register_buffer('P', torch.as_tensor(np.asarray(pairs), dtype=torch.long))
            self.u = nn.Parameter(torch.zeros(len(pairs)))

    def potential(self, theta):
        f = self.mlp(torch.cat([torch.cos(theta), torch.sin(theta)], 1)).squeeze(-1)
        if self.has_units:
            f = f + triadic_basis(theta, self.H) @ self.w
        if self.has_pairs:
            f = f + torch.cos(theta[:, self.P[:, 0]] - theta[:, self.P[:, 1]]) @ self.u
        return f

    def forward(self, theta):
        return drift_of(self, theta)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


def drift_of(model, theta):
    """omega - grad_theta f(theta); differentiable in the parameters when the model is training"""
    theta = theta.detach().requires_grad_(True)
    with torch.enable_grad():
        f = model.potential(theta).sum()
        grad, = torch.autograd.grad(f, theta, create_graph=model.training)
    out = model.omega - grad
    return out if model.training else out.detach()


class GatedPotentialStudent(GatedStudent):
    """kbody.gated.GatedStudent with the triadic basis in place of the spin product, as a potential"""

    def __init__(self, n, width, depth=2, init_open=0.5, candidates=None, mlp=True, pairs=False):
        nn.Module.__init__(self)
        self.use_mlp = mlp
        layers, d_in = [], 2 * n
        for _ in range(depth):
            layers += [nn.Linear(d_in, width), nn.ReLU()]
            d_in = width
        layers.append(nn.Linear(d_in, 1))
        self.mlp = nn.Sequential(*layers)
        self.omega = nn.Parameter(torch.zeros(n))
        self.orders, self.k = ((2, 3) if pairs is not False and pairs is not None else (3,)), 3
        H = candidates if candidates is not None else all_groups(n, 3)
        self.register_buffer('H3', torch.as_tensor(np.asarray(H, dtype=np.int64)))
        self.H = self.H3
        self.n_candidates = len(H)
        # pairs: every pair of oscillators is a candidate edge unit cos(theta_a - theta_b) as well, behind its own
        # gate (the first n_pairs entries of w and log_alpha, the order of GatedStudent._blocks)
        self.n_pairs = 0
        if pairs is not False and pairs is not None:      # True: all pairs; an array: those candidate edges
            P = all_groups(n, 2) if pairs is True else pairs
            self.register_buffer('H2', torch.as_tensor(np.asarray(P, dtype=np.int64).reshape(-1, 2)))
            self.n_pairs = len(self.H2)
            self.n_candidates += self.n_pairs
        self.w = nn.Parameter(torch.zeros(self.n_candidates))
        self.log_alpha = nn.Parameter(torch.full((self.n_candidates,), math.log(init_open / (1 - init_open))))
        self.chunk = 2048

    def potential(self, theta):
        # without MLP: a zero that still depends on theta, so that the drift's gradient exists when every gate is closed
        f = self.mlp(torch.cat([torch.cos(theta), torch.sin(theta)], 1)).squeeze(-1) if self.use_mlp \
            else (theta * 0.0).sum(1)
        coef = self.w * self.gates()
        if self.n_pairs:
            c2, coef = coef[:self.n_pairs], coef[self.n_pairs:]
            P = self.H2
            if not self.training:
                P, c2 = P[c2 != 0], c2[c2 != 0]
            if len(c2):
                f = f + torch.cos(theta[:, P[:, 0]] - theta[:, P[:, 1]]) @ c2
        if not self.training:
            keep = coef != 0
            if int(keep.sum()) == 0:
                return f
            return f + triadic_basis(theta, self.H3[keep]) @ coef[keep]
        return f + triadic_basis(theta, self.H3) @ coef

    def forward(self, theta):
        return drift_of(self, theta)


# students: (kind, parameter budget multiple, training-length multiple, initial gate probability, candidate-rate
# factor sqrt(E_REF / E) or None, with MLP[, MLP depth, default 2])
STUDENTS = {
    'pairwise': ('mlp', 1, 1, None, None, True),
    'pairwise_x4_long': ('mlp', 4, 5, None, None, True),
    'oracle': ('oracle', 1, 1, None, None, True),
    # the full structure of the simplicial teacher: triadic units on the true triangles and pairwise units
    # cos(theta_a - theta_b) on their edges (for the triadic-only teacher the edge weights should stay at zero)
    'oracle_pairs': ('oracle_pairs', 1, 1, None, None, True),
    'gated_long': ('gated', 1, 5, 0.5, None, True),
    'gated_long_closed_slow': ('gated', 1, 5, 0.1, 'slow', True),
    # four times the training steps: is the rise of the threshold at n = 192 and 256 a matter of training time?
    'gated_long_closed_slow_x4': ('gated', 1, 20, 0.1, 'slow', True),
    'gated_long_closed_slow_x16': ('gated', 1, 80, 0.1, 'slow', True),      # sixteen times: is four times converged?
    # the search without its MLP: on the spins the MLP was the competitor that set the threshold (it memorizes the
    # terms); on the oscillators the threshold is at the L0 criterion, so removing it should change nothing on the
    # triadic-only teacher and lower the threshold on the ordered simplicial one, where the MLP's pairwise part
    # carries most of each triadic term
    'gated_long_closed_slow_nomlp': ('gated', 1, 5, 0.1, 'slow', False),
    # the search over triangles and edges: every pair is a candidate unit cos(theta_a - theta_b) too. On the
    # simplicial teacher the search over triangles alone finds them all and stays at FVU 0.10-0.13, because the pair
    # couplings are left to the MLP; here hits counts the true triangles plus the true edges kept, M all open gates
    'gated_pairs_long_closed_slow': ('gated_pairs', 1, 5, 0.1, 'slow', True),
    'gated_pairs_long_closed_slow_nomlp': ('gated_pairs', 1, 5, 0.1, 'slow', False),   # the same without the MLP
    # the search that uses downward closure, in two stages of the same length: the search over all triangles, then a
    # second search whose candidates are the kept triangles and their edges only (3 per triangle instead of all
    # n(n-1)/2 pairs), with the penalty 2 ln(E')/N of that smaller number E'; hits and M as for gated_pairs
    'gated_closure_long_closed_slow': ('gated_closure', 1, 5, 0.1, 'slow', True),
    'gated_closure_long_closed_slow_nomlp': ('gated_closure', 1, 5, 0.1, 'slow', False),
    # capacity controls of the pairwise MLP's failure on the triadic-only teacher: is it the budget or the depth?
    'pairwise_x16_long': ('mlp', 16, 10, None, None, True),      # 16x parameters, 10x training
    'pairwise_deep4': ('mlp', 4, 5, None, None, True, 4),         # 4x parameters in four hidden layers, 5x training
}
E_REF, GATED_C = 41664, 2.0


def fvu(model, s, y, device='cpu', chunk=4096):
    was = model.training
    model.eval()
    p = torch.cat([model(torch.from_numpy(s[i:i + chunk]).to(device)).cpu() for i in range(0, len(s), chunk)])
    model.train(was)
    return float(((p.numpy() - y) ** 2).mean() / y.var())


def run(teacher_kind, student, N, seed, n=32, m=None, D=None, gamma=0.0, K2=1.0, K1=1.0, noise=0.1, ref_width=64,
        steps=4000, min_epochs=10, lr=3e-3, wd=1e-4, n_test=10000, teacher_seed=0, device='cpu',
        return_model=False, chains=64):
    """one run; teacher_kind 'kuramoto' or 'kuramoto_pairs', with '#r' for teacher realization r; D None = uniform
    phases (infinite noise), else the noise strength of the Langevin sampling"""
    torch.set_num_threads(1)
    t0 = time.time()
    base, _, realization = teacher_kind.partition('#')
    if realization:
        teacher_seed = int(realization)
    m = m or n // 2
    T = KuramotoTeacher(n=n, m=m, kind=base, K2=K2, K1=K1, D=D, gamma=gamma, noise=noise, seed=teacher_seed,
                        chains=chains)
    s, y = T.sample(N, seed=1000 + seed)
    st, yt = T.sample(n_test, seed=999999)
    rng = np.random.default_rng([seed, 4])
    idx = rng.permutation(N)
    nv = max(N // 5, 20)
    sv, yv, s_tr, y_tr = s[idx[:nv]], y[idx[:nv]], s[idx[nv:]], y[idx[nv:]]

    kind, budget_mult, train_mult, init_open, slow, with_mlp = STUDENTS[student][:6]
    depth = STUDENTS[student][6] if len(STUDENTS[student]) > 6 else 2
    budget = budget_mult * mlp_params(2 * n, ref_width, 2)
    torch.manual_seed(seed)
    gated_pairs, closure = kind == 'gated_pairs', kind == 'gated_closure'
    if gated_pairs or closure:
        kind = 'gated'
    if kind == 'gated':
        width = width_for(budget, 2 * n, 2)
        model = GatedPotentialStudent(n, width, init_open=init_open, mlp=with_mlp, pairs=gated_pairs)
        pen_E = model.n_candidates
    else:
        extra = m if kind == 'oracle' else (m + len(T.pairs) if kind == 'oracle_pairs' else 0)
        width = width_for(budget, 2 * n, depth, extra)
        model = PotentialStudent(n, width, depth=depth, groups=T.groups if kind in ('oracle', 'oracle_pairs') else None,
                                 pairs=T.pairs if kind == 'oracle_pairs' else None)
    model = model.to(device)
    # the frequency vector starts at the mean drift of each node over the training snapshots (in a stationary state
    # the mean of -grad V vanishes, so this is omega up to noise); from zero, Adam at this rate does not reach the
    # larger Lorentzian frequencies within the training budget and the students plateau at FVU 0.03
    with torch.no_grad():
        model.omega.copy_(torch.from_numpy(y_tr.mean(0)).to(device))
    if slow:
        f = min(1.0, np.sqrt(E_REF / model.n_candidates))
        rest = [p for nm, p in model.named_parameters() if nm != 'w']
        opt = torch.optim.AdamW([{'params': rest}, {'params': [model.w], 'lr': lr * f}], lr=lr, weight_decay=wd)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    S, Y = torch.from_numpy(s_tr).to(device), torch.from_numpy(y_tr).to(device)
    bs = min(128, len(Y))
    steps = train_mult * max(steps, -(-min_epochs * len(Y) // bs))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    g = torch.Generator().manual_seed(seed)
    best, best_state = np.inf, None
    # KBODY_SAVE_OPEN=<dir>: as in kbody.train, record every 200 steps the open gates per overlap class with the true
    # triangles and the MLP's absorption of the triadic terms (the regression coefficient of its potential on each
    # true basis function phi_g, in units of the coupling -K2, on the training and on the validation snapshots), and
    # save <dir>/<teacher>_<student>_n_N_seed.npz (traj, open, class_size, absorb) for the race model
    save_dir = os.environ.get('KBODY_SAVE_OPEN') if kind == 'gated' and not (gated_pairs or closure) else None
    if save_dir:
        from kbody.train import overlap_classes
        cls = torch.from_numpy(overlap_classes(model.H3.cpu().numpy(), T.groups).astype(np.int64)).to(device)
        traj, absorb = [], []
        tg = torch.as_tensor(np.asarray(T.groups), device=device)
        SV = torch.from_numpy(sv).to(device)
        phi_tr, phi_v = triadic_basis(S, tg), triadic_basis(SV, tg)
        phi_tr, phi_v = phi_tr - phi_tr.mean(0), phi_v - phi_v.mean(0)
        true_idx = torch.nonzero(cls == 3).squeeze(1)

        def absorbed(x, phi):
            if not model.use_mlp:
                return 0.0
            f = model.mlp(torch.cat([torch.cos(x), torch.sin(x)], 1)).squeeze(-1)
            f = f - f.mean()
            return (((f[:, None] * phi).mean(0) / (phi ** 2).mean(0)) / -T.K2).mean().item()
    for step in range(steps):
        b = torch.randint(len(Y), (bs,), generator=g).to(device)
        loss = ((model(S[b]) - Y[b]) ** 2).mean()
        if kind == 'gated':
            loss = loss + GATED_C * np.log(pen_E) / len(Y) * model.expected_open()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if (step + 1) % 200 == 0:
            if save_dir:
                with torch.no_grad():
                    was = model.training; model.eval()
                    g_all = model.gates()
                    traj.append([step + 1] + torch.bincount(cls[g_all > 0], minlength=4).tolist())
                    wz = (model.w[true_idx] * g_all[true_idx]).abs().mean().item() / abs(T.K2) if len(true_idx) \
                        else float('nan')
                    absorb.append([step + 1, absorbed(S, phi_tr), absorbed(SV, phi_v), wz])
                    model.train(was)
            v = fvu(model, sv, yv, device)
            if v < best:
                best, best_state = v, {kk: vv.clone() for kk, vv in model.state_dict().items()}
    model.load_state_dict(best_state)
    if closure:
        K = model.open_groups()                         # triangles kept by the first stage
        if len(K):
            E2 = np.unique(np.sort(np.concatenate([K[:, [0, 1]], K[:, [0, 2]], K[:, [1, 2]]]), 1), axis=0)
            first = model
            model = GatedPotentialStudent(n, width, init_open=0.5, candidates=K, mlp=with_mlp, pairs=E2).to(device)
            with torch.no_grad():                       # the first stage's MLP, frequencies and triangle weights
                model.mlp.load_state_dict(first.mlp.state_dict())
                model.omega.copy_(first.omega)
                was = first.training; first.eval(); keep = first.gates() > 0; first.train(was)   # the order of K
                model.w[model.n_pairs:].copy_(first.w[keep])
                model.log_alpha[model.n_pairs:].fill_(3.0)     # kept triangles start open, and can still close
            del first
            pen_E = model.n_candidates
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
            best, best_state = np.inf, None
            for step in range(steps):
                b = torch.randint(len(Y), (bs,), generator=g).to(device)
                loss = ((model(S[b]) - Y[b]) ** 2).mean() + GATED_C * np.log(pen_E) / len(Y) * model.expected_open()
                opt.zero_grad(); loss.backward(); opt.step(); sched.step()
                if (step + 1) % 200 == 0:
                    v = fvu(model, sv, yv, device)
                    if v < best:
                        best, best_state = v, {kk: vv.clone() for kk, vv in model.state_dict().items()}
            model.load_state_dict(best_state)
            steps = 2 * steps
        gated_pairs = True                              # count the kept edges below
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        np.savez_compressed(os.path.join(save_dir, '{}_{}_n{}_D{}_N{}_s{}.npz'.format(
            teacher_kind.replace('#', 'r'), student, n, 'inf' if D is None else '{:g}'.format(D), N, seed)),
            traj=np.array(traj), open=model.open_groups(),
            class_size=np.bincount(cls.cpu().numpy(), minlength=4), absorb=np.array(absorb),
            D=np.float64(np.inf if D is None else D))
    hits, M = 0, 0
    if kind == 'gated':
        found = {tuple(g) for g in model.open_groups().tolist()}
        hits, M = len(found & {tuple(g) for g in T.groups.tolist()}), model.n_open()
        if gated_pairs:
            edges = {tuple(sorted(e)) for e in np.asarray(T.pairs).tolist()}
            if model.n_pairs:
                hits += len({tuple(e) for e in model.open_groups(2).tolist()} & edges)
    elif kind in ('oracle', 'oracle_pairs'):
        hits, M = m, m
    # order of the snapshots: the mean triadic basis function per triangle, <phi_g> / 3 (1 at the minima of V, where
    # the three phases are equal or equally spaced; 0 for uniform phases); the global |<exp(i theta)>| stays about
    # 1/sqrt(n) at every D because each triangle orders in phase or in a splay state independently
    with torch.no_grad():
        order = float(triadic_basis(torch.from_numpy(s.astype(np.float64)), torch.as_tensor(T.groups)).mean() / 3)
    out = dict(teacher=teacher_kind, student=student, n=n, k=3, m=m, D=('inf' if D is None else D), gamma=gamma,
               chains=chains,
               N=N, seed=seed, steps=steps, test_fvu=fvu(model, st, yt, device), train_fvu=fvu(model, s_tr, y_tr, device),
               val_fvu=best, params=model.n_params(), width=width, hits=hits, M=M, order=round(order, 4),
               seconds=round(time.time() - t0, 1))
    if return_model:
        out.update(model=model, teacher_obj=T)
    return out
