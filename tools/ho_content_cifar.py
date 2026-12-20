"""Interaction order of CIFAR-10 networks: is there three-body structure to find?
(Also for other 32x32 image sets in the CIFAR-10 file format: CIFAR10_DIR=<folder> python tools/ho_content_cifar.py ...;
see tools/prepare_imagenet32.py.)

The relational-graph MLP (stem 3072 -> D, three relational layers of 64 nodes, head) is probed with the
estimator of ho_content/superset.py, for two kinds of blocks:

  nodes     the 64 node groups of the input to relational layer L (L = 1, 2, 3); f = the network from that layer
            on (logits). Three-body terms T_ijk (x_j * x_k) act on exactly these blocks.
  patches   the 16 patches of 8x8 pixels (all colors) of the input image; f = the whole network.

D_3 / Var f is the fraction of the logits' variance in interactions of exactly three blocks, D_>3 the rest beyond.
Positive control on real images (train --planted 3): the network is trained to regress a target made of products
of three patch intensities; the probe over patches must then find the order 3.
Calibration (tools/ho_content_spin.py): a network that has learned a three-spin target shows D_3 / Var ~ 1, one that
has not learned it does not; the measured order is that of the function the network learned.

    python tools/ho_content_cifar.py train --cfg <yaml> [--order 1] --epochs 30 --out checkpoint/ho_content/x.pt
    python tools/ho_content_cifar.py probe --ckpt checkpoint/ho_content/x.pt --blocks nodes --layer 1
"""
import argparse
import json
import math
import os
import pickle
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from pycls.config import cfg                                       # noqa: E402
import pycls.models.model_builder as model_builder                # noqa: E402
from pycls.models.relation_graph import compute_size               # noqa: E402
from ho_content.superset import order_spectrum, fractions, pure_for_sets   # noqa: E402

# The images: CIFAR-10, or another set of 32x32 images in the same file format (tools/prepare_imagenet32.py), named
# by the environment variable CIFAR10_DIR; such a set carries its name, class count and channel statistics in stats.json
DATA_DIR = os.environ.get('CIFAR10_DIR', os.path.join(ROOT, 'pycls', 'datasets', 'data', 'cifar10'))
STATS = json.load(open(os.path.join(DATA_DIR, 'stats.json'))) if os.path.isfile(os.path.join(DATA_DIR, 'stats.json')) else {}
DATA_NAME = STATS.get('name', 'cifar10')
MEAN = np.array(STATS.get('mean', [125.3, 123.0, 113.9]), np.float32)[:, None, None]
SD = np.array(STATS.get('sd', [63.0, 62.1, 66.7]), np.float32)[:, None, None]


def load_cifar(split, path=DATA_DIR):
    names = ['data_batch_%d' % i for i in range(1, 6)] if split == 'train' else ['test_batch']
    xs, ys = [], []
    for nm in names:
        with open(os.path.join(path, nm), 'rb') as fh:
            d = pickle.load(fh, encoding='bytes')
        xs.append(d[b'data'])
        ys += d[b'labels']
    x = np.vstack(xs).astype(np.float32).reshape(-1, 3, 32, 32)
    return torch.from_numpy((x - MEAN) / SD), torch.tensor(ys)


def augment(x):
    """pycls CIFAR-10 augmentation: horizontal flip (p = 0.5) and a random 32x32 crop of the 4-padded image,
    both per sample"""
    B, dev = len(x), x.device
    flip = torch.rand(B, device=dev) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    xp = F.pad(x, (4, 4, 4, 4))
    base = torch.arange(32, device=dev)
    rows = torch.randint(0, 9, (B, 1), device=dev) + base
    cols = torch.randint(0, 9, (B, 1), device=dev) + base
    return xp[torch.arange(B, device=dev)[:, None, None, None], torch.arange(3, device=dev)[None, :, None, None],
              rows[:, None, :, None], cols[:, None, None, :]]


def setup_cfg(cfg_file, order=None, match=True, num_classes=None):
    cfg.merge_from_file(cfg_file)
    if num_classes:
        cfg.MODEL.NUM_CLASSES = num_classes
    if order is not None:
        cfg.HO.ORDER = order
    cfg.NUM_GPUS = 1
    cfg.RGRAPH.SEED_TRAIN = cfg.RGRAPH.SEED_TRAIN_START
    if match and cfg.TRAIN.AUTO_MATCH:
        sys.path.insert(0, os.path.join(ROOT, 'tools'))
        import train_net
        train_net.match_complexity()


@torch.no_grad()
def evaluate(model, x, y, bs=1000):
    model.eval()
    err = sum((model(x[i:i + bs]).argmax(1) != y[i:i + bs]).sum().item() for i in range(0, len(x), bs))
    return 100.0 * err / len(x)


_PHI_STATS = {}


def pca_basis(path=os.path.join(ROOT, 'checkpoint', 'ho_content',
                                'pca.npz' if DATA_NAME == 'cifar10' else 'pca_%s.npz' % DATA_NAME)):
    """principal components of the (normalized) training images, cached per data set: mean (3072,), eigenvalues
    (descending), eigenvectors (3072, 3072)"""
    if not os.path.isfile(path):
        x = load_cifar('train')[0]
        x = x.reshape(len(x), -1).double()
        mu = x.mean(0)
        C = (x - mu).T @ (x - mu) / len(x)
        lam, V = torch.linalg.eigh(C)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez(path, mu=mu.float().numpy(), lam=lam.flip(0).float().numpy(), V=V.flip(1).float().numpy())
    z = np.load(path)
    return torch.from_numpy(z['mu']), torch.from_numpy(z['lam']), torch.from_numpy(z['V'])


def planted(x, k, m=8, seed=0, grid=4, features='patch', d=None, offset=0):
    """Planted targets on real images: t = sum over m random k-sets g of J_g prod_{p in g} phi_p, J_g = +-1, with
    standardized features phi (no term of order below k). features='patch': phi_p = mean intensity of patch p
    (grid x grid patches); features='pca': phi_p = standardized score of principal component p, the k-sets drawn
    among the top d components, so that the target hides among d directions of decreasing variance (the effective
    dimension of the search)."""
    if features == 'pca':
        mu, lam, V = pca_basis()
        # components offset .. offset + d - 1: offset > 0 keeps the number of candidates (d) and lowers their variance
        sl = slice(offset, offset + d)
        phi = ((x.reshape(len(x), -1) - mu) @ V[:, sl]) / lam[sl].sqrt()
        n_feat = d
    else:
        p = 32 // grid
        phi = x.mean(1).reshape(len(x), grid, p, grid, p).mean((2, 4)).reshape(len(x), -1)
        if grid not in _PHI_STATS:                   # standardized with the statistics of the first call (train)
            _PHI_STATS[grid] = (phi.mean(0), phi.std(0))
        phi = (phi - _PHI_STATS[grid][0]) / _PHI_STATS[grid][1]
        n_feat = grid * grid
    rng = np.random.default_rng([seed, k] + ([d] if features == 'pca' else []) + ([offset] if offset else []))
    groups = []
    while len(groups) < m:
        g = tuple(sorted(rng.choice(n_feat, k, replace=False).tolist()))
        if g not in groups:
            groups.append(g)
    J = torch.from_numpy(rng.choice([-1.0, 1.0], m).astype(np.float32))
    t = sum(J[i] * phi[:, list(g)].prod(1) for i, g in enumerate(groups))
    return t, groups


def train(a):
    torch.set_num_threads(a.threads)
    # classification: as many outputs as the data set has classes; planted targets use one output of the usual ten
    setup_cfg(a.cfg, a.order, num_classes=None if a.planted else STATS.get('num_classes'))
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = torch.device(a.device)
    model = model_builder.build_model().to(dev)
    xtr, ytr = load_cifar('train')
    xte, yte = load_cifar('test')
    xva = yva = None
    if a.planted:                           # regression on a planted k-body target, on the unaugmented images
        ttr, groups = planted(xtr, a.planted, features=a.features, d=a.pca_d, seed=a.target_seed, offset=a.pca_offset)
        tte, _ = planted(xte, a.planted, features=a.features, d=a.pca_d, seed=a.target_seed, offset=a.pca_offset)
        mu, sd = ttr.mean(), ttr.std()
        ytr, yte = (ttr - mu) / sd, (tte - mu) / sd
        print('planted groups', groups, flush=True)
        if a.n_train:                       # a subsample of N training images; 5,000 others for validation
            perm = torch.from_numpy(np.random.default_rng([a.seed, 5]).permutation(len(xtr)))
            xva, yva = xtr[perm[:5000]].to(dev), ytr[perm[:5000]].to(dev)
            xtr, ytr = xtr[perm[5000:5000 + a.n_train]], ytr[perm[5000:5000 + a.n_train]]
    if a.whiten:                            # inputs as whitened PCA scores (top a.whiten components, unit variance):
        mu, lam, V = pca_basis()            # equalizes the variance of the candidate directions
        W = V[:, :a.whiten] / lam[:a.whiten].sqrt()

        def wh(x):
            z = (x.reshape(len(x), -1) - mu) @ W
            out = torch.zeros(len(x), 3072)
            out[:, :a.whiten] = z           # zero-padded to the stem's 3072 inputs
            return out.reshape(-1, 3, 32, 32)
        xtr, xte = wh(xtr), wh(xte)
        if xva is not None:
            xva = wh(xva.cpu()).to(dev)
    xtr, ytr, xte, yte = xtr.to(dev), ytr.to(dev), xte.to(dev), yte.to(dev)
    if a.steps:                             # a fixed budget of SGD steps, whatever N
        a.epochs = max(1, math.ceil(a.steps / math.ceil(len(xtr) / a.bs)))
    best = (float('inf'), None, 0)
    gstep, next_eval = 0, 250
    opt = torch.optim.SGD(model.parameters(), lr=a.lr or cfg.OPTIM.BASE_LR, momentum=cfg.OPTIM.MOMENTUM,
                          nesterov=cfg.OPTIM.NESTEROV, weight_decay=cfg.OPTIM.WEIGHT_DECAY)
    steps_per = math.ceil(len(xtr) / a.bs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * s / max(1, a.epochs * steps_per))))
    for ep in range(a.epochs):
        model.train()
        t0 = time.time()
        perm = torch.randperm(len(xtr), device=dev)
        for i in range(0, len(xtr), a.bs):
            idx = perm[i:i + a.bs]
            if a.planted:
                loss = ((model(xtr[idx])[:, 0] - ytr[idx]) ** 2).mean()
            else:
                loss = F.cross_entropy(model(augment(xtr[idx])), ytr[idx])
            opt.zero_grad()
            loss.backward()
            if a.planted:                   # the planted target is heavy-tailed (products of features)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            gstep += 1
        # with a step budget, evaluate every ~250 steps (small N has many short epochs), otherwise every epoch
        if a.steps and gstep < next_eval and ep + 1 < a.epochs:
            continue
        next_eval = gstep + 250
        score = fvu(model, xte, yte) if a.planted else evaluate(model, xte, yte)
        if xva is not None:
            v = fvu(model, xva, yva)
            if v < best[0]:
                best = (v, score, ep + 1)
        if not a.quiet or ep + 1 == a.epochs:
            print('epoch %d  loss %.3f  test %s %.3f  (%.0f s)' % (ep + 1, loss.item(),
                  'FVU' if a.planted else 'err', score, time.time() - t0), flush=True)
    if a.result and not a.planted:          # classification: one line per run with the final test error
        res = dict(data=DATA_NAME, cfg=os.path.basename(a.cfg), order=cfg.HO.ORDER, seed=a.seed, epochs=a.epochs,
                   test_err=evaluate(model, xte, yte), width=int(cfg.RGRAPH.DIM_LIST[0]))
        print(json.dumps(res), flush=True)
        with open(a.result, 'a') as fh:
            fh.write(json.dumps(res) + '\n')
    elif a.result:                          # one line per run (effective-dimension sweep)
        res = dict(features=a.features, d=a.pca_d if a.features == 'pca' else 16, k=a.planted, N=a.n_train or len(xtr),
                   seed=a.seed, offset=a.pca_offset, whiten=a.whiten, target_seed=a.target_seed, order=cfg.HO.ORDER, cfg=os.path.basename(a.cfg),
                   epochs=a.epochs, final_fvu=fvu(model, xte, yte),
                   best_val_fvu=best[0], test_fvu=best[1] if best[1] is not None else fvu(model, xte, yte),
                   best_epoch=best[2])
        print(json.dumps(res), flush=True)
        with open(a.result, 'a') as fh:
            fh.write(json.dumps(res) + '\n')
    if not a.out:
        return
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    score = fvu(model, xte, yte) if a.planted else evaluate(model, xte, yte)
    torch.save({'cfg': cfg.dump(), 'state': {k: v.cpu() for k, v in model.state_dict().items()}, 'test_err': score, 'planted': a.planted,
                'epochs': a.epochs}, a.out)
    print('saved', a.out)


@torch.no_grad()
def fvu(model, x, t, bs=1000):
    model.eval()
    p = torch.cat([model(x[i:i + bs])[:, 0] for i in range(0, len(x), bs)])
    return float(((p - t) ** 2).mean() / t.var())


def load_model(path):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    cfg.merge_from_other_cfg(cfg.load_cfg(ck['cfg']))
    model = model_builder.build_model().cpu()
    model.load_state_dict(ck['state'])
    return model.eval(), ck


def node_blocks(D, groups=None):
    sizes = compute_size(D, groups or cfg.RGRAPH.GROUP_NUM)     # the channel -> node map of the masks
    edges = np.concatenate([[0], np.cumsum(sizes)])
    return [np.arange(edges[i], edges[i + 1]) for i in range(len(sizes))]


def probe(a):
    torch.set_num_threads(a.threads)
    x, y = load_cifar(a.split)
    if a.ckpt.startswith('exact'):          # 'exact3': the planted target itself, a known function of the image
        k = int(a.ckpt[5:])
        mu_sd = planted(load_cifar('train')[0], k)[0]
        mu, sd = mu_sd.mean(), mu_sd.std()
        model = lambda h: ((planted(h, k)[0] - mu) / sd)[:, None]
        ck = {'test_err': 0.0}
        a.blocks = 'patches'
    else:
        model, ck = load_model(a.ckpt)
    g = torch.Generator().manual_seed(a.seed)
    x = x[torch.randperm(len(x), generator=g)[:4 * a.B]]
    if a.device != 'cpu' and not a.ckpt.startswith('exact'):     # the probe is many forward passes: a GPU helps
        model, x = model.to(a.device), x.to(a.device)
    layers = list(model.s2.children()) if a.blocks == 'nodes' else None

    if a.blocks == 'patches':
        p = 32 // a.grid
        blocks = []
        for bi in range(a.grid):
            for bj in range(a.grid):
                m = torch.zeros(3, 32, 32, dtype=torch.bool)
                m[:, bi * p:(bi + 1) * p, bj * p:(bj + 1) * p] = True
                blocks.append(np.flatnonzero(m.reshape(-1).numpy()))
        samples = x.reshape(len(x), -1)
        f = lambda h: model(h.reshape(-1, 3, 32, 32))[:, :1] if ck.get('planted') else model(h.reshape(-1, 3, 32, 32))
    else:
        with torch.no_grad():
            h = model.s1(x)
            for lay in layers[:a.layer - 1]:
                h = lay(h)
        samples = h
        blocks = node_blocks(h.shape[1])
        rest = torch.nn.Sequential(*layers[a.layer - 1:], model.head)
        f = lambda h: rest(h)[:, :1] if ck.get('planted') else rest(h)
    t0 = time.time()
    o = order_spectrum(f, samples, blocks, max_order=3, n_sets=a.n_sets, seed=a.seed)
    res = dict(ckpt=os.path.basename(a.ckpt), test_err=ck.get('test_err'), blocks=a.blocks,
               layer=a.layer if a.blocks == 'nodes' else 0, grid=a.grid if a.blocks == 'patches' else 0,
               d=o['d'], B=o['B'], n_sets=a.n_sets, V=o['V'], V_se=o['V_se'], V_data=o['V_data'],
               **{k: o[k] for k in ('D1', 'D1_se', 'D2', 'D2_se', 'D3', 'D3_se', 'Dhigh')}, **fractions(o),
               seconds=round(time.time() - t0, 1))
    print(json.dumps(res), flush=True)
    if a.out:
        with open(a.out, 'a') as fh:
            fh.write(json.dumps(res) + '\n')
        np.savez_compressed(a.out.replace('.jsonl', '') + '_%s_L%d_%s.npz' % (
            a.blocks, res['layer'], res['ckpt'].replace('.pt', '')),
            **{'sets%d' % r: o['sets'][r][0] for r in o['sets']}, **{'vals%d' % r: o['sets'][r][1] for r in o['sets']})


def graph_triples(model, layer, rng, n_max):
    """triangles, open wedges (two edges), single-edge and edgeless triples of the relational graph at the input of relational layer `layer`
    (node adjacency read off the layer's mask), at most n_max of each, sampled uniformly"""
    import itertools
    mod = list(model.s2.children())[layer - 1].a
    M = mod.mask.cpu().numpy() > 0                                  # (D_out, D_in)
    bo, bi = node_blocks(M.shape[0]), node_blocks(M.shape[1])
    A = np.array([[M[np.ix_(o, i)].any() for i in bi] for o in bo])
    A = A | A.T
    np.fill_diagonal(A, False)
    tri, wedge, single, empty = [], [], [], []
    for t in itertools.combinations(range(len(A)), 3):
        e = int(A[t[0], t[1]]) + int(A[t[0], t[2]]) + int(A[t[1], t[2]])
        [empty, single, wedge, tri][e].append(t)
    pick = lambda L: [L[i] for i in sorted(rng.choice(len(L), min(n_max, len(L)), replace=False))]
    return {'triangle': pick(tri), 'wedge': pick(wedge), 'single': pick(single), 'empty': pick(empty)}, \
        {'triangle': len(tri), 'wedge': len(wedge), 'single': len(single), 'empty': len(empty)}


def probe_graph(a):
    """Three-node interaction on the graph's triangles, open wedges and edgeless triples of a trained network: the
    placement question of the pre-registered test, asked of the function a pairwise network has learned."""
    torch.set_num_threads(a.threads)
    model, ck = load_model(a.ckpt)
    x, _ = load_cifar(a.split)
    g = torch.Generator().manual_seed(a.seed)
    x = x[torch.randperm(len(x), generator=g)[:4 * a.B]]
    layers = list(model.s2.children())
    with torch.no_grad():
        h = model.s1(x)
        for lay in layers[:a.layer - 1]:
            h = lay(h)
    blocks = node_blocks(h.shape[1])
    rest = torch.nn.Sequential(*layers[a.layer - 1:], model.head)
    sets, counts = graph_triples(model, a.layer, np.random.default_rng(a.seed), a.n_sets)
    KINDS = ('triangle', 'wedge', 'single', 'empty')
    allsets = [u for k in KINDS for u in sets[k]]
    t0 = time.time()
    mean, se, V = pure_for_sets(lambda h: rest(h), h, blocks, allsets, seed=a.seed)
    res = dict(ckpt=os.path.basename(a.ckpt), test_err=ck.get('test_err'), layer=a.layer, B=a.B, V=V)
    i = 0
    for k in KINDS:
        n = len(sets[k])
        v = mean[i:i + n] / V
        res.update({k + '_count': counts[k], k + '_n': n, k + '_mean': float(v.mean()) if n else None,
                    k + '_se': float(v.std(ddof=1) / np.sqrt(n)) if n > 1 else None})
        i += n
    res['seconds'] = round(time.time() - t0, 1)
    print(json.dumps(res), flush=True)
    if a.out:
        with open(a.out, 'a') as fh:
            fh.write(json.dumps(res) + '\n')


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    t = sub.add_parser('train')
    t.add_argument('--cfg', required=True)
    t.add_argument('--order', type=int, default=None, help='override HO.ORDER (1: pairwise network)')
    t.add_argument('--epochs', type=int, default=30)
    t.add_argument('--bs', type=int, default=128)
    t.add_argument('--seed', type=int, default=1)
    t.add_argument('--threads', type=int, default=os.cpu_count())
    t.add_argument('--lr', type=float, default=None, help='override OPTIM.BASE_LR (0.01 for --planted)')
    t.add_argument('--device', default='cpu', help="'mps' on Apple silicon, 'cuda'")
    t.add_argument('--out', default='', help='checkpoint (omit to keep none)')
    t.add_argument('--features', choices=['patch', 'pca'], default='patch', help='features of the planted target')
    t.add_argument('--pca_d', type=int, default=16, help='planted groups drawn among the top d principal components')
    t.add_argument('--pca_offset', type=int, default=0, help='groups among components offset .. offset + d - 1')
    t.add_argument('--whiten', type=int, default=0, help='feed the top W components, whitened, instead of pixels')
    t.add_argument('--target_seed', type=int, default=0)
    t.add_argument('--n_train', type=int, default=0, help='train on N images (planted targets; 5,000 others validate)')
    t.add_argument('--steps', type=int, default=0, help='fixed number of SGD steps (overrides --epochs)')
    t.add_argument('--result', default='', help='append a JSON line with the test FVU (at the best validation epoch)')
    t.add_argument('--quiet', action='store_true', help='print only the last epoch')
    t.add_argument('--planted', type=int, default=0, help='k > 0: regression on a planted k-patch target (control)')
    p = sub.add_parser('probe')
    p.add_argument('--ckpt', required=True)
    p.add_argument('--blocks', choices=['nodes', 'patches'], default='nodes')
    p.add_argument('--layer', type=int, default=1)
    p.add_argument('--grid', type=int, default=4)
    p.add_argument('--split', default='test')
    p.add_argument('--B', type=int, default=500)
    p.add_argument('--n_sets', type=int, default=500, help='sets sampled per order (all if fewer exist)')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--threads', type=int, default=os.cpu_count())
    p.add_argument('--device', default='cpu', help="'cuda' for speed (not 'mps': the estimator uses float64)")
    p.add_argument('--out', default='')
    q = sub.add_parser('probe_graph', help='three-node interaction on triangles, wedges and edgeless triples')
    q.add_argument('--ckpt', required=True)
    q.add_argument('--layer', type=int, default=1)
    q.add_argument('--split', default='test')
    q.add_argument('--B', type=int, default=1000)
    q.add_argument('--n_sets', type=int, default=400, help='triples per type (all if fewer exist)')
    q.add_argument('--seed', type=int, default=0)
    q.add_argument('--threads', type=int, default=os.cpu_count())
    q.add_argument('--out', default='')
    a = ap.parse_args()
    {'train': train, 'probe': probe, 'probe_graph': probe_graph}[a.cmd](a)


if __name__ == '__main__':
    main()
