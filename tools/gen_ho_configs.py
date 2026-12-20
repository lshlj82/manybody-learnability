#!/usr/bin/env python3
"""Generate higher-order (3-body) experiment configs for the CIFAR-10 MLP.

For every pairwise relational-graph config, write variants
  pairwise   HO.ORDER 1 (plain graph2nn; skip it if you already have these results)
  tri        HO.ORDER 2, hyperedges = triangles of the graph
  rand       HO.ORDER 2, the same number of random node triples (control)
at one or more HO.DENSITY values. All variants are FLOPs-matched to the same
baseline (TRAIN.AUTO_MATCH), so a 3-body model is narrower than its pairwise twin.

Configs go to configs/baselines/cifar10/mlp_cifar10_ho/<division>/; run them with
    bash launch_parallel.sh mlp_cifar10_ho <division> 1 3 0

Examples
  # pilot: the paper's best graph, all three variants, 5 seeds
  python tools/gen_ho_configs.py pilot --variants pairwise tri rand
  # the graphs you used for the paper comparison (pairwise results already exist there)
  python tools/gen_ho_configs.py g16 --from-dir <folder of pairwise configs> --seeds 2
  # fewer hyperedges (narrowing less), and the 3-body term on top of the pairwise width (more compute)
  python tools/gen_ho_configs.py sweep1 --variants tri rand --density 0.1 0.25 --seeds 3
  python tools/gen_ho_configs.py sweep1 --variants tri rand --width 1522 --seeds 3
  # triangles vs open wedges vs random triples, 4 per node, gated, on 6 graphs spanning C 0.24-0.64
  python tools/gen_ho_configs.py wedge6 --graphs crange --variants pairwise tri wedge rand --per-node 4 --gate --seeds 3
  # projected product form ((U x_j) * (V x_k)) on the six graphs
  python tools/gen_ho_configs.py wedge6proj --graphs crange --variants tri wedge rand --per-node 4 --gate --form projected --seeds 3
  # let the network choose its own triples: all node triples behind gates, on the six graphs (pairwise in wedge6)
  python tools/gen_ho_configs.py search6 --graphs crange --variants search --seeds 3
  # three senders per message (x_j * x_k * x_l): 4-cliques vs open triples vs random, 2 per node, on the six graphs
  python tools/gen_ho_configs.py sender3 --graphs crange --variants tri wedge rand --per-node 2 --gate --senders 3 --seeds 3
  # confirmatory experiment (pre-registered: docs/preregistration.md): 24 new graphs
  python tools/gen_ho_configs.py deg8x24 --graphs deg8x24 --variants pairwise tri wedge rand --per-node 4 --gate --seeds 4
  # where in depth: the terms in the first or in the last relational-graph layer only (HO.LAYERS), six graphs
  python tools/gen_ho_configs.py layers6 --graphs crange --variants pairwise tri wedge rand --per-node 4 --gate --seeds 3 --layers 1 3
"""

import argparse
import glob
import os

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BEST = os.path.join(ROOT, 'configs/baselines/cifar10/mlp_cifar10/best/mlp_bs128_1gpu_layer3_best.yaml')
OUT = os.path.join(ROOT, 'configs/baselines/cifar10/mlp_cifar10_ho')
VARIANTS = {'pairwise': dict(ORDER=1), 'tri': dict(ORDER=2, HYPEREDGES='triangles'),
            'wedge': dict(ORDER=2, HYPEREDGES='wedges'), 'rand': dict(ORDER=2, HYPEREDGES='random'),
            'search': dict(ORDER=2, HYPEREDGES='search')}   # all triples, gated (GatedTripleSearch)
# graphs of the paper's 52-graph set with ~the same sparsity (mean degree ~8) spanning clustering C
# 0.24-0.64, plus the paper's best graph (C 0.45); see analysis/graphs_n64_52.npy
GRAPH_SETS = {'crange': [(0.126496, 0.327077, 21), (0.129515, 0.338654, 12), (0.128001, 0.128063, 4),
                         (0.126496, 0.069809, 21), (0.125000, 0.053254, 8), (0.128001, 0.001890, 7)],
              # confirmatory set: 24 further graphs of the paper's 449-graph set (analysis/graphs_n64_449.npy) with
              # sparsity 0.12-0.14 (mean degree ~8), excluding 'crange'; C range 0.20-0.66 cut into 8 equal bins,
              # in each bin the 3 graphs closest to C at 1/6, 3/6, 5/6 of the bin (see docs/preregistration.md)
              'deg8x24': [(0.125000, 0.382826, 27), (0.134109, 0.366450, 23), (0.137217, 0.338654, 21),   # C .21 .23 .25
                          (0.128001, 0.311954, 17), (0.131037, 0.395342, 15), (0.126496, 0.238431, 21),   # C .26 .28 .30
                          (0.131037, 0.219237, 6), (0.125000, 0.231944, 8), (0.131037, 0.235176, 13),     # C .33 .34 .37
                          (0.125000, 0.169226, 7), (0.132569, 0.203857, 13), (0.129515, 0.163768, 5),     # C .39 .39 .41
                          (0.132569, 0.153119, 15), (0.131037, 0.128063, 19), (0.137217, 0.130468, 18),   # C .44 .46 .48
                          (0.126496, 0.078925, 7), (0.132569, 0.094675, 12), (0.128001, 0.024709, 2),     # C .50 .52 .54
                          (0.137217, 0.062919, 26), (0.125000, 0.053254, 10), (0.126496, 0.036342, 5),    # C .55 .57 .59
                          (0.126496, 0.013702, 0), (0.125000, 0.006443, 28), (0.135659, 0.004933, 29)]}   # C .61 .63 .65


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('division')
    ap.add_argument('--from-dir', help='folder of pairwise configs (default: the paper\'s best graph)')
    ap.add_argument('--graphs', nargs='+', default=None,
                    help='graphs as SPARSITY:P:SEED, or the name of a set ({})'.format(', '.join(GRAPH_SETS)))
    ap.add_argument('--per-node', type=int, default=0,
                    help='HO.PER_NODE: 3-body inputs per node, identical in every hyperedge set (overrides --density)')
    ap.add_argument('--gate', action='store_true', help='HO.GATE: zero-initialized gate on the 3-body term')
    ap.add_argument('--form', default='hadamard', choices=['hadamard', 'projected'],
                    help='HO.FORM: product form of the 3-body term')
    ap.add_argument('--senders', type=int, default=2, choices=[2, 3],
                    help='HO.SENDERS: 3 = three-sender units x_j * x_k * x_l (needs --per-node)')
    ap.add_argument('--variants', nargs='+', default=['tri', 'rand'], choices=list(VARIANTS))
    ap.add_argument('--layers', type=int, nargs='+', default=None,
                    help='HO.LAYERS: write one config per listed layer with the 3-body term in that layer only '
                         '(1-based; default: the term in every layer)')
    ap.add_argument('--density', type=float, nargs='+', default=[1.0])
    ap.add_argument('--seeds', type=int, default=5)
    ap.add_argument('--width', type=int, default=None,
                    help='fixed layer width, no FLOPs matching (e.g. 1522 = the pairwise model\'s matched width)')
    a = ap.parse_args()
    srcs = sorted(glob.glob(os.path.join(os.path.expanduser(a.from_dir), '*.yaml'))) if a.from_dir else [BEST]
    srcs = [s for s in srcs if 'baseline' not in os.path.basename(s)]   # complete graph: C(64,3) triples, skip
    graphs = None
    if a.graphs:   # explicit graphs, built from the best-graph config with other generator settings
        graphs = []
        for g in a.graphs:
            graphs += GRAPH_SETS[g] if g in GRAPH_SETS else [tuple(t(v) for t, v in zip((float, float, int), g.split(':')))]
        srcs = [BEST] * len(graphs)
    d = os.path.join(OUT, a.division)
    os.makedirs(d, exist_ok=True)
    n = 0
    for gi, src in enumerate(srcs):
        c = yaml.safe_load(open(src))
        stem = os.path.splitext(os.path.basename(src))[0]
        if graphs:
            sp, p, sd = graphs[gi]
            c['RGRAPH'].update(SPARSITY=sp, P=p, SEED_GRAPH=sd)
            stem = 'mlp_bs128_1gpu_layer3_ws_s{:.6f}_p{:.6f}_g{}'.format(sp, p, sd)
        for v in a.variants:
            for layer in ([None] if v == 'pairwise' or not a.layers else a.layers):
                for dens in ([1.0] if v in ('pairwise', 'search') or a.per_node else a.density):
                    cc = yaml.safe_load(yaml.safe_dump(c))
                    cc.setdefault('HO', {}).update(VARIANTS[v])
                    cc['HO']['DENSITY'] = float(dens)
                    if layer is not None:
                        cc['HO']['LAYERS'] = [layer]
                    if v not in ('pairwise', 'search'):
                        cc['HO']['PER_NODE'] = a.per_node
                        cc['HO']['GATE'] = bool(a.gate)
                        cc['HO']['FORM'] = a.form
                        cc['HO']['SENDERS'] = a.senders
                    cc['TRAIN']['AUTO_MATCH'] = a.width is None
                    if a.width:
                        cc['RGRAPH']['DIM_LIST'] = [a.width] * len(cc['RGRAPH']['DIM_LIST'])
                    cc['RGRAPH']['SEED_TRAIN_START'] = 1
                    cc['RGRAPH']['SEED_TRAIN_END'] = 1 + a.seeds
                    tag = v if v in ('pairwise', 'search') else (
                        '{}_n{}'.format(v, a.per_node) if a.per_node else '{}_d{:.2f}'.format(v, dens))
                    if a.gate and v not in ('pairwise', 'search'):
                        tag += '_gate'
                    if a.form != 'hadamard' and v not in ('pairwise', 'search'):
                        tag += '_proj'
                    if a.senders == 3 and v not in ('pairwise', 'search'):
                        tag += '_s3'
                    if layer is not None:
                        tag += '_L{}'.format(layer)
                    if a.width:
                        tag += '_w{}'.format(a.width)
                    with open(os.path.join(d, '{}_ho_{}.yaml'.format(stem, tag)), 'w') as f:
                        yaml.safe_dump(cc, f, default_flow_style=False)
                    n += 1
    runs = n * a.seeds
    n_pw = len(srcs) * ('pairwise' in a.variants)
    print('{} configs ({} graphs) x {} seeds = {} runs -> configs/baselines/cifar10/mlp_cifar10_ho/{}/'.format(
        n, len(srcs), a.seeds, runs, a.division))
    # M4 Max, 3 jobs at once: ~15 min per pairwise run, ~30 min per 3-body run (2x slower per step)
    hours = (n_pw * 0.25 + (n - n_pw) * 0.5) * a.seeds / 3
    print('rough time with 3 jobs at once on an M4 Max: ~{:.1f} h'.format(hours))
    print('run:  caffeinate -i nice -n 10 bash launch_parallel.sh mlp_cifar10_ho {} 1 3 0 > log_ho_{}.txt 2>&1'.format(
        a.division, a.division))


if __name__ == '__main__':
    main()
