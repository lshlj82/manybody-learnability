#!/usr/bin/env python3
"""Line A sweep: teachers x students x training-set sizes x seeds, run in parallel on the CPU.

    python tools/kbody_sweep.py                                   # pilot: about 500 runs, minutes on a laptop CPU
    python tools/kbody_sweep.py --out checkpoint/kbody/pilot.csv --jobs 8
    python tools/kbody_sweep.py --N 500 2000 8000 --seeds 3 --students oracle triangles random
    python tools/kbody_sweep.py --scaling                         # Line B: n = 16..128, k = 3, 4 (see --help)
    python tools/kbody_sweep.py --baselines                       # Line B: stronger pairwise students, larger N
    python tools/kbody_sweep.py --kan                             # Line B: KAN students (kbody/kan.py)
    python tools/kbody_sweep.py --gated                           # Line B: gated search over all groups (kbody/gated.py)
    python tools/kbody_sweep.py --gated23                         # ... also searching all two-spin products

Models are tiny (about 6,000 parameters), so the CPU is faster than a GPU here; each run takes a few seconds.
Results are appended to the CSV as runs finish, and finished runs are skipped when the same command is repeated.
Analyze with tools/kbody_analysis.py.
"""

import argparse
import csv
import os
import sys

# these models train on the CPU; hide GPUs so that no process opens a CUDA context (about 250 MB of GPU memory
# each) on a GPU that others may be using. Set CUDA_VISIBLE_DEVICES explicitly to override.
# --device cuda (or KBODY_DEVICE=cuda) keeps them visible, e.g. for the gated students at n = 128
_HIDDEN = 'CUDA_VISIBLE_DEVICES' not in os.environ
if os.environ.get('KBODY_DEVICE', 'cpu') == 'cpu':
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from kbody.train import STUDENTS, run           # noqa: E402
from kbody.pool import run_pool                  # noqa: E402

NS_LONG = [1000, 2000, 4000, 8000, 16000, 32000, 64000, 128000, 256000]
NS_SHORT = [250, 500, 1000, 2000, 4000, 8000, 16000, 32000, 64000]
NS_FSS = [int(round(500 * 2 ** (i / 2))) for i in range(15)]          # 500, 707, 1000, ..., 64000


def ns_fine(n, k=3, m_per_n=0.5, center=20.5, steps=range(-3, 5)):
    """grid around the recovery transition of the gated search: center * m ln(E/m) * 2^(j/4), E = C(n, k)"""
    from math import comb, log
    m = max(1, int(round(m_per_n * n)))
    return [int(round(center * m * log(comb(n, k) / m) * 2 ** (j / 4))) for j in steps]
# named sweeps (both teachers each); the output is checkpoint/kbody/<name>.csv
PRESETS = {
    'scaling': dict(n=[16, 32, 64, 128], k=[3, 4], N=NS_SHORT, seeds=3,
                    students=['pairwise', 'pairwise_deep', 'oracle', 'triangles', 'random']),
    'baselines': dict(n=[16, 32, 64], k=[3, 4], N=NS_LONG, seeds=2,
                      students=['pairwise_x4', 'pairwise_long', 'pairwise_x4_long', 'pairwise_deep_x4_long']),
    'kan': dict(n=[16, 32, 64], k=[3, 4], N=NS_LONG, seeds=2, students=['kan', 'kan_smooth', 'kan_x4_long']),
    'gated': dict(n=[16, 32, 64], k=[3], N=NS_SHORT, seeds=2, students=['gated', 'gated_long']),
    'gated23': dict(n=[16, 32, 64], k=[3], N=NS_SHORT, seeds=2, students=['gated23_long']),
    # Line B at n = 128 (hypergraph teacher; best run with --device cuda: 341,376 candidate triples)
    'n128': dict(n=[128], k=[3], N=NS_LONG, seeds=2, students=['gated_long', 'kan_x4_long'], teachers=['hypergraph']),
    # finite-size scaling of the learning transition: N in steps of sqrt(2), 3 seeds (collapse in N / n^a)
    'fss': dict(n=[16, 32, 64], k=[3], N=NS_FSS, seeds=3, students=['oracle', 'gated_long'], teachers=['hypergraph']),
    # direction 2: Baxter-Wu model (three-spin couplings on all triangles of an L x L triangular lattice, L = 4, 6, 8)
    # at T = infinity and at its critical temperature T_c = 2 / ln(1 + sqrt 2); gated_local_long searches only groups
    # within lattice distance 2 (geometry known, couplings not)
    'lattice': dict(n=[16, 36, 64], k=[3], N=NS_SHORT, seeds=2, teachers=['baxterwu', 'baxterwu@Tc'],
                    students=['pairwise_x4_long', 'kan_x4_long', 'oracle', 'triangles', 'gated_long',
                              'gated_local_long']),
    # training recipe at n = 128 (the default recipe fails there: training error > 1 at N = 16,000-64,000)
    'recipe128': dict(n=[128], k=[3], N=[16000, 64000], seeds=1, teachers=['hypergraph'],
                      students=['gated_long_slow', 'gated_long_closed', 'gated_long_closed_slow']),
    # finite-size scaling with the recipe that trains at n = 128 (gates start closed, slow candidate weights)
    'fss2': dict(n=[32, 64, 128], k=[3], N=NS_FSS + [90510, 128000], seeds=2, teachers=['hypergraph'],
                 students=['gated_long_closed_slow']),
    # quenched-disorder average of fss2: four more teacher realizations (random hypergraphs and couplings), one seed
    # each; fss2 is realization 0 with two seeds
    'fss2q': dict(n=[32, 64, 128], k=[3], N=NS_FSS + [90510, 128000], seeds=1,
                  teachers=['hypergraph#1', 'hypergraph#2', 'hypergraph#3', 'hypergraph#4'],
                  students=['gated_long_closed_slow']),
    # training budget at n = 128: the fss2 recipe with 2x and 4x the steps, at the two grid points of the transition,
    # all five teacher realizations of fss2 / fss2q
    'budget128': dict(n=[128], k=[3], N=[11314, 16000], seeds=1,
                      teachers=['hypergraph', 'hypergraph#1', 'hypergraph#2', 'hypergraph#3', 'hypergraph#4'],
                      students=['gated_long_closed_slow_x2', 'gated_long_closed_slow_x4']),
    # finite-size scaling with quenched disorder at a fixed recipe (learning-rate factor 1 for n <= 64): ten teacher
    # realizations, one seed, N in steps of 2^(1/4) from 12 to 41 times m ln(E/m) (a separate grid for each n)
    'fss3': dict(n=[32, 48, 64], k=[3], N={n: ns_fine(n) for n in (32, 48, 64)}, seeds=1,
                 teachers=['hypergraph'] + ['hypergraph#{}'.format(r) for r in range(1, 10)],
                 students=['gated_long_closed_slow']),
    # the same with the first recipe (gates starting half open, gated_long): does the collective switch from many open
    # false triples to the true set sharpen with n? Same teachers and grid as fss3, for a paired comparison
    'fss3open': dict(n=[32, 48, 64], k=[3], N={n: ns_fine(n) for n in (32, 48, 64)}, seeds=1,
                     teachers=['hypergraph'] + ['hypergraph#{}'.format(r) for r in range(1, 10)],
                     students=['gated_long']),
    # gates half open: which false triples stay open on the plateaus? Records the open gates per overlap class with
    # the true triples during training (3 true, 2 shares a pair, 1 shares a spin, 0 disjoint; kbody.train), on the
    # fss3 grid points of the collapse, five teachers; trajectories in checkpoint/kbody/shells/
    'shells': dict(n=[32, 48, 64], k=[3], N={32: ns_fine(32, steps=range(1, 5)), 48: ns_fine(48, steps=range(-3, 2)),
                                             64: ns_fine(64, steps=range(-3, 3))}, seeds=1,
                   teachers=['hypergraph'] + ['hypergraph#{}'.format(r) for r in range(1, 5)],
                   students=['gated_long'], env={'KBODY_SAVE_OPEN': os.path.join(ROOT, 'checkpoint/kbody/shells')}),
    # what holds a true gate open? The first recipe at n = 64 without the MLP, with only the true triples as
    # candidates (with and without MLP), and with the true triples plus 4,000 random false ones; the penalty keeps
    # ln C(n, 3). Gate trajectories in checkpoint/kbody/force/ (compare with shells: gated_long, same teachers)
    'force': dict(n=[64], k=[3], N={64: ns_fine(64, steps=range(-3, 2))}, seeds=1,
                  teachers=['hypergraph', 'hypergraph#1', 'hypergraph#2'],
                  students=['gated_long_nomlp', 'gated_long_true', 'gated_long_true_nomlp', 'gated_long_true4k'],
                  env={'KBODY_SAVE_OPEN': os.path.join(ROOT, 'checkpoint/kbody/force')}),
    # plaquette model (four-spin couplings on the L x L plaquettes of a square lattice) at T = infinity: does Line B
    # hold for k = 4? L = 4, 6, 8, 10 (any L works at T = infinity); local search over the 6n four-spin groups with
    # pairwise distances <= 2 (the plaquettes are 1/6 of them); the full search only where C(n, 4) is manageable
    'plaquette': dict(n=[16, 36, 64, 100], k=[4], N=NS_SHORT + [128000], seeds=2, teachers=['plaquette'],
                      students=['oracle', 'gated_local_long', 'pairwise_x4_long', 'kan_x4_long']),
    'plaquette_full': dict(n=[16, 36], k=[4], N=NS_SHORT + [128000], seeds=2, teachers=['plaquette'],
                           students=['gated_long_closed_slow']),
    # how much of each true three-spin term has the MLP absorbed, on the training and on the validation samples, while
    # the gates decide? First recipe (all candidates) and true candidates only, both with MLP; n = 48 and 64
    'absorb': dict(n=[48, 64], k=[3], N={48: ns_fine(48, steps=range(-3, 2)), 64: ns_fine(64, steps=range(-3, 2))},
                   seeds=1, teachers=['hypergraph', 'hypergraph#1', 'hypergraph#2'],
                   students=['gated_long', 'gated_long_true'],
                   env={'KBODY_SAVE_OPEN': os.path.join(ROOT, 'checkpoint/kbody/absorb')}),
    # limiting the MLP's memorization: the first recipe without MLP, with a quarter of the MLP, with weight decay 0.1 on
    # the MLP; and the closed recipe without MLP. fss3 grid and three of its teachers, for comparison with fss3open
    # (gated_long) and fss3 (closed recipe with MLP)
    'mlpctrl': dict(n=[48, 64], k=[3], N={n: ns_fine(n) for n in (48, 64)}, seeds=1,
                    teachers=['hypergraph', 'hypergraph#1', 'hypergraph#2'],
                    students=['gated_long_nomlp', 'gated_long_mlp_quarter', 'gated_long_mlp_wd',
                              'gated_long_closed_nomlp']),
    # without the MLP the search succeeds below the fss3 grid: the same students at x = 2.6-10.3 (nine steps of
    # 2^(1/4) below the grid), n = 32, 48, 64, three teachers; is the threshold the L0 criterion's x = 3.7?
    'nomlp_low': dict(n=[32, 48, 64], k=[3], N={n: ns_fine(n, steps=range(-12, -3)) for n in (32, 48, 64)}, seeds=1,
                      teachers=['hypergraph', 'hypergraph#1', 'hypergraph#2'],
                      students=['gated_long_nomlp', 'gated_long_closed_nomlp']),
    # threshold without MLP at larger n: m ln(E/m) or m (ln E)^2? n = 96, 128, five teachers, x = 7.2-20.5 in steps of
    # 2^(1/4); closed recipe without MLP at the full learning rate and with the rate scaled by sqrt(E_REF / E)
    'nomlp_big': dict(n=[96, 128], k=[3], N={n: ns_fine(n, steps=range(-6, 1)) for n in (96, 128)}, seeds=1,
                      teachers=['hypergraph'] + ['hypergraph#{}'.format(r) for r in range(1, 5)],
                      students=['gated_long_closed_nomlp', 'gated_long_closed_slow_nomlp']),
    # control for the threshold shift at n = 128: the learning-rate factor of n = 128 (0.35) at n = 32 and 64, the
    # ten teachers of fss3, the fss3 grid shifted up by two steps (14.5 to 49 times m ln(E/m))
    # the search one layer up (kbody.gated.HiddenGatedStudent): k-body units on triples of h = n or 2n learned linear
    # hidden units, hypergraph teacher, n = 32, 48, 64, the fss3 grid widened downward (x = 2.6-29), two seeds; also
    # the input-level search on the same grid for the paired comparison
    'hidden': dict(n=[32, 48, 64], k=[3], N={n: ns_fine(n, steps=range(-12, 3, 2)) for n in (32, 48, 64)}, seeds=1,
                   teachers=['hypergraph'],
                   students=['gated_hidden_long_closed_slow', 'gated_hidden2x_long_closed_slow', 'gated_hidden_long',
                             'gated_long_closed_slow']),
    # the search one layer up with the first layer started at the identity plus eps times the random initialization
    # (eps = 0, 0.5, 1): does the search survive once the basis is right, and how far from it can it start?
    'hidden_id': dict(n=[32, 48, 64], k=[3], N={n: ns_fine(n, steps=range(-12, 3, 2)) for n in (32, 48, 64)}, seeds=1,
                      teachers=['hypergraph'],
                      students=['gated_hidden_id0_long_closed_slow', 'gated_hidden_id05_long_closed_slow',
                                'gated_hidden_id1_long_closed_slow']),
    # two-stage recipe: first layer from an unsupervised ICA of the training inputs (random orthogonal start), then the
    # closed-start search on hidden triples; same grid, two seeds
    'hidden_ica': dict(n=[32, 48, 64], k=[3], N={n: ns_fine(n, steps=range(-12, 3, 2)) for n in (32, 48, 64)}, seeds=2,
                       teachers=['hypergraph'], students=['gated_hidden_ica_long_closed_slow']),
    'lrctrl': dict(n=[32, 64], k=[3], N={n: ns_fine(n, steps=range(-2, 6)) for n in (32, 64)}, seeds=1,
                   teachers=['hypergraph'] + ['hypergraph#{}'.format(r) for r in range(1, 10)],
                   students=['gated_long_closed_lr035']),
    # temperature scan of the Baxter-Wu model at n = 81 (L = 9); T_c and T = infinity are in lattice3
    # K-SAT against XORSAT teachers on the same groups (docs/ksat_plan.md): overlaps per order in the columns ov1 ...
    'ksat': dict(n=[16, 32, 48, 64, 96, 128], k=[3], N=NS_SHORT + [128000, 256000], seeds=1,
                 students=['pairwise_x4_long', 'oracle'],
                 teachers=['xorsat', 'ksat', 'xorsat#1', 'ksat#1', 'xorsat#2', 'ksat#2']),
    # follow-up of the K-SAT sweep (docs/ksat_followup.md)
    # A: overlaps per order during training, at a sample size above the threshold of both teachers
    'ksat_time': dict(n=[16, 32, 64, 96], k=[3], N={16: [4000], 32: [16000], 64: [128000], 96: [256000]}, seeds=1,
                      students=['pairwise_x4_long'], teachers=['xorsat', 'ksat', 'xorsat#1', 'ksat#1', 'xorsat#2', 'ksat#2'],
                      env={'KBODY_SAVE_OVERLAP': os.path.join(ROOT, 'checkpoint/kbody/ksat_time')}),
    # B: one step of the staircase removed (fields + three-spin terms) or the first one (pairs + three-spin terms)
    'ksat_steps': dict(n=[16, 32, 48, 64, 96, 128], k=[3], N=NS_SHORT + [128000, 256000], seeds=1,
                       students=['pairwise_x4_long'],
                       teachers=[t + r for t in ('ksat13', 'ksat23') for r in ('', '#1', '#2')]),
    # C: weight of the terms below order k (0: xorsat, 1: ksat)
    'ksat_weight': dict(n=[16, 32, 48, 64, 96, 128], k=[3], N=NS_SHORT + [128000, 256000], seeds=1,
                        students=['pairwise_x4_long'],
                        teachers=[t + r for t in ('ksatw0.25', 'ksatw0.5', 'ksatw2') for r in ('', '#1', '#2')]),
    # D: the gated search over all pairs and triples on both teachers
    'ksat_search': dict(n=[16, 32, 64], k=[3], N=NS_SHORT + [128000], seeds=1, students=['gated23_long'],
                        teachers=['xorsat', 'ksat', 'xorsat#1', 'ksat#1', 'xorsat#2', 'ksat#2']),
    # E: larger systems, K-SAT teacher alone: does the exponent of N3 go on falling toward that of N2?
    'ksat_large': dict(n=[128, 192, 256], k=[3], N=[32000, 64000, 128000, 256000, 512000, 1024000], seeds=1,
                       students=['pairwise_x4_long'], teachers=['ksat', 'ksat#1', 'ksat#2']),
    # F: decoy pairs, the pair couplings of the clauses moved off the groups
    'ksat_decoy': dict(n=[16, 32, 48, 64, 96, 128], k=[3], N=NS_SHORT + [128000, 256000], seeds=1,
                       students=['pairwise_x4_long'], teachers=['ksatd', 'ksatd#1', 'ksatd#2']),
    # G: four times the training steps at n = 256
    'ksat_budget': dict(n=[256], k=[3], N=[256000, 512000, 1024000], seeds=1,
                        students=['pairwise_x4_long_x4'], teachers=['ksat', 'ksat#1', 'ksat#2']),
    # H: which training budget suffices at each size? 1, 4, 16 times the steps around the threshold of the three-spin part
    'ksat_budget2': dict(n=[96, 128, 192, 256], k=[3],
                         N={96: [64000, 128000, 256000], 128: [128000, 256000, 512000],
                            192: [256000, 512000, 1024000], 256: [512000, 1024000, 2048000]}, seeds=1,
                         students=['pairwise_x4_long', 'pairwise_x4_long_x4', 'pairwise_x4_long_x16'],
                         teachers=['ksat', 'ksat#1', 'ksat#2']),
    # I: the same check for the XORSAT teacher, on a grid in factors of sqrt(2) around its thresholds
    'xorsat_budget': dict(n=[32, 48, 64, 96], k=[3],
                          N={32: [4000, 5657, 8000, 11314, 16000], 48: [11314, 16000, 22627, 32000, 45255],
                             64: [32000, 45255, 64000, 90510, 128000], 96: [90510, 128000, 181019, 256000, 362039]},
                          seeds=1, students=['pairwise_x4_long', 'pairwise_x4_long_x4', 'pairwise_x4_long_x16'],
                          teachers=['xorsat', 'xorsat#1', 'xorsat#2']),
    # density of the groups: the fss3 recipe at m = n/4 and m = n instead of n/2 (five teachers, one seed), on a grid
    # from 5 to 82 times m ln(E/m) in steps of sqrt 2: does the threshold x_c stay where it is at m = n/2 (about 20)?
    'density_lo': dict(n=[32, 48, 64], k=[3], seeds=1, m_per_n=0.25,
                       N={n: ns_fine(n, m_per_n=0.25, steps=range(-8, 9, 2)) for n in (32, 48, 64)},
                       teachers=['hypergraph'] + ['hypergraph#{}'.format(r) for r in range(1, 5)],
                       students=['gated_long_closed_slow']),
    'density_hi': dict(n=[32, 48, 64], k=[3], seeds=1, m_per_n=1.0,
                       N={n: ns_fine(n, m_per_n=1.0, steps=range(-8, 9, 2)) for n in (32, 48, 64)},
                       teachers=['hypergraph'] + ['hypergraph#{}'.format(r) for r in range(1, 5)],
                       students=['gated_long_closed_slow']),
    # the same question without the MLP, where the threshold is that of the selection itself (x_c = 8.2, 9.7, 10.8 at
    # n = 32, 48, 64 for m = n/2, sweeps nomlp_low and mlpctrl): closed recipe without MLP at m = n/4 and m = n,
    # x = 3.6-29 in steps of sqrt 2
    'density_nomlp_lo': dict(n=[32, 48, 64], k=[3], seeds=1, m_per_n=0.25,
                             N={n: ns_fine(n, m_per_n=0.25, steps=range(-10, 3, 2)) for n in (32, 48, 64)},
                             teachers=['hypergraph'] + ['hypergraph#{}'.format(r) for r in range(1, 5)],
                             students=['gated_long_closed_nomlp']),
    'density_nomlp_hi': dict(n=[32, 48, 64], k=[3], seeds=1, m_per_n=1.0,
                             N={n: ns_fine(n, m_per_n=1.0, steps=range(-10, 3, 2)) for n in (32, 48, 64)},
                             teachers=['hypergraph'] + ['hypergraph#{}'.format(r) for r in range(1, 5)],
                             students=['gated_long_closed_nomlp']),
    'tscan': dict(n=[81], k=[3], N=NS_SHORT, seeds=2,
                  teachers=['baxterwu@0.9Tc', 'baxterwu@1.1Tc', 'baxterwu@1.25Tc', 'baxterwu@1.5Tc', 'baxterwu@2Tc'],
                  students=['oracle', 'gated_local_long', 'gated_long_closed_slow', 'pairwise_x4_long']),
    # the same with L = 6, 9, 12 (multiples of 3: the Baxter-Wu order fits the periodic lattice) and Monte Carlo
    # samples every 2 tau sweeps; replaces 'lattice' at T_c, where L = 4, 8 frustrate the order
    # (full search with the recipe that trains up to n = 144: 487,344 candidates; see recipe128 and fss2)
    # larger systems for the sample-cost figures of the manuscript (hypergraph teacher, k = 3, the protocol of the figure):
    # the pairwise MLP at n = 128 above the 256,000 samples of the earlier sweeps (not learned there), in steps of sqrt 2
    'big_mlp': dict(n=[128], k=[3], N=[int(round(256000 * 2 ** (j / 2))) for j in range(-1, 7)], seeds=2,
                    teachers=['hypergraph'], students=['pairwise_x4_long']),
    # the KAN at n = 128 between the two grid points of the sweep n128 that bracket its threshold (64,000 and 128,000)
    'big_kan': dict(n=[128], k=[3], N=[76109, 90510, 107635], seeds=2, teachers=['hypergraph'],
                    students=['kan_x4_long']),
    # longer runs: the gated search with the recipe that trains at n = 128 (fss2) at n = 192 and 256 (1,125,280 and
    # 2,763,520 candidate triples; use --device mps or cuda, --jobs 2), N in steps of sqrt 2
    'big_search': dict(n=[192, 256], k=[3], seeds=1, teachers=['hypergraph'], students=['gated_long_closed_slow'],
                       N={192: [16000, 22627, 32000, 45255, 64000], 256: [22627, 32000, 45255, 64000, 90510]}),
    # the same search with four times the training steps, at the sample sizes where big_search finds the groups but
    # has not yet fitted their weights (training FVU 0.29 at n = 192, 0.67 at n = 256): does the test FVU reach 0.1?
    'big_search4': dict(n=[192, 256], k=[3], seeds=1, teachers=['hypergraph'], students=['gated_long_closed_slow_x4'],
                        N={192: [32000, 45255, 64000], 256: [64000, 90510, 128000]}),
    # the KAN at n = 256 (its threshold extrapolates to about 540,000 samples)
    'big_kan2': dict(n=[256], k=[3], N=[256000, 362039, 512000, 724077, 1024000], seeds=2, teachers=['hypergraph'],
                     students=['kan_x4_long']),
    # units on the true groups at n = 256 and 512 (the sweep scaling ends at n = 128)
    'big_units': dict(n=[256, 512], k=[3], N=NS_SHORT, seeds=3, teachers=['hypergraph'], students=['oracle']),
    'lattice3': dict(n=[36, 81, 144], k=[3], N=NS_SHORT, seeds=2, teachers=['baxterwu', 'baxterwu@Tc'],
                     students=['pairwise_x4_long', 'kan_x4_long', 'oracle', 'triangles', 'gated_long_closed_slow',
                               'gated_local_long']),
}


def preset_size(name, teachers=None):
    p = PRESETS[name]
    teachers = teachers or len(p.get('teachers', ['hypergraph', 'simplicial']))
    nN = sum(len(p['N'][n]) for n in p['n']) if isinstance(p['N'], dict) else len(p['n']) * len(p['N'])
    return teachers * len(p['students']) * nN * len(p['k']) * p['seeds']


FIELDS = ['teacher', 'student', 'n', 'k', 'm', 'N', 'seed', 'steps', 'test_fvu', 'train_fvu', 'val_fvu', 'params',
          'width', 'hits', 'M', 'seconds', 'top_share', 'degree_share', 'ica_align',   # the last three: gated_hidden students only
          'ov1', 'ov2', 'ov3', 'ov4', 'var1', 'var2', 'var3', 'var4']                   # xorsat and ksat teachers: overlap and variance share per order


def read_rows(path):
    """rows of a sweep CSV as dicts; files without a header line are read with the standard columns"""
    with open(path) as f:
        first = f.readline()
        f.seek(0)
        return list(csv.DictReader(f) if first.startswith('teacher,') else csv.DictReader(f, fieldnames=FIELDS))


def _job(args):
    """one run; a failing run (e.g. out of GPU memory) is reported and skipped instead of stopping the sweep"""
    sys.path.insert(0, ROOT)
    from kbody.train import run as r
    try:
        return r(*args[:4], **args[4])
    except Exception as e:                      # noqa: BLE001
        return {'error': '{}: {}'.format(type(e).__name__, str(e).splitlines()[0][:200]), 'args': args[:4],
                'n': args[4].get('n')}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=os.path.join(ROOT, 'checkpoint/kbody/pilot.csv'))
    ap.add_argument('--teachers', nargs='+', default=['hypergraph', 'simplicial'])
    ap.add_argument('--students', nargs='+', choices=list(STUDENTS),
                    default=['pairwise', 'pairwise_deep', 'oracle', 'mixed50', 'triangles', 'wedges', 'random'])
    ap.add_argument('--N', nargs='+', type=int, default=[250, 500, 1000, 2000, 4000, 8000, 16000])
    ap.add_argument('--seeds', type=int, default=5)
    ap.add_argument('--jobs', type=int, default=min(8, max(1, (os.cpu_count() or 2) - 2)),
                    help='parallel runs (default 8 or fewer; each run uses one CPU thread)')
    ap.add_argument('--steps', type=int, default=4000)
    ap.add_argument('--n', nargs='+', type=int, default=[32], help='numbers of input spins')
    ap.add_argument('--k', nargs='+', type=int, default=[3], help='orders of the hidden interactions')
    ap.add_argument('--m-per-n', type=float, default=0.5, help='true groups per spin (m = n * this)')
    ap.add_argument('--scaling', action='store_true',
                    help='Line B scaling sweep: n 16 32 64 128, k 3 4, N 250..64000, 3 seeds, students pairwise, '
                         'pairwise_deep, oracle, triangles, random; output checkpoint/kbody/scaling.csv')
    ap.add_argument('--baselines', action='store_true',
                    help='Line B stronger pairwise baselines: 4x parameters and/or 5x training (and 4 layers), '
                         'n 16 32 64, k 3 4, N 1000..256000, 2 seeds; output checkpoint/kbody/baselines.csv')
    ap.add_argument('--kan', action='store_true',
                    help='Line B KAN students: kan, kan_smooth (curvature penalty), kan_x4_long, n 16 32 64, k 3 4, '
                         'N 1000..256000, 2 seeds; output checkpoint/kbody/kan.csv')
    ap.add_argument('--gated', action='store_true',
                    help='Line B gated students (search over all C(n,3) groups): gated, gated_long, n 16 32 64, k 3, '
                         'N 250..64000, 2 seeds; output checkpoint/kbody/gated.csv')
    ap.add_argument('--gated23', action='store_true',
                    help='gated search over all two- and three-spin products, 5x training: n 16 32 64, k 3, '
                         'N 250..64000, 2 seeds, both teachers; output checkpoint/kbody/gated23.csv')
    ap.add_argument('--shard', default=None, help='i/n: run every n-th job starting at i (1-based), to split a sweep '
                                                    'between machines; merge the CSVs afterwards')
    ap.add_argument('--n128', action='store_true',
                    help='Line B at n = 128: gated_long and kan_x4_long, k 3, N 1000..256000, 2 seeds, hypergraph '
                         'teacher (use --device cuda); output checkpoint/kbody/n128.csv')
    ap.add_argument('--fss', action='store_true',
                    help='finite-size scaling of the learning transition: oracle and gated_long, n 16 32 64, k 3, '
                         'N 500..64000 in steps of sqrt(2), 3 seeds, hypergraph teacher; output checkpoint/kbody/fss.csv')
    ap.add_argument('--lattice', action='store_true',
                    help='direction 2: Baxter-Wu model at T = infinity and T_c, n = 16 36 64 (L = 4 6 8), N 250..64000, '
                         '2 seeds; pairwise, KAN, true groups, triangles of the estimated graph, gated search over '
                         'all triples and over local triples; output checkpoint/kbody/lattice.csv')
    ap.add_argument('--recipe128', action='store_true',
                    help='test of training recipes for the gated search at n = 128 (6 runs; use --device mps/cuda); '
                         'output checkpoint/kbody/recipe128.csv')
    ap.add_argument('--fss2', action='store_true',
                    help='finite-size scaling with gated_long_closed_slow at n = 32 64 128, N 500..128000 in steps of '
                         'sqrt(2), 2 seeds (use --device mps/cuda); output checkpoint/kbody/fss2.csv')
    ap.add_argument('--fss2q', action='store_true',
                    help='fss2 for four more teacher realizations (hypergraph#1..#4), one seed each, 204 runs (use '
                         '--device mps/cuda); output checkpoint/kbody/fss2q.csv')
    ap.add_argument('--budget128', action='store_true',
                    help='n = 128, N = 11314 and 16000, five teachers, the fss2 student with 2x and 4x the steps, 20 runs '
                         '(use --device mps/cuda); output checkpoint/kbody/budget128.csv')
    ap.add_argument('--fss3', action='store_true',
                    help='finite-size scaling with ten teacher realizations, n 32 48 64, N in steps of 2^(1/4) around '
                         'the transition, 240 runs (use --device mps/cuda); output checkpoint/kbody/fss3.csv')
    ap.add_argument('--fss3open', action='store_true',
                    help='fss3 with the first recipe (gates starting half open, gated_long), 240 runs (use --device '
                         'mps/cuda); output checkpoint/kbody/fss3open.csv')
    ap.add_argument('--shells', action='store_true',
                    help='first recipe at the collapse of the false gates, n 32 48 64, five teachers, 75 runs, records '
                         'the open gates per overlap class (use --device mps/cuda); output checkpoint/kbody/shells.csv '
                         'and checkpoint/kbody/shells/*.npz')
    ap.add_argument('--force', action='store_true',
                    help='n = 64, first recipe without MLP / with restricted candidates, three teachers, 60 runs, '
                         'records the gates (use --device mps/cuda); output checkpoint/kbody/force.csv and '
                         'checkpoint/kbody/force/*.npz')
    ap.add_argument('--plaquette', action='store_true',
                    help='plaquette model (k = 4) at T = infinity, n 16 36 64 100, N 250..128000, 2 seeds; oracle, local '
                         'search, pairwise MLP, KAN; 320 runs (use --device mps/cuda); output checkpoint/kbody/plaquette.csv')
    ap.add_argument('--plaquette_full', action='store_true',
                    help='plaquette model: the full search over C(n, 4) groups at n 16 and 36 (1,820 and 58,905 '
                         'candidates), 40 runs; output checkpoint/kbody/plaquette_full.csv')
    ap.add_argument('--absorb', action='store_true',
                    help='n = 48, 64, first recipe and true candidates only, three teachers, 60 runs; records the gates '
                         'and the MLP absorption of the true terms (use --device mps/cuda); output '
                         'checkpoint/kbody/absorb.csv and checkpoint/kbody/absorb/*.npz')
    ap.add_argument('--mlpctrl', action='store_true',
                    help='n = 48, 64, fss3 grid, three teachers: the gated search without MLP, with a quarter of it, '
                         'with weight decay on it, and the closed recipe without MLP; 192 runs (use --device mps/cuda); '
                         'output checkpoint/kbody/mlpctrl.csv')
    ap.add_argument('--nomlp_low', action='store_true',
                    help='the gated search without MLP (gates open and closed) at x = 2.6-10.3, n 32 48 64, three '
                         'teachers, 162 runs (use --device mps/cuda); output checkpoint/kbody/nomlp_low.csv')
    ap.add_argument('--nomlp_big', action='store_true',
                    help='closed recipe without MLP (full and scaled learning rate) at n = 96, 128, five teachers, '
                         'x = 7.2-20.5, 140 runs (use --device mps/cuda); output checkpoint/kbody/nomlp_big.csv')
    ap.add_argument('--hidden', action='store_true',
                    help='the gated search on triples of learned hidden units (h = n and 2n) against the input-level '
                         'search, hypergraph teacher, n 32 48 64, x = 2.6-29, one seed, 96 runs (use --device '
                         'mps/cuda); output checkpoint/kbody/hidden.csv')
    ap.add_argument('--hidden_id', action='store_true',
                    help='the search one layer up with the first layer at the identity plus 0, 0.5, 1 times the random '
                         'initialization, hypergraph teacher, n 32 48 64, x = 2.6-29, one seed, 72 runs; output '
                         'checkpoint/kbody/hidden_id.csv')
    ap.add_argument('--hidden_ica', action='store_true',
                    help='two-stage search one layer up: first layer from an unsupervised ICA of the training inputs, '
                         'then the gated search on hidden triples; hypergraph teacher, n 32 48 64, x = 2.6-29, two '
                         'seeds, 48 runs; output checkpoint/kbody/hidden_ica.csv')
    ap.add_argument('--lrctrl', action='store_true',
                    help='n = 32 and 64 with the learning-rate factor of n = 128, ten teachers, 160 runs (use --device '
                         'mps/cuda); output checkpoint/kbody/lrctrl.csv')
    ap.add_argument('--ksat', action='store_true',
                    help='K-SAT against XORSAT teachers on the same groups, n = 16 ... 128, three teacher realizations '
                         '(docs/ksat_plan.md); output checkpoint/kbody/ksat.csv')
    for nm, hl in (('ksat_time', 'A: overlaps per order during training'), ('ksat_steps', 'B: K-SAT teachers with one order removed'),
                   ('ksat_weight', 'C: weight of the lower-order terms'), ('ksat_search', 'D: gated search on both teachers'),
                   ('ksat_large', 'E: K-SAT teacher at n = 128, 192, 256, up to 1,024,000 samples (54 runs)'),
                   ('ksat_decoy', 'F: pair couplings moved to decoy triples (198 runs)'),
                   ('ksat_budget', 'G: four times the training steps at n = 256 (9 runs)'),
                   ('ksat_budget2', 'H: 1, 4, 16 times the training steps at n = 96 ... 256 (108 runs)'),
                   ('xorsat_budget', 'I: 1, 4, 16 times the training steps, XORSAT teacher, n = 32 ... 96 (180 runs)')):
        ap.add_argument('--' + nm, action='store_true', help='K-SAT follow-up ' + hl + ' (docs/ksat_followup.md)')
    for nm, hl in (('big_mlp', 'pairwise MLP at n = 128, 181,000 to 2,048,000 samples (16 runs)'),
                   ('big_kan', 'KAN at n = 128, 76,000 to 108,000 samples (6 runs)'),
                   ('big_units', 'units on the true groups at n = 256 and 512 (54 runs)'),
                   ('big_search', 'gated search, slow recipe, at n = 192 and 256 (10 runs, --device mps/cuda)'),
                   ('big_search4', 'the same with four times the training steps (6 runs, --device cuda)'),
                   ('big_kan2', 'KAN at n = 256, 256,000 to 1,024,000 samples (10 runs)')):
        ap.add_argument('--' + nm, action='store_true', help='larger systems for the sample-cost figures of the manuscript: ' + hl)
    for nm, hl in (('density_nomlp_lo', 'm = n/4'), ('density_nomlp_hi', 'm = n')):
        ap.add_argument('--' + nm, action='store_true',
                        help='density of the groups without the MLP: closed recipe at ' + hl + ', n 32 48 64, five '
                             'teachers, x = 3.6-29, 105 runs; output checkpoint/kbody/' + nm + '.csv')
    for nm, hl in (('density_lo', 'm = n/4'), ('density_hi', 'm = n')):
        ap.add_argument('--' + nm, action='store_true',
                        help='density of the groups: the fss3 recipe at ' + hl + ', n 32 48 64, five teachers, x = 5-82, '
                             '135 runs; output checkpoint/kbody/' + nm + '.csv (analyze with tools/kbody_density.py)')
    ap.add_argument('--tscan', action='store_true',
                    help='Baxter-Wu at n = 81 for T / T_c = 0.9, 1.1, 1.25, 1.5, 2 (T_c and infinity: lattice3), 4 students, '
                         '2 seeds (use --device mps/cuda); output checkpoint/kbody/tscan.csv')
    ap.add_argument('--lattice3', action='store_true',
                    help='Baxter-Wu at T = infinity and T_c with L = 6, 9, 12 (n = 36, 81, 144) and independent Monte '
                         'Carlo samples; output checkpoint/kbody/lattice3.csv')
    ap.add_argument('--device', default='cpu', choices=['cpu', 'cuda', 'mps'],
                    help='cuda / mps (Apple GPU): train on the GPU (several jobs share it; e.g. --jobs 3 on a 10 GB '
                         'GPU at n = 128)')
    ap.add_argument('--count', action='store_true', help='print the number of runs of the sweep and exit')
    a = ap.parse_args()
    for name in PRESETS:
        if getattr(a, name):
            p = PRESETS[name]
            a.n, a.k, a.N, a.students, a.seeds = p['n'], p['k'], p['N'], p['students'], p['seeds']
            if 'teachers' in p:
                a.teachers = p['teachers']
            if 'm_per_n' in p:
                a.m_per_n = p['m_per_n']
            os.environ.update(p.get('env', {}))         # inherited by the (spawned) workers
            if a.out == os.path.join(ROOT, 'checkpoint/kbody/pilot.csv'):
                a.out = os.path.join(ROOT, 'checkpoint/kbody/{}.csv'.format(name))
    if a.count:
        nN = sum(len(a.N[n]) for n in a.n) if isinstance(a.N, dict) else len(a.n) * len(a.N)
        print(len(a.teachers) * len(a.students) * nN * len(a.k) * a.seeds); return

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    done = set()
    if os.path.isfile(a.out):
        for r in read_rows(a.out):
            done.add((r['teacher'], r['student'], int(r.get('n') or 32), int(r.get('k') or 3), int(r['N']),
                      int(r['seed'])))
    todo = []
    for n in a.n:
        for k in a.k:
            m = max(1, int(round(a.m_per_n * n)))
            todo += [(t, s, N, seed, dict(steps=a.steps, n=n, k=k, m=m, device=a.device)) for t in a.teachers
                     for s in a.students
                     for N in (a.N[n] if isinstance(a.N, dict) else a.N) for seed in range(a.seeds)]
    # longest first (ties in a fixed order, so that shards are the same on every machine)
    todo.sort(key=lambda x: (-x[2] * x[4]['n'] * STUDENTS[x[1]][3] * STUDENTS[x[1]][2], x[0], x[1], x[4]['n'],
                             x[4]['k'], x[2], x[3]))
    if a.shard:                                 # shard the full job list, then drop finished runs
        i, nsh = (int(v) for v in a.shard.split('/'))
        todo = todo[i - 1::nsh]
    todo = [x for x in todo if (x[0], x[1], x[4]['n'], x[4]['k'], x[2], x[3]) not in done]
    print('{} runs to do ({} already in {}), {} parallel jobs'.format(len(todo), len(done), a.out, a.jobs), flush=True)
    new = not os.path.isfile(a.out) or os.path.getsize(a.out) == 0
    with open(a.out, 'a', newline='') as f:
        w = csv.DictWriter(f, FIELDS)
        if new:
            w.writeheader(); f.flush()
        if a.device == 'cuda':                  # workers must see the GPU (they inherit the environment)
            os.environ['KBODY_DEVICE'] = 'cuda'
            if _HIDDEN:
                os.environ.pop('CUDA_VISIBLE_DEVICES', None)
        failed = 0
        for i, r in enumerate(run_pool(_job, todo, a.jobs), 1):
            if 'error' in r:
                failed += 1
                print('  FAILED {} (n={}): {}'.format(r['args'], r['n'], r['error']), flush=True)
            else:
                w.writerow({k: r.get(k, '') for k in FIELDS}); f.flush()
            if i % 20 == 0 or i == len(todo):
                print('  {}/{} done'.format(i, len(todo)), flush=True)
        if failed:
            print('{} runs failed (not written); repeat the command to retry them'.format(failed), flush=True)


if __name__ == '__main__':
    main()
