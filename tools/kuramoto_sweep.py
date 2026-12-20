#!/usr/bin/env python3
"""Sweep for the Kuramoto teachers with hidden triadic couplings (kbody/kuramoto.py): teachers x noise strengths x
students x training-set sizes x seeds.

    python tools/kuramoto_sweep.py --count                        # number of runs of the default scan
    python tools/kuramoto_sweep.py --jobs 8                        # MLP students on the CPU
    python tools/kuramoto_sweep.py --students gated_long_closed_slow --device cuda --jobs 2    # the search on the GPU
    python tools/kuramoto_sweep.py --gamma 0.5 --out checkpoint/kbody/kuramoto_gamma.csv      # non-identical oscillators
    tools/kuramoto_density.sh                                      # the threshold of the search at m = n/4, n/2, n

Default scan: n = 32, 48, 64 oscillators with m = n/2 hidden triangles; the hypergraph teacher (triadic couplings only)
and the simplicial one (triadic plus pairwise on the triangle edges); noise D = infinity (uniform phases), 1 and 0.25
(the triangles order); students pairwise_x4_long, oracle and gated_long_closed_slow; N = 1000..32000, one seed.
Results are appended to the CSV as runs finish; finished runs are skipped when the command is repeated. The Langevin
snapshots are cached under $KBODY_MC_CACHE (default checkpoint/kbody/mc_cache), shared by the students of a sweep.
"""

import argparse
import csv
import os
import sys

_HIDDEN = 'CUDA_VISIBLE_DEVICES' not in os.environ
if os.environ.get('KBODY_DEVICE', 'cpu') == 'cpu':
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from kbody.kuramoto import STUDENTS           # noqa: E402
from kbody.pool import run_pool               # noqa: E402

FIELDS = ['teacher', 'student', 'n', 'k', 'm', 'D', 'gamma', 'chains', 'N', 'seed', 'steps', 'test_fvu', 'train_fvu',
          'val_fvu', 'params', 'width', 'hits', 'M', 'order', 'seconds']


def read_rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def _job(args):
    sys.path.insert(0, ROOT)
    from kbody.kuramoto import run as r
    try:
        return r(*args[:4], **args[4])
    except Exception as e:                      # noqa: BLE001
        return {'error': '{}: {}'.format(type(e).__name__, str(e).splitlines()[0][:200]), 'args': args[:4]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=os.path.join(ROOT, 'checkpoint/kbody/kuramoto.csv'))
    ap.add_argument('--teachers', nargs='+', default=['kuramoto', 'kuramoto_pairs'])
    ap.add_argument('--students', nargs='+', choices=list(STUDENTS),
                    default=['pairwise_x4_long', 'oracle', 'gated_long_closed_slow'])
    ap.add_argument('--n', nargs='+', type=int, default=[32, 48, 64])
    ap.add_argument('--D', nargs='+', default=['inf', '1', '0.25'], help='noise strengths (inf: uniform phases)')
    ap.add_argument('--gamma', type=float, default=0.0, help='Lorentzian width of the natural frequencies')
    ap.add_argument('--chains', type=int, default=64, help='independent Langevin chains the snapshots come from '
                    '(in the ordered regime each chain stays in one basin of V)')
    ap.add_argument('--N', nargs='+', type=int, default=[1000, 2000, 4000, 8000, 16000, 32000])
    ap.add_argument('--m_per_n', type=float, default=None,
                    help='hidden triangles per oscillator (default 1/2, i.e., m = n/2); with another value write to a '
                         'separate file with --out, since finished runs are recognized without m')
    ap.add_argument('--x', nargs='+', type=float, default=None,
                    help='sample sizes in units of the information needed, N = x m ln(E/m) with E = C(n, 3), a '
                         'separate grid for each n; replaces --N')
    ap.add_argument('--seeds', type=int, default=1)
    ap.add_argument('--seed-ids', nargs='+', type=int, default=None, help='explicit training seeds (default 0..seeds-1)')
    ap.add_argument('--steps', type=int, default=4000)
    ap.add_argument('--jobs', type=int, default=min(8, max(1, (os.cpu_count() or 2) - 2)))
    ap.add_argument('--device', default='cpu', choices=['cpu', 'cuda', 'mps'])
    ap.add_argument('--shard', default=None, help='i/n: every n-th job starting at i (1-based)')
    ap.add_argument('--count', action='store_true')
    a = ap.parse_args()
    Ds = [None if d == 'inf' else float(d) for d in a.D]
    from math import comb, log

    def m_of(n):
        return max(1, int(round(a.m_per_n * n))) if a.m_per_n else n // 2

    def Ns_of(n):
        if not a.x:
            return a.N
        return [int(round(x * m_of(n) * log(comb(n, 3) / m_of(n)))) for x in a.x]
    if a.count:
        print(len(a.teachers) * len(Ds) * len(a.students) * sum(len(Ns_of(n)) for n in a.n)
              * (len(a.seed_ids) if a.seed_ids else a.seeds)); return
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    done = set()
    if os.path.isfile(a.out):
        for r in read_rows(a.out):
            done.add((r['teacher'], r['student'], int(r['n']), r['D'], float(r['gamma']), int(r.get('chains') or 64),
                      int(r['N']), int(r['seed'])))
    todo = [(t, s, N, seed, dict(steps=a.steps, n=n, m=m_of(n), D=D, gamma=a.gamma, device=a.device, chains=a.chains))
            for n in a.n for t in a.teachers for D in Ds for s in a.students for N in Ns_of(n)
            for seed in (a.seed_ids if a.seed_ids else range(a.seeds))]
    todo.sort(key=lambda x: (-x[2] * x[4]['n'] * STUDENTS[x[1]][2] * (3 if STUDENTS[x[1]][0] == 'gated' else 1),
                             x[0], x[1], x[4]['n'], str(x[4]['D']), x[2], x[3]))
    if a.shard:
        i, nsh = (int(v) for v in a.shard.split('/'))
        todo = todo[i - 1::nsh]
    todo = [x for x in todo if (x[0], x[1], x[4]['n'], 'inf' if x[4]['D'] is None else str(x[4]['D']), a.gamma,
                                a.chains, x[2], x[3]) not in done]
    print('{} runs to do ({} already in {}), {} parallel jobs'.format(len(todo), len(done), a.out, a.jobs), flush=True)
    new = not os.path.isfile(a.out) or os.path.getsize(a.out) == 0
    fields = FIELDS if new else open(a.out).readline().strip().split(',')     # older files have no chains column
    if 'chains' not in fields and a.chains != 64:
        sys.exit('{} has no chains column: write runs with --chains {} to a new file'.format(a.out, a.chains))
    with open(a.out, 'a', newline='') as f:
        w = csv.DictWriter(f, fields)
        if new:
            w.writeheader(); f.flush()
        if a.device == 'cuda':
            os.environ['KBODY_DEVICE'] = 'cuda'
            if _HIDDEN:
                os.environ.pop('CUDA_VISIBLE_DEVICES', None)
        for i, r in enumerate(run_pool(_job, todo, a.jobs), 1):
            if 'error' in r:
                print('[{}/{}] FAILED {}: {}'.format(i, len(todo), r['args'], r['error']), flush=True)
                continue
            w.writerow({k: r[k] for k in fields}); f.flush()
            print('[{}/{}] {} {} n={} D={} N={} seed={}: test FVU {:.3f} (train {:.3f}) hits {}/{} order {} '
                  '{:.0f}s'.format(i, len(todo), r['teacher'], r['student'], r['n'], r['D'], r['N'], r['seed'],
                                   r['test_fvu'], r['train_fvu'], r['hits'], r['M'], r['order'], r['seconds']), flush=True)


if __name__ == '__main__':
    main()
