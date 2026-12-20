#!/usr/bin/env python3
"""K-SAT against XORSAT teachers (docs/ksat_plan.md): the overlap of each student with the three-spin part of the
teacher against the number of samples, the samples N3 at which it first exceeds 0.7 (per teacher realization), and
the growth of N3 with n. For the K-SAT teacher also N2, the same for the pair couplings.

    python tools/ksat_analysis.py [docs/data/ksat.csv]
"""
import collections
import csv
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LEVEL = 0.7


def crossing(Ns, v, level=LEVEL):
    """N at which v first exceeds level, interpolated in log N; flag '<' or '>' if outside the sweep"""
    if v[0] >= level:
        return '<', float(Ns[0])
    for i in range(1, len(Ns)):
        if v[i - 1] < level <= v[i]:
            t = (level - v[i - 1]) / (v[i] - v[i - 1])
            return '', float(np.exp(np.log(Ns[i - 1]) + t * (np.log(Ns[i]) - np.log(Ns[i - 1]))))
    return '>', float(Ns[-1])


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, 'docs/data/ksat.csv')
    ov = collections.defaultdict(lambda: collections.defaultdict(dict))      # (teacher, student, n, order)[realization][N]
    for r in csv.DictReader(open(path)):
        t, _, real = r['teacher'].partition('#')
        for d in (2, 3):
            if r.get('ov%d' % d):
                ov[(t, r['student'], int(r['n']), d)][real or '0'].setdefault(int(r['N']), []).append(float(r['ov%d' % d]))
    Ns = sorted({N for k in ov for q in ov[k].values() for N in q})
    reals = sorted({q for k in ov for q in ov[k]})
    print('{} teacher realizations; overlap with the three-spin part of the teacher, mean over realizations'.format(len(reals)))
    print('{:<7s} {:<17s} {:>4s} '.format('teacher', 'student', 'n') + ' '.join('{:>6d}'.format(N) for N in Ns))
    cross = collections.defaultdict(dict)
    for key in sorted(ov):
        per = []
        for q in sorted(ov[key]):
            have = sorted(ov[key][q])
            per.append(crossing(have, [float(np.mean(ov[key][q][N])) for N in have]))
        cross[(key[0], key[1], key[3])][key[2]] = per
        if key[3] == 3:
            row = ' '.join('{:>6.2f}'.format(np.mean([np.mean(ov[key][q][N]) for q in ov[key] if N in ov[key][q]])) for N in Ns)
            print('{:<7s} {:<17s} {:>4d} {}'.format(key[0], key[1], key[2], row))
    for d, name in ((3, 'N3: samples at which the overlap with the three-spin part first exceeds'),
                    (2, 'N2: the same for the pair couplings (K-SAT teacher), level')):
        print('\n{} {} (geometric mean over realizations [min, max]; > or <: outside the sweep)'.format(name, LEVEL))
        for key in sorted(k for k in cross if k[2] == d):
            cells, pts = [], []
            for n in sorted(cross[key]):
                per = cross[key][n]
                x = np.array([p[1] for p in per])
                fl = ''.join(sorted({p[0] for p in per}))
                cells.append('n={}: {}{:.0f} [{:.0f}, {:.0f}]'.format(n, fl, np.exp(np.log(x).mean()), x.min(), x.max()))
                if fl == '':
                    pts.append((n, np.exp(np.log(x).mean())))
            a = np.polyfit(np.log([p[0] for p in pts]), np.log([p[1] for p in pts]), 1)[0] if len(pts) >= 2 else np.nan
            per_real = []
            for i in range(len(reals)):
                pr = [(n, cross[key][n][i][1]) for n in sorted(cross[key]) if i < len(cross[key][n]) and cross[key][n][i][0] == '']
                if len(pr) >= 2:
                    per_real.append(np.polyfit(np.log([p[0] for p in pr]), np.log([p[1] for p in pr]), 1)[0])
            print('{:<7s} {:<17s} exponent {:+.2f} over n = {} (per realization: {})'.format(
                key[0], key[1], a, [p[0] for p in pts], ', '.join('{:+.2f}'.format(v) for v in per_real)))
            print('        ' + ';  '.join(cells))
    print('\nratio N3(XORSAT) / N3(K-SAT), pairwise MLP, per realization where both are within the sweep')
    for n in sorted(cross[('xorsat', 'pairwise_x4_long', 3)]):
        a, b = cross[('xorsat', 'pairwise_x4_long', 3)][n], cross[('ksat', 'pairwise_x4_long', 3)][n]
        r = ['{:.2f}'.format(x[1] / y[1]) if x[0] == y[0] == '' else ('>{:.2f}'.format(x[1] / y[1]) if x[0] == '>' and y[0] == '' else '.')
             for x, y in zip(a, b)]
        print('   n = {:>3d}: {}'.format(n, ', '.join(r)))


if __name__ == '__main__':
    main()
