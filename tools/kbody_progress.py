#!/usr/bin/env python3
"""Progress of a k-body sweep, and a first look at its results, from one or more CSVs (duplicates counted once).

    python tools/kbody_progress.py                                   # KAN sweep: kan.csv (+ kan_*.csv)
    python tools/kbody_progress.py --sweep gated23 a.csv b.csv       # totals from the sweep's definition

1. finished runs per student and number of spins n, out of the expected number (all teachers, k, N, seeds)
2. CPU time spent so far (sum of run times) and the slowest finished runs
3. mean test FVU per student, n and N so far (teachers and k pooled; a first look, not the analysis:
   use kbody_scaling.py when the sweep is complete)
"""

import argparse
import csv
import glob
import os
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


FIELDS = ['teacher', 'student', 'n', 'k', 'm', 'N', 'seed', 'steps', 'test_fvu', 'train_fvu', 'val_fvu', 'params', 'width', 'hits', 'M', 'seconds']


def read_rows(path):
    """rows of a sweep CSV as dicts; files without a header line are read with the standard columns"""
    with open(path) as f:
        first = f.readline()
        f.seek(0)
        return list(csv.DictReader(f) if first.startswith('teacher,') else csv.DictReader(f, fieldnames=FIELDS))
KEY = ('teacher', 'student', 'n', 'k', 'N', 'seed')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    d = os.path.join(ROOT, 'checkpoint/kbody')
    ap.add_argument('csv', nargs='*', help='sweep CSVs (default: checkpoint/kbody/<sweep>.csv and <sweep>_*.csv)')
    ap.add_argument('--sweep', default='kan', help='named sweep of kbody_sweep.py (kan, gated, gated23, scaling, '
                                                  'baselines): sets the expected numbers of runs')
    ap.add_argument('--total', type=int, default=None, help='expected number of runs (default: from --sweep)')
    ap.add_argument('--per-cell', type=int, default=None, help='expected runs per student and n (default: from --sweep)')
    a = ap.parse_args()
    import sys
    sys.path.insert(0, os.path.join(ROOT, 'tools'))
    from kbody_sweep import PRESETS, preset_size
    if a.sweep in PRESETS:
        p = PRESETS[a.sweep]
        a.total = a.total or preset_size(a.sweep)
        a.per_cell = a.per_cell or a.total // (len(p['students']) * len(p['n']))
    if not a.csv:
        a.csv = sorted(glob.glob(os.path.join(d, a.sweep + '.csv')) + glob.glob(os.path.join(d, a.sweep + '_*.csv')))
    runs = {}
    for path in a.csv:
        try:
            for r in read_rows(path):
                try:
                    runs[tuple(r[k] for k in KEY)] = r
                except KeyError:
                    pass
        except FileNotFoundError:
            pass
    rows = [r for r in runs.values() if r.get('test_fvu') not in (None, '')]
    if not rows:
        print('no finished runs in {}'.format(', '.join(a.csv))); return
    students = sorted({r['student'] for r in rows})
    ns = sorted({int(r['n']) for r in rows})
    Ns = sorted({int(r['N']) for r in rows})

    print('{} / {} runs finished ({:.0f}%)\n'.format(len(rows), a.total, 100 * len(rows) / a.total))
    print('1. finished runs per student and n (out of {} each)'.format(a.per_cell))
    cnt = defaultdict(int)
    for r in rows:
        cnt[(r['student'], int(r['n']))] += 1
    print('{:<16s}'.format('student \\ n') + ''.join('{:>10d}'.format(n) for n in ns))
    for s in students:
        print('{:<16s}'.format(s) + ''.join('{:>10s}'.format('{}/{}'.format(cnt[(s, n)], a.per_cell)) for n in ns))

    secs = [float(r['seconds']) for r in rows if r.get('seconds')]
    print('\n2. CPU time of the finished runs: {:.1f} h (median {:.0f} s, longest {:.0f} min)'.format(
        sum(secs) / 3600, sorted(secs)[len(secs) // 2], max(secs) / 60))
    for r in sorted(rows, key=lambda r: -float(r.get('seconds') or 0))[:3]:
        print('   {:<13s} n={:<3s} k={} N={:<7s} {:.0f} min'.format(r['student'], r['n'], r['k'], r['N'],
                                                                 float(r['seconds']) / 60))

    print('\n3. mean test FVU so far (teachers and k pooled; "." = no run yet)')
    fv = defaultdict(list)
    for r in rows:
        fv[(r['student'], int(r['n']), int(r['N']))].append(float(r['test_fvu']))
    for s in students:
        print('  {}'.format(s))
        print('    {:<8s}'.format('n \\ N') + ''.join('{:>8d}'.format(N) for N in Ns))
        for n in ns:
            cells = ['{:>8.3f}'.format(sum(v) / len(v)) if (v := fv.get((s, n, N))) else '{:>8s}'.format('.')
                     for N in Ns]
            print('    {:<8d}'.format(n) + ''.join(cells))


if __name__ == '__main__':
    main()
