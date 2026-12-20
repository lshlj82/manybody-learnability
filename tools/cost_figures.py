"""Figures of the sample cost in the manuscript:

    cost_all       the main result: samples N* needed by the four students, one panel per teacher
                   (hypergraph k = 3, 4, plaquette k = 4, simplicial k = 3, 4, oscillators), standard protocol
    cost_large      larger systems with the protocols that train there, and N* in units of that of the units
    search_threshold  threshold x_c of the gated search against n, spins and oscillators in all states
    osc_ordered       synchronized oscillators

    PAPER_FIGS=1 python tools/cost_figures.py      # -> docs/figures/cost_all, cost_large, search_threshold, osc_ordered (.pdf/.png)
"""
import collections
import csv
import os
import sys
from math import comb, log

import numpy as np
import matplotlib

matplotlib.use('Agg')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figstyle                                                         # noqa: E402

figstyle.apply()
import matplotlib.pyplot as plt                                         # noqa: E402
from matplotlib.lines import Line2D                                     # noqa: E402
from matplotlib.ticker import NullFormatter                             # noqa: E402
from kbody_scaling import n_star, read_rows                             # noqa: E402
from kuramoto_analysis import crossing, dkey                            # noqa: E402
from images_panels import C, MK, WIDTH, panel, save, guide, bound     # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'docs/data')
STUDENTS = ('units', 'search', 'kan', 'pairwise')
LABELS = {'units': 'units on the true groups', 'search': 'gated search', 'kan': 'KAN', 'pairwise': 'pairwise MLP'}
# the standard protocol of each student (the table of protocols in the manuscript); the search over local groups for the plaquette teacher
STD = {'units': 'oracle', 'search': 'gated_long', 'kan': 'kan_x4_long', 'pairwise': 'pairwise_x4_long'}
SPIN_FILES = ('kbody_scaling.csv', 'kbody_baselines.csv', 'kbody_kan.csv', 'kbody_gated.csv', 'kbody_big_units.csv',
              'kbody_big_units192.csv', 'kbody_big_units384.csv', 'kbody_big_kan.csv', 'kbody_big_kan2.csv',
              'kbody_big_kan3.csv', 'kbody_plaquette.csv')
KAN512 = 2.32e7      # KAN at n = 512: test FVU 0.11 at the largest sample size, 2.32e7 (kbody_big_kan512.csv)


def spin_curves():
    """{(teacher, k, student, n): {N: [test FVU]}} of the standard protocols; the KAN of kbody_n128.csv only"""
    d = collections.defaultdict(lambda: collections.defaultdict(list))
    for f in SPIN_FILES + ('kbody_n128.csv',):
        for r in read_rows(os.path.join(DATA, f)):
            if f == 'kbody_n128.csv' and r['student'] != 'kan_x4_long':
                continue
            d[(r['teacher'].split('#')[0], int(r.get('k') or 3), r['student'], int(r['n']))][int(r['N'])].append(
                float(r['test_fvu']))
    return d


def nstar_of(curve):
    Ns = sorted(curve)
    v = n_star(Ns, [np.mean(curve[N]) for N in Ns], 0.1)
    return (abs(v), '') if v else (max(Ns), '>')


def osc_runs():
    by = collections.defaultdict(list)
    for f in ('kuramoto.csv', 'kuramoto_long.csv', 'kuramoto_oraclepairs.csv'):
        for r in csv.DictReader(open(os.path.join(DATA, f))):
            if int(r.get('chains') or 64) == 64 and float(r.get('gamma') or 0) == 0:
                by[(r['teacher'].split('#')[0], r['student'], int(r['n']), dkey(r['D']), int(r['N']))].append(r)
    return by


def osc_nstar(by, t, st, n, d):
    Ns = sorted({q[4] for q in by if q[:4] == (t, st, n, d)})
    if not Ns:
        return None
    return crossing(Ns, [np.mean([float(r['test_fvu']) for r in by[(t, st, n, d, N)]]) for N in Ns], 0.1)


def log2_axis(a, ns, pad=1.3):
    a.set_xscale('log', base=2); a.set_yscale('log')
    figstyle.pow2_axis(a)          # ticks at every power of two, whatever sizes were simulated
    a.set_xlim(ns[0] / pad, ns[-1] * pad)


def student_legend(fig, y=0.0, extra=()):
    h = [Line2D([], [], color=C[s], marker=MK[s], ms=4, lw=1.1, label=LABELS[s]) for s in STUDENTS] + list(extra)
    fig.legend(handles=h, loc='upper center', bbox_to_anchor=(0.5, y), ncol=len(h), frameon=False, fontsize=8,
               handlelength=2.2, columnspacing=1.4)


def main_figure():
    d = spin_curves()
    fig, ax = plt.subplots(2, 3, figsize=(WIDTH, 4.6))
    panels = [(ax[0, 0], 'hypergraph', 3, '(a)'), (ax[0, 1], 'hypergraph', 4, '(b)'), (ax[0, 2], 'plaquette', 4, '(c)'),
              (ax[1, 0], 'simplicial', 3, '(d)'), (ax[1, 1], 'simplicial', 4, '(e)')]
    for a, t, k, lab in panels:
        ns_all = sorted({key[3] for key in d if key[0] == t and key[1] == k})
        for s in STUDENTS:
            st = 'gated_local_long' if (t == 'plaquette' and s == 'search') else STD[s]
            pts, bnd = [], []
            for n in ns_all:
                if (t, k, st, n) in d:
                    v, fl = nstar_of(d[(t, k, st, n)])
                    (bnd if fl else pts).append((n, v))
            if t == 'hypergraph' and k == 3 and s == 'kan':
                bnd.append((512, KAN512))
            if pts:
                a.plot(*zip(*pts), MK[s] + '-', color=C[s], ms=4, lw=1.1)
            for n, v in bnd:      # the KAN and the MLP can share a bound: drawn side by side
                bound(a, n * {'kan': 0.93, 'pairwise': 1.07}.get(s, 1.0), v, C[s], True)
            print(t, k, s, [(n, round(v)) for n, v in pts], 'bounds', [(n, round(v)) for n, v in bnd])
        ns = [n for n in ns_all if n <= (512 if t == 'hypergraph' and k == 3 else 128)]
        if t == 'hypergraph' and k == 3:
            ns = sorted(set(ns) | {512})
        log2_axis(a, ns)
        a.set_xlabel('spins $n$')
        a.set_ylabel(r'samples needed $N^{\ast}$')
        a.text(0.05, 0.95, '%s, $k=%d$' % (t, k), transform=a.transAxes, ha='left', va='top', fontsize=8)
        panel(a, lab)
    # common vertical range for the spin panels
    for a, *_ in panels:
        a.set_ylim(2e2, 1e8 if a is ax[0, 0] else 1e6)
    guide(ax[0, 0], 40, 160, 300, 1, r'$\propto n$', ha='left', va='center')
    guide(ax[0, 0], 20, 40, 6e4, 2, r'$\propto n^{2}$', ha='right', va='bottom')
    # k = 4: the pairwise students grow about as n^3
    guide(ax[0, 1], 64, 128, 2e4, 3, r'$\propto n^{3}$', ha='right', va='bottom')
    guide(ax[0, 1], 40, 120, 300, 1, r'$\propto n$', ha='left', va='center')
    guide(ax[0, 2], 16, 24, 2.5e4, 3, r'$\propto n^{3}$', ha='left', va='bottom')
    guide(ax[0, 2], 30, 80, 300, 1, r'$\propto n$', ha='left', va='center')
    # (f) oscillators, uniform phases: triadic-only (filled, solid) and simplicial (open, dotted)
    a = ax[1, 2]
    by = osc_runs()
    onames = {'units': 'oracle', 'search': 'gated_long_closed_slow', 'pairwise': 'pairwise_x4_long'}
    ons = sorted({q[2] for q in by if q[0] == 'kuramoto' and q[1] in onames.values()})
    drawn = set()
    for t, ls, fill in (('kuramoto', '-', True), ('kuramoto_pairs', ':', False)):
        for s, st in onames.items():
            pts, bnd = [], []
            for n in ons:
                c = osc_nstar(by, t, st, n, 'inf')
                if c is None:
                    continue
                (bnd if c[1] else pts).append((n, c[0], c[1]))
            if pts:
                a.plot([p[0] for p in pts], [p[1] for p in pts], MK[s] + ls, color=C[s], ms=4, lw=1.1,
                       mfc=C[s] if fill else 'white')
            if s == 'units' and bnd:
                # a bound of the units (simplicial teacher, n = 96, 128) carries their symbol (open: simplicial),
                # so that it is not read as one of the MLP's arrows, which sit beside it
                xb = [b[0] * 0.94 for b in bnd]
                a.plot(xb, [b[1] for b in bnd], MK[s], color=C[s], ms=4, mfc=C[s] if fill else 'white', zorder=3)
                for x, (n, v, fl) in zip(xb, bnd):
                    a.annotate('', xy=(x, v * 2.2), xytext=(x, v * 1.12), arrowprops=dict(
                        arrowstyle='->', color=C[s], lw=0.9, shrinkA=0, shrinkB=0))
                bnd = []
            for n, v, fl in bnd:
                if (s, n) not in drawn:      # the units of the simplicial teacher and the MLP share n = 96, 128: side by side
                    drawn.add((s, n))
                    bound(a, n * {'units': 0.94, 'pairwise': 1.06}.get(s, 1.0), v, C[s], fl == '>')
            print(t, s, [(p[0], round(p[1])) for p in pts], 'bounds', [(p[0], round(p[1]), p[2]) for p in bnd])
    log2_axis(a, ons, pad=1.2)
    a.set_ylim(15, 2e5)
    a.set_xlabel('oscillators $n$'); a.set_ylabel(r'snapshots needed $N^{\ast}$')
    a.text(0.97, 0.13, 'oscillators,\nuniform phases', transform=a.transAxes, ha='right', va='bottom', fontsize=8)
    panel(a, '(f)')
    figstyle.finish(fig, textwidth=WIDTH, w_pad=0.8, h_pad=0.6)
    # (f) only: the oscillator teacher by filling and line style
    extra = [Line2D([], [], color='0.3', marker='o', ms=4, lw=1.1, label='(f) triadic-only'),
             Line2D([], [], color='0.3', marker='o', mfc='white', ms=4, lw=1.1, ls=':', label='(f) simplicial')]
    student_legend(fig, y=0.02, extra=extra)
    save(fig, 'cost_all')


def large_figure():
    """(a) hypergraph k = 3 up to n = 512: each student with the protocol that trains at large n (filled) next to the
    standard one where they differ (open); (b) N* in units of that of the units on the true groups"""
    d = spin_curves()
    units = {n: nstar_of(d[('hypergraph', 3, 'oracle', n)])[0] for n in sorted(
        {key[3] for key in d if key[:3] == ('hypergraph', 3, 'oracle')})}
    # the search with gates starting closed and a lower learning rate for the candidates (standard number of steps up
    # to n = 128, four times the steps from n = 192)
    slow = collections.defaultdict(lambda: collections.defaultdict(list))
    for f, st in (('kbody_fss2.csv', 'gated_long_closed_slow'), ('kbody_big_search4.csv', 'gated_long_closed_slow_x4'),
                  ('kbody_big_search320.csv', 'gated_long_closed_slow_x4'),
                  ('kbody_big_search320_r.csv', 'gated_long_closed_slow_x4'),
                  ('kbody_big_search4_r.csv', 'gated_long_closed_slow_x4')):
        for r in read_rows(os.path.join(DATA, f)):
            if r['teacher'].split('#')[0] == 'hypergraph' and r['student'] == st:
                slow[int(r['n'])][int(r['N'])].append(float(r['test_fvu']))
    srch = {n: nstar_of(slow[n])[0] for n in sorted(slow)}
    # the pairwise MLP trained online (another criterion: the overlap with the target stays above 0.7)
    onl = collections.defaultdict(list)
    for r in csv.DictReader(open(os.path.join(DATA, 'online_xorsat.csv'))):
        if int(r['wn']) == 4:
            onl[(int(r['n']), float(r['lr']))].append(float(r['N3']) if r['N3'] else None)
    best = {}
    for (n, lr), v in onl.items():
        if all(v):
            gm = float(np.exp(np.mean(np.log(v))))
            best[n] = min(best.get(n, gm), gm)
    std = {s: {} for s in STUDENTS}
    for s in STUDENTS:
        for key in d:
            if key[:3] == ('hypergraph', 3, STD[s]):
                v, fl = nstar_of(d[key])
                if not fl and not (s == 'search' and key[3] > 64):     # the standard search does not train at 128
                    std[s][key[3]] = v
    fig, ax = plt.subplots(1, 2, figsize=(WIDTH, 2.5))
    a = ax[0]
    a.plot(sorted(units), [units[n] for n in sorted(units)], MK['units'] + '-', color=C['units'], ms=4, lw=1.1)
    a.plot(sorted(std['kan']), [std['kan'][n] for n in sorted(std['kan'])], MK['kan'] + '-', color=C['kan'], ms=4, lw=1.1)
    bound(a, 512, KAN512, C['kan'], True)
    a.plot(sorted(srch), [srch[n] for n in sorted(srch)], MK['search'] + '-', color=C['search'], ms=4, lw=1.1)
    a.plot(sorted(std['search']), [std['search'][n] for n in sorted(std['search'])], MK['search'] + '--',
           color=C['search'], mfc='white', ms=4, lw=1.1)
    a.plot(sorted(best), [best[n] for n in sorted(best)], MK['pairwise'] + '-', color=C['pairwise'], ms=4, lw=1.1)
    a.plot(sorted(std['pairwise']), [std['pairwise'][n] for n in sorted(std['pairwise'])], MK['pairwise'] + '--',
           color=C['pairwise'], mfc='white', ms=4, lw=1.1)
    ns = [16, 32, 64, 128, 192, 256, 320, 384, 512]
    log2_axis(a, ns)
    a.set_ylim(2e2, 1.5e8)
    guide(a, 90, 360, 620, 1, r'$\propto n$', ha='left', va='center')
    guide(a, 20, 40, 2.5e5, 2, r'$\propto n^{2}$', ha='right', va='bottom')
    a.set_xlabel('spins $n$'); a.set_ylabel(r'samples needed $N^{\ast}$')
    panel(a, '(a)')
    a = ax[1]
    for s, cur, ls, fill in (('search', srch, '-', True), ('search', std['search'], '--', False),
                             ('kan', std['kan'], '-', True), ('pairwise', std['pairwise'], '--', False)):
        xs = [n for n in sorted(cur) if n in units]
        a.plot(xs, [cur[n] / units[n] for n in xs], MK[s] + ls, color=C[s], mfc=C[s] if fill else 'white', ms=4, lw=1.1)
        print('ratio', s, ls, [(n, round(cur[n] / units[n], 1)) for n in xs])
    log2_axis(a, ns)
    a.set_ylim(1, 300)
    a.set_xlabel('spins $n$'); a.set_ylabel(r'$N^{\ast}$ / $N^{\ast}$ of the units'); figstyle.plain_log_y(a)
    panel(a, '(b)')
    figstyle.finish(fig, textwidth=WIDTH, w_pad=0.8)
    extra = [Line2D([], [], color='0.3', marker='o', mfc='white', ms=4, lw=1.1, ls='--', label='standard protocol')]
    student_legend(fig, y=0.03, extra=extra)
    save(fig, 'cost_large')


def x_at(xs, r, level):
    for i in range(1, len(xs)):
        if r[i - 1] < level <= r[i]:
            t = (level - r[i - 1]) / (r[i] - r[i - 1])
            return float(np.exp(np.log(xs[i - 1]) + t * (np.log(xs[i]) - np.log(xs[i - 1]))))
    return np.nan


def threshold_figure():
    """x_c (half of the true groups kept; bars: 10% to 90%) against n, for the spin search with gates starting closed
    and the oscillator search in both teachers and both states"""
    fig, a = plt.subplots(1, 1, figsize=(3.4, 2.6))
    # spins: hypergraph k = 3, gates starting closed, standard number of steps (ten teachers at n <= 64)
    sp = collections.defaultdict(lambda: collections.defaultdict(list))
    for f in ('kbody_fss3.csv', 'kbody_fss2.csv', 'kbody_fss2q.csv', 'kbody_big_search.csv'):
        for r in read_rows(os.path.join(DATA, f)):
            n = int(r['n'])
            if r['student'] != 'gated_long_closed_slow' or (f != 'kbody_fss3.csv' and n <= 64):
                continue
            sp[(n, int(r['m']))][int(r['N'])].append(float(r['hits']) / int(r['m']))
    pts = []
    for (n, m), cur in sorted(sp.items()):
        Ns = sorted(cur); xs = np.array(Ns) / (m * log(comb(n, 3) / m)); r = [np.mean(cur[N]) for N in Ns]
        pts.append((n, x_at(xs, r, 0.5), x_at(xs, r, 0.1), x_at(xs, r, 0.9)))
    series = [('spins, hypergraph', '0.35', '^', '-', True, pts)]
    by = osc_runs()
    st = 'gated_long_closed_slow'
    for t, d, col, ls, fill, lab in (('kuramoto', 'inf', C['search'], '-', True, 'triadic-only, uniform'),
                                     ('kuramoto', '0.5', C['search'], '--', False, 'triadic-only, ordered'),
                                     ('kuramoto_pairs', 'inf', '#6A4C93', '-', True, 'simplicial, uniform'),
                                     ('kuramoto_pairs', '0.5', '#6A4C93', '--', False, 'simplicial, ordered')):
        pts = []
        for n in sorted({q[2] for q in by if q[:2] == (t, st) and q[3] == d}):
            Ns = sorted({q[4] for q in by if q[:4] == (t, st, n, d)})
            m = n // 2
            xs = np.array(Ns) / (m * log(comb(n, 3) / m))
            r = [np.mean([float(q['hits']) for q in by[(t, st, n, d, N)]]) / m for N in Ns]
            pts.append((n, x_at(xs, r, 0.5), x_at(xs, r, 0.1), x_at(xs, r, 0.9)))
        series.append((lab, col, 's', ls, fill, pts))
    shift = {0: 1.0, 1: 0.96, 2: 1.04, 3: 0.92, 4: 1.08}
    for i, (lab, col, mk, ls, fill, pts) in enumerate(series):
        p = np.array([q for q in pts if not np.isnan(q[1])])
        lo = np.nan_to_num(p[:, 1] - p[:, 2], nan=0.0); hi = np.nan_to_num(p[:, 3] - p[:, 1], nan=0.0)
        a.errorbar(p[:, 0] * shift[i], p[:, 1], yerr=[lo, hi], fmt=mk + ls, color=col, mfc=col if fill else 'white',
                   ms=4, lw=1.1, elinewidth=0.7, capsize=1.5, label=lab)
        print('x_c', lab, [(int(q[0]), round(q[1], 1)) for q in p])
    ns = [32, 48, 64, 96, 128, 192, 256]
    log2_axis(a, ns, pad=1.2)
    a.set_ylim(1, 100); figstyle.plain_log_y(a)
    a.set_xlabel('system size $n$'); a.set_ylabel(r'threshold of the search $x_c$')
    figstyle.finish(fig, textwidth=3.4)
    fig.legend(*a.get_legend_handles_labels(), loc='upper center', bbox_to_anchor=(0.55, 0.0), ncol=2, fontsize=8,
               frameon=False, handlelength=2.4, columnspacing=1.0)
    save(fig, 'search_threshold')


def sync_figure():
    """synchronized oscillators: (a) shares of the drift variance of the simplicial teacher (triadic part, pairwise part,
    cross term) against D; (b) test FVU of the pairwise MLP at 32,000 snapshots; (c) threshold x_c of the search;
    (b, c) for both teachers at n = 32, 48, 64"""
    import json
    Ds = ['inf', '2.0', '1.0', '0.7', '0.5']
    pos = {d: i for i, d in enumerate(Ds)}
    lab = [r'$\infty$', '2', '1', '0.7', '0.5']
    fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 2.3))
    sh = json.load(open(os.path.join(DATA, 'kuramoto_drift_shares.json')))
    a = ax[0]
    for n, ls in ((32, '-'), (64, '--')):
        for j, (name, col) in enumerate((('triadic part', C['search']), ('pairwise part', C['pairwise']),
                                         ('cross term', '0.35'))):
            ys = [sh['%d_%s' % (n, 'None' if d == 'inf' else d)][j] for d in Ds]
            a.plot(range(len(Ds)), ys, '.' + ls, color=col, ms=5, lw=1.1, label=name if n == 32 else None)
    a.set_ylim(-0.05, 1.0); a.set_ylabel('share of the drift variance')
    a.legend(loc='upper right', fontsize=7)
    by = osc_runs()
    shades = {32: 0.45, 48: 0.72, 64: 1.0}
    nmk = {32: 'o', 48: 's', 64: '^'}            # size: symbol and tint
    for k, (a, what) in enumerate(((ax[1], 'fvu'), (ax[2], 'xc'))):
        for t, ls, fill in (('kuramoto', '-', True), ('kuramoto_pairs', ':', False)):
            for n in (32, 48, 64):
                st = 'pairwise_x4_long' if what == 'fvu' else 'gated_long_closed_slow'
                xs, ys = [], []
                for d in Ds:
                    Ns = sorted({q[4] for q in by if q[:4] == (t, st, n, d)})
                    if not Ns:
                        continue
                    if what == 'fvu':
                        if 32000 not in Ns:
                            continue
                        v = np.mean([float(r['test_fvu']) for r in by[(t, st, n, d, 32000)]])
                    else:
                        m = n // 2
                        xx = np.array(Ns) / (m * log(comb(n, 3) / m))
                        r = [np.mean([float(q['hits']) for q in by[(t, st, n, d, N)]]) / m for N in Ns]
                        v = x_at(xx, r, 0.5)
                        if np.isnan(v):
                            continue
                    xs.append(pos[d]); ys.append(v)
                col = C['pairwise'] if what == 'fvu' else C['search']
                rgb = tuple(1 - shades[n] * (1 - c) for c in matplotlib.colors.to_rgb(col))
                a.plot(xs, ys, nmk[n] + ls, color=rgb, mfc=rgb if fill else 'white',
                       ms=3.5, lw=1.1)
        if what == 'fvu':
            a.set_ylim(0.05, 1.5); a.set_yscale('log'); a.set_ylabel('FVU of the pairwise MLP')
        else:
            a.set_yscale('log'); a.set_ylim(1, 100); a.set_ylabel(r'threshold of the search $x_c$'); figstyle.plain_log_y(a)
    for i, a in enumerate(ax):
        a.set_xticks(range(len(Ds))); a.set_xticklabels(lab); a.minorticks_off()
        a.set_xlim(-0.4, len(Ds) - 0.6); a.set_xlabel('noise strength $D$')
        panel(a, '(%s)' % 'abc'[i])
    figstyle.finish(fig, textwidth=WIDTH, w_pad=0.8)
    h = [Line2D([], [], color='0.3', marker='o', ms=3.5, lw=1.1, label='triadic-only teacher'),
         Line2D([], [], color='0.3', marker='o', mfc='white', ms=3.5, lw=1.1, ls=':', label='simplicial teacher'),
         Line2D([], [], color='0.3', lw=1.1, label='(a) $n=32$'),
         Line2D([], [], color='0.3', lw=1.1, ls='--', label='(a) $n=64$')]
    h += [Line2D([], [], color=tuple(1 - shades[n] * (1 - c) for c in matplotlib.colors.to_rgb('0.3')), marker=nmk[n],
                 ms=3.5, lw=0, label='(b, c) $n=%d$' % n) for n in (32, 48, 64)]
    fig.legend(handles=h, loc='upper center', bbox_to_anchor=(0.5, 0.02), ncol=4, frameon=False, fontsize=8)
    save(fig, 'osc_ordered')


if __name__ == '__main__':
    main_figure()
    large_figure()
    threshold_figure()
    sync_figure()
