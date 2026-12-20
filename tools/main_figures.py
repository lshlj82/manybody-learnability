#!/usr/bin/env python3
"""Figures of the manuscript on the sample cost and on the images, drawn at their printed size from the data in
docs/data.

    PAPER_FIGS=1 python tools/main_figures.py
        # -> docs/figures/fig_cost, fig_images, fig_prereg, images_all (.pdf/.png), and images_draft

fig_cost       (a) spins, hypergraph teacher, k = 3: samples N* for test FVU < 0.1 against n, four students;
               (b) oscillators, triadic-only teacher with uniform phases, the same; (c) threshold x_c of the gated
               search, in units x = N / [m ln(E/m)], against n.
fig_images     (a) interaction order of the trained image classifiers (fractions of the logit variance);
               (b) images needed for a planted three-body target on d principal directions, with the images
               themselves as input (pixels) and with the d projections rescaled to equal variance (whitened).
fig_prereg     CIFAR-10, 24 graphs: test error of the three-body variants minus the pairwise network.
images_all     the three panels together, at full width.
images_draft   the same three panels in the layout of an earlier draft (not used by the manuscript).
"""
import collections
import csv
import json
import os
import sys
from math import comb, log

import numpy as np
import matplotlib
matplotlib.use('Agg')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'tools'))
import figstyle                                                         # noqa: E402
figstyle.apply()
import matplotlib.pyplot as plt                                         # noqa: E402
from matplotlib.lines import Line2D                                     # noqa: E402
from matplotlib.ticker import NullFormatter                             # noqa: E402
from kbody_scaling import n_star, read_rows                             # noqa: E402
from kuramoto_analysis import crossing, dkey                            # noqa: E402
from ho_dim_white_analysis import n_star as n_star_curve                # noqa: E402
from ho_content_analysis import full_summary                            # noqa: E402

DATA = os.path.join(ROOT, 'docs/data')
WIDTH = 7.0                                    # inches: the full width of a two-column page
C = {'units': '#14213D', 'search': '#0F8A8A', 'kan': '#B03A7A', 'pairwise': '#C4572B'}
MK = {'units': 'D', 'search': 's', 'kan': 'X', 'pairwise': 'o'}
ORDER_COL = {'f1': '#9DB4D6', 'f2': '#2A63B8', 'f3': '#C4572B', 'fhigh': '#8A8F98'}


def panel_label(ax, s):
    ax.text(0.0, 1.03, s, transform=ax.transAxes, ha='left', va='bottom', fontsize=10)


def tint(c, f=0.35):
    """the paler tint of a color that marks the protocols that still train at large n: a mix with white"""
    return tuple(f + (1 - f) * v for v in matplotlib.colors.to_rgb(c))


def save(fig, name):
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(ROOT, 'docs/figures', name + '.' + ext), dpi=300, bbox_inches='tight', pad_inches=0.02)
    print('wrote docs/figures/' + name + '.pdf')


def guide(ax, x0, x1, y0, a, text, **kw):
    """a line of slope a through (x0, y0), labeled at its right end"""
    ax.plot([x0, x1], [y0, y0 * (x1 / x0) ** a], '-', color='0.6', lw=0.7, zorder=0)
    ax.text(x1, y0 * (x1 / x0) ** a, text, fontsize=7, color='0.35', **kw)


def bound(a, x, y, col, up):
    """a bound set by the range of a sweep: a short bar at the bound and an arrow, without a symbol"""
    a.plot([x], [y], marker='_', color=col, ms=6, mew=1.1)
    a.annotate('', xy=(x, y * (2.2 if up else 0.45)), xytext=(x, y), arrowprops=dict(arrowstyle='->', color=col, lw=0.9,
                                                                                     shrinkA=0, shrinkB=0))


def cost():
    fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 2.2))
    # (a) spins
    data = {}
    # the larger systems (n = 128 for the KAN, n = 192 to 512 for the units) are separate sweeps; the gated search of
    # kbody_n128.csv and the pairwise MLP of kbody_big_mlp.csv are left out: their recipes do not train at n = 128
    # (see the manuscript)
    for f, only in (('kbody_scaling.csv', None), ('kbody_baselines.csv', None), ('kbody_kan.csv', None),
                    ('kbody_gated.csv', None), ('kbody_big_units.csv', 'oracle'), ('kbody_big_units192.csv', 'oracle'), ('kbody_big_units384.csv', 'oracle'),
                    ('kbody_n128.csv', 'kan_x4_long'),
                    ('kbody_big_kan.csv', 'kan_x4_long'), ('kbody_big_kan2.csv', 'kan_x4_long'), ('kbody_big_kan3.csv', 'kan_x4_long')):
        for r in read_rows(os.path.join(DATA, f)):
            if only and r['student'] != only:
                continue
            if r['teacher'] == 'hypergraph' and int(r.get('k') or 3) == 3:
                data.setdefault((r['student'], int(r['n'])), {}).setdefault(int(r['N']), []).append(float(r['test_fvu']))
    a = ax[0]
    names = {'units': 'oracle', 'search': 'gated_long', 'kan': 'kan_x4_long', 'pairwise': 'pairwise_x4_long'}
    labels = {'units': 'units on the true groups', 'search': 'gated search', 'kan': 'KAN', 'pairwise': 'pairwise MLP'}
    ns = sorted({n for _, n in data})
    for s, st in names.items():
        xs, ys, cx, cy = [], [], [], []
        for n in ns:
            if (st, n) not in data:
                continue
            Ns = sorted(data[(st, n)])
            v = n_star(Ns, [np.mean(data[(st, n)][N]) for N in Ns], 0.1)
            (xs if v else cx).append(n); (ys if v else cy).append(abs(v) if v else max(Ns))
        a.plot(xs, ys, MK[s] + '-', color=C[s], ms=4, lw=1.1)
        for x0, y0 in zip(cx, cy):
            bound(a, x0, y0, C[s], True)
    # the search with the recipe that also trains at n = 128 (gates start closed, slow candidate weights; sweep fss2):
    # the same symbol in a paler tint, since filling and line style mean the state of the oscillators in (b) and (c)
    # at n = 192, 256, and 320 with four times the training steps (sweeps big_search4 and big_search320), which the fitting of the kept units
    # needs there; at n = 128 two and four times the steps leave the threshold where it is (sweep budget128)
    slow = {}
    for f, st in (('kbody_fss2.csv', 'gated_long_closed_slow'), ('kbody_big_search4.csv', 'gated_long_closed_slow_x4'),
                  ('kbody_big_search320.csv', 'gated_long_closed_slow_x4'),
                  ('kbody_big_search320_r.csv', 'gated_long_closed_slow_x4'),    # n = 320: two more teacher realizations
                  ('kbody_big_search4_r.csv', 'gated_long_closed_slow_x4')):     # n = 192, 256: the same
        for r in read_rows(os.path.join(DATA, f)):
            if r['teacher'].split('#')[0] == 'hypergraph' and r['student'] == st:
                slow.setdefault(int(r['n']), {}).setdefault(int(r['N']), []).append(float(r['test_fvu']))
    xs = sorted(slow)
    ys = [n_star(sorted(slow[n]), [np.mean(slow[n][N]) for N in sorted(slow[n])], 0.1) for n in xs]
    pale = tint(C['search'])
    a.plot(xs, ys, MK['search'] + '-', color=pale, ms=4, lw=1.1, zorder=1.5)
    print('search, slow recipe:', dict(zip(xs, [round(y) for y in ys])))
    # the pairwise MLP trained online (tools/online_xorsat.py: a fresh batch at every step, two hidden layers of 4 n
    # units, best learning rate of each size, geometric mean over three teacher realizations): the protocol that trains
    # at n >= 128; its threshold is another criterion (the overlap with the target stays above 0.7)
    onl = collections.defaultdict(list)
    for r in csv.DictReader(open(os.path.join(DATA, 'online_xorsat.csv'))):
        if int(r['wn']) == 4:
            onl[(int(r['n']), float(r['lr']))].append(float(r['N3']) if r['N3'] else None)
    best = {}
    for (n, lr), v in onl.items():
        if all(v):
            gm = float(np.exp(np.mean(np.log(v))))
            best[n] = min(best.get(n, gm), gm)
    xo = sorted(best)
    palep = tint(C['pairwise'])
    a.plot(xo, [best[n] for n in xo], MK['pairwise'] + '-', color=palep, ms=4, lw=1.1, zorder=1.5)
    print('pairwise MLP, online:', {n: round(best[n]) for n in xo})
    guide(a, 90, 360, 620, 1, r'$\propto n$', ha='left', va='center')
    guide(a, 20, 56, 1.2e6, 2, r' $\propto n^{2}$', ha='left', va='center')       # upper left of the data
    a.set_xscale('log', base=2); a.set_yscale('log')
    figstyle.pow2_axis(a)
    a.set_xlim(ns[0] / 1.9, ns[-1] * 1.3); a.set_ylim(top=1.5e8)
    a.set_xlabel('spins $n$'); a.set_ylabel(r'samples needed $N^{\ast}$')
    panel_label(a, '(a)')

    # (b), (c) oscillators
    by = collections.defaultdict(list)
    for r in csv.DictReader(open(os.path.join(DATA, 'kuramoto.csv'))):
        if int(r.get('chains') or 64) == 64 and float(r.get('gamma') or 0) == 0:
            by[(r['teacher'].split('#')[0], r['student'], int(r['n']), dkey(r['D']), int(r['N']))].append(r)

    def mean(key, field='test_fvu'):
        return np.mean([float(r[field]) for r in by[key]])

    def Ns_of(*k):
        return sorted({q[4] for q in by if q[:4] == k})

    a = ax[1]
    onames = {'units': 'oracle', 'search': 'gated_long_closed_slow', 'pairwise': 'pairwise_x4_long'}
    ons = sorted({k[2] for k in by})
    drawn = set()
    for s, st in onames.items():
        # uniform phases only; the ordered state is in cost_all, search_threshold, osc_ordered
        for d, ms, lw, z in (('inf', 4, 1.1, 2),):
            pts = []
            for n in ons:
                Ns = Ns_of('kuramoto', st, n, d)
                if Ns:
                    pts.append((n,) + crossing(Ns, [mean(('kuramoto', st, n, d, N)) for N in Ns], 0.1))
            ok = [(p[0], p[1]) for p in pts if p[2] == '']
            # the oscillator search is the protocol with gates starting closed, drawn pale as in (a)
            cs = tint(C[s]) if s == 'search' else C[s]
            if ok:
                a.plot(*zip(*ok), MK[s] + '-', color=cs, ms=ms, lw=lw, zorder=z)
            for n, y, fl in pts:
                if fl and (s, n, round(y)) not in drawn:      # '>': not reached within the sweep; '<=': reached at its smallest N
                    drawn.add((s, n, round(y)))               # the same bound for both states is drawn once
                    bound(a, n, y, cs, fl == '>')
    a.set_xscale('log', base=2); a.set_yscale('log')
    # a tick at every size, labels at the powers of two (those of 192 and 256 would touch)
    figstyle.pow2_axis(a)
    a.set_xlim(ons[0] / 1.2, ons[-1] * 1.2)
    a.set_ylim(top=a.get_ylim()[1] * 2.2)
    a.set_xlabel('oscillators $n$'); a.set_ylabel(r'snapshots needed $N^{\ast}$')
    panel_label(a, '(b)')

    # (c) threshold of the search: x at which half of the true triangles are kept; bars: recall 0.1 to 0.9
    a = ax[2]
    st = onames['search']

    def x_at(xs, r, level):
        """x at which the recall r first exceeds level, interpolated in log x; nan if never"""
        for i in range(1, len(xs)):
            if r[i - 1] < level <= r[i]:
                t = (level - r[i - 1]) / (r[i] - r[i - 1])
                return float(np.exp(np.log(xs[i - 1]) + t * (np.log(xs[i]) - np.log(xs[i - 1]))))
        return np.nan
    ons = sorted({k[2] for k in by if k[1] == st})          # the sizes the search was run at
    # spins: hypergraph teacher, k = 3, the same search (gates starting closed), as in search_threshold
    sp = collections.defaultdict(lambda: collections.defaultdict(list))
    for f in ('kbody_fss3.csv', 'kbody_fss2.csv', 'kbody_fss2q.csv', 'kbody_big_search.csv'):
        for r in read_rows(os.path.join(DATA, f)):
            n = int(r['n'])
            if r['student'] != st or (f != 'kbody_fss3.csv' and n <= 64):
                continue
            sp[(n, int(r['m']))][int(r['N'])].append(float(r['hits']) / int(r['m']))
    spins = []
    for (n, m), cur in sorted(sp.items()):
        Ns = sorted(cur); xs = np.array(Ns) / (m * log(comb(n, 3) / m)); r = [np.mean(cur[N]) for N in Ns]
        spins.append((n, x_at(xs, r, 0.5), x_at(xs, r, 0.1), x_at(xs, r, 0.9)))
        print('x_c spins', n, ' '.join('%.1f' % v for v in spins[-1][1:]))
    osc = []
    for n in ons:
        Ns = Ns_of('kuramoto', st, n, 'inf')                # uniform phases only, as in (b)
        if not Ns:
            continue
        m = n // 2
        xs = np.array(Ns) / (m * log(comb(n, 3) / m))
        r = np.array([mean(('kuramoto', st, n, 'inf', N), 'hits') / m for N in Ns])
        osc.append((n, x_at(xs, r, 0.5), x_at(xs, r, 0.1), x_at(xs, r, 0.9)))
        print('x_c oscillators', n, ' '.join('%.1f' % v for v in osc[-1][1:]))
    # both searches are the protocol with gates starting closed, drawn pale as in (a) and (b); open: spins
    pale = tint(C['search'])
    for pts, fill, lab in ((spins, False, 'spins'), (osc, True, 'oscillators')):
        col = pale
        p = np.array([q for q in pts if not np.isnan(q[1])])
        lo = np.nan_to_num(p[:, 1] - p[:, 2], nan=0.0); hi = np.nan_to_num(p[:, 3] - p[:, 1], nan=0.0)
        a.errorbar(p[:, 0], p[:, 1], yerr=[lo, hi], fmt=MK['search'] + '-', color=col, mfc=col if fill else 'white',
                   ms=4, lw=1.1, elinewidth=0.8, capsize=1.5, zorder=2)
        a.text(p[-1, 0] * 1.15, p[-1, 1], lab, color=C['search'], fontsize=8, ha='left', va='center')
    ns = sorted({q[0] for q in spins} | set(ons))
    a.set_xscale('log', base=2); a.set_yscale('log')
    figstyle.pow2_axis(a)
    a.set_xlim(ns[0] / 1.2, ns[-1] * 3.2); a.set_ylim(1, 100)
    figstyle.plain_log_y(a)
    a.set_xlabel('spins or oscillators $n$'); a.set_ylabel(r'threshold of the search $x_c$')
    panel_label(a, '(c)')
    figstyle.finish(fig, textwidth=WIDTH, w_pad=0.8)
    # one legend: color and symbol name the student; the pale tints of (a) are the protocols that still train at large n
    h = [Line2D([], [], color=C[s], marker=MK[s], ms=4, lw=1.1, label=labels[s]) for s in names]
    h += [Line2D([], [], color=tint(C['search']), marker=MK['search'],
                 ms=4, lw=1.1, label='gated search, gates starting closed'),
          Line2D([], [], color=tint(C['pairwise']), marker=MK['pairwise'],
                 ms=4, lw=1.1, label='pairwise MLP, trained online')]
    h = [h[0], h[1], h[2], h[3], h[4], h[5]]
    fig.legend(handles=h, loc='upper center', bbox_to_anchor=(0.5, 0.03), ncol=3, frameon=False, fontsize=8,
               columnspacing=1.6, handlelength=2.2, title='student (color and symbol); pale: protocols that still train at large $n$',
               title_fontsize=8)
    save(fig, 'fig_cost')


def _panel_null(a):
    """pre-registered test 1: differences to the pairwise network on the same graph, 24 graphs"""
    # (a) differences to the pairwise network on the same graph, 24 graphs
    rows = list(csv.DictReader(open(os.path.join(DATA, 'ho_deg8x24_summary.csv'))))
    rows.sort(key=lambda r: float(r['C']))
    Cs = np.array([float(r['C']) for r in rows])
    a.axhspan(-0.15, 0.15, color='0.92', lw=0)
    a.axhline(0, color='0.5', lw=0.6)
    var = (('tri#n4+g', 'triangles', '#14213D', 'o', -0.004), ('wedge#n4+g', 'wedges', '#2A63B8', 's', 0.0),
           ('rand#n4+g', 'random', '#C4572B', '^', 0.004))
    for v, lab, col, mk, dx in var:
        d = np.array([float(r[v + '_test']) - float(r['pairwise_test']) for r in rows])
        e = np.array([np.hypot(float(r[v + '_test_sem']), float(r['pairwise_test_sem'])) for r in rows])
        a.errorbar(Cs + dx, d, yerr=e, fmt=mk, color=col, ms=3, lw=0.6, capsize=0, label=lab)
    a.set_xlabel('clustering $C$ of the graph'); a.set_ylabel('test error $-$ pairwise\n(percentage points)')
    a.set_ylim(-0.8, 1.05)
    figstyle.legend(a, loc='upper center', ncol=3, columnspacing=0.5, handletextpad=0.0, borderaxespad=0.15, handlelength=1.2)


def _panel_order(a, narrow=False):
    """interaction order of the trained networks; returns the list of networks for the legend"""
    # (b) interaction order
    S = full_summary([json.loads(l) for l in open(os.path.join(DATA, 'ho_content_full.jsonl'))])
    nets = (('init', 'untrained', '//'), ('pw', 'pairwise', ''), ('tri', 'three-body', '..'))
    blks = ['patches', 'nodes L1', 'nodes L2', 'nodes L3']
    w = 0.27
    for i, (net, _, hatch) in enumerate(nets):
        for j, b in enumerate(blks):
            v, bottom = S[(net, b)], 0
            for k in ('f1', 'f2', 'f3', 'fhigh'):
                val = max(v[k][0], 0)
                a.bar(j + (i - 1) * w, val, w * 0.92, bottom=bottom, color=ORDER_COL[k], edgecolor='white', lw=0.4, hatch=hatch)
                bottom += val
    a.set_xticks(range(4)); a.set_xticklabels(['patches', 'L1', 'L2', 'L3'])
    a.tick_params(axis='x', which='both', length=0)
    a.set_xlabel('blocks: patches; nodes entering layer L' if narrow else 'input patches; nodes entering layer L')
    a.set_ylabel('fraction of logit variance')
    a.set_ylim(0, 1.0); a.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    return nets


def _panel_dim(a, narrow=False):
    """effective dimension: images needed against the number of principal components"""
    # (c) effective dimension

    def load(name, whitened):
        D = collections.defaultdict(dict)
        for r in (json.loads(l) for l in open(os.path.join(DATA, name))):
            if not whitened or r['whiten'] == r['d']:
                D[(r['d'], r['seed'])][r['N']] = r['test_fvu']
        return D
    for name, wh, ds, col, mk, lab in (('ho_dim.jsonl', False, [8, 12, 16, 24, 32], '#2A63B8', 'o', 'pixels'),
                                       ('ho_dim_white.jsonl', True, [8, 16, 32, 64], '#C4572B', 's', 'whitened')):
        D = load(name, wh)
        ns = []
        for d in ds:
            v = [n_star_curve(D[(d, s)], 0.3) for s in (1, 2) if (d, s) in D]
            ns.append(np.exp(np.nanmean(np.log(v))) if not np.all(np.isnan(v)) else np.nan)
        ns = np.array(ns); ok = ~np.isnan(ns)
        sl, b = np.polyfit(np.log(np.array(ds)[ok]), np.log(ns[ok]), 1)
        a.plot(np.array(ds)[ok], ns[ok], mk, color=col, ms=4, label='%s: $d^{\\,%.1f}$' % (lab, sl))
        xx = np.array([ds[0] * 0.85, np.array(ds)[ok][-1] * 1.18])
        a.plot(xx, np.exp(b) * xx ** sl, '-', color=col, lw=0.8)
    # the same sweeps on ImageNet at 32x32 (open symbols; the exponents are in the caption)
    for name, wh, ds, col, mk in (('in32_dim.jsonl', False, [8, 12, 16, 24, 32], '#2A63B8', 'o'),
                                  ('in32_dim_white.jsonl', True, [8, 16, 32, 64], '#C4572B', 's')):
        if not os.path.isfile(os.path.join(DATA, name)):
            continue
        D = load(name, wh)
        ns = []
        for d in ds:
            v = [n_star_curve(D[(d, s)], 0.3) for s in (1, 2) if (d, s) in D]
            ns.append(np.exp(np.nanmean(np.log(v))) if not np.all(np.isnan(v)) else np.nan)
        ns = np.array(ns); ok = ~np.isnan(ns)
        print('ImageNet 32x32', name, 'exponent %.2f' % np.polyfit(np.log(np.array(ds)[ok]), np.log(ns[ok]), 1)[0])
        a.plot(np.array(ds)[ok], ns[ok], mk, color=col, ms=4, mfc='white', mew=0.9)
    a.axhline(45000, color='0.55', ls=':', lw=0.8)
    a.set_xscale('log', base=2); a.set_yscale('log')
    a.set_xticks([8, 16, 32, 64]); a.set_xticklabels(['8', '16', '32', '64']); a.xaxis.set_minor_formatter(NullFormatter())
    a.set_xlabel('principal components $d$'); a.set_ylabel(r'images needed $N^{\ast}$')
    a.set_ylim(top=a.get_ylim()[1] * 2.5)
    if narrow:      # one column: the two labels next to their lines, in the colors of the lines
        (h1, h2), (l1, l2) = a.get_legend_handles_labels()
        a.text(0.04, 0.80, l1, transform=a.transAxes, fontsize=7, color=h1.get_color(), ha='left', va='bottom')
        a.text(0.97, 0.10, l2, transform=a.transAxes, fontsize=7, color=h2.get_color(), ha='right', va='bottom')
    else:
        figstyle.legend(a, loc='upper left', handletextpad=0.2, borderaxespad=0.2)


def images_split():
    """The image figure in two parts: fig_images, the interaction order (a) and the effective dimension (b), one
    column wide; fig_prereg, the pre-registered test alone. The three panels together are images_draft (images())."""
    COL = 3.4                                   # inches: one column of a two-column page
    fig, ax = plt.subplots(1, 2, figsize=(COL, 1.75))
    nets = _panel_order(ax[0], narrow=True); panel_label(ax[0], '(a)')
    _panel_dim(ax[1], narrow=True); panel_label(ax[1], '(b)')
    for a in ax:
        a.xaxis.label.set_size(8); a.yaxis.label.set_size(8); a.tick_params(labelsize=7)
    figstyle.finish(fig, textwidth=COL, w_pad=0.6)
    h = [plt.Rectangle((0, 0), 1, 1, color=ORDER_COL[k], label=lab)
         for k, lab in (('f1', 'order 1'), ('f2', '2'), ('f3', '3'), ('fhigh', '$>3$'))]
    h += [plt.Rectangle((0, 0), 1, 1, facecolor='white', edgecolor='k', lw=0.5, hatch=hatch * 2, label=lab) for _, lab, hatch in nets]
    fig.legend(handles=h[:4], loc='upper center', bbox_to_anchor=(0.5, 0.05), ncol=4, frameon=False, fontsize=7,
               columnspacing=1.0, handlelength=1.1, handletextpad=0.4)
    fig.legend(handles=h[4:], loc='upper center', bbox_to_anchor=(0.5, -0.03), ncol=3, frameon=False, fontsize=7,
               columnspacing=1.0, handlelength=1.1, handletextpad=0.4)
    save(fig, 'fig_images')
    fig, a = plt.subplots(figsize=(COL, 2.0))
    _panel_null(a)
    figstyle.finish(fig, textwidth=COL)
    save(fig, 'fig_prereg')


def images(full=False):
    """full=True: the two right panels only, as (a) and (b), for the full-width version (images_all), whose
    pre-registered experiment has its own figure (ho_deg8x24)"""
    if full:   # (a) interaction order, (b) effective dimension, (c) the same number of components lower in the spectrum
        fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 2.35))
        ax = [None] + list(ax)
    else:
        fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 2.35), gridspec_kw={'width_ratios': [1.15, 1, 1]})
    L = (lambda s: '(%s)' % chr(ord(s[1]) - 1)) if full else (lambda s: s)
    a = ax[0] if not full else plt.figure().add_subplot()
    _panel_null(a)
    panel_label(a, '(a)')
    if full:
        plt.close(a.figure)

    a = ax[1]
    nets = _panel_order(a)
    panel_label(a, L('(b)'))

    a = ax[2]
    _panel_dim(a)
    panel_label(a, L('(c)'))
    if full:
        # (c) eight components at a time, lower and lower in the spectrum (ho_dim_offset.jsonl; the top eight from
        # ho_dim.jsonl): the number of candidates is fixed, their variance falls
        a = ax[3]
        W = collections.defaultdict(dict)
        for r in (json.loads(l) for l in open(os.path.join(DATA, 'ho_dim.jsonl'))):
            if r['d'] == 8:
                W[(0, r['seed'])][r['N']] = r['test_fvu']
        for r in (json.loads(l) for l in open(os.path.join(DATA, 'ho_dim_offset.jsonl'))):
            W[(r['offset'], r['seed'])][r['N']] = r['test_fvu']
        offs = sorted({o for o, s in W})
        xs, ys, lost = [], [], []
        for o in offs:
            v = [n_star_curve(W[(o, s)], 0.3) for s in (1, 2) if (o, s) in W]
            if np.all(np.isnan(v)):
                lost.append(o + 1)
            else:
                xs.append(o + 1); ys.append(np.exp(np.nanmean(np.log(v))))
        a.plot(xs, ys, 'o-', color='#2A63B8', ms=4, lw=1.0)
        a.axhline(45000, color='0.55', ls=':', lw=0.8)
        for x0 in lost:
            a.annotate('', xy=(x0, 1.3e5), xytext=(x0, 5.2e4), arrowprops=dict(arrowstyle='->', color='#2A63B8', lw=0.9))
        a.set_yscale('log')
        a.set_xlim(-4, 101); a.set_xticks([0, 25, 50, 75, 100])
        a.set_ylim(1e3, 2e5)
        a.set_xlabel('first of eight components'); a.set_ylabel(r'images needed $N^{\ast}$')
        panel_label(a, '(c)')
        print('window N*:', dict(zip(xs, [round(y) for y in ys])), 'not learned:', lost)
    figstyle.finish(fig, textwidth=WIDTH, w_pad=0.8)
    h = [plt.Rectangle((0, 0), 1, 1, color=ORDER_COL[k], label=lab)
         for k, lab in (('f1', 'order 1'), ('f2', '2'), ('f3', '3'), ('fhigh', '$>3$'))]
    h += [plt.Rectangle((0, 0), 1, 1, facecolor='white', edgecolor='k', lw=0.5, hatch=hatch * 2, label=lab) for _, lab, hatch in nets]
    fig.legend(handles=h, loc='upper center', bbox_to_anchor=(0.5, 0.02), ncol=7, frameon=False, fontsize=8,
               columnspacing=0.7 if full else 1.2, handlelength=1.1 if full else 1.4, handletextpad=0.4 if full else 0.8)
    save(fig, 'images_all' if full else 'images_draft')


if __name__ == '__main__':
    cost()
    images()
    images(full=True)
    images_split()
