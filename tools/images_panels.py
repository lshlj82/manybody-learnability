#!/usr/bin/env python3
"""The three-panel image figure (images_all), drawn at its printed size (two columns, 7 in) from the data in docs/data, and
the drawing helpers shared with tools/cost_figures.py.

    PAPER_FIGS=1 python tools/images_panels.py        # -> docs/figures/images_all.pdf/png

(a) interaction order of the trained networks (fractions of the logit variance); (b) samples for a planted
three-body target among d principal components, pixels and whitened; (c) eight components at a time, lower and
lower in the spectrum.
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
WIDTH = 7.0                                    # inches: the two-column width of the paper
C = {'units': '#14213D', 'search': '#0F8A8A', 'kan': '#B03A7A', 'pairwise': '#C4572B'}
MK = {'units': 'D', 'search': 's', 'kan': 'X', 'pairwise': 'o'}
ORDER_COL = {'f1': '#9DB4D6', 'f2': '#2A63B8', 'f3': '#C4572B', 'fhigh': '#8A8F98'}


def panel(ax, s):
    ax.text(0.0, 1.03, s, transform=ax.transAxes, ha='left', va='bottom', fontsize=10)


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


def images(full=False):
    """full=True: the two right panels only, as (a) and (b), for the manuscript (images_all), whose
    pre-registered experiment has its own figure (ho_deg8x24)"""
    if full:   # (a) interaction order, (b) effective dimension, (c) the same number of components lower in the spectrum
        fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 2.35))
        ax = [None] + list(ax)
    else:
        fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 2.35), gridspec_kw={'width_ratios': [1.15, 1, 1]})
    L = (lambda s: '(%s)' % chr(ord(s[1]) - 1)) if full else (lambda s: s)
    # (a) differences to the pairwise network on the same graph, 24 graphs
    a = ax[0] if not full else plt.figure().add_subplot()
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
    panel(a, '(a)')
    if full:
        plt.close(a.figure)

    # (b) interaction order
    a = ax[1]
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
    a.set_xlabel('input patches; node groups of layer L'); a.set_ylabel('fraction of logit variance')
    a.set_ylim(0, 1.0); a.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    panel(a, L('(b)'))

    # (c) effective dimension
    a = ax[2]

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
    figstyle.legend(a, loc='upper left', handletextpad=0.2, borderaxespad=0.2)
    panel(a, L('(c)'))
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
        a.set_xlim(-4, 97); a.set_xticks([1, 25, 49, 73, 97])
        a.set_ylim(1e3, 2e5)
        a.set_xlabel('first of eight components'); a.set_ylabel(r'images needed $N^{\ast}$')
        panel(a, '(c)')
        print('window N*:', dict(zip(xs, [round(y) for y in ys])), 'not learned:', lost)
    figstyle.finish(fig, textwidth=WIDTH, w_pad=0.8)
    h = [plt.Rectangle((0, 0), 1, 1, color=ORDER_COL[k], label=lab)
         for k, lab in (('f1', 'order 1'), ('f2', '2'), ('f3', '3'), ('fhigh', '$>3$'))]
    h += [plt.Rectangle((0, 0), 1, 1, facecolor='white', edgecolor='k', lw=0.5, hatch=hatch * 2, label=lab) for _, lab, hatch in nets]
    fig.legend(handles=h, loc='upper center', bbox_to_anchor=(0.5, 0.02), ncol=7, frameon=False, fontsize=8,
               columnspacing=0.7 if full else 1.2, handlelength=1.1 if full else 1.4, handletextpad=0.4 if full else 0.8)
    save(fig, 'images_all' if full else 'images_full')


if __name__ == '__main__':
    images(full=True)
