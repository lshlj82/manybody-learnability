"""Data panels of the gated search on CIFAR-10 images (the manuscript): the six exploratory graphs,
three seeds, the search path without weight decay (sweep search6b), next to pairwise networks of the same graphs and
seeds.

    PAPER_FIGS=1 python tools/image_search_figure.py     # -> docs/figures/image_search_data.pdf/png (two panels)
    PAPER_FIGS=1 python tools/image_search_figure.py --sm     # -> image_search_sm, the same panels lettered (a-c)

Inputs: docs/data/ho_search6b_gates.csv (per epoch: open triples, expected open gates, mean and spread of the gate
log-odds, size of the output factor, per layer) and docs/data/ho_search6b_errors.csv (final test errors).
"""
import csv
import collections
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'tools'))
import figstyle                                                         # noqa: E402
figstyle.apply()
import matplotlib.pyplot as plt                                         # noqa: E402

DATA = os.path.join(ROOT, 'docs/data')
WIDTH = 7.0


def main(letters='def', name='image_search_data'):
    G = list(csv.DictReader(open(os.path.join(DATA, 'ho_search6b_gates.csv'))))
    E = list(csv.DictReader(open(os.path.join(DATA, 'ho_search6b_errors.csv'))))
    fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 2.2), gridspec_kw={'width_ratios': [1, 1, 1.2]})
    runs = collections.defaultdict(list)
    for r in G:
        runs[(r['graph'], r['seed'])].append(r)
    # (d) mean log-odds of being open, every run and layer (54 curves)
    a = ax[0]
    a.axvspan(0, 20, color='0.92', lw=0)
    for rows in runs.values():
        ep = [int(r['epoch']) for r in rows]
        for L in '123':
            a.plot(ep, [float(r['logodds' + L]) for r in rows], color='#0F8A8A', lw=0.5, alpha=0.5)
    a.axhline(-2.40, color='0.4', ls=':', lw=0.8)
    a.text(198, -2.2, 'closed below', ha='right', va='bottom', fontsize=7, color='0.35')
    a.text(10, -4.7, 'no penalty', ha='center', va='center', rotation=90, fontsize=7, color='0.35')
    a.set_xlim(0, 200); a.set_ylim(-6, 0.5)
    a.set_xlabel('epoch'); a.set_ylabel('mean log-odds of a gate')
    a.text(0.0, 1.03, '(%s)' % letters[0], transform=a.transAxes, fontsize=10)
    # (e) spread of the log-odds over the gates of a layer, and the size of the output factor g
    a = ax[1]
    sp = np.array([[max(float(r['std' + L]) for L in '123') for r in rows] for rows in runs.values()])
    gs = np.array([[np.mean([float(r['outgate' + L]) for L in '123']) for r in rows] for rows in runs.values()])
    ep = np.arange(1, sp.shape[1] + 1)
    a.axvspan(0, 20, color='0.92', lw=0)
    a.plot(ep, sp.max(0), color='#C4572B', lw=1.0, label='spread of the log-odds')
    a.plot(ep, gs.mean(0), color='#14213D', lw=1.0, ls='--', label=r'output factor $g$')
    a.set_yscale('log'); a.set_xlim(0, 200); a.set_ylim(1e-4, 1)
    a.set_xlabel('epoch'); a.set_ylabel('spread; size of $g$')
    figstyle.legend(a, loc='upper right', fontsize=7, handlelength=1.6)
    a.text(0.0, 1.03, '(%s)' % letters[1], transform=a.transAxes, fontsize=10)
    # (f) test error, search against pairwise, per graph (means and standard errors over the three seeds)
    a = ax[2]
    graphs = sorted({r['graph'] for r in E}, key=lambda g: float(g.split('_p')[1].split('_')[0]))
    for i, g in enumerate(graphs):
        for v, lab, col, mk, dx in (('pairwise', 'pairwise only', '#2A63B8', 'o', -0.12),
                                    ('search', 'pairwise + search', '#0F8A8A', 's', 0.12)):
            x = [float(r['test_err']) for r in E if r['graph'] == g and r['variant'] == v]
            a.errorbar(i + 1 + dx, np.mean(x), yerr=np.std(x, ddof=1) / np.sqrt(len(x)), fmt=mk, color=col, ms=3.5,
                       lw=0.8, capsize=0, label=lab if i == 0 else None)
    a.set_xticks(range(1, 7)); a.set_xlim(0.4, 6.6)
    a.set_xlabel('graph (by rewiring probability)'); a.set_ylabel('test error (%)')
    # the key sits above the axes, so that its symbols cannot be read as data points
    a.legend(loc='lower right', bbox_to_anchor=(1.0, 1.0), ncol=2, fontsize=7, frameon=False, borderaxespad=0.2,
             handletextpad=0.0, columnspacing=0.8, borderpad=0, handlelength=1.2)
    a.text(0.0, 1.03, '(%s)' % letters[2], transform=a.transAxes, fontsize=10)
    figstyle.finish(fig, textwidth=WIDTH, w_pad=0.9)
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(ROOT, 'docs/figures/' + name + '.' + ext), dpi=300, bbox_inches='tight',
                    pad_inches=0.02)
    d = collections.defaultdict(dict)
    for r in E:
        d[(r['graph'], r['seed'])][r['variant']] = float(r['test_err'])
    diff = np.array([v['search'] - v['pairwise'] for v in d.values()])
    print('search - pairwise: %.3f +- %.3f (%d paired runs)' % (diff.mean(), diff.std(ddof=1) / np.sqrt(len(diff)), len(diff)))
    print('largest spread of the log-odds: %.4f; final mean log-odds %.2f' % (sp.max(), np.mean([float(r['logodds1']) for r in G if r['epoch'] == '200'])))


if __name__ == '__main__':
    if '--sm' in sys.argv:      # the three panels alone, lettered (a-c), as printed in the manuscript
        main('abc', 'image_search_sm')
    else:
        main()
