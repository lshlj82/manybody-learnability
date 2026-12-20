#!/usr/bin/env python3
"""Compare 3-body variants (triangles / open wedges / random triples) with pairwise relational graphs.

    python tools/ho_analysis.py --pairwise-dir checkpoint/cifar10/mlp_cifar10_ho
    python tools/ho_analysis.py --only wedge6 --pairwise-dir checkpoint/cifar10/mlp_cifar10_ho
    python tools/ho_analysis.py --pairwise-dir ~/graph2nn-apple-silicon/checkpoint/cifar10/mlp_cifar10

Reads finished runs (config.yaml + results_epoch<E>.txt) under checkpoint/cifar10/mlp_cifar10_ho/
and, for pairwise results produced elsewhere, under --pairwise-dir; --only keeps runs whose folder
contains the given text (e.g. a division name). Graphs are matched by their generator settings.

A variant is named <kind><setting>, with kind pairwise / tri / wedge / rand and setting
  @0.25     HO.DENSITY        #n4    HO.PER_NODE 4        +g   HO.GATE        +p  HO.FORM projected
  +s3       HO.SENDERS 3 (three-sender units x_j * x_k * x_l: tri = 4-cliques, wedge = open triples of neighbors)
  +L1       HO.LAYERS [1]: the term in that relational-graph layer only (default: in every layer)
  /w1522    fixed width

Prints, per graph, C, L, triangle count and the mean test error of every variant; per graph, each
variant against pairwise over training seeds (training error, width, Welch t-test); and, with
several graphs, paired comparisons across graphs (mean difference of graph means with 95% CI, paired t and
Wilcoxon tests, TOST equivalence test within +-MARGIN points), including the key structural contrasts
  tri vs wedge   clique (hyperedge) structure vs the graph's own neighborhoods
  tri vs rand    and wedge vs rand: inside vs outside the graph's neighborhoods
and how the differences vary with clustering C. Writes checkpoint/ho_summary.csv and
checkpoint/ho_analysis.pdf:
  several graphs   one row per 3-body setting: (a) test error, (b) test error minus pairwise on the same
                   graph, (c) training error, against clustering C
  one graph        per-seed test and training error of each variant, pairwise as a band
Pairwise controls (pairwise variants with a setting, e.g. pairwise/w1250 from gen_ho_configs.py --width) are
drawn as gray dashed series in every panel and compared with pairwise and with each 3-body variant.
"""

import argparse
import csv
import glob
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figstyle  # noqa: E402
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def save_fig(fig, path, dpi=130):
    """write the figure as PDF (for LaTeX documents) and as PNG next to it (for the README and quick viewing)"""
    base = os.path.splitext(path)[0]
    fig.savefig(base + '.pdf', bbox_inches='tight')
    fig.savefig(base + '.png', dpi=dpi, bbox_inches='tight')
sys.path.insert(0, ROOT)

KIND = {'triangles': 'tri', 'wedges': 'wedge', 'random': 'rand', 'search': 'search'}
ORDER = ['pairwise', 'tri', 'wedge', 'rand', 'search']
# categorical slots in fixed order (validated): blue, orange, aqua, yellow; markers as second encoding
COLORS = {'pairwise': '#2a78d6', 'rand': '#eb6834', 'tri': '#1baf7a', 'wedge': '#eda100', 'search': '#7a5cc4'}
MARKERS = {'pairwise': 'o', 'tri': '^', 'wedge': 'v', 'rand': 's', 'search': 'P'}
LABELS = {'pairwise': 'pairwise', 'tri': 'triangles', 'wedge': 'open wedges', 'rand': 'random triples',
          'search': 'gated search'}


def kind_of(v):
    return next(k for k in ORDER if v.startswith(k))


def setting_of(v):
    return v[len(kind_of(v)):]


def train_err(d, seed):
    """Final training top-1 error of one seed, from its run log (nan if unavailable)."""
    t = os.path.join(d, 'train_err_seed{}.txt'.format(seed))     # extracted from the log (docs/data/cifar_runs)
    if os.path.isfile(t):
        return float(open(t).read())
    f = os.path.join(d, 'run_seed{}.log'.format(seed))
    if not os.path.isfile(f):
        return np.nan
    errs = re.findall(r'"_type": "train_epoch".*?"top1_err": ([0-9.]+)', open(f, errors='replace').read())
    return float(errs[-1]) if errs else np.nan


def variant_name(c):
    rg, ho = c['RGRAPH'], c.get('HO', {})
    if int(ho.get('ORDER', 1)) == 1:
        v = 'pairwise'
    else:
        v = KIND[ho.get('HYPEREDGES', 'triangles')]
        if v == 'search':                               # all triples, gated (pycls/models/higher_order.py)
            return v + '/all'
        v += '#n{}'.format(ho['PER_NODE']) if ho.get('PER_NODE', 0) else '@{:.2f}'.format(float(ho.get('DENSITY', 1.0)))
        if ho.get('GATE', False):
            v += '+g'
        if ho.get('FORM', 'hadamard') == 'projected':
            v += '+p'
        if int(ho.get('SENDERS', 2)) == 3:
            v += '+s3'
        if ho.get('LAYERS'):
            v += '+L' + ''.join(str(l) for l in ho['LAYERS'])
    if not c['TRAIN'].get('AUTO_MATCH', True):
        v += '/w{}'.format(int(rg['DIM_LIST'][0]))     # fixed width, not FLOPs-matched
    return v


def collect(roots, epoch, only=None, exclude=None):
    """runs[graph][variant][seed] = (test error, training error, width)"""
    runs = {}
    for root in roots:
        for cf in glob.glob(os.path.join(os.path.expanduser(root), '**', 'config.yaml'), recursive=True):
            d = os.path.dirname(cf)
            if only and not any(o in d for o in only):
                continue
            if exclude and any(o in d for o in exclude):
                continue
            rf = os.path.join(d, 'results_epoch{}.txt'.format(epoch))
            if not os.path.isfile(rf):
                continue
            c = yaml.safe_load(open(cf))
            rg = c['RGRAPH']
            if c['RESNET']['TRANS_FUN'] != 'talklinear_transform' or c['MODEL']['TYPE'] != 'mlpnet':
                continue
            graph = (rg['MESSAGE_TYPE'], round(float(rg['SPARSITY']), 6), round(float(rg['P']), 6),
                     int(rg['SEED_GRAPH']), int(rg['GROUP_NUM']))
            per_seed = runs.setdefault(graph, {}).setdefault(variant_name(c), {})
            for row in np.loadtxt(rf, delimiter=',', ndmin=2):
                s = int(row[7])
                per_seed[s] = (row[3], train_err(d, s), int(row[6]))
    return runs


def graph_stats(g):
    import networkx as nx
    from pycls.models.relation_graph import generate_index
    from pycls.models.higher_order import triangles, undirected_edges
    mt, sp, p, seed, n = g
    if mt != 'ws':
        return np.nan, np.nan, np.nan
    ei = generate_index(mt, n=n, sparsity=sp, p=p, seed=seed)
    und = undirected_edges(ei)
    G = nx.Graph(); G.add_nodes_from(range(n)); G.add_edges_from(und)
    return nx.average_clustering(G), nx.average_shortest_path_length(G), len(triangles(und, n))


def arr(runs, g, v, i=0):
    x = np.array([t[i] for t in runs[g].get(v, {}).values()], dtype=float)
    return x[~np.isnan(x)]


def mean_sem(x):
    if not len(x):
        return np.nan, np.nan
    return x.mean(), (x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan)


def paired(name, a, b, stats, margin=0.15):
    """Paired comparison across graphs: mean difference with 95% CI, paired t and Wilcoxon tests, and the
    two one-sided tests (TOST) for equivalence within +-margin percentage points."""
    d = np.array(a) - np.array(b)
    n = len(d)
    if n < 2:
        print('  {:<30s} n={}'.format(name, n)); return
    m, s = d.mean(), d.std(ddof=1) / np.sqrt(n)
    h = stats.t.ppf(0.975, n - 1) * s
    p = stats.ttest_rel(a, b).pvalue
    w = stats.wilcoxon(a, b).pvalue if n >= 5 and np.any(d != 0) else np.nan
    p_tost = max(1 - stats.t.cdf((m + margin) / s, n - 1), stats.t.cdf((m - margin) / s, n - 1)) if s > 0 else np.nan
    print('  {:<30s} mean diff {:+.3f} pts, 95% CI [{:+.2f}, {:+.2f}], first lower in {}/{} graphs, paired t p = {:.3g}{}, '
          'equivalence within +-{} (TOST) p = {:.3g}'.format(
              name, m, m - h, m + h, int((d < 0).sum()), n, p, '' if np.isnan(w) else ', Wilcoxon p = {:.3g}'.format(w),
              margin, p_tost))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--runs-dir', default=os.path.join(ROOT, 'checkpoint/cifar10/mlp_cifar10_ho'),
                    help='finished runs (config.yaml, results_epoch<E>.txt); the published runs are in docs/data/cifar_runs')
    ap.add_argument('--pairwise-dir', default=None, help='pairwise runs produced elsewhere (default: --runs-dir only)')
    ap.add_argument('--out', default=None, help='output stem (default: checkpoint/ho_analysis, summary checkpoint/ho_summary.csv)')
    ap.add_argument('--only', nargs='+', default=None, help='keep runs whose folder contains this text')
    ap.add_argument('--exclude', nargs='+', default=None, help='drop runs whose folder contains this text')
    ap.add_argument('--epoch', type=int, default=200)
    ap.add_argument('--margin', type=float, default=0.15, help='equivalence margin (percentage points) for TOST')
    a = ap.parse_args()
    from scipy import stats
    runs = collect([a.runs_dir] + ([a.pairwise_dir] if a.pairwise_dir else []), a.epoch, a.only, a.exclude)
    variants = sorted({v for r in runs.values() for v in r}, key=lambda v: (setting_of(v), ORDER.index(kind_of(v))))
    variants = ['pairwise'] + [v for v in variants if v != 'pairwise']
    graphs = sorted([g for g in runs if any(v != 'pairwise' for v in runs[g])])
    if not graphs:
        print('no finished 3-body runs found under', a.runs_dir); return
    stat = {g: graph_stats(g) for g in graphs}
    graphs.sort(key=lambda g: stat[g][0])                      # by clustering C

    print('\nMean test error (%) per graph and variant (n = training seeds)')
    print('{:<28s} {:>5s} {:>5s} {:>4s}  '.format('graph (sparsity p seed)', 'C', 'L', 'tri') +
          ' '.join('{:>15s}'.format(v) for v in variants))
    for g in graphs:
        C, L, T = stat[g]
        cells = []
        for v in variants:
            x = arr(runs, g, v)
            cells.append('{:>9.2f} (n={})'.format(x.mean(), len(x)) if len(x) else '{:>15s}'.format('-'))
        print('{:<28s} {:5.2f} {:5.2f} {:4.0f}  '.format('{} {} {}'.format(g[1], g[2], g[3]), C, L, T) + ' '.join(cells))

    for g in graphs:
        print('\nGraph {} {} {} (C = {:.2f}): per-seed comparison'.format(g[1], g[2], g[3], stat[g][0]))
        base = arr(runs, g, 'pairwise')
        for v in variants:
            x = arr(runs, g, v)
            if not len(x):
                continue
            m, e = mean_sem(x)
            tr = arr(runs, g, v, 1)
            widths = sorted({int(w) for w in arr(runs, g, v, 2)})
            line = '  {:<16s} n={}  test {:6.2f} +- {:4.2f}  train {:6.2f}  width {}'.format(
                v, len(x), m, e, tr.mean() if len(tr) else np.nan, '/'.join(map(str, widths)))
            if v != 'pairwise' and len(x) > 1 and len(base) > 1:
                t, p = stats.ttest_ind(x, base, equal_var=False)
                line += '   vs pairwise {:+.2f} (p = {:.2g})'.format(m - base.mean(), p)
            print(line)

    rows = []
    for g in graphs:
        rows.append((g, stat[g][0], {v: arr(runs, g, v).mean() if len(arr(runs, g, v)) else np.nan for v in variants}))
    if len(graphs) > 1:
        print('\nPaired comparisons across graphs (graph means of test error; negative = first is better):')
        for s in sorted({setting_of(v) for v in variants if kind_of(v) != 'pairwise'}):
            present = [k for k in ORDER[1:] if k + s in variants]
            contrasts = [(k + s, 'pairwise') for k in present]
            contrasts += [(x + s, y + s) for x, y in (('tri', 'wedge'), ('tri', 'rand'), ('wedge', 'rand'))
                          if x in present and y in present]
            for v, w in contrasts:
                pairs = [(r[2][v], r[2][w]) for r in rows if not np.isnan(r[2][v]) and not np.isnan(r[2][w])]
                if pairs:
                    paired('{} vs {}'.format(v, w), *zip(*pairs), stats=stats, margin=a.margin)
            print('  dependence on clustering C (Spearman, graph means):')
            for v, w in contrasts:
                pts = [(r[1], r[2][v] - r[2][w]) for r in rows if not np.isnan(r[2][v]) and not np.isnan(r[2][w])]
                if len(pts) >= 4:
                    rho, p = stats.spearmanr(*zip(*pts))
                    print('    ({} - {}) vs C: rho = {:+.2f} (p = {:.3g})'.format(v, w, rho, p))

        # pairwise controls (e.g. pairwise/w1250: fixed width, no 3-body term): test and training error
        controls = [v for v in variants if kind_of(v) == 'pairwise' and v != 'pairwise']
        if controls:
            tr_rows = [(g, {v: arr(runs, g, v, 1).mean() if len(arr(runs, g, v, 1)) else np.nan for v in variants})
                       for g in graphs]
            for c in controls:
                others = ['pairwise'] + [v for v in variants if kind_of(v) != 'pairwise']
                for label, table in (('test error', [r[2] for r in rows]), ('training error', [r[1] for r in tr_rows])):
                    print('  control {} ({}):'.format(c, label))
                    for v, w in [(c, 'pairwise')] + [(v, c) for v in others[1:]]:
                        pairs = [(t[v], t[w]) for t in table if not np.isnan(t[v]) and not np.isnan(t[w])]
                        if len(pairs) > 1:
                            paired('{} vs {}'.format(v, w), *zip(*pairs), stats=stats, margin=a.margin)

    stem = a.out or os.path.join(ROOT, 'checkpoint/ho_analysis')
    summary = stem + '_summary.csv' if a.out else os.path.join(ROOT, 'checkpoint/ho_summary.csv')
    os.makedirs(os.path.dirname(stem) or '.', exist_ok=True)
    with open(summary, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['message', 'sparsity', 'p', 'graph_seed', 'nodes', 'C', 'L', 'triangles'] +
                   sum([[v + '_test', v + '_test_sem', v + '_train', v + '_n'] for v in variants], []))
        for g in graphs:
            C, L, T = stat[g]
            cells = []
            for v in variants:
                m, e = mean_sem(arr(runs, g, v))
                tr = arr(runs, g, v, 1)
                cells += ['{:.3f}'.format(m), '{:.3f}'.format(e), '{:.3f}'.format(tr.mean() if len(tr) else np.nan),
                          len(arr(runs, g, v))]
            w.writerow(list(g) + ['{:.4f}'.format(C), '{:.4f}'.format(L), T] + cells)

    import matplotlib
    matplotlib.use('Agg')
    figstyle.apply()
    import matplotlib.pyplot as plt
    out = stem + '.pdf'
    if len(graphs) == 1:
        plot_single(graphs[0], runs, variants, out, plt)
    else:
        plot_across(graphs, stat, runs, variants, out, plt)
    print('\nwrote', summary, 'and', out)


def style(ax):
    ax.grid(axis='y', color='#e5e4df', lw=.6); ax.set_axisbelow(True)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)


def describe(s):
    """setting code -> words, e.g. '#n4+g' -> '3-body inputs: 4 per node, gated, FLOPs-matched'"""
    if s.startswith('/all'):
        return 'all triples as candidates, gated search on a pairwise network of the reference width'
    parts = []
    m = re.search(r'@([0-9.]+)', s)
    if m:
        parts.append('density {}'.format(m.group(1)))
    if '+s3' in s:
        parts.append('three senders (x_j*x_k*x_l)')
    m = re.search(r'#n(\d+)', s)
    if m:
        parts.append('{} per node'.format(m.group(1)))
    if '+g' in s:
        parts.append('gated')
    if '+p' in s:
        parts.append('projected product')
    m = re.search(r'/w(\d+)', s)
    parts.append('width {} (not FLOPs-matched)'.format(m.group(1)) if m else 'FLOPs-matched')
    return ', '.join(parts)


def control_label(c):
    m = re.search(r'/w(\d+)', c)
    return 'pairwise, {} units (not FLOPs-matched)'.format(m.group(1)) if m else c


CONTROL_STYLE = dict(fmt='D--', color='0.4', ms=5, lw=1.0, capsize=2, alpha=.9)


def plot_across(graphs, stat, runs, variants, out, plt):
    """Several graphs, one row per 3-body setting: (a) test error, (b) test error minus pairwise on the same graph,
    (c) training error, against clustering C. Pairwise controls (e.g. pairwise/w1250) appear in every row."""
    settings = sorted({setting_of(v) for v in variants if kind_of(v) != 'pairwise'})
    controls = [v for v in variants if kind_of(v) == 'pairwise' and v != 'pairwise']
    fig, axes = plt.subplots(len(settings), 3, figsize=(15, 4.4 * len(settings) + 0.8), squeeze=False)
    Cs = np.array([stat[g][0] for g in graphs])
    span = Cs.max() - Cs.min() if len(Cs) > 1 else 1

    def series(ax, v, col, dx, label, **style_kw):
        pts = [(stat[g][0] + dx,) + mean_sem(arr(runs, g, v, col)) for g in graphs]
        pts = [p for p in pts if not np.isnan(p[1])]
        if pts:
            x, m, e = map(np.array, zip(*pts))
            ax.errorbar(x, m, yerr=np.nan_to_num(e), label=label, **style_kw)

    def difference(ax, v, dx, label, **style_kw):
        pts = []
        for g in graphs:
            x, b = arr(runs, g, v), arr(runs, g, 'pairwise')
            if len(x) and len(b):
                e = np.sqrt((x.var(ddof=1) / len(x) if len(x) > 1 else 0) + (b.var(ddof=1) / len(b) if len(b) > 1 else 0))
                pts.append((stat[g][0] + dx, x.mean() - b.mean(), e))
        if pts:
            x, d, e = map(np.array, zip(*pts))
            ax.errorbar(x, d, yerr=e, label=label, **style_kw)

    for r, (row, s) in enumerate(zip(axes, settings)):
        kinds = ['pairwise'] + [k for k in ORDER[1:] if k + s in variants]
        n_series = len(kinds) + len(controls)
        for j, k in enumerate(kinds):
            v = 'pairwise' if k == 'pairwise' else k + s
            dx = (j - (n_series - 1) / 2) * 0.006 * span / 0.4
            kw = dict(fmt=MARKERS[k] + '-', color=COLORS[k], ms=6, lw=1.2, capsize=2, alpha=.9)
            lab = 'pairwise (FLOPs-matched)' if k == 'pairwise' else LABELS[k]
            series(row[0], v, 0, dx, lab, **kw)
            series(row[2], v, 1, dx, lab, **kw)
            if k != 'pairwise':
                difference(row[1], v, dx, LABELS[k], **kw)
        for j, c in enumerate(controls):
            dx = (len(kinds) + j - (n_series - 1) / 2) * 0.006 * span / 0.4
            series(row[0], c, 0, dx, control_label(c), **CONTROL_STYLE)
            series(row[2], c, 1, dx, control_label(c), **CONTROL_STYLE)
            difference(row[1], c, dx, control_label(c), **CONTROL_STYLE)
        row[1].axhline(0, color=COLORS['pairwise'], lw=1.2)
        row[0].set_ylabel('top-1 test error (%)')
        row[1].set_ylabel('test error minus pairwise\n(percentage points; < 0: better)')
        row[2].set_ylabel('top-1 training error (%)')
        letters = 'abc' if len(settings) == 1 else ['{}{}'.format(r + 1, x) for x in 'abc']
        for ax, l, t in zip(row, letters, ('Test error', 'Test error relative to pairwise', 'Training error')):
            ax.set_xlabel('clustering C of the relational graph')
            figstyle.title(ax, '({}) {}'.format(l, t), loc='left')
            style(ax)
        if len(settings) > 1:
            row[0].annotate('3-body inputs: ' + describe(s), xy=(0, 1.13), xycoords='axes fraction', fontsize=10,
                            fontweight='bold')
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=len(labels), frameon=False, fontsize=8 if figstyle.PAPER else 9)   # finish() scales it
    title = 'MLP on CIFAR-10: 3-body vs pairwise relational graphs (mean $\\pm$ s.e.m. over training seeds)'
    if len(settings) == 1:
        title += '\n3-body inputs: ' + describe(settings[0])
    figstyle.suptitle(fig, title, fontsize=11)
    figstyle.finish(fig, rect=(0, 0.06 if len(settings) == 1 else 0.03, 1, 1))
    save_fig(fig, out)


def plot_single(g, runs, variants, out, plt):
    """One graph: per-seed test and training error of every variant, one column group per 3-body setting;
    pairwise (and pairwise controls) as horizontal bands."""
    groups = sorted({setting_of(v) for v in variants if kind_of(v) != 'pairwise'})
    controls = [v for v in variants if kind_of(v) == 'pairwise' and v != 'pairwise']
    kinds = [k for k in ORDER[1:] if any(k + s in variants for s in groups)]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, which in zip(axes, ['test', 'train']):
        col = 0 if which == 'test' else 1
        for v, color, ls, lab in [('pairwise', COLORS['pairwise'], '-', 'pairwise (mean $\\pm$ s.e.m.)')] + \
                [(c, '0.4', '--', control_label(c)) for c in controls]:
            x = arr(runs, g, v, col)
            if len(x):
                m, e = mean_sem(x)
                ax.axhspan(m - np.nan_to_num(e), m + np.nan_to_num(e), color=color, alpha=.12, lw=0)
                ax.axhline(m, color=color, lw=1.5, ls=ls, label=lab)
        for j, k in enumerate(kinds):
            dx = (j - (len(kinds) - 1) / 2) * 0.22
            first = True
            for i, s in enumerate(groups):
                x = arr(runs, g, k + s, col)
                if not len(x):
                    continue
                ax.scatter(np.full(len(x), i + dx), x, s=14, color=COLORS[k], alpha=.45, lw=0, marker=MARKERS[k])
                m, e = mean_sem(x)
                ax.errorbar(i + dx, m, yerr=np.nan_to_num(e), fmt=MARKERS[k], ms=7, color=COLORS[k], capsize=3, lw=1.5,
                            label=LABELS[k] if first else None)
                first = False
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([describe(s).replace(', ', '\n') for s in groups], fontsize=8)
        ax.set_ylabel('top-1 {} error (%)'.format(which))
        style(ax)
    figstyle.title(axes[0], '(a) Test error (dots: training seeds)', loc='left')
    figstyle.title(axes[1], '(b) Training error at the last epoch', loc='left')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=len(labels), frameon=False, fontsize=8 if figstyle.PAPER else 9)   # finish() scales it
    figstyle.suptitle(fig, 'MLP on CIFAR-10: 3-body vs pairwise, graph sparsity {} p {} seed {}'.format(g[1], g[2], g[3]),
                 fontsize=11)
    figstyle.finish(fig, rect=(0, 0.07, 1, 1))
    save_fig(fig, out)


if __name__ == '__main__':
    main()
