"""Tables and figure of the interaction-order diagnostic (tools/ho_content_spin.py, tools/ho_content_cifar.py).

    python tools/ho_content_analysis.py      # -> stdout tables, docs/figures/ho_content.pdf/png
"""
import csv
import json
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figstyle
figstyle.apply()
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPIN = os.path.join(ROOT, 'docs/data/ho_content_spin.csv')
CIFAR = os.path.join(ROOT, 'docs/data/ho_content_cifar.jsonl')        # pilot (cloud CPU, 30 epochs) and controls
FULL = os.path.join(ROOT, 'docs/data/ho_content_full.jsonl')          # 200 epochs, four graphs (ho_content_sweep.sh)
FULL_LABEL = {'pw': 'pairwise, trained', 'init': 'pairwise, untrained', 'tri': 'three-body, trained'}
LABEL = {'pw_g28': 'pairwise, trained', 'pw_g28_init': 'pairwise, untrained', 'tri_g28': 'three-body, trained'}
CONTROL = {'exact2': 'two-patch target', 'planted2_g28': 'MLP trained on it', 'exact3': 'three-patch target',
           'planted3_g28': 'MLP trained on it'}
COL = {'f1': '#9DB4D6', 'f2': '#2A63B8', 'f3': '#C4572B', 'fhigh': '#8A8F98'}


def load():
    spin = list(csv.DictReader(open(SPIN))) if os.path.exists(SPIN) else []
    cif = [json.loads(l) for l in open(CIFAR)] if os.path.exists(CIFAR) else []
    full = [json.loads(l) for l in open(FULL)] if os.path.exists(FULL) else []
    return spin, cif, full


def blk(r):
    return 'patches' if r['blocks'] == 'patches' else 'nodes L%d' % r['layer']


def full_summary(full):
    """mean and standard deviation over graphs of each fraction, per network type and blocks"""
    out = {}
    for r in full:
        net = r['ckpt'][:-3].split('_')[0]
        out.setdefault((net, blk(r)), []).append(r)
    return {k: {f: (np.mean([r[f] for r in v]), np.std([r[f] for r in v], ddof=1) if len(v) > 1 else 0.0)
                for f in ('f1', 'f2', 'f3', 'fhigh', 'test_err')} | {'n': len(v), 'rows': v}
            for k, v in out.items()}


def full_table(full):
    S = full_summary(full)
    print('\nCIFAR-10, 200 epochs, mean (sd) over %d graphs: fractions of the logit variance' %
          max(v['n'] for v in S.values()))
    print('%-22s %-9s %6s %6s %6s %15s %6s' % ('network', 'blocks', 'err', 'f1', 'f2', 'f3', 'f>3'))
    for net in FULL_LABEL:
        for b in ('patches', 'nodes L1', 'nodes L2', 'nodes L3'):
            v = S.get((net, b))
            if v:
                print('%-22s %-9s %6.2f %6.3f %6.3f %8.4f (%.4f) %6.3f' % (FULL_LABEL[net], b, v['test_err'][0],
                      v['f1'][0], v['f2'][0], v['f3'][0], v['f3'][1], v['fhigh'][0]))
    print('paired differences of f3 over graphs (mean +- s.e.):')
    for b in ('patches', 'nodes L1', 'nodes L2', 'nodes L3'):
        g = {net: {r['ckpt'][:-3].split('_')[1]: r['f3'] for r in S[(net, b)]['rows']} for net in FULL_LABEL}
        for a, c in (('pw', 'init'), ('tri', 'pw')):
            dd = np.array([g[a][k] - g[c][k] for k in g[a]])
            print('  %-9s %s - %s: %+.4f +- %.4f' % (b, a, c, dd.mean(), dd.std(ddof=1) / np.sqrt(len(dd))))


def tables(spin, cif):
    if spin:
        print('spin teachers (n = %s): fractions of Var f by interaction order' % '24')
        print('%-11s %-9s %6s %7s %6s %6s %6s %6s' % ('teacher', 'student', 'N', 'FVU', 'f1', 'f2', 'f3', 'f>3'))
        for r in spin:
            print('%-11s %-9s %6s %7.3f %6.2f %6.2f %6.2f %6.2f' % (r['teacher'], r['student'], r['N'],
                  float(r['test_fvu']), float(r['f1']), float(r['f2']), float(r['f3']), float(r['fhigh'])))
    if cif:
        print('\nCIFAR-10 relational MLPs: fractions of the logit variance by interaction order')
        print('%-22s %-8s %5s %6s %6s %6s %6s %6s' % ('network', 'blocks', 'err', 'f1', 'f2', 'f3', '+-', 'f>3'))
        for r in cif:
            blk = 'patch%d' % r['grid'] ** 2 if r['blocks'] == 'patches' else 'nodes L%d' % r['layer']
            print('%-22s %-8s %5.1f %6.2f %6.2f %6.3f %6.3f %6.2f' % (
                LABEL.get(r['ckpt'][:-3], CONTROL.get(r['ckpt'].replace('.pt', ''), r['ckpt'])), blk, r['test_err'] or 0, r['f1'], r['f2'], r['f3'],
                r['D3_se'] / r['V'], r['fhigh']))


def figure(spin, cif, full):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.4) if figstyle.PAPER else (14, 3.9), gridspec_kw={'width_ratios': [1, 1.2, 1.0 if figstyle.PAPER else 0.85]})
    ax = axes[0]
    for st, mk in (('pairwise', 'o'), ('oracle', 's')):
        for te, c in (('hypergraph', '#C4572B'), ('simplicial', '#2A63B8')):
            rr = [r for r in spin if r['student'] == st and r['teacher'] == te]
            if rr:
                ax.plot([float(r['test_fvu']) for r in rr], [float(r['f3']) for r in rr], mk + '-', color=c,
                        mfc='white' if st == 'pairwise' else c, label='%s, %s teacher' % (st, te))
        for te, c in (('hypergraph', '#C4572B'), ('simplicial', '#2A63B8')):
            t = [r for r in spin if r['student'] == 'target' and r['teacher'] == te]
            if t and st == 'pairwise':
                ax.axhline(float(t[0]['f3']), color=c, ls=':', lw=1)
    ax.set_xscale('log')
    ax.set_xlabel('test FVU of the student')
    ax.set_ylabel(r'$D_3/\mathrm{Var}\,f$')
    figstyle.title(ax, '(a) spin teachers, $n=24$: the probe reads the learned order')
    if figstyle.PAPER:
        ax.set_ylim(0, 1.08 if figstyle.PAPER else 1.12)
        pass   # figure legend below, see the end
    else:
        figstyle.legend(ax, fontsize=7)
    ax = axes[1]
    S = full_summary(full)
    nets = [k for k in FULL_LABEL if any(k == n for n, _ in S)]
    blks = ['patches', 'nodes L1', 'nodes L2', 'nodes L3']
    w = 0.8 / max(1, len(nets))
    for i, net in enumerate(nets):
        for j, b in enumerate(blks):
            v = S.get((net, b))
            if not v:
                continue
            x, bottom = j + (i - (len(nets) - 1) / 2) * w, 0
            for k in ('f1', 'f2', 'f3', 'fhigh'):
                val = max(v[k][0], 0)
                ax.bar(x, val, w * 0.92, bottom=bottom, color=COL[k], edgecolor='white', lw=0.5,
                       hatch=['', '//', '..'][i % 3])
                bottom += val
    for k, lab in (('f1', 'order 1'), ('f2', 'order 2'), ('f3', 'order 3'), ('fhigh', 'order > 3')):
        ax.bar([0], [0], color=COL[k], label=lab)
    for i, net in enumerate(nets):
        ax.bar([0], [0], color='white', edgecolor='k', hatch=['', '//', '..'][i % 3], label=FULL_LABEL[net])
    ax.set_xticks(range(len(blks)))
    ax.set_xticklabels(['patches', 'L1', 'L2', 'L3'] if figstyle.PAPER else blks)
    if figstyle.PAPER:
        ax.set_xlabel('image patches, node groups of layer L')
    ax.set_ylabel('fraction of logit variance')
    figstyle.title(ax, '(b) CIFAR-10, 200 epochs, mean of four graphs')
    if not figstyle.PAPER:
        figstyle.legend(ax, fontsize=7, ncol=2, loc='upper right')
    ax.set_ylim(0, 1.08 if figstyle.PAPER else 1.35)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax = axes[2]
    ctl = [k for k in CONTROL if any(r['ckpt'].replace('.pt', '') == k for r in cif)]
    top_c = 1.0
    for j, k in enumerate(ctl):
        r = [r for r in cif if r['ckpt'].replace('.pt', '') == k][-1]
        bottom = 0
        for key in ('f1', 'f2', 'f3', 'fhigh'):
            v = max(r[key], 0)
            ax.bar(j, v, 0.7, bottom=bottom, color=COL[key], edgecolor='white', lw=0.5)
            bottom += v
        top_c = max(top_c, bottom)
    ax.set_xticks(range(len(ctl)))
    if figstyle.PAPER:
        ax.set_xticklabels(['2-patch\ntarget', 'MLP', '3-patch\ntarget', 'MLP'])
        ax.set_xlabel('target / trained MLP')
    else:
        ax.set_xticklabels([CONTROL[k].replace(' trained on it', '\ntrained on it').replace(' target', '\ntarget')
                            for k in ctl], fontsize=7)
    ax.set_ylim(0, 1.03 * top_c if figstyle.PAPER else 1.35)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    figstyle.title(ax, '(c) control: planted targets on CIFAR images')
    figstyle.finish(fig)
    if figstyle.PAPER:   # one legend for (a) and (b) below the figure, as in the other figures of the paper
        h, l = axes[0].get_legend_handles_labels()
        h2, l2 = axes[1].get_legend_handles_labels()
        fig.legend(h + h2, l + l2, loc='upper center', bbox_to_anchor=(0.5, 0.0), ncol=4, frameon=False,
                   fontsize=8 * figstyle.scale(fig), columnspacing=1.2, handlelength=1.8)
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(ROOT, 'docs/figures/ho_content.' + ext), dpi=200, bbox_inches='tight')


if __name__ == '__main__':
    s, c, f = load()
    tables(s, c)
    if f:
        full_table(f)
    figure(s, c, f)
