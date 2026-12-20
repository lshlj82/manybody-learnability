"""Whitened effective-dimension test (tools/ho_dim_white_sweep.sh): d equal-variance candidate directions.

    python tools/ho_dim_white_analysis.py      # -> table on stdout, docs/figures/ho_dim_white.pdf/png
"""
import collections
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
import matplotlib.ticker

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def n_star(curve, thr):
    Ns = sorted(curve)
    f = [curve[N] for N in Ns]
    if f[0] <= thr:
        return np.nan
    for i in range(len(Ns) - 1):
        if f[i] > thr >= f[i + 1]:
            a = np.log(f[i] / thr) / np.log(f[i] / f[i + 1])
            return Ns[i] * (Ns[i + 1] / Ns[i]) ** a
    return np.nan


def main():
    rows = [json.loads(l) for l in open(os.path.join(ROOT, 'docs/data/ho_dim_white.jsonl'))]
    D = collections.defaultdict(dict)
    for r in rows:
        if r['whiten'] == r['d']:
            D[(r['d'], r['seed'])][r['N']] = r['test_fvu']
    ds = sorted({d for d, s in D})
    seeds = sorted({s for d, s in D})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    cmap = plt.get_cmap('viridis')
    for i, d in enumerate(ds):
        Ns = sorted(set.intersection(*[set(D[(d, s)]) for s in seeds if (d, s) in D]))
        f = [np.mean([D[(d, s)][N] for s in seeds if (d, s) in D]) for N in Ns]
        axes[0].plot(Ns, f, 'o-', color=figstyle.seq(i / (len(ds) - 1)), label=r'$d = %d$' % d, ms=4)
    axes[0].set_xscale('log')
    axes[0].set_yscale('log')
    axes[0].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axes[0].set_xlabel('training images $N$')
    axes[0].set_ylabel('test FVU')
    figstyle.title(axes[0], '(a) $d$ whitened components: three-body target among them')
    figstyle.legend(axes[0], fontsize=7, ncol=2)
    print('N* (geometric mean over seeds) and exponent a in N* ~ d^a:')
    for thr, mk in ((0.2, 'o'), (0.3, 's'), (0.5, '^')):
        ns = []
        for d in ds:
            v = [n_star(D[(d, s)], thr) for s in seeds if (d, s) in D]
            ns.append(np.exp(np.nanmean(np.log(v))) if not np.all(np.isnan(v)) else np.nan)
        ns = np.array(ns)
        ok = ~np.isnan(ns)
        a, b = np.polyfit(np.log(np.array(ds)[ok]), np.log(ns[ok]), 1)
        print('  FVU %.1f: %s   a = %.2f (d = %s)' % (thr, ' '.join('%d:%s' % (d, '%.0f' % n if n == n else '-')
                                                                    for d, n in zip(ds, ns)), a,
                                                       ','.join(str(d) for d in np.array(ds)[ok])))
        axes[1].plot(np.array(ds)[ok], ns[ok], mk, color='#2A63B8', label='FVU %.1f: $N^*\\propto d^{%.2f}$' % (thr, a))
        xx = np.array([6, 80])
        axes[1].plot(xx, np.exp(b) * xx ** a, '-', color='#2A63B8', lw=0.7)
    xx = np.array([8, 64])
    axes[1].plot(xx, 1347 * (xx / 8) ** 2, '--', color='#C4572B', lw=1, label=None if figstyle.PAPER else '$d^{\\,k-1}=d^2$')
    axes[1].axhline(45000, color='#8A8F98', ls=':', lw=1)
    if not figstyle.PAPER:
        axes[1].text(7, 50000, 'largest $N$ (d = 128, 256 not learned)', fontsize=7, color='#4A5568')
    axes[1].set_xscale('log')
    axes[1].set_yscale('log')
    axes[1].set_xticks([8, 16, 32, 64])
    axes[1].set_xticklabels(['8', '16', '32', '64'])
    axes[1].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axes[1].set_xlabel('$d$ (equal-variance candidate directions)')
    axes[1].set_ylabel('$N^*$')
    figstyle.title(axes[1], '(b) samples needed against $d$')
    if figstyle.PAPER:
        axes[1].set_ylim(top=axes[1].get_ylim()[1] * 3.0)  # room for the legend above the fit lines
    figstyle.legend(axes[1], fontsize=7, loc='lower right' if not figstyle.PAPER else 'upper left')
    figstyle.finish(fig)
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(ROOT, 'docs/figures/ho_dim_white.' + ext), dpi=200, bbox_inches='tight')


if __name__ == '__main__':
    main()
