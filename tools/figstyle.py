"""Shared figure style for the guide and the paper.

    import figstyle; figstyle.apply()          # fonts, legend size, mathtext (Greek letters as $\tau$)
    figstyle.title(ax, '(a) descriptive text')  # guide: the title; paper: only the '(a)' label inside the axes

With the environment variable PAPER_FIGS=1 the descriptive panel titles are dropped (physics style: the caption
carries them) and only the panel letter is placed above the top-left corner of the axes; legends are one size larger.
"""
import os
import re

import matplotlib

PAPER = os.environ.get('PAPER_FIGS', '') not in ('', '0')


def apply():
    """paper style: Times (STIX, matching the txfonts of the manuscript) for text and math, 11 pt panel letters,
    9 pt labels, 8 pt ticks and legends; guide style: the matplotlib defaults with the same sizes"""
    rc = {'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8,
          'axes.titlesize': 10, 'legend.frameon': False, 'font.size': 9}
    if PAPER:
        rc.update({'font.family': 'serif', 'font.serif': ['STIXGeneral', 'Times New Roman', 'Times', 'DejaVu Serif'],
                   'mathtext.fontset': 'stix', 'axes.formatter.use_mathtext': True, 'axes.unicode_minus': False,
                   # physics style: ticks inside on all four sides, with minor ticks
                   'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True,
                   'xtick.minor.visible': True, 'ytick.minor.visible': True})
    else:
        rc.update({'mathtext.fontset': 'dejavusans'})
    matplotlib.rcParams.update(rc)


def title(ax, text, fontsize=10, loc=None, **kw):
    """set the panel title; in paper style only the leading '(x)' label, inside the axes"""
    m = re.match(r'\s*(\([a-z]\))\s*(.*)', text, re.S)
    if PAPER:
        if m:
            ax.text(0.0, 1.02, m.group(1), transform=ax.transAxes, ha='left', va='bottom', fontsize=11)
        return
    ax.set_title(text, fontsize=fontsize, **({'loc': loc} if loc else {}), **kw)


def suptitle(fig, text, **kw):
    if not PAPER:
        fig.suptitle(text, **kw)


TEXTWIDTH_IN = 6.3  # \linewidth of the documents (A4, margin=2.5cm)


def _mathify(t):
    """'<', '>' and '|' are set in math (as in the manuscript; cmr10 would print them as inverted punctuation)"""
    s = t.get_text()
    if any(c in s for c in '<>|') and '$' not in s:
        t.set_text(re.sub(r'([<>|])', r'$\1$', s))


def _narrow_log_axis(axis, lo, hi):
    """a log axis spanning less than 1.5 decades gets major ticks at 1, 2, 5 per decade with plain labels, one spanning
    1.5-2 decades labels at the powers of ten only, and one spanning more than 2.5 decades fewer minor ticks"""
    import numpy as np
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    from matplotlib.ticker import NullLocator
    if lo <= 0 or hi <= 0 or not isinstance(axis.get_major_locator(), LogLocator):
        return  # explicit ticks set by the script are kept
    if getattr(axis.get_major_locator(), '_base', 10.0) != 10.0:  # base 2: powers only
        axis.set_minor_locator(NullLocator())
        return
    if np.log10(hi / lo) >= 2.5:  # many decades: minor ticks only at 2 and 5, so that the frame is not a dotted line
        axis.set_minor_locator(LogLocator(base=10.0, subs=(2.0, 5.0), numticks=100))
        return
    if np.log10(hi / lo) >= 2.0:
        return
    if np.log10(hi / lo) >= 1.5:  # 1.5-2 decades: labels at the powers of ten only, as on wider axes
        axis.set_major_locator(LogLocator(base=10.0))
        axis.set_minor_formatter(NullFormatter())
        return
    axis.set_major_locator(LogLocator(base=10.0, subs=(1.0, 2.0, 5.0)))   # under 1.5 decades: 1, 2, 5 per decade
    axis.set_major_formatter(FuncFormatter(lambda v, _: '${:g}$'.format(v)))
    axis.set_minor_formatter(NullFormatter())


def scale(fig, textwidth=TEXTWIDTH_IN):
    """the factor by which text must be enlarged for the figure to print at the sizes of apply()"""
    return max(1.0, fig.get_figwidth() / textwidth) if PAPER else 1.0


def finish(fig, textwidth=TEXTWIDTH_IN, **tight_kw):
    """call in place of fig.tight_layout() before saving: in paper style every piece of text (labels, ticks, legends,
    panel letters, annotations) is scaled by the factor by which the figure will be shrunk to the text width, so that
    the printed size equals the point sizes of apply(): 11 pt panel letters (the size of the running text), 9 pt
    labels, 8 pt ticks and legends"""
    if PAPER:
        f = fig.get_figwidth() / textwidth
        from matplotlib.ticker import FixedLocator, NullLocator
        for ax in fig.axes:
            for axis, scale in ((ax.xaxis, ax.get_xscale()), (ax.yaxis, ax.get_yscale())):
                lim = ax.get_xlim() if axis is ax.xaxis else ax.get_ylim()
                if scale == 'log':
                    _narrow_log_axis(axis, *lim)
                elif isinstance(axis.get_major_locator(), FixedLocator):
                    axis.set_minor_locator(NullLocator())  # hand-placed ticks: no automatic minor ticks between them
            # no ticks on a side whose spine the script hid
            ax.tick_params(top=ax.spines['top'].get_visible(), right=ax.spines['right'].get_visible(), which='both')
        for t in fig.findobj(matplotlib.text.Text):
            _mathify(t)
        if f > 1.0:
            for t in fig.findobj(matplotlib.text.Text):
                t.set_fontsize(t.get_fontsize() * f)
            for ax in fig.axes:
                ax.tick_params(which='major', length=3.5 * f, width=0.8 * f, pad=3.5 * f)
                ax.tick_params(which='minor', length=2.0 * f, width=0.6 * f)
                for sp in ax.spines.values():
                    sp.set_linewidth(0.8 * f)
    fig.tight_layout(**tight_kw)


def legend(ax, **kw):
    kw.setdefault('frameon', False)
    kw['fontsize'] = 8 if PAPER else max(kw.get('fontsize', 8), 7)
    return ax.legend(**kw)


def seq(t):
    """sequential color for t in [0, 1]: viridis without its light yellow end, which is unreadable on white"""
    import matplotlib.pyplot as plt
    return plt.get_cmap('viridis')(0.78 * min(max(float(t), 0.0), 1.0))


def num(x):
    """integer with thin-space thousands separators for math text: 41\\,664 (as in the paper's text)"""
    return '{:,}'.format(int(x)).replace(',', r'\,')


def below_labels(fig, pad=0.01):
    """y (figure coordinates) just below the lowest axis label or tick label of the figure: the anchor for a legend
    placed under the panels with loc='upper center', so that it cannot overlap the axis labels"""
    fig.canvas.draw()
    inv = fig.transFigure.inverted()
    ys = [inv.transform((0, t.get_window_extent().y0))[1] for ax in fig.axes
          for t in [ax.xaxis.label] + ax.get_xticklabels() if t.get_visible() and t.get_text()]
    return (min(ys) if ys else 0.0) - pad


class _Pow2Locator(matplotlib.ticker.Locator):
    """every power of two inside the view, so that the ticks mark numbers, not the simulated sizes"""

    def __call__(self):
        import math
        lo, hi = sorted(self.axis.get_view_interval())
        return [2.0 ** k for k in range(math.ceil(math.log2(lo) - 1e-9), math.floor(math.log2(hi) + 1e-9) + 1)]


def pow2_axis(ax):
    """ticks of a log-2 x axis at every power of two in view, labelled as integers, no minor ticks"""
    ax.xaxis.set_major_locator(_Pow2Locator())
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: '%d' % v))
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())


def plain_log_y(ax):
    """labels 1, 10, 100 instead of powers of ten, for a log axis of small numbers"""
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: '%g' % v))


# one color per system size, ordered and far enough apart to tell five sizes in one panel (samples of viridis)
SIZE_COLORS = {16: '#b0dd2f', 32: '#5ec962', 48: '#1f9f88', 64: '#2a788e', 96: '#3c4f8a', 128: '#481769'}
