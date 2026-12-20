#!/usr/bin/env python3
"""Schematic of the two kinds of learning problem in this repository: image classification (CIFAR-10) and the spin
models of Lines A and B, drawn side by side with TikZ.

    python tools/kbody_illustration.py            # -> docs/figures/kbody_illustration.{tex,pdf,png}

(a) An image: a grid of pixel values, mapped by the network to one of ten classes. Which groups of pixels (or hidden
    units) have to be combined is unknown, so the structure a network gives its higher-order terms cannot be checked
    against the truth.
(b) Hypergraph teacher: n = 16 Ising spins, one configuration of which is shown, and m = 8 hidden triples (factor
    squares with the coupling sign, linked to their spins). The target is the energy of the configuration. The
    triples, signs and energies come from kbody.teacher.Teacher, so this is a real teacher.
(c) Simplicial teacher: the same triples, plus pairwise couplings on every pair inside them (thick lines), so the
    groups also appear as triangles of a pairwise graph.

The script writes a standalone TikZ file and compiles it with pdflatex (Latin Modern, as the guide); the PNG copy
for the README needs pdftoppm (poppler).
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from kbody.teacher import Teacher                       # noqa: E402

PREAMBLE = r"""\documentclass[border=4pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{amsmath,amssymb,bm}
\usepackage{txfonts}
\usepackage{tikz}
\usetikzlibrary{arrows.meta}
\definecolor{up}{HTML}{C4372B}\definecolor{down}{HTML}{2A63B8}
\definecolor{plus}{HTML}{E08A00}\definecolor{minus}{HTML}{1F9E74}\definecolor{tri}{HTML}{D9472B}
\tikzset{
  spin/.style={circle,draw,line width=0.9pt,fill=white,minimum size=5.2mm,inner sep=0pt},
  factor/.style={rectangle,minimum size=3.4mm,inner sep=0pt,text=white,font=\scriptsize\bfseries},
  leg/.style={line width=0.6pt},
  pair/.style={line width=3pt,opacity=0.33,line cap=round},
  flow/.style={-{Stealth[length=2.6mm]},line width=0.9pt,black!70},
  title/.style={anchor=south west,font=\TITLEFONT,inner sep=0pt},
  note/.style={anchor=north west,font=\footnotesize,align=left,text width=5.9cm,inner sep=0pt},
  under/.style={anchor=north west,font=\footnotesize,align=left,inner sep=0pt},
}
\begin{document}
\begin{tikzpicture}
"""


def image():
    """a 16 x 16 pixel picture of a sailing boat (a stand-in for a CIFAR-10 'ship')"""
    H = W = 16
    img = np.zeros((H, W, 3))
    for r in range(H):
        t = r / (H - 1)
        img[r] = (0.55 + 0.35 * t, 0.75 + 0.2 * t, 0.98)              # sky, lighter toward the horizon
    img[11:] = (0.13, 0.33, 0.58)                                     # sea
    img[13, ::3] = img[15, 1::4] = (0.3, 0.5, 0.75)                  # waves
    yy, xx = np.mgrid[0:H, 0:W]
    img[(yy - 3) ** 2 + (xx - 12.5) ** 2 < 4] = (0.99, 0.85, 0.3)     # sun
    for r in range(3, 10):                                            # sail
        img[r, 7:7 + (r - 2)] = (0.97, 0.97, 0.95)
    img[2:11, 6] = (0.35, 0.25, 0.15)                                 # mast
    img[10, 3:12] = img[11, 4:11] = (0.55, 0.3, 0.15)                 # hull
    return img


def tikz_image(x0, y0, size):
    img = image()
    H, W, _ = img.shape
    d = size / W
    out = []
    for r in range(H):
        for c in range(W):
            R, G, B = img[r, c]
            out.append(r'\fill[fill={{rgb,1:red,{:.3f};green,{:.3f};blue,{:.3f}}}] ({:.3f},{:.3f}) rectangle +({:.3f},{:.3f});'
                       .format(R, G, B, x0 + c * d, y0 + size - (r + 1) * d, d + 0.002, d + 0.002))
    out.append(r'\draw[black!40,line width=0.4pt] ({},{}) rectangle +({},{});'.format(x0, y0, size, size))
    return out


def _layers(x, y, cols, w, h):
    xs = np.linspace(x - w / 2, x + w / 2, len(cols))
    return [[(xx, y + ((c - 1) / 2 - i) * h / max(c - 1, 1)) for i in range(c)] for xx, c in zip(xs, cols)]


def _edges(out, pts, shade='black!22'):
    for a, b in zip(pts[:-1], pts[1:]):
        for p in a:
            for q in b:
                out.append(r'\draw[{},line width=0.4pt] ({:.3f},{:.3f}) -- ({:.3f},{:.3f});'.format(shade, *p, *q))


def _nodes(out, pts):
    for col in pts:
        for p in col:
            out.append(r'\fill[black!65] ({:.3f},{:.3f}) circle (0.075);'.format(*p))


def _shade(out, color, senders, receiver, opacity=0.4):
    """a higher-order interaction: the region spanned by the senders and the receiver, filled, with the messages
    from each sender to the receiver drawn on top"""
    P = list(senders) + [receiver]
    c = np.mean(P, 0)
    P.sort(key=lambda p: np.arctan2(p[1] - c[1], p[0] - c[0]))
    out.append(r'\fill[{},opacity={}] {} -- cycle;'.format(
        color, opacity, ' -- '.join('({:.3f},{:.3f})'.format(*p) for p in P)))
    for p in senders:
        out.append(r'\draw[{},line width=0.9pt] ({:.3f},{:.3f}) -- ({:.3f},{:.3f});'.format(color, *p, *receiver))


def tikz_network(x, y, kind='plain', k=3):
    """network glyph centered at (x, y).
    'graph': layers with a three-body term spanning two consecutive layers, T_ijk (x_j * x_k) -> node i (the CIFAR
             networks: two senders j, k and the receiver i);
    'spin':  an MLP plus three-spin units u_g(s_a, s_b, s_c) feeding the output (the spin-model students: three
             senders and the output as receiver)"""
    out = []
    if kind == 'spin':
        h = 2.0
        pts = _layers(x, y, [6, 3, 3, 1], 2.3, h)
        # MLP (two hidden layers): three hidden units in the middle of the hidden column; two three-spin units above and below them,
        # each a square reading three inputs (colored edges) and feeding the output with one weight
        for L in (1, 2):
            pts[L] = [(p[0], y + (1 - i) * 0.4) for i, p in enumerate(pts[L])]
        _edges(out, pts)
        o = pts[3][0]
        xh = pts[1][0][0]
        groups = ((0, 1, 2), (3, 4, 5)) if k == 3 else ((0, 1, 2, 3), (2, 3, 4, 5))
        for color, idx, yy in (('plus', groups[0], y + h / 2 + 0.05), ('minus', groups[1], y - h / 2 - 0.05)):
            u = (xh, yy)
            for i in idx:
                out.append(r'\draw[{},line width=0.9pt] ({:.3f},{:.3f}) -- ({:.3f},{:.3f});'.format(color, *pts[0][i], *u))
            out.append(r'\draw[{},line width=0.9pt] ({:.3f},{:.3f}) -- ({:.3f},{:.3f});'.format(color, *u, *o))
            out.append(r'\fill[{}] ({:.3f},{:.3f}) rectangle ({:.3f},{:.3f});'.format(color, u[0] - 0.11, u[1] - 0.11,
                                                                                     u[0] + 0.11, u[1] + 0.11))
            out.append(r'\node[font=\scriptsize,{}] at ({:.3f},{:.3f}) {{$u_g$}};'.format(
                color, u[0] + 0.28, u[1] + (0.14 if color == 'plus' else -0.14)))
        _nodes(out, pts)
        label = (r'MLP + three-spin units\\$u_g(\sigma_a,\sigma_b,\sigma_c)\to\hat E$' if k == 3 else
                 r'MLP + four-spin units\\$u_p(\sigma_a,\sigma_b,\sigma_c,\sigma_d)\to\hat E$')
        drop = h / 2 + 0.55
    else:
        h = 1.8
        pts = _layers(x, y, [3, 4, 4, 1], 1.6, h)
        _edges(out, pts)
        if kind == 'graph':
            _shade(out, 'tri', [pts[1][0], pts[1][3]], pts[2][1], 0.4)
        _nodes(out, pts)
        label = (r'three-body term\\$T_{ijk}\,(x_j\odot x_k)\to x_i$' if kind == 'graph'
                 else 'neural network')
        drop = h / 2 + (0.5 if kind == 'graph' else 0.35)
    out.append(r'\node[font=\footnotesize,black!60,align=center] at ({:.3f},{:.3f}) {{{}}};'.format(x, y - drop, label))
    return out


def factor_positions(teacher, pos, step, x0, y0, size):
    """centroids of the triples, pushed apart and away from the spins so that none overlap"""
    f = np.array([pos[g].mean(0) for g in teacher.groups])
    f += np.random.default_rng(0).normal(0, 0.02 * step, f.shape)
    for _ in range(400):
        for i in range(len(f)):
            d = f[i] - np.vstack([np.delete(f, i, 0), pos])
            r = np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
            near = r[:, 0] < 0.55 * step
            if near.any():
                f[i] += 0.02 * step * (d[near] / r[near]).sum(0)
        f = np.clip(f, [x0 + 0.1 * step, y0 + 0.1 * step], [x0 + size - 0.1 * step, y0 + size - 0.1 * step])
    return f


def tikz_spins(teacher, s, x0, y0, size, pairs=False):
    n = teacher.n
    L = int(round(np.sqrt(n)))
    inset = 0.3                                    # keep the spin circles inside the panel
    x0, y0, size = x0 + inset, y0 + inset, size - 2 * inset
    step = size / (L - 1)
    pos = np.array([(x0 + (a % L) * step, y0 + size - (a // L) * step) for a in range(n)])
    out = []
    if pairs:
        for (a, b), K in zip(teacher.pairs, teacher.K):
            out.append(r'\draw[pair,{}] ({:.3f},{:.3f}) -- ({:.3f},{:.3f});'.format(
                'plus' if K > 0 else 'minus', *pos[a], *pos[b]))
    f = factor_positions(teacher, pos, step, x0, y0, size)
    for (g, J), q in zip(zip(teacher.groups, teacher.J), f):
        c = 'plus' if J > 0 else 'minus'
        for a in g:
            out.append(r'\draw[leg,{}] ({:.3f},{:.3f}) -- ({:.3f},{:.3f});'.format(c, *q, *pos[a]))
    for (g, J), q in zip(zip(teacher.groups, teacher.J), f):
        c = 'plus' if J > 0 else 'minus'
        out.append(r'\node[factor,fill={}] at ({:.3f},{:.3f}) {{${}$}};'.format(c, *q, '+' if J > 0 else '-'))
    for a in range(n):
        c, arrow = ('up', r'\uparrow') if s[a] > 0 else ('down', r'\downarrow')
        out.append(r'\node[spin,draw={0},text={0}] at ({1:.3f},{2:.3f}) {{$\boldsymbol{{{3}}}$}};'.format(c, *pos[a], arrow))
    return out


def tikz_plaquettes(s, x0, y0, size):
    """the plaquette teacher on a periodic 4 x 4 square lattice: lattice bonds, the 9 plaquettes inside the drawing
    (four legs each), and stubs toward the 7 that close across the periodic boundary"""
    L = 4
    inset = 0.3
    x0, y0, size = x0 + inset, y0 + inset, size - 2 * inset
    step = size / (L - 1)
    P = lambda x, y: (x0 + x * step, y0 + size - y * step)
    out = []
    for i in range(L):          # lattice bonds, with stubs across the boundary
        out.append(r'\draw[black!25,line width=0.5pt] ({:.3f},{:.3f}) -- ({:.3f},{:.3f});'.format(*P(-0.35, i), *P(L - 0.65, i)))
        out.append(r'\draw[black!25,line width=0.5pt] ({:.3f},{:.3f}) -- ({:.3f},{:.3f});'.format(*P(i, -0.35), *P(i, L - 0.65)))
    for x in range(L - 1):
        for y in range(L - 1):
            c = P(x + 0.5, y + 0.5)
            for dx in (0, 1):
                for dy in (0, 1):
                    out.append(r'\draw[leg,minus] ({:.3f},{:.3f}) -- ({:.3f},{:.3f});'.format(*c, *P(x + dx, y + dy)))
            out.append(r'\node[factor,fill=minus] at ({:.3f},{:.3f}) {{$-$}};'.format(*c))
    for a in range(L * L):
        c, arrow = ('up', r'\uparrow') if s[a] > 0 else ('down', r'\downarrow')
        out.append(r'\node[spin,draw={0},text={0}] at ({1:.3f},{2:.3f}) {{$\boldsymbol{{{3}}}$}};'.format(c, *P(a % L, a // L), arrow))
    return out


def row(y, size, label, under, out_main, out_sub, note, kind='plain', k=3):
    """arrows, network and texts of one row whose input picture spans [y, y + size]"""
    mid = y + size / 2
    L = [r'\node[title] at (0,{:.3f}) {{{}}};'.format(y + size + 0.3, label),
         r'\node[under] at (0,{:.3f}) {{{}}};'.format(y - 0.2, under),
         r'\draw[flow] ({:.3f},{:.3f}) -- ({:.3f},{:.3f});'.format(size + 0.3, mid, size + 1.2, mid)]
    L += tikz_network(size + 2.25, mid, kind, k)
    L += [r'\draw[flow] ({:.3f},{:.3f}) -- ({:.3f},{:.3f});'.format(size + 3.3, mid, size + 4.2, mid),
          r'\node[anchor=west,inner sep=0pt] at ({:.3f},{:.3f}) {{{}}};'.format(size + 4.4, mid + 0.35, out_main),
          r'\node[anchor=west,inner sep=0pt,font=\footnotesize,black!60] at ({:.3f},{:.3f}) {{{}}};'.format(
              size + 4.4, mid - 0.25, out_sub),
          r'\node[note] at ({:.3f},{:.3f}) {{{}}};'.format(size + 4.4, mid - 0.7, note)]
    return L


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=os.path.join(ROOT, 'docs/figures/kbody_illustration'))
    ap.add_argument('--seed', type=int, default=3)
    ap.add_argument('--spins-only', action='store_true', help='drop the image panel (a); the teachers become (a), (b)')
    ap.add_argument('--plaquette', action='store_true', help='with --spins-only: add the plaquette teacher as (c)')
    a = ap.parse_args()

    n, k, m = 16, 3, 8
    hyp = Teacher(n=n, k=k, m=m, kind='hypergraph', seed=a.seed)
    sim = Teacher(n=n, k=k, m=m, kind='simplicial', seed=a.seed)
    s = np.random.default_rng(a.seed).choice([-1.0, 1.0], n)
    E_h, E_s = hyp.energy(s[None])[0], sim.energy(s[None])[0]

    size = 3.4
    ys = [10.8, 5.4, 0.0, -5.4]
    lab = ['(a)', '(b)', '(c)', ''] if not a.spins_only else ['', '(a)', '(b)', '(c)']
    # the paper figure (--spins-only) carries only the panel letters, in the font of the text; the guide's has titles
    paper = a.spins_only
    L = []
    if not a.spins_only:
      L += tikz_image(0, ys[0], size)
      L += row(ys[0], size, r'(a)\enspace Image classification (CIFAR-10)',
               r'input: $32\times32\times3$ pixel values ($16\times16$ shown)',
               r'class: \textit{ship}', r'one of 10 classes',
               r'Shaded: a three-body term, two nodes of one layer sending their product to a node of the next. '
               r'Which triples should get one? Unknown: there is no ground truth to check against.', kind='graph')
    L += tikz_spins(hyp, s, 0, ys[1], size)
    L += row(ys[1], size, lab[1] + ('' if paper else r'\enspace Spin model with hidden three-spin couplings (hypergraph teacher)'),
             r'input: $n=16$ spins $\sigma_a\in\{\uparrow,\downarrow\}\equiv\{+1,-1\}$',
             r'$E(\bm\sigma)=\sum_{g\in H^\ast}J_g\,\sigma_a\sigma_b\sigma_c$',
             r'$={:+.2f}$ here, plus noise'.format(E_h),
             r'Squares: $m=8$ random triples $g=(a,b,c)$, $J_g=\pm$, known to us, not to the network; '
             r'$\langle E\,\sigma_a\sigma_b\rangle=0$ for every pair. Squares in the network: its three-spin '
             r'units $u_g$, each reading three inputs next to the MLP; on the true triples, $w_g\to J_g$.', kind='spin')
    L += tikz_spins(sim, s, 0, ys[2], size, pairs=True)
    L += row(ys[2], size, lab[2] + ('' if paper else r'\enspace The same triples, plus couplings on their pairs (simplicial teacher)'),
             r'thick lines: pairwise couplings $K_{ab}=\pm$',
             r'$E(\bm\sigma)=\sum_{g}J_g\,\sigma_a\sigma_b\sigma_c+\sum_{(a,b)}K_{ab}\,\sigma_a\sigma_b$',
             r'$={:+.2f}$ here, plus noise'.format(E_s),
             r'The triples now leave a trace in the pairwise statistics: they are triangles of the graph of '
             r'pairwise couplings.', kind='spin')
    if a.plaquette:       # the plaquette teacher (spin_teachers): four-spin couplings on a periodic square lattice
        from kbody import lattice
        E_p = -float(np.prod(s[lattice.plaquettes(4)], axis=1).sum()) / 4.0
        L += tikz_plaquettes(s, 0, ys[3], size)
        L += row(ys[3], size, lab[3],
                 r'input: $n=16$ spins on a periodic $4\times4$ square lattice',
                 r'$E(\bm\sigma)=-J\sum_{p}\sigma_a\sigma_b\sigma_c\sigma_d$',
                 r'$={:+.2f}$ here, plus noise'.format(E_p),
                 r'Squares: plaquettes $p=(a,b,c,d)$, all with the same coupling; 9 of the $m=n=16$ are drawn, the '
                 r'other 7 close across the periodic boundary (stubs). Squares in the network: four-spin units on the '
                 r'plaquettes, or a search over the $6n$ four-spin groups within lattice distance 2.', kind='spin', k=4)
    tex = PREAMBLE.replace('\\TITLEFONT', '\\normalsize' if paper else '\\bfseries\\small') + '\n'.join(L) + '\n\\end{tikzpicture}\n\\end{document}\n'

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out + '.tex', 'w') as f:
        f.write(tex)
    with tempfile.TemporaryDirectory() as d:
        subprocess.run(['pdflatex', '-interaction=nonstopmode', '-halt-on-error', '-output-directory', d,
                        a.out + '.tex'], check=True, stdout=subprocess.DEVNULL)
        shutil.copy(os.path.join(d, os.path.basename(a.out) + '.pdf'), a.out + '.pdf')
    if shutil.which('pdftoppm'):
        subprocess.run(['pdftoppm', '-png', '-r', '170', '-singlefile', a.out + '.pdf', a.out], check=True)
    print('figure: {}.pdf'.format(a.out))


if __name__ == '__main__':
    main()
