#!/usr/bin/env python3
"""Schematic of the oscillator teachers and the potential-network student: docs/figures/kuramoto_illustration.tex
(compile with pdflatex). The six triangles are laid out by hand so that they are easy to see."""
import numpy as np, itertools
rng=np.random.default_rng(3)
n,m=12,6
cols,rows=4,3
theta=rng.uniform(0,2*np.pi,n)
# six hidden triangles (random in the experiments; here laid out so that they are easy to see: the oscillators
# have no position in space, only the triangles matter)
tris=[(0,1,4),(1,2,6),(2,3,7),(4,5,8),(5,9,10),(6,10,11)]
jit={0:(0,0),1:(0.05,0.08),2:(-0.05,-0.06),3:(0,0.05),4:(0.06,-0.04),5:(0.1,0.06),6:(-0.08,0.04),7:(0,-0.05),8:(0,0.04),9:(0.06,-0.05),10:(-0.04,0.05),11:(0.02,0)}
pos={}
for i in range(n):
    r,c=divmod(i,cols); pos[i]=(0.35+c*0.95+jit[i][0],8.3-r*1.05+jit[i][1])

tcol=['tA','tB','tA','tB','tA','tB']
def V(th,K1=0.0):
    v=0
    for (a,b,c) in tris:
        v-= np.cos(th[a]+th[b]-2*th[c])+np.cos(th[b]+th[c]-2*th[a])+np.cos(th[c]+th[a]-2*th[b])
    if K1:
        for (a,b,c) in tris:
            for x,y in ((a,b),(b,c),(a,c)): v-=K1*np.cos(th[x]-th[y])
    return v
out=[]
P=out.append
P(r"""\documentclass[border=4pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{amsmath,amssymb,bm}
\usepackage{txfonts}
\usepackage{tikz}
\usetikzlibrary{arrows.meta}
\definecolor{tA}{HTML}{E08A00}\definecolor{tB}{HTML}{1F9E74}\definecolor{osc}{HTML}{2A63B8}
\tikzset{
  osc/.style={circle,draw=osc,line width=0.9pt,fill=white,minimum size=6.2mm,inner sep=0pt},
  hand/.style={-{Stealth[length=1.6mm]},line width=0.9pt,osc},
  leg/.style={line width=0.7pt},
  pair/.style={line width=3pt,opacity=0.33,line cap=round},
  flow/.style={-{Stealth[length=2.6mm]},line width=0.9pt,black!70},
  title/.style={anchor=south west,font=\normalsize,inner sep=0pt},
  note/.style={anchor=north west,font=\footnotesize,align=left,text width=5.6cm,inner sep=0pt},
  under/.style={anchor=north west,font=\footnotesize,align=left,inner sep=0pt},
  net/.style={black!22,line width=0.4pt},
}
\begin{document}
\begin{tikzpicture}""")
def panel(dy, simplicial, label):
    # pairwise couplings (thick, translucent) on the triangle edges
    if simplicial:
        for (a,b,c),col in zip(tris,tcol):
            for x,y in ((a,b),(b,c),(a,c)):
                P(r"\draw[pair,%s] (%.3f,%.3f) -- (%.3f,%.3f);"%(col,pos[x][0],pos[x][1]+dy,pos[y][0],pos[y][1]+dy))
    # hidden triangles: filled, thin outline
    for (a,b,c),col in zip(tris,tcol):
        pts=" -- ".join("(%.3f,%.3f)"%(pos[x][0],pos[x][1]+dy) for x in (a,b,c))
        P(r"\fill[%s,opacity=0.10] %s -- cycle;"%(col,pts))
        P(r"\draw[leg,%s] %s -- cycle;"%(col,pts))
    for i in range(n):
        x,y=pos[i]; y+=dy
        P(r"\node[osc] (o%d) at (%.3f,%.3f) {};"%(i,x,y))
        P(r"\draw[hand] (%.3f,%.3f) -- ++(%.3f,%.3f);"%(x,y,0.24*np.cos(theta[i]),0.24*np.sin(theta[i])))
    P(r"\node[title] at (0,%.3f) {%s};"%(8.85+dy,label))
    # network: inputs (cos, sin) -> 2 hidden -> f ; units on true triangles
    x0,x1,x2,x3=4.55,5.3,6.05,6.8
    ys_in=[8.25,7.9,7.55,7.2,6.85,6.5,6.15,5.8]
    ys_h=[7.5,7.05,6.6]
    yf=7.05
    for yi in ys_in:
        for yh in ys_h: P(r"\draw[net] (%.3f,%.3f) -- (%.3f,%.3f);"%(x0,yi+dy,x1,yh+dy))
    for ya in ys_h:
        for yb in ys_h: P(r"\draw[net] (%.3f,%.3f) -- (%.3f,%.3f);"%(x1,ya+dy,x2,yb+dy))
    for ya in ys_h: P(r"\draw[net] (%.3f,%.3f) -- (%.3f,%.3f);"%(x2,ya+dy,x3,yf+dy))
    for col,ins,yu in (('tA',ys_in[:3],8.35),('tB',ys_in[5:],5.75)):
        for yi in ins: P(r"\draw[%s,line width=0.9pt] (%.3f,%.3f) -- (%.3f,%.3f);"%(col,x0,yi+dy,x1+0.35,yu+dy))
        P(r"\draw[%s,line width=0.9pt] (%.3f,%.3f) -- (%.3f,%.3f);"%(col,x1+0.35,yu+dy,x3,yf+dy))
        P(r"\fill[%s] (%.3f,%.3f) rectangle (%.3f,%.3f);"%(col,x1+0.25,yu-0.1+dy,x1+0.45,yu+0.1+dy))
        P(r"\node[font=\scriptsize,%s] at (%.3f,%.3f) {$v_g$};"%(col,x1+0.68,yu+(0.12 if yu>7 else -0.14)+dy))
    for yi in ys_in: P(r"\fill[black!65] (%.3f,%.3f) circle (0.06);"%(x0,yi+dy))
    for x in (x1,x2):
        for yh in ys_h: P(r"\fill[black!65] (%.3f,%.3f) circle (0.06);"%(x,yh+dy))
    P(r"\fill[black!65] (%.3f,%.3f) circle (0.08);"%(x3,yf+dy))
    P(r"\node[font=\scriptsize,anchor=east,black!60,align=right] at (%.3f,%.3f) {$\cos\theta_i$,\\$\sin\theta_i$};"%(x0-0.08,6.05+dy))
    P(r"\node[font=\footnotesize,anchor=south] at (%.3f,%.3f) {$f(\bm\theta)$};"%(x3,yf+0.1+dy))
    P(r"\node[font=\footnotesize,black!60,align=center] at (5.65,%.3f) {potential network:\\MLP + triadic units $v_g$};"%(5.05+dy))
    # gradient box and predicted drift
    P(r"\draw[flow] (%.3f,%.3f) -- (7.45,%.3f);"%(x3+0.1,yf+dy,yf+dy))
    P(r"\node[draw,rounded corners=2pt,font=\footnotesize,align=center,inner sep=2pt] at (7.95,%.3f) {$\hat{\bm\omega}-\nabla_{\!\bm\theta}$};"%(yf+dy))
    P(r"\draw[flow] (8.45,%.3f) -- (8.85,%.3f);"%(yf+dy,yf+dy))
    for k in range(6): P(r"\fill[osc!70] (9.0,%.3f) rectangle (9.18,%.3f);"%(yf+0.55-0.2*k+dy,yf+0.39-0.2*k+dy))
    P(r"\node[font=\scriptsize,anchor=north,align=center] at (9.09,%.3f) {drift,\\$n$ values};"%(yf-0.7+dy))
panel(0,False,'(a)')
P(r"\node[under] at (0,%.3f) {input: a snapshot of\\$n=12$ phases $\theta_i$ (arrows)};"%(5.55))
th=theta
P(r"\node[anchor=west,inner sep=0pt] at (9.6,7.85) {$F_i(\bm\theta)=\omega_i-\partial_iV,\quad V=-\sum_{g\in H^\ast}v_g(\bm\theta)$};")
P(r"\node[anchor=west,inner sep=0pt,font=\footnotesize] at (9.6,7.35) {$v_g=\cos(\theta_a{+}\theta_b{-}2\theta_c)+\text{two rotations}$};")
P(r"\node[note] at (9.6,6.95) {Shaded: $m=6$ hidden triangles $g$, random in the experiments; the snapshot comes from $\dot\theta_i=F_i+\sqrt{2D}\,\xi_i$ (for $D\to\infty$: uniform phases). Target: the drift $F(\bm\theta)$, $n$ numbers per snapshot, plus noise. The student is a scalar potential $f$; its prediction $\hat{\bm\omega}-\nabla f$ is taken by automatic differentiation. Squares in the network: units $v_g$ on the true triangles, next to a fully connected MLP.};")
panel(-4.6,True,'(b)')
P(r"\node[under] at (0,%.3f) {thick lines: pairwise couplings\\$K_1\cos(\theta_a-\theta_b)$ on the triangle edges};"%(5.55-4.6))
P(r"\node[anchor=west,inner sep=0pt] at (9.6,%.3f) {$V=-\sum_{g}v_g(\bm\theta)-K_1\!\!\sum_{(a,b)\in E^\ast}\!\cos(\theta_a-\theta_b)$};"%(7.85-4.6))
P(r"\node[note] at (9.6,%.3f) {Simplicial teacher: the triangles also carry pairwise Kuramoto couplings ($K_1=1$), so at finite $D$ their oscillators lock to each other and the triangles leave a trace in pair statistics.};"%(7.35-4.6))
P(r"\end{tikzpicture}")
P(r"\end{document}")
open(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'..','docs','figures','kuramoto_illustration.tex'),'w').write('\n'.join(out))
print('V(a)=%.2f V(b)=%.2f'%(V(th),V(th,1.0)))
