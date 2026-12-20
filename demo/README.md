# Hidden triples, learning the energy

An interactive, single-file web demo of the teacher–student experiments of

> Sang Hoon Lee, "Necessity of Higher-Order Interactions as a Question of Learnability" (2026).

A spin model with hidden three-spin couplings generates samples; three neural networks try to learn its energy from
them, entirely in the browser: a pairwise multilayer perceptron, units placed on the true triples, and a gated search
that keeps a gate on every one of the C(n, 3) triples and lets the data close them.

Author: Sang Hoon Lee (Department of Physics, Gyeongsang National University). The demo was written by Claude
(Anthropic) to the author's specification and checked by him; the author is responsible for its content.

## Running it

Open `index.html` in any modern browser. There is nothing to install or build; the data are generated on the page and
the networks train in plain JavaScript on your machine. To host it with GitHub Pages, push `index.html` to a repository
and enable Pages in the repository settings.

The only external request is for the Schibsted Grotesk font from Google Fonts; without a network connection the page
uses the system font and works the same.

## What the demo shows

**The teacher and what the search keeps.** The *n* spins on a circle; shaded triangles are the *m* hidden triples whose
product enters the energy. With the hypergraph teacher the triples are all there is, and no pair of spins is correlated
with the energy; the simplicial teacher adds a pairwise coupling on each edge of each triple (thin lines), so the triples
become triangles of a graph. "Draw a sample" shows a configuration and its energy. Once the gated search has trained,
the triples whose gates it keeps are outlined: solid for true triples, dashed for false ones.

**From the spins to the whole network.** The student end to end, with its current weights: the spins on the left, the
three-spin units (squares) that the student has, the shared MLP's two hidden layers and the output. The line colour
gives the sign of a weight (blue positive, red negative) and its darkness the magnitude; the filled circles are the
neurons active on the sample shown. The pairwise MLP has no units; the units student has one per true triple; the
gated search has one per candidate, drawn only as dark as its gate is open, so the false ones fade as the search
closes them. Switch between the three students with the buttons.

**Test error while training.** Fraction of variance unexplained (FVU) on 3,000 held-out samples against the training
step, for the three students; the dotted line is the noise floor (0.01).

**The gates.** One cell per candidate triple, shaded by how open its gate is; the true triples are outlined. The caption
says whether the search kept exactly the true set.

**How a three-body term works on images.** A schematic of the paper's first experiment: in a relational-graph network
on CIFAR-10 the players are node groups of a hidden layer, and a three-body message into group *i* multiplies the
activity vectors of three sender groups channel by channel and maps the product to *i* through a learned block, behind a
gate. Choose the senders (a triangle of the graph, an open wedge, or three random groups), resample the activities and
move the gate; the caption summarizes what the pre-registered test found.

**The whole image network, layer by layer.** The network of that experiment end to end: the image in 16 patches, the
dense layer of 512 units that form 64 node groups, three relational-graph layers on the same Watts–Strogatz-type graph
of mean degree 8 (faint lines from one layer to the next) and the classifier. The three-body terms are drawn as colored
lines into a unit (small square) and from it to the receiving node, two per node, in all three hidden layers or in one
of them; the sender rule and the gate are those of the previous panel, so at gate 0 the drawing is the pairwise network.

**Samples needed.** Trains the students at N = 50, 100, 200, ..., 3,200 and plots the final test FVU against N; where a
curve crosses FVU = 0.1 is that student's N*. On the paper's teachers the units need about n samples, the search about
n ln n and the pairwise network about n^2 (n^(k-1) for k-spin couplings); at the toy sizes of the demo the curves are
closer together, but their order is the same.

## How it maps to the manuscript

| Demo | Manuscript |
|---|---|
| Hypergraph teacher: m random triples, J_g = ±1/√m, noise 0.1 of the target's standard deviation | hypergraph teacher at infinite temperature |
| Simplicial teacher: the same triples plus K_ab = ±1/√(#edges) on their edges | simplicial teacher |
| Pairwise MLP: two hidden layers of width 2w (≈ 4× the parameters of the others' MLP) | pairwise MLP (standard protocol: 4× parameters, 5× training) |
| Units on the true triples: MLP + Σ_g w_g σ_a σ_b σ_c on the m hidden triples | units on the true groups |
| Gated search: MLP + Σ_e w_e z_e σσσ over all C(n, 3) triples; hard-concrete gates (β = 2/3, stretch −0.1..1.1), gates starting half open; penalty 2 ln E / N_train per expected open gate | gated search, standard protocol |
| Adam, mini-batches of 32, weight decay 1e-4 | Adam, mini-batches of 128, early stopping on validation data |

Not in the demo: the oscillator teachers (Kuramoto oscillators with triadic couplings, learned from snapshots of their
Langevin dynamics), the Baxter–Wu lattice model, the Kolmogorov–Arnold student, the closed-start training recipe used
at large n, the race model, and the readout of the groups from the trained weights.

## Controls

| Control | Range | Meaning |
|---|---|---|
| Teacher | hypergraph or simplicial | triples only, or triples plus pairwise couplings on their edges |
| Spins, n | 8–20 | candidate triples E = C(n, 3) = 56–1,140 |
| Hidden triples, m | 1–n/2 | number of hidden groups |
| Training samples, N | 50–6,400 | size of the training set (one fifth is held out for nothing; the penalty uses N) |
| Hidden width | 8–96 | width of the shared two-hidden-layer MLP |
| Training steps | 500–6,000 | Adam steps per run |
| Learning rate | 0.0005–0.01 | Adam step size |

Changing the teacher, n or m draws a new teacher and new data and resets the students; changing N draws new data.

## Disclaimer

This page illustrates the construction, not the paper's numbers. The paper uses n = 16–192, MLPs of width 64 with
five times the training, early stopping, and sweeps of thousands of runs over several machines; here n ≤ 20, the
training is short and there is a single run per setting, so the error curves are noisy and the thresholds rough.
