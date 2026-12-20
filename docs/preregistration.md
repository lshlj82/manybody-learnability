# Pre-registered tests

The paper reports two tests on CIFAR-10 whose hypotheses, graphs, margins and analyses were fixed before their runs.
This file gives both plans as they were written, the amendments, and the outcomes.

The plans were recorded as commits in the author's development repository, which is private; this repository was
created from it later. The commit identifiers and times below are those of that repository (author time, Korea
Standard Time) and can be shown on request. They are the author's own record, not a registration with a third party.

| Test | Plan committed | First run | Last run | Runs |
|---|---|---|---|---|
| 1. Triangles against open wedges (`deg8x24`) | `0cfd377`, 26 October 2026, 21:34 | 26–27 October 2026 | 29 October 2026, 04:03 | 384 |
| 2. First-layer terms and clustering (`layers24`) | `7e1c998`, 10 November 2026, 15:34 | 10 November 2026, about 15:40 | 10 November 2026, before 21:40 | 216 |

The raw results of every run are in `docs/data/cifar_runs/deg8x24` and `docs/data/cifar_runs/layers24`
(configuration and final errors per run), and the analyses below are reproduced by

```
python tools/ho_analysis.py --runs-dir docs/data/cifar_runs --only deg8x24 narrow24 --out docs/figures/ho_deg8x24
python tools/ho_analysis.py --runs-dir docs/data/cifar_runs --only layers24
```

## Test 1: triangles against open wedges, 24 graphs

Fixed after the exploratory six-graph experiment (`wedge6`).

**Hypotheses.** Primary contrast Δ = ē(triangles) − ē(open wedges), the difference of test errors (percentage points)
on the same graph, averaged over training seeds.

- H_HO, closed structure matters: Δ < 0 (triangles better), and Δ decreases with the clustering C.
- H_G, graph neighborhoods suffice: |Δ| < 0.15 points (equivalence).

The margin of 0.15 points is about half the seed-to-seed standard deviation of a single run (≈ 0.30) and about 15%
of the advantage of good relational graphs over the complete graph (≈ 1 point).

**Design.** MLP on CIFAR-10, 200 epochs; the four variants pairwise, triangles, open wedges and random triples; four
three-body inputs per node (`HO.PER_NODE 4`), gated (`HO.GATE`), FLOPs-matched to the 512-unit dense MLP; training
seeds 1–4; all runs on one Apple M4 Max.

```
python tools/gen_ho_configs.py deg8x24 --graphs deg8x24 --variants pairwise tri wedge rand --per-node 4 --gate --seeds 4
bash launch_parallel.sh mlp_cifar10_ho deg8x24 1 3 0
```

**Graphs.** 24 graphs not used before (`--graphs deg8x24`). Candidates: the graphs of the 449-graph set of You et
al. with sparsity 0.12–0.14 (mean degree ≈ 8), without the six of the exploratory experiment. The range C ∈ [0.20,
0.66] is cut into 8 equal bins, and in each bin the 3 candidates closest to C at 1/6, 3/6 and 5/6 of the bin are
taken. The selected graphs have C = 0.21–0.65 and 228–256 three-body inputs per variant; in graphs with low C, nodes
without triangles receive no three-body inputs in any variant.

**Analysis.** For each graph and variant the mean test error over the four seeds; then, across the 24 graphs, paired
differences with 95% CI, paired t-test and TOST equivalence test at ±0.15 points, and the Spearman correlation of Δ
with C. No graph or run is excluded; failed runs are restarted with the same seed.

**Decision rules** (primary contrast Δ, 24 graphs).

- Triangles better (supports H_HO): 95% CI of Δ entirely below 0.
- Equivalent (supports H_G): TOST p < 0.05 at ±0.15 points.
- Wedges better: 95% CI entirely above 0.
- Inconclusive otherwise.

Secondary (reported, no decision): Spearman ρ(Δ, C), where H_HO predicts ρ < 0; the contrasts triangles − random,
wedges − random, and each three-body variant − pairwise; training errors.

**Power.** In the exploratory experiment the graph-level differences Δ had a standard deviation of 0.25 with three
seeds, almost all of it seed noise. With four seeds and 24 graphs, simulations give a probability of ≈ 0.90 to
establish equivalence if Δ = 0, and of ≈ 0.90 to detect a triangle advantage of 0.15 points (≈ 0.58 for 0.10 points).

**Amendments.**

1. Before any run started, the hardware was changed from an RTX 5090 server to the M4 Max, to also measure its
   performance on a large sweep.
2. After the first runs had started with two parallel jobs, the number of parallel jobs was raised to three; this
   affects only run times.
3. Both amendments were committed on 27 October 2026, after the run had started; the decision for the first predates
   the first run.
4. Two interim looks were taken during the run, without changing anything: after 105 runs (6 graphs complete;
   Δ = +0.04, 95% CI [−0.07, +0.15]) and after 176 runs (11 graphs; Δ = −0.09, [−0.27, +0.09]). They are reported
   because a look can bias later decisions; none was made.
5. On 28 October a code change that only renames comments and one internal function was applied after 303 runs had
   finished; the computation is unchanged and later runs used it.
6. On 28 October the machine was restarted after 324 runs because of a system fault; the three runs in progress were
   restarted from the beginning with the same seeds.

Nothing else was changed; no run or graph was excluded.

**Outcome: inconclusive.** Δ = −0.095 points, 95% CI [−0.20, +0.01], t-test p = 0.08, TOST p = 0.15; ρ(Δ, C) = −0.36
(p = 0.08). The secondary contrasts are in the manuscript.

## Test 2: first-layer terms and clustering, 24 graphs

Fixed after the exploratory `layers6` experiment (terms in the first or the last relational-graph layer only, six
graphs), in which the advantage of the graph's own sender triples over random ones grew with clustering in the first
layer (Spearman ρ = −0.94 for both contrasts over the six graphs).

**Hypothesis.** In networks whose three-body terms sit in the first relational-graph layer only, the advantage of
the graph's own sender triples over random ones grows with the clustering of the graph. Contrasts per graph, averaged
over training seeds: Δ_tri = ē(triangles) − ē(random) and Δ_wedge = ē(open wedges) − ē(random).

- H_C: Δ_tri and Δ_wedge decrease with C: Spearman ρ < 0, one-sided p < 0.05, for each contrast. The pilot predicts a
  slope of about −1.5 points per unit C (from +0.2 at C = 0.24 to −0.5 at C = 0.64); a slope within ±0.5 points per
  unit C, with its 95% CI excluding −1.5, refutes it.
- H_0: no trend; the correlations are within what six graphs and eighteen examined contrasts produce by chance.

Secondary, descriptive: the mean of each contrast over the 24 graphs with 95% CI and TOST within ±0.15 points;
triangles minus wedges in the first layer; the same correlation for the all-layer runs of test 1.

**Design.** The 24 graphs of test 1 (the pilot used six other graphs, so none is reused); the three sender rules
with four two-sender terms per node, gated, FLOPs-matched, `HO.LAYERS [1]`; training seeds 1–3; 216 runs on one
machine with two RTX 5090s. No pairwise runs: both contrasts are between three-body variants trained on the same
machine.

```
python tools/gen_ho_configs.py layers24 --graphs deg8x24 --variants tri wedge rand --per-node 4 --gate --seeds 3 --layers 1
bash tools/ho_layers.sh layers24
```

**Analysis.** Graph means over seeds; Spearman correlation of each contrast with C (one-sided, negative), and a
least-squares slope of the contrast on C with a bootstrap 95% CI over graphs.

**Deviation.** The correlations and the mean contrasts were computed when the runs finished (10 November); the
slopes with their bootstrap intervals, which the plan also names, were computed on 11 November. Nothing else deviates.

**Outcome: H_C is not confirmed.**

| Contrast | Spearman ρ with C | one-sided p | Slope (points per unit C), bootstrap 95% CI | Mean (points), 95% CI | TOST ±0.15 |
|---|---|---|---|---|---|
| triangles − random | −0.30 | 0.075 | −0.62 [−1.21, −0.02] | −0.009 [−0.12, +0.10] | 0.006 |
| open wedges − random | +0.17 | 0.79 | +0.26 [−0.38, +0.96] | −0.023 [−0.14, +0.09] | 0.015 |
| triangles − open wedges (secondary) | −0.49 | 0.008 | −0.88 [−1.56, −0.24] | +0.013 [−0.09, +0.12] | 0.007 |

Neither registered correlation is significant. For open wedges the registered refutation criterion is met (slope
within ±0.5, interval excluding −1.5). For triangles the slope is −0.6, less than half the predicted −1.5, which its
interval excludes, but it lies outside ±0.5, so by the letter of the plan that contrast is neither confirmed nor
refuted. All mean contrasts are equivalent to zero within ±0.15 points. What remains is a weak dependence on
clustering of the triangles' contrasts alone, strongest against open wedges, as test 1 had already indicated for
the all-layer networks (ρ = −0.36), inside differences that never exceed a few tenths of a point. The six-graph
pattern, equally strong for triangles and wedges, did not replicate.
