# Registered test: do three-body terms help on ImageNet at 32x32 pixels?

Written on 11 November 2026, before any run of this test, after the descriptive check of `docs/imagenet32_plan.md`
(stage 3: four graphs, seeds 1-3), in which networks with three-body terms were 0.3-0.4 points better than the
FLOPs-matched pairwise network (not significant), with no difference between triangles and random triples.

## Question and hypotheses

Contrasts are differences of test errors (percentage points) on the same graph, averaged over training seeds.

Primary contrast: D = e(three-body) - e(pairwise), where e(three-body) is the mean over the networks with terms on
triangles and on random triples, and the pairwise network is FLOPs-matched.

- H_gain: D < 0, the three-body networks are better.
- H_null: |D| < 0.15 points (equivalence), the margin of the CIFAR-10 test; the seed-to-seed standard deviation of a
  run is 0.32 points here.

If H_gain holds, a second contrast asks where the gain comes from. At equal FLOPs a network with three-body terms is
narrower (about 1,155 units per layer against about 1,390), and with 500 images per class a narrower network may
simply overfit less. W = e(three-body) - e(narrow pairwise), with a pairwise network of 1,155 units (not
FLOPs-matched):

- H_width: |W| < 0.15 points: the gain is that of the narrower network, not of the products.
- H_term: W < 0: the products help beyond the width.

Placement, as in the CIFAR-10 test: P = e(triangles) - e(random triples); H: |P| < 0.15 points.

## Design

The data set of `docs/imagenet32_plan.md` (100 classes, 50,000 training and 5,000 test images). The 24 graphs of the
CIFAR-10 test (`deg8x24`), which include the four graphs of the descriptive check; training seeds 4, 5 and 6, so
that no run of the check is reused. Four variants: pairwise (FLOPs-matched), triangles, random triples (four
three-body inputs per node, gated, FLOPs-matched), and pairwise with 1,155 units. 24 x 4 x 3 = 288 runs of 200
epochs with the training loop of `tools/ho_content_cifar.py`, on one machine with two RTX 5090s.

```
bash tools/imagenet32_sweep.sh test24_prep
SHARD=0/4 bash tools/imagenet32_sweep.sh test24 cuda:0     # and SHARD=1/4 on cuda:0, 2/4 and 3/4 on cuda:1
```

## Analysis and decision rules

For each graph and variant the mean test error over the three seeds; across the 24 graphs, paired differences with
95% confidence interval, paired t-test, and two one-sided tests (TOST) at +-0.15 points. No graph or run is excluded;
a failed run is restarted with the same seed.

- D: "gain" if the 95% CI lies entirely below 0; "no gain" if TOST p < 0.05; "loss" if the CI lies above 0;
  inconclusive otherwise.
- W (interpreted only if D is a gain): "width" if TOST p < 0.05; "term" if the CI lies entirely below 0;
  inconclusive otherwise.
- P: "no effect of placement" if TOST p < 0.05; otherwise the sign and interval are reported.

Reported without a decision: each variant against the pairwise network, the correlation of D with the clustering of
the graph, and the results restricted to the 20 graphs not used in the descriptive check.

## Power

With a standard deviation of 0.32 points per run, the graph-level D has a standard deviation of about 0.23 and its
mean over 24 graphs a standard error of about 0.05: a gain of 0.3 points would be detected with near certainty, one
of 0.15 with a probability of about 0.9, and equivalence would be established with a probability of about 0.8 if D = 0.

## What each outcome means for the paper

- No gain: explicit three-body terms add nothing on this data set either, as on CIFAR-10.
- Gain explained by width: the terms add nothing; a narrower network generalizes better on this small training set,
  which the paper would state.
- Gain of the terms: the statement of the paper becomes that the placement of the terms on the graph's groups adds
  nothing (if P shows no effect), while the terms themselves gain a few tenths of a point on this data set.

## Outcome, 11 November 2026

288 runs, none failed or excluded; seed-to-seed standard deviation of a run 0.41 points (0.32 in the check). Mean
test errors: pairwise 75.79%, triangles 75.47%, random triples 75.43%, narrow pairwise 75.52%.
`python tools/in32_test_analysis.py` reproduces the table.

| contrast | mean | 95% CI | t-test p | TOST p | decision |
|---|---|---|---|---|---|
| D: three-body - pairwise | -0.335 | [-0.465, -0.205] | 2e-5 | 1.00 | gain |
| W: three-body - narrow pairwise | -0.068 | [-0.188, +0.052] | 0.25 | 0.085 | inconclusive |
| P: triangles - random | +0.036 | [-0.086, +0.157] | 0.55 | 0.032 | no effect of placement |

Without a decision: triangles - pairwise -0.317 [-0.447, -0.187]; random - pairwise -0.353 [-0.509, -0.197]; narrow
pairwise - pairwise -0.267 [-0.402, -0.132]; Spearman correlation of D with clustering +0.41 (p = 0.05). On the 20
graphs not used in the check: D = -0.285 [-0.411, -0.160], W = -0.037 [-0.177, +0.103], P = -0.010 [-0.147, +0.128].

The three-body networks are better than the FLOPs-matched pairwise network. A pairwise network of their width
reproduces 0.27 of the 0.34 points; whether the remaining 0.07 are zero is not decided by the registered rule
(interval including zero, equivalence not established). The same contrast computed from the CIFAR-10 runs of the
first registered test (not registered there) is -0.071 [-0.149, +0.008], with narrow - pairwise +0.037
[-0.057, +0.132]. No deviation from the plan; the standard deviation of a run was larger than assumed for the power
estimate (0.41 against 0.32).
