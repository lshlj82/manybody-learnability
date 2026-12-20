# More seeds for the effect of three-body terms at equal width (ImageNet 32x32, 500 images per class)

Written on 12 November 2026, before any of these runs, and before the outcome of `docs/imagenet32_three.md` (whose
runs are in progress on other machines and have not been looked at).

## Why

W = e(three-body) - e(narrow pairwise), the effect of the three-body terms against a pairwise network of their
width, was -0.068 +- 0.058 [-0.188, +0.052] in the registered test (`docs/imagenet32_test.md`, seeds 4-6):
inconclusive, with TOST p = 0.085 at +-0.15 points. The same contrast is -0.071 +- 0.038 on CIFAR-10. A value near
-0.07 on both data sets may be a small real effect or noise; more seeds decide between "no effect within the
margin", "a small effect" and both.

## Runs

The data set, graphs and networks of the registered test: 24 graphs; triangles, random triples and the pairwise
network of 1,155 units; training seeds 7 and 8 on one machine with two RTX 3090s and seeds 9 and 10 on a second such
machine: 24 x 3 x 4 = 288 runs of 200 epochs. Every seed is complete on one machine, so that W of a seed is a
difference within a machine. The FLOPs-matched pairwise network is not rerun.

```
TAG=_node1 SEEDS="7 8"  SHARD=0/4 bash tools/imagenet32_sweep.sh test24_more cuda:0     # 1/4 on cuda:0, 2/4, 3/4 on cuda:1
TAG=_node2 SEEDS="9 10" SHARD=0/4 bash tools/imagenet32_sweep.sh test24_more cuda:0     # likewise
python tools/in32_more_analysis.py
```

## Analysis and decision rules

W per graph is the mean over the seven seeds 4-10 (three from the registered test, four new); across the 24 graphs
the mean, its standard error and 95% CI, the paired t-test and TOST at +-0.15 points. P = e(triangles) - e(random
triples) likewise.

- "no effect beyond the margin" if TOST p < 0.05;
- "a small effect of the terms" if the 95% CI lies entirely below 0;
- both can hold together (an effect that is real and smaller than 0.15 points); neither: inconclusive.
- The statement of the paper that the terms change the error by less than a tenth of a point at equal width is
  refuted if the 95% CI lies entirely below -0.15.

Reported as well: W of the four new seeds alone (an independent replication of the registered value), W of each
machine, and the inverse-variance weighted mean with the CIFAR-10 value.

## Power

The standard error of W was 0.058 with three seeds; with seven it should be about 0.04. A true W of -0.07 would then
give an interval of about [-0.15, +0.01]: at the edge of both rules. A true W of 0 would establish equivalence with a
probability of about 0.95.

## Limits stated in advance

Three machines (RTX 5090 for seeds 4-6, RTX 3090 for the others); single runs are not reproducible across machines,
and the analysis assumes that the distribution of W is the same on them, which the per-machine values allow to check.
No run is excluded; a failed run is restarted with the same seed.

## Outcome (12 November 2026)

All 288 runs finished (seeds 7 and 8 on the first machine, 9 and 10 on the second; about 7 minutes per run, four at
a time). `python tools/in32_more_analysis.py`:

| W = three-body - narrow pairwise | mean +- s.e. | 95% CI | TOST p |
|---|---|---|---|
| seeds 4-6 (registered test) | -0.068 +- 0.058 | [-0.188, +0.052] | 0.085 |
| seeds 7, 8 (first machine) | +0.002 +- 0.069 | [-0.141, +0.145] | 0.02 |
| seeds 9, 10 (second machine) | -0.060 +- 0.098 | [-0.262, +0.142] | 0.18 |
| seeds 7-10 alone | -0.029 +- 0.053 | [-0.138, +0.080] | 0.016 |
| **seeds 4-10** | **-0.046 +- 0.031** | **[-0.110, +0.019]** | **0.0015** |

**No effect beyond the margin of 0.15 points**; the interval includes zero, so "a small effect of the terms" is not
established. The four new seeds alone establish equivalence as well. P = triangles - random over the seven seeds:
+0.053 +- 0.043 [-0.036, +0.142], TOST p = 0.017 (no effect of placement). With the CIFAR-10 value, weighted by
inverse variance: -0.056 +- 0.024 [-0.103, -0.008].
