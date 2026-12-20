# Registered test: three-body terms on the larger ImageNet 32x32 set

Written on 12 November 2026, before any run of this test, after the width follow-up of `docs/imagenet32_width.md`:
on the 100 classes with all their training images (128,269), the pairwise network of 1,155 units is 0.24 +- 0.09
points *worse* than the FLOPs-matched pairwise network on the machine used here (0.44 +- 0.09 in the registered run
on another machine), where with 500 images per class it was 0.27 +- 0.07 points better. The networks with three-body
terms have not been trained on the larger set.

## Question and predictions

Contrasts as in `docs/imagenet32_test.md`: differences of test errors (percentage points) on the same graph, averaged
over the training seeds; e(three-body) is the mean over triangles and random triples.

- D = e(three-body) - e(pairwise, FLOPs-matched). With 500 images per class D = -0.335 [-0.465, -0.205], a gain.
  If that gain was the gain of a narrower network, it must turn with the width effect.
  **Predicted: D > 0 on the larger set** (the 95% CI lies entirely above 0, a "loss" by the rule of the registered
  test), and D_big - D_small > 0 (paired over the 24 graphs, one-sided t-test, p < 0.05).
  Refuted if the 95% CI of D_big lies entirely below 0: the three-body networks keep their gain at equal FLOPs
  although narrower networks no longer have one.
- W = e(three-body) - e(narrow pairwise), the effect of the terms at equal width. It was -0.068 +- 0.058 with 500
  images per class and -0.071 +- 0.038 on CIFAR-10. Rules as before: "term" if the 95% CI lies entirely below 0;
  "width" (no effect of the terms) if TOST p < 0.05 at +-0.15 points; inconclusive otherwise.
  **Expected: a value near -0.07**; with the standard error expected here (about 0.06) such a value is inconclusive
  by these rules, so the decision on W is not the purpose of this test. The paper's statement that the terms change
  the error by less than a tenth of a point at equal width is refuted if the 95% CI of W lies entirely below -0.15.
- P = e(triangles) - e(random triples): "no effect of placement" if TOST p < 0.05 at +-0.15 points.

Reported without a decision: W_big - W_small; the mean of W over the three conditions (CIFAR-10, 500 images per
class, all images), weighted by inverse variance, with its 95% interval; the mean test errors; the correlation of D
with the clustering of the graph.

## Design

The data set of `docs/imagenet32_width.md` (the same 100 classes and 5,000 test images, all training images). The 24
graphs, training seeds 4, 5 and 6. Triangles and random triples (four three-body inputs per node, gated,
FLOPs-matched): 144 runs. The FLOPs-matched and the narrow pairwise network: seeds 4 and 5 are the 96 runs of the
width follow-up made on this machine (`docs/data/in32_width_big_node26.jsonl`, the repetition reported there), seed 6
is run now (48 runs). 200 epochs, the training loop of `tools/ho_content_cifar.py`, on the machine with two RTX 5090s,
four runs at a time:

```
IN32_DIR=pycls/datasets/data/imagenet32_big TAG=_node26 SHARD=0/4 bash tools/imagenet32_sweep.sh three_big cuda:0
# and SHARD=1/4 on cuda:0, 2/4 and 3/4 on cuda:1
python tools/in32_three_analysis.py docs/data/in32_width_big_node26.jsonl docs/data/in32_three_big_node26.jsonl
```

All contrasts are differences within this machine. No graph or run is excluded; a failed run is restarted with the
same seed. A repetition on another machine, if made, is reported as such and not pooled.

## Limits stated in advance

The pairwise runs of seeds 4 and 5 were made and seen before this plan was written; the three-body runs and all runs
of seed 6 were not. The width of the narrow network (1,155) is the mean width of the three-body networks, which vary
from about 1,124 to 1,177 with the graph. Equivalence of W at +-0.15 points would need about twice as many runs.

## Outcome (12 November 2026)

All 192 runs finished (9.3 minutes per run, four at a time).
`python tools/in32_three_analysis.py docs/data/in32_width_big_node26.jsonl docs/data/in32_three_big_node26.jsonl`:
mean test errors 66.87% (pairwise), 66.98% (triangles), 67.04% (random triples), 67.05% (narrow pairwise).

| contrast (larger set, three seeds) | mean +- s.e. | 95% CI | TOST p | decision |
|---|---|---|---|---|
| D three-body - pairwise | +0.140 +- 0.064 | [+0.007, +0.273] | 0.44 | **loss, as predicted** |
| W three-body - narrow pairwise | -0.036 +- 0.057 | [-0.155, +0.083] | 0.03 | **width: no effect of the terms** |
| P triangles - random | -0.060 +- 0.080 | [-0.226, +0.106] | 0.14 | inconclusive |
| narrow pairwise - pairwise | +0.176 +- 0.068 | [+0.034, +0.318] | | |

D_big - D_small = +0.475 +- 0.096 [+0.277, +0.672], one-sided p = 3e-5: the gain at equal FLOPs turns into a loss
together with the advantage of the narrower network. W_big - W_small = +0.032 +- 0.094. The decision on W, expected
to be inconclusive, is equivalence: at equal width the terms change the test error by less than 0.15 points. The
placement, equivalent on the smaller set, is not decided here (its interval includes zero). Spearman correlation of
D with clustering -0.18 (p = 0.41); the +0.41 of the smaller set is not repeated.

W over the three conditions, weighted by inverse variance, with the seven seeds of `docs/imagenet32_more.md` for the
smaller set: -0.053 +- 0.022 [-0.096, -0.010] (CIFAR-10 -0.071 +- 0.038; 500 per class -0.046 +- 0.031; all images
-0.036 +- 0.057). Taken together the terms may lower the error by about a twentieth of a point, and by less than a
tenth; no single condition shows an effect.

## Repetition on a second machine (12 November 2026, later)

The same 192 runs on a machine with four RTX 4090s, with that machine's own pairwise runs of seeds 4 and 5
(`docs/data/in32_width_big_node3.jsonl`, `docs/data/in32_three_big_node3.jsonl`; 24.7 minutes per run, eight at a
time). Same graphs and seeds, so a repetition and not an independent test:

| contrast | registered machine | repetition |
|---|---|---|
| D three-body - pairwise | +0.140 +- 0.064 (loss) | +0.409 +- 0.072 [+0.260, +0.558] (loss) |
| W three-body - narrow pairwise | -0.036 +- 0.057 (TOST p = 0.03) | +0.034 +- 0.066 [-0.102, +0.171] (TOST p = 0.046) |
| P triangles - random | -0.060 +- 0.080 (TOST p = 0.14) | +0.011 +- 0.071 [-0.137, +0.158] (TOST p = 0.03) |
| narrow pairwise - pairwise | +0.176 +- 0.068 | +0.374 +- 0.057 |

The decisions on D and W are the same; the placement, undecided in the registered run, is equivalent to zero in the
repetition. The size of the loss at equal FLOPs differs between the machines as that of the narrow network does
(+0.18 and +0.37; +0.44 in the registered width follow-up on a third machine), while W, the difference between the
two, is near zero on both.
