# Follow-up: does the gain of the narrower network shrink with more images per class?

Written on 11 November 2026, before any run, after the registered test of `docs/imagenet32_test.md`, in which a
pairwise network of 1,155 units per layer was 0.27 points better than the FLOPs-matched pairwise network (about 1,390
units) on 100 classes of ImageNet at 32x32 pixels with 500 training images per class, while the two do not differ
on CIFAR-10 with 5,000 images per class (+0.04 [-0.06, +0.13]). The interpretation given there, that the narrower
network overfits less on a small training set, predicts that its gain shrinks when the training set grows.

## Data

The same 100 classes and the same 5,000 test images, with all training images of each class instead of 500
(`tools/prepare_imagenet32.py ... --train-per-class 1300 --allow-fewer --name imagenet32_big`; ImageNet has 732 to
1,300 training images per class, about 2.5 times the 500 used so far).

## Runs

The 24 graphs, training seeds 4 and 5, the FLOPs-matched pairwise network and the pairwise network of 1,155 units:
96 runs of 200 epochs with the training loop of `tools/ho_content_cifar.py`, on one Apple M4 Max (MPS), two at a
time (`tools/imagenet32_sweep.sh width_big`).

## Prediction and analysis

G = e(narrow pairwise) - e(pairwise), per graph, averaged over the seeds; G_small from the registered test (seeds
4-6, 500 images per class, -0.267 [-0.402, -0.132]), G_big from these runs.

- Predicted: G_big - G_small > 0, the gain shrinks (paired over the 24 graphs, one-sided t-test, p < 0.05).
- Refuted if the 95% confidence interval of G_big - G_small lies below +0.10 points and that of G_big lies below zero,
  i.e. the narrower network gains as much with more data.

Reported as well: G_big with its interval and TOST at +-0.15 points; the mean test errors.

## Limits stated in advance

G_small was measured on an RTX 5090 (CUDA) and G_big is measured on an Apple M4 Max (MPS). Seven runs repeated on
both machines with the same seeds differed by -0.4 to +1.4 points, so single runs are not comparable across the
machines; each G is a difference within one machine, which is what is compared. Two seeds instead of three. The
three-body networks are not rerun, so this follow-up says nothing about the remaining 0.07 points of the terms.

## Outcome (12 November 2026)

All 96 runs finished on the M4 Max (128,269 training images, 2.57 times the 50,000 of the registered test; the
machine restarted once after 92 runs and the sweep was resumed, which repeats the interrupted runs from the start).
`python tools/in32_width_analysis.py`:

| | mean | s.e. | 95% CI |
|---|---|---|---|
| G_small (500 per class, registered test) | -0.267 | 0.065 | [-0.402, -0.132] |
| G_big (all images) | +0.438 | 0.087 | [+0.257, +0.619] |
| G_big - G_small | +0.706 | 0.121 | [+0.456, +0.955] |

One-sided p = 3e-6: **the predicted outcome, the gain shrinks.** It does more than shrink: with all images the narrow
network is worse than the FLOPs-matched one (t-test p = 5e-5). Mean test errors 66.59% (FLOPs-matched pairwise) and
67.03% (narrow); seed-to-seed SD of a run 0.3 points.

Not planned: the same 96 runs were repeated on two other machines while the registered run was in progress, with the
same graphs and seeds (so these are repetitions, not independent tests), and analysed before the registered run had
finished.

| machine | G_big | G_big - G_small | minutes per run (copies) |
|---|---|---|---|
| Apple M4 Max, MPS (registered) | +0.438 +- 0.087 | +0.706 +- 0.121 | 14.9 (2) |
| 2 x RTX 5090 | +0.236 +- 0.092 | +0.503 +- 0.120 | 4.5 (4) |
| 4 x RTX 4090 | +0.385 +- 0.096 | +0.652 +- 0.116 | 12.6 (8) |

The per-graph values of G_big do not agree between machines (Pearson r = -0.06, +0.28, +0.16), as expected from
single runs that are not reproducible across machines; the means over the graphs do.

Reading: the advantage of the narrower network in the registered test is an effect of the small training set, as
interpreted there, and turns into a disadvantage with 2.6 times the images. The three-body networks were not rerun,
so their contrast to the pairwise networks on the larger set is not known.
