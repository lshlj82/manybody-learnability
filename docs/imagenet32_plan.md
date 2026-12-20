# Image analyses on a second data set: plan and predictions

Written on 11 November 2026, before any run. The image results of the paper rest on CIFAR-10 alone. They are
repeated here on ImageNet reduced to 32x32 pixels, with the same network (the relational-graph MLP, 3,072 inputs,
three relational layers of 64 nodes) and the same scripts, so that only the images change.

## Data

`tools/prepare_imagenet32.py`, defaults: 100 classes drawn with seed 0, 500 training images per class (50,000, the
size of the CIFAR-10 training set) and 50 validation images per class as the test set (5,000); central square crop,
area averaging to 32x32; per-channel mean and SD from the training images.

## Runs (`tools/imagenet32_sweep.sh`)

1. `dim`: planted three-body targets among the top d principal components; pairwise network of graph 28; 20,000 SGD
   steps; N = 2,000-45,000; two seeds; pixels (d = 8, 12, 16, 24, 32) and whitened inputs (d = 8, 16, 32, 64). 90 runs.
2. `content`: on the four graphs of the CIFAR-10 analysis, a pairwise network and one with three-body terms on
   triangles, 200 epochs, and an untrained pairwise network; ANOVA probe over 16 patches and over the node groups of
   layers 1-3 (B = 1,000, 1,000 sampled triples).
3. `null`: pairwise, triangles and random triples on the same four graphs, training seeds 1-3, 200 epochs. 36 runs.

## Predictions

1. Effective dimension. With N* the number of images at which the test FVU falls below 0.3 (geometric mean over the
   two seeds, power-law fit over the d at which it is reached; FVU 0.2 and 0.5 reported as well):
   - the exponent for whitened inputs exceeds the exponent for pixels by at least 0.3 (CIFAR-10: 1.7 against 1.2);
   - the exponent for pixels is below 1.5.
   Refuted if the whitened exponent does not exceed the pixel exponent. If the threshold is not reached at 45,000
   images for some d, those d are reported as lower bounds and left out of the fit.
2. Interaction order. On each of the four graphs the three-patch share of the logit variance of the trained pairwise
   network exceeds that of the untrained one; the network with three-body terms does not carry more than the pairwise
   one by more than 0.02. No prediction of the level (CIFAR-10: 0.154 after training, 0.099 before).
3. Null result: descriptive only. Four graphs and three seeds cannot establish equivalence at the margin of the
   pre-registered test (0.15 points); the mean differences to the pairwise network and their standard errors are
   reported, with no decision rule. A difference beyond 0.5 points in favor of the three-body terms would contradict
   the CIFAR-10 result and would be followed by a registered test.

## Not fixed in advance

The classification training of stages 2 and 3 uses the loop of `tools/ho_content_cifar.py` (SGD with a cosine
schedule, mini-batches of 128, flip and crop augmentation), as the CIFAR-10 interaction-order runs did, not the
`pycls` trainer of the pre-registered tests. The FLOPs target is the one of the CIFAR-10 networks; with 100 outputs
the matched widths are about 1% smaller, for all variants alike.

## Outcome of stage 1 (effective dimension), 11 November 2026

90 runs on one RTX 5090. Exponents of N* against d, as registered (geometric mean over the seeds that reach the
threshold; d not reached by any seed, or already below the threshold at the smallest N, left out):

| threshold | pixels | whitened | CIFAR-10 pixels | CIFAR-10 whitened |
|---|---|---|---|---|
| FVU 0.2 | 1.11 (d = 8-24) | 1.73 (d = 8-32) | 1.12 | 1.68 |
| FVU 0.3 | 1.20 (d = 8-32) | 1.33 (d = 16-64) | 1.23 | 1.65 |
| FVU 0.5 | 1.38 (d = 8-32) | 1.65 (d = 16-64) | 1.32 | 1.85 |

- Pixel exponent below 1.5: confirmed (1.20 at the registered threshold; 1.11-1.38 over the three).
- Whitened exponent above the pixel exponent by at least 0.3 at FVU 0.3: not met as computed (1.33 against 1.20,
  a difference of 0.13). The refutation criterion (whitened not above pixels) is not met either: the whitened exponent
  is the larger one at every threshold, by 0.62 at FVU 0.2 and 0.27 at FVU 0.5.

The whitened fit at FVU 0.3 rests on three values of d, for two reasons that the plan did not foresee. At d = 8 the
error is already below 0.3 at the smallest N of this sweep (2,000 images; 0.28 and 0.26), so N* is not resolved and
d = 8 drops out; the CIFAR-10 sweep had N = 500 and 1,000 there. At d = 64 only one of the two seeds reaches the
threshold, at 44,276 of 45,000 images, so that point is the favourable seed alone and pulls the slope down.

## Amendment 1 (after the result above)

Stage `white_small`: the whitened inputs at d = 8 and 16 with N = 500 and 1,000, two seeds (8 runs), the sample
sizes the CIFAR-10 sweep had. This was decided after seeing the outcome, so the exponent it gives is reported next
to the registered one, not in its place.

### Outcome of amendment 1 (11 November 2026)

The eight added runs resolve d = 8 (test FVU 0.65/0.76 at N = 500, 0.46/0.45 at 1,000). Whitened exponents with them:

| threshold | whitened, registered rule | whitened, d reached by both seeds only | pixels |
|---|---|---|---|
| FVU 0.2 | 1.73 (d = 8-32) | 1.73 | 1.11 |
| FVU 0.3 | 1.56 (d = 8-64; d = 64 from one seed) | 1.80 (d = 8-32) | 1.20 |
| FVU 0.5 | 1.73 (d = 8-64) | 1.73 | 1.38 |

With d = 8 resolved, the whitened exponent at FVU 0.3 exceeds the pixel exponent by 0.36 under the registered rule
(0.60 without the d = 64 point that only one seed reaches). The registered outcome above stands as registered: the
prediction was not met with the sample sizes fixed in advance, and is met once the grid of the CIFAR-10 sweep is
used. On CIFAR-10 the same both-seeds fit gives 1.82 (whitened) against 1.23 (pixels).

## Outcome of stage 2 (interaction order), 11 November 2026

Four graphs, 200 epochs; test error 75.8% (pairwise) and 75.0% (three-body terms), one training seed each.
Share of the logit variance in interactions among exactly three blocks, mean over the four graphs:

| blocks | untrained | pairwise, trained | three-body, trained | trained - untrained | three-body - pairwise |
|---|---|---|---|---|---|
| 16 patches | 0.110 | 0.164 | 0.154 | +0.054 +- 0.002 | -0.009 +- 0.0004 |
| node groups, layer 1 | 0.071 | 0.131 | 0.115 | +0.060 +- 0.005 | -0.016 +- 0.006 |
| node groups, layer 2 | 0.037 | 0.080 | 0.082 | +0.044 +- 0.005 | +0.001 +- 0.007 |
| node groups, layer 3 | 0.012 | 0.006 | 0.007 | -0.007 +- 0.001 | +0.001 +- 0.0003 |

Both predictions are confirmed. Training raises the three-patch share on each of the four graphs (+0.052, +0.059,
+0.049, +0.054), and the network with three-body terms carries less, not more, than the pairwise one on each graph
(-0.009 to -0.010). CIFAR-10 gave 0.099 -> 0.154 and -0.008.

## Outcome of stage 3 (null check, descriptive), 11 November 2026

Four graphs, three training seeds, 200 epochs, 36 runs on one RTX 5090. Test error (%), mean over seeds:

| graph | pairwise | triangles | random triples |
|---|---|---|---|
| g27 | 75.69 | 75.72 | 75.41 |
| g28 | 76.11 | 75.23 | 75.27 |
| g5 | 75.68 | 75.55 | 75.19 |
| g7 | 75.83 | 75.58 | 75.67 |

Standard deviation of a run over seeds: 0.32 points. Paired differences over the four graphs:

| contrast | mean | 95% CI | t-test p |
|---|---|---|---|
| triangles - pairwise | -0.31 | [-0.93, +0.32] | 0.22 |
| random - pairwise | -0.44 | [-0.92, +0.03] | 0.06 |
| triangles - random | +0.14 | [-0.23, +0.51] | 0.33 |

No decision rule was registered for this stage. The placement makes no visible difference, as on CIFAR-10: triangles
are not better than random triples. The three-body networks are, however, a few tenths of a point better than the
pairwise ones in both variants (CIFAR-10, 24 graphs: -0.07 and -0.00), below the 0.5 points that the plan set as the
trigger for a registered test and not significant with four graphs, but not excluded either: the intervals reach
0.9 points. Whether networks with three-body terms gain on this data set at equal FLOPs is therefore open.

Seven of these runs were repeated on an Apple M4 Max (MPS) with the same seeds: the differences to the RTX 5090
runs are -0.42 to +1.40 points (mean +0.33), i.e. the same seed is not the same run on the two devices.
