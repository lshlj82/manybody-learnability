# K-SAT follow-up: four tests of the two-route reading

Written on 13 November 2026, before the sweeps below, after the outcome recorded in `docs/ksat_plan.md`: a pairwise
MLP needs n^2.93 samples for the three-spin part of a XORSAT teacher and n^2.51 for that of a K-SAT teacher on the
same groups, the K-SAT curve bends toward the exponent of its pair couplings (n^2.05), and N3 / N2 settles at about
7. The reading offered there, after seeing the data: the three-spin term can be reached directly, at the XORSAT price,
or through the pair couplings once these are learned, the second route being cheaper beyond n of about 40.

Four single runs at n = 16 were made to test the code before this was written (K-SAT, gated search over pairs and
triples, N = 4,000: 8 of 8 true triples, 10 open gates; fields + three-spin teacher, pairwise MLP, N = 2,000:
three-spin overlap 0.84). All teachers below are in `kbody/teacher.py`; all use the groups and literal signs of the
K-SAT teacher of the same realization, uniform spins, k = 3, m = n/2, noise 1% of the variance, three teacher
realizations, one training seed. N3 (N2) is the number of samples at which the overlap of the student with the
three-spin part (the pair couplings) of the teacher first exceeds 0.7.

## A. Overlaps during training (`--ksat_time`, 24 runs)

Pairwise MLP on XORSAT and K-SAT at a sample size above the threshold of both (n = 16: 4,000; 32: 16,000;
64: 128,000; 96: 256,000), the overlap with every order recorded every 50 steps on 4,000 test configurations.
t2 and t3: the steps at which the overlaps with the pair couplings and with the three-spin part first exceed 0.5.

- Predicted at n = 64 and 96, K-SAT: t3 > t2 in every run (the three-spin part rises after the pair couplings), and
  t3(K-SAT) < t3(XORSAT) for the same realization (the route through the pairs is the faster one).
- Predicted at n = 16 and 32: t3(K-SAT) / t3(XORSAT) between 0.67 and 1.5.
- Against the reading: t3(K-SAT) >= t3(XORSAT) at n = 64 and 96 in most runs.

A limit: the reading is about the number of samples and this test is about the training time at a fixed number of
samples; the two need not order the routes alike.

## B. One step removed (`--ksat_steps`, 396 runs)

`ksat13`: the fields and the three-spin terms of the clauses, without the pair couplings. `ksat23`: the pair
couplings and the three-spin terms, without the fields. Pairwise MLP, n = 16 ... 128, N = 250 ... 256,000.
Reference values at n = 96 from `docs/ksat_plan.md`: XORSAT 224,205, K-SAT 101,791.

- Predicted: without the pair couplings the three-spin part costs what it costs for XORSAT, N3(ksat13) > 168,000
  at n = 96 (three quarters of the XORSAT value) and an exponent above 2.7.
- Predicted: without the fields nothing changes, N3(ksat23) between 68,000 and 153,000 at n = 96 (within a factor
  1.5 of the K-SAT value) and an exponent below 2.7.
- Against the reading: N3(ksat13) < 150,000 at n = 96 (the fields alone help), or N3(ksat23) > 170,000.

The removal changes the share of the variance carried by the three-spin part (0.14 for ksat, 0.23 for ksat13, 0.25
for ksat23), which may shift N3 by itself; the prediction ignores this.

## C. Weight of the lower-order terms (`--ksat_weight`, 594 runs)

`ksatw0.25`, `ksatw0.5`, `ksatw2`: the terms below order three multiplied by w (w = 0 is XORSAT, w = 1 is K-SAT).

- Predicted, with less confidence than A and B: N3 at n = 96 falls monotonically from w = 0 (224,205) through
  w = 0.25 and 0.5 to w = 1 (101,791), because weaker pair couplings take more samples to learn and the route
  through them opens later. No prediction for w = 2.
- Reported: N2, N3 / N2 and the local exponents for each w.

## D. The gated search (`--ksat_search`, 180 runs)

The gated search over all pairs and all triples (`gated23_long`) on XORSAT and K-SAT, n = 16, 32, 64,
N = 250 ... 128,000. Nc: the number of samples at which the search keeps half of the true triples.

- Predicted: the search finds the true triples on both teachers (recall 1 at the largest N), and on the K-SAT
  teacher it needs *more* samples, Nc(K-SAT) / Nc(XORSAT) between 3 and 15. A gate opens when the gain of its unit,
  proportional to N J^2, exceeds the penalty, and the three-spin couplings of the K-SAT teacher carry only about a
  seventh of the variance: the lower-order terms mark the groups for the eye, but the search as built does not use
  them.
- Against this: a ratio below 2 (the lower-order terms guide the search) or above 20.

A known feature of the search limits this test: where the MLP of the student can learn the teacher by itself (small
n, large N) the gates close again, so Nc is the first crossing and the recall at the largest N may be zero.

This corrects an expectation stated informally before the plan was written, that the search would be cheaper on the
K-SAT teacher.

## Outcome (14 November 2026)

All four sweeps ran on node26 (1,194 runs); `python tools/ksat_followup_analysis.py --dir docs/data`.

**A, confirmed.** t3 > t2 in all twelve K-SAT runs (t2 = 50 to 300 steps, t3 = 100 to 6,150). At n = 64 the
three-spin part of the K-SAT teacher is learned in 0.70, 0.55 and 0.62 of the steps it takes on the XORSAT teacher
of the same realization, at n = 96 in 0.35, 0.19 and 0.23. At n = 16 and 32 the ratio is 1.0 to 1.5, inside the
predicted range (1.50 twice, on its edge).

**B, confirmed.** Pairwise MLP, N3 at n = 96 and exponent over n = 16 ... 96 or 128:

| teacher | N3 at n = 96 | exponent |
|---|---|---|
| XORSAT (three-spin terms only) | 224,205 | 2.93 |
| ksat13 (fields + three-spin) | 207,319 | 2.83 |
| ksat23 (pairs + three-spin) | 101,434 | 2.53 |
| K-SAT (fields + pairs + three-spin) | 101,791 | 2.51 |

The fields do nothing and the pair couplings do everything: without them the cost is that of XORSAT (also beyond
256,000 at n = 128), with them that of K-SAT at every size.

**C, confirmed as registered, and the reading behind it corrected.** N3 at n = 96 for w = 0, 0.25, 0.5, 1:
224,205, 109,459, 105,435, 101,791, monotonic. But almost the whole gain is there at w = 0.25, where the pair
couplings themselves are costly (N2 = 65,326 at n = 96, exponent 3.1, against 14,717 and 2.05 at w = 1), so that
N3 / N2 is 1.7 at w = 0.25, 4.4 at w = 0.5 and 6.9 at w = 1. The statement of `docs/ksat_plan.md` that the
three-spin part costs "about 7 times the pair couplings" is therefore a coincidence of w = 1 and not a law: N3
depends on whether pair couplings are present on the groups and hardly on their weight or on N2 as defined by the
overlap 0.7. A partial overlap with weak pair couplings seems to suffice to open the route (not tested). At w = 2
(no prediction) N3 is larger again, 134,986 at n = 96 and beyond 229,000 at n = 128, exponent 2.7; the three-spin
part then carries a smaller share of the variance.

**D, not settled; the registered statistic is unreliable.** By the registered statistic Nc(K-SAT) / Nc(XORSAT) is
4.4 at n = 64 (realizations 6.0 and 3.3), inside the predicted range. That statistic counts a true triple as kept
also in runs where the gates had not closed at all (for example 36,462 open gates at n = 64, N = 2,000), so it is
not a clean measure of selection. By the overlap with the three-spin part (0.7) the thresholds are

| n | XORSAT | K-SAT | ratio |
|---|---|---|---|
| 16 | 1,164 | 1,003 | 0.9 |
| 32 | 3,486 | 6,479 | 1.9 |
| 64 | 6,483 | 16,250 | 2.5 |

and a clean selection (all true triples, few false gates) first appears at N = 8,000 for XORSAT and 16,000 for
K-SAT at n = 64. The search does need more samples on the K-SAT teacher, as predicted against the earlier informal
expectation, but by a factor of about 2 to 2.5 and not 3 to 15; the ratio grows with n. At the largest N the recall
is 32 of 32 at n = 64 on both teachers (K-SAT: about 125 open gates, the 32 triples and their pairs), 11 to 15 of
16 for K-SAT at n = 32, and 0 at n = 16 on both, where the MLP of the student learns the teacher and the gates
close, the feature noted above.

**In sum.** The route through the pair couplings is real: the pair couplings are learned first, the three-spin
part then comes faster than on XORSAT, and removing the pair couplings, not the fields, restores the XORSAT cost.
What is not established is the law of that route: its cost is not a fixed multiple of N2, and the exponent of N3
on K-SAT (2.5 up to n = 128) has not reached that of the pair couplings (2.05).

## E. Larger systems (`--ksat_large`, 54 runs; written on 14 November 2026, before the runs)

Pairwise MLP on the K-SAT teacher at n = 128, 192, 256, N = 32,000 ... 1,024,000, three realizations. Open after
A to D: does the exponent of N3 go on falling toward that of the pair couplings (2.05), or does it stay near 2.5?
The local exponents so far: 3.1, 2.4, 2.4, 2.1, 2.3 between n = 16, 32, 48, 64, 96, 128.

- Predicted: the exponent of N3 between n = 128 and n = 256, from this sweep alone, is below 2.3, and N3 at
  n = 128 agrees with the earlier 197,019 within a factor 1.25.
- Against the reading: an exponent of 2.6 or more (the curve straightens again at the XORSAT slope).
- No prediction for N3 / N2. If N3 exceeds 1,024,000 at n = 256 the test is undecided.

Only a single run at n = 256, N = 32,000 was made before this was written, to test the code (overlap with the
three-spin part 0.002).

    python tools/kbody_sweep.py --ksat_large --jobs 6      # result: checkpoint/kbody/ksat_large.csv

### Outcome of E (14 November 2026)

54 runs on the Mac (1.4 hours of run time in all); `python tools/ksat_followup_analysis.py --dir docs/data`.

| n | N3 | N2 | N3 / N2 |
|---|---|---|---|
| 128 (earlier sweep) | 197,019 | 26,724 | 7.4 |
| 128 | 195,475 | 25,835 | 7.6 |
| 192 | 734,348 | 63,773 | 11.5 |
| 256 | > 1,024,000 | 134,054 | > 7.6 |

**Not confirmed.** N3 at n = 128 is reproduced (within 1%). But the curve does not go on bending: the exponent of
N3 is 3.3 between n = 128 and 192, and between n = 128 and 256 it is above 2.39 (the overlap with the three-spin
part is 0.08, 0.09 and 0.02 at n = 256 with 1,024,000 samples). By the rule written above the test is undecided,
since n = 256 was not reached; the bound alone excludes the predicted value (below 2.3), and the step to n = 192
lies in the range named as against the reading. Over n = 16 ... 192 the exponent is 2.55, and the local exponents
of 2.1 to 2.3 between n = 48 and 128 were a passing feature. The pair couplings also steepen (2.6 between n = 192
and 256, 2.12 overall).

A caution about the largest size: at n = 256 the overlap with the pair couplings stays at 0.91 with 1,024,000
samples, eight times N2, where it reaches 0.98 to 1.0 at n = 128 and 192. The training budget (50 passes over the data) may no longer
suffice there, so part of the steepening at n = 256 may be a limit of the
optimization and not of the samples. This was not tested.

**Where the K-SAT question stands.** Supported: the pair couplings are learned first; with them on the groups the
three-spin part costs less than for XORSAT (a factor 2.2 at n = 96) and is learned faster; the fields play no part.
Not supported: a cost that is a fixed multiple of that of the pair couplings (test C), and an exponent that falls to
that of the pair couplings (test E). Whether K-SAT and XORSAT differ in the exponent at all, or by a factor that
saturates, cannot be told without XORSAT at n = 192 and beyond, which needs more than 1,024,000 samples.

## F. Decoy pairs (`--ksat_decoy`, 198 runs; written on 15 November 2026, before the runs)

Test B showed that the gain of the K-SAT teacher comes from its pair couplings. It did not show why. Two accounts:
the pair couplings *guide* the learner (hidden units that have found a pair of a group are one spin away from the
triple; this needs the pairs to lie on the groups, the downward closure of a simplicial complex), or they only
*remove variance* (once learned, the pair part no longer acts as noise on the three-spin part; any pairs would do).

`ksatd`: the K-SAT teacher with the three pair couplings of every clause moved, with their signs, to a decoy triple
of spins that shares at most one spin with any group. Fields and three-spin couplings stay on the groups; the
shares of the variance are unchanged (0.43, 0.43, 0.15 at n = 32). Pairwise MLP, n = 16 ... 128,
N = 250 ... 256,000, three realizations. Reference values at n = 96: XORSAT 224,205, K-SAT 101,791.

- Predicted (guidance): N3(ksatd) > 168,000 at n = 96, three quarters of the XORSAT value, and an exponent above
  2.7 over n = 16 ... 96.
- Against (removal of variance): N3(ksatd) between 68,000 and 153,000 at n = 96, within a factor 1.5 of K-SAT.
- Between 153,000 and 168,000: undecided. N2 of the decoy pairs is expected to equal that of K-SAT within a factor
  1.5 at every size (a check of the teacher, not a test).

One run was made before this was written, to test the code (n = 32, N = 8,000: overlap with the three-spin part
0.38, where XORSAT and K-SAT do not differ).

## G. Training budget at n = 256 (`--ksat_budget`, 9 runs; written on 15 November 2026, before the runs)

In test E the overlap with the pair couplings stayed at 0.91 at n = 256 with 1,024,000 samples. `pairwise_x4_long_x4`
is the same student with four times the training steps. K-SAT teacher, n = 256, N = 256,000, 512,000, 1,024,000.

- Predicted: the overlap with the pair couplings exceeds 0.97 at N = 1,024,000 in all three realizations (the
  budget did limit the pairs), and the overlap with the three-spin part at N = 1,024,000 stays below 0.7 in at
  least two of three (the steepening of test E is not an effect of the budget). The second part is held with low
  confidence.
- If the three-spin overlap exceeds 0.7 in two of three, N3 at n = 256 is below 1,024,000, the exponent between
  n = 128 and 256 is below 2.39, and test E must be repeated with the longer training at every size.

    python tools/kbody_sweep.py --ksat_decoy --jobs 8
    python tools/kbody_sweep.py --ksat_budget --jobs 8

### Outcome of F and G (15 November 2026)

207 runs on the Mac; `python tools/ksat_followup_analysis.py --dir docs/data`.

**F, confirmed, and more strongly than predicted.** N3 of the pairwise MLP:

| n | XORSAT | decoy pairs | K-SAT |
|---|---|---|---|
| 16 | 1,195 | 1,890 | 983 |
| 32 | 8,260 | 14,613 | 8,302 |
| 48 | 25,355 | 47,514 | 21,900 |
| 64 | 68,747 | 118,774 | 43,546 |
| 96 | 224,205 | > 256,000 | 101,791 |
| exponent | 2.93 | 2.97 | 2.51 |

With the pair couplings moved off the groups the three-spin part does not become cheaper than for XORSAT; it costs
1.6 to 1.9 times *more* at n = 16 ... 64, and 2.7 times the K-SAT value at n = 64, with the exponent of XORSAT.
The decoy pairs themselves are learned exactly as the pairs of K-SAT (N2 = 13,723 against 14,717 at n = 96, exponent
2.06 against 2.05). So the gain of the K-SAT teacher is not a removal of variance: pair couplings help only when
they lie on the groups, and elsewhere they are a burden. (The extra cost over XORSAT was not predicted; the
three-spin part holds 0.15 of the variance in the decoy teacher and all of it in XORSAT, which may account for it.)

**G, not as predicted; the training budget does limit n = 256.** With four times the steps, at N = 1,024,000:
the overlap with the pair couplings rises from 0.91, 0.91, 0.89 to 0.95, 0.93, 0.95 (predicted: above 0.97), and
the overlap with the three-spin part from 0.08, 0.09, 0.02 to 0.35, 0.31, 0.43 (below 0.7 in three of three, as
predicted, but no longer near zero). At N = 256,000 and 512,000 the longer training changes nothing. The
three-spin part at n = 256 is therefore in the middle of being learned at 1,024,000 samples, and how far it gets
depends on the training time. The statement of test E that it "was not learned from 1,024,000 samples" holds for
the standard budget only, the bound on the exponent between n = 128 and 256 (above 2.39) is not established, and
the value at n = 192 (734,348) may be affected in the same way. The scaling beyond n = 128 has to be measured again
with a budget that is shown to suffice at each size.

## H. Which training budget suffices (`--ksat_budget2`, 108 runs; written on 15 November 2026, before the runs)

Test G showed that at n = 256 the result depends on the length of training. Before any scaling law beyond n = 128
is measured, the budget must be shown to suffice at each size. Pairwise MLP on the K-SAT teacher with 1, 4, and 16
times the standard number of steps (`pairwise_x4_long`, `_x4`, `_x16`; 50, 200, and 800 passes over the data), three
realizations, three sample sizes around the threshold at each size: n = 96 (64,000 ... 256,000), 128 (128,000 ...
512,000), 192 (256,000 ... 1,024,000), 256 (512,000 ... 2,048,000).

Rule: a budget b suffices at size n if N3(b) / N3(4b) < 1.25, both thresholds being inside the grid.

- Predicted with confidence: the standard budget suffices at n = 96 and 128 (N3 within a factor 1.25 for 1, 4, and
  16 times the steps, and equal to the earlier 101,791 and 197,019 within 1.25).
- Predicted with moderate confidence: it does not suffice at n = 192, where four times the steps lower N3 below
  590,000 (from 734,348).
- Predicted with low confidence: at n = 256, N3 with 16 times the steps lies below 2,048,000, and four times the
  steps are not yet sufficient there.
- Reported without prediction: the exponent of N3 between n = 128 and 256 at the largest budget, if that budget
  suffices by the rule at both sizes. An exponent below 2.5 would revive the bending of the K-SAT curve; 2.9 or more
  would mean that the gain over XORSAT is lost in large systems or is a constant factor.

No run was made before this was written; the teachers and students are those of tests E and G.

    python tools/kbody_sweep.py --ksat_budget2 --jobs 8

### Outcome of H (16 November 2026)

108 runs on the Mac (47 hours of run time, 5.5 hours of wall time with 8 jobs).

N3 of the pairwise MLP on the K-SAT teacher (geometric mean over three realizations; the grid is in factors of two,
so each value is known only to within its interval):

| n | steps x1 | steps x4 | steps x16 | x1 / x4 | x4 / x16 |
|---|---|---|---|---|---|
| 96 | 102,273 | 98,201 | 92,301 | 1.04 | 1.06 |
| 128 | 195,475 | < 145,917 | < 128,000 | > 1.3 | |
| 192 | 734,348 | 414,017 | 366,377 | 1.77 | 1.13 |
| 256 | > 2,004,799 | 1,479,134 | 822,743 | > 1.4 | 1.80 |

- n = 96: the standard budget suffices, as predicted (and N3 agrees with the earlier 101,791).
- n = 128: **not as predicted.** With 128,000 samples the overlap with the three-spin part is 0.28, 0.20, 0.21 at
  the standard budget, 0.33, 0.97, 0.74 with four times the steps and 0.97, 0.99, 1.01 with sixteen times. The
  standard budget does not suffice at n = 128, and N3 at the larger budgets lies below the grid.
- n = 192: as predicted, the standard budget does not suffice and four times the steps lower N3 below 590,000
  (414,017); by the rule four times the steps suffice there.
- n = 256: as predicted, N3 with sixteen times the steps is below 2,048,000 (822,743) and four times the steps do
  not suffice. Whether sixteen times suffice is not known.
- The exponent between n = 128 and 256 is not reported: the largest budget is not shown to suffice at either size.

What this changes. Where the three-spin part is not learned, the error on the training samples is as large as on
the test samples (0.12 to 0.16 against 0.18 to 0.23 at n = 256), so the network is not overfitting; it has not
found the term at all in the time given. The threshold in samples therefore depends on the training time, more so
the larger the system, and longer training replaces samples. All values of N3 at n >= 128 in the earlier tests,
for XORSAT and K-SAT alike, were measured at the standard budget and are upper bounds; the exponents fitted through
them (2.9 and 2.5) may be too large, and the steepening of test E was an effect of the budget. Not affected: the
comparisons at n <= 96 (tests B, C, and F at n <= 96) as far as K-SAT is concerned; whether the standard budget
suffices for XORSAT at these sizes has not been tested.

Next. (1) The same check for the XORSAT teacher at n = 32 ... 96, on a finer grid. (2) A protocol that does not
depend on a budget: training on fresh samples at every step (one pass), where the number of samples and the
training time are the same quantity, as in the theory of online gradient descent.

## I. Training budget for the XORSAT teacher (`--xorsat_budget`, 180 runs; written on 16 November 2026, before the runs)

Test H showed that the standard budget is too short for the K-SAT teacher from n = 128 on. The exponent of the
pairwise MLP on the XORSAT (hypergraph) teacher, about n^2.9 for three-spin couplings, was measured at the standard
budget at n = 16 ... 96 and is a main result of the parent study. Pairwise MLP on the XORSAT teacher, n = 32, 48, 64,
96, with 1, 4, and 16 times the steps, three realizations, five sample sizes in factors of sqrt(2) around the known
thresholds (8,260, 25,355, 68,747, 224,205).

- Predicted with moderate confidence: the standard budget suffices at n = 32, 48, and 64 (N3 falls by less than a
  factor 1.25 from 1 to 16 times the steps).
- Predicted with low confidence: it suffices at n = 96 as well.
- Predicted with moderate confidence: the exponent of N3 over n = 32 ... 96 with sixteen times the steps is above
  2.6. An exponent below 2.4 would mean that the power k - 1 of the parent study depends on the training budget and
  would have to be stated for a fixed budget.

No run was made before this was written.

    python tools/kbody_sweep.py --xorsat_budget --jobs 8

### Outcome of I (16 November 2026)

180 runs on the Mac with 12 jobs.

| n | steps x1 | steps x4 | steps x16 | x1 / x4 | x4 / x16 |
|---|---|---|---|---|---|
| 32 | 8,181 | 8,084 | 8,044 | 1.01 | 1.00 |
| 48 | 26,745 | 25,153 | 25,612 | 1.06 | 0.98 |
| 64 | 65,106 | 56,639 | 54,482 | 1.15 | 1.04 |
| 96 | 231,221 | 162,639 | 159,174 | 1.42 | 1.02 |
| exponent | 3.04 | 2.74 | 2.71 | | |

- n = 32, 48, 64: the standard budget suffices by the rule, as predicted (at n = 64 the threshold still falls by a
  factor 1.19 from 1 to 16 times the steps).
- n = 96: **not as predicted** (low confidence): the standard budget does not suffice (1.42); four times the steps do.
- The exponent with sixteen times the steps is 2.71, above 2.6 as predicted, and four and sixteen times the steps
  agree at every size, so these values are converged in the training time.

The power law of the pairwise MLP on the XORSAT teacher is therefore not an effect of the budget, but its exponent
at converged training is 2.7 over n = 32 ... 96, where the standard budget gives 3.0 over the same sizes. With
converged training at n = 96 the K-SAT teacher needs 92,301 samples and the XORSAT teacher 159,174, a factor 1.7
where the standard budget gave 2.2.

## Commands

    for p in ksat_time ksat_steps ksat_weight ksat_search; do python tools/kbody_sweep.py --$p --jobs 24; done
    python tools/ksat_followup_analysis.py

Results: `checkpoint/kbody/ksat_steps.csv`, `ksat_weight.csv`, `ksat_search.csv`, `ksat_time.csv` and the
trajectories in `checkpoint/kbody/ksat_time/`.
