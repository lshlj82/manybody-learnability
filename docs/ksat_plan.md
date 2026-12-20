# Pilot: K-SAT against XORSAT teachers (does a lower-order trace make the groups cheap for a pairwise learner?)

Written on 13 November 2026, before the pilot sweep; four single runs at n = 16 had been made to time the code
(K-SAT teacher, pairwise MLP: three-spin overlap 0.89 at N = 2,000 and 1.01 at N = 32,000).

## Idea

The hypergraph teacher of the paper is the energy of a random k-XORSAT instance (a diluted k-spin model): every term
is a parity of k spins, uncorrelated with every function of fewer spins. A random k-SAT formula on the *same* groups
has an energy (the number of violated clauses) whose every clause expands into terms of all orders,

    prod_a (1 - s_a sigma_a) / 2 = 2^-k sum_{S subset g} (-1)^|S| prod_{a in S} s_a sigma_a ,

for k = 3 three fields, three pair couplings and one three-spin coupling of equal magnitude. The clause therefore
leaves traces at first and second order that point to its group, as in the simplicial teacher of the paper, but with
the weights fixed by the logic and not chosen by us.

## Prediction

The criterion of the paper (the cost of a missing form is high where nothing of lower order stands in for the
groups) predicts that a pairwise MLP learns the three-spin part of the K-SAT teacher with far fewer samples than that
of the XORSAT teacher on the same groups, and that the difference grows with n: for XORSAT the samples needed grow as
n^(k-1) (n^2.9 measured for k = 3); for K-SAT the growth should be close to linear in n, like that of the units on the
true groups. Units on the true groups should need about the same for both teachers.

Refuted if the samples at which the MLP's overlap with the three-spin part reaches 0.7 grow with n as steeply for
K-SAT as for XORSAT (exponents within 0.5 of each other).

## Measurement

Teachers `xorsat` and `ksat` (`kbody/teacher.py`), same seed, hence the same groups; m = n/2, k = 3, uniform spins
(T -> infinity), noise 1% of the variance. Students `pairwise_x4_long` and `oracle`. For every run the test FVU and
the overlap of the student with each order d of the teacher, ov_d = <f y_d> / <y_d^2> on 10,000 test configurations
(1: that part is learned; 0: not). N3 is the number of samples at which ov_3 first exceeds 0.7, interpolated in
log N. The three-spin part carries all of the variance of the XORSAT teacher and about 1/7 of that of the K-SAT
teacher, so the FVU is not comparable between the teachers and N3 is the quantity compared.

Pilot: n = 16, 32, 64, N = 250 ... 64,000 in factors of 2, one training seed, one teacher realization.

    python tools/kbody_sweep.py --teachers xorsat ksat --students pairwise_x4_long oracle --n 16 32 64 \
        --N 250 500 1000 2000 4000 8000 16000 32000 64000 --seeds 1 --out docs/data/ksat_pilot.csv
    python tools/ksat_analysis.py docs/data/ksat_pilot.csv

## Outcome of the pilot (13 November 2026)

108 runs (`docs/data/ksat_pilot.csv`). Samples N3 at which the overlap with the three-spin part exceeds 0.7:

| student | teacher | n = 16 | n = 32 | n = 64 | exponent |
|---|---|---|---|---|---|
| units on the true groups | XORSAT | 377 | 717 | 1,370 | 0.93 |
| units on the true groups | K-SAT | 309 | 869 | 1,553 | 1.16 |
| pairwise MLP | XORSAT | 1,226 | 8,943 | > 64,000 (overlap 0.63 there) | 2.87 (two sizes) |
| pairwise MLP | K-SAT | 1,264 | 9,134 | 46,093 | 2.59 |

**The prediction is not confirmed.** Up to n = 32 the pairwise MLP needs the same number of samples for the
three-spin part of the K-SAT teacher as for that of the XORSAT teacher (within 3%), and the exponents differ by about
0.3, less than the 0.5 of the rule above: the lower-order terms of the clauses, which mark the groups, do not make
their three-spin terms cheap for a pairwise learner. At n = 64 a difference appears (overlap 0.42 against 0.00 at
N = 32,000 and 0.95 against 0.63 at N = 64,000, a factor of about 1.5 in samples), so the exponents may separate at
larger sizes; one training seed, one teacher realization and three sizes cannot decide this.

The K-SAT teacher is learned in the order of its terms: at n = 64 the fields are learned from about 500 samples, the
pair couplings by about 16,000 (overlap 0.86), and the three-spin part only after them. The units on the true groups
need about the same for both teachers, as predicted.

Reading: a lower-order term at the same place is not a proxy. In the paper a pairwise learner gains where
correlations among the inputs make a pairwise function *predict* the three-body term (the ordered oscillators with a
pairwise coupling); here the inputs are independent, the terms of different order are orthogonal, and the pair terms
predict nothing of the three-spin term. What the lower orders do provide is the location of the groups, which helps
a learner that has units to place (the search, or units on the triangles of the estimated pair couplings), not one
that lacks them.

Next: sizes up to n = 128, N up to 256,000 and three teacher realizations (`python tools/kbody_sweep.py --ksat`).

## Outcome of the larger sweep (13 November 2026)

792 runs on one machine (CPU, 24 at a time; `docs/data/ksat.csv`): n = 16 ... 128, N = 250 ... 256,000, three teacher
realizations, one training seed. `python tools/ksat_analysis.py docs/data/ksat.csv`; geometric means over the
realizations of the samples at which the overlap exceeds 0.7:

| n | 16 | 32 | 48 | 64 | 96 | 128 | exponent |
|---|---|---|---|---|---|---|---|
| units on the true groups, XORSAT, N3 | 379 | 730 | 1,082 | 1,434 | 2,100 | 2,552 | 0.93 |
| units on the true groups, K-SAT, N3 | < 269 | 758 | 1,083 | 1,438 | 1,937 | 2,411 | 0.84 |
| pairwise MLP, XORSAT, N3 | 1,195 | 8,260 | 25,355 | 68,747 | 224,205 | > 256,000 | 2.93 (2.88, 2.91, 3.00) |
| pairwise MLP, K-SAT, N3 | 983 | 8,302 | 21,900 | 43,546 | 101,791 | 197,019 | 2.51 (2.41, 2.54, 2.59) |
| pairwise MLP, K-SAT, N2 (pair couplings) | < 291 | 1,567 | 3,475 | 6,150 | 14,717 | 26,724 | 2.05 (2.20, 2.04, 2.07) |
| N3(XORSAT) / N3(K-SAT), MLP | 1.2 | 1.0 | 1.2 | 1.6 | 2.2 | > 1.3 | |

By the rule fixed above the prediction remains unconfirmed: the two exponents of the pairwise MLP differ by 0.42 (0.37
to 0.47 in the three realizations), less than 0.5, and nothing like the linear growth predicted. But the difference
is the same in every realization and the two teachers separate steadily beyond n = 32.

Not planned, seen in the data: the K-SAT curve bends. Its local exponent falls from 3.1 (n = 16 to 32) to 2.2-2.3
(n = 64 to 128), while that of XORSAT does not fall (2.8, 2.8, 3.5 and 2.9 between successive sizes); and the ratio N3 / N2 for the K-SAT teacher settles at about
7 (5.3, 6.3, 7.1, 6.9, 7.4 for n = 32 ... 128). This is what two routes to the three-spin term would give: the direct
one, which costs the same as for XORSAT (about n^2.9), and one through the pair couplings, which costs a constant
multiple (about 7) of the samples needed for the pairs (n^2.05). The first is cheaper for small systems, the second
beyond n of about 40. Read this way, the lower-order terms of a clause lower the exponent of a pairwise learner by
about one, from that of order three to that of order two, and do not remove it: the units on the true groups need
n^0.9 for both teachers, 80 times fewer samples than the MLP at n = 128. (Corrected by `docs/ksat_followup.md`: the route through the
pair couplings is supported, the constant multiple is not.) This reading is post hoc and rests on one
sweep; a direct test would follow the pair and three-spin overlaps of single runs in time, and vary the weight of the
pair terms.
