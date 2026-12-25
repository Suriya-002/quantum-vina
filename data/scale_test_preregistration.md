# Pre-registration: hardware test of the cost witness on paths of 20 to 40 qubits

Suriya Narayanan Rajavel (ORCID 0009-0003-2590-0099), independent researcher, San Jose, California.
Written on 24 December 2026, before any job of this test was submitted. Third pre-registered hardware test of the
Quantum-Vina study (https://github.com/Suriya-002/quantum-vina). The second test (part A: the cost witness at 14 to 22
qubits; part B: the penalty-load criterion for the mode at 9 to 12 qubits) ran on 23 and 24 December 2026.

## Summary

When a constraint is written as a penalty in the quantum approximate optimization algorithm (QAOA), a penalty that is too
small leaves the ground state infeasible. Any sample whose cost lies below the best feasible cost C* proves this, since
only a too-small penalty allows such a string (the cost witness). In the December test every hardware run on paths of 14
to 22 qubits held a witness. This test asks the same question on larger paths, where C* still follows exactly from dynamic
programming and the depth-one output is exactly a tensor chain of bond dimension 2, and where uniformly random strings
essentially never land below C*. Which sizes and penalty ratios run was fixed before any job by a go rule applied to a
simulated map of 360 cases (scripts/path_scale.py, data/path_scale.csv). The test runs 6 graphs on ibm_fez and ibm_kingston: 12 jobs of 16,384 shots. If the witness carries over, every run holds a witness string, where uniformly random strings would give about 0.44 detecting runs in 12. Graphs, angles, C*, uniform-sampling thresholds and decision rules are fixed in scale_test_plan.json (sha256 of its hashed part: 1f28453ede508d32b57e54bc5b7e32c7011f0666b9257b910d785788b105dbbb).

## Background

The problem is the penalty form C(x) = -sum_i w_i x_i + P sum_(i,j) conflict x_i x_j over n binary variables, a weighted
independent-set problem on the conflict graph, with P = r max_i w_i. Here the conflict graph is a path (conflicts between
neighbours only). The penalty is too small when the lowest cost is reached by an infeasible string; the witness set L is
the set of strings below C*, empty exactly when the penalty is large enough. On a path, C* = -W* with W* the maximum
weight of a conflict-free set, found by dynamic programming in linear time, so a shot is scored as a witness from its
own cost; L need not be listed. The probability that one uniformly random string lands in L is bracketed exactly by
dynamic programming over the cost in steps of 1e-4, and the depth-one output probability of L is estimated from 10^6
exact samples of the bond-2 tensor chain. A path fits the heavy-hex lattice of the Heron processors without swap gates at
any length.

## Question and hypotheses

On IBM Heron hardware, does the cost witness appear in depth-one QAOA samples on paths of 20 to 40 qubits, where uniformly random strings would almost never produce it?

- Unit: one job: one graph on one device, 16,384 shots, SamplerV2 defaults (no dynamical decoupling, no twirling), circuit transpiled at submission with optimization level 3 and seed_transpiler 2026; the circuit is that of witness_test.qaoa_circuit with the plan's conflict order, which applies the cost layer as two layers of commuting RZZ gates, first the conflicts (0,1), (2,3), ... and then (1,2), (3,4), ..., so that the circuit depth does not grow with n (the December test applied them one conflict after another).
- Witness: a shot is a witness when the cost of its string, C(x) = -sum_i w_i x_i + P sum_i x_i x_{i+1} with the plan's weights and penalty, lies below the plan's best feasible cost C* (relative tolerance 1e-9).
- A, detection: at least one of the run's shots is a witness.
- B, beats uniform: the run's number of witness shots K is at least k*, the smallest count that 16,384 uniformly random strings reach with probability at most 0.001, computed with the upper end of the exact bracket of the uniform probability (uniform_kstar in the plan).
- Test 1. Against uniform sampling, detection: the number of runs with A is compared with the number expected if every shot were a uniformly random string (per-run probability uniform_p_detect, from the upper end of the bracket); one-sided Poisson-binomial p-value; the hardware beats uniform sampling at p <= 0.001.
- Test 2. Against uniform sampling, per run: under uniform sampling each run meets B with probability at most 0.001, so the number of runs with B is compared with a binomial(runs, 0.001); one-sided p-value; reported with the count of runs meeting B.
- Prediction: every run meets A and B. Secondary: the pre-run check's per-run probabilities of A and B from the calibration in force (F = (1 - e_cz)^n_cz (1 - e_ro)^n with the transpiled CZ count; q = F p(L) + (1 - F) u), and the same with F scaled by 0.67, written to scale_test_predictions.json and pushed before any job runs; the prediction agrees when the observed count lies in the central 95% interval of its Poisson-binomial distribution. Also reported: K against 16,384 q per run, and their ratio.

## Design

Map: scripts/path_scale.py (20 draws per size and ratio, 10^6 exact samples per case); file data/path_scale.csv (sha256 with LF line ends: 5fab5496972aad77472b548d523bfda2edb789b20f2d42c9d617cb01d1275f35). Weights:
relative node weights of the two executed docking graphs (2BM2 job d95ti2otcv6s73dj4f7g, 1HSG job d96imekqp3as739qlehg), 22 values, drawn with replacement. Angles: grid rule of the paper (first minimum of the closed-form depth-one expected cost on a 32 x 32 grid). Seed 20261228: the weights of draw k of size n are the k-th draw of numpy
default_rng([seed, n]).choice(pool, n).

Circuit: H on every qubit, RZ(2 gamma h_i), the cost layer as two layers of commuting RZZ gates (first the conflicts
(0,1), (2,3), ..., then (1,2), (3,4), ...), RX(2 beta) and measurement: witness_test.qaoa_circuit with the plan's
conflict order. The transpiled depth therefore does not grow with n: on the fake ibm_fez and ibm_kingston backends of
qiskit_ibm_runtime it is 22 or 23 at 20 to 40 qubits, against 141 to 319 when the conflicts are applied one after
another, as in the December test; the CZ count is the same, two per conflict. This order was adopted after an
internal review of a draft of this plan, before the plan was committed; the draft's graphs, angles, C*, thresholds
and rules are unchanged.

Go rule. A cell (size n, ratio r) of the map passes when the median over its draws of the predicted chance of at least one witness shot in 16,384 shots is at least 0.9, with q = F p(L) + (1 - F) u, F = 0.67 (1 - 0.0024)^(2(n - 1)) (1 - 0.0107)^n, p(L) the map's sampled estimate and u the upper end of its uniform bracket. Cells that repeat the December test (r = 0.5 at 14 to 22 nodes) are left out. In each passing cell, draws are taken in order and the first 2 with an infeasible ground state, a predicted chance of at least 0.9 of their own and a uniform-sampling detection chance below 0.5 are kept; a cell with fewer such draws is dropped. At most 16 jobs (2 graphs per cell, 2 devices); if more cells pass, the largest sizes go first, then the lower ratio. The rule uses the simulated map only, never hardware output.

| Nodes | r | Draws | Median chance of a witness | Passes |
| --- | --- | --- | --- | --- |
| 20 | 0.25 | 20 | 1.000 | yes |
| 20 | 0.5 | 20 | 1.000 | no (repeats the December test) |
| 20 | 0.75 | 20 | 1.000 | yes |
| 30 | 0.25 | 20 | 1.000 | yes |
| 30 | 0.5 | 20 | 1.000 | yes |
| 30 | 0.75 | 20 | 0.366 | no |
| 40 | 0.25 | 20 | 1.000 | yes |
| 40 | 0.5 | 20 | 1.000 | yes |
| 40 | 0.75 | 20 | 0.035 | no |
| 60 | 0.25 | 20 | 1.000 | yes |
| 60 | 0.5 | 20 | 0.663 | no |
| 60 | 0.75 | 20 | 0.000 | no |
| 80 | 0.25 | 20 | 1.000 | yes |
| 80 | 0.5 | 20 | 0.098 | no |
| 80 | 0.75 | 20 | 0.000 | no |
| 100 | 0.25 | 20 | 1.000 | yes |
| 100 | 0.5 | 20 | 0.017 | no |
| 100 | 0.75 | 20 | 0.000 | no |

Passing cells at r = 0.25 have no draw with a uniform-sampling detection chance below 0.5 (random strings land below C*
there too), so the selection drops them. The selected graphs, largest first:

| Graph | Nodes | r | Load | C* | p(L), noiseless | Uniform, one string (upper) | k* | Uniform detection, 16,384 shots |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| path40-d0-r0.5 | 40 | 0.5 | 1.26 | -16.4264 | 0.00681 | 2.68e-07 | 2 | 0.0044 |
| path40-d1-r0.5 | 40 | 0.5 | 1.25 | -16.2280 | 0.01426 | 1.01e-06 | 2 | 0.0165 |
| path30-d0-r0.5 | 30 | 0.5 | 1.17 | -13.0436 | 0.01367 | 5.54e-06 | 3 | 0.0868 |
| path30-d1-r0.5 | 30 | 0.5 | 1.49 | -10.7881 | 0.00315 | 3.95e-07 | 2 | 0.0064 |
| path20-d0-r0.75 | 20 | 0.75 | 1.69 | -8.7121 | 0.00150 | 3.81e-06 | 3 | 0.0606 |
| path20-d1-r0.75 | 20 | 0.75 | 1.78 | -8.5951 | 0.00222 | 2.86e-06 | 3 | 0.0458 |

## Predictions

Design prediction (go rule): F = 0.67 (1 - 0.0024)^(2(n - 1)) (1 - 0.0107)^n gives every graph a chance above 0.99 of at
least one witness shot. Before any job runs, the dry run transpiles each circuit for its device and writes the pre-run
check's predictions from the calibration in force (F = (1 - e_cz)^n_cz (1 - e_ro)^n with the device medians and the
transpiled CZ count), with F as computed and scaled by 0.67, to scale_test_predictions.json, which is pushed to the
repository before the command to submit is accepted.

## Order, quota and exclusions

- Jobs run in plan order (largest graphs first; for each graph the first device, then the second). If IBM reports less QPU time left than 16 s per remaining job, only the leading jobs that fit are submitted, and the rest later, with no change to graphs, angles, C*, rules or the predictions file written before the first job. Every analysis counts complete runs only and states how many ran.
- A job that IBM reports as failed or cancelled is resubmitted once, in its place in the order; no finished run is ever dropped or repeated. Every result is reported whatever it shows.

## What counts against the hypothesis

Test 1 or test 2 not passed, or any run without a witness shot. A run without a witness at these sizes would mean the
hardware output carries less of the circuit's mass on L than the calibration model predicts, and would be reported as
such, with its witness count against the prediction.

## Files

scripts/scale_test.py (plan, checks, submission and scoring; uses scripts/witness_test.py version 1.1 for devices, quota,
submission and retrieval), scripts/path_scale.py (the map), data/path_scale.csv, data/scale_test_plan.json and this file.
