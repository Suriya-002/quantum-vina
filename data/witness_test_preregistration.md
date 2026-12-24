# Pre-registration: hardware test of the cost witness for too-small QAOA penalties at 14 to 22 qubits

Suriya Narayanan Rajavel (ORCID 0009-0003-2590-0099), independent researcher, San Jose, California.
Written on 23 December 2026, before any job of this test was submitted. Part A of the second pre-registered hardware
test of the Quantum-Vina study (https://github.com/Suriya-002/quantum-vina).

## Summary

When a constraint is written as a penalty in the quantum approximate optimization algorithm (QAOA), a penalty that is too
small leaves the ground state infeasible. A cost witness is a measured string whose cost lies below the best feasible
cost; it can exist only when the penalty is too small. In earlier runs on IBM Heron processors (graphs of 11 nodes or
fewer) every run with a too-small penalty contained a witness, but uniformly random strings would almost surely have
found one too (probability at least 0.997 in each of those 233 runs).
This test runs ten path conflict graphs of 14 to 22 nodes, chosen so that 4,096 uniformly random strings would usually
miss every witness string, on ibm_fez and ibm_kingston (20 jobs of 4,096 shots), and asks whether the hardware samples
contain witnesses where random guessing would not. Graphs, angles, witness sets, predictions and decision rules are
fixed in witness_test_plan.json (sha256 of its hashed part: 6892d046733131a70337f634b3b8d3074961edd3d39eea92fbcc51d173389e7f).

## Background

The problem is the penalty form C(x) = -sum_i w_i x_i + P sum_(i,j) conflict x_i x_j over n binary variables, a
weighted independent-set problem on the conflict graph (a maximum-weight clique on its complement), with P = r max_i w_i.
The penalty is too small when the lowest cost is reached by an infeasible string. The witness set L of a graph is the set
of strings whose cost lies below the best feasible cost C*; L is empty exactly when the penalty is large enough, so a
witness cannot give a false alarm. Depth-one QAOA concentrates probability on L far above its share of all strings
(the enrichment p(L) 2^n / |L|), but on small graphs |L| / 2^n is large enough that random strings hit L as well.

## Question and hypotheses

Do the hardware samples of depth-one QAOA hit the witness set at 14 to 22 qubits, where uniformly random strings would
usually not?

- Primary outcome A (detection): at least one of a run's 4,096 shots lies in L.
- Primary outcome B (beats uniform sampling): the number K of a run's shots in L is at least k*, the smallest count that
  4,096 uniformly random strings reach with probability at most 0.001 (listed per graph below).
- Test 1: the number of runs with A against the number expected from uniformly random strings (Poisson-binomial with the
  per-run probabilities below; on average 4.3 of the 20 runs); one-sided, the hardware beats uniform sampling
  at p <= 0.001.
- Test 2: under uniform sampling each run meets B with probability at most 0.001, so the number of runs with B is
  compared with a binomial(20, 0.001); one-sided, p <= 0.001.
- Prediction: A and B hold in every run, or all but one (design-time values in the table; the values from the
  calibration in force are written to witness_test_predictions.json and made public before the first job).

## Design

- Graphs: paths 0-1-...-(n-1) of n = 22, 20, 18, 16 and 14 nodes, two per size. A path has two conflicts per inner node
  and fits the heavy-hex lattice of the Heron processors without swap gates at any length. Rings of 14, 16, 18 or 22 nodes
  do not: transpiled for ibm_fez and ibm_kingston they needed 62, 43, 81 and 112 CZ gates against 28, 32, 36 and 44 for
  the conflicts alone, so paths test the witness, not the routing.
- Weights: drawn with replacement from the 22 relative node weights of the two executed docking graphs of the study
  (2BM2 and 1HSG), with numpy default_rng([20261223, n]), one draw of n weights at a time. Penalty ratio r = 0.5.
- Selection: for each size, the first two draws whose ground state is infeasible and for which 4,096 uniformly random
  strings would hit L with probability below 0.5. The rule uses only the problem (|L| / 2^n), never the QAOA output;
  python witness_test.py --design repeats it.
- Angles: the study's grid rule, the first minimum of the closed-form depth-one expected cost (Ozaeta, van Dam and
  McMahon, Quantum Sci. Technol. 2022) on a 32 x 32 grid, gamma in [-pi, pi] outer, beta in [-pi/2, pi/2] inner. The
  closed form matches the exact expected cost of every plan graph to 3e-14.
- Circuits: H on every qubit, RZ(2 gamma h_i) with h_i = w_i/2 - P d_i/4, RZZ(2 gamma P/4) on each conflict, RX(2 beta),
  measurement of qubit k into bit k. Transpiled at submission with the preset pipeline at optimization level 3 and seed
  2026 (every circuit mapped without swaps in the transpilation check), run with the Qiskit Runtime SamplerV2 defaults
  (no dynamical decoupling, no twirling), 4,096 shots per job.
- Devices: each graph runs once on ibm_fez and once on ibm_kingston, 20 jobs. A planned device the account cannot use is
  replaced, before any job, by a fixed rule (same processor family, same revision preferred, then fewest queued jobs);
  the substitution is recorded in the plan without changing its hashed part.
- Order and quota: jobs run in plan order (largest graphs first; for each graph ibm_fez, then ibm_kingston). If IBM
  reports less QPU time left than 5 s per remaining job, the leading jobs that fit are submitted and the rest after the
  quota renews, with no change to graphs, angles, witness sets, rules or the predictions written before the first job.
- Prediction before submission: python witness_test.py --dry-run recomputes every witness set, angle and noiseless
  probability from the stored weights and stops on any difference, then writes the pre-run check's per-run predictions
  from the calibration in force, with the fidelity estimate F = (1 - e_cz)^n_cz (1 - e_ro)^n of the study's frozen check
  (device medians, transpiled CZ count) and a shot in L with probability q_L = F p(L) + (1 - F) |L| / 2^n. That file is
  pushed to the public repository before the first job.

## The ten graphs

|L| is the number of witness strings; p(L) the noiseless QAOA probability on L; uniform P(detect) the chance that 4,096
uniformly random strings contain one; k* the uniform threshold of outcome B. The last three columns are design-time
predictions with F from n_cz = 2(n - 1), e_cz = 0.0035 and e_ro = 0.0125.

| graph | n | \|L\| | \|L\| / 2^n | p(L) | enrichment | uniform P(detect) | k* | expected K | P(A) | P(B) |
|---|---|---|---|---|---|---|---|---|---|---|
| path22-d0 | 22 | 176 | 4.20e-05 | 0.0278 | 661 | 0.158 | 3 | 74.5 | 1.0000 | 1.000 |
| path22-d1 | 22 | 109 | 2.60e-05 | 0.0160 | 616 | 0.101 | 3 | 42.9 | 1.0000 | 1.000 |
| path20-d0 | 20 | 2 | 1.91e-06 | 0.0024 | 1266 | 0.008 | 2 | 6.7 | 0.9988 | 0.991 |
| path20-d3 | 20 | 57 | 5.44e-05 | 0.0206 | 379 | 0.200 | 4 | 57.5 | 1.0000 | 1.000 |
| path18-d2 | 18 | 4 | 1.53e-05 | 0.0065 | 424 | 0.061 | 3 | 18.8 | 1.0000 | 1.000 |
| path18-d4 | 18 | 43 | 1.64e-04 | 0.0213 | 130 | 0.489 | 5 | 62.0 | 1.0000 | 1.000 |
| path16-d1 | 16 | 8 | 1.22e-04 | 0.0256 | 209 | 0.393 | 5 | 77.2 | 1.0000 | 1.000 |
| path16-d8 | 16 | 6 | 9.16e-05 | 0.0120 | 131 | 0.313 | 4 | 36.3 | 1.0000 | 1.000 |
| path14-d1 | 14 | 1 | 6.10e-05 | 0.0022 | 36 | 0.221 | 4 | 6.9 | 0.9990 | 0.914 |
| path14-d13 | 14 | 1 | 6.10e-05 | 0.0082 | 134 | 0.221 | 4 | 25.7 | 1.0000 | 1.000 |

## Analysis

- Witness shots are counted against the listed set L of each graph (string indices with node k as bit k), so no
  recomputation is needed to score a run.
- Reported for every run: K, A, B, the probability of K or more witness shots under uniform sampling, the predicted K, the
  class of the most frequent string (infeasible, clique, empty or tie), the QPU seconds and the calibration in force.
- Secondary, calibration of the pre-run check: the observed numbers of runs with A and with B against the central 95%
  intervals of their predicted Poisson-binomial distributions, and K against the predicted 4,096 q_L.
- Secondary, the mode: the class of each run's most frequent string against the check's probability that it is
  infeasible; descriptive only.
- Exclusions: a job that IBM reports as failed or cancelled is resubmitted once in its place in the order; no finished run
  is dropped or repeated. Every result is reported whatever it shows, with the number of the 20 runs that completed.
- Code: python witness_test.py --pull (in the repository's scripts folder) writes analysis_witness_test.json and
  witness_test_runs.csv.

## Files

- witness_test_plan.json: graphs, weights, conflicts, penalties, angles, witness sets, thresholds, design-time
  predictions and rules.
  - sha256 of its hashed part (design, graphs, rule): 6892d046733131a70337f634b3b8d3074961edd3d39eea92fbcc51d173389e7f
  - sha256 of the file as registered: 8ddc7355cd23eb851673ef8c8d62b7805f862eb29471064492efeb374fe0fca2
- witness_test.py: the script that selects the graphs, checks them, makes the predictions, submits the jobs and scores
  them.
  - sha256 of the script: 65fc09ed54b729155b90615a95fa3cba8717e6ca07aeb07cf1de786cea7d124b

## Assistance

The design, simulations and scripts were prepared with the help of Claude (Anthropic), an AI assistant. The author
reviewed them, runs every job on his own IBM Quantum account, and is responsible for this plan.
