# Pre-registration: hardware test of the penalty-load criterion on graphs not chosen by their class

Suriya Narayanan Rajavel (ORCID 0009-0003-2590-0099), independent researcher, San Jose, California.
Written on 25 December 2026 (UTC), before any job of this test was submitted. Fourth pre-registered hardware test of the
Quantum-Vina study (https://github.com/Suriya-002/quantum-vina).

## Summary

A penalty that is too small leaves the ground state of a QAOA instance infeasible. The paper's load criterion says
that whether the most frequent string of a depth-one run (the mode) then shows the error depends mainly on the
penalty load, lambda = r (max weight / mean weight) (mean conflicts per node). The load arms of the second test
chose their graphs by their noiseless class, so they showed that hardware keeps that class, not that the load
predicts it. Here the graphs are drawn at random, with no selection on any circuit output: 30 paths of 12 nodes at r = 0.9,
loads 1.66 to 3.81, one run each, on ibm_fez and ibm_kingston in turn. The test asks whether the graphs whose
run shows the error have lower loads than the graphs whose run hides it. Every graph has the same circuit apart
from its angles (22 CZ gates, native on the heavy-hex lattice), so the load varies only through the weights.
Plan: load_sweep_plan.json (sha256 of its hashed part: 41b274e1134e53416c8c67e11592ea7622aaf74e4eaacf9ccbe1d1b31d93e941); every job carries the tag
plan-41b274e1134e53416c8c67e11592ea76, so IBM's records date the plan.

## How the design was chosen

The plan first aimed at r = 0.75, with the exponent a up to 3. A simulation of that design gave the primary test a
power of about 0.16 with 30 graphs at alpha = 0.001, and showed that at r = 0.75, on paths whose weights are more
uneven than uniform, the share of too-small cases whose mode shows the error stays between about 0.3 and 0.75 at
loads from 2.5 to 6, far above the law's prediction; that result is reported in the paper from simulation. At
r = 0.9, with a up to 1.5, the same simulation gave the power below, and the ratio and the range of a were
changed before this plan was written.

## Question and hypotheses

- Unit: one job: one graph on its planned device, 16,384 shots, SamplerV2 defaults (no dynamical decoupling, no twirling) apart from the job tags ['quantum-vina-load-sweep', 'plan-' followed by the first 32 hexadecimal digits of the plan's SHA-256], circuit transpiled at submission with optimization level 3 and seed_transpiler 2026; the circuit is witness_test.qaoa_circuit with the plan's conflict order, which applies the cost layer as two layers of commuting RZZ gates, (0,1), (2,3), ... and then (1,2), (3,4), ....
- Mode: the run's most frequent string; with ties, all strings sharing the top count; the run shows the error when every top string is infeasible (some conflict has both nodes at 1); the run hides the error when every top string is feasible (an independent set of the path, or the empty string); a run whose top strings mix infeasible and feasible strings neither shows nor hides; it is left out of the primary test and reported.
- Primary test. Load predicts the class on hardware: the loads of the graphs whose run shows the error are compared with the loads of the graphs whose run hides it by a one-sided exact Mann-Whitney test, the graph as the unit, under the alternative that the graphs that show have the lower loads. The test passes at p <= 0.001. It cannot pass if no run shows or no run hides.
- Prediction: The primary test passes, and the law's predicted probabilities (below) have a lower Brier score on the runs than the observed share of showing runs used as a constant prediction.
- The law. The law's predicted probability that the mode shows, for each graph, comes from the paper's load law at r = 0.9: a logistic fit of the mode's class (infeasible or not) on log load among the cases of data/law_scale.csv with ratio 0.9 and a too-small penalty, by plain maximum likelihood; its coefficients and its half-way load are in the plan. Fit: 8,274 cases (2,381 showing), b0 = 4.4670, b1 = -6.1100, half-way load 2.077; data/law_scale.csv sha256 with LF line ends 5fd97ff9b59358ffe6ddb02da69b8e17e487b19da6c4bc7c93884e97b713927b.
- Secondary, descriptive: a graph-level logistic fit of the runs' classes on log load gives the hardware half-way load with a 95% delta-method interval, set beside the law's; if the classes separate completely, the interval between the largest showing load and the smallest hiding load is reported instead.
- Secondary: the pre-run check's probability that each run shows, from the calibration in force (F = (1 - e_cz)^n_cz (1 - e_ro)^n with the transpiled CZ count, q = F p + (1 - F)/2^n, the most frequent of 16,384 samples by Monte Carlo), written to load_sweep_predictions.json and pushed before any job runs; reported are its Brier score, the agreement of its verdicts (shows at 0.95 or more, hides at 0.05 or less, otherwise cannot tell) with the runs, and the observed number of showing runs against the central 95% interval of its Poisson-binomial distribution.
- Secondary, descriptive: the agreement of each run's class with the class of the graph's noiseless mode.
- Secondary, descriptive: witness shots per run (cost below the best feasible cost); at 12 qubits uniform sampling also finds the witness set, so they show the circuit's mass on it, not detection.

## Design

Selection. Draws k = 0, 1, 2, ... (numpy default_rng([20261231, k])) give a weight exponent a uniform on [0, 1.5) and then 12 weights w_i = u_i^a with u_i uniform on [0, 1); the conflicts are those of a path of 12 nodes and the penalty is P = 0.9 max_i w_i. Draws are taken in order and the first 30 with an infeasible ground state (a too-small penalty) are kept. Nothing else enters the selection, and no circuit output of any kind. Graph i of the kept order (i = 0, 1, ...) runs on ibm_fez when i is even and on ibm_kingston when i is odd.

Angles: grid rule of the paper (first minimum of the closed-form depth-one expected cost on a 32 x 32 grid). Power: 0.92 with each run's class drawn from the pre-run check's probability, 0.94 with the noiseless class; method: draws k = 0 to 2999 of default_rng([20261232, k]), generated as the plan's; those with a too-small penalty form the pool; 2000 samples of 30 graphs without replacement; each run's class drawn with the pre-run check's probability (F = (1 - 0.0024)^22 (1 - 0.0107)^12, 400 Monte Carlo runs), or taken as the noiseless class; power = share of samples where the primary test passes at p <= 0.001.

| Order | Graph | Device | a | Load | P(shows), law | Noiseless mode | Lead over the other class |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | path12-d10 | ibm_fez | 0.405 | 2.121 | 0.468 | clique | 1.33 |
| 1 | path12-d20 | ibm_kingston | 0.177 | 1.867 | 0.658 | infeasible | 1.23 |
| 2 | path12-d27 | ibm_fez | 0.064 | 1.763 | 0.731 | clique | 1.04 |
| 3 | path12-d37 | ibm_kingston | 0.270 | 2.104 | 0.480 | clique | 1.08 |
| 4 | path12-d38 | ibm_fez | 0.009 | 1.660 | 0.798 | infeasible | 1.46 |
| 5 | path12-d41 | ibm_kingston | 0.390 | 2.235 | 0.390 | clique | 1.49 |
| 6 | path12-d43 | ibm_fez | 0.647 | 2.470 | 0.258 | clique | 1.23 |
| 7 | path12-d46 | ibm_kingston | 0.144 | 1.832 | 0.683 | infeasible | 1.12 |
| 8 | path12-d52 | ibm_fez | 0.297 | 2.083 | 0.496 | infeasible | 1.13 |
| 9 | path12-d62 | ibm_kingston | 0.018 | 1.669 | 0.792 | infeasible | 1.45 |
| 10 | path12-d65 | ibm_fez | 0.863 | 2.714 | 0.163 | clique | 1.37 |
| 11 | path12-d66 | ibm_kingston | 0.033 | 1.722 | 0.759 | infeasible | 1.38 |
| 12 | path12-d68 | ibm_fez | 0.023 | 1.695 | 0.776 | infeasible | 1.32 |
| 13 | path12-d69 | ibm_kingston | 0.016 | 1.671 | 0.791 | infeasible | 1.46 |
| 14 | path12-d70 | ibm_fez | 0.061 | 1.730 | 0.754 | infeasible | 1.38 |
| 15 | path12-d84 | ibm_kingston | 0.129 | 1.856 | 0.666 | infeasible | 1.00 |
| 16 | path12-d86 | ibm_fez | 0.359 | 2.012 | 0.549 | infeasible | 1.33 |
| 17 | path12-d88 | ibm_kingston | 0.544 | 2.250 | 0.380 | clique | 1.04 |
| 18 | path12-d89 | ibm_fez | 0.150 | 1.920 | 0.618 | infeasible | 1.18 |
| 19 | path12-d105 | ibm_kingston | 1.489 | 3.810 | 0.024 | clique | 1.51 |
| 20 | path12-d120 | ibm_fez | 0.007 | 1.660 | 0.798 | infeasible | 1.46 |
| 21 | path12-d122 | ibm_kingston | 0.441 | 2.323 | 0.336 | infeasible | 1.05 |
| 22 | path12-d135 | ibm_fez | 0.882 | 2.851 | 0.126 | clique | 1.30 |
| 23 | path12-d136 | ibm_kingston | 0.015 | 1.677 | 0.787 | infeasible | 1.34 |
| 24 | path12-d152 | ibm_fez | 0.432 | 2.226 | 0.396 | clique | 1.20 |
| 25 | path12-d164 | ibm_kingston | 0.344 | 1.940 | 0.603 | clique | 1.23 |
| 26 | path12-d171 | ibm_fez | 0.259 | 2.142 | 0.453 | infeasible | 1.01 |
| 27 | path12-d176 | ibm_kingston | 0.431 | 2.174 | 0.431 | infeasible | 1.07 |
| 28 | path12-d180 | ibm_fez | 0.604 | 2.653 | 0.183 | clique | 1.34 |
| 29 | path12-d192 | ibm_kingston | 0.018 | 1.691 | 0.779 | infeasible | 1.40 |

## Order, quota and exclusions

- Jobs run in plan order. If IBM reports less QPU time left than 16 s per remaining job, only the leading jobs that fit are submitted, and the rest later, with no change to graphs, angles, rules or the predictions file written before the first job. Every analysis counts complete runs only and states how many ran.
- A job that IBM reports as failed or cancelled is resubmitted once, in its place in the order; no finished run is dropped or repeated. Every result is reported whatever it shows.

## What counts against the hypothesis

The primary test not passed: the hardware classes would then not follow the load at the registered level, and the
paper reports it as such, with the law's and the pre-run check's predictions beside the runs.

## Files

scripts/load_sweep.py (plan, checks, predictions, submission with job tags, scoring; uses scripts/witness_test.py
version 1.1 for devices, quota, submission and retrieval), data/law_scale.csv, data/load_sweep_plan.json and this file.
