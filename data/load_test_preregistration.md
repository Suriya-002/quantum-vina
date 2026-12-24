# Pre-registration: hardware test of the penalty-load criterion for the QAOA mode at 9 to 12 qubits

Suriya Narayanan Rajavel (ORCID 0009-0003-2590-0099), independent researcher, San Jose, California.
Written on 24 December 2026, before any job of this test was submitted. Part B of the second pre-registered hardware
test of the Quantum-Vina study (https://github.com/Suriya-002/quantum-vina). Part A (the cost witness at 14 to 22 qubits)
ran on 24 December 2026 and is reported separately.

## Summary

When a constraint is written as a penalty in the quantum approximate optimization algorithm (QAOA), a penalty that is too
small leaves the ground state infeasible. In 93,600 exact depth-one simulations of 4 to 16 nodes, whether the most
frequent sampled string (the mode) shows such an error, by being infeasible, is set by the penalty load
lambda = P x (mean conflicts per node) / (mean weight), not by the size: the mode shows the error almost always below
lambda = 1.5 and almost never above 7, and half of the graphs show it at lambda of 2.7 to 3.4. The hardware record of
the study stops at 11 qubits. This test runs, at each of 9, 10, 11 and 12 nodes, one low-load graph (lambda 1.14 to
1.28) and one high-load graph (lambda 2.95 to 3.88), each with a too-small penalty, on ibm_fez and ibm_kingston, plus two
near-threshold graphs at 12 nodes: 20 jobs of 16,384 shots. If the load decides, the low-load runs show the error and
the high-load runs hide it at every size. Graphs, angles, witness sets, noiseless modes and decision rules are fixed in
load_test_plan.json (sha256 of its hashed part: 2977d994b29945265af675e2347f15d384288bc761964660e8091a9663e6c20f).

## Background

The problem is the penalty form C(x) = -sum_i w_i x_i + P sum_(i,j) conflict x_i x_j over n binary variables, a
weighted independent-set problem on the conflict graph (a maximum-weight clique on its complement), with P = r max_i w_i.
The penalty is too small when the lowest cost is reached by an infeasible string. With x_i = (1 - z_i)/2 the local field
of node i is h_i = w_i/2 - P d_i/4 (d_i its conflicts), so a typical node leans into the string when lambda < 2 and out of
it when lambda > 2; leaning in makes the likely strings infeasible, leaning out makes them small cliques. The load uses
only the instance and the penalty, so it is known before a run. The witness set L is the set of strings whose cost lies
below the best feasible cost; it is empty exactly when the penalty is large enough.

## Question and hypotheses

At 9 to 12 qubits on IBM Heron hardware, does the penalty load, rather than the size, decide whether the mode shows a
too-small penalty?

- Outcome of a run: it shows the error when every string sharing the top count is infeasible; it hides the error when
  every such string is feasible (a clique of the complement, or the empty string); a mixed tie neither shows nor hides.
- Prediction: every low-load run shows the error and every high-load run hides it, or all but one in each arm.
- Test 1 (the load decides the class at fixed size): one-sided Fisher exact test on the 16 low- and high-load runs, arm
  (low, high) against outcome (shows, does not show); the load effect is confirmed at p <= 0.001.
- Test 2 (the shown error comes from the circuit, not from noise): of the 8 low-load runs, the number whose top string
  lies in the graph's witness set L, against the number expected if every shot were a uniformly random string (per run
  |L| / 2^n); one-sided Poisson-binomial p-value; confirmed at p <= 0.001. A tied top counts only if all tied strings lie
  in L.
- What the alternatives predict. If the size decided, the two graphs of each size would share an outcome. If noise
  decided (output close to uniform), most top strings would be infeasible, since 83% to 95% of all strings of these
  graphs are, and they would rarely lie in L; a high-load run hides the error only if the circuit's signal survives.

## Design

- Arms (selection in load_test.py, reproduced by python load_test.py --design):
  - low: path conflict graphs 0-1-...-(n-1), n = 9, 10, 11, 12, docking weights, r = 0.5. A path has two conflicts per
    inner node and fits the heavy-hex lattice of the Heron processors without swap gates.
  - high: random graphs with three conflicts per node (one node with two for odd n), n = 9, 10, 11, 12, docking weights,
    r = 0.9; these need swap gates on heavy-hex (50 to 80 CZ gates after transpilation in the design check, against 2
    per conflict, 26 to 36).
  - near (secondary): a 12-node path with docking weights at r = 0.9 and a 12-node ring with uniform weights at r = 0.75,
    whose noiseless mode leads by less than 1.5.
- Weights: drawn with replacement from the 22 relative node weights of the two executed docking graphs of the study
  (2BM2 and 1HSG); the near-threshold ring uses uniform weights on [0, 1).
- Selection: for each arm and size, draws k = 0, 1, 2, ... with numpy default_rng([20261224, n, k, family code, 100 r,
  pool code]) are taken in order and the first with an infeasible ground state that meets the arm's rule is kept. low:
  the noiseless mode is infeasible, lies in L, leads the best feasible string by at least 2 and has probability at least
  0.01. high: the noiseless mode is a clique or the empty string, leads the best infeasible string by at least 1.5 and
  has probability at least 0.005. near: the noiseless mode leads by less than 1.5. The rules use the noiseless
  distribution only, never hardware output.
- Angles: the study's grid rule, the first minimum of the closed-form depth-one expected cost (Ozaeta, van Dam and
  McMahon, Quantum Sci. Technol. 2022) on a 32 x 32 grid.
- Circuits: H on every qubit, RZ(2 gamma h_i), RZZ(2 gamma P/4) on each conflict, RX(2 beta), measurement of qubit k into
  bit k. Transpiled at submission with the preset pipeline at optimization level 3 and seed 2026, run with the Qiskit
  Runtime SamplerV2 defaults (no dynamical decoupling, no twirling), 16,384 shots per job.
- Devices: each graph runs once on ibm_fez and once on ibm_kingston, 20 jobs. A planned device the account cannot use is
  replaced, before any job, by the fixed rule of witness_test.py version 1.1; the substitution is recorded in the plan
  without changing its hashed part.
- QPU time: 16 s budgeted per job, at most about 320 s. Jobs run in plan order; if fewer fit, the leading jobs are
  submitted and the rest later, with no change to anything in the plan or the predictions.
- Prediction before submission: python load_test.py --dry-run recomputes every witness set and noiseless mode from the
  stored weights and stops on any difference, then writes the pre-run check's per-run probabilities that the mode shows
  the error, from the calibration in force, with the study's frozen fidelity estimate F = (1 - e_cz)^n_cz (1 - e_ro)^n
  (device medians, transpiled CZ count) and, as a second set, with F scaled by 0.67, the median ratio of observed to
  predicted witness counts in part A. That file is pushed to the public repository before the first job.
- Secondary, calibration of the pre-run check: for each arm, the observed number of runs showing the error against the
  central 95% intervals of its predicted Poisson-binomial distribution, for F and for F scaled by 0.67.
- Secondary, descriptive: the near-threshold runs; whether each top string is the noiseless mode; the witness shots per
  run (at these sizes uniformly random strings also find L, so the witness is not tested here).
- Exclusions: a job that IBM reports as failed or cancelled is resubmitted once in its place in the order; no finished run
  is dropped or repeated. Every result is reported whatever it shows, with the number of the 20 runs that completed.
- Code: python load_test.py --pull (in the repository's scripts folder) writes analysis_load_test.json and
  load_test_runs.csv.

## The ten graphs

| graph | arm | n | conflicts | mean conflicts per node | r | load | noiseless mode | lead | mode prob. | witness strings L | infeasible share of all strings |
|---|---|---|---|---|---|---|---|---|---|---|---|
| low-path9-d0 | low | 9 | 8 | 1.78 | 0.5 | 1.15 | infeasible, in L | 10.67 | 0.0869 | 19 | 0.83 |
| low-path10-d0 | low | 10 | 9 | 1.80 | 0.5 | 1.14 | infeasible, in L | 12.29 | 0.0635 | 5 | 0.86 |
| low-path11-d0 | low | 11 | 10 | 1.82 | 0.5 | 1.28 | infeasible, in L | 4.70 | 0.0219 | 9 | 0.89 |
| low-path12-d0 | low | 12 | 11 | 1.83 | 0.5 | 1.20 | infeasible, in L | 39.69 | 0.0285 | 66 | 0.91 |
| high-reg39-d2 | high | 9 | 13 | 2.89 | 0.9 | 3.88 | clique | 1.59 | 0.0240 | 1 | 0.90 |
| high-reg310-d0 | high | 10 | 15 | 3.00 | 0.9 | 2.95 | clique | 2.21 | 0.0207 | 1 | 0.93 |
| high-reg311-d2 | high | 11 | 16 | 2.91 | 0.9 | 3.38 | clique | 1.59 | 0.0111 | 1 | 0.94 |
| high-reg312-d0 | high | 12 | 18 | 3.00 | 0.9 | 3.23 | clique | 1.81 | 0.0094 | 1 | 0.95 |
| near-path12-d0 | near | 12 | 11 | 1.83 | 0.9 | 1.96 | clique | 1.17 | 0.0149 | 1 | 0.91 |
| near-ring12-d1 | near | 12 | 12 | 2.00 | 0.75 | 2.67 | clique | 1.11 | 0.0160 | 1 | 0.92 |

Lead: probability of the noiseless mode over that of the best string of the other kind (feasible for an infeasible mode,
infeasible for a feasible one).

## Files

- load_test_plan.json: graphs, weights, conflicts, penalties, angles, witness sets, noiseless modes, arms and rules.
  - sha256 of its hashed part (design, graphs, rule): 2977d994b29945265af675e2347f15d384288bc761964660e8091a9663e6c20f
  - sha256 of the file as registered: 85d09b394cf1eac57e2389363eff81f4e43217e1d53a7c4373c413e42e5e6d58
- load_test.py: selects the graphs, checks them, makes the predictions and scores the runs; devices, QPU time,
  submission and retrieval are those of witness_test.py version 1.1 in the same folder.
  - sha256 of load_test.py: 0493c7c380b57c11e4c9764c399ae8afab470fbc2bbf319bba65683995a12445
  - sha256 of witness_test.py version 1.1 (LF line ends): 13332dba2e5fd48b7d4a70833df9504f7a380f499820292c8d0b942c09cf3952

## Assistance

The design, simulations and scripts were prepared with the help of Claude (Anthropic), an AI assistant. The author
reviewed them, runs every job on his own IBM Quantum account, and is responsible for this plan.
