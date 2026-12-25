# Simulations and tables of sections 4 to 8

Sections 4 to 6 of the paper rest on three simulation tables, written by the three simulation scripts below.
`scripts/sim_tables.py` derives from them every number of those sections that the paper quotes. Sections 7 and 8.1
rest on two analyses of the executed jobs, and sections 8.3 and 8.4 on the exploratory script of the second test.
Run each command from the repository root with Python 3.11, NumPy, SciPy, pandas and statsmodels; the gate counts and the noise model also need qiskit and qiskit-ibm-runtime (versions in the files). The times are for
a two-core machine.

| Paper | Command | Writes to `data/` | Time |
| --- | --- | --- | --- |
| Section 4 | `python scripts/load_law.py data/law_scale.csv` | `law_scale.csv`: 93,600 cases, 23,400 graphs of 4 to 16 nodes (100 per size, conflict family and weight pool) at r = 0.25, 0.5, 0.75 and 0.9; seed 20261224 | about 15 min |
| Section 5 | `python scripts/witness_scale.py data/witness_scale.csv` | `witness_scale.csv`: 1,560 cases of 10 to 22 qubits at r = 0.5 and 0.75; seed 20261225 | about 15 min |
| Section 6 | `python scripts/cardinality_law.py data/cardinality_law.csv --sizes 4-16 --per 100` | `cardinality_law.csv`: 10,400 cases; seed 20261226 (`--selftest` checks the closed form) | about 4 min |
| Sections 4 to 6 | `python scripts/sim_tables.py` | `sim_tables.json` (every quoted number), `law_scale_fits.csv` (table 1), `law_scale_thresholds.csv` (table 2), `law_scale_threshold_by_ratio.csv`, `law_scale_bins.csv` (table 3), `witness_scale_summary.csv` (figure 3), `cardinality_table.csv` (table 4) | under a minute |
| Section 4 | `python scripts/law_form.py` | `law_form_models.csv`, `law_form_holdout.csv`, `law_form_halfway_by_size.csv`, `law_form_outside.csv`, `law_form_numbers.json`: the load against its three factors (log r, log of mean conflicts per node, log of max over mean weight) with a Wald test of the form, out-of-sample scores (fit at 4 to 12 nodes and score 13 to 16; each weight pool and each graph family left out), the half-way load by size at fixed degree, and two designs outside the weight pools | about 2 min |
| Sections 5 and 8 | `python scripts/witness_gatecounts.py data/witness_gatecounts.csv`, then the same with `data/witness_gatecounts_colour.csv --order colour`, `data/witness_gatecounts_december.csv --december` and `data/path_gatecounts.csv --paths` | transpiled CZ count, depth and scheduled duration on the fake ibm_fez backend (and ibm_kingston for the December and path circuits) of qiskit-ibm-runtime, optimization level 3, seed 2026: the 780 witness-scale circuits in the generator's conflict order and in layers of disjoint conflicts, the 20 December circuits, and paths of 20 to 100 nodes in serial order and in two layers | about 3 min, 3 min, seconds, seconds |
| Sections 5 and 8 | `python scripts/noise_depth.py` | `noise_depth_december.csv` and `noise_depth_numbers.json` (the noise model with transpiled CZ counts and a duration term exp(-kappa n t / T2) against the 20 December runs, for kappa = 0, 1/2 and 1 and kappa fitted), `witness_scale_noise_models.csv`, `witness_scale_noise_summary.csv` (the witness-scale map under each model), `path_noise_models.csv`, `path_noise_summary.csv` (the path map), `scale_test_depth_model.csv` (the model's prediction for the scale test, beside the registered one) | under a minute |
| Sections 7 and 8.1 | `python scripts/cost_witness.py` | `cost_witness_by_job.csv`, `cost_witness_by_circuit.csv`: both witnesses in all 454 executed jobs (table 6) | about 5 min |
| Section 7 | `python scripts/check_baselines.py` | `check_baselines_by_job.csv`, `check_baselines_by_circuit.csv` (table 5), `check_accuracy_coverage.csv` (figure 4), `rho_readout_asymmetry.csv` (section 7.3) | about 5 min |
| Sections 8.3 and 8.4 | `python scripts/second_test_exploratory.py` | `exploratory_second_test.json` (run-level and graph-level statistics), `exploratory_second_test_runs.csv` | about a minute |

The simulation scripts compute the depth-one angles by the grid rule of the hardware record (first minimum of the
closed-form expected cost on a 32 x 32 grid) and the output distribution at those angles exactly. Each draws its
graphs from one random stream per cell, so any cell can be run alone with `--sizes`; the first instances of a
shorter run equal those of the full run. `cost_witness.py` and `check_baselines.py` import the pre-run check,
`scripts/visibility_check.py`, which has not changed since 22 December 2026.
