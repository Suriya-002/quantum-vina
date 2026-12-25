"""The pre-run check against simple baselines, counted by circuit, and a readout-asymmetry test of the optimum ratio rho.

Baselines for the class of a run's most frequent string (infeasible or not):
  noiseless  - predict the class of the noiseless most probable string, always;
  margin     - predict it only when the most probable string of that class beats the best string of the other class by a
               factor of at least 1.5 (the selection rule of the visibility test), else abstain;
  check      - scripts/visibility_check.py: p_show from global depolarization and the planned shots, verdict at 0.95.
Accuracy and coverage are given per job and per circuit (a circuit's runs share the circuit and its calibration), with
Wilson 95% intervals, and an accuracy-coverage table for the check over a range of verdict levels.

Accuracy against coverage: the check's verdicts at levels 0.5 to 0.99 (shows if p_show >= level, hides if <= 1 - level).

Readout asymmetry: rho = N(x*) |V| / N_V, the optimum's frequency among feasible shots relative to uniform sampling. Under
global depolarization (the check's model, F including readout) rho lies between 1 and its noiseless value. The readout
model keeps only the gate part of F, Fg = F / (1 - e_ro)^n, as depolarization and then applies a per-bit readout channel
with P(0|1) = a1 and P(1|0) = a0, (a0 + a1) / 2 = e_ro, the median readout error of the calibration in force, and
a1 / a0 in {1, 2, 4, 8}. It shows whether readout that favours 0 moves rho outside that range in the observed direction.
Per-qubit readout errors are not stored, so this uses the medians.

    python scripts/check_baselines.py [data_folder] [test_bundle.json]
"""
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cost_witness as cw  # noqa: E402
import visibility_check as vc  # noqa: E402

RATIOS = (1, 2, 4, 8)
LEVELS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)


def wilson(k, m, z=1.96):
    if m == 0:
        return (float("nan"), float("nan"))
    p = k / m
    den = 1 + z * z / m
    c = (p + z * z / (2 * m)) / den
    h = z * np.sqrt(p * (1 - p) / m + z * z / (4 * m * m)) / den
    return (c - h, c + h)


def margin_verdict(p, infeas, ratio=1.5):
    top_inf = float(p[infeas].max()) if infeas.any() else 0.0
    top_feas = float(p[~infeas].max())
    if top_inf >= ratio * top_feas:
        return "shows"
    if top_feas >= ratio * top_inf:
        return "hides"
    return "cannot tell"


def readout(p, n, a0, a1):
    """Apply P(1|0) = a0 and P(0|1) = a1 independently to every bit of a distribution over 2^n strings."""
    q = np.asarray(p, float).reshape([2] * n)
    M = np.array([[1 - a0, a1], [a0, 1 - a1]])        # M[measured, prepared]
    for ax in range(n):
        q = np.moveaxis(np.tensordot(M, q, axes=([1], [ax])), 0, ax)
    return q.reshape(-1)


def rho(p, infeas, xstar):
    feas = ~infeas
    feas[0] = False                                     # V: the feasible non-empty strings, as in the paper
    mass = float(p[feas].sum())
    return float(p[xstar]) * int(feas.sum()) / mass if mass > 0 else float("nan")


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    data = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(here), "data")
    bundle = sys.argv[2] if len(sys.argv) > 2 else os.path.join(data, "visibility_test_run_metadata.json")
    circs = cw.record_circuits(data)
    if os.path.exists(bundle):
        circs += cw.test_circuits(data, bundle, os.path.join(data, "visibility_test_check_by_job.csv"))
    snaps = json.load(open(os.path.join(data, "snapshot_medians.json")))
    jobrows, circrows, rhorows = [], [], []
    for c in circs:
        n = c["n"]
        infeas, empty, _ = vc.masks(n, c["ne"])
        E, _ = vc.energies(n, np.asarray(c["w"], float), c["P"], c["ne"])
        p = np.asarray(c["probs"], float)
        top = int(np.argmax(p))
        base_noiseless = "shows" if infeas[top] else "hides"
        base_margin = margin_verdict(p, infeas)
        Fs = [F for _, _, F in c["jobs"]]
        F = float(np.nanmean(Fs)) if np.isfinite(np.nanmean(Fs)) else 1.0
        chk = vc.check(c["w"], c["ne"], c["P"], probs=p, shots=4096, F=F, ladder=False)
        hw = []
        for jid, counts, _ in c["jobs"]:
            r = cw.job_witness(counts, cw.witness_set(c["w"], c["ne"], c["P"]))
            hw.append(r["mode_class"])
            for name, v in (("noiseless", base_noiseless), ("margin", base_margin), ("check", chk["verdict"])):
                ok = None if v == "cannot tell" or r["mode_class"] == "tie" else ((r["mode_class"] == "infeasible") == (v == "shows"))
                jobrows.append(dict(source=c["source"], circuit=c["circuit"], backend=c["backend"], job_id=jid, predictor=name,
                                    verdict=v, p_show=chk["p_show"] if name == "check" else None, mode_class=r["mode_class"],
                                    correct=ok))
        votes = [h for h in hw if h != "tie"]
        maj = None if not votes else ("infeasible" if sum(h == "infeasible" for h in votes) * 2 > len(votes) else
                                      ("feasible" if sum(h == "infeasible" for h in votes) * 2 < len(votes) else None))
        for name, v in (("noiseless", base_noiseless), ("margin", base_margin), ("check", chk["verdict"])):
            ok = None if v == "cannot tell" or maj is None else ((maj == "infeasible") == (v == "shows"))
            all_runs = None if v == "cannot tell" else all((h == "infeasible") == (v == "shows") for h in votes)
            circrows.append(dict(source=c["source"], circuit=c["circuit"], backend=c["backend"], n=n, predictor=name,
                                 verdict=v, p_show=chk["p_show"] if name == "check" else None, runs=len(votes),
                                 runs_infeasible=sum(h == "infeasible" for h in votes), majority=maj, majority_correct=ok,
                                 all_runs_correct=all_runs))
        # rho: record circuits whose optimum is a non-empty clique
        feas = ~infeas
        Ef = np.where(feas & ~empty, E, np.inf)
        xstar = int(np.argmin(Ef))
        if c["source"] == "record" and np.isfinite(Ef[xstar]) and n >= 3:
            r0 = rho(p, infeas, xstar)
            hw_r = []
            for jid, counts, _ in c["jobs"]:
                cc = cw.parse_counts(counts)
                q = np.zeros(2 ** n)
                for k, v in cc.items():
                    q[k] += v
                hw_r.append(rho(q / q.sum(), infeas, xstar))
            e_ro = float(snaps[c["snapshot"]]["median_readout_error"])
            row = dict(circuit=c["circuit"], backend=c["backend"], n=n, runs=len(hw_r), optimum_size=bin(xstar).count("1"),
                       rho_noiseless=r0, rho_hw_mean=float(np.mean(hw_r)),
                       rho_hw_sd=float(np.std(hw_r, ddof=1)) if len(hw_r) > 1 else float("nan"),
                       rho_hw_se=float(np.std(hw_r, ddof=1) / np.sqrt(len(hw_r))) if len(hw_r) > 1 else float("nan"),
                       F=F, e_ro=e_ro, rho_global_model=rho(F * p + (1 - F) / 2 ** n, infeas, xstar))
            Fg = min(1.0, F / (1 - e_ro) ** n)          # the gate part of F alone; readout is applied below as a channel
            pg = Fg * p + (1 - Fg) / 2 ** n
            for ratio in RATIOS:
                a0 = 2 * e_ro / (1 + ratio)
                a1 = ratio * a0
                row[f"rho_readout_a1_over_a0_{ratio}"] = rho(readout(pg, n, a0, a1), infeas, xstar)
            rhorows.append(row)
    cw.write(jobrows, os.path.join(data, "check_baselines_by_job.csv"))
    cw.write(circrows, os.path.join(data, "check_baselines_by_circuit.csv"))
    cw.write(rhorows, os.path.join(data, "rho_readout_asymmetry.csv"))
    acc = []
    for src in ("record", "test"):
        J = [r for r in jobrows if r["source"] == src and r["predictor"] == "check"]
        C = [r for r in circrows if r["source"] == src and r["predictor"] == "check"]
        for t in LEVELS:
            call = lambda ps: "shows" if ps >= t else ("hides" if ps <= 1 - t else None)  # noqa: E731
            jc = [(call(r["p_show"]), r["mode_class"]) for r in J if r["mode_class"] != "tie"]
            jc = [(v, m) for v, m in jc if v]
            kj = sum((m == "infeasible") == (v == "shows") for v, m in jc)
            cc = [(call(r["p_show"]), r) for r in C if r["runs"] > 0]
            cc = [(v, r) for v, r in cc if v]
            kc = sum((r["runs_infeasible"] == r["runs"]) if v == "shows" else (r["runs_infeasible"] == 0) for v, r in cc)
            (lo, hi), (clo, chi) = wilson(kj, len(jc)), wilson(kc, len(cc))
            acc.append(dict(source=src, level=t, jobs=len(J), jobs_called=len(jc), jobs_right=kj,
                            coverage_jobs=len(jc) / len(J), accuracy_jobs=kj / len(jc) if jc else float("nan"),
                            accuracy_jobs_lo=lo, accuracy_jobs_hi=hi, circuits=len(C), circuits_called=len(cc),
                            circuits_every_run_right=kc, coverage_circuits=len(cc) / len(C),
                            accuracy_circuits=kc / len(cc) if cc else float("nan"), accuracy_circuits_lo=clo,
                            accuracy_circuits_hi=chi))
    cw.write(acc, os.path.join(data, "check_accuracy_coverage.csv"))
    for src in ("record", "test"):
        print(f"\n{src}:")
        for name in ("noiseless", "margin", "check"):
            J = [r for r in jobrows if r["source"] == src and r["predictor"] == name]
            Jc = [r for r in J if r["correct"] is not None]
            C = [r for r in circrows if r["source"] == src and r["predictor"] == name]
            Cc = [r for r in C if r["all_runs_correct"] is not None]
            kj, mj = sum(bool(r["correct"]) for r in Jc), len(Jc)
            kc, mc = sum(bool(r["all_runs_correct"]) for r in Cc), len(Cc)
            print(f"  {name:<9} jobs: {kj}/{mj} right of {len(J)} ({mj / len(J):.0%} covered), "
                  f"[{wilson(kj, mj)[0]:.2f}, {wilson(kj, mj)[1]:.2f}]; circuits with every run right: {kc}/{mc} of {len(C)} "
                  f"[{wilson(kc, mc)[0]:.2f}, {wilson(kc, mc)[1]:.2f}]")


if __name__ == "__main__":
    main()
