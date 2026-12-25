"""noise_depth.py -- the noise model of sections 5 and 8 with transpiled gate counts and a duration term, checked
against the December witness test, and the witness maps redone with it.

The paper's detection model (equation 8) gives a run of N shots a witness with probability 1 - (1 - q)^N,
q = F p(L) + (1 - F) |L| / 2^n. Section 5 took F = (1 - e_cz)^(3 conflicts) (1 - e_ro)^n, with three CZ gates per
conflict as an assumption about routing, and sections 5.4 and 8.5 scaled F by 0.67, the December test's median ratio of
observed to predicted witness counts. Here F has the transpiled CZ count and a duration term,

    F = (1 - e_cz)^cz (1 - e_ro)^n exp(-kappa n t / T2),

with t the scheduled duration of the circuit before its measurement and T2 the median T2 of the device (the stored
calibration of the fake backend, since the December runs did not record T2). kappa = 1 is idle decay of every qubit for
the whole circuit, the form first planned; kappa = 1/2 is the fidelity of a qubit in an equal superposition after a
time t of T2 decay, (1 + exp(-t/T2))/2 = exp(-t/(2 T2)) to first order, and is the model used for the maps (no fitted
parameter). Only kappa / T2 is identified, so the same T2 is used to fit kappa and to apply it.

Parts:
  December   the 20 runs of the December witness test (data/witness_test_runs.csv, the plan's noiseless p(L) and |L|,
             the runs' own calibration medians and transpiled CZ counts, durations from data/witness_gatecounts_december.csv):
             observed against predicted witness counts for kappa = 0 (the registered model), 1/2 and 1, and kappa fitted
             by maximum likelihood (binomial counts) and by setting the median ratio to one; 95% intervals by resampling
             the ten graphs (2,000 resamples); and each graph predicted from a fit on the other nine.
  witness    the 998 witness-scale cases with a too-small penalty (data/witness_scale.csv), with the December medians
             e_cz = 0.0024, e_ro = 0.0107 as in section 5, the transpiled CZ counts and durations of
             data/witness_gatecounts.csv (the generator's conflict order) and data/witness_gatecounts_colour.csv (layers of
             disjoint conflicts), at 4,096 and 32,768 shots.
  paths      the path map (data/path_scale.csv) at 16,384 and 4,096 shots, with the durations of data/path_gatecounts.csv
             (two layers, as in the scale test, and serial, as in the December test).
  scale      the six graphs of the scale test (data/scale_test_plan.json) on both devices: what the fitted model predicts
             for their two-layer circuits, beside the plan's registered prediction (F scaled by 0.67).

    python scripts/noise_depth.py [--data data] [--out data]     (from the repository root)

Writes noise_depth_december.csv, witness_scale_noise_models.csv, witness_scale_noise_summary.csv, path_noise_models.csv,
path_noise_summary.csv, scale_test_depth_model.csv and noise_depth_numbers.json.
"""
import argparse
import csv
import json
import os

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize_scalar
from scipy.stats import binom, spearmanr

E_CZ, E_RO = 2.4e-3, 1.07e-2           # December calibration medians, as in sim_tables.py
KAPPA = 0.5                             # first-order fidelity of a superposed qubit under T2 decay
SEED = 20261235
BOOT = 2000
SHOTS_DEC = 4096
KAPPAS = (0.0, 0.5, 1.0)


def fake_T2():
    """Median T2 (us) and the date of the stored calibration of the two fake backends."""
    from qiskit_ibm_runtime.fake_provider import FakeFez, FakeKingston
    out = {}
    for name, be in (("ibm_fez", FakeFez()), ("ibm_kingston", FakeKingston())):
        t2 = [qp.t2 for qp in be.target.qubit_properties if qp is not None and qp.t2 is not None]
        t1 = [qp.t1 for qp in be.target.qubit_properties if qp is not None and qp.t1 is not None]
        props = be.properties()
        out[name] = dict(median_T2_us=float(np.median(t2)) * 1e6, median_T1_us=float(np.median(t1)) * 1e6,
                         qubits_with_T2=len(t2), calibration=str(props.last_update_date) if props is not None else None)
    return out


def F_of(cz, n, t_us, kappa, T2, e_cz=E_CZ, e_ro=E_RO):
    return (1 - e_cz) ** cz * (1 - e_ro) ** n * np.exp(-kappa * n * t_us / T2)


def q_of(F, pL, Lfrac):
    return F * pL + (1 - F) * Lfrac


# ------------------------------------------------------------------ December
def december(data, T2):
    plan = {g["id"]: g for g in json.load(open(os.path.join(data, "witness_test_plan.json")))["graphs"]}
    pred = json.load(open(os.path.join(data, "witness_test_predictions.json")))["predictions"]
    pred = {p["key"]: p for p in (pred.values() if isinstance(pred, dict) else pred)}
    gc = pd.read_csv(os.path.join(data, "witness_gatecounts_december.csv"))
    runs = pd.read_csv(os.path.join(data, "witness_test_runs.csv"))
    rows = []
    for _, r in runs.iterrows():
        g = plan[r.graph]
        c = gc[(gc.graph == r.graph) & (gc.device == r.device)].iloc[0]
        if int(c.cz) != int(r.cz):
            raise SystemExit(f"{r.key}: {c.cz} CZ gates in witness_gatecounts_december.csv, {r.cz} in the run")
        rows.append(dict(key=r.key, graph=r.graph, device=r.device, n=int(r.n), cz=int(r.cz),
                         depth=int(pred[r.key]["depth"]), duration_us=float(c.duration_us), T2_us=T2[r.device]["median_T2_us"],
                         e_cz=float(r.execution_median_cz_error), e_ro=float(r.execution_median_readout_error),
                         pL=float(g["noiseless_pL"]), Lfrac=float(g["L_size"]) / 2 ** int(r.n), shots=int(r.shots),
                         K=int(r.witness_shots), registered_F=float(r.predicted_F), registered_K=float(r.predicted_witness_shots)))
    D = pd.DataFrame(rows)
    D["nt_over_T2"] = D.n * D.duration_us / D.T2_us
    F0 = F_of(D.cz, D.n, D.duration_us, 0.0, D.T2_us, D.e_cz, D.e_ro)
    if not np.allclose(F0, D.registered_F, rtol=1e-9):
        raise SystemExit("kappa = 0 does not reproduce the registered F")
    return D


def predict(D, kappa):
    F = F_of(D.cz, D.n, D.duration_us, kappa, D.T2_us, D.e_cz, D.e_ro)
    return D.shots * q_of(F, D.pL, D.Lfrac)


def loglik(D, kappa):
    q = predict(D, kappa) / D.shots
    return float(np.sum(D.K * np.log(q) + (D.shots - D.K) * np.log1p(-q)))


def fit_ml(D):
    res = minimize_scalar(lambda k: -loglik(D, k), bounds=(0.0, 5.0), method="bounded", options=dict(xatol=1e-6))
    return float(res.x)


def fit_median(D):
    f = lambda k: float(np.median(D.K / predict(D, k))) - 1.0
    if f(0.0) >= 0:
        return 0.0
    return float(brentq(f, 0.0, 5.0, xtol=1e-9)) if f(5.0) > 0 else 5.0


def describe(D, kappa):
    Kp = predict(D, kappa)
    ratio = D.K / Kp
    lo, hi = binom.ppf(0.025, D.shots, Kp / D.shots), binom.ppf(0.975, D.shots, Kp / D.shots)
    pearson = float(np.sum((D.K - Kp) ** 2 / (Kp * (1 - Kp / D.shots))))
    rd, pd_ = spearmanr(D.depth, ratio)
    rt, pt = spearmanr(D.nt_over_T2, ratio)
    return dict(kappa=kappa, median_ratio=float(np.median(ratio)), min_ratio=float(ratio.min()), max_ratio=float(ratio.max()),
                spearman_ratio_depth=float(rd), spearman_p_depth=float(pd_), spearman_ratio_nt=float(rt), spearman_p_nt=float(pt),
                runs_in_95_interval=int(((D.K >= lo) & (D.K <= hi)).sum()), runs_below=int((D.K < lo).sum()),
                runs_above=int((D.K > hi).sum()), pearson_dispersion=pearson / (len(D) - 1), loglik=loglik(D, kappa))


def december_part(data, out, T2):
    D = december(data, T2)
    k_ml, k_med = fit_ml(D), fit_median(D)
    rng = np.random.default_rng(SEED)
    graphs = D.graph.unique()
    boot_ml, boot_med = [], []
    for _ in range(BOOT):
        pick = rng.choice(graphs, len(graphs))
        B = pd.concat([D[D.graph == g] for g in pick], ignore_index=True)
        boot_ml.append(fit_ml(B))
        boot_med.append(fit_median(B))
    loo = []
    for g in graphs:
        tr, te = D[D.graph != g], D[D.graph == g]
        k = fit_ml(tr)
        Kp = predict(te, k)
        for (_, r), kp in zip(te.iterrows(), Kp):
            lo, hi = binom.ppf(0.025, r.shots, kp / r.shots), binom.ppf(0.975, r.shots, kp / r.shots)
            loo.append(dict(key=r.key, kappa_without_graph=k, K=int(r.K), K_pred=float(kp), ratio=float(r.K / kp), inside=bool(lo <= r.K <= hi)))
    L = pd.DataFrame(loo)
    for k in KAPPAS + (k_ml,):
        D[f"K_pred_kappa_{k:.4g}"] = predict(D, k)
    D["K_pred_loo"] = D.key.map(dict(zip(L.key, L.K_pred)))
    D.to_csv(os.path.join(out, "noise_depth_december.csv"), index=False)
    models = [dict(model=name, **describe(D, k)) for name, k in
              (("registered (kappa = 0)", 0.0), ("kappa = 1/2", 0.5), ("kappa = 1", 1.0), ("fitted, maximum likelihood", k_ml),
               ("fitted, median ratio one", k_med))]
    num = dict(T2=T2, kappa_ml=k_ml, kappa_ml_interval95=[float(np.percentile(boot_ml, 2.5)), float(np.percentile(boot_ml, 97.5))],
               kappa_median=k_med, kappa_median_interval95=[float(np.percentile(boot_med, 2.5)), float(np.percentile(boot_med, 97.5))],
               models=models,
               leave_one_graph_out=dict(median_ratio=float(L.ratio.median()), min_ratio=float(L.ratio.min()), max_ratio=float(L.ratio.max()),
                                        runs_in_95_interval=int(L.inside.sum()), runs=len(L),
                                        kappa_range=[float(L.kappa_without_graph.min()), float(L.kappa_without_graph.max())]),
               duration_us_range=[float(D.duration_us.min()), float(D.duration_us.max())],
               depth_range=[int(D.depth.min()), int(D.depth.max())],
               idle_factor_at_kappa_ml=[float(np.exp(-k_ml * D.nt_over_T2.max())), float(np.exp(-k_ml * D.nt_over_T2.min()))],
               idle_factor_at_kappa_1=[float(np.exp(-D.nt_over_T2.max())), float(np.exp(-D.nt_over_T2.min()))])
    return D, num


# ------------------------------------------------------------------ witness-scale map
def witness_part(data, out, T2_fez, kappa_hat):
    w = pd.read_csv(os.path.join(data, "witness_scale.csv"), dtype={"q": str, "d_target": str})
    w["q"] = w.q.fillna("")
    w["d_target"] = w.d_target.fillna("")
    key = ["family", "q", "d_target", "inst", "n"]
    for name, path in (("serial", "witness_gatecounts.csv"), ("colour", "witness_gatecounts_colour.csv")):
        g = pd.read_csv(os.path.join(data, path), dtype={"q": str, "d_target": str})
        g["q"] = g.q.fillna("")
        g["d_target"] = g.d_target.fillna("").astype(str).str.replace(r"\.0$", "", regex=True)
        g = g[key + ["conflicts", "cz", "depth", "duration_us"]].rename(columns=dict(conflicts=f"conflicts_{name}", cz=f"cz_{name}",
                                                                                     depth=f"depth_{name}", duration_us=f"t_{name}"))
        w = w.merge(g, on=key, how="left", validate="many_to_one")
        if w[f"cz_{name}"].isna().any() or (w[f"conflicts_{name}"] != w.conflicts).any():
            raise SystemExit(f"{path} does not match witness_scale.csv")
    w["fam"] = np.where(w.family == "conflicts", "d=" + w.d_target, "q=" + w.q)
    models = dict(
        assumed=F_of(3 * w.conflicts, w.n, 0.0, 0.0, T2_fez),
        transpiled=F_of(w.cz_serial, w.n, 0.0, 0.0, T2_fez),
        transpiled_idle=F_of(w.cz_serial, w.n, w.t_serial, KAPPA, T2_fez),
        layers_idle=F_of(w.cz_colour, w.n, w.t_colour, KAPPA, T2_fez),
        best_idle=np.maximum(F_of(w.cz_serial, w.n, w.t_serial, KAPPA, T2_fez), F_of(w.cz_colour, w.n, w.t_colour, KAPPA, T2_fez)),
        best_idle_fit=np.maximum(F_of(w.cz_serial, w.n, w.t_serial, kappa_hat, T2_fez), F_of(w.cz_colour, w.n, w.t_colour, kappa_hat, T2_fez)),
        best_idle_1=np.maximum(F_of(w.cz_serial, w.n, w.t_serial, 1.0, T2_fez), F_of(w.cz_colour, w.n, w.t_colour, 1.0, T2_fez)))
    bad = w[w.gs_infeasible].copy()
    for m, F in models.items():
        bad[f"F_{m}"] = F[w.gs_infeasible].values
        for S in (4096, 32768):
            bad[f"det{S}_{m}"] = 1 - (1 - q_of(bad[f"F_{m}"], bad.pL, bad.L_frac)) ** S
    for S in (4096, 32768):
        bad[f"det{S}_uniform"] = 1 - (1 - bad.L_frac) ** S
    bad.to_csv(os.path.join(out, "witness_scale_noise_models.csv"), index=False)
    rows = []
    for (r, fam, n), g in bad.groupby(["r", "fam", "n"]):
        row = dict(r=r, fam=fam, n=n, graphs=len(g), cz_per_conflict_serial=float((g.cz_serial / g.conflicts).median()),
                   cz_per_conflict_layers=float((g.cz_colour / g.conflicts).median()), duration_us_serial=float(g.t_serial.median()),
                   duration_us_layers=float(g.t_colour.median()))
        for m in list(models) + ["uniform"]:
            if m != "uniform":
                row[f"median_F_{m}"] = float(g[f"F_{m}"].median())
            for S in (4096, 32768):
                row[f"caught{S}_{m}"] = int((g[f"det{S}_{m}"] > 0.95).sum())
        rows.append(row)
    summ = pd.DataFrame(rows)
    summ.to_csv(os.path.join(out, "witness_scale_noise_summary.csv"), index=False)
    num = {}
    for r in (0.5, 0.75):
        b = bad[bad.r == r]
        fam_tot = {}
        for fam, g in b.groupby("fam"):
            fam_tot[fam] = dict(graphs=len(g), **{f"caught{S}_{m}": int((g[f"det{S}_{m}"] > 0.95).sum())
                                                  for m in list(models) + ["uniform"] for S in (4096, 32768)})
        dense = b[b.fam.isin(["q=0.35", "q=0.65"]) & (b.n > 16)]
        num[f"r{r}"] = dict(by_family=fam_tot, dense_beyond_16_graphs=len(dense),
                            dense_beyond_16_missed_share={m: float(1 - (dense[f"det4096_{m}"] > 0.95).mean()) for m in models})
    cpc = {}
    for fam, g in w.groupby("fam"):
        cpc[fam] = dict(serial=[float((g.cz_serial / g.conflicts).min()), float((g.cz_serial / g.conflicts).max())],
                        layers=[float((g.cz_colour / g.conflicts).min()), float((g.cz_colour / g.conflicts).max())],
                        duration_us_serial=[float(g.t_serial.min()), float(g.t_serial.max())],
                        duration_us_layers=[float(g.t_colour.min()), float(g.t_colour.max())])
    num["cz_per_conflict_and_duration_by_family"] = cpc
    num["median_F_by_family_n10_n22"] = {m: {fam: [float(g[g.n == 10][f"F_{m}"].median()), float(g[g.n == 22][f"F_{m}"].median())]
                                             for fam, g in bad[bad.r == 0.5].groupby("fam")} for m in models}
    return summ, num


# ------------------------------------------------------------------ paths
def paths_part(data, out, T2_fez, kappa_hat):
    p = pd.read_csv(os.path.join(data, "path_scale.csv"))
    gc = pd.read_csv(os.path.join(data, "path_gatecounts.csv"))
    gc = gc[gc.device == "ibm_fez"].pivot(index="n", columns="order", values=["cz", "duration_us", "depth"])
    bad = p[p.gs_infeasible].copy()
    bad["cz2"] = 2 * (bad.n - 1)
    for o in ("two_layers", "serial"):
        bad[f"t_{o}"] = bad.n.map(gc[("duration_us", o)])
        bad[f"cz_{o}"] = bad.n.map(gc[("cz", o)])
    if (bad.cz_two_layers != bad.cz2).any() or (bad.cz_serial != bad.cz2).any():
        raise SystemExit("a path circuit did not transpile to two CZ gates per conflict")
    models = dict(registered_x0_67=0.67 * F_of(bad.cz2, bad.n, 0.0, 0.0, T2_fez),
                  registered_x0_13=0.13 * F_of(bad.cz2, bad.n, 0.0, 0.0, T2_fez),
                  two_layers_idle=F_of(bad.cz2, bad.n, bad.t_two_layers, KAPPA, T2_fez),
                  serial_idle=F_of(bad.cz2, bad.n, bad.t_serial, KAPPA, T2_fez),
                  two_layers_idle_fit=F_of(bad.cz2, bad.n, bad.t_two_layers, kappa_hat, T2_fez),
                  two_layers_idle_1=F_of(bad.cz2, bad.n, bad.t_two_layers, 1.0, T2_fez))
    for m, F in models.items():
        bad[f"F_{m}"] = F
        for S in (4096, 16384):
            bad[f"det{S}_{m}"] = 1 - (1 - q_of(F, bad.pL, bad.uniform_reach_hi)) ** S
    for c in ("detect_cz2_x0.67_16384", "detect_cz2_x0.13_16384"):           # the table's old columns reproduce
        m = "registered_x0_67" if "0.67" in c else "registered_x0_13"
        if not np.allclose(bad[c], bad[f"det16384_{m}"], atol=1e-9):
            raise SystemExit(f"{c} does not reproduce")
    bad.to_csv(os.path.join(out, "path_noise_models.csv"), index=False)
    rows = []
    for (r, n), g in bad.groupby(["r", "n"]):
        row = dict(r=r, n=n, too_small=len(g), duration_us_two_layers=float(g.t_two_layers.iloc[0]),
                   duration_us_serial=float(g.t_serial.iloc[0]))
        for m in models:
            row[f"F_{m}"] = float(g[f"F_{m}"].median())
            for S in (4096, 16384):
                row[f"caught{S}_{m}"] = int((g[f"det{S}_{m}"] > 0.95).sum())
        rows.append(row)
    summ = pd.DataFrame(rows)
    summ.to_csv(os.path.join(out, "path_noise_summary.csv"), index=False)
    return summ


# ------------------------------------------------------------------ the scale test
def scale_part(data, out, T2, kappa_hat):
    plan = json.load(open(os.path.join(data, "scale_test_plan.json")))
    gc = pd.read_csv(os.path.join(data, "path_gatecounts.csv"))
    shots = 16384
    rows = []
    for g in plan["graphs"]:
        n = int(g["n"])
        for dev in ("ibm_fez", "ibm_kingston"):
            c = gc[(gc.n == n) & (gc.device == dev) & (gc.order == "two_layers")].iloc[0]
            F = float(F_of(2 * (n - 1), n, float(c.duration_us), KAPPA, T2[dev]["median_T2_us"]))
            q = q_of(F, float(g["noiseless_pL"]), float(g["uniform_reach_hi"]))
            Ff = float(F_of(2 * (n - 1), n, float(c.duration_us), kappa_hat, T2[dev]["median_T2_us"]))
            qf = q_of(Ff, float(g["noiseless_pL"]), float(g["uniform_reach_hi"]))
            Fr = float(g["design_prediction"]["F_scaled"])
            qr = q_of(Fr, float(g["noiseless_pL"]), float(g["uniform_reach_hi"]))
            rows.append(dict(graph=g["id"], device=dev, n=n, r=g["r"], cz=2 * (n - 1), duration_us=float(c.duration_us),
                             F_depth_model=F, expected_witness_shots_depth_model=shots * q, p_detect_depth_model=1 - (1 - q) ** shots,
                             F_fitted_kappa=Ff, expected_witness_shots_fitted_kappa=shots * qf,
                             F_registered=Fr, expected_witness_shots_registered=shots * qr, p_detect_registered=1 - (1 - qr) ** shots))
    S = pd.DataFrame(rows)
    S.to_csv(os.path.join(out, "scale_test_depth_model.csv"), index=False)
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="data")
    a = ap.parse_args()
    T2 = fake_T2()
    D, num = december_part(a.data, a.out, T2)
    k = num["kappa_ml"]
    summ, wnum = witness_part(a.data, a.out, T2["ibm_fez"]["median_T2_us"], k)
    psumm = paths_part(a.data, a.out, T2["ibm_fez"]["median_T2_us"], k)
    S = scale_part(a.data, a.out, T2, k)
    num.update(witness_scale=wnum, paths=psumm.to_dict("records"), scale_test=S.to_dict("records"),
               e_cz=E_CZ, e_ro=E_RO, kappa_used=KAPPA, note="Numbers of noise_depth.py. The maps use kappa = 1/2; *_fit uses the fitted maximum-likelihood kappa, *_1 kappa = 1.")
    with open(os.path.join(a.out, "noise_depth_numbers.json"), "w", newline="\n") as fh:
        json.dump(num, fh, indent=1, default=float)
    pd.set_option("display.width", 220)
    print("T2:", json.dumps(T2))
    print(pd.DataFrame(num["models"]).round(3).to_string(index=False))
    print("kappa ML", round(k, 3), num["kappa_ml_interval95"], "| median", round(num["kappa_median"], 3), num["kappa_median_interval95"])
    print("leave one graph out:", num["leave_one_graph_out"])
    print("r = 0.5 by family:", json.dumps(wnum["r0.5"]["by_family"]))
    print("dense beyond 16 missed, r = 0.5:", wnum["r0.5"]["dense_beyond_16_missed_share"])
    print(psumm.round(3).to_string(index=False))
    print(S.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
