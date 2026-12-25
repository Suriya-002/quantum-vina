"""law_form.py -- does the penalty load have the right form, and does the law hold out of sample?

Section 4 summarizes the mode's class by the penalty load lambda = r (max weight / mean weight) (mean conflicts per
node). This script tests that summary on the too-small cases of data/law_scale.csv (scripts/load_law.py):
  models    logistic fits of 'the mode shows the error' (intervals clustered by graph): log lambda; its three factors
            log r, log d (mean conflicts per node) and log s (max weight / mean weight) as separate terms, with a Wald
            test of the equal coefficients that lambda implies; the same with size; the share of nodes whose local
            field h_i = w_i / 2 - P d_i / 4 is positive (the mechanism of section 4.2) as a rival; and both together
  holdout   the one-term and three-term models fitted on part of the cases and scored on the rest (AUC, Brier score,
            calibration): fitted at 4 to 12 nodes and scored at 13 to 16; each weight pool left out in turn; each
            graph family left out in turn
  halfway   the half-way load by size in the fixed-degree family, where the load does not change with size
  outside   two designs outside section 4's weight pools, 12-node paths with weights u^a (u uniform on [0, 1)): at
            r = 0.75 with a uniform on [0, 3), and at r = 0.9 with a uniform on [0, 1.5) (the design of the fourth
            hardware test, scripts/load_sweep.py, drawn here from its own seed); share of too-small cases whose mode
            shows, by load, against the law's prediction at that ratio
and writes, to data/ unless --out names another folder: law_form_models.csv, law_form_holdout.csv,
law_form_halfway_by_size.csv, law_form_outside.csv and law_form_numbers.json.

    python scripts/law_form.py [--out FOLDER]        (from the repository root; needs numpy, pandas, statsmodels)
"""
import argparse
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import load_law as ll  # noqa: E402

warnings.filterwarnings("ignore")
DATA = "data"
OUTSIDE = [dict(name="r0.75_a0-3", r=0.75, a_max=3.0, seed=20261229, draws=2500),
           dict(name="r0.9_a0-1.5", r=0.9, a_max=1.5, seed=20261233, draws=2500)]
BINS = [0, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 8, np.inf]


def auc(y, s):
    """Area under the ROC curve of score s for outcome y (Mann-Whitney form, ties counted one half)."""
    y = np.asarray(y, bool)
    s = np.asarray(s, float)
    r = pd.Series(s).rank().to_numpy()
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def fit(df, cols, cluster=True):
    m = sm.Logit(df.y, sm.add_constant(df[cols]))
    plain = m.fit(disp=0)
    cl = m.fit(disp=0, cov_type="cluster", cov_kwds={"groups": df.graph}) if cluster else plain
    return plain, cl


def predict(res, df, cols):
    return np.asarray(res.predict(sm.add_constant(df[cols], has_constant="add")))


def fields_share(seed=20261224, data=DATA, per=100):
    """Share of nodes with a positive local field, for every case of law_scale.csv, from the same generator."""
    wn = ll.docking_pool(data)
    out = []
    for n in range(4, 17):
        for pi, pool in enumerate(("docking", "uniform", "constant")):
            for fam, q, d in ll.families(n):
                rng = np.random.default_rng([seed, n, pi, int(100 * (q or 0)), d or 0])
                for inst in range(per):
                    w = ll.weights(rng, pool, n, wn)
                    ne = ll.bernoulli(rng, n, q) if fam == "density" else ll.regular(rng, n, d)
                    for r in ll.RATIOS:
                        h, _ = ll.ising(w, r * float(np.max(w)), ne)
                        out.append((pool, fam, q, d, inst, n, r, float(np.mean(h > 0))))
    return pd.DataFrame(out, columns=["pool", "family", "q", "d_target", "inst", "n", "r", "pos_share"])


def outside(spec, law):
    rows = []
    ne = [(i, i + 1) for i in range(0, 11, 2)] + [(i, i + 1) for i in range(1, 11, 2)]
    for k in range(spec["draws"]):
        rng = np.random.default_rng([spec["seed"], k])
        a = float(rng.uniform(0.0, spec["a_max"]))
        w = rng.uniform(0.0, 1.0, 12) ** a
        c = ll.case(w, ne, spec["r"])
        if not c["gs_infeasible"]:
            continue
        lam = spec["r"] * c["mean_d"] / c["mean_w_rel"]
        b0, b1 = law[spec["r"]]
        rows.append(dict(design=spec["name"], r=spec["r"], a=a, load=lam, shows=int(c["mode_cls"] == "infeasible"),
                         p_law=float(1 / (1 + np.exp(-(b0 + b1 * np.log(lam)))))))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=DATA)
    a = ap.parse_args()
    L = pd.read_csv(os.path.join(DATA, "law_scale.csv"))
    L["lam"] = L.r * L.mean_d / L.mean_w_rel
    L["y"] = (L.mode_cls == "infeasible").astype(int)
    keys = ["pool", "family", "q", "d_target", "inst", "n", "r"]
    F = fields_share()
    for k in ("q", "d_target"):
        L[k] = L[k].astype(float)
        F[k] = F[k].astype(float)
    L = L.merge(F, on=keys, how="left", validate="one_to_one")
    if L.pos_share.isna().any():
        sys.exit("the regenerated graphs do not match law_scale.csv")
    T = L[L.gs_infeasible].copy()
    T["graph"] = T.groupby(["pool", "family", "q", "d_target", "inst", "n"], dropna=False).ngroup()
    T["log_lam"], T["log_r"], T["log_d"] = np.log(T.lam), np.log(T.r), np.log(T.mean_d)
    T["log_s"], T["size4"] = np.log(1 / T.mean_w_rel), T.n / 4.0
    num = dict(too_small_cases=len(T), graphs=int(T.graph.nunique()))

    # ---------------------------------------------------------------- models
    specs = [("load", ["log_lam"]), ("three factors", ["log_r", "log_d", "log_s"]),
             ("three factors, size", ["log_r", "log_d", "log_s", "size4"]), ("positive-field share", ["pos_share"]),
             ("load, positive-field share", ["log_lam", "pos_share"])]
    rows = []
    for name, cols in specs:
        plain, cl = fit(T, cols)
        ci = cl.conf_int()
        for c in cols:
            rows.append(dict(model=name, term=c, coef=cl.params[c], lo=ci.loc[c, 0], hi=ci.loc[c, 1],
                             pseudo_r2=plain.prsquared, auc=auc(T.y, predict(plain, T, cols)), aic=plain.aic))
        if name == "three factors":
            R = np.array([[0, 1, -1, 0], [0, 0, 1, -1]])
            w = cl.wald_test(R, scalar=True)
            num["wald_equal_coefficients"] = dict(chi2=float(w.statistic), df=2, p=float(w.pvalue))
    M = pd.DataFrame(rows)
    M.to_csv(os.path.join(a.out, "law_form_models.csv"), index=False)

    # ---------------------------------------------------------------- held out
    H = []
    splits = [("fit 4 to 12 nodes, score 13 to 16", T.n <= 12, T.n >= 13)]
    splits += [(f"leave out the {p} pool", T.pool != p, T.pool == p) for p in ("docking", "uniform", "constant")]
    splits += [(f"leave out the {f} family", T.family != f, T.family == f) for f in ("density", "conflicts")]
    for label, tr, te in splits:
        for name, cols in specs[:2]:
            plain, _ = fit(T[tr], cols, cluster=False)
            p = predict(plain, T[te], cols)
            y = T.y[te].to_numpy()
            H.append(dict(split=label, model=name, train=int(tr.sum()), test=int(te.sum()), auc=auc(y, p),
                          brier=float(np.mean((p - y) ** 2)), brier_base=float(np.mean((y.mean() - y) ** 2)),
                          mean_predicted=float(p.mean()), observed=float(y.mean())))
    H = pd.DataFrame(H)
    H.to_csv(os.path.join(a.out, "law_form_holdout.csv"), index=False)

    # ---------------------------------------------------------------- half-way load by size, fixed degree
    S = []
    C = T[T.family == "conflicts"]
    for (dt, n), d in C.groupby(["d_target", "n"]):
        if d.y.nunique() < 2:
            continue
        plain, cl = fit(d, ["log_lam"])
        b0, b1 = cl.params["const"], cl.params["log_lam"]
        V = cl.cov_params().loc[["const", "log_lam"], ["const", "log_lam"]].to_numpy()
        t = -b0 / b1
        g = np.array([-1 / b1, b0 / b1 ** 2])
        se = float(np.sqrt(g @ V @ g))
        S.append(dict(conflicts_per_node=int(dt), n=n, cases=len(d), graphs=int(d.graph.nunique()), l50=float(np.exp(t)),
                      lo=float(np.exp(t - 1.96 * se)), hi=float(np.exp(t + 1.96 * se))))
    S = pd.DataFrame(S)
    for dt, d in S.groupby("conflicts_per_node"):
        rho = float(np.corrcoef(d.n, np.log(d.l50))[0, 1]) if len(d) > 2 else None
        num.setdefault("halfway_by_size", {})[str(dt)] = dict(sizes=[int(x) for x in d.n], l50_min=float(d.l50.min()),
                                                              l50_max=float(d.l50.max()), corr_n_log_l50=rho)
    S.to_csv(os.path.join(a.out, "law_form_halfway_by_size.csv"), index=False)

    # ---------------------------------------------------------------- outside section 4's weight pools
    law = {}
    for r, d in T.groupby("r"):
        plain, _ = fit(d, ["log_lam"], cluster=False)
        law[r] = (float(plain.params["const"]), float(plain.params["log_lam"]))
    O = pd.concat([outside(s, law) for s in OUTSIDE], ignore_index=True)
    O["bin"] = pd.cut(O.load, BINS).astype(str)
    OB = O.groupby(["design", "bin"], sort=False).agg(cases=("shows", "size"), shows=("shows", "mean"),
                                                      law=("p_law", "mean"), load_lo=("load", "min"),
                                                      load_hi=("load", "max")).reset_index()
    OB.to_csv(os.path.join(a.out, "law_form_outside.csv"), index=False)
    num["outside"] = {}
    for s in OUTSIDE:
        d = O[O.design == s["name"]]
        num["outside"][s["name"]] = dict(draws=s["draws"], too_small=len(d), shows=float(d.shows.mean()),
                                         auc_load=auc(d.shows, -np.log(d.load)),
                                         brier_law=float(np.mean((d.p_law - d.shows) ** 2)),
                                         brier_base=float(np.mean((d.shows.mean() - d.shows) ** 2)))
    num["law_by_ratio"] = {str(k): dict(b0=v[0], b1=v[1], l50=float(np.exp(-v[0] / v[1]))) for k, v in law.items()}
    num["models"] = M.groupby("model", sort=False).agg(pseudo_r2=("pseudo_r2", "first"), auc=("auc", "first"),
                                                       aic=("aic", "first")).reset_index().to_dict("records")
    with open(os.path.join(a.out, "law_form_numbers.json"), "w") as fh:
        json.dump(num, fh, indent=1)
    pd.set_option("display.width", 200)
    print(M.round(3).to_string(index=False))
    print(json.dumps({k: v for k, v in num.items() if k not in ("models",)}, indent=1))
    print(H.round(3).to_string(index=False))
    print(S.round(2).to_string(index=False))
    print(OB.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
