"""sim_tables.py -- the tables and numbers of sections 4 to 6 of the paper, from the simulation tables.

    python scripts/sim_tables.py [--out FOLDER]       (from the repository root)

Needs numpy, pandas, scipy and statsmodels. Reads three tables that the simulation scripts write:
  data/law_scale.csv       scripts/load_law.py      (section 4: 93,600 cases, 4 to 16 nodes)
  data/witness_scale.csv   scripts/witness_scale.py (section 5: 1,560 cases, 10 to 22 qubits)
  data/cardinality_law.csv scripts/cardinality_law.py (section 6: 10,400 cases)
and writes, to data/ unless --out names another folder:
  sim_tables.json                  every number of sections 4 to 6 that the paper quotes
  law_scale_fits.csv               table 1: logistic models of the mode's class, intervals clustered by graph
  law_scale_thresholds.csv         table 2: half-way loads by weight pool and graph family, clustered intervals
  law_scale_threshold_by_ratio.csv half-way load at each penalty ratio
  law_scale_bins.csv               table 3: the mode as a test of the penalty, by load
  witness_scale_summary.csv        figure 3: reach of the cost witness by family and size, with uniform sampling
  cardinality_table.csv            table 4

Definitions as in the paper. The load is lambda = r * (max weight / mean weight) * (mean conflicts per node); the mode
shows a too-small penalty when the most probable string is infeasible; a run of N shots catches the error when it
contains a witness string with probability above 0.95, 1 - (1 - q)^N with q = F p(L) + (1 - F) |L| / 2^n, where
F = (1 - 0.0024)^(3 x conflicts) (1 - 0.0107)^n from the December test's calibration medians (three CZ gates per
conflict is an assumption) and F = 1 for the noiseless counts. Intervals of the logistic fits are 95% Wald intervals
clustered by graph, since each graph enters once per penalty ratio; half-way loads use the delta method.
"""
import argparse
import json
import os
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm

warnings.filterwarnings("ignore")
DATA = "data"
E_CZ, E_RO = 2.4e-3, 1.07e-2
BINS = [0, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 7, np.inf]
POOLS = ("docking", "uniform", "constant")


def logit(df, cols, cluster=True):
    model = sm.Logit(df.y, sm.add_constant(df[cols]))
    plain = model.fit(disp=0)
    return plain, (model.fit(disp=0, cov_type="cluster", cov_kwds={"groups": df.graph}) if cluster else plain)


def half_way(df, x):
    """Load at which the fitted share of infeasible modes is one half, with a delta-method interval (clustered)."""
    _, res = logit(df, [x])
    b0, b1 = res.params["const"], res.params[x]
    V = res.cov_params().loc[["const", x], ["const", x]].to_numpy()
    t = -b0 / b1; g = np.array([-1 / b1, b0 / b1 ** 2]); se = float(np.sqrt(g @ V @ g))
    return float(np.exp(t)), float(np.exp(t - 1.96 * se)), float(np.exp(t + 1.96 * se))


def law(out):
    L = pd.read_csv(os.path.join(DATA, "law_scale.csv"))
    L["lam"] = L.r * L.mean_d / L.mean_w_rel          # penalty load in units of the mean weight
    L["lam_w"] = L.r * L.mean_d                       # the same in units of the largest weight, r * dbar
    L["y"] = (L.mode_cls == "infeasible").astype(int)
    L["det4096"] = 1 - (1 - L.pL.clip(0, 1)) ** 4096
    N = dict(cases=len(L), graphs=int(L.drop_duplicates(["pool", "family", "q", "d_target", "inst", "n"]).shape[0]),
             too_small=int(L.gs_infeasible.sum()), sufficient=int((~L.gs_infeasible).sum()),
             closed_form_max_abs_diff=float((L.expected_cost - L.expected_cost_exact).abs().max()))
    T = L[L.gs_infeasible].copy()
    T["loglam"] = np.log(T.lam); T["loglamw"] = np.log(T.lam_w); T["size4"] = T.n / 4.0
    T["graph"] = T.groupby(["pool", "family", "q", "d_target", "inst", "n"], dropna=False).ngroup()

    rows = []                                                              # table 1
    for name, cols in (("Size", ["size4"]), ("Load", ["loglam"]), ("Load, size", ["loglam", "size4"]),
                       ("Load, ratio", ["loglam", "r"]), ("Load, ratio, size", ["loglam", "r", "size4"])):
        plain, cl = logit(T, cols)
        ci, pci = cl.conf_int(), plain.conf_int()
        for c in cols:
            rows.append(dict(model=name, pseudo_r2=plain.prsquared, term={"loglam": "log load", "r": "ratio", "size4": "size per 4 nodes"}[c],
                             coef=cl.params[c], lo=ci.loc[c, 0], hi=ci.loc[c, 1], plain_lo=pci.loc[c, 0], plain_hi=pci.loc[c, 1]))
    fits = pd.DataFrame(rows); fits.to_csv(os.path.join(out, "law_scale_fits.csv"), index=False)

    thr = []                                                               # table 2
    for (pool, fam), d in T.groupby(["pool", "family"]):
        a, b = half_way(d, "loglam"), half_way(d, "loglamw")
        thr.append(dict(pool=pool, family=fam, cases=len(d), graphs=int(d.graph.nunique()), l50=a[0], l50_lo=a[1], l50_hi=a[2],
                        w50=b[0], w50_lo=b[1], w50_hi=b[2]))
    thr = pd.DataFrame(thr); thr.to_csv(os.path.join(out, "law_scale_thresholds.csv"), index=False)
    byr = []
    for r, d in T.groupby("r"):
        a = half_way(d, "loglam"); byr.append(dict(r=r, cases=len(d), l50=a[0], lo=a[1], hi=a[2]))
    byr = pd.DataFrame(byr); byr.to_csv(os.path.join(out, "law_scale_threshold_by_ratio.csv"), index=False)

    L["bin"] = pd.cut(L.lam, BINS)                                          # table 3 (lambda = 0 falls in no bin)
    rows = []
    for b, g in L.groupby("bin", observed=True):
        bad, ok = g[g.gs_infeasible], g[~g.gs_infeasible]; hid = bad[bad.y == 0]
        rows.append(dict(load_bin=str(b), too_small=len(bad), shows=int(bad.y.sum()), sens=bad.y.mean(), sufficient=len(ok),
                         false_alarms=int(ok.y.sum()), fa=ok.y.mean() if len(ok) else np.nan, hidden=len(hid),
                         hidden_clique=int((hid.mode_cls == "clique").sum()), hidden_empty=int((hid.mode_cls == "empty").sum()),
                         witness_det95=float((bad.det4096 > 0.95).mean())))
    bins = pd.DataFrame(rows); bins.to_csv(os.path.join(out, "law_scale_bins.csv"), index=False)
    N["cases_without_conflicts"] = int((L.mean_d == 0).sum())

    hasc = L.mean_d > 0                                                     # mechanism (section 4.3)
    agree = (L.marg_cls == "infeasible") == (L.mode_cls == "infeasible")
    N["mechanism"] = dict(cases_with_conflicts=int(hasc.sum()), agree=int(agree[hasc].sum()), agree_share=float(agree[hasc].mean()),
                          agree_too_small=float(agree[hasc & L.gs_infeasible].mean()), agree_sufficient=float(agree[hasc & ~L.gs_infeasible].mean()),
                          marginal_string_is_mode=float(L[hasc].marg_is_mode.astype(bool).mean()))
    bad = L[L.gs_infeasible]
    N["noiseless_witness_4096_by_n"] = {int(n): [int((g.det4096 > 0.95).sum()), len(g)] for n, g in bad.groupby("n")}
    return N, fits, thr, byr, bins


def witness(out):
    w = pd.read_csv(os.path.join(DATA, "witness_scale.csv"))
    w["fam"] = np.where(w.family == "conflicts", "d=" + w.d_target.fillna(0).astype(int).astype(str), "q=" + w.q.astype(str))
    w["F"] = (1 - E_CZ) ** (3 * w.conflicts) * (1 - E_RO) ** w.n
    for S in (4096, 32768):
        w[f"det{S}"] = 1 - (1 - (w.F * w.pL + (1 - w.F) * w.L_frac)) ** S
        w[f"unif{S}"] = 1 - (1 - w.L_frac) ** S
    gi = w[w.gs_infeasible].copy()
    summ = gi.groupby(["r", "fam", "n"]).agg(graphs=("pL", "size"), median_pL=("pL", "median"), median_L_frac=("L_frac", "median"),
                                             det_4096=("det4096", lambda s: (s > 0.95).mean()), k4096=("det4096", lambda s: int((s > 0.95).sum())),
                                             det_32768=("det32768", lambda s: (s > 0.95).mean()), k32768=("det32768", lambda s: int((s > 0.95).sum())),
                                             unif_4096=("unif4096", lambda s: (s > 0.95).mean()), ku4096=("unif4096", lambda s: int((s > 0.95).sum())),
                                             unif_32768=("unif32768", lambda s: (s > 0.95).mean()), ku32768=("unif32768", lambda s: int((s > 0.95).sum())),
                                             median_F=("F", "median"), mode_shows=("mode_cls", lambda s: (s == "infeasible").mean()),
                                             median_mode_prob=("mode_prob", "median")).reset_index()
    summ["median_enrichment"] = gi.assign(e=gi.pL / gi.L_frac).groupby(["r", "fam", "n"])["e"].median().values
    cols = list(summ.columns); cols.remove("median_enrichment"); cols.insert(cols.index("median_L_frac") + 1, "median_enrichment")
    summ = summ[cols]
    summ.to_csv(os.path.join(out, "witness_scale_summary.csv"), index=False)
    g5 = gi[gi.r == 0.5]
    caught = {}
    for fam, g in g5.groupby("fam"):                                        # reach with F scaled down (section 5.1)
        row = dict(graphs=len(g))
        for s in (1.0, 0.67, 0.13):
            F = np.clip(s * g.F, 0, 1); q = F * g.pL + (1 - F) * g.L_frac
            row[f"caught_F_x{s:g}"] = int((1 - (1 - q) ** 4096 > 0.95).sum())
        caught[fam] = row
    dense = g5[g5.fam.isin(["q=0.35", "q=0.65"]) & (g5.n > 16)]
    N = dict(cases=len(w), too_small=int(w.gs_infeasible.sum()), r05_by_family=caught,
             dense_beyond_16_missed_share=float(1 - (dense.det4096 > 0.95).mean()), dense_beyond_16_graphs=len(dense))
    return N, summ


def cardinality(out):
    car = pd.read_csv(os.path.join(DATA, "cardinality_law.csv"))
    car["det4096"] = 1 - (1 - car.pL.clip(0, 1)) ** 4096
    car["kfrac"] = np.where(car.k == car.n // 2, "half", "quarter")
    bad, ok = car[car.gs_infeasible], car[~car.gs_infeasible]
    q75 = ok[(ok.kfrac == "quarter") & (ok.r == 0.75)]
    dom = ok[ok.pen_share > 0.9]
    rows = [dict(row="Mode shows a too-small penalty", k=int(bad.mode_infeasible.sum()), m=len(bad)),
            dict(row="Mode flags a sufficient penalty", k=int(ok.mode_infeasible.sum()), m=len(ok)),
            dict(row="  at k = floor(n/4), r = 0.75", k=int(q75.mode_infeasible.sum()), m=len(q75)),
            dict(row="  when the penalty dominates the local fields (share above 0.9)", k=int(dom.mode_infeasible.sum()), m=len(dom))]
    small = bad[bad.n <= 11]
    rows.append(dict(row="Witness, 4 to 11 variables", k=int((small.det4096 > 0.95).sum()), m=len(small)))
    for n, g in bad[bad.n >= 12].groupby("n"):
        rows.append(dict(row=f"Witness, {n} variables", k=int((g.det4096 > 0.95).sum()), m=len(g)))
    tab = pd.DataFrame(rows); tab["share"] = tab.k / tab.m
    tab.to_csv(os.path.join(out, "cardinality_table.csv"), index=False)
    agree = car.marg_infeasible == car.mode_infeasible
    N = dict(cases=len(car), too_small_by_r={str(r): int(v) for r, v in bad.groupby("r").size().items()},
             marginal_agrees=float(agree.mean()), marginal_agrees_too_small=float(agree[car.gs_infeasible].mean()),
             marginal_agrees_sufficient=float(agree[~car.gs_infeasible].mean()),
             median_pL_by_n={int(n): float(g.pL.median()) for n, g in bad.groupby("n")})
    return N, tab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=DATA)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    nl, fits, thr, byr, bins = law(a.out)
    nw, summ = witness(a.out)
    nc, tab = cardinality(a.out)
    res = dict(note="Numbers of sections 4 to 6 of the paper, recomputed by scripts/sim_tables.py from the simulation tables.",
               law=nl, fits=fits.to_dict("records"), thresholds=thr.to_dict("records"), threshold_by_ratio=byr.to_dict("records"),
               bins=bins.to_dict("records"), witness_scale=nw, cardinality=nc, cardinality_table=tab.to_dict("records"))
    with open(os.path.join(a.out, "sim_tables.json"), "w", newline="\n") as fh:
        json.dump(res, fh, indent=1, default=float)
    pd.set_option("display.width", 200)
    print(f"section 4: {nl['cases']:,} cases, {nl['too_small']:,} with a too-small penalty; {nl['cases_without_conflicts']} without conflicts")
    print(fits.round(3).to_string(index=False))
    print(thr.round(2).to_string(index=False))
    print(byr.round(2).to_string(index=False))
    m = nl["mechanism"]
    print(f"mechanism: {m['agree']:,} of {m['cases_with_conflicts']:,} agree ({m['agree_share']:.3f}); exact string {m['marginal_string_is_mode']:.3f}")
    print("section 5, r = 0.5:", json.dumps(nw["r05_by_family"]), f"| denser graphs beyond 16 qubits missed: {nw['dense_beyond_16_missed_share']:.2f}")
    print("section 6:"); print(tab.round(2).to_string(index=False))
    print(f"wrote sim_tables.json and six tables to {a.out}")


if __name__ == "__main__":
    main()
