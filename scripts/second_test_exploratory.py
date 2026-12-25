"""second_test_exploratory.py -- exploratory analyses of the second pre-registered hardware test (24 December 2026).

Part A is the witness test at 14 to 22 qubits (witness_test.py), part B the load test at 9 to 12 qubits
(load_test.py). Their registered outcomes come from those scripts' --pull step. Everything computed here was added
after the runs and is exploratory: how the observed counts compare with the pre-run noise model, how that comparison
changes with circuit depth, what happens to the mean number of ones, and the class margins with resampling intervals
shown in the paper's figures 5 and 6. Because the two runs of a graph share its circuit, the depth trends and the
comparison of the load test's two arms are also given by graph (graph_level in the JSON), the two runs averaged.

    python scripts/second_test_exploratory.py          (from the repository root)

Reads data/witness_test_plan.json, witness_test_jobs.json, analysis_witness_test.json, load_test_plan.json,
load_test_predictions.json, load_test_jobs.json and analysis_load_test.json. Rebuilds each graph's penalized cost
function, witness set L and exact noiseless depth-one distribution from the plan, stops if any of them differs from
the plan, re-scores every run from its raw counts and stops if a score differs from the runner's, then writes
data/exploratory_second_test.json and data/exploratory_second_test_runs.csv and, if matplotlib is installed,
paper/figures/fig_witness_hardware.png and paper/figures/fig_load_hardware.png.

Bit convention: node i is qubit i and classical bit i, so string index x has node i at (x >> i) & 1.
"""
import csv
import json
import math
import os
import sys

import numpy as np
from scipy.stats import fisher_exact, spearmanr

DATA = os.path.join("data")
SEED = 20261224          # resampling seed for the class-margin intervals of part B
RESAMPLES = 4000
TOL = 1e-9


def load(name):
    with open(os.path.join(DATA, name), encoding="utf-8") as fh:
        return json.load(fh)


def bits_of(n):
    idx = np.arange(2 ** n, dtype=np.int64)
    return [((idx >> i) & 1).astype(np.uint8) for i in range(n)]


def problem(g):
    """Penalized cost C(x) = -sum w_i x_i + P sum_conflicts x_i x_j over all 2^n strings, feasibility and L."""
    n, w, P = g["n"], np.asarray(g["weights"], float), float(g["P"])
    b = bits_of(n)
    E = np.zeros(2 ** n)
    for i in range(n):
        E -= w[i] * b[i]
    viol = np.zeros(2 ** n, np.int16)
    for i, j in g["conflicts"]:
        viol += b[i] & b[j]
    E += P * viol
    infeas = viol > 0
    best = E[~infeas].min()
    L = np.flatnonzero(infeas & (E < best - TOL * max(1.0, abs(best))))
    ones = np.zeros(2 ** n, np.int16)
    for i in range(n):
        ones += b[i]
    return E, infeas, best, L, ones


def depth_one(E, n, gamma, beta):
    """Exact output distribution of e^{-i beta sum X} e^{-i gamma C} |+>^n (C and its Ising form differ by a constant)."""
    psi = np.exp(-1j * gamma * E) / math.sqrt(2.0 ** n)
    c, s = math.cos(beta), -1j * math.sin(beta)
    for q in range(n):
        v = psi.reshape(-1, 2, 2 ** q)            # middle axis is bit q
        a0 = v[:, 0, :].copy()
        a1 = v[:, 1, :].copy()
        v[:, 0, :] = c * a0 + s * a1
        v[:, 1, :] = s * a0 + c * a1
    return np.abs(psi) ** 2


def counts_vector(counts, n):
    out = np.zeros(2 ** n)
    for s, v in counts.items():
        out[int(s.replace(" ", ""), 2)] = v
    return out


def cls_of(x, conflicts):
    if any(((x >> i) & 1) and ((x >> j) & 1) for i, j in conflicts):
        return "infeasible"
    return "empty" if x == 0 else "clique"


def rebuild(plan):
    graphs = {}
    for g in plan["graphs"]:
        E, infeas, best, L, ones = problem(g)
        if sorted(L.tolist()) != sorted(g["L"]):
            sys.exit(f"{g['id']}: the witness set rebuilt from the plan differs from the plan's; stopping")
        p = depth_one(E, g["n"], g["gamma"], g["beta"])
        mode = int(np.argmax(p))
        if bits(mode, g["n"]) != g["noiseless_mode"]:
            sys.exit(f"{g['id']}: the noiseless mode rebuilt from the plan differs from the plan's; stopping")
        graphs[g["id"]] = dict(g=g, infeas=infeas, L=L, Lset=set(L.tolist()), p=p, mode=mode, ones=ones,
                               mean_ones=float((p * ones).sum()))
    return graphs


def bits(x, n):
    """The plans' string format, highest bit first as Qiskit prints it: node n-1 on the left, node 0 on the right."""
    return format(int(x), f"0{n}b")


def median(v):
    return float(np.median(np.asarray(v, float)))


# ------------------------------------------------------------------ part A: the witness test, 14 to 22 qubits
def part_a():
    plan = load("witness_test_plan.json")
    ana = load("analysis_witness_test.json")
    jobs = {j["key"]: j for j in load("witness_test_jobs.json")["jobs"] if not j.get("superseded")}
    G = rebuild(plan)
    rows = []
    for r in ana["runs"]:
        c = G[r["graph"]]; g = c["g"]; n = g["n"]
        cnt = counts_vector(r["counts"], n)
        K = int(cnt[c["L"]].sum())
        if K != r["witness_shots"]:
            sys.exit(f"{r['key']}: witness shots {K} differ from the runner's {r['witness_shots']}; stopping")
        F = r["predicted_F"]
        m_hw = float((cnt * c["ones"]).sum() / cnt.sum())
        rows.append(dict(test="A", key=r["key"], graph=g["id"], device=r["device"], n=n, depth=jobs[r["key"]]["depth"],
                         cz=jobs[r["key"]]["cz"], F=F, shots=int(cnt.sum()), K=K, K_predicted=r["predicted_witness_shots"],
                         K_ratio=K / r["predicted_witness_shots"], K_uniform=cnt.sum() * len(c["L"]) / 2 ** n,
                         kstar=r["uniform_kstar"], L_size=len(c["L"]), ones_noiseless=c["mean_ones"],
                         ones_model=F * c["mean_ones"] + (1 - F) * n / 2, ones_hardware=m_hw))
    ratio = [x["K_ratio"] for x in rows]
    sd = spearmanr(ratio, [x["depth"] for x in rows]); sn = spearmanr(ratio, [x["n"] for x in rows])
    summary = dict(
        runs=len(rows), median_K_over_predicted=median(ratio), K_over_predicted_range=[min(ratio), max(ratio)],
        spearman_ratio_depth=[float(sd.statistic), float(sd.pvalue)], spearman_ratio_n=[float(sn.statistic), float(sn.pvalue)],
        K_over_uniform_range=[min(x["K"] / x["K_uniform"] for x in rows), max(x["K"] / x["K_uniform"] for x in rows)],
        median_model_minus_noiseless_ones=median([x["ones_model"] - x["ones_noiseless"] for x in rows]),
        median_hardware_minus_noiseless_ones=median([x["ones_hardware"] - x["ones_noiseless"] for x in rows]),
        runs_hardware_ones_above_model=sum(x["ones_hardware"] > x["ones_model"] for x in rows),
        depth_range=[min(x["depth"] for x in rows), max(x["depth"] for x in rows)])
    return rows, summary, G, plan


# ------------------------------------------------------------------ part B: the load test, 9 to 12 qubits
def part_b():
    plan = load("load_test_plan.json")
    ana = load("analysis_load_test.json")
    pred = {p["key"]: p for p in load("load_test_predictions.json")["predictions"]}
    jobs = {j["key"]: j for j in load("load_test_jobs.json")["jobs"] if not j.get("superseded")}
    G = rebuild(plan)
    rng = np.random.default_rng(SEED)
    rows = []
    for r in ana["runs"]:
        c = G[r["graph"]]; g = c["g"]; n = g["n"]; p = c["p"]; inf = c["infeas"]
        cnt = counts_vector(r["counts"], n); N = cnt.sum()
        top = cnt.max(); tops = np.flatnonzero(cnt == top)
        cls = [cls_of(int(x), g["conflicts"]) for x in tops]
        outcome = "shows" if all(k == "infeasible" for k in cls) else ("hides" if all(k != "infeasible" for k in cls) else "tie")
        K = int(cnt[c["L"]].sum())
        if outcome != r["outcome"] or K != r["witness_shots"]:
            sys.exit(f"{r['key']}: re-scored outcome or witness shots differ from the runner's; stopping")
        F = pred[r["key"]]["F"]
        model = lambda q: N * (F * q + (1 - F) / 2 ** n)           # expected count under global depolarization
        pi, pf = float(p[inf].max()), float(p[~inf].max())
        sims = rng.multinomial(int(N), cnt / N, size=RESAMPLES)
        m = np.log2(sims[:, inf].max(1) / sims[:, ~inf].max(1))
        m_hw = float((cnt * c["ones"]).sum() / N)
        rows.append(dict(test="B", key=r["key"], graph=g["id"], arm=g["arm"], device=r["device"], n=n, load=g["load"],
                         depth=jobs[r["key"]]["depth"], cz=jobs[r["key"]]["cz"], F=F, shots=int(N), outcome=outcome,
                         top_is_noiseless_mode=bool(len(tops) == 1 and int(tops[0]) == c["mode"]),
                         top_infeasible_count=int(cnt[inf].max()), top_feasible_count=int(cnt[~inf].max()),
                         ratio_observed=float(cnt[inf].max() / cnt[~inf].max()),
                         ratio_low95=float(2 ** np.quantile(m, 0.025)), ratio_high95=float(2 ** np.quantile(m, 0.975)),
                         ratio_model=model(pi) / model(pf), K=K, K_predicted=N * (F * float(p[c["L"]].sum()) + (1 - F) * len(c["L"]) / 2 ** n),
                         K_uniform=N * len(c["L"]) / 2 ** n, mode_count=int(top), mode_predicted=model(float(p[c["mode"]])),
                         p_show_predicted=pred[r["key"]]["p_shows"], ones_noiseless=c["mean_ones"],
                         ones_model=F * c["mean_ones"] + (1 - F) * n / 2, ones_hardware=m_hw))
    for x in rows:
        x["K_ratio"] = x["K"] / x["K_predicted"]
        x["mode_ratio"] = x["mode_count"] / x["mode_predicted"]
    sd = spearmanr([x["K_ratio"] for x in rows], [x["depth"] for x in rows])
    shift_m = [abs(x["ones_model"] - x["ones_noiseless"]) for x in rows]
    shift_h = [abs(x["ones_hardware"] - x["ones_noiseless"]) for x in rows]
    summary = dict(
        runs=len(rows), median_K_over_predicted=median([x["K_ratio"] for x in rows]),
        K_over_predicted_range=[min(x["K_ratio"] for x in rows), max(x["K_ratio"] for x in rows)],
        median_mode_over_predicted=median([x["mode_ratio"] for x in rows]),
        spearman_K_ratio_depth=[float(sd.statistic), float(sd.pvalue)],
        low_top_is_noiseless_mode=sum(x["top_is_noiseless_mode"] for x in rows if x["arm"] == "low"),
        high_top_is_noiseless_mode=sum(x["top_is_noiseless_mode"] for x in rows if x["arm"] == "high"),
        runs_interval_across_1=[x["key"] for x in rows if x["ratio_low95"] < 1 < x["ratio_high95"]],
        median_model_ones_shift=median(shift_m), median_hardware_ones_shift=median(shift_h),
        runs_hardware_shift_below_model=sum(h < m for h, m in zip(shift_h, shift_m)),
        depth_range=[min(x["depth"] for x in rows), max(x["depth"] for x in rows)])
    return rows, summary, G, plan


def figures(rows_a, rows_b, G_a, G_b):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
        from matplotlib.transforms import blended_transform_factory
    except ImportError:
        print("matplotlib is not installed: figures skipped (pip install matplotlib to draw them)")
        return
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                         "xtick.direction": "out", "ytick.direction": "out", "savefig.dpi": 400, "savefig.bbox": "tight"})
    os.makedirs(os.path.join("paper", "figures"), exist_ok=True)
    DEV = {"ibm_fez": ("#1F4E79", "o", -1), "ibm_kingston": ("#C55A11", "s", 1)}

    # figure 5: witness shots per graph, observed and predicted, with the uniform threshold and expectation
    order = sorted(G_a, key=lambda k: (G_a[k]["g"]["n"], G_a[k]["g"]["draw"]))
    fig, ax = plt.subplots(figsize=(5.9, 3.0), layout="constrained")
    for i, gid in enumerate(order):
        g = G_a[gid]["g"]
        ax.plot([i - 0.4, i + 0.4], [g["uniform_kstar"], g["uniform_kstar"]], color="#333333", lw=1.4, solid_capstyle="butt", zorder=2)
        ax.plot(i, g["uniform_expected_witness_shots"], marker="x", color="#6B6B6B", ms=4.5, mew=1.0, ls="none", zorder=2)
        for dev, (col, mk, side) in DEV.items():
            x = next(r for r in rows_a if r["graph"] == gid and r["device"] == dev)
            ax.plot(i + side * 0.30, x["K_predicted"], marker=mk, ms=4.6, mfc="white", mec=col, mew=1.0, ls="none", zorder=3)
            ax.plot(i + side * 0.12, x["K"], marker=mk, ms=5, color=col, ls="none", zorder=4)
    ax.set_yscale("log"); ax.set_ylim(0.004, 250); ax.set_xlim(-0.6, len(order) - 0.4)
    ax.set_xticks(range(len(order))); ax.set_xticklabels([f"{G_a[k]['g']['n']}\n{G_a[k]['g']['L_size']}" for k in order])
    ax.set_xlabel("Graph: qubits n (top) and witness strings |L| (bottom)"); ax.set_ylabel("Witness shots K of 4,096")
    ax.set_yticks([0.01, 0.1, 1, 10, 100]); ax.set_yticklabels(["0.01", "0.1", "1", "10", "100"])
    ax.grid(axis="y", color="#DDDDDD", lw=0.6); ax.set_axisbelow(True)
    hs = [Line2D([], [], color=DEV["ibm_fez"][0], marker="o", ms=5, ls="none", label="ibm_fez, observed"),
          Line2D([], [], color=DEV["ibm_kingston"][0], marker="s", ms=5, ls="none", label="ibm_kingston, observed"),
          Line2D([], [], color="#333333", marker="o", ms=4.6, mfc="white", ls="none", label="pre-run prediction (open, outer)"),
          Line2D([], [], color="#333333", lw=1.4, label="uniform threshold k* (p = 0.001)"),
          Line2D([], [], color="#6B6B6B", marker="x", ms=4.5, mew=1.0, ls="none", label="uniform random strings, expected K")]
    fig.legend(handles=hs, loc="outside lower center", ncols=3, frameon=False, fontsize=7)
    fig.savefig(os.path.join("paper", "figures", "fig_witness_hardware.png")); plt.close(fig)

    # figure 6: class margin per graph, observed with resampling intervals and under the pre-run model
    order = sorted(G_b, key=lambda k: G_b[k]["g"]["load"])
    xpos = dict(zip(order, [0, 1, 2, 3, 4.6, 5.6, 7.2, 8.2, 9.2, 10.2]))
    fig, ax = plt.subplots(figsize=(5.9, 3.1), layout="constrained")
    ax.axhline(1.0, color="#333333", lw=0.9, zorder=1)
    for xs in (3.8, 6.4):
        ax.axvline(xs, color="#BBBBBB", lw=0.7, ls=(0, (3, 3)), zorder=0)
    for gid, i in xpos.items():
        for dev, (col, mk, side) in DEV.items():
            x = next(r for r in rows_b if r["graph"] == gid and r["device"] == dev)
            ax.plot(i + side * 0.30, x["ratio_model"], marker=mk, ms=4.6, mfc="white", mec=col, mew=1.0, ls="none", zorder=3)
            ax.errorbar(i + side * 0.12, x["ratio_observed"], yerr=[[x["ratio_observed"] - x["ratio_low95"]],
                        [x["ratio_high95"] - x["ratio_observed"]]], fmt=mk, ms=5, color=col, ecolor=col, elinewidth=0.9,
                        capsize=0, zorder=4)
    ax.set_yscale("log"); ax.set_ylim(0.3, 160); ax.set_xlim(-0.6, 10.8)
    ax.set_yticks([0.5, 1, 2, 5, 10, 20, 50, 100]); ax.set_yticklabels(["0.5", "1", "2", "5", "10", "20", "50", "100"])
    ax.minorticks_off()
    ax.set_xticks(list(xpos.values())); ax.set_xticklabels([f"{G_b[g]['g']['n']}\n{G_b[g]['g']['load']:.2f}" for g in xpos])
    ax.set_xlabel("Graph: qubits n (top) and penalty load \u03bb (bottom)"); ax.set_ylabel("Top infeasible / top feasible count")
    ax.grid(axis="y", color="#DDDDDD", lw=0.6); ax.set_axisbelow(True)
    tr = blended_transform_factory(ax.transData, ax.transAxes)
    for x0, x1, lab in ((0, 3, "low load (paths, r = 0.5)"), (4.6, 5.6, "near threshold"),
                        (7.2, 10.2, "high load (3 conflicts per node, r = 0.9)")):
        ax.text((x0 + x1) / 2, 1.02, lab, transform=tr, ha="center", va="bottom", fontsize=7)
    ax.text(10.6, 3.2, "top string infeasible:\nthe mode shows the error", ha="right", va="center", fontsize=7, color="#6B6B6B")
    ax.text(-0.4, 0.55, "top string feasible:\nthe mode hides it", ha="left", va="center", fontsize=7, color="#6B6B6B")
    hs = [Line2D([], [], color=DEV["ibm_fez"][0], marker="o", ms=5, ls="-", lw=0.9, label="ibm_fez"),
          Line2D([], [], color=DEV["ibm_kingston"][0], marker="s", ms=5, ls="-", lw=0.9, label="ibm_kingston"),
          Line2D([], [], color="#333333", marker="o", ms=4.6, mfc="white", ls="none", label="pre-run noise model (open)")]
    fig.legend(handles=hs, loc="outside lower center", ncols=3, frameon=False, fontsize=7)
    fig.savefig(os.path.join("paper", "figures", "fig_load_hardware.png")); plt.close(fig)
    print("wrote paper/figures/fig_witness_hardware.png and paper/figures/fig_load_hardware.png")


def by_graph(rows):
    """Average a run table over the two runs of each graph."""
    out = {}
    for x in rows:
        out.setdefault(x["graph"], []).append(x)
    return {g: dict(n=v[0]["n"], arm=v[0].get("arm"), ratio=float(np.mean([x["K_ratio"] for x in v])),
                    depth=float(np.mean([x["depth"] for x in v])), outcomes=[x.get("outcome") for x in v]) for g, v in sorted(out.items())}


def graph_level(rows_a, rows_b):
    ga, gb = by_graph(rows_a), by_graph(rows_b)
    sd = spearmanr([v["ratio"] for v in ga.values()], [v["depth"] for v in ga.values()])
    sn = spearmanr([v["ratio"] for v in ga.values()], [v["n"] for v in ga.values()])
    sb = spearmanr([v["ratio"] for v in gb.values()], [v["depth"] for v in gb.values()])
    shows = {g: all(o == "shows" for o in v["outcomes"]) for g, v in gb.items()}
    low = [g for g, v in gb.items() if v["arm"] == "low"]; high = [g for g, v in gb.items() if v["arm"] == "high"]
    a, c = sum(shows[g] for g in low), sum(shows[g] for g in high)
    p = fisher_exact([[a, len(low) - a], [c, len(high) - c]], alternative="greater")[1]
    return dict(part_a_graphs=len(ga), part_a_spearman_ratio_depth=[float(sd.statistic), float(sd.pvalue)],
                part_a_spearman_ratio_n=[float(sn.statistic), float(sn.pvalue)],
                part_b_graphs=len(gb), part_b_spearman_ratio_depth=[float(sb.statistic), float(sb.pvalue)],
                part_b_low_graphs_showing=[a, len(low)], part_b_high_graphs_showing=[c, len(high)], part_b_fisher_p_by_graph=float(p),
                part_b_graphs_whose_runs_agree=sum(len(set(v["outcomes"])) == 1 for v in gb.values()))


def main():
    rows_a, sum_a, G_a, _ = part_a()
    rows_b, sum_b, G_b, _ = part_b()
    pooled = rows_a + rows_b
    gl = graph_level(rows_a, rows_b)
    sd = spearmanr([x["K_ratio"] for x in pooled], [x["depth"] for x in pooled])
    sc = spearmanr([x["K_ratio"] for x in pooled], [x["cz"] for x in pooled])
    out = dict(note="Exploratory analyses added after the runs; the registered outcomes are in analysis_witness_test.json "
                    "and analysis_load_test.json.",
               part_a_witness_test=sum_a, part_b_load_test=sum_b,
               pooled=dict(runs=len(pooled), spearman_K_ratio_depth=[float(sd.statistic), float(sd.pvalue)],
                           spearman_K_ratio_cz=[float(sc.statistic), float(sc.pvalue)]),
               graph_level=gl)
    with open(os.path.join(DATA, "exploratory_second_test.json"), "w", newline="\n") as fh:
        json.dump(out, fh, indent=1)
    cols = sorted({k for x in pooled for k in x})
    with open(os.path.join(DATA, "exploratory_second_test_runs.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols)
        wr.writeheader(); wr.writerows(pooled)
    a, b = sum_a, sum_b
    print(f"part A: witness shots a median {a['median_K_over_predicted']:.2f} of predicted "
          f"({a['K_over_predicted_range'][0]:.2f} to {a['K_over_predicted_range'][1]:.2f}); with depth rho = "
          f"{a['spearman_ratio_depth'][0]:.2f} (p = {a['spearman_ratio_depth'][1]:.2g}); mean ones, model "
          f"{a['median_model_minus_noiseless_ones']:.2f}, hardware {a['median_hardware_minus_noiseless_ones']:.2f}, "
          f"hardware above model in {a['runs_hardware_ones_above_model']} of {a['runs']}")
    print(f"part B: witness shots a median {b['median_K_over_predicted']:.2f} of predicted "
          f"({b['K_over_predicted_range'][0]:.2f} to {b['K_over_predicted_range'][1]:.2f}), top count {b['median_mode_over_predicted']:.2f}; "
          f"with depth rho = {b['spearman_K_ratio_depth'][0]:.2f} (p = {b['spearman_K_ratio_depth'][1]:.2f}); "
          f"mean-ones shift, model {b['median_model_ones_shift']:.2f}, hardware {b['median_hardware_ones_shift']:.2f}, "
          f"hardware smaller in {b['runs_hardware_shift_below_model']} of {b['runs']}; intervals across 1: {b['runs_interval_across_1']}")
    print(f"pooled ({len(pooled)} runs): ratio with depth rho = {sd.statistic:.2f} (p = {sd.pvalue:.1e}); "
          f"with CZ rho = {sc.statistic:.2f} (p = {sc.pvalue:.2f})")
    print(f"by graph: part A ratio with depth r_s = {gl['part_a_spearman_ratio_depth'][0]:.2f} (p = {gl['part_a_spearman_ratio_depth'][1]:.2f}), "
          f"with size r_s = {gl['part_a_spearman_ratio_n'][0]:.2f}; part B with depth r_s = {gl['part_b_spearman_ratio_depth'][0]:.2f} "
          f"(p = {gl['part_b_spearman_ratio_depth'][1]:.2f}); low-load graphs showing {gl['part_b_low_graphs_showing'][0]} of "
          f"{gl['part_b_low_graphs_showing'][1]}, high-load {gl['part_b_high_graphs_showing'][0]} of {gl['part_b_high_graphs_showing'][1]}, "
          f"Fisher p = {gl['part_b_fisher_p_by_graph']:.4f}; graphs whose two runs agree: {gl['part_b_graphs_whose_runs_agree']} of {gl['part_b_graphs']}")
    print("wrote data/exploratory_second_test.json and data/exploratory_second_test_runs.csv")
    figures(rows_a, rows_b, G_a, G_b)


if __name__ == "__main__":
    main()
