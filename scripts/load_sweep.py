"""
load_sweep.py  --  pre-registered hardware test of the penalty-load criterion on graphs not chosen by their class
                   (fourth hardware test; plan written 25 Dec 2026)

The load criterion of the paper says that whether the most frequent string (the mode) of a depth-one QAOA run with a
too-small penalty is infeasible, and so shows the error, depends mainly on the penalty load
lambda = r * (max weight / mean weight) * (mean conflicts per node). The load arms of the second test (load_test.py)
chose their graphs by their noiseless class, so they could not test the criterion. This test draws paths of 12 nodes at
one penalty ratio, r = 0.9, with weights u^a (u uniform on [0, 1), the exponent a uniform on [0, 1.5) for each graph),
keeps the first 30 draws with a too-small penalty and selects on nothing else. Each graph runs once, the graphs taking
ibm_fez and ibm_kingston in turn. If the load predicts the class, the graphs whose run shows the error have lower loads
than the graphs whose run hides it.

Every graph has the same circuit apart from its angles: witness_test.qaoa_circuit with the conflicts of a path in two
layers, (0,1), (2,3), ... and then (1,2), (3,4), ..., 22 CZ gates, native on the heavy-hex lattice. So the load varies
only through the weights, not through the graph, the penalty ratio or the gate count. Each job carries the plan's
SHA-256 in its IBM job tags, so IBM's own job records date the plan.

Everything that decides the outcome is fixed in load_sweep_plan.json before any job runs: the graphs, penalties,
angles, the noiseless mode of every graph, the law's fitted coefficients and predicted probabilities, the devices and
the rules. A hash over those parts is stored in the plan; this script stops if the file no longer matches it.

Devices, QPU time, submission and job retrieval are those of witness_test.py version 1.1 (same folder), unchanged; this
script points them at its own files, gives each graph one device, sets the job tags and adds the scoring.

Run from the data folder inside qpyenv:
  python ..\\scripts\\load_sweep.py --design
        repeats the selection of every graph from the plan's seed and the law's fit from law_scale.csv, and checks
        that they give the plan (writes nothing). A weight is u^a, and another machine's power function can round
        its last binary digit the other way, so a recomputed weight matches when it is within 1e-12 of the plan's
        (relative); the plan's own weights are the ones that run
  python ..\\scripts\\load_sweep.py --instances
  python ..\\scripts\\load_sweep.py --devices --instance NAME
  python ..\\scripts\\load_sweep.py --dry-run --instance NAME
        checks that the job tags can be set, transpiles each circuit for its device and writes
        load_sweep_predictions.json from the calibration in force. Submits nothing.
  python ..\\scripts\\load_sweep.py --submit --instance NAME [--max-jobs N|all]
  python ..\\scripts\\load_sweep.py --pull
  python ..\\scripts\\load_sweep.py --power [DRAWS]
        the design simulation behind the plan's power figure (writes nothing; a few minutes)

Bit convention as everywhere in this repository: node k <-> qubit k <-> classical bit k; strings are printed with node
n-1 leftmost (get_counts order), and an integer index has node k as bit k.
"""
import csv
import hashlib
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import witness_test as wt  # noqa: E402  (version 1.1: devices, quota, submission, retrieval, problem and circuit)

PLAN = "load_sweep_plan.json"
JOBS = "load_sweep_jobs.json"
PRED = "load_sweep_predictions.json"
OUT = "analysis_load_sweep.json"
OUT_CSV = "load_sweep_runs.csv"
PREREG = "load_sweep_preregistration.md"
LAW_FILE = "law_scale.csv"
SHOTS = 16384
SEC_PER_JOB = 16
SEED = 20261231               # draw k of the plan: numpy default_rng([SEED, k])
POWER_SEED = 20261232         # draws of the power simulation, a separate stream
N_NODES = 12
RATIO = 0.9
A_MAX = 1.5
N_GRAPHS = 30
MAX_DRAWS = 2000
W_RTOL = 1e-12                # --design: a recomputed weight matches the plan's within this relative difference
ALPHA = 0.001
DEVICES = ("ibm_fez", "ibm_kingston")
TRIALS = 2000
LEVEL = 0.95                  # the pre-run check's verdict level, as in visibility_check.py
E_CZ, E_RO = 0.0024, 0.0107   # December calibration medians (paper, section 5), for the power simulation only
SCALE = 0.67                  # median observed / predicted witness count of the December test (secondary only)
TAG = "quantum-vina-load-sweep"
WITNESS_TEST_SHA256_LF = "13332dba2e5fd48b7d4a70833df9504f7a380f499820292c8d0b942c09cf3952"

# the transport of witness_test.py, pointed at this test's files
wt.PLAN, wt.JOBS, wt.PRED, wt.SEC_PER_JOB = PLAN, JOBS, PRED, SEC_PER_JOB

RULE = dict(
    unit="one job: one graph on its planned device, 16,384 shots, SamplerV2 defaults (no dynamical decoupling, no "
         "twirling) apart from the job tags ['quantum-vina-load-sweep', 'plan-' followed by the first 32 hexadecimal "
         "digits of the plan's SHA-256], circuit transpiled at submission with optimization level 3 and "
         "seed_transpiler 2026; the circuit is witness_test.qaoa_circuit with the plan's conflict order, which applies "
         "the cost layer as two layers of commuting RZZ gates, (0,1), (2,3), ... and then (1,2), (3,4), ...",
    mode="the run's most frequent string; with ties, all strings sharing the top count",
    shows="the run shows the error when every top string is infeasible (some conflict has both nodes at 1)",
    hides="the run hides the error when every top string is feasible (an independent set of the path, or the empty "
          "string)",
    tie="a run whose top strings mix infeasible and feasible strings neither shows nor hides; it is left out of the "
        "primary test and reported",
    primary="Load predicts the class on hardware: the loads of the graphs whose run shows the error are compared with "
            "the loads of the graphs whose run hides it by a one-sided exact Mann-Whitney test, the graph as the unit, "
            "under the alternative that the graphs that show have the lower loads. The test passes at p <= 0.001. "
            "It cannot pass if no run shows or no run hides.",
    prediction="The primary test passes, and the law's predicted probabilities (below) have a lower Brier score on "
               "the runs than the observed share of showing runs used as a constant prediction.",
    law="The law's predicted probability that the mode shows, for each graph, comes from the paper's load law at "
        "r = 0.9: a logistic fit of the mode's class (infeasible or not) on log load among the cases of "
        "data/law_scale.csv with ratio 0.9 and a too-small penalty, by plain maximum likelihood; its coefficients and "
        "its half-way load are in the plan.",
    halfway="Secondary, descriptive: a graph-level logistic fit of the runs' classes on log load gives the hardware "
            "half-way load with a 95% delta-method interval, set beside the law's; if the classes separate "
            "completely, the interval between the largest showing load and the smallest hiding load is reported "
            "instead.",
    calibration="Secondary: the pre-run check's probability that each run shows, from the calibration in force "
                "(F = (1 - e_cz)^n_cz (1 - e_ro)^n with the transpiled CZ count, q = F p + (1 - F)/2^n, the "
                "most frequent of 16,384 samples by Monte Carlo), written to load_sweep_predictions.json and pushed "
                "before any job runs; reported are its Brier score, the agreement of its verdicts (shows at 0.95 or "
                "more, hides at 0.05 or less, otherwise cannot tell) with the runs, and the observed number of "
                "showing runs against the central 95% interval of its Poisson-binomial distribution.",
    noiseless="Secondary, descriptive: the agreement of each run's class with the class of the graph's noiseless mode.",
    witness="Secondary, descriptive: witness shots per run (cost below the best feasible cost); at 12 qubits uniform "
            "sampling also finds the witness set, so they show the circuit's mass on it, not detection.",
    order_and_quota="Jobs run in plan order. If IBM reports less QPU time left than 16 s per remaining job, only the "
                    "leading jobs that fit are submitted, and the rest later, with no change to graphs, angles, rules "
                    "or the predictions file written before the first job. Every analysis counts complete runs only "
                    "and states how many ran.",
    exclusions="A job that IBM reports as failed or cancelled is resubmitted once, in its place in the order; no "
               "finished run is dropped or repeated. Every result is reported whatever it shows.")

SELECTION_TEXT = (f"Draws k = 0, 1, 2, ... (numpy default_rng([{SEED}, k])) give a weight exponent a uniform on "
                  f"[0, {A_MAX}) and then {N_NODES} weights w_i = u_i^a with u_i uniform on [0, 1); the conflicts are "
                  f"those of a path of {N_NODES} nodes and the penalty is P = {RATIO} max_i w_i. Draws are taken in "
                  f"order and the first {N_GRAPHS} with an infeasible ground state (a too-small penalty) are kept. "
                  f"Nothing else enters the selection, and no circuit output of any kind. Graph i of the kept order "
                  f"(i = 0, 1, ...) runs on {DEVICES[0]} when i is even and on {DEVICES[1]} when i is odd.")


# ============================================================ instances
def path_edges(n):
    """A path's conflicts in the order the circuit applies them: (0,1), (2,3), ... and then (1,2), (3,4), ...; the
    RZZ gates commute, so this is the same unitary as any other order, with two layers of disjoint gates."""
    return [(i, i + 1) for i in range(0, n - 1, 2)] + [(i, i + 1) for i in range(1, n - 1, 2)]


def instance(k, seed=SEED):
    rng = np.random.default_rng([seed, k])
    a = float(rng.uniform(0.0, A_MAX))
    w = rng.uniform(0.0, 1.0, N_NODES) ** a
    ne = path_edges(N_NODES)
    P = RATIO * float(np.max(w))
    E, infeas, best, L = wt.problem(w, ne, P)
    gs_inf = bool(E[infeas].min() < best - wt.TOL * max(1.0, abs(best)))
    lam = RATIO * float(np.max(w)) / float(np.mean(w)) * (2 * len(ne) / N_NODES)
    return dict(k=k, a=a, w=w, ne=ne, P=P, E=E, infeas=infeas, best=best, L=L, gs_infeasible=gs_inf, lam=lam)


def complete(c):
    """Grid-rule angles and the exact noiseless depth-one output of a kept draw."""
    g, b, ecf = wt.grid_angles(c["w"], c["P"], c["ne"])
    p = np.abs(wt.statevector(c["E"], N_NODES, g, b)) ** 2
    m = int(np.argmax(p))
    other = p[~c["infeas"]].max() if c["infeas"][m] else p[c["infeas"]].max()
    c.update(gamma=g, beta=b, ecf=ecf, p=p, mode=m, mode_cls=wt.cls_of(m, c["ne"]), margin=float(p[m] / other),
             p_mode=float(p[m]), pL=float(p[c["L"]].sum()))
    return c


def select(verbose=True):
    out = []
    for k in range(MAX_DRAWS):
        c = instance(k)
        if not c["gs_infeasible"]:
            continue
        out.append(complete(c))
        if verbose:
            print(f'  draw {k:4d}: a {c["a"]:.3f}  load {c["lam"]:.2f}  noiseless mode {c["mode_cls"]}')
        if len(out) == N_GRAPHS:
            return out
    sys.exit(f"fewer than {N_GRAPHS} draws with a too-small penalty in {MAX_DRAWS} draws")


# ============================================================ the law (section 4) and statistics, numpy only
def sha256_lf(path):
    return hashlib.sha256(open(path, "rb").read().replace(b"\r\n", b"\n")).hexdigest()


def logistic(x, y, iters=200):
    """Plain maximum-likelihood logistic regression of y (0/1) on x, by Newton's method. Returns (b0, b1), the inverse
    Fisher information, and whether it converged."""
    X = np.column_stack([np.ones_like(x), x])
    beta = np.zeros(2)
    ok = False
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-(X @ beta)))
        H = X.T @ (X * (p * (1 - p))[:, None])
        step = np.linalg.solve(H, X.T @ (y - p))
        beta = beta + step
        if np.max(np.abs(step)) < 1e-12:
            ok = True
            break
    p = 1.0 / (1.0 + np.exp(-(X @ beta)))
    H = X.T @ (X * (p * (1 - p))[:, None])
    return beta, np.linalg.inv(H), ok


def law_fit(path):
    xs, ys = [], []
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            if abs(float(row["r"]) - RATIO) > 1e-12 or row["gs_infeasible"] != "True":
                continue
            lam = float(row["r"]) * float(row["mean_d"]) / float(row["mean_w_rel"])
            xs.append(math.log(lam))
            ys.append(1.0 if row["mode_cls"] == "infeasible" else 0.0)
    (b0, b1), _, ok = logistic(np.array(xs), np.array(ys))
    if not ok:
        sys.exit("the law's fit did not converge")
    return dict(source=f"data/{LAW_FILE}", sha256_with_lf_line_ends=sha256_lf(path), ratio=RATIO, cases=len(xs),
                cases_showing=int(sum(ys)), b0=float(b0), b1=float(b1), lambda50=float(math.exp(-b0 / b1)),
                model="P(mode shows) = 1 / (1 + exp(-(b0 + b1 ln lambda)))")


def p_law(lam, law):
    return 1.0 / (1.0 + math.exp(-(law["b0"] + law["b1"] * math.log(lam))))


_MW = {}


def mw_counts(m, n):
    """Number of orderings of m x-values and n y-values (no ties) with U = u, for u = 0 .. m n; the largest value is
    either an x, which exceeds all n y-values, or a y: N(u; m, n) = N(u - n; m - 1, n) + N(u; m, n - 1)."""
    if (m, n) not in _MW:
        if m == 0 or n == 0:
            _MW[(m, n)] = [1]
        else:
            arr = [0] * (m * n + 1)
            for u, v in enumerate(mw_counts(m - 1, n)):
                arr[u + n] += v
            for u, v in enumerate(mw_counts(m, n - 1)):
                arr[u] += v
            _MW[(m, n)] = arr
    return _MW[(m, n)]


def mw_lower(x, y):
    """One-sided exact Mann-Whitney test that x tends to be smaller than y: U counts the pairs with x_i > y_j (ties
    count one half), and p = P(U <= observed U) over all orderings of the pooled values, with no ties assumed."""
    m, n = len(x), len(y)
    U = float(sum((a > b) + 0.5 * (a == b) for a in x for b in y))
    counts = mw_counts(m, n)
    return sum(counts[:int(math.floor(U)) + 1]) / math.comb(m + n, m), U


def halfway(loads, shows):
    """Hardware half-way load from a graph-level logistic fit on log load, with a 95% delta-method interval."""
    x, y = np.log(np.asarray(loads, float)), np.asarray(shows, float)
    if len(x) < 3 or y.min() == y.max():
        return dict(kind="undefined", note="all runs in one class")
    lo_hide, hi_show = float(np.exp(x[y == 0].min())), float(np.exp(x[y == 1].max()))
    if hi_show < lo_hide:
        return dict(kind="separated", between=[hi_show, lo_hide],
                    note="the classes separate completely: every showing load lies below every hiding load")
    (b0, b1), V, ok = logistic(x, y)
    if not ok or b1 >= 0:
        return dict(kind="no fit", converged=bool(ok), b1=float(b1))
    t = -b0 / b1
    g = np.array([-1 / b1, b0 / b1 ** 2])
    se = float(np.sqrt(g @ V @ g))
    return dict(kind="fit", b0=float(b0), b1=float(b1), lambda50=float(np.exp(t)),
                interval95=[float(np.exp(t - 1.96 * se)), float(np.exp(t + 1.96 * se))])


# ============================================================ power (the design simulation)
def power(draws=3000, resamples=2000, trials=400, verbose=True):
    """Power of the primary test for N_GRAPHS graphs drawn as the plan draws them (separate seed), with each run's
    class drawn from the pre-run check's probability at the December medians (22 CZ gates), and with the run's class
    equal to the noiseless class."""
    pool = []
    F = wt.fidelity(N_NODES, 2 * (N_NODES - 1), E_CZ, E_RO)
    for k in range(draws):
        c = instance(k, POWER_SEED)
        if not c["gs_infeasible"]:
            continue
        complete(c)
        pool.append((math.log(c["lam"]), float(c["mode_cls"] == "infeasible"),
                     wt.p_show(c["p"], c["infeas"], SHOTS, F, trials=trials, seed=k)))
    pool = np.array(pool)
    rng = np.random.default_rng(POWER_SEED)
    res = {}
    for name in ("check", "noiseless"):
        hits = 0
        for _ in range(resamples):
            s = pool[rng.choice(len(pool), N_GRAPHS, replace=False)]
            y = (rng.random(N_GRAPHS) < s[:, 2]) if name == "check" else s[:, 1] > 0.5
            x1, x0 = s[y, 0], s[~y, 0]
            if len(x1) and len(x0) and mw_lower(list(x1), list(x0))[0] <= ALPHA:
                hits += 1
        res[name] = hits / resamples
    out = dict(draws=draws, too_small=len(pool), share_showing_noiseless=float(pool[:, 1].mean()),
               graphs=N_GRAPHS, resamples=resamples, alpha=ALPHA, fidelity=F,
               power_with_check_probabilities=res["check"], power_with_noiseless_classes=res["noiseless"],
               method=f"draws k = 0 to {draws - 1} of default_rng([{POWER_SEED}, k]), generated as the plan's; those "
                      f"with a too-small penalty form the pool; {resamples} samples of {N_GRAPHS} graphs without "
                      f"replacement; each run's class drawn with the pre-run check's probability (F = (1 - {E_CZ})^22 "
                      f"(1 - {E_RO})^12, {trials} Monte Carlo runs), or taken as the noiseless class; power = share "
                      f"of samples where the primary test passes at p <= {ALPHA}")
    if verbose:
        print(json.dumps({k: v for k, v in out.items() if k != "method"}, indent=1))
    return out


# ============================================================ plan
def bits(x, n):
    return format(int(x), f"0{n}b")


def graph_record(c, i, law):
    n = N_NODES
    gs = int(np.argmin(c["E"]))
    feas_best = int(np.flatnonzero(~c["infeas"])[np.argmin(c["E"][~c["infeas"]])])
    L = [int(x) for x in c["L"]]
    return dict(id=f'path{n}-d{c["k"]}', order=i, device=DEVICES[i % 2], n=n, draw=c["k"], exponent_a=c["a"],
                conflicts=[list(e) for e in c["ne"]], weights=[float(x) for x in c["w"]], r=RATIO, P=c["P"],
                load=c["lam"], mean_conflicts_per_node=2 * len(c["ne"]) / n, mean_w_rel=float(np.mean(c["w"]) / np.max(c["w"])),
                p_law_shows=p_law(c["lam"], law), gamma=c["gamma"], beta=c["beta"], expected_cost_closed_form=c["ecf"],
                best_feasible_cost=c["best"], best_feasible_string=bits(feas_best, n), ground_state=bits(gs, n),
                ground_state_cost=float(c["E"][gs]), L=L, L_size=len(L),
                L_sha256=hashlib.sha256(json.dumps(L).encode()).hexdigest(),
                noiseless_mode=bits(c["mode"], n), noiseless_mode_index=c["mode"], noiseless_mode_class=c["mode_cls"],
                noiseless_mode_prob=c["p_mode"], noiseless_lead=c["margin"], noiseless_pL=c["pL"],
                uniform_p_mode_in_L=len(L) / 2 ** n)


def build_plan(data):
    law = law_fit(os.path.join(data, LAW_FILE))
    sel = select()
    print("power simulation (a few minutes)")
    pw = power()
    graphs = [graph_record(c, i, law) for i, c in enumerate(sel)]
    design = dict(seed=SEED, shots=SHOTS, nodes=N_NODES, ratio=RATIO, exponent_max=A_MAX, graphs=N_GRAPHS,
                  devices=list(DEVICES), runs_per_graph=1, alpha=ALPHA, family="path of 12 nodes, two conflicts per "
                  "inner node, native on heavy-hex; conflicts in two layers", selection=SELECTION_TEXT,
                  angles="grid rule of the paper (first minimum of the closed-form depth-one expected cost on a 32 x 32 "
                         "grid)", law=law, power=pw, job_tags=[TAG, "plan-<first 32 hexadecimal digits of sha256_of_plan>"],
                  depends_on=dict(file="scripts/witness_test.py", version="1.1",
                                  sha256_with_lf_line_ends=WITNESS_TEST_SHA256_LF))
    return design, graphs


def check_dependency():
    if sha256_lf(os.path.join(HERE, "witness_test.py")) != WITNESS_TEST_SHA256_LF:
        sys.exit("scripts/witness_test.py is not version 1.1 (its SHA-256 differs); stopping")


def graphs_by_id(plan):
    out = {}
    for g in plan["graphs"]:
        g = dict(g)
        g["ne"] = [tuple(e) for e in g["conflicts"]]
        g["Lset"] = set(g["L"])
        out[g["id"]] = g
    return out


def job_list(plan):
    """One job per graph, on the graph's planned device (or its substitute, once amended before any job ran)."""
    dm = wt.device_map(plan)
    return [dict(key=f'{g["id"]}@{dm.get(g["device"], g["device"])}', graph=g["id"],
                 device=dm.get(g["device"], g["device"])) for g in plan["graphs"]]


wt.job_list = job_list      # witness_test.submit and its device check use this test's one-device-per-graph list


def same_angles(a, b):
    return all(math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-12) for x, y in zip(a, b))


def noiseless(g):
    E, infeas, best, L = wt.problem(np.asarray(g["weights"]), [tuple(e) for e in g["conflicts"]], g["P"])
    p = np.abs(wt.statevector(E, g["n"], g["gamma"], g["beta"])) ** 2
    return p, infeas, L


def weight_gap(a, b):
    """Largest relative difference between recomputed weights a and the plan's weights b (inf if their lengths differ)."""
    if len(a) != len(b):
        return math.inf
    return max((abs(x - y) / abs(y) if y else abs(x)) for x, y in zip(a, b))


def design_check(plan, data):
    """Repeats the law's fit and the selection and compares them with the plan. The grid's expected cost is symmetric
    under (gamma, beta) -> (-gamma, -beta), so another machine's floating point can return the mirror point of a
    minimum; both give the same output distribution, so a mirror pair is accepted after checking that the two
    distributions agree; the plan's own angles are the ones that run. Likewise a weight is u^a, and the power function
    of another machine (numpy build, C library or processor) can round its last binary digit the other way, so a
    weight matches when it is within W_RTOL of the plan's, relative; everything computed from the weights (witness
    set, noiseless mode, law probability, angles) must still match, and the plan's own weights are the ones that run."""
    bad = 0
    law = law_fit(os.path.join(data, LAW_FILE))
    pl = plan["design"]["law"]
    same = (law["sha256_with_lf_line_ends"] == pl["sha256_with_lf_line_ends"] and law["cases"] == pl["cases"]
            and math.isclose(law["b0"], pl["b0"], rel_tol=1e-8) and math.isclose(law["b1"], pl["b1"], rel_tol=1e-8))
    print(f'law at r = {RATIO}: {law["cases"]} cases, b0 {law["b0"]:.6f}, b1 {law["b1"]:.6f}, half-way load '
          f'{law["lambda50"]:.4f} ({"reproduces" if same else "DIFFERS from the plan"})')
    bad += not same
    sel = select(verbose=False)
    planned = {g["id"]: g for g in plan["graphs"]}
    keys = ("conflicts", "L", "noiseless_mode_index", "noiseless_mode_class", "best_feasible_string", "device",
            "order")
    wmax = 0.0
    for i, c in enumerate(sel):
        rec = graph_record(c, i, plan["design"]["law"])
        g = planned.get(rec["id"])
        if g is None:
            print(f'  {rec["id"]:14s} DIFFERS (not in the plan)')
            bad += 1
            continue
        diffs = [k for k in keys if rec[k] != g[k]]
        wgap = weight_gap(rec["weights"], g["weights"])
        wmax = max(wmax, wgap)
        if wgap > W_RTOL:
            diffs.append(f"weights (relative difference {wgap:.1e})")
        if not math.isclose(rec["p_law_shows"], g["p_law_shows"], rel_tol=1e-9):
            diffs.append("p_law_shows")
        note = f" (weights within {wgap:.1e})" if 0 < wgap <= W_RTOL else ""
        here, there = (rec["gamma"], rec["beta"]), (g["gamma"], g["beta"])
        if not same_angles(here, there):
            if same_angles(here, (-there[0], -there[1])):
                gap = float(np.max(np.abs(noiseless(g)[0] - c["p"])))
                if gap < 1e-10:
                    note += " (mirror-pair angles; same output distribution)"
                else:
                    diffs.append(f"angles (mirror pair, but distributions differ by {gap:.1e})")
            else:
                diffs.append("angles")
        print(f'  {rec["id"]:14s} load {rec["load"]:.3f}  ' + ("reproduces" + note if not diffs else
                                                               "DIFFERS in " + ", ".join(diffs)))
        bad += bool(diffs)
    if bad or len(sel) != len(planned):
        print("the plan does not reproduce")
        return 2
    if wmax > 0:
        print(f"  largest relative difference of a weight from the plan: {wmax:.1e}, the last binary digit of this "
              f"machine's power function; the plan's own weights are the ones that run")
    print(f"the law's fit and all {len(sel)} graphs of the plan reproduce")
    return 0


# ============================================================ job tags, predictions, submission
def tags_of(plan):
    return [TAG, "plan-" + plan["sha256_of_plan"][:32]]


def tagged(plan, base=None):
    """A sampler class for witness_test.submit that sets this test's job tags on every job."""
    if base is None:
        from qiskit_ibm_runtime import SamplerV2 as base
    tags = tags_of(plan)

    class Tagged:
        def __init__(self, mode):
            self._s = base(mode=mode)
            self._s.options.environment.job_tags = list(tags)

        def run(self, pubs, shots):
            return self._s.run(pubs, shots=shots)

    return Tagged


def dry_run(plan, instance=None, service=None, base=None):
    service = service or wt.service_for(instance)
    print(f"instance: {instance or 'IBM default choice'}")
    gs = graphs_by_id(plan)
    backends, meds, preds = {}, {}, []
    for j in job_list(plan):
        g = gs[j["graph"]]
        p, infeas, L = noiseless(g)
        m = int(np.argmax(p))
        if [int(x) for x in L] != g["L"] or m != g["noiseless_mode_index"]:
            sys.exit(f'{g["id"]}: recomputed witness set or noiseless mode differs from the plan; stopping')
        if j["device"] not in backends:
            backends[j["device"]] = service.backend(j["device"])
            meds[j["device"]] = wt.medians(backends[j["device"]])
            tagged(plan, base)(mode=backends[j["device"]])        # the tags must be settable; nothing is run
        be = backends[j["device"]]
        isa, st = wt.transpiled(g, be)
        md = meds[j["device"]]
        F = wt.fidelity(g["n"], st["cz"], md["median_cz_error"], md["median_readout_error"])
        ps = wt.p_show(p, infeas, SHOTS, F, trials=TRIALS)
        row = dict(key=j["key"], graph=g["id"], device=j["device"], n=g["n"], load=g["load"], p_law_shows=g["p_law_shows"],
                   depth=st["depth"], cz=st["cz"], F=F, F_scaled=SCALE * F, **md, p_shows=ps,
                   p_shows_scaled=wt.p_show(p, infeas, SHOTS, SCALE * F, trials=TRIALS),
                   p_hides=wt.p_show(p, ~infeas, SHOTS, F, trials=TRIALS),
                   verdict="shows" if ps >= LEVEL else ("hides" if ps <= 1 - LEVEL else "cannot tell"),
                   noiseless_mode_class=g["noiseless_mode_class"])
        preds.append(row)
        print(f'{j["key"]:28s} load {g["load"]:5.2f} cz {st["cz"]:3d} depth {st["depth"]:3d} F {F:.3f}  '
              f'P(shows) check {ps:.3f}, law {g["p_law_shows"]:.3f}  verdict {row["verdict"]}')
    ps = [x["p_shows"] for x in preds]
    summary = dict(runs=len(preds), predicted_shows_check=float(sum(ps)), interval95_check=wt.interval95(ps),
                   predicted_shows_law=float(sum(x["p_law_shows"] for x in preds)),
                   verdicts={v: sum(x["verdict"] == v for x in preds) for v in ("shows", "hides", "cannot tell")})
    rec = dict(plan_sha256=plan["sha256_of_plan"], device_map=wt.device_map(plan), written_utc=wt.now_utc(),
               shots=SHOTS, job_tags=tags_of(plan),
               note="Pre-run check and the law's probabilities, from the calibration in force when written; pushed "
                    "before any job of the test is submitted.", summary=summary, predictions=preds)
    with open(PRED, "w", newline="\n") as fh:
        json.dump(rec, fh, indent=1)
    print(f'predicted runs showing: check {summary["predicted_shows_check"]:.1f} (95% {summary["interval95_check"]}), '
          f'law {summary["predicted_shows_law"]:.1f}; verdicts {summary["verdicts"]}')
    print(f"job tags: {tags_of(plan)}")
    print(f"wrote {PRED}")


def submit(plan, max_jobs=None, instance=None, service=None, base=None):
    wt.submit(plan, service=service, sampler_cls=tagged(plan, base), max_jobs=max_jobs, instance=instance)


# ============================================================ scoring
def score(g, counts):
    n = g["n"]
    xs = {int(s.replace(" ", ""), 2): v for s, v in counts.items()}
    top = max(xs.values())
    tops = [x for x, v in xs.items() if v == top]
    cls = [wt.cls_of(x, g["ne"]) for x in tops]
    if all(c == "infeasible" for c in cls):
        outcome = "shows"
    elif all(c != "infeasible" for c in cls):
        outcome = "hides"
    else:
        outcome = "tie"
    K = sum(v for x, v in xs.items() if x in g["Lset"])
    noiseless_shows = g["noiseless_mode_class"] == "infeasible"
    return dict(shots=sum(xs.values()), outcome=outcome, mode_count=top, mode_strings=len(tops),
                mode=bits(tops[0], n) if len(tops) == 1 else None, mode_classes=sorted(set(cls)),
                mode_is_noiseless_mode=tops == [g["noiseless_mode_index"]],
                agrees_with_noiseless_class=(outcome == "shows") == noiseless_shows if outcome != "tie" else None,
                witness_shots=K)


def ibm_record(job):
    """IBM's own creation time and the tags IBM holds for a job (None where not reported)."""
    created, tags = None, None
    try:
        created = ((job.metrics() or {}).get("timestamps") or {}).get("created")
    except Exception:
        pass
    if created is None:
        try:
            created = job.creation_date.isoformat()
        except Exception:
            pass
    try:
        tags = list(job.tags)
    except Exception:
        pass
    return (str(created) if created is not None else None), tags


def pull(plan, service_factory=None):
    gs = graphs_by_id(plan)
    rec = json.load(open(JOBS))
    if rec.get("plan_sha256") != plan["sha256_of_plan"]:
        sys.exit(f"{JOBS} belongs to a different plan; stopping")
    pred = {p["key"]: p for p in json.load(open(PRED))["predictions"]}
    factory = service_factory or wt.service_for
    services = {}

    def svc(name):
        key = name or "default"
        if key not in services:
            services[key] = factory(None if key == "default" else key)
        return services[key]

    def fetch(j):
        name = j.get("instance")
        if name and name != "default":
            return svc(name).job(j["job_id"])
        try:
            return svc(None).job(j["job_id"])
        except Exception:
            for inst in svc(None).instances():
                nm = wt.inst_name(inst)
                if not nm:
                    continue
                try:
                    return svc(nm).job(j["job_id"])
                except Exception:
                    continue
            raise

    rows, pending, failed = [], [], []
    for j in rec["jobs"]:
        if j.get("superseded"):
            continue
        job = fetch(j)
        status = str(job.status()).upper()
        if "DONE" not in status:
            if "ERROR" in status or "CANCEL" in status or "FAIL" in status:
                failed.append(j["key"])
                j["superseded"] = dict(utc=wt.now_utc(), status=status)
            else:
                pending.append(j["key"])
            print(f'{j["key"]:28s} {status}')
            continue
        g = gs[j["graph"]]
        counts = wt.counts_of(job)
        sc = score(g, counts)
        qs, running = wt.job_meta(job)
        created, tags = ibm_record(job)
        pr = pred.get(j["key"], {})
        rows.append(dict(key=j["key"], graph=g["id"], order=g["order"], device=j["device"], n=g["n"], load=g["load"],
                         exponent_a=g["exponent_a"], p_law_shows=g["p_law_shows"], job_id=j["job_id"],
                         instance=j.get("instance", "default"), submitted_utc=j.get("submitted_utc"),
                         ibm_created=created, ibm_tags=tags, running_utc=running, quantum_seconds=qs, cz=j.get("cz"),
                         depth=j.get("depth"), predicted_p_shows=pr.get("p_shows"),
                         predicted_p_shows_scaled=pr.get("p_shows_scaled"), predicted_verdict=pr.get("verdict"),
                         predicted_F=pr.get("F"), noiseless_mode=g["noiseless_mode"],
                         noiseless_mode_class=g["noiseless_mode_class"], L_size=g["L_size"], **sc, counts=counts))
    if failed:
        with open(JOBS, "w", newline="\n") as fh:
            json.dump(rec, fh, indent=1)
        print(f"{len(failed)} job(s) failed or were cancelled and are marked superseded in {JOBS}; rerun --submit to "
              f"resubmit each once")
    dec = [r for r in rows if r["outcome"] in ("shows", "hides")]
    x1 = [math.log(r["load"]) for r in dec if r["outcome"] == "shows"]
    x0 = [math.log(r["load"]) for r in dec if r["outcome"] == "hides"]
    p1, U = mw_lower(x1, x0) if (x1 and x0) else (None, None)
    y = np.array([r["outcome"] == "shows" for r in dec], float)
    pl = np.array([r["p_law_shows"] for r in dec], float)
    brier_law = float(np.mean((pl - y) ** 2)) if len(dec) else None
    brier_base = float(np.mean((y.mean() - y) ** 2)) if len(dec) else None
    pc = [r["predicted_p_shows"] for r in dec if r["predicted_p_shows"] is not None]
    brier_check = float(np.mean((np.array(pc) - y) ** 2)) if len(pc) == len(dec) and dec else None
    shows_all = sum(r["outcome"] == "shows" for r in rows)
    ps_all = [r["predicted_p_shows"] for r in rows if r["predicted_p_shows"] is not None]
    iv = wt.interval95(ps_all) if ps_all else None
    verdict_rows = [r for r in rows if r["predicted_verdict"] in ("shows", "hides")]
    res = dict(plan_sha256=plan["sha256_of_plan"], pulled_utc=wt.now_utc(), runs_planned=len(job_list(plan)),
               runs_complete=len(rows), pending=pending, failed=failed,
               runs_showing=shows_all, runs_hiding=sum(r["outcome"] == "hides" for r in rows),
               runs_tied=sum(r["outcome"] == "tie" for r in rows),
               primary_U=U, primary_p=p1, primary_passed=bool(p1 is not None and p1 <= ALPHA),
               brier_law=brier_law, brier_base_rate=brier_base,
               law_beats_base_rate=bool(brier_law is not None and brier_law < brier_base),
               law_lambda50=plan["design"]["law"]["lambda50"],
               hardware_halfway=halfway([r["load"] for r in dec], [r["outcome"] == "shows" for r in dec]),
               check=dict(brier=brier_check, observed_shows=shows_all, interval95=iv,
                          agrees=bool(iv is not None and iv[0] <= shows_all <= iv[1]),
                          verdicts_given=len(verdict_rows),
                          verdicts_right=sum((r["predicted_verdict"] == r["outcome"]) for r in verdict_rows),
                          cannot_tell=sum(r["predicted_verdict"] == "cannot tell" for r in rows)),
               noiseless_agreement=dict(agree=sum(bool(r["agrees_with_noiseless_class"]) for r in dec), of=len(dec)),
               witness=dict(runs_with_witness=sum(r["witness_shots"] > 0 for r in rows), runs=len(rows)),
               job_tags_planned=tags_of(plan),
               job_tags_as_ibm_reports=sorted({tuple(r["ibm_tags"]) for r in rows if r["ibm_tags"] is not None}),
               runs=rows)
    with open(OUT, "w", newline="\n") as fh:
        json.dump(res, fh, indent=1)
    cols = [k for k in rows[0] if k != "counts"] if rows else []
    with open(OUT_CSV, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(rows)
    print(f'\n{"run":28s} {"load":>5s} {"law":>5s} {"check":>5s} {"outcome":8s} {"noiseless":10s}')
    for r in sorted(rows, key=lambda r: r["load"]):
        print(f'{r["key"]:28s} {r["load"]:5.2f} {r["p_law_shows"]:5.2f} '
              f'{(r["predicted_p_shows"] if r["predicted_p_shows"] is not None else float("nan")):5.2f} '
              f'{r["outcome"]:8s} {r["noiseless_mode_class"]:10s}')
    print(f'\n{len(rows)} of {res["runs_planned"]} runs complete ({len(pending)} pending, {len(failed)} failed); '
          f'{res["runs_showing"]} show, {res["runs_hiding"]} hide, {res["runs_tied"]} tied')
    if p1 is not None:
        print(f'primary test (lower loads show): U = {U:g}, exact one-sided p = {p1:.3g} '
              f'({"passed" if res["primary_passed"] else "not passed"})')
    else:
        print("primary test: not computable (no run shows, or no run hides)")
    if brier_law is not None:
        print(f'law Brier score {brier_law:.3f} against {brier_base:.3f} for the base rate '
              f'({"lower" if res["law_beats_base_rate"] else "not lower"})')
    print(f'hardware half-way load: {res["hardware_halfway"]} (law: {res["law_lambda50"]:.2f})')
    print(f'check: shows {shows_all}, predicted 95% {iv}; verdicts right {res["check"]["verdicts_right"]} of '
          f'{res["check"]["verdicts_given"]}; Brier {brier_check}')
    print(f"wrote {OUT} and {OUT_CSV}")


# ============================================================ pre-registration
def write_prereg(plan, path=PREREG):
    d, R, G, law, pw = plan["design"], plan["rule"], plan["graphs"], plan["design"]["law"], plan["design"]["power"]
    loads = [g["load"] for g in G]
    A = []
    a = A.append
    a("# Pre-registration: hardware test of the penalty-load criterion on graphs not chosen by their class")
    a("")
    a("Suriya Narayanan Rajavel (ORCID 0009-0003-2590-0099), independent researcher, San Jose, California.")
    a("Written on 25 December 2026 (UTC), before any job of this test was submitted. Fourth pre-registered hardware test of the")
    a("Quantum-Vina study (https://github.com/Suriya-002/quantum-vina).")
    a("")
    a("## Summary")
    a("")
    a("A penalty that is too small leaves the ground state of a QAOA instance infeasible. The paper's load criterion says")
    a("that whether the most frequent string of a depth-one run (the mode) then shows the error depends mainly on the")
    a("penalty load, lambda = r (max weight / mean weight) (mean conflicts per node). The load arms of the second test")
    a("chose their graphs by their noiseless class, so they showed that hardware keeps that class, not that the load")
    a("predicts it. Here the graphs are drawn at random, with no selection on any circuit output: "
      f"{d['graphs']} paths of {d['nodes']} nodes at r = {d['ratio']:g},")
    a(f"loads {min(loads):.2f} to {max(loads):.2f}, one run each, on {' and '.join(d['devices'])} in turn. The test asks"
      " whether the graphs whose")
    a("run shows the error have lower loads than the graphs whose run hides it. Every graph has the same circuit apart")
    a("from its angles (22 CZ gates, native on the heavy-hex lattice), so the load varies only through the weights.")
    a(f"Plan: load_sweep_plan.json (sha256 of its hashed part: {plan['sha256_of_plan']}); every job carries the tag")
    a(f"plan-{plan['sha256_of_plan'][:32]}, so IBM's records date the plan.")
    a("")
    a("## How the design was chosen")
    a("")
    a("The plan first aimed at r = 0.75, with the exponent a up to 3. A simulation of that design gave the primary test a")
    a("power of about 0.16 with 30 graphs at alpha = 0.001, and showed that at r = 0.75, on paths whose weights are more")
    a("uneven than uniform, the share of too-small cases whose mode shows the error stays between about 0.3 and 0.75 at")
    a("loads from 2.5 to 6, far above the law's prediction; that result is reported in the paper from simulation. At")
    a("r = 0.9, with a up to 1.5, the same simulation gave the power below, and the ratio and the range of a were")
    a("changed before this plan was written.")
    a("")
    a("## Question and hypotheses")
    a("")
    a(f"- Unit: {R['unit']}.")
    a(f"- Mode: {R['mode']}; {R['shows']}; {R['hides']}; {R['tie']}.")
    a(f"- Primary test. {R['primary']}")
    a(f"- Prediction: {R['prediction']}")
    a(f"- The law. {R['law']} Fit: {law['cases']:,} cases ({law['cases_showing']:,} showing), b0 = {law['b0']:.4f}, "
      f"b1 = {law['b1']:.4f}, half-way load {law['lambda50']:.3f}; data/{LAW_FILE} sha256 with LF line ends "
      f"{law['sha256_with_lf_line_ends']}.")
    a(f"- {R['halfway']}")
    a(f"- {R['calibration']}")
    a(f"- {R['noiseless']}")
    a(f"- {R['witness']}")
    a("")
    a("## Design")
    a("")
    a(f"Selection. {d['selection']}")
    a("")
    a(f"Angles: {d['angles']}. Power: {pw['power_with_check_probabilities']:.2f} with each run's class drawn from the "
      f"pre-run check's probability, {pw['power_with_noiseless_classes']:.2f} with the noiseless class; method: "
      f"{pw['method']}.")
    a("")
    a("| Order | Graph | Device | a | Load | P(shows), law | Noiseless mode | Lead over the other class |")
    a("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for g in G:
        a(f"| {g['order']} | {g['id']} | {g['device']} | {g['exponent_a']:.3f} | {g['load']:.3f} | "
          f"{g['p_law_shows']:.3f} | {g['noiseless_mode_class']} | {g['noiseless_lead']:.2f} |")
    a("")
    a("## Order, quota and exclusions")
    a("")
    a(f"- {R['order_and_quota']}")
    a(f"- {R['exclusions']}")
    a("")
    a("## What counts against the hypothesis")
    a("")
    a("The primary test not passed: the hardware classes would then not follow the load at the registered level, and the")
    a("paper reports it as such, with the law's and the pre-run check's predictions beside the runs.")
    a("")
    a("## Files")
    a("")
    a("scripts/load_sweep.py (plan, checks, predictions, submission with job tags, scoring; uses scripts/witness_test.py")
    a("version 1.1 for devices, quota, submission and retrieval), data/law_scale.csv, data/load_sweep_plan.json and this "
      "file.")
    a("")
    open(path, "w", newline="\n").write("\n".join(A))
    print(f"wrote {path}: {len(A)} lines")


# ============================================================ main
if __name__ == "__main__":
    def arg_value(flag):
        if flag in sys.argv and sys.argv.index(flag) + 1 < len(sys.argv):
            return sys.argv[sys.argv.index(flag) + 1]
        return None

    if "--build-plan" in sys.argv:          # used once, to write the plan; refuses to overwrite it
        if os.path.exists(PLAN):
            sys.exit(f"{PLAN} exists; not overwritten")
        design, graphs = build_plan(arg_value("--build-plan"))
        plan = dict(created_utc=wt.now_utc(),
                    purpose="Fourth hardware test: on IBM Heron hardware, does the penalty load predict whether the "
                            "mode shows a too-small penalty, on graphs drawn without regard to their class?",
                    hardware=dict(backends=list(DEVICES), runs_per_graph=1, total_jobs=len(graphs), shots=SHOTS,
                                  seconds_budgeted_per_job=SEC_PER_JOB),
                    design=design, rule=RULE, graphs=graphs)
        plan["sha256_of_plan"] = wt.plan_hash(plan)
        with open(PLAN, "w", newline="\n") as fh:
            json.dump(plan, fh, indent=1)
        print(f"wrote {PLAN}: {len(graphs)} graphs, {len(graphs)} jobs, sha256 {plan['sha256_of_plan']}")
        write_prereg(plan)
        sys.exit(0)
    if "--power" in sys.argv:
        power(draws=int(arg_value("--power") or 3000))
        sys.exit(0)
    if "--instances" in sys.argv:
        wt.list_instances()
        sys.exit(0)
    check_dependency()
    INSTANCE = arg_value("--instance")
    plan = wt.load_plan()
    if "--prereg" in sys.argv:
        write_prereg(plan)
    elif "--design" in sys.argv:
        sys.exit(design_check(plan, os.path.dirname(os.path.abspath(PLAN))))
    elif "--devices" in sys.argv:
        sys.exit(wt.check_devices(plan, instance=INSTANCE))
    elif "--dry-run" in sys.argv:
        dry_run(plan, instance=INSTANCE)
    elif "--submit" in sys.argv:
        submit(plan, max_jobs=arg_value("--max-jobs"), instance=INSTANCE)
    elif "--pull" in sys.argv:
        pull(plan)
    else:
        print(__doc__)
