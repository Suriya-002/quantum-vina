"""
scale_test.py  --  pre-registered hardware test of the cost witness on paths of 20 to 40 qubits
                   (third hardware test; plan written 24 Dec 2026)

A penalty that is too small leaves the QAOA ground state infeasible; the cost witness is any sample whose cost lies
below the best feasible cost C*, which only a too-small penalty allows. The December test showed the witness in
hardware samples at 14 to 22 qubits. This test goes to larger paths, where C* still follows exactly from dynamic
programming and the depth-one output is exactly a bond-2 tensor chain (scripts/path_scale.py), and where uniformly
random strings essentially never land below C*. Which sizes and penalty ratios run was decided before any job by the
go rule applied to the simulated map data/path_scale.csv (20 draws per size and ratio, 10^6 exact samples each).

Everything that decides the outcome is fixed in scale_test_plan.json before any job runs: the map's SHA-256, the go
rule, the graphs, penalties, angles, C*, uniform-sampling thresholds and the rules. A hash over those parts is stored in
the plan; this script stops if the file no longer matches it. Witness strings are not listed (there are too many):
a shot is a witness when its cost, computed from the plan's weights and penalty, lies below the plan's C*.

Devices, QPU time, submission and job retrieval are those of witness_test.py version 1.1 (same folder), unchanged.
The circuit is witness_test.qaoa_circuit with the plan's conflict order, (0,1), (2,3), ... and then (1,2), (3,4), ...,
so the commuting RZZ gates of the cost layer form two layers of disjoint gates and the transpiled depth does not grow
with n; the December test applied them one conflict after another (depth 101 to 161 at 14 to 22 qubits).

Run from the data folder inside qpyenv:
  python ..\\scripts\\scale_test.py --design
        recomputes every graph from the plan's seed (weights, C*, ground state, angles, uniform bracket), checks the
        go rule and the selection against data/path_scale.csv, and checks each graph's p(L) against a fresh numpy
        estimate (200,000 exact samples; agreement within 5 standard errors). Writes nothing.
  python ..\\scripts\\scale_test.py --instances
  python ..\\scripts\\scale_test.py --devices --instance NAME
  python ..\\scripts\\scale_test.py --dry-run --instance NAME
        transpiles each circuit for its device and writes scale_test_predictions.json from the calibration in force.
  python ..\\scripts\\scale_test.py --submit --instance NAME [--max-jobs N|all]
  python ..\\scripts\\scale_test.py --pull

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
import witness_test as wt  # noqa: E402  (version 1.1: devices, quota, submission, retrieval, angles and circuit)

PLAN = "scale_test_plan.json"
JOBS = "scale_test_jobs.json"
PRED = "scale_test_predictions.json"
OUT = "analysis_scale_test.json"
OUT_CSV = "scale_test_runs.csv"
MAP = "path_scale.csv"
SHOTS = 16384
SEC_PER_JOB = 16
SEED = 20261228                        # the map's seed: weights of draw k of size n are the k-th draw of rng([SEED, n])
ALPHA = 0.001
GO_MIN = 0.9
GO_SCALE = 0.67                        # December test: median ratio of observed to predicted witness counts
E_CZ, E_RO = 0.0024, 0.0107            # December calibration medians (paper, section 5)
CZ_PER_CONFLICT = 2                    # transpiled paths of the December test on ibm_fez and ibm_kingston
MAX_UNIFORM_DETECTION = 0.5
PER_CELL = 2
MAX_JOBS = 16
DECEMBER = dict(r=0.5, sizes=(14, 22))
WITNESS_TEST_SHA256_LF = "13332dba2e5fd48b7d4a70833df9504f7a380f499820292c8d0b942c09cf3952"
TOL = 1e-9

wt.PLAN, wt.JOBS, wt.PRED, wt.SEC_PER_JOB = PLAN, JOBS, PRED, SEC_PER_JOB

RULE = dict(
    unit="one job: one graph on one device, 16,384 shots, SamplerV2 defaults (no dynamical decoupling, no twirling), "
         "circuit transpiled at submission with optimization level 3 and seed_transpiler 2026; the circuit is that of "
         "witness_test.qaoa_circuit with the plan's conflict order, which applies the cost layer as two layers of "
         "commuting RZZ gates, first the conflicts (0,1), (2,3), ... and then (1,2), (3,4), ..., so that the circuit "
         "depth does not grow with n (the December test applied them one conflict after another)",
    witness="a shot is a witness when the cost of its string, C(x) = -sum_i w_i x_i + P sum_i x_i x_{i+1} with the "
            "plan's weights and penalty, lies below the plan's best feasible cost C* (relative tolerance 1e-9)",
    primary_A="detection: at least one of the run's shots is a witness",
    primary_B="beats uniform: the run's number of witness shots K is at least k*, the smallest count that 16,384 "
              "uniformly random strings reach with probability at most 0.001, computed with the upper end of the "
              "exact bracket of the uniform probability (uniform_kstar in the plan)",
    test_1="Against uniform sampling, detection: the number of runs with A is compared with the number expected if "
           "every shot were a uniformly random string (per-run probability uniform_p_detect, from the upper end of "
           "the bracket); one-sided Poisson-binomial p-value; the hardware beats uniform sampling at p <= 0.001.",
    test_2="Against uniform sampling, per run: under uniform sampling each run meets B with probability at most 0.001, "
           "so the number of runs with B is compared with a binomial(runs, 0.001); one-sided p-value; reported with "
           "the count of runs meeting B.",
    calibration="Secondary: the pre-run check's per-run probabilities of A and B from the calibration in force "
                "(F = (1 - e_cz)^n_cz (1 - e_ro)^n with the transpiled CZ count; q = F p(L) + (1 - F) u), and the same "
                "with F scaled by 0.67, written to scale_test_predictions.json and pushed before any job runs; the "
                "prediction agrees when the observed count lies in the central 95% interval of its Poisson-binomial "
                "distribution. Also reported: K against 16,384 q per run, and their ratio.",
    order_and_quota="Jobs run in plan order (largest graphs first; for each graph the first device, then the second). "
                    "If IBM reports less QPU time left than 16 s per remaining job, only the leading jobs that fit are "
                    "submitted, and the rest later, with no change to graphs, angles, C*, rules or the predictions "
                    "file written before the first job. Every analysis counts complete runs only and states how many "
                    "ran.",
    exclusions="A job that IBM reports as failed or cancelled is resubmitted once, in its place in the order; no "
               "finished run is ever dropped or repeated. Every result is reported whatever it shows.")

GO_TEXT = (f"A cell (size n, ratio r) of the map passes when the median over its draws of the predicted chance of at "
           f"least one witness shot in {SHOTS:,} shots is at least {GO_MIN}, with q = F p(L) + (1 - F) u, "
           f"F = {GO_SCALE} (1 - {E_CZ})^({CZ_PER_CONFLICT}(n - 1)) (1 - {E_RO})^n, p(L) the map's sampled estimate "
           f"and u the upper end of its uniform bracket. Cells that repeat the December test (r = 0.5 at 14 to 22 "
           f"nodes) are left out. In each passing cell, draws are taken in order and the first {PER_CELL} with an "
           f"infeasible ground state, a predicted chance of at least {GO_MIN} of their own and a uniform-sampling "
           f"detection chance below {MAX_UNIFORM_DETECTION} are kept; a cell with fewer such draws is dropped. At "
           f"most {MAX_JOBS} jobs ({PER_CELL} graphs per cell, 2 devices); if more cells pass, the largest sizes go "
           f"first, then the lower ratio. The rule uses the simulated map only, never hardware output.")


# ============================================================ exact quantities on a path (as scripts/path_scale.py)
def path_edges(n):
    """The conflicts of a path in the order the circuit applies them: (0,1), (2,3), ... and then (1,2), (3,4), ...
    The RZZ gates commute, so this is the same unitary as any other order, but the cost layer becomes two layers of
    disjoint gates and the circuit depth does not grow with n."""
    return [(i, i + 1) for i in range(0, n - 1, 2)] + [(i, i + 1) for i in range(1, n - 1, 2)]


def cost_of(x, w, P):
    """Cost of one string given as an integer (node k = bit k)."""
    bits = [(x >> k) & 1 for k in range(len(w))]
    return -sum(wk * b for wk, b in zip(w, bits)) + P * sum(bits[k] * bits[k + 1] for k in range(len(w) - 1))


def best_feasible(w):
    n = len(w)
    take, skip = np.zeros(n), np.zeros(n)
    take[0] = w[0]
    for i in range(1, n):
        take[i] = skip[i - 1] + w[i]
        skip[i] = max(take[i - 1], skip[i - 1])
    x, state = [0] * n, int(take[-1] >= skip[-1])
    for i in range(n - 1, -1, -1):
        x[i] = state
        if i:
            state = 0 if state == 1 else int(take[i - 1] >= skip[i - 1])
    return float(max(take[-1], skip[-1])), sum(b << k for k, b in enumerate(x))


def ground(w, P):
    n = len(w)
    c = np.array([0.0, -w[0]])
    arg = []
    for i in range(1, n):
        new, a = np.empty(2), np.empty(2, int)
        for xi in (0, 1):
            cand = [c[0] - w[i] * xi, c[1] - w[i] * xi + P * xi]
            a[xi] = int(np.argmin(cand))
            new[xi] = cand[a[xi]]
        arg.append(a)
        c = new
    x = [0] * n
    x[-1] = int(np.argmin(c))
    for i in range(n - 1, 0, -1):
        x[i - 1] = int(arg[i - 1][x[i]])
    return float(c.min()), sum(b << k for k, b in enumerate(x))


def uniform_reach(w, P, t, delta=1e-4):
    """Exact bracket (upper, lower) of P(C < t) for one uniformly random string (scripts/path_scale.py)."""
    out = []
    for up in (True, False):
        wi = (np.ceil(np.asarray(w) / delta) if up else np.floor(np.asarray(w) / delta)).astype(np.int64)
        Pi = int(np.floor(P / delta) if up else np.ceil(P / delta))
        lo_c, hi_c = -int(wi.sum()), Pi * (len(w) - 1)
        size, off = hi_c - lo_c + 1, -lo_c
        d0, d1 = np.zeros(size), np.zeros(size)
        d0[off] = 0.5
        d1[off - wi[0]] = 0.5
        for i in range(1, len(w)):
            n0, n1, k = 0.5 * (d0 + d1), np.zeros(size), wi[i]
            n1[: size - k] += 0.5 * d0[k:]
            s = k - Pi
            if s >= 0:
                n1[: size - s] += 0.5 * d1[s:]
            else:
                n1[-s:] += 0.5 * d1[: size + s]
            d0, d1 = n0, n1
        costs = (np.arange(size) - off) * delta
        out.append(float((d0 + d1)[costs < t].sum()))
    return out[0], out[1]


def site_tensors(w, P, g, b):
    U = np.array([[np.cos(b), -1j * np.sin(b)], [-1j * np.sin(b), np.cos(b)]])
    T = np.empty((len(w), 2, 2, 2), complex)
    for i, wi in enumerate(w):
        for s in (0, 1):
            for a in (0, 1):
                for x in (0, 1):
                    T[i, s, a, x] = (np.exp(-1j * g * (0.0 if i == 0 else P * a * x)) * U[s, x]
                                     * np.exp(1j * g * wi * x) / np.sqrt(2.0))
    return T


def sample_pL(w, P, g, b, Cs, N, seed):
    """Share of N exact samples of the depth-one output below Cs (numpy version of scripts/path_scale.py)."""
    T = site_tensors(w, P, g, b)
    n = len(w)
    R = [None] * n
    R[-1] = np.ones((2, 2), complex)
    for i in range(n - 1, 0, -1):
        M = T[i, 0] @ R[i] @ T[i, 0].conj().T + T[i, 1] @ R[i] @ T[i, 1].conj().T
        R[i - 1] = M / np.real(np.trace(M))
    rng = np.random.default_rng(seed)
    v = np.zeros((N, 2), complex)
    v[:, 0] = 1.0
    cost, prev = np.zeros(N), np.zeros(N, bool)
    for i in range(n):
        c0, c1 = v @ T[i, 0], v @ T[i, 1]
        p0 = np.real(np.einsum("na,ab,nb->n", c0, R[i], c0.conj()))
        p1 = np.real(np.einsum("na,ab,nb->n", c1, R[i], c1.conj()))
        s = rng.random(N) < p1 / (p0 + p1)
        v = np.where(s[:, None], c1, c0)
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        cost += np.where(s, -w[i], 0.0) + np.where(s & prev, P, 0.0)
        prev = s
    return float(np.mean(cost < Cs - TOL * max(1.0, abs(Cs))))


def design_F(n):
    return GO_SCALE * (1 - E_CZ) ** (CZ_PER_CONFLICT * (n - 1)) * (1 - E_RO) ** n


def p_detect(pL, u, F, shots=SHOTS):
    return 1.0 - (1.0 - (F * pL + (1.0 - F) * u)) ** shots


# ============================================================ the go rule and the selection
def read_map(path):
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        for k in ("n", "draw"):
            r[k] = int(r[k])
        for k in ("r", "pL", "uniform_reach_hi", "uniform_reach_lo", "best_feasible", "gamma", "beta"):
            r[k] = float(r[k])
        r["gs_infeasible"] = r["gs_infeasible"] == "True"
    return rows


def go_cells(rows):
    cells = {}
    for r in rows:
        cells.setdefault((r["n"], r["r"]), []).append(r)
    out = []
    for (n, ratio), rs in sorted(cells.items()):
        med = float(np.median([p_detect(r["pL"], r["uniform_reach_hi"], design_F(n)) for r in rs]))
        december = ratio == DECEMBER["r"] and DECEMBER["sizes"][0] <= n <= DECEMBER["sizes"][1]
        out.append(dict(n=n, r=ratio, draws=len(rs), median_p_detect=med, passes=med >= GO_MIN and not december,
                        december=december))
    return out


def select(rows):
    cells = [c for c in go_cells(rows) if c["passes"]]
    by = {}
    for r in rows:
        by.setdefault((r["n"], r["r"]), []).append(r)
    picked = []
    for c in sorted(cells, key=lambda c: (-c["n"], c["r"])):
        keep = []
        for r in sorted(by[(c["n"], c["r"])], key=lambda r: r["draw"]):
            own = p_detect(r["pL"], r["uniform_reach_hi"], design_F(c["n"]))
            unif = 1.0 - (1.0 - r["uniform_reach_hi"]) ** SHOTS
            if r["gs_infeasible"] and own >= GO_MIN and unif < MAX_UNIFORM_DETECTION:
                keep.append(r)
            if len(keep) == PER_CELL:
                break
        if len(keep) == PER_CELL and 2 * PER_CELL * (len(picked) // PER_CELL + 1) <= MAX_JOBS:
            picked.extend(keep)
    return picked


def weights_of(n, draw, wn):
    rng = np.random.default_rng([SEED, n])
    for _ in range(draw):
        rng.choice(wn, n)
    return rng.choice(wn, n)


def graph_record(m, wn):
    n, k, r = m["n"], m["draw"], m["r"]
    w = weights_of(n, k, wn)
    P = r * float(np.max(w))
    ne = path_edges(n)
    W, bf = best_feasible(w)
    Cs = -W
    E0, gs = ground(w, P)
    g, b, ecf = wt.grid_angles(w, P, ne)
    u_hi, u_lo = uniform_reach(w, P, Cs - TOL * max(1.0, abs(Cs)))
    kstar = wt.uniform_threshold(u_hi, SHOTS, ALPHA)
    return dict(id=f"path{n}-d{k}-r{r:g}", n=n, draw=k, family="path", conflicts=[list(e) for e in ne],
                weights=[float(x) for x in w], r=r, P=P, load=float(r / (np.mean(w) / np.max(w)) * 2 * (n - 1) / n),
                gamma=float(g), beta=float(b), expected_cost_closed_form=float(ecf), best_feasible_cost=Cs,
                best_feasible_string=format(bf, f"0{n}b"), ground_state=format(gs, f"0{n}b"), ground_state_cost=E0,
                noiseless_pL=m["pL"], noiseless_pL_samples=int(m.get("samples", 0) or 0),
                uniform_reach_hi=u_hi, uniform_reach_lo=u_lo, uniform_p_detect=1.0 - (1.0 - u_hi) ** SHOTS,
                uniform_kstar=kstar, uniform_p_kstar=wt.binom_sf(kstar, SHOTS, u_hi),
                design_prediction=dict(F_scaled=design_F(n), p_detect_scaled=p_detect(m["pL"], u_hi, design_F(n))))


def build_plan(data):
    wn = wt.docking_pool(data)
    rows = read_map(os.path.join(data, MAP))
    sha = hashlib.sha256(open(os.path.join(data, MAP), "rb").read().replace(b"\r\n", b"\n")).hexdigest()
    picked = select(rows)
    graphs = [graph_record(m, wn) for m in picked]
    for g, m in zip(graphs, picked):
        if abs(g["best_feasible_cost"] - m["best_feasible"]) > 1e-9 or abs(g["gamma"] - m["gamma"]) > 1e-12:
            sys.exit(f'{g["id"]}: recomputed C* or angles differ from the map; stopping')
    design = dict(seed=SEED, shots=SHOTS, family="path", per_cell=PER_CELL, max_jobs=MAX_JOBS, alpha_uniform=ALPHA,
                  max_uniform_detection=MAX_UNIFORM_DETECTION, go_rule=GO_TEXT,
                  go_cells=go_cells(rows), map_file=f"data/{MAP}", map_sha256_with_lf_line_ends=sha,
                  map_script="scripts/path_scale.py (20 draws per size and ratio, 10^6 exact samples per case)",
                  pool="relative node weights of the two executed docking graphs (2BM2 job d95ti2otcv6s73dj4f7g, 1HSG "
                       "job d96imekqp3as739qlehg), 22 values, drawn with replacement",
                  angles="grid rule of the paper (first minimum of the closed-form depth-one expected cost on a 32 x 32 "
                         "grid)",
                  why_paths="A path fits the heavy-hex lattice of the Heron processors without swap gates at any length, "
                            "and on a path C* follows from dynamic programming and the depth-one output is exactly a "
                            "bond-2 tensor chain, so the witness and its prediction stay exact where enumeration is "
                            "impossible.",
                  depends_on=dict(file="scripts/witness_test.py", version="1.1",
                                  sha256_with_lf_line_ends=WITNESS_TEST_SHA256_LF))
    return design, graphs


def check_dependency():
    h = hashlib.sha256(open(os.path.join(HERE, "witness_test.py"), "rb").read().replace(b"\r\n", b"\n")).hexdigest()
    if h != WITNESS_TEST_SHA256_LF:
        sys.exit("scripts/witness_test.py is not version 1.1 (its SHA-256 differs); stopping")


def graphs_by_id(plan):
    """As witness_test.graphs_by_id, without witness lists (the witness is a cost threshold here)."""
    out = {}
    for g in plan["graphs"]:
        g = dict(g)
        g["ne"] = [tuple(e) for e in g["conflicts"]]
        out[g["id"]] = g
    return out


wt.graphs_by_id = graphs_by_id


def design_check(plan, data):
    wn = wt.docking_pool(data)
    sha = hashlib.sha256(open(os.path.join(data, MAP), "rb").read().replace(b"\r\n", b"\n")).hexdigest()
    if sha != plan["design"]["map_sha256_with_lf_line_ends"]:
        print(f"data/{MAP} is not the map the plan was built from (SHA-256 differs)")
        return 2
    rows = read_map(os.path.join(data, MAP))
    ok = go_cells(rows) == plan["design"]["go_cells"]
    print("go rule on the map: " + ("reproduces the plan's cells" if ok else "DIFFERS from the plan"))
    picked = select(rows)
    ids = [f'path{m["n"]}-d{m["draw"]}-r{m["r"]:g}' for m in picked]
    same_sel = ids == [g["id"] for g in plan["graphs"]]
    print("selection: " + ("reproduces the plan's graphs" if same_sel else "DIFFERS from the plan"))
    ok = ok and same_sel
    for g, m in zip(plan["graphs"], picked):
        rec = graph_record(m, wn)
        keys = ("weights", "P", "best_feasible_cost", "best_feasible_string", "ground_state", "uniform_kstar",
                "conflicts")
        diffs = [k for k in keys if rec[k] != g[k]]
        if not (abs(rec["gamma"] - g["gamma"]) < 1e-9 and abs(rec["beta"] - g["beta"]) < 1e-9):
            if abs(rec["gamma"] + g["gamma"]) < 1e-9 and abs(rec["beta"] + g["beta"]) < 1e-9:
                pass                                  # mirror pair: the same output distribution (complex conjugate)
            else:
                diffs.append("angles")
        if abs(rec["uniform_reach_hi"] - g["uniform_reach_hi"]) > 1e-12 * max(1.0, g["uniform_reach_hi"]):
            diffs.append("uniform bracket")
        est = sample_pL(np.array(g["weights"]), g["P"], g["gamma"], g["beta"], g["best_feasible_cost"], 200_000,
                        [SEED, g["n"], g["draw"], 7])
        se = math.sqrt(max(g["noiseless_pL"] * (1 - g["noiseless_pL"]), 1e-12) / 200_000)
        if abs(est - g["noiseless_pL"]) > 5 * se + 2e-5:
            diffs.append(f"p(L) (fresh estimate {est:.5f})")
        print(f'  {g["id"]:18s} p(L) {g["noiseless_pL"]:.5f} (fresh {est:.5f})  u <= {g["uniform_reach_hi"]:.2e}  '
              f'k* {g["uniform_kstar"]}  ' + ("reproduces" if not diffs else "DIFFERS in " + ", ".join(diffs)))
        ok = ok and not diffs
    print("the plan reproduces from the seed and the map" if ok else "the plan does NOT reproduce")
    return 0 if ok else 2


# ============================================================ predictions
def dry_run(plan, instance=None):
    service = wt.service_for(instance)
    print(f"instance: {instance or 'IBM default choice'}")
    gs = graphs_by_id(plan)
    backends, meds, preds = {}, {}, []
    for j in wt.job_list(plan):
        g = gs[j["graph"]]
        be = backends.setdefault(j["device"], service.backend(j["device"]))
        if j["device"] not in meds:
            meds[j["device"]] = wt.medians(be)
        md = meds[j["device"]]
        isa, st = wt.transpiled(g, be)
        F = wt.fidelity(g["n"], st["cz"], md["median_cz_error"], md["median_readout_error"])
        row = dict(key=j["key"], graph=g["id"], device=j["device"], n=g["n"], r=g["r"], depth=st["depth"], cz=st["cz"],
                   final_index_layout=st["final_index_layout"], F=F, F_scaled=GO_SCALE * F, **md)
        for tag, f in (("", F), ("_scaled", GO_SCALE * F)):
            q = f * g["noiseless_pL"] + (1 - f) * g["uniform_reach_hi"]
            row.update({f"q{tag}": q, f"expected_witness_shots{tag}": SHOTS * q,
                        f"p_detect{tag}": wt.binom_sf(1, SHOTS, q),
                        f"p_beats_uniform{tag}": wt.binom_sf(g["uniform_kstar"], SHOTS, q)})
        row.update(uniform_p_detect=g["uniform_p_detect"], uniform_kstar=g["uniform_kstar"])
        preds.append(row)
        print(f'{j["key"]:32s} cz {st["cz"]:3d} (conflicts {g["n"] - 1}) depth {st["depth"]:4d} F {F:.3f}  expected '
              f'witness shots {row["expected_witness_shots"]:8.1f} (scaled {row["expected_witness_shots_scaled"]:8.1f})  '
              f'P(detect) {row["p_detect"]:.4f}  P(K >= k*) {row["p_beats_uniform"]:.4f}')
    pa = [x["p_detect"] for x in preds]
    pb = [x["p_beats_uniform"] for x in preds]
    pas = [x["p_detect_scaled"] for x in preds]
    pu = [x["uniform_p_detect"] for x in preds]
    summary = dict(predicted_runs_detecting=float(sum(pa)), interval95_detecting=wt.interval95(pa),
                   predicted_runs_detecting_scaled=float(sum(pas)), interval95_detecting_scaled=wt.interval95(pas),
                   predicted_runs_beating_uniform=float(sum(pb)), interval95_beating_uniform=wt.interval95(pb),
                   uniform_sampling_expected_detecting=float(sum(pu)), uniform_sampling_interval95=wt.interval95(pu))
    left, txt = wt.quota(service)
    print(f'\npredicted, of {len(preds)} runs: detecting {summary["predicted_runs_detecting"]:.1f} (95% '
          f'{summary["interval95_detecting"]}; with F scaled by {GO_SCALE}: {summary["predicted_runs_detecting_scaled"]:.1f}, '
          f'{summary["interval95_detecting_scaled"]}); uniformly random strings would detect '
          f'{summary["uniform_sampling_expected_detecting"]:.4f}')
    print(f"QPU time this period, as IBM reports it: {txt}")
    with open(PRED, "w", newline="\n") as fh:
        json.dump(dict(plan_sha256=plan["sha256_of_plan"], device_map=wt.device_map(plan), written_utc=wt.now_utc(),
                       shots=SHOTS, note="Pre-run check from the calibration in force when written, F = (1 - e_cz)^cz "
                       "(1 - e_ro)^n with the device medians and the transpiled CZ count; pushed before any job of the "
                       "test is submitted.", qpu_time=txt, summary=summary, predictions=preds), fh, indent=1)
    print(f"wrote {PRED}\ndry run complete: nothing submitted")


# ============================================================ scoring
def score(g, counts):
    w = np.asarray(g["weights"], float)
    Cs = g["best_feasible_cost"]
    tol = TOL * max(1.0, abs(Cs))
    K, total, lowest = 0, 0, math.inf
    for key, v in counts.items():
        c = cost_of(int(key.replace(" ", ""), 2), w, g["P"])
        total += v
        lowest = min(lowest, c)
        if c < Cs - tol:
            K += v
    return dict(shots=total, witness_shots=K, detected=K > 0, beats_uniform=K >= g["uniform_kstar"],
                uniform_p_value_of_K=wt.binom_sf(K, total, g["uniform_reach_hi"]), lowest_cost=lowest,
                distinct_strings=len(counts))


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

    rows, pending, failed = [], [], []
    for j in rec["jobs"]:
        if j.get("superseded"):
            continue
        job = svc(j.get("instance") if j.get("instance") not in (None, "default") else None).job(j["job_id"])
        status = str(job.status()).upper()
        if "DONE" not in status:
            if "ERROR" in status or "CANCEL" in status or "FAIL" in status:
                failed.append(j["key"])
                j["superseded"] = dict(utc=wt.now_utc(), status=status)
            else:
                pending.append(j["key"])
            print(f'{j["key"]:32s} {status}')
            continue
        g = gs[j["graph"]]
        counts = wt.counts_of(job)
        sc = score(g, counts)
        qs, running = wt.job_meta(job)
        pr = pred.get(j["key"], {})
        rows.append(dict(key=j["key"], graph=g["id"], device=j["device"], n=g["n"], r=g["r"], load=g["load"],
                         job_id=j["job_id"], instance=j.get("instance", "default"), running_utc=running,
                         quantum_seconds=qs, cz=j.get("cz"), depth=j.get("depth"), noiseless_pL=g["noiseless_pL"],
                         uniform_reach_hi=g["uniform_reach_hi"], uniform_p_detect=g["uniform_p_detect"],
                         uniform_kstar=g["uniform_kstar"], predicted_F=pr.get("F"),
                         predicted_witness_shots=pr.get("expected_witness_shots"),
                         predicted_witness_shots_scaled=pr.get("expected_witness_shots_scaled"),
                         predicted_p_detect=pr.get("p_detect"), predicted_p_beats_uniform=pr.get("p_beats_uniform"),
                         **sc))
        rows[-1]["counts"] = counts
    if failed:
        with open(JOBS, "w", newline="\n") as fh:
            json.dump(rec, fh, indent=1)
        print(f"{len(failed)} job(s) failed or were cancelled and are marked superseded in {JOBS}; rerun --submit to "
              f"resubmit each once")
    A = sum(r["detected"] for r in rows)
    B = sum(r["beats_uniform"] for r in rows)
    p1 = wt.upper_p([r["uniform_p_detect"] for r in rows], A) if rows else None
    p2 = wt.binom_sf(B, len(rows), ALPHA) if rows else None
    res = dict(plan_sha256=plan["sha256_of_plan"], pulled_utc=wt.now_utc(), runs_planned=len(wt.job_list(plan)),
               runs_complete=len(rows), pending=pending, failed=failed, runs_detecting=A, runs_beating_uniform=B,
               uniform_expected_detecting=float(sum(r["uniform_p_detect"] for r in rows)),
               test_1_p=p1, test_1_passed=bool(p1 is not None and p1 <= ALPHA),
               test_2_p=p2, test_2_passed=bool(p2 is not None and p2 <= ALPHA))
    cal = {}
    for name, key in (("detecting", "predicted_p_detect"), ("beating_uniform", "predicted_p_beats_uniform")):
        ps = [r[key] for r in rows if r[key] is not None]
        obs = A if name == "detecting" else B
        if ps:
            iv = wt.interval95(ps)
            cal[name] = dict(observed=obs, predicted=float(sum(ps)), interval95=iv, agrees=iv[0] <= obs <= iv[1])
    ratios = [r["witness_shots"] / r["predicted_witness_shots"] for r in rows if r.get("predicted_witness_shots")]
    res["calibration"] = cal
    res["witness_count_ratio_median"] = float(np.median(ratios)) if ratios else None
    res["runs"] = rows
    with open(OUT, "w", newline="\n") as fh:
        json.dump(res, fh, indent=1)
    cols = [k for k in rows[0] if k != "counts"] if rows else []
    with open(OUT_CSV, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(rows)
    print(f'\n{"run":32s} {"n":>3s} {"r":>5s} {"K":>6s} {"k*":>3s} {"predicted":>9s} {"detected":8s}')
    for r in sorted(rows, key=lambda r: (-r["n"], r["r"], r["device"])):
        print(f'{r["key"]:32s} {r["n"]:3d} {r["r"]:5g} {r["witness_shots"]:6d} {r["uniform_kstar"]:3d} '
              f'{(r["predicted_witness_shots"] or float("nan")):9.1f} {"yes" if r["detected"] else "no":8s}')
    print(f'\n{len(rows)} of {res["runs_planned"]} runs complete ({len(pending)} pending, {len(failed)} failed)')
    if rows:
        print(f"test 1 (detection against uniform sampling): {A} of {len(rows)} runs; uniform sampling would give "
              f"{res['uniform_expected_detecting']:.2e}; p = {p1:.3g} ({'passed' if res['test_1_passed'] else 'not passed'})")
        print(f"test 2 (K >= k* per run): {B} of {len(rows)} runs; p = {p2:.3g} "
              f"({'passed' if res['test_2_passed'] else 'not passed'})")
        if ratios:
            print(f"witness shots against the prediction: median ratio {res['witness_count_ratio_median']:.2f}")
    print(f"wrote {OUT} and {OUT_CSV}")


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
        devices = ["ibm_fez", "ibm_kingston"]
        plan = dict(created_utc=wt.now_utc(),
                    purpose="Third hardware test: does the cost witness appear in IBM Heron hardware samples on paths "
                            "larger than those of the December test, where uniformly random strings essentially never "
                            "land below the best feasible cost?",
                    hardware=dict(backends=devices, runs_per_device=1, total_jobs=len(graphs) * len(devices),
                                  shots=SHOTS, seconds_budgeted_per_job=SEC_PER_JOB),
                    design=design, rule=RULE, graphs=graphs)
        plan["sha256_of_plan"] = wt.plan_hash(plan)
        with open(PLAN, "w", newline="\n") as fh:
            json.dump(plan, fh, indent=1)
        print(f"wrote {PLAN}: {len(graphs)} graphs, {len(graphs) * len(devices)} jobs, sha256 {plan['sha256_of_plan']}")
        sys.exit(0)
    if "--instances" in sys.argv:
        wt.list_instances()
        sys.exit(0)
    check_dependency()
    INSTANCE = arg_value("--instance")
    plan = wt.load_plan()
    if "--design" in sys.argv:
        sys.exit(design_check(plan, os.path.dirname(os.path.abspath(PLAN))))
    elif "--devices" in sys.argv:
        sys.exit(wt.check_devices(plan, instance=INSTANCE))
    elif "--dry-run" in sys.argv:
        dry_run(plan, instance=INSTANCE)
    elif "--submit" in sys.argv:
        wt.submit(plan, max_jobs=arg_value("--max-jobs"), instance=INSTANCE)
    elif "--pull" in sys.argv:
        pull(plan)
    else:
        print(__doc__)
