"""
load_test.py  --  pre-registered hardware test of the penalty-load criterion for the mode at 9 to 12 qubits
                  (second hardware test, part B; 24 Dec 2026)

The penalty load lambda = P * (mean conflicts per node) / (mean weight) decides, in depth-one simulation, whether the most
frequent string (the mode) of an instance with a too-small penalty is infeasible and so shows the error: it shows below
lambda of about 1.5 and hides as an ordinary clique above about 3, whatever the size. Earlier hardware runs were at most
11 qubits, and the record alone could suggest that larger graphs hide the error. This test runs, at each of 9, 10, 11 and
12 nodes, one low-load graph (a path, docking weights, r = 0.5) and one high-load graph (a random graph with three
conflicts per node, docking weights, r = 0.9) on two IBM Heron processors, plus two near-threshold graphs at 12 nodes.
Every graph has a too-small penalty. If the load decides, the low-load runs show the error and the high-load runs hide
it at every size.

Everything that decides the outcome is fixed in load_test_plan.json before any job runs: the graphs, penalties, angles,
witness sets L, the noiseless mode of every graph, the arms and the rules. A hash over those parts is stored in the plan;
this script stops if the file no longer matches it.

Devices, QPU time, submission and job retrieval are those of witness_test.py version 1.1 (same folder), unchanged; this
script points them at its own files and adds the plan, the predictions and the scoring.

Run from the data folder inside qpyenv:
  python ..\\scripts\\load_test.py --design
        repeats the selection of every graph from the plan's seed and rules and checks that it gives the plan (writes nothing)
  python ..\\scripts\\load_test.py --instances
        lists the IBM instances of this account with their plan and QPU time
  python ..\\scripts\\load_test.py --devices --instance NAME
        lists the devices the instance can use and the QPU time left; a planned device it cannot use is replaced by the
        plan's substitution rule only after you type AMEND, and only before any job is submitted. Exit code 0: go on; 2: stop.
  python ..\\scripts\\load_test.py --dry-run --instance NAME
        recomputes every graph and checks it against the plan, transpiles each circuit for its device, and writes
        load_test_predictions.json: the pre-run check's predictions from the calibration in force. Submits nothing.
  python ..\\scripts\\load_test.py --submit --instance NAME [--max-jobs N|all]
        submits, in plan order, the jobs not yet submitted that fit in the QPU time left (16 s budgeted per job of 16,384
        shots). Safe to rerun. Rewrites load_test_jobs.json after every job.
  python ..\\scripts\\load_test.py --pull
        retrieves finished jobs from the instance that ran each, scores them by the plan's rules, writes
        analysis_load_test.json and load_test_runs.csv, and prints the scoreboard.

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

PLAN = "load_test_plan.json"
JOBS = "load_test_jobs.json"
PRED = "load_test_predictions.json"
OUT = "analysis_load_test.json"
OUT_CSV = "load_test_runs.csv"
SHOTS = 16384
SEC_PER_JOB = 16           # 4 s per 4,096 shots in the December and witness tests, scaled to 16,384 shots
SEED = 20261224
FAMCODE = {"path": 1, "ring": 2, "reg3": 3}
SIZES = (9, 10, 11, 12)
ALPHA = 0.001
TRIALS = 2000
SCALE_PART_A = 0.67        # median observed / predicted witness count in part A (secondary prediction only)
WITNESS_TEST_SHA256_LF = "13332dba2e5fd48b7d4a70833df9504f7a380f499820292c8d0b942c09cf3952"

# the transport of witness_test.py, pointed at this test's files
wt.PLAN, wt.JOBS, wt.PRED, wt.SEC_PER_JOB = PLAN, JOBS, PRED, SEC_PER_JOB

RULE = dict(
    unit="one job: one graph on one device, 16,384 shots, SamplerV2 defaults (no dynamical decoupling, no twirling), "
         "circuit transpiled at submission with optimization level 3 and seed_transpiler 2026",
    mode="the run's most frequent string; with ties, all strings sharing the top count",
    shows="the run shows the error when every top string is infeasible (some conflict has both nodes at 1)",
    hides="the run hides the error when every top string is feasible (a clique of the complement, or the empty string)",
    tie="a run whose top strings mix infeasible and feasible strings neither shows nor hides",
    arms="low: path conflict graph, docking weights, r = 0.5 (load 1.1 to 1.3); high: random three-conflicts-per-node "
         "graph, docking weights, r = 0.9 (load 2.9 to 3.9); near: two 12-node graphs whose noiseless mode leads by "
         "less than 1.5 (secondary)",
    prediction="every low-load run shows and every high-load run hides, or all but one in each arm",
    test_1="Load decides the class at fixed size: one-sided Fisher exact test on the 16 low- and high-load runs, arm "
           "(low, high) against outcome (shows, does not show); the load effect is confirmed at p <= 0.001.",
    test_2="The shown error comes from the circuit, not from noise: for the 8 low-load runs, the number whose top "
           "string lies in the graph's witness set L (cost below the best feasible cost) is compared with the number "
           "expected if every shot were a uniformly random string (per run |L| / 2^n); one-sided Poisson-binomial "
           "p-value; confirmed at p <= 0.001. A run with tied top strings counts only if all of them lie in L.",
    calibration="Secondary: the pre-run check's per-run probabilities that the mode shows, from the calibration in force "
                "(F = (1 - e_cz)^n_cz (1 - e_ro)^n, frozen formula of visibility_check.py) and with F scaled by 0.67 "
                "(part A's median ratio), written to load_test_predictions.json and pushed before any job runs; for "
                "each arm, the observed number of runs showing against the central 95% interval of its "
                "Poisson-binomial distribution.",
    near="Secondary, descriptive: the near-threshold runs' classes against the check's probabilities.",
    witness="Secondary, descriptive: witness shots K per run (at these sizes uniform sampling also finds L).",
    exclusions="A job that IBM reports as failed or cancelled is resubmitted once in its place in the order; no finished "
               "run is dropped or repeated. Every result is reported whatever it shows, with the number of runs that "
               "completed.")


# ============================================================ instances
def regular(rng, n, d):
    """Random d-regular conflict graph (load-law simulations, scripts/load_law.py): circulant start, then degree-preserving
    double-edge swaps. For odd n and odd d one node keeps degree d - 1."""
    E = set()
    for i in range(n):
        for k in range(1, d // 2 + 1):
            E.add(tuple(sorted((i, (i + k) % n))))
    if d % 2:
        for i in range(n // 2):
            E.add((i, i + n // 2))
    L = sorted(E)
    for _ in range(20 * len(L)):
        i, j = rng.choice(len(L), 2, replace=False)
        (a, b), (c, e) = L[i], L[j]
        if len({a, b, c, e}) < 4:
            continue
        if rng.random() < 0.5:
            c, e = e, c
        n1, n2 = tuple(sorted((a, e))), tuple(sorted((c, b)))
        if n1 in E or n2 in E:
            continue
        E.discard(L[i]); E.discard(L[j]); E.add(n1); E.add(n2); L[i], L[j] = n1, n2
    return sorted(E)


def edges_of(fam, n, rng):
    if fam == "path":
        return [(i, i + 1) for i in range(n - 1)]
    if fam == "ring":
        return [(i, (i + 1) % n) for i in range(n)]
    if fam == "reg3":
        return [tuple(map(int, e)) for e in regular(rng, n, 3)]
    raise ValueError(fam)


def instance(fam, n, pool_name, r, k, wn):
    """Draw k of a family: conflicts, weights, penalty, grid-rule angles and the exact noiseless depth-one output."""
    tag = 0 if pool_name == "docking" else 1
    rng = np.random.default_rng([SEED, n, k, FAMCODE[fam], int(round(100 * r)), tag])
    ne = edges_of(fam, n, rng)
    w = rng.choice(wn, n) if pool_name == "docking" else rng.uniform(0.0, 1.0, n)
    P = r * float(np.max(w))
    E, infeas, best, L = wt.problem(w, ne, P)
    gs_inf = bool(E[infeas].min() < best - wt.TOL * max(1.0, abs(best)))
    g, b, ecf = wt.grid_angles(w, P, ne)
    p = np.abs(wt.statevector(E, n, g, b)) ** 2
    m = int(np.argmax(p))
    other = p[~infeas].max() if infeas[m] else p[infeas].max()
    lam = r * float(np.max(w)) / float(np.mean(w)) * (2 * len(ne) / n)
    return dict(fam=fam, n=n, pool=pool_name, r=r, k=k, ne=ne, w=w, P=P, E=E, infeas=infeas, best=best, L=L, p=p,
                gamma=g, beta=b, ecf=ecf, gs_infeasible=gs_inf, mode=m, mode_cls=wt.cls_of(m, ne),
                mode_in_L=bool(np.isin(m, L)), margin=float(p[m] / other), p_mode=float(p[m]), lam=lam,
                pL=float(p[L].sum()))


def rule_low(c):
    return c["mode_cls"] == "infeasible" and c["mode_in_L"] and c["margin"] >= 2.0 and c["p_mode"] >= 0.01


def rule_high(c):
    return c["mode_cls"] in ("clique", "empty") and c["margin"] >= 1.5 and c["p_mode"] >= 0.005


def rule_near(c):
    return c["margin"] < 1.5


SELECTION = ([("low", "path", n, "docking", 0.5, rule_low) for n in SIZES]
             + [("high", "reg3", n, "docking", 0.9, rule_high) for n in SIZES]
             + [("near", "path", 12, "docking", 0.9, rule_near), ("near", "ring", 12, "uniform", 0.75, rule_near)])
SELECTION_TEXT = ("For each arm and size, draws k = 0, 1, 2, ... (seed [20261224, n, k, family code, 100 r, pool code]) "
                  "are taken in order and the first with an infeasible ground state that meets the arm's rule is kept. "
                  "low: the noiseless mode is infeasible, lies in L, leads the best feasible string by at least 2 and has "
                  "probability at least 0.01. high: the noiseless mode is a clique or the empty string, leads the best "
                  "infeasible string by at least 1.5 and has probability at least 0.005. near: the noiseless mode leads "
                  "by less than 1.5. Rules use the noiseless distribution only, never hardware output.")


def select(wn, max_draws=400, verbose=True):
    out = []
    for arm, fam, n, pool_name, r, ok in SELECTION:
        for k in range(max_draws):
            c = instance(fam, n, pool_name, r, k, wn)
            if c["gs_infeasible"] and ok(c):
                c["arm"] = arm
                out.append(c)
                if verbose:
                    print(f"  {arm:4s} {fam}{n} draw {k}: load {c['lam']:.2f}, mode {c['mode_cls']}"
                          f"{' in L' if c['mode_in_L'] else ''}, lead {c['margin']:.2f}, p {c['p_mode']:.4f}")
                break
        else:
            sys.exit(f"no draw of {arm} {fam}{n} met the rule in {max_draws} draws")
    return out


def bits(x, n):
    return format(int(x), f"0{n}b")


def graph_record(c):
    n = c["n"]
    gs = int(np.argmin(c["E"]))
    feas_best = int(np.flatnonzero(~c["infeas"])[np.argmin(c["E"][~c["infeas"]])])
    L = [int(x) for x in c["L"]]
    return dict(id=f'{c["arm"]}-{c["fam"]}{n}-d{c["k"]}', arm=c["arm"], n=n, draw=c["k"], family=c["fam"],
                pool=c["pool"], conflicts=[list(e) for e in c["ne"]], weights=[float(x) for x in c["w"]], r=c["r"],
                P=c["P"], load=c["lam"], mean_conflicts_per_node=2 * len(c["ne"]) / n, gamma=c["gamma"], beta=c["beta"],
                expected_cost_closed_form=c["ecf"], best_feasible_cost=c["best"], best_feasible_string=bits(feas_best, n),
                ground_state=bits(gs, n), ground_state_cost=float(c["E"][gs]), L=L, L_size=len(L),
                L_sha256=hashlib.sha256(json.dumps(L).encode()).hexdigest(),
                noiseless_mode=bits(c["mode"], n), noiseless_mode_index=c["mode"], noiseless_mode_class=c["mode_cls"],
                noiseless_mode_in_L=c["mode_in_L"], noiseless_mode_prob=c["p_mode"], noiseless_lead=c["margin"],
                noiseless_pL=c["pL"], infeasible_fraction=float(c["infeas"].mean()),
                uniform_p_mode_in_L=len(L) / 2 ** n,
                predicted_class={"low": "shows", "high": "hides", "near": "secondary"}[c["arm"]])


def build_plan(data):
    wn = wt.docking_pool(data)
    sel = select(wn)
    design = dict(seed=SEED, shots=SHOTS, sizes=list(SIZES), devices=["ibm_fez", "ibm_kingston"], runs_per_device=1,
                  alpha=ALPHA, families="path (two conflicts per inner node, native on heavy-hex at every length); reg3 "
                  "(three conflicts per node, one node with two for odd n; needs swap gates); ring (12 nodes, native)",
                  pool="relative node weights of the two executed docking graphs (2BM2 job d95ti2otcv6s73dj4f7g, 1HSG job "
                       "d96imekqp3as739qlehg), 22 values, drawn with replacement; near-threshold ring: uniform weights "
                       "on [0, 1)", selection=SELECTION_TEXT, angles="grid rule of the paper (first minimum of the "
                       "closed-form depth-one expected cost on a 32 x 32 grid)",
                  depends_on=dict(file="scripts/witness_test.py", version="1.1",
                                  sha256_with_lf_line_ends=WITNESS_TEST_SHA256_LF))
    return design, [graph_record(c) for c in sel]


def check_dependency():
    path = os.path.join(HERE, "witness_test.py")
    h = hashlib.sha256(open(path, "rb").read().replace(b"\r\n", b"\n")).hexdigest()
    if h != WITNESS_TEST_SHA256_LF:
        sys.exit("scripts/witness_test.py is not version 1.1 (its SHA-256 differs); stopping")


def same_angles(a, b):
    return all(math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-12) for x, y in zip(a, b))


def design_check(plan, data):
    """Repeats the selection and compares every graph with the plan. The grid's expected cost is symmetric under
    (gamma, beta) -> (-gamma, -beta), so its minimum comes in mirror pairs whose values differ only by rounding, and
    another machine's floating point can return the other member of a pair. Both give the same output distribution
    (the state at the mirror point is the complex conjugate), so a mirror pair is accepted after checking that the two
    distributions agree; the plan's own angles are the ones that run."""
    wn = wt.docking_pool(data)
    sel = select(wn, verbose=False)
    planned = {g["id"]: g for g in plan["graphs"]}
    keys = ("conflicts", "weights", "L", "noiseless_mode_index", "noiseless_mode_class", "best_feasible_string")
    bad = 0
    for c in sel:
        rec = graph_record(c)
        g = planned.get(rec["id"])
        if g is None:
            print(f'  {rec["id"]:22s} DIFFERS (not in the plan)')
            bad += 1
            continue
        diffs = [k for k in keys if rec[k] != g[k]]
        note = ""
        here, there = (rec["gamma"], rec["beta"]), (g["gamma"], g["beta"])
        if not same_angles(here, there):
            if same_angles(here, (-there[0], -there[1])):
                gap = float(np.max(np.abs(noiseless(g)[0] - c["p"])))
                if gap < 1e-10:
                    note = (" (mirror-pair angles; identical output distribution)" if gap == 0 else
                            f" (mirror-pair angles; output distributions agree to {gap:.1e})")
                else:
                    diffs.append(f"angles (mirror pair, but distributions differ by {gap:.1e})")
            else:
                diffs.append("angles")
        print(f'  {rec["id"]:22s} ' + ("reproduces" + note if not diffs else "DIFFERS in " + ", ".join(diffs)))
        bad += bool(diffs)
    if bad or len(sel) != len(planned):
        print("the selection does not reproduce the plan")
        return 2
    print(f"the selection reproduces all {len(sel)} graphs of the plan")
    return 0


# ============================================================ predictions
def noiseless(g):
    n = g["n"]
    E, infeas, best, L = wt.problem(np.asarray(g["weights"]), [tuple(e) for e in g["conflicts"]], g["P"])
    p = np.abs(wt.statevector(E, n, g["gamma"], g["beta"])) ** 2
    return p, infeas, L


def dry_run(plan, instance=None):
    service = wt.service_for(instance)
    print(f"instance: {instance or 'IBM default choice'}")
    gs = wt.graphs_by_id(plan)
    dm = wt.device_map(plan)
    backends, meds, preds = {}, {}, []
    for j in wt.job_list(plan):
        g = gs[j["graph"]]
        p, infeas, L = noiseless(g)
        m = int(np.argmax(p))
        if [int(x) for x in L] != g["L"] or m != g["noiseless_mode_index"]:
            sys.exit(f'{g["id"]}: recomputed witness set or noiseless mode differs from the plan; stopping')
        be = backends.setdefault(j["device"], service.backend(j["device"]))
        if j["device"] not in meds:
            meds[j["device"]] = wt.medians(be)
        isa, st = wt.transpiled(g, be)
        md = meds[j["device"]]
        F = wt.fidelity(g["n"], st["cz"], md["median_cz_error"], md["median_readout_error"])
        inL = np.zeros(len(p), bool); inL[L] = True
        row = dict(key=j["key"], graph=g["id"], arm=g["arm"], device=j["device"], n=g["n"], depth=st["depth"],
                   cz=st["cz"], F=F, F_scaled=SCALE_PART_A * F, **md,
                   p_shows=wt.p_show(p, infeas, SHOTS, F, trials=TRIALS),
                   p_shows_scaled=wt.p_show(p, infeas, SHOTS, SCALE_PART_A * F, trials=TRIALS),
                   p_hides=wt.p_show(p, ~infeas, SHOTS, F, trials=TRIALS),
                   p_mode_in_L=wt.p_show(p, inL, SHOTS, F, trials=TRIALS),
                   uniform_p_mode_in_L=g["uniform_p_mode_in_L"])
        preds.append(row)
        print(f'{j["key"]:28s} cz {st["cz"]:3d} depth {st["depth"]:4d} F {F:.3f}  P(shows) {row["p_shows"]:.3f} '
              f'(scaled {row["p_shows_scaled"]:.3f})  P(hides) {row["p_hides"]:.3f}  P(mode in L) {row["p_mode_in_L"]:.3f}')
    summary = {}
    for arm in ("low", "high", "near"):
        ps = [x["p_shows"] for x in preds if x["arm"] == arm]
        pss = [x["p_shows_scaled"] for x in preds if x["arm"] == arm]
        summary[arm] = dict(runs=len(ps), predicted_shows=float(sum(ps)), interval95_shows=wt.interval95(ps),
                            predicted_shows_scaled=float(sum(pss)), interval95_shows_scaled=wt.interval95(pss))
    rec = dict(plan_sha256=plan["sha256_of_plan"], device_map=dm, written_utc=wt.now_utc(), shots=SHOTS,
               note="Pre-run check from the calibration in force when written; pushed before any job of the test is "
                    "submitted.", summary=summary, predictions=preds)
    with open(PRED, "w", newline="\n") as fh:
        json.dump(rec, fh, indent=1)
    for arm, s in summary.items():
        print(f'{arm:5s}: runs showing predicted {s["predicted_shows"]:.1f} (95% {s["interval95_shows"]}); with F scaled '
              f'by {SCALE_PART_A}: {s["predicted_shows_scaled"]:.1f} (95% {s["interval95_shows_scaled"]})')
    print(f"wrote {PRED}")


# ============================================================ scoring
def fisher_greater(a, b, c, d):
    """One-sided Fisher exact p for the 2x2 table [[a, b], [c, d]]: P(X >= a) under the hypergeometric margins."""
    n1, n2, k = a + b, c + d, a + c
    N = n1 + n2
    tot = math.comb(N, k)
    return sum(math.comb(n1, x) * math.comb(n2, k - x) for x in range(a, min(n1, k) + 1)) / tot


def score(g, counts):
    n = g["n"]
    xs = {int(s.replace(" ", ""), 2): v for s, v in counts.items()}
    top = max(xs.values())
    tops = [x for x, v in xs.items() if v == top]
    cls = [wt.cls_of(x, [tuple(e) for e in g["conflicts"]]) for x in tops]
    if all(c == "infeasible" for c in cls):
        outcome = "shows"
    elif all(c != "infeasible" for c in cls):
        outcome = "hides"
    else:
        outcome = "tie"
    Lset = set(g["L"])
    K = sum(v for x, v in xs.items() if x in Lset)
    return dict(shots=sum(xs.values()), outcome=outcome, mode_count=top, mode_strings=len(tops),
                mode=bits(tops[0], n) if len(tops) == 1 else None, mode_classes=sorted(set(cls)),
                mode_in_L=all(x in Lset for x in tops), mode_is_noiseless_mode=tops == [g["noiseless_mode_index"]],
                witness_shots=K)


def pull(plan, service_factory=None):
    gs = wt.graphs_by_id(plan)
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
        sc = score(g, wt.counts_of(job))
        qs, running = wt.job_meta(job)
        pr = pred.get(j["key"], {})
        rows.append(dict(key=j["key"], graph=g["id"], arm=g["arm"], family=g["family"], device=j["device"], n=g["n"],
                         load=g["load"], job_id=j["job_id"], instance=j.get("instance", "default"), running_utc=running,
                         quantum_seconds=qs, cz=j.get("cz"), depth=j.get("depth"), predicted_class=g["predicted_class"],
                         predicted_p_shows=pr.get("p_shows"), predicted_p_shows_scaled=pr.get("p_shows_scaled"),
                         predicted_F=pr.get("F"), noiseless_mode=g["noiseless_mode"], L_size=g["L_size"],
                         uniform_p_mode_in_L=g["uniform_p_mode_in_L"], **sc, counts=None))
        rows[-1]["counts"] = wt.counts_of(job)
    if failed:
        with open(JOBS, "w", newline="\n") as fh:
            json.dump(rec, fh, indent=1)
        print(f"{len(failed)} job(s) failed or were cancelled and are marked superseded in {JOBS}; rerun --submit to "
              f"resubmit each once")
    low = [r for r in rows if r["arm"] == "low"]; high = [r for r in rows if r["arm"] == "high"]
    near = [r for r in rows if r["arm"] == "near"]
    a = sum(r["outcome"] == "shows" for r in low); b = len(low) - a
    c = sum(r["outcome"] == "shows" for r in high); d = len(high) - c
    p1 = fisher_greater(a, b, c, d) if low and high else None
    inL = sum(r["mode_in_L"] for r in low)
    p2 = wt.upper_p([r["uniform_p_mode_in_L"] for r in low], inL) if low else None
    hides_high = sum(r["outcome"] == "hides" for r in high)
    res = dict(plan_sha256=plan["sha256_of_plan"], pulled_utc=wt.now_utc(), runs_planned=len(wt.job_list(plan)),
               runs_complete=len(rows), pending=pending, failed=failed,
               low_shows=a, low_runs=len(low), high_hides=hides_high, high_shows=c, high_runs=len(high),
               prediction_held=bool(len(low) and len(high) and a >= len(low) - 1 and hides_high >= len(high) - 1),
               test_1_fisher_p=p1, test_1_passed=bool(p1 is not None and p1 <= ALPHA),
               low_mode_in_L=inL, test_2_uniform_expected=float(sum(r["uniform_p_mode_in_L"] for r in low)),
               test_2_p=p2, test_2_passed=bool(p2 is not None and p2 <= ALPHA), near=[(r["key"], r["outcome"]) for r in near])
    cal = {}
    for arm, rs in (("low", low), ("high", high), ("near", near)):
        ps = [r["predicted_p_shows"] for r in rs if r["predicted_p_shows"] is not None]
        pss = [r["predicted_p_shows_scaled"] for r in rs if r["predicted_p_shows_scaled"] is not None]
        obs = sum(r["outcome"] == "shows" for r in rs)
        if ps:
            i1, i2 = wt.interval95(ps), wt.interval95(pss)
            cal[arm] = dict(observed_shows=obs, interval95=i1, agrees=i1[0] <= obs <= i1[1], interval95_scaled=i2,
                            agrees_scaled=i2[0] <= obs <= i2[1])
    res["calibration"] = cal
    res["runs"] = rows
    with open(OUT, "w", newline="\n") as fh:
        json.dump(res, fh, indent=1)
    cols = [k for k in rows[0] if k != "counts"] if rows else []
    with open(OUT_CSV, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        wr.writeheader(); wr.writerows(rows)
    print(f'\n{"run":28s} {"arm":4s} {"load":>5s} {"cz":>4s} {"outcome":8s} {"in L":5s} {"top":>5s} {"predicted":9s}')
    for r in sorted(rows, key=lambda r: (r["n"], r["arm"], r["device"])):
        print(f'{r["key"]:28s} {r["arm"]:4s} {r["load"]:5.2f} {str(r["cz"]):>4s} {r["outcome"]:8s} '
              f'{"y" if r["mode_in_L"] else "n":5s} {r["mode_count"]:5d} {r["predicted_class"]:9s}')
    print(f'\n{len(rows)} of {res["runs_planned"]} runs complete ({len(pending)} pending, {len(failed)} failed)')
    print(f"low load: shows in {a} of {len(low)}; high load: hides in {hides_high} of {len(high)}; "
          f"prediction {'held' if res['prediction_held'] else 'did not hold'}")
    if p1 is not None:
        print(f"test 1 (load decides the class): Fisher p = {p1:.3g} ({'passed' if res['test_1_passed'] else 'not passed'})")
    if p2 is not None:
        print(f"test 2 (mode in L on low load): {inL} of {len(low)} runs; uniform sampling would give "
              f"{res['test_2_uniform_expected']:.3f}; p = {p2:.3g} ({'passed' if res['test_2_passed'] else 'not passed'})")
    for arm, cdict in cal.items():
        print(f'check, {arm}: shows {cdict["observed_shows"]}, predicted 95% {cdict["interval95"]} '
              f'({"agrees" if cdict["agrees"] else "does not agree"}); F scaled: {cdict["interval95_scaled"]} '
              f'({"agrees" if cdict["agrees_scaled"] else "does not agree"})')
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
        plan = dict(created_utc=wt.now_utc(),
                    purpose="Second hardware test, part B: at 9 to 12 qubits on IBM Heron hardware, does the penalty "
                            "load rather than the size decide whether the mode shows a too-small penalty?",
                    hardware=dict(backends=["ibm_fez", "ibm_kingston"], runs_per_device=1, total_jobs=len(graphs) * 2,
                                  shots=SHOTS, seconds_budgeted_per_job=SEC_PER_JOB),
                    design=design, rule=RULE, graphs=graphs)
        plan["sha256_of_plan"] = wt.plan_hash(plan)
        with open(PLAN, "w", newline="\n") as fh:
            json.dump(plan, fh, indent=1)
        print(f"wrote {PLAN}: {len(graphs)} graphs, sha256 {plan['sha256_of_plan']}")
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
