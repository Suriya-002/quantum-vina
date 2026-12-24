"""
witness_test.py  --  pre-registered hardware test of the cost witness at 14 to 22 qubits
                     (second hardware test, part A; 23 Dec 2026)

A penalty that is too small leaves the QAOA ground state infeasible. The cost witness is any sample whose cost lies
below the best feasible cost C*; such a sample exists only when the penalty is too small. In the earlier hardware
record (graphs of 11 nodes or fewer) 4,096 uniformly random strings would also have hit the witness set L in every
run, so that record cannot show what the QAOA samples add. This test runs path conflict graphs of 14 to 22 nodes,
chosen so that 4,096 uniformly random strings would usually miss L, and asks whether hardware samples hit it.

Everything that decides the outcome is fixed in witness_test_plan.json before any job runs: the graphs, the penalty,
the angles, the witness set L of every graph (as a list of string indices), the uniform-sampling thresholds and the
rules. A hash over those parts is stored in the plan; this script stops if the file no longer matches it.

Run from the data folder inside qpyenv:
  python ..\\scripts\\witness_test.py --design
        repeats the instance selection from the plan's seed and checks that it gives the plan's graphs (writes nothing)
  python ..\\scripts\\witness_test.py --devices
        lists the devices this account can use and the QPU time left. A planned device this account cannot use is
        replaced by the plan's substitution rule only after you type AMEND, and only before any job is submitted.
        Exit code 0: go on; 2: stop.
  python ..\\scripts\\witness_test.py --dry-run
        recomputes every graph's witness set, angles and noiseless probabilities and checks them against the plan,
        transpiles each circuit for its devices, and writes witness_test_predictions.json: the pre-run check's
        predictions from today's calibration (the fidelity formula of visibility_check.py). Submits nothing.
  python ..\\scripts\\witness_test.py --submit [--max-jobs N]
        submits, in plan order, the jobs not yet submitted that fit in the QPU time IBM reports as left (5 s budgeted
        per job; the December jobs took 4 s each). Safe to rerun after an interruption or once the quota renews.
        Rewrites witness_test_jobs.json after every job.
  python ..\\scripts\\witness_test.py --pull
        retrieves finished jobs, scores them by the plan's rules, writes analysis_witness_test.json and
        witness_test_runs.csv, and prints the scoreboard.

Bit convention as everywhere in this repository: node k <-> qubit k <-> classical bit k; strings are printed with node
n-1 leftmost (get_counts order), and an integer index has node k as bit k.

Version 1.1 (23 Dec 2026, after the first 6 jobs ran on the free plan): adds the choice of the IBM instance that pays for
the jobs. Graph selection, angles, witness sets, predictions and scoring are unchanged.
  python ..\\scripts\\witness_test.py --instances
        lists the IBM instances of this account with their plan and the QPU time IBM reports for each
  --instance NAME  (with --devices or --submit)
        uses that instance instead of IBM's default choice; each job records the instance that ran it, and --pull
        fetches every job from its own instance
  --max-jobs all   (with --submit)
        submits every remaining job when IBM reports no limit in seconds for the instance
Each job submitted by version 1.1 also records the versions of Python, NumPy, Qiskit and qiskit-ibm-runtime used.
"""
import csv
import datetime
import hashlib
import importlib
import json
import math
import os
import platform
import sys

import numpy as np

PLAN = "witness_test_plan.json"
JOBS = "witness_test_jobs.json"
PRED = "witness_test_predictions.json"
OUT = "analysis_witness_test.json"
OUT_CSV = "witness_test_runs.csv"
GRID = 32
GAM = np.linspace(-np.pi, np.pi, GRID)
BET = np.linspace(-np.pi / 2, np.pi / 2, GRID)
TOL = 1e-9
SEED_TRANSPILER = 2026
SEC_PER_JOB = 5
TRIALS = 2000
MC_SEED = 2026
SUB_RULE = ("A planned device that this account cannot use is replaced by an operational device with native CZ gates, "
            "at least as many qubits as the largest circuit, not already used by the plan, and the same processor "
            "family as the plan's other device; the same processor revision is preferred, then the fewest queued "
            "jobs, then the name. Graphs, angles, witness sets and rules are unchanged, and the substitution is "
            "recorded before any job is submitted.")


def now_utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


# ============================================================ problem, witness set, depth-one QAOA
def path(n):
    return [(i, i + 1) for i in range(n - 1)]


def problem(w, ne, P):
    """Cost of every string, its feasibility, the best feasible cost C* and the witness set L (indices, sorted).
    C(x) = -sum_i w_i x_i + P sum_(i,j) conflict x_i x_j; a string is infeasible when a conflict has both nodes at 1."""
    w = np.asarray(w, float)
    n = len(w)
    idx = np.arange(2 ** n, dtype=np.uint32)
    E = np.zeros(2 ** n)
    for k in range(n):
        E -= w[k] * ((idx >> np.uint32(k)) & np.uint32(1))
    infeas = np.zeros(2 ** n, bool)
    for i, j in ne:
        both = (((idx >> np.uint32(i)) & (idx >> np.uint32(j))) & np.uint32(1)).astype(bool)
        E[both] += P
        infeas |= both
    best = float(E[~infeas].min())
    L = np.flatnonzero(infeas & (E < best - TOL * max(1.0, abs(best))))
    return E, infeas, best, L


def ising(w, P, ne):
    n = len(w)
    d = np.zeros(n)
    for i, j in ne:
        d[i] += 1
        d[j] += 1
    return np.asarray(w, float) / 2 - P / 4 * d, d


def closed_form_grid(w, P, ne, gam=GAM, bet=BET):
    """Expected cost on the (gamma, beta) grid from the closed-form depth-one expectation values (Ozaeta, van Dam and
    McMahon, QST 2022); the same function as scripts/load_law.py. Conflicts carry J = P/4."""
    n = len(w)
    h, d = ising(w, P, ne)
    g = gam[:, None]
    s2b, s4b = np.sin(2 * bet)[None, :], np.sin(4 * bet)[None, :]
    ch = np.cos(g * P / 2)
    cf = np.cos(g * P)
    Zg = np.sin(2 * g * h[None, :]) * ch ** d[None, :]
    total = (Zg @ h)[:, None] * s2b
    nb = [set() for _ in range(n)]
    for i, j in ne:
        nb[i].add(j)
        nb[j].add(i)
    for u, v in ne:
        c = len(nb[u] & nb[v])
        e = (len(nb[u]) - 1 - c) + (len(nb[v]) - 1 - c)
        t1 = 0.5 * s4b * np.sin(g * P / 2) * (np.cos(2 * g * h[u]) * ch ** (d[u] - 1) + np.cos(2 * g * h[v]) * ch ** (d[v] - 1))
        t2 = 0.5 * s2b ** 2 * (np.cos(2 * g * (h[u] + h[v])) * cf ** c * ch ** e - np.cos(2 * g * (h[u] - h[v])) * ch ** e)
        total = total + (P / 4) * (t1 - t2)
    const = -np.sum(w) / 2 + P / 4 * len(ne)
    return const + total


def grid_angles(w, P, ne):
    """The paper's grid rule: first minimum of the expected cost on a 32 x 32 grid, gamma outer, beta inner."""
    vals = closed_form_grid(w, P, ne)
    k = int(np.argmin(vals))
    gi, bi = divmod(k, GRID)
    return float(GAM[gi]), float(BET[bi]), float(vals[gi, bi])


def statevector(E, n, g, b):
    """Depth-one QAOA state: exp(-i g C) on |+>^n, then RX(2b) on every qubit."""
    psi = np.exp(-1j * g * E) / np.sqrt(2.0 ** n)
    c, s = np.cos(b), np.sin(b)
    for k in range(n):
        v = psi.reshape(2 ** (n - k - 1), 2, 2 ** k)
        a0 = v[:, 0, :].copy()
        a1 = v[:, 1, :]
        v[:, 0, :] = c * a0 - 1j * s * a1
        v[:, 1, :] = -1j * s * a0 + c * a1
        psi = v.reshape(-1)
    return psi


def qaoa_circuit(n, w, P, ne, gamma, beta):
    """Same construction as scripts/corrected_penalty_arm.py: H on all qubits, RZ(2 gamma h_i), RZZ(2 gamma P/4) on
    each conflict, RX(2 beta), measure qubit k into classical bit k."""
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(n, n)
    qc.h(range(n))
    lin = np.asarray(w, float) / 2.0
    quad = {}
    for i, j in ne:
        quad[(i, j)] = P / 4.0
        lin[i] -= P / 4.0
        lin[j] -= P / 4.0
    for i in range(n):
        if abs(lin[i]) > 1e-12:
            qc.rz(2 * gamma * lin[i], i)
    for (i, j), c in quad.items():
        qc.rzz(2 * gamma * c, i, j)
    qc.rx(2 * beta, range(n))
    qc.measure(range(n), range(n))
    return qc


def cls_of(x, ne):
    if x == 0:
        return "empty"
    for i, j in ne:
        if (x >> i) & 1 and (x >> j) & 1:
            return "infeasible"
    return "clique"


# ============================================================ statistics (no scipy needed)
def _log_pmf(j, N, f):
    return math.lgamma(N + 1) - math.lgamma(j + 1) - math.lgamma(N - j + 1) + j * math.log(f) + (N - j) * math.log1p(-f)


def binom_sf(k, N, f):
    """P(X >= k) for X ~ Binomial(N, f)."""
    if k <= 0:
        return 1.0
    if k > N or f <= 0.0:
        return 0.0
    if f >= 1.0:
        return 1.0
    if k > N * f:
        logs = []
        for j in range(k, N + 1):
            t = _log_pmf(j, N, f)
            logs.append(t)
            if j > k + 5 and t < max(logs) - 50:
                break
        m = max(logs)
        return min(1.0, math.exp(m) * sum(math.exp(t - m) for t in logs))
    return max(0.0, 1.0 - sum(math.exp(_log_pmf(j, N, f)) for j in range(k)))


def uniform_threshold(f, N, alpha):
    """Smallest count k that N uniformly random strings reach with probability at most alpha, when a fraction f of
    all strings lies in L."""
    k = max(1, int(math.floor(N * f)))
    while binom_sf(k, N, f) > alpha:
        k += 1
    return k


def poisson_binomial(ps):
    pmf = np.zeros(len(ps) + 1)
    pmf[0] = 1.0
    for p in ps:
        pmf[1:] = pmf[1:] * (1 - p) + pmf[:-1] * p
        pmf[0] *= (1 - p)
    return pmf


def interval95(ps):
    cdf = np.cumsum(poisson_binomial(ps))
    return int(np.searchsorted(cdf, 0.025)), int(np.searchsorted(cdf, 0.975))


def upper_p(ps, observed):
    """P(X >= observed) for X the number of successes among independent trials with probabilities ps."""
    return float(poisson_binomial(ps)[observed:].sum())


def fidelity(n_qubits, cz, cz_error, readout_error):
    """visibility_check.py, frozen 22 Dec 2026: F = (1 - e_cz)^n_cz (1 - e_ro)^n_qubits."""
    return (1.0 - cz_error) ** cz * (1.0 - readout_error) ** n_qubits


def p_show(p, infeas, shots, F, trials=TRIALS, seed=MC_SEED):
    """Probability that the most frequent of `shots` samples of F p + (1 - F)/2^n is infeasible, ties split at random.
    Same quantity as visibility_check.p_show; the shots are drawn one by one from the cumulative distribution instead
    of a multinomial over all 2^n strings, which is too slow at 22 qubits."""
    N = len(p)
    q = F * np.asarray(p, float) + (1.0 - F) / N
    cdf = np.cumsum(q)
    cdf /= cdf[-1]
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(trials):
        s = np.minimum(np.searchsorted(cdf, rng.random(shots), side="right"), N - 1)
        vals, cnt = np.unique(s, return_counts=True)
        top = vals[cnt == cnt.max()]
        k = top[rng.integers(len(top))] if len(top) > 1 else top[0]
        hits += bool(infeas[k])
    return hits / trials


def predict(pL, L_size, n, F, shots, kstar):
    """The pre-run check for the cost witness: a shot lands in L with q_L = F p(L) + (1 - F) |L| / 2^n."""
    qL = F * pL + (1.0 - F) * L_size / 2 ** n
    return dict(F=F, q_L=qL, expected_witness_shots=shots * qL, p_detect=binom_sf(1, shots, qL),
                p_beats_uniform=binom_sf(kstar, shots, qL))


# ============================================================ instance selection (the design)
def docking_pool(data):
    """Relative node weights of the two executed docking graphs (as scripts/load_law.py)."""
    ext = json.load(open(os.path.join(data, "extracted_hamiltonians.json")))
    wn = []
    for jid in ("d95ti2otcv6s73dj4f7g", "d96imekqp3as739qlehg"):
        m = ext[jid]["monolithic"]
        w = np.array([m["w_relative"][str(i)] for i in range(11)], float)
        wn.extend(list(w / w.max()))
    return np.array(wn)


def select(design, wn, verbose=True):
    """For each size: draw weights from the docking pool with numpy default_rng([seed, n]), one draw of n weights at a
    time; keep the first `per_size` draws whose ground state is infeasible at ratio r (L not empty) and for which
    `shots` uniformly random strings would hit L with probability below `max_uniform_detection`."""
    out = []
    for n in design["sizes"]:
        rng = np.random.default_rng([design["seed"], n])
        kept = 0
        for k in range(design["max_draws"]):
            w = rng.choice(wn, n)
            ne = path(n)
            P = design["r"] * float(np.max(w))
            E, infeas, best, L = problem(w, ne, P)
            if L.size == 0:
                if verbose:
                    print(f"  n={n} draw {k}: penalty sufficient (no witness set), skipped")
                continue
            f = L.size / 2 ** n
            pu = binom_sf(1, design["shots"], f)
            if pu >= design["max_uniform_detection"]:
                if verbose:
                    print(f"  n={n} draw {k}: |L| = {L.size}, uniform detection {pu:.3f}, skipped")
                continue
            if verbose:
                print(f"  n={n} draw {k}: |L| = {L.size}, uniform detection {pu:.3f}, kept")
            out.append(dict(n=n, draw=k, w=w, ne=ne, P=P, E=E, infeas=infeas, best=best, L=L))
            kept += 1
            if kept == design["per_size"]:
                break
        if kept < design["per_size"]:
            sys.exit(f"only {kept} graphs of {n} nodes met the rule in {design['max_draws']} draws")
    return out


def graph_record(s, design):
    n, w, ne, P, E, infeas, best, L = s["n"], s["w"], s["ne"], s["P"], s["E"], s["infeas"], s["best"], s["L"]
    g, b, cf = grid_angles(w, P, ne)
    p = np.abs(statevector(E, n, g, b)) ** 2
    exact = float(p @ E)
    top = int(np.argmax(p))
    gs = int(np.argmin(E))
    bf = int(np.flatnonzero(~infeas)[np.argmin(E[~infeas])])
    pL = float(p[L].sum())
    f = L.size / 2 ** n
    shots = design["shots"]
    kstar = uniform_threshold(f, shots, design["alpha_uniform"])
    cz = 2 * len(ne)
    F = fidelity(n, cz, design["design_cz_error"], design["design_readout_error"])
    pr = predict(pL, int(L.size), n, F, shots, kstar)
    return dict(id=f"path{n}-d{s['draw']}", n=n, draw=s["draw"], family="path", conflicts=[list(e) for e in ne],
                weights=[float(x) for x in w], r=design["r"], P=float(P), gamma=g, beta=b,
                expected_cost_closed_form=cf, expected_cost_exact=exact,
                best_feasible_cost=float(best), best_feasible_string=format(bf, f"0{n}b"),
                ground_state=format(gs, f"0{n}b"), ground_state_cost=float(E[gs]),
                L=[int(x) for x in L], L_size=int(L.size), L_fraction=f,
                L_sha256=hashlib.sha256(",".join(str(int(x)) for x in L).encode()).hexdigest(),
                noiseless_pL=pL, enrichment=pL / f, noiseless_mode=format(top, f"0{n}b"),
                noiseless_mode_class=cls_of(top, ne), noiseless_mode_prob=float(p[top]),
                uniform_expected_witness_shots=shots * f, uniform_p_detect=binom_sf(1, shots, f),
                uniform_kstar=kstar, uniform_p_kstar=binom_sf(kstar, shots, f),
                design_prediction=dict(cz=cz, **pr, p_mode_infeasible=p_show(p, infeas, shots, F)))


def build_plan(data):
    design = dict(sizes=[22, 20, 18, 16, 14], per_size=2, seed=20261223, r=0.5, family="path", shots=4096,
                  max_uniform_detection=0.5, max_draws=400, alpha_uniform=1e-3, design_cz_error=0.0035,
                  design_readout_error=0.0125,
                  pool="relative node weights of the two executed docking graphs (2BM2 job d95ti2otcv6s73dj4f7g, "
                       "1HSG job d96imekqp3as739qlehg), 22 values, drawn with replacement",
                  why_paths="Graphs with two conflicts per node. A path fits the heavy-hex lattice of the Heron "
                            "processors without swap gates at any length; rings of 14, 16, 18 or 22 nodes do not "
                            "(transpiled for ibm_fez and ibm_kingston: 62, 43, 81 and 112 CZ gates against 28, 32, 36 "
                            "and 44 for the conflicts alone), so paths test the witness rather than the routing.",
                  why_selection="Only graphs where 4,096 uniformly random strings would hit L with probability below "
                                "0.5 are kept, so that a hit by the hardware samples is evidence the QAOA samples add "
                                "something random guessing would not; the rule uses only the problem (|L| / 2^n), never "
                                "the QAOA output.")
    wn = docking_pool(data)
    graphs = [graph_record(s, design) for s in select(design, wn)]
    return design, graphs


# ============================================================ plan, hash, jobs
RULE = dict(
    unit="one job: one graph on one device, 4,096 shots, SamplerV2 defaults (no dynamical decoupling, no twirling), "
         "circuit transpiled at submission with optimization level 3 and seed_transpiler 2026",
    witness="a shot is a witness when its string is in the graph's L (cost below the best feasible cost C*; L is listed "
            "in the plan)",
    primary_A="detection: at least one of the run's shots is a witness",
    primary_B="beats uniform: the run's number of witness shots K is at least k*, the smallest count that 4,096 "
              "uniformly random strings reach with probability at most 0.001 (uniform_kstar in the plan)",
    test_1="Against uniform sampling, detection: the number of runs with A is compared with the number expected if "
           "every shot were a uniformly random string (per-run probability uniform_p_detect); one-sided p-value from "
           "the Poisson-binomial distribution; the hardware beats uniform sampling at p <= 0.001.",
    test_2="Against uniform sampling, per run: under uniform sampling each run meets B with probability at most 0.001, "
           "so the number of runs with B is compared with a binomial(runs, 0.001); one-sided p-value; reported with "
           "the count of runs meeting B.",
    calibration="Secondary: the pre-run check's per-run probabilities of A and B, written to "
                "witness_test_predictions.json from the calibration in force before submission and pushed before any "
                "job runs, give a predicted Poisson-binomial distribution for each count; the prediction agrees when "
                "the observed count lies in its central 95% interval. Also reported: K against the predicted "
                "4,096 q_L per run.",
    mode="Secondary: the class of each run's most frequent string (infeasible, clique, empty or tie) against the "
         "check's probability that it is infeasible; descriptive only.",
    order_and_quota="Jobs run in plan order (largest graphs first; for each graph the first device, then the second). "
                    "If IBM reports less QPU time left than 5 s per remaining job, only the leading jobs that fit are "
                    "submitted, and the rest after the quota renews, with no change to graphs, angles, witness sets, "
                    "rules or the predictions file written before the first job. Every analysis counts complete runs "
                    "only and states how many of the 20 ran.",
    exclusions="A job that IBM reports as failed or cancelled is resubmitted once, in its place in the order; no "
               "finished run is ever dropped or repeated.",
)


def plan_hash(plan):
    return hashlib.sha256(json.dumps(dict(design=plan["design"], graphs=plan["graphs"], rule=plan["rule"]),
                                     sort_keys=True).encode()).hexdigest()


def load_plan():
    plan = json.load(open(PLAN))
    if plan_hash(plan) != plan["sha256_of_plan"]:
        sys.exit(f"{PLAN} differs from the version that was hashed; stopping")
    return plan


def device_map(plan):
    m = {}
    for a in plan.get("amendments", []):
        if a.get("kind") == "device_substitution":
            old, new = a["replace"], a["with"]
            m = {k: (new if v == old else v) for k, v in m.items()}
            if old not in m:
                m[old] = new
    return m


def job_list(plan):
    dm = device_map(plan)
    devs = [dm.get(b, b) for b in plan["hardware"]["backends"]]
    if len(set(devs)) < len(devs):
        sys.exit(f"the amendments send two planned devices to one machine ({devs}); stopping")
    return [dict(key=f'{g["id"]}@{d}', graph=g["id"], device=d) for g in plan["graphs"] for d in devs]


def graphs_by_id(plan):
    out = {}
    for g in plan["graphs"]:
        g = dict(g)
        g["ne"] = [tuple(e) for e in g["conflicts"]]
        g["Lset"] = set(g["L"])
        out[g["id"]] = g
    return out


# ============================================================ devices and calibration
def describe(be):
    try:
        st = be.status()
        ok, queued, msg = bool(st.operational), int(st.pending_jobs), str(st.status_msg)
    except Exception as err:
        ok, queued, msg = False, None, f"status unavailable ({type(err).__name__})"
    cfg = be.configuration()
    pt = getattr(cfg, "processor_type", None) or {}
    if not isinstance(pt, dict):
        pt = {k: getattr(pt, k, None) for k in ("family", "revision")}
    fam, rev = pt.get("family"), pt.get("revision")
    ops = set(getattr(cfg, "basis_gates", None) or be.target.operation_names)
    return dict(name=be.name, num_qubits=int(be.num_qubits), family=str(fam) if fam else None,
                revision=str(rev) if rev is not None else None, cz="cz" in ops, operational=ok, status=msg,
                pending_jobs=queued)


def service_for(instance=None):
    """IBM's default choice of instance when none is named (as in version 1), else the named instance."""
    from qiskit_ibm_runtime import QiskitRuntimeService
    return QiskitRuntimeService(instance=instance) if instance else QiskitRuntimeService()


def software_versions():
    """Versions of the packages that build, send and score the circuits (None where a package is not importable)."""
    out = {"python": platform.python_version()}
    for mod in ("numpy", "qiskit", "qiskit_ibm_runtime"):
        try:
            out[mod] = str(importlib.import_module(mod).__version__)
        except Exception:
            out[mod] = None
    return out


def inst_name(inst):
    """An instance's name from service.instances(): a dict in current qiskit-ibm-runtime, a plain string in old ones."""
    if isinstance(inst, dict):
        return inst.get("name")
    return str(inst) if inst else None


def quota(service):
    """(seconds left, text) as IBM reports them for this instance; (None, reason) if not reported."""
    try:
        u = service.usage()
    except Exception as err:
        return None, f"not reported ({type(err).__name__})"
    used = u.get("usage_consumed_seconds")
    lim = u.get("usage_limit_seconds") or u.get("usage_allocation_seconds")
    left = u.get("usage_remaining_seconds")
    if left is None and lim is not None and used is not None:
        left = lim - used
    if lim is not None:
        txt = f'{"?" if used is None else used} s used of {lim} s, {left} s left'
    else:
        txt = f'{"?" if used is None else used} s used; IBM reports no limit in seconds for this instance'
        ru = [(k, u[k]) for k in ("usage_consumed_ru", "usage_limit_ru", "usage_allocation_ru", "usage_remaining_ru")
              if u.get(k) is not None]
        if ru:
            txt += " (" + ", ".join(f'{k.replace("usage_", "").replace("_ru", "")} {v} RU' for k, v in ru) + ")"
    if u.get("usage_limit_reached"):
        txt += " (IBM says the limit is reached)"
        left = 0
    return (None if left is None else float(left)), txt


def list_instances(factory=None):
    """The account's IBM instances with their plan and the QPU time IBM reports for each (no CRN printed)."""
    factory = factory or service_for
    try:
        insts = factory(None).instances()
    except Exception as err:
        sys.exit(f"could not list the instances of this account ({type(err).__name__})")
    sw = software_versions()
    print("packages: " + ", ".join(f"{k} {v}" for k, v in sw.items()))
    print("IBM instances on this account:")
    print(f'  {"name":30s} {"plan":16s} QPU time as IBM reports it')
    for inst in insts:
        name = inst_name(inst)
        plan_name = (inst.get("plan") if isinstance(inst, dict) else None) or "?"
        if not name:
            continue
        try:
            _, txt = quota(factory(name))
        except Exception as err:
            txt = f"not reported ({type(err).__name__})"
        print(f"  {name:30s} {str(plan_name):16s} {txt}")
    print("Pass the name in the first column with --instance NAME.")


def check_devices(plan, service=None, ask=input, instance=None):
    if service is None:
        service = service_for(instance)
    print(f"instance: {instance or 'IBM default choice'}")
    dm = device_map(plan)
    needed = list(dict.fromkeys(dm.get(b, b) for b in plan["hardware"]["backends"]))
    visible = {}
    for be in service.backends():
        try:
            if getattr(be.configuration(), "simulator", False):
                continue
            d = describe(be)
        except Exception as err:
            d = dict(name=be.name, num_qubits=0, family=None, revision=None, cz=False, operational=False,
                     status=f"could not read ({type(err).__name__})", pending_jobs=None)
        visible[d["name"]] = d
    print("devices this account can use (simulators left out):")
    print(f'  {"name":16s} {"qubits":>6s}  {"processor":10s} {"CZ":3s}  {"status":22s} {"queued":>6s}')
    for name in sorted(visible):
        d = visible[name]
        proc = f'{d["family"] or "?"} r{d["revision"] or "?"}'
        print(f'  {name:16s} {d["num_qubits"]:6d}  {proc:10s} {"yes" if d["cz"] else "no":3s}  {d["status"][:22]:22s} '
              f'{"?" if d["pending_jobs"] is None else d["pending_jobs"]:>6}{"   <- in the plan" if name in needed else ""}')
    left, txt = quota(service)
    print(f"QPU time this period, as IBM reports it: {txt}")
    jobs_done = len(json.load(open(JOBS))["jobs"]) if os.path.exists(JOBS) else 0
    remaining = len(job_list(plan)) - jobs_done
    if left is not None:
        print(f"jobs left to submit: {remaining}; they need about {remaining * SEC_PER_JOB} s at {SEC_PER_JOB} s each; "
              f"{int(left // SEC_PER_JOB)} fit now")
    else:
        print(f"jobs left to submit: {remaining}; they need about {remaining * SEC_PER_JOB} s at {SEC_PER_JOB} s each "
              f"(the December jobs took 4 s each)")
    for b in needed:
        if b in visible and not visible[b]["operational"]:
            print(f'note: {b} is available to this account but not operational now ({visible[b]["status"]}); its jobs '
                  f'wait in its queue until it is back')
    missing = [b for b in needed if b not in visible]
    if not missing:
        print("every device the plan needs is available: " + ", ".join(needed))
        return 0
    if jobs_done:
        print(f'{", ".join(missing)} not available, but jobs were already submitted, so the plan can no longer be '
              f'amended; send this output to Claude')
        return 2
    max_n = max(g["n"] for g in plan["graphs"])
    refs = [visible[b] for b in needed if b in visible]
    known = [r for r in refs if r["family"]]

    def tier(d):
        if not known:
            return 1
        if any(d["family"] == r["family"] and d["revision"] == r["revision"] for r in known):
            return 0
        return 1 if any(d["family"] == r["family"] for r in known) else 2

    taken, proposals = set(needed), []
    for b in missing:
        cands = [d for d in visible.values() if d["name"] not in taken and d["cz"] and d["operational"]
                 and d["num_qubits"] >= max_n and tier(d) <= 1]
        cands.sort(key=lambda d: (tier(d), 10 ** 9 if d["pending_jobs"] is None else d["pending_jobs"], d["name"]))
        print(f"\n{b} is not available to this account.")
        if not cands:
            print("No device meets the substitution rule, so nothing was changed: send this output to Claude.")
            return 2
        pick = cands[0]
        taken.add(pick["name"])
        proposals.append((b, pick, cands))
        print(f'Rule: {SUB_RULE}\nProposed substitute: {pick["name"]} ({pick["family"]} r{pick["revision"]}, '
              f'{pick["num_qubits"]} qubits, {pick["pending_jobs"]} jobs queued)')
    if ask("\nType AMEND to record this in the plan before any job runs (anything else stops): ").strip() != "AMEND":
        print("stopped; the plan is unchanged and nothing was submitted")
        return 2
    t = now_utc()
    for b, pick, cands in proposals:
        plan.setdefault("amendments", []).append({
            "utc": t, "kind": "device_substitution", "replace": b, "with": pick["name"],
            "reason": f"{b} was not among the devices available to this account at {t}; no job of this plan had been "
                      f"submitted",
            "rule": SUB_RULE, "substitute": pick, "candidates_in_rule_order": cands, "devices_available": sorted(visible),
            "jobs_submitted_before": 0, "plan_sha256_unchanged": plan["sha256_of_plan"]})
    txt = json.dumps(plan, indent=1)
    if plan_hash(json.loads(txt)) != plan["sha256_of_plan"]:
        sys.exit("internal error: the amendment would change the hashed plan; nothing written")
    with open(PLAN, "w", newline="\n") as fh:
        fh.write(txt)
    for b, pick, _ in proposals:
        print(f'amended {PLAN}: {b} -> {pick["name"]} ({t}); plan hash unchanged ({plan["sha256_of_plan"][:16]})')
    return 0


def medians(be):
    """Device medians of the calibration in force (as scripts/snapshot_medians.py): CZ error over all CZ gates,
    readout error over all qubits."""
    p = be.properties()
    cz = []
    for gate in p.gates:
        if gate.gate == "cz":
            v = [x.value for x in gate.parameters if getattr(x, "name", "") == "gate_error"]
            cz.append(v[0] if v else gate.parameters[0].value)
    ro = []
    for i in range(be.num_qubits):
        try:
            ro.append(p.qubit_property(i, "readout_error")[0])
        except Exception:
            pass
    return dict(properties_last_update=str(p.last_update_date), median_cz_error=float(np.median(cz)),
                median_readout_error=float(np.median(ro)), n_cz_gates=len(cz), n_qubits=len(ro))


def transpiled(g, be):
    from qiskit import transpile
    qc = qaoa_circuit(g["n"], g["weights"], g["P"], g["ne"], g["gamma"], g["beta"])
    isa = transpile(qc, backend=be, optimization_level=3, seed_transpiler=SEED_TRANSPILER)
    ops = {k: int(v) for k, v in isa.count_ops().items()}
    lay = isa.layout.final_index_layout() if isa.layout else None
    return isa, dict(depth=int(isa.depth()), ops=ops, cz=int(ops.get("cz", 0)), final_index_layout=lay)


# ============================================================ modes
def design_check(plan, data):
    wn = docking_pool(data)
    sel = select(plan["design"], wn, verbose=False)
    ids = [f"path{s['n']}-d{s['draw']}" for s in sel]
    planned = [g["id"] for g in plan["graphs"]]
    ok = ids == planned
    for s, g in zip(sel, plan["graphs"]):
        same_w = np.allclose(s["w"], g["weights"], rtol=0, atol=0)
        same_L = [int(x) for x in s["L"]] == g["L"]
        ok = ok and same_w and same_L
        print(f'{g["id"]:12s} weights {"same" if same_w else "DIFFER"}, witness set {"same" if same_L else "DIFFERS"}')
    print("the selection rule reproduces the plan's graphs" if ok else
          "the selection does NOT reproduce the plan here (numpy's generator may differ); the plan's stored graphs "
          "still define the test")
    return 0 if ok else 1


def verify_graph(g):
    """Recompute everything the plan states about one graph from its weights, conflicts and penalty."""
    E, infeas, best, L = problem(g["weights"], g["ne"], g["P"])
    bad = []
    if [int(x) for x in L] != g["L"]:
        bad.append("witness set")
    if abs(best - g["best_feasible_cost"]) > 1e-9 * max(1.0, abs(best)):
        bad.append("best feasible cost")
    gg, bb, _ = grid_angles(g["weights"], g["P"], g["ne"])
    same = abs(gg - g["gamma"]) < 1e-9 and abs(bb - g["beta"]) < 1e-9
    mirror = abs(gg + g["gamma"]) < 1e-9 and abs(bb + g["beta"]) < 1e-9
    if not (same or mirror):
        bad.append(f"angles ({gg:.6f}, {bb:.6f})")
    p = np.abs(statevector(E, g["n"], g["gamma"], g["beta"])) ** 2
    pL = float(p[L].sum())
    if abs(pL - g["noiseless_pL"]) > 1e-9:
        bad.append(f"p(L) {pL:.9f}")
    top = int(np.argmax(p))
    if format(top, f'0{g["n"]}b') != g["noiseless_mode"]:
        bad.append("noiseless mode")
    return bad, p, infeas, ("same" if same else "mirror pair")


def dry_run(plan, service=None):
    gs = graphs_by_id(plan)
    jobs = job_list(plan)
    print(f'{len(gs)} graphs, {len(jobs)} jobs planned')
    for old, new in device_map(plan).items():
        print(f"device substitution recorded in the plan: {old} -> {new}")
    cache, nbad = {}, 0
    for gid, g in gs.items():
        bad, p, infeas, angle = verify_graph(g)
        cache[gid] = (p, infeas)
        nbad += bool(bad)
        print(f'{gid:12s} n={g["n"]:2d}  |L| {g["L_size"]:4d}  p(L) {g["noiseless_pL"]:.4f}  uniform detection '
              f'{g["uniform_p_detect"]:.3f}  k* {g["uniform_kstar"]}  '
              f'{"reproduced (angles: " + angle + ")" if not bad else "DOES NOT REPRODUCE: " + ", ".join(bad)}')
    if nbad:
        sys.exit(f"{nbad} graph(s) did not reproduce the plan; nothing transpiled, nothing written, nothing submitted")
    if service is None:
        from qiskit_ibm_runtime import QiskitRuntimeService
        service = QiskitRuntimeService()
    backends, meds, preds = {}, {}, []
    shots = plan["design"]["shots"]
    for j in jobs:
        g = gs[j["graph"]]
        be = backends.setdefault(j["device"], service.backend(j["device"]))
        if j["device"] not in meds:
            meds[j["device"]] = medians(be)
        m = meds[j["device"]]
        isa, st = transpiled(g, be)
        F = fidelity(g["n"], st["cz"], m["median_cz_error"], m["median_readout_error"])
        pr = predict(g["noiseless_pL"], g["L_size"], g["n"], F, shots, g["uniform_kstar"])
        p, infeas = cache[j["graph"]]
        pm = p_show(p, infeas, shots, F)
        preds.append(dict(key=j["key"], graph=j["graph"], device=j["device"], n=g["n"], **st, **m, **pr,
                          p_mode_infeasible=pm, uniform_p_detect=g["uniform_p_detect"], uniform_kstar=g["uniform_kstar"]))
        print(f'{j["key"]:26s} cz {st["cz"]:3d} (conflicts need {2 * len(g["ne"])})  F {F:.3f}  expected witness '
              f'shots {pr["expected_witness_shots"]:7.1f}  P(detect) {pr["p_detect"]:.4f}  P(K >= k*) '
              f'{pr["p_beats_uniform"]:.4f}  P(mode infeasible) {pm:.2f}')
    pa = [x["p_detect"] for x in preds]
    pb = [x["p_beats_uniform"] for x in preds]
    pu = [x["uniform_p_detect"] for x in preds]
    summary = dict(predicted_runs_detecting=float(sum(pa)), interval95_detecting=interval95(pa),
                   predicted_runs_beating_uniform=float(sum(pb)), interval95_beating_uniform=interval95(pb),
                   uniform_sampling_expected_detecting=float(sum(pu)), uniform_sampling_interval95=interval95(pu))
    print(f'\npredicted, of {len(preds)} runs: detecting {summary["predicted_runs_detecting"]:.1f} '
          f'(95% {summary["interval95_detecting"]}), beating uniform {summary["predicted_runs_beating_uniform"]:.1f} '
          f'(95% {summary["interval95_beating_uniform"]}); uniformly random strings would detect '
          f'{summary["uniform_sampling_expected_detecting"]:.1f} (95% {summary["uniform_sampling_interval95"]})')
    left, txt = quota(service)
    print(f"QPU time this period, as IBM reports it: {txt}")
    with open(PRED, "w", newline="\n") as fh:
        json.dump(dict(plan_sha256=plan["sha256_of_plan"], device_map=device_map(plan), written_utc=now_utc(),
                       note="Pre-run check predictions from the calibration named per entry, written and pushed before "
                            "any job of this plan was submitted. F = (1 - e_cz)^cz (1 - e_ro)^n with the device "
                            "medians and the transpiled CZ count.",
                       qpu_time=txt, summary=summary, predictions=preds), fh, indent=1)
    print(f"wrote {PRED}\ndry run complete: nothing submitted")


def submit(plan, service=None, sampler_cls=None, max_jobs=None, instance=None):
    gs = graphs_by_id(plan)
    dm = device_map(plan)
    rec = json.load(open(JOBS)) if os.path.exists(JOBS) else dict(plan_sha256=plan["sha256_of_plan"], device_map=dm,
                                                                  jobs=[])
    if rec.get("plan_sha256") != plan["sha256_of_plan"]:
        sys.exit(f"{JOBS} belongs to a different plan; stopping")
    if rec.get("device_map", {}) != dm:
        if rec["jobs"]:
            sys.exit(f"the plan's devices changed after jobs were submitted ({rec.get('device_map', {})} -> {dm}); "
                     f"stopping")
        rec["device_map"] = dm
    if not os.path.exists(PRED) or json.load(open(PRED)).get("plan_sha256") != plan["sha256_of_plan"]:
        sys.exit(f"{PRED} is missing or belongs to another plan: run --dry-run (and push its file) first")
    if service is None:
        service = service_for(instance)
    if sampler_cls is None:
        from qiskit_ibm_runtime import SamplerV2 as sampler_cls
    have = {j["key"] for j in rec["jobs"] if not j.get("superseded")}
    tries = {}
    for j in rec["jobs"]:
        if j.get("superseded"):
            tries[j["key"]] = tries.get(j["key"], 0) + 1
    gave_up = [k for k, v in tries.items() if v >= 2 and k not in have]
    if gave_up:
        print(f'not resubmitted (failed twice, as the plan allows one resubmission): {", ".join(gave_up)}')
    todo = [j for j in job_list(plan) if j["key"] not in have and tries.get(j["key"], 0) < 2]
    if not todo:
        print(f'every job of the plan is already submitted ({len(rec["jobs"])} recorded in {JOBS})')
        return
    left, txt = quota(service)
    print(f"instance: {instance or 'IBM default choice'}")
    print(f"QPU time this period, as IBM reports it: {txt}")
    every = max_jobs is not None and str(max_jobs).strip().lower() == "all"
    if left is None and max_jobs is None:
        sys.exit("IBM did not report the QPU time left, so nothing was submitted. Check it on your IBM Quantum "
                 "dashboard and rerun with --max-jobs N, where N is the seconds left divided by 5.")
    fit = len(todo) if left is None else int(left // SEC_PER_JOB)
    if max_jobs is not None and not every:
        fit = min(fit, int(max_jobs))
    fit = min(fit, len(todo))
    if fit <= 0:
        sys.exit("no QPU time left for even one job; nothing submitted. Rerun --submit once the quota renews.")
    if fit < len(todo):
        print(f"only {fit} of the {len(todo)} remaining jobs fit now; submitting those, in plan order. Rerun --submit "
              f"after the quota renews for the rest.")
    shots = plan["design"]["shots"]
    backends, meds = {}, {}
    sw = software_versions()
    for j in todo[:fit]:
        g = gs[j["graph"]]
        be = backends.setdefault(j["device"], service.backend(j["device"]))
        if j["device"] not in meds:
            meds[j["device"]] = medians(be)
        isa, st = transpiled(g, be)
        job = sampler_cls(mode=be).run([isa], shots=shots)
        rec["jobs"].append(dict(key=j["key"], graph=j["graph"], device=j["device"], n=g["n"], job_id=job.job_id(),
                                instance=instance or "default", submitted_utc=now_utc(), software=sw, **st,
                                **meds[j["device"]]))
        with open(JOBS, "w", newline="\n") as fh:
            json.dump(rec, fh, indent=1)
        print(f'submitted {j["key"]}: {job.job_id()}  depth {st["depth"]}  cz {st["cz"]}')
    print(f'{len(rec["jobs"])} jobs recorded in {JOBS}')


def counts_of(job):
    data = job.result()[0].data
    for name in dir(data):
        if not name.startswith("_") and hasattr(getattr(data, name), "get_counts"):
            return getattr(data, name).get_counts()
    raise RuntimeError("no counts register")


def job_meta(job):
    """Quantum seconds and running time as IBM reports them (None where not reported)."""
    qs, running = None, None
    try:
        m = job.metrics()
        qs = (m.get("usage") or {}).get("quantum_seconds")
        running = (m.get("timestamps") or {}).get("running")
    except Exception:
        pass
    if qs is None:
        try:
            qs = job.usage()
        except Exception:
            pass
    return qs, running


def score(g, counts, shots):
    n = g["n"]
    K = sum(v for k, v in counts.items() if int(k.replace(" ", ""), 2) in g["Lset"])
    total = sum(counts.values())
    top = max(counts.values())
    tops = [int(k.replace(" ", ""), 2) for k, v in counts.items() if v == top]
    classes = {cls_of(x, g["ne"]) for x in tops}
    mode_cls = classes.pop() if len(classes) == 1 else "tie"
    f = g["L_size"] / 2 ** n
    return dict(shots=total, witness_shots=K, detected=K > 0, beats_uniform=K >= g["uniform_kstar"],
                uniform_p_value_of_K=binom_sf(K, total, f), mode_count=top, mode_strings=len(tops),
                mode_class=mode_cls, mode=format(tops[0], f"0{n}b") if len(tops) == 1 else None)


def pull(plan, service=None, service_factory=None):
    gs = graphs_by_id(plan)
    rec = json.load(open(JOBS))
    if rec.get("plan_sha256") != plan["sha256_of_plan"]:
        sys.exit(f"{JOBS} belongs to a different plan; stopping")
    pred = {p["key"]: p for p in json.load(open(PRED))["predictions"]}
    factory = service_factory or service_for
    services = {}

    def svc(name):
        key = name or "default"
        if key not in services:
            services[key] = service if (key == "default" and service is not None) else \
                factory(None if key == "default" else key)
        return services[key]

    def fetch(j):
        """The job from the instance that ran it; a job recorded without one (version 1) is looked up with IBM's
        default choice first, then in every instance of the account."""
        name = j.get("instance")
        if name and name != "default":
            return svc(name).job(j["job_id"])
        try:
            return svc(None).job(j["job_id"])
        except Exception:
            for inst in svc(None).instances():
                nm = inst_name(inst)
                if not nm:
                    continue
                try:
                    return svc(nm).job(j["job_id"])
                except Exception:
                    continue
            raise

    shots = plan["design"]["shots"]
    rows, pending, failed = [], [], []
    for j in rec["jobs"]:
        if j.get("superseded"):
            continue
        job = fetch(j)
        status = str(job.status()).upper()
        if "DONE" not in status:
            if "ERROR" in status or "CANCEL" in status or "FAIL" in status:
                failed.append(j["key"])
                j["superseded"] = dict(utc=now_utc(), status=status)
            else:
                pending.append(j["key"])
            print(f'{j["key"]:26s} {status}')
            continue
        g = gs[j["graph"]]
        counts = counts_of(job)
        qs, running = job_meta(job)
        s = score(g, counts, shots)
        p = pred.get(j["key"], {})
        rows.append(dict(key=j["key"], graph=j["graph"], device=j["device"], n=g["n"], job_id=j["job_id"],
                         instance=j.get("instance", "default"),
                         running_utc=running, quantum_seconds=qs, cz=j["cz"], L_size=g["L_size"],
                         uniform_p_detect=g["uniform_p_detect"], uniform_kstar=g["uniform_kstar"],
                         predicted_F=p.get("F"), predicted_witness_shots=p.get("expected_witness_shots"),
                         predicted_p_detect=p.get("p_detect"), predicted_p_beats_uniform=p.get("p_beats_uniform"),
                         predicted_p_mode_infeasible=p.get("p_mode_infeasible"),
                         execution_median_cz_error=j.get("median_cz_error"),
                         execution_median_readout_error=j.get("median_readout_error"),
                         execution_calibration=j.get("properties_last_update"), **s, counts=counts))
    if failed:
        with open(JOBS, "w", newline="\n") as fh:
            json.dump(rec, fh, indent=1)
        print(f'{len(failed)} job(s) failed or were cancelled and are marked superseded in {JOBS}; rerun --submit to '
              f'resubmit each once (the plan allows one resubmission)')
    order = {jj["key"]: i for i, jj in enumerate(job_list(plan))}
    rows.sort(key=lambda r: order.get(r["key"], 10 ** 6))
    print(f'\n{"run":26s} {"|L|":>5s} {"k*":>3s} {"K":>5s} {"expected":>8s} {"uniform p":>10s}  A  B  mode')
    for r in rows:
        print(f'{r["key"]:26s} {r["L_size"]:5d} {r["uniform_kstar"]:3d} {r["witness_shots"]:5d} '
              f'{(r["predicted_witness_shots"] or float("nan")):8.1f} {r["uniform_p_value_of_K"]:10.2e}  '
              f'{"y" if r["detected"] else "n"}  {"y" if r["beats_uniform"] else "n"}  {r["mode_class"]}')
    runs = len(rows)
    out = dict(plan_sha256=plan["sha256_of_plan"], device_map=device_map(plan), pulled_utc=now_utc(),
               runs_complete=runs, runs_planned=len(job_list(plan)), pending=pending, failed=failed)
    if runs:
        A = sum(r["detected"] for r in rows)
        B = sum(r["beats_uniform"] for r in rows)
        pa = [r["predicted_p_detect"] for r in rows if r["predicted_p_detect"] is not None]
        pb = [r["predicted_p_beats_uniform"] for r in rows if r["predicted_p_beats_uniform"] is not None]
        pu = [r["uniform_p_detect"] for r in rows]
        p1 = upper_p(pu, A)
        p2 = upper_p([plan["design"]["alpha_uniform"]] * runs, B)
        ratio = [r["witness_shots"] / r["predicted_witness_shots"] for r in rows if r["predicted_witness_shots"]]
        mode_inf = sum(r["mode_class"] == "infeasible" for r in rows)
        pm = [r["predicted_p_mode_infeasible"] for r in rows if r["predicted_p_mode_infeasible"] is not None]
        res = dict(
            runs_detecting=A, runs_beating_uniform=B,
            test_1_uniform_expected_detecting=float(sum(pu)), test_1_p_value=p1, test_1_passed=p1 <= 1e-3,
            test_2_p_value=p2, test_2_passed=p2 <= 1e-3,
            calibration_detecting_interval95=interval95(pa) if len(pa) == runs else None,
            calibration_detecting_agrees=(interval95(pa)[0] <= A <= interval95(pa)[1]) if len(pa) == runs else None,
            calibration_beating_interval95=interval95(pb) if len(pb) == runs else None,
            calibration_beating_agrees=(interval95(pb)[0] <= B <= interval95(pb)[1]) if len(pb) == runs else None,
            median_K_over_predicted=float(np.median(ratio)) if ratio else None,
            runs_mode_infeasible=mode_inf, predicted_runs_mode_infeasible=float(sum(pm)) if pm else None,
            by_device={d: dict(runs=sum(r["device"] == d for r in rows),
                               detecting=sum(r["detected"] for r in rows if r["device"] == d),
                               beating_uniform=sum(r["beats_uniform"] for r in rows if r["device"] == d))
                       for d in sorted({r["device"] for r in rows})})
        out.update(res)
        print(f'\n{runs} of {out["runs_planned"]} runs complete ({len(pending)} pending, {len(failed)} failed)')
        print(f'A, detection: {A} of {runs} runs; uniformly random strings would detect {sum(pu):.1f} on average; '
              f'test 1 p = {p1:.2e} ({"passed" if p1 <= 1e-3 else "not passed"})')
        print(f'B, beats uniform (K >= k*): {B} of {runs} runs; test 2 p = {p2:.2e} '
              f'({"passed" if p2 <= 1e-3 else "not passed"})')
        if res["calibration_detecting_interval95"] is not None:
            print(f'pre-run check: detection predicted in 95% interval {res["calibration_detecting_interval95"]} '
                  f'({"agrees" if res["calibration_detecting_agrees"] else "does not agree"}); beating uniform '
                  f'{res["calibration_beating_interval95"]} '
                  f'({"agrees" if res["calibration_beating_agrees"] else "does not agree"}); median K / predicted '
                  f'{res["median_K_over_predicted"]:.2f}')
        print(f'mode (secondary): infeasible in {mode_inf} of {runs} runs; the check expected '
              f'{res["predicted_runs_mode_infeasible"] if res["predicted_runs_mode_infeasible"] is None else round(res["predicted_runs_mode_infeasible"], 1)}')
    with open(OUT, "w", newline="\n") as fh:
        json.dump(dict(out, runs=rows), fh, indent=1)
    keys = [k for k in (rows[0].keys() if rows else []) if k != "counts"]
    with open(OUT_CSV, "w", newline="") as fh:
        cw = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        cw.writeheader()
        for r in rows:
            cw.writerow(r)
    print(f"wrote {OUT} and {OUT_CSV}")


if __name__ == "__main__":
    if "--build-plan" in sys.argv:          # used once, to write the plan; refuses to overwrite it
        if os.path.exists(PLAN):
            sys.exit(f"{PLAN} exists; not overwritten")
        data = sys.argv[sys.argv.index("--build-plan") + 1]
        design, graphs = build_plan(data)
        plan = dict(created_utc=now_utc(),
                    purpose="Second hardware test, part A: does the cost witness detect a too-small penalty on IBM "
                            "Heron hardware at 14 to 22 qubits, where uniformly random strings would usually miss?",
                    hardware=dict(backends=["ibm_fez", "ibm_kingston"], runs_per_device=1,
                                  total_jobs=len(graphs) * 2, seconds_budgeted_per_job=SEC_PER_JOB),
                    design=design, rule=RULE, graphs=graphs)
        plan["sha256_of_plan"] = plan_hash(plan)
        with open(PLAN, "w", newline="\n") as fh:
            json.dump(plan, fh, indent=1)
        print(f"wrote {PLAN}: {len(graphs)} graphs, sha256 {plan['sha256_of_plan']}")
        sys.exit(0)
    def arg_value(flag):
        if flag in sys.argv and sys.argv.index(flag) + 1 < len(sys.argv):
            return sys.argv[sys.argv.index(flag) + 1]
        return None

    if "--instances" in sys.argv:
        list_instances()
        sys.exit(0)
    INSTANCE = arg_value("--instance")
    plan = load_plan()
    if "--design" in sys.argv:
        sys.exit(design_check(plan, os.path.dirname(os.path.abspath(PLAN))))
    elif "--devices" in sys.argv:
        sys.exit(check_devices(plan, instance=INSTANCE))
    elif "--dry-run" in sys.argv:
        dry_run(plan)
    elif "--submit" in sys.argv:
        submit(plan, max_jobs=arg_value("--max-jobs"), instance=INSTANCE)
    elif "--pull" in sys.argv:
        pull(plan)
    else:
        print(__doc__)
