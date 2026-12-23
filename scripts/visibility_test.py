"""
visibility_test.py  --  out-of-sample hardware test of the depth-one visibility law (22 Dec 2026)

Every prediction in visibility_test_plan.json was written, and hashed, before any of these circuits ran. The hash
covers the graphs, angles and predictions; this script stops if the file no longer matches it.

Run from the data folder inside qpyenv:
  python ..\\scripts\\visibility_test.py --dry-run [--noise]
        rebuilds every circuit with qiskit, checks that every noiseless prediction and every grid-rule angle
        reproduces, transpiles each circuit for its device(s) and prints its size; --noise adds a prediction from an
        Aer noise model built from today's calibration (writes visibility_test_noise_predictions.json).
        Submits nothing.
  python ..\\scripts\\visibility_test.py --submit
        submits every job not yet submitted (safe to rerun after an interruption); rewrites
        visibility_test_jobs.json after every job.
  python ..\\scripts\\visibility_test.py --pull
        retrieves finished jobs, writes analysis_visibility_test.json and prints the scoreboard.

Bit convention as everywhere in this repository: node k <-> qubit k <-> classical bit k; strings are printed with
node n-1 leftmost (get_counts order).
"""
import json, sys, hashlib, datetime, os
import numpy as np
from qiskit import transpile
from qiskit.quantum_info import Statevector
from corrected_penalty_arm import load, energies, qaoa_circuit, SHOTS, SEED_TRANSPILER

PLAN = "visibility_test_plan.json"
JOBS = "visibility_test_jobs.json"
NOISE = "visibility_test_noise_predictions.json"
OUT = "analysis_visibility_test.json"
GRID = 32
TARGET_JOB = {"2BM2": "d95ti2otcv6s73dj4f7g", "1HSG": "d96imekqp3as739qlehg"}


def plan_hash(plan):
    return hashlib.sha256(json.dumps(dict(new_graphs=plan["new_graphs"], swap_device=plan["swap_device"]),
                                     sort_keys=True).encode()).hexdigest()


def load_plan():
    plan = json.load(open(PLAN))
    if plan_hash(plan) != plan["sha256_of_predictions"]:
        sys.exit(f"{PLAN} differs from the version whose predictions were hashed; stopping")
    return plan


def masks(n, ne):
    idx = np.arange(2 ** n)
    xs = (idx[:, None] >> np.arange(n)) & 1
    infeas = np.zeros(2 ** n, bool)
    for i, j in ne:
        infeas |= (xs[:, i] & xs[:, j]).astype(bool)
    empty = xs.sum(1) == 0
    return infeas, empty


def judge(pr, infeas, empty, ratio):
    """The plan's rule: shows if the most probable infeasible string has at least `ratio` times the probability of
    the most probable feasible string or the empty string; hides if the reverse; close otherwise."""
    clique = ~infeas & ~empty
    p_inf = float(pr[infeas].max()) if infeas.any() else 0.0
    p_feas = max(float(pr[clique].max()), float(pr[empty].sum()))
    top = int(np.argmax(pr))
    cls = "infeasible" if infeas[top] else ("empty" if empty[top] else "clique")
    if p_inf >= ratio * p_feas:
        verdict = "shows"
    elif p_feas >= ratio * p_inf:
        verdict = "hides"
    else:
        verdict = "close"
    return dict(mode=top, mode_cls=cls, p_mode=float(pr[top]), p_top_infeasible=p_inf,
                p_top_feasible_or_empty=p_feas, verdict=verdict)


def mode_outcome(prediction, mode_cls):
    """Primary outcome (plan, rule.analysis): the class of the most frequent string. A 'shows' prediction passes if
    that string is infeasible; a 'hides' prediction passes if it is a feasible clique or the empty string."""
    if prediction == "shows":
        return mode_cls == "infeasible"
    if prediction == "hides":
        return mode_cls in ("clique", "empty")
    return None


def probs(counts, n):
    pr = np.zeros(2 ** n)
    tot = sum(counts.values())
    for k, v in counts.items():
        pr[int(k.replace(" ", ""), 2)] += v / tot
    return pr


def circuits(plan):
    """One entry per logical circuit: the circuit, its masks, its prediction and where it runs."""
    out = []
    hw = plan["hardware"]
    for g in plan["new_graphs"]:
        w = np.array(g["weights"], float)
        ne = [tuple(e) for e in g["nonedges"]]
        ratio = g.get("selection_rule", {}).get("ratio", 1.5)
        for p in g["penalties"]:
            out.append(dict(key=f'{g["id"]}|P{p["pf"]}', kind="new", case=g["id"], n=g["n"], w=w, ne=ne, P=p["P"],
                            pf=p["pf"], gamma=p["gamma"], beta=p["beta"], ratio=ratio, prediction=p["prediction"],
                            ideal_mode=p["ideal_mode"], backends=list(hw["backends"]), runs=hw["runs_new_graphs"]))
    ext = json.load(open("extracted_hamiltonians.json"))
    for s in plan["swap_device"]:
        inst = load(ext, TARGET_JOB[s["target"]])
        nodes = s["nodes"]
        idx = {v: k for k, v in enumerate(nodes)}
        w = np.array(inst["w"], float)[nodes]
        ne = [(idx[i], idx[j]) for i, j in inst["nonedges"] if i in idx and j in idx]
        out.append(dict(key=f'{s["target"]} {s["union"]}|P{s["pf"]}', kind="swap", case=f'{s["target"]} {s["union"]}',
                        n=s["n"], w=w, ne=ne, P=s["P"], pf=s["pf"], gamma=s["gamma"], beta=s["beta"], ratio=1.5,
                        prediction=s["prediction"], ideal_mode=s["ideal_mode"], backends=[s["run_on"]],
                        runs=hw["runs_swap"]))
    for c in out:
        c["qc"] = qaoa_circuit(c["n"], c["w"], c["P"], c["ne"], [c["gamma"]], [c["beta"]])
        c["infeas"], c["empty"] = masks(c["n"], c["ne"])
    return out


def grid_angles(c):
    """scripts/size_test.py analyse_case: first minimum of the expected energy, gamma outer, beta inner."""
    E, _ = energies(c["n"], c["w"], c["P"], c["ne"])
    best = None
    for g in np.linspace(-np.pi, np.pi, GRID):
        for b in np.linspace(-np.pi / 2, np.pi / 2, GRID):
            q = qaoa_circuit(c["n"], c["w"], c["P"], c["ne"], [g], [b]).remove_final_measurements(inplace=False)
            v = float((np.abs(Statevector(q).data) ** 2 * E).sum())
            if best is None or v < best[0]:
                best = (v, g, b)
    return best[1], best[2]


def noise_model(backend):
    from qiskit_aer.noise import NoiseModel
    props = backend.properties()
    try:
        nm = NoiseModel.from_backend_properties(props, basis_gates=list(backend.configuration().basis_gates),
                                                 gate_lengths=None, temperature=0)
    except Exception:
        nm = NoiseModel.from_backend(backend)
    return nm, str(props.last_update_date)


def dry_run(plan, noise, service=None):
    cs = circuits(plan)
    print(f'{len(cs)} logical circuits, {sum(len(c["backends"]) * c["runs"] for c in cs)} jobs planned '
          f'(plan says {plan["hardware"]["total_jobs"]})')
    bad = 0
    for c in cs:
        pr = np.abs(Statevector(c["qc"].remove_final_measurements(inplace=False)).data) ** 2
        j = judge(pr, c["infeas"], c["empty"], c["ratio"])
        mode = format(j["mode"], f'0{c["n"]}b')
        ok = mode == c["ideal_mode"] and j["verdict"] == c["prediction"]
        line = (f'{c["key"]:38s} n={c["n"]:2d}  noiseless mode {mode} ({j["mode_cls"]}, {j["p_mode"]:.3f})  '
                f'prediction {c["prediction"]:5s} {"reproduced" if ok else "DOES NOT REPRODUCE"}')
        if c["kind"] == "new":
            # (gamma, beta) and (-gamma, -beta) give complex-conjugate states, hence identical distributions and an
            # exact tie in the expected energy; rounding decides which of the two the grid search meets first
            g, b = grid_angles(c)
            same = abs(g - c["gamma"]) < 1e-9 and abs(b - c["beta"]) < 1e-9
            mirror = abs(g + c["gamma"]) < 1e-9 and abs(b + c["beta"]) < 1e-9
            if same:
                line += "; grid angles reproduced"
            elif mirror:
                line += "; grid angles reproduced as the mirror pair (identical distribution)"
            else:
                line += f"; grid angles DIFFER ({g:.6f}, {b:.6f})"
            ok = ok and (same or mirror)
        bad += not ok
        print(line)
    if bad:
        sys.exit(f"{bad} circuit(s) did not reproduce the plan; nothing transpiled, nothing written, nothing submitted")
    if service is None:
        from qiskit_ibm_runtime import QiskitRuntimeService
        service = QiskitRuntimeService()
    backends, models, preds = {}, {}, []
    if noise:
        from qiskit_aer import AerSimulator
    for c in cs:
        for bname in c["backends"]:
            be = backends.setdefault(bname, service.backend(bname))
            isa = transpile(c["qc"], backend=be, optimization_level=3, seed_transpiler=SEED_TRANSPILER)
            ops = dict(isa.count_ops())
            msg = f'{c["key"]:38s} on {bname:14s} depth {isa.depth():4d}  cz {ops.get("cz", 0):4d}'
            if noise:
                if bname not in models:
                    models[bname] = noise_model(be)
                nm, when = models[bname]
                counts = AerSimulator(noise_model=nm, seed_simulator=7).run(isa, shots=SHOTS).result().get_counts()
                h = judge(probs(counts, c["n"]), c["infeas"], c["empty"], c["ratio"])
                agrees = mode_outcome(c["prediction"], h["mode_cls"])
                preds.append(dict(key=c["key"], backend=bname, calibration=when, prediction=c["prediction"],
                                  noisy_mode=format(h["mode"], f'0{c["n"]}b'), noisy_mode_cls=h["mode_cls"],
                                  noisy_mode_agrees=agrees, noisy_p_mode=h["p_mode"], noisy_margin_verdict=h["verdict"],
                                  noisy_p_top_infeasible=h["p_top_infeasible"],
                                  noisy_p_top_feasible_or_empty=h["p_top_feasible_or_empty"]))
                tag = "" if agrees is None else ("agrees" if agrees else "AGAINST the prediction")
                msg += f'  noise model: mode {h["mode_cls"]} ({h["p_mode"]:.3f}) {tag}; margin {h["verdict"]}'
            print(msg)
    if noise:
        json.dump(dict(plan_sha256=plan["sha256_of_predictions"],
                       written_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                       note="Noise-model predictions written before submission, from the calibration named per entry.",
                       predictions=preds), open(NOISE, "w"), indent=1)
        print(f"wrote {NOISE}")
    print("dry run complete: nothing submitted")


def submit(plan, service=None, sampler_cls=None):
    cs = circuits(plan)
    rec = json.load(open(JOBS)) if os.path.exists(JOBS) else dict(plan_sha256=plan["sha256_of_predictions"], jobs=[])
    if rec.get("plan_sha256") != plan["sha256_of_predictions"]:
        sys.exit(f"{JOBS} belongs to a different plan; stopping")
    have = {(j["key"], j["backend"], j["run"]) for j in rec["jobs"]}
    if service is None:
        from qiskit_ibm_runtime import QiskitRuntimeService
        service = QiskitRuntimeService()
    if sampler_cls is None:
        from qiskit_ibm_runtime import SamplerV2 as sampler_cls
    backends = {}
    for c in cs:
        for bname in c["backends"]:
            todo = [r for r in range(1, c["runs"] + 1) if (c["key"], bname, r) not in have]
            if not todo:
                continue
            be = backends.setdefault(bname, service.backend(bname))
            isa = transpile(c["qc"], backend=be, optimization_level=3, seed_transpiler=SEED_TRANSPILER)
            props = be.properties()
            snap = dict(backend=bname, last_update=str(props.last_update_date), depth=isa.depth(),
                        ops=dict(isa.count_ops()),
                        final_index_layout=isa.layout.final_index_layout() if isa.layout else None)
            sampler = sampler_cls(mode=be)
            for r in todo:
                job = sampler.run([isa], shots=SHOTS)
                rec["jobs"].append(dict(key=c["key"], kind=c["kind"], case=c["case"], pf=c["pf"], n=c["n"], run=r,
                                        job_id=job.job_id(), submitted=datetime.datetime.now().isoformat(), **snap))
                json.dump(rec, open(JOBS, "w"), indent=1)
                print(f'submitted {c["key"]} on {bname} run {r}: {job.job_id()}  depth {snap["depth"]} '
                      f'cz {snap["ops"].get("cz", 0)}')
    print(f'{len(rec["jobs"])} jobs recorded in {JOBS}')


def counts_of(job):
    data = job.result()[0].data
    for name in dir(data):
        if not name.startswith("_") and hasattr(getattr(data, name), "get_counts"):
            return getattr(data, name).get_counts()
    raise RuntimeError("no counts register")


def pull(plan, service=None):
    cs = {c["key"]: c for c in circuits(plan)}
    rec = json.load(open(JOBS))
    if rec.get("plan_sha256") != plan["sha256_of_predictions"]:
        sys.exit(f"{JOBS} belongs to a different plan; stopping")
    if service is None:
        from qiskit_ibm_runtime import QiskitRuntimeService
        service = QiskitRuntimeService()
    rows, pending = [], 0
    for j in rec["jobs"]:
        job = service.job(j["job_id"])
        status = str(job.status())
        if "DONE" not in status.upper():
            pending += 1
            print(f'{j["key"]:38s} {j["backend"]:14s} run {j["run"]}: {status}')
            continue
        c = cs[j["key"]]
        counts = counts_of(job)
        h = judge(probs(counts, c["n"]), c["infeas"], c["empty"], c["ratio"])
        rows.append(dict(j, counts=counts, prediction=c["prediction"], hw_mode=format(h["mode"], f'0{c["n"]}b'),
                         hw_mode_cls=h["mode_cls"], hw_mode_agrees=mode_outcome(c["prediction"], h["mode_cls"]),
                         hw_p_mode=h["p_mode"], hw_margin_verdict=h["verdict"],
                         hw_p_top_infeasible=h["p_top_infeasible"],
                         hw_p_top_feasible_or_empty=h["p_top_feasible_or_empty"]))
    cells = {}
    for r in rows:
        cells.setdefault((r["key"], r["backend"]), []).append(r)
    summary = []
    print(f'\n{"cell":38s} {"device":14s} runs  prediction  pooled mode     margin  per-run mode classes')
    for (key, bname), rr in sorted(cells.items()):
        c = cs[key]
        tot = {}
        for r in rr:
            for k, v in r["counts"].items():
                tot[k] = tot.get(k, 0) + v
        h = judge(probs(tot, c["n"]), c["infeas"], c["empty"], c["ratio"])
        passed = mode_outcome(c["prediction"], h["mode_cls"])
        noiseless_cls = "infeasible" if c["infeas"][int(c["ideal_mode"], 2)] else (
            "empty" if c["empty"][int(c["ideal_mode"], 2)] else "clique")
        summary.append(dict(key=key, kind=c["kind"], backend=bname, runs=len(rr), prediction=c["prediction"],
                            noiseless_mode_cls=noiseless_cls, pooled_mode=format(h["mode"], f'0{c["n"]}b'),
                            pooled_mode_cls=h["mode_cls"], pooled_p_mode=h["p_mode"], passed=passed,
                            pooled_margin_verdict=h["verdict"], run_mode_classes=[r["hw_mode_cls"] for r in rr],
                            matches_noiseless_class=h["mode_cls"] == noiseless_cls))
        mark = ("  same class as noiseless" if h["mode_cls"] == noiseless_cls else "  differs from noiseless") \
            if passed is None else ("  PASS" if passed else "  FAIL")
        print(f'{key:38s} {bname:14s} {len(rr):4d}  {c["prediction"]:10s}  {h["mode_cls"]:10s} {h["p_mode"]:.3f}  '
              f'{h["verdict"]:6s}  {",".join(r["hw_mode_cls"] for r in rr)}{mark}')
    full = [s for s in summary if s["kind"] == "new" and s["runs"] == plan["hardware"]["runs_new_graphs"]]
    print(f'\nnew graphs, primary outcome: {sum(bool(s["passed"]) for s in full)} of {len(full)} complete cells pass '
          f'(class of the most frequent string, pooled over {plan["hardware"]["runs_new_graphs"]} runs)')
    print(f'secondary, margin rule: {sum(s["pooled_margin_verdict"] == s["prediction"] for s in full)} of {len(full)}; '
          f'{pending} job(s) not finished yet')
    json.dump(dict(plan_sha256=plan["sha256_of_predictions"],
                   pulled_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                   pending=pending, cells=summary, jobs=rows), open(OUT, "w"), indent=1)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    plan = load_plan()
    if "--dry-run" in sys.argv:
        dry_run(plan, "--noise" in sys.argv)
    elif "--submit" in sys.argv:
        submit(plan)
    elif "--pull" in sys.argv:
        pull(plan)
    else:
        print(__doc__)
