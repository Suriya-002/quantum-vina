"""Cost witness for a too-small penalty in sampled QAOA output (extends scripts/visibility_check.py).

If any sampled string has a penalized cost below the cost of the best feasible string, the executed instance's ground
state is infeasible: the penalty was too small for it. The witness cannot fire when the ground state is feasible, so it
gives no false alarms. For every executed job of this repository (the 340-job record and the 114-job visibility test)
this script counts the shots that landed on such strings, gives the class of the lowest-cost sampled string beside the
class of the most frequent one, and gives the pre-run chance that a run contains at least one witness string,
1 - (1 - q(L))**shots, with q = F p + (1 - F) / 2**n as in scripts/visibility_check.py.

    python scripts/cost_witness.py [data_folder] [test_bundle.json]

data_folder defaults to ../data. test_bundle.json is visibility_test_run_metadata.json (or analysis_visibility_test.json)
in that folder. Writes cost_witness_by_job.csv and cost_witness_by_circuit.csv to the data folder.
"""
import ast
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import visibility_check as vc  # noqa: E402

TOL = 1e-9  # relative tolerance when comparing costs


def witness_set(w, nonedges, P):
    """Costs, classes and L = the infeasible strings whose cost is below the best feasible cost."""
    w = np.asarray(w, float)
    n, ne = len(w), [tuple(int(a) for a in e) for e in nonedges]
    E, _ = vc.energies(n, w, P, ne)
    infeas, empty, _ = vc.masks(n, ne)
    best = float(E[~infeas].min())
    L = infeas & (E < best - TOL * max(1.0, abs(best)))
    return dict(n=n, E=E, infeas=infeas, empty=empty, L=L, best_feasible=best)


def parse_counts(counts):
    """Qiskit counts keys read as integers: bit i of the integer is classical bit i, the convention of masks()."""
    if isinstance(counts, str):
        counts = ast.literal_eval(counts)
    return {int(str(k).replace(" ", ""), 2): int(v) for k, v in counts.items()}


def job_witness(counts, ws):
    c = parse_counts(counts)
    shots = sum(c.values())
    hits = sum(v for k, v in c.items() if ws["L"][k])
    low = min(c, key=lambda k: ws["E"][k])
    top = max(c.values())
    mode_classes = {vc.cls(k, ws["infeas"], ws["empty"]) for k, v in c.items() if v == top}
    return dict(shots=shots, witness_shots=int(hits), witness=bool(hits > 0),
                lowest_cost_class=vc.cls(low, ws["infeas"], ws["empty"]),
                mode_class=mode_classes.pop() if len(mode_classes) == 1 else "tie")


def detection(p, ws, F, shots):
    """Noiseless mass on L and the chance that `shots` samples of F p + (1 - F)/2^n contain a witness string."""
    pL = float(np.asarray(p, float)[ws["L"]].sum())
    q = F * pL + (1.0 - F) * float(ws["L"].mean())
    return pL, 1.0 - (1.0 - q) ** shots


def record_circuits(data):
    """The 340-job record, from visibility_check.circuits_from_repo. The July three-node subproblems are taken from
    their circuit readings (layer_readings.json), which give the weights in classical-bit order; the stored noiseless
    distributions of those circuits have no recorded bit-to-node assignment, which the witness needs."""
    circs, rb, snaps, _ = vc.circuits_from_repo(data)
    lr = json.load(open(os.path.join(data, "layer_readings.json")))
    read = {(x["target"], x["group"]): x["reading"] for x in lr["july"]}
    out = []
    for c in circs:
        if c.get("trivial"):
            continue
        w, ne, P, probs = c["w"], c["ne"], c["P"], c["probs"]
        if c["key"].startswith("July") and "subproblem" in c["key"]:
            g = c["key"].split()[3]
            r = read[(c["target"], g)]
            val = lambda v: ast.literal_eval(v) if isinstance(v, str) else v
            w = np.array(val(r["w_relative"]), float)
            ne = [tuple(e) for e in val(r["nonedges"])]
            P = float(val(r["P_over_wmax"])) * w.max()
            probs = vc.noiseless(w, P, ne, val(r["gammas"]), val(r["betas"]))
        s = snaps[c["snapshot"]]
        F = vc.fidelity(c["n"], c["cz"], s["median_cz_error"], s["median_readout_error"])
        jobs = [(jid, rb[jid]["counts"], F) for jid in c["jobs"]]
        out.append(dict(source="record", experiment=c["experiment"], circuit=c["key"], backend=c["backend"], n=c["n"],
                        depth_p=c["depth_p"], pf=c["pf"], w=w, ne=ne, P=P, probs=probs, jobs=jobs, snapshot=c["snapshot"]))
    return out


def test_circuits(data, bundle_path, fidelity_csv=None):
    """The 114 jobs of the pre-registered visibility test, from the plan and the pulled counts. F per job comes from
    visibility_test_check_by_job.csv (the calibration in force at execution) where that file is given."""
    plan = json.load(open(os.path.join(data, "visibility_test_plan.json")))
    b = json.load(open(bundle_path))
    a = b.get("analysis_visibility_test", b)
    ext = json.load(open(os.path.join(data, "extracted_hamiltonians.json")))
    Fjob = {}
    if fidelity_csv and os.path.exists(fidelity_csv):
        for r in csv.DictReader(open(fidelity_csv)):
            for k in ("fidelity", "F", "fidelity_estimate"):
                if r.get(k):
                    Fjob[r["job_id"]] = float(r[k])
                    break
    inst = {}
    for g in plan["new_graphs"]:
        for p in g["penalties"]:
            inst[f'{g["id"]}|P{p["pf"]}'] = (np.array(g["weights"], float), [tuple(e) for e in g["nonedges"]], p["P"],
                                             p["gamma"], p["beta"], g["n"], p["pf"], "new")
    for s in plan["swap_device"]:
        jid = vc.TARGET_JOB[s["target"].lower()]
        m = ext[jid]["monolithic"]
        W = np.array([m["w_relative"][str(i)] for i in range(11)], float)
        idx = {v: k for k, v in enumerate(s["nodes"])}
        ne = [(idx[i], idx[j]) for i, j in m["nonedges"] if i in idx and j in idx]
        inst[f'{s["target"]} {s["union"]}|P{s["pf"]}'] = (W[s["nodes"]], ne, s["P"], s["gamma"], s["beta"], s["n"],
                                                          s["pf"], "swap")
    out = {}
    for j in a["jobs"]:
        w, ne, P, gamma, beta, n, pf, kind = inst[j["key"]]
        key = (j["key"], j["backend"])
        if key not in out:
            out[key] = dict(source="test", experiment="Visibility test (" + kind + ")", circuit=j["key"],
                            backend=j["backend"], n=n, depth_p=1, pf=pf, w=w, ne=ne, P=P,
                            probs=vc.noiseless(w, P, ne, [gamma], [beta]), jobs=[])
        out[key]["jobs"].append((j["job_id"], j["counts"], Fjob.get(j["job_id"], np.nan)))
    return list(out.values())


def analyse(circuits, shots=4096):
    by_job, by_circuit = [], []
    for c in circuits:
        ws = witness_set(c["w"], c["ne"], c["P"])
        top = int(np.argmax(c["probs"]))
        runs = []
        for jid, counts, F in c["jobs"]:
            r = job_witness(counts, ws)
            pL, det = detection(c["probs"], ws, F if np.isfinite(F) else 1.0, r["shots"])
            runs.append(r)
            by_job.append(dict(source=c["source"], experiment=c["experiment"], circuit=c["circuit"], backend=c["backend"],
                               job_id=jid, n=c["n"], depth_p=c["depth_p"], penalty_factor=c["pf"],
                               ground_state_infeasible=bool(ws["infeas"][int(np.argmin(ws["E"]))]),
                               witness_strings=int(ws["L"].sum()), noiseless_mass_on_witness=round(pL, 6),
                               fidelity=None if not np.isfinite(F) else round(F, 4), predicted_detection=round(det, 6),
                               shots=r["shots"], witness_shots=r["witness_shots"], witness=r["witness"],
                               lowest_cost_class=r["lowest_cost_class"], mode_class=r["mode_class"],
                               noiseless_mode_class=vc.cls(top, ws["infeas"], ws["empty"])))
        rows = [x for x in by_job if x["circuit"] == c["circuit"] and x["backend"] == c["backend"] and x["source"] == c["source"]]
        by_circuit.append(dict(source=c["source"], experiment=c["experiment"], circuit=c["circuit"], backend=c["backend"],
                               n=c["n"], depth_p=c["depth_p"], penalty_factor=c["pf"],
                               ground_state_infeasible=rows[0]["ground_state_infeasible"],
                               witness_strings=rows[0]["witness_strings"],
                               noiseless_mass_on_witness=rows[0]["noiseless_mass_on_witness"],
                               min_predicted_detection=min(x["predicted_detection"] for x in rows),
                               runs=len(rows), runs_with_witness=sum(x["witness"] for x in rows),
                               runs_mode_infeasible=sum(x["mode_class"] == "infeasible" for x in rows),
                               runs_lowest_cost_infeasible=sum(x["lowest_cost_class"] == "infeasible" for x in rows),
                               noiseless_mode_class=rows[0]["noiseless_mode_class"]))
    return by_job, by_circuit


def write(rows, path):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        cw = csv.DictWriter(fh, fieldnames=keys)
        cw.writeheader()
        cw.writerows(rows)


def summary(by_circuit):
    for src in ("record", "test"):
        cc = [c for c in by_circuit if c["source"] == src]
        if not cc:
            continue
        wrong = [c for c in cc if c["ground_state_infeasible"]]
        right = [c for c in cc if not c["ground_state_infeasible"]]
        print(f"\n{src}: {len(cc)} circuits, {sum(c['runs'] for c in cc)} jobs")
        print(f"  penalty too small: {len(wrong)} circuits, {sum(c['runs'] for c in wrong)} jobs; witness in every run for "
              f"{sum(c['runs_with_witness'] == c['runs'] for c in wrong)}, in some for "
              f"{sum(0 < c['runs_with_witness'] < c['runs'] for c in wrong)}, in none for "
              f"{sum(c['runs_with_witness'] == 0 for c in wrong)}; runs with a witness "
              f"{sum(c['runs_with_witness'] for c in wrong)} of {sum(c['runs'] for c in wrong)}; runs with an infeasible "
              f"mode {sum(c['runs_mode_infeasible'] for c in wrong)}")
        print(f"  penalty sufficient: {len(right)} circuits, {sum(c['runs'] for c in right)} jobs; runs with a witness "
              f"{sum(c['runs_with_witness'] for c in right)} (none possible); runs with an infeasible mode "
              f"{sum(c['runs_mode_infeasible'] for c in right)}")


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    data = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(here), "data")
    circuits = record_circuits(data)
    bundle = sys.argv[2] if len(sys.argv) > 2 else next(
        (os.path.join(data, f) for f in ("visibility_test_run_metadata.json", "analysis_visibility_test.json")
         if os.path.exists(os.path.join(data, f))), None)
    if bundle:
        circuits += test_circuits(data, bundle, os.path.join(data, "visibility_test_check_by_job.csv"))
    by_job, by_circuit = analyse(circuits)
    write(by_job, os.path.join(data, "cost_witness_by_job.csv"))
    write(by_circuit, os.path.join(data, "cost_witness_by_circuit.csv"))
    summary(by_circuit)
