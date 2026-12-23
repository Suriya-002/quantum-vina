"""
visibility_check.py  --  before a QAOA run, will its output reveal a penalty that is too small?  (22 Dec 2026)

A penalty P on the non-edges is wrong for a graph when the lowest-energy string of
    E(x) = -sum_i w_i x_i + P sum_(i,j) nonedge x_i x_j
contains a non-edge pair. A run shows the error when its most frequent string is infeasible. A run that hides a
wrong penalty looks like a correct one; that is the case this check exists to flag before any hardware time is spent.

From the circuit alone (weights, non-edges, penalty, angles), the shot count and a fidelity estimate it reports:
  penalty_wrong   whether the ground state is infeasible (by enumeration);
  noiseless_top   the most probable string of the noiseless circuit and its class (infeasible, clique, empty);
  p_show          the probability that the most frequent of `shots` samples is infeasible, by Monte Carlo over the
                  globally depolarised distribution q = F p + (1 - F) / 2^n, with
                  F = (1 - e_cz)^n_cz (1 - e_ro)^n_qubits from the transpiled cz count and the device medians;
  verdict         shows (p_show >= 0.95), hides (p_show <= 0.05) or cannot tell; for cannot tell, the smallest shot
                  count in a doubling ladder (up to 256 times the shots) that decides it under the same F.

Use, inside qpyenv:
  python visibility_check.py case.json
      case.json: {"weights": [...], "nonedges": [[i, j], ...], "P": 0.5, "gammas": [...], "betas": [...],
                  "shots": 4096, "cz": 45, "cz_error": 0.003, "readout_error": 0.012}   (the last four optional)
  python visibility_check.py --validate [data_dir]
      reruns the test against every job in this repository (default data_dir: the data folder beside this
      script's folder), writes visibility_check_validation.csv there and prints the scoreboard.

Bit convention as everywhere in this repository: index bit k <-> node k <-> qubit k <-> classical bit k.
"""
import csv
import datetime
import itertools
import json
import math
import os
import sys

import numpy as np
from qiskit.quantum_info import Statevector

from corrected_penalty_arm import energies, qaoa_circuit, optimise_p3

LEVEL = 0.95      # my pick: a verdict needs 95% of simulated runs to agree
TRIALS = 2000     # Monte Carlo runs per circuit
SEED = 2026


def masks(n, nonedges):
    idx = np.arange(2 ** n)
    xs = (idx[:, None] >> np.arange(n)) & 1
    infeas = np.zeros(2 ** n, bool)
    for i, j in nonedges:
        infeas |= (xs[:, i] & xs[:, j]).astype(bool)
    empty = xs.sum(1) == 0
    return infeas, empty, ~infeas & ~empty


def cls(k, infeas, empty):
    return "infeasible" if infeas[k] else ("empty" if empty[k] else "clique")


def noiseless(w, P, nonedges, gammas, betas):
    qc = qaoa_circuit(len(w), np.asarray(w, float), P, [tuple(e) for e in nonedges], list(gammas), list(betas))
    return np.abs(Statevector(qc.remove_final_measurements(inplace=False)).data) ** 2


def fidelity(n_qubits, cz=0, cz_error=0.0, readout_error=0.0):
    return (1.0 - cz_error) ** cz * (1.0 - readout_error) ** n_qubits


def p_show(p, infeas, shots, F, trials=TRIALS, seed=SEED):
    """Probability that the most frequent of `shots` samples of F p + (1 - F)/N is infeasible; ties split at random."""
    N = len(p)
    q = F * np.asarray(p, float) + (1.0 - F) / N
    q = q / q.sum()
    rng = np.random.default_rng(seed)
    hits, done, chunk = 0, 0, max(1, 4_000_000 // N)
    while done < trials:
        m = min(chunk, trials - done)
        c = rng.multinomial(int(shots), q, size=m) + rng.random((m, N)) * 0.5
        hits += int(infeas[c.argmax(1)].sum())
        done += m
    return hits / trials


def check(w, nonedges, P, gammas=None, betas=None, shots=4096, F=1.0, probs=None, trials=TRIALS, ladder=True):
    w = np.asarray(w, float)
    n, ne = len(w), [tuple(e) for e in nonedges]
    infeas, empty, _ = masks(n, ne)
    E, _ = energies(n, w, P, ne)
    p = noiseless(w, P, ne, gammas, betas) if probs is None else np.asarray(probs, float)
    gs, top = int(np.argmin(E)), int(np.argmax(p))
    ps = p_show(p, infeas, shots, F, trials)
    verdict = "shows" if ps >= LEVEL else ("hides" if ps <= 1 - LEVEL else "cannot tell")
    need = None
    if verdict == "cannot tell" and ladder:
        for k in range(1, 9):
            v = p_show(p, infeas, shots * 2 ** k, F, trials=400)
            if v >= LEVEL or v <= 1 - LEVEL:
                need = int(shots * 2 ** k)
                break
    return dict(n=n, penalty_wrong=bool(infeas[gs]), ground_state=format(gs, f"0{n}b"),
                ground_state_class=cls(gs, infeas, empty), noiseless_top=format(top, f"0{n}b"),
                noiseless_top_class=cls(top, infeas, empty), noiseless_top_prob=float(p[top]),
                noiseless_infeasible_mass=float(p[infeas].sum()), fidelity=float(F), shots=int(shots),
                p_show=float(ps), verdict=verdict, shots_needed=need)


def report(r):
    print(f'{r["n"]} nodes, {r["shots"]} shots, fidelity estimate {r["fidelity"]:.3f}')
    print(f'penalty wrong for this graph: {"YES" if r["penalty_wrong"] else "no"} '
          f'(ground state {r["ground_state"]}, {r["ground_state_class"]})')
    print(f'noiseless most probable string: {r["noiseless_top"]} ({r["noiseless_top_class"]}, '
          f'{r["noiseless_top_prob"]:.4f})')
    print(f'probability that the run\'s most frequent string is infeasible: {r["p_show"]:.3f} -> {r["verdict"]}')
    if r["verdict"] == "cannot tell":
        print(f'shots that would decide it: {r["shots_needed"] if r["shots_needed"] else "more than 256 times as many"}')
    if r["penalty_wrong"] and r["verdict"] == "hides":
        print("WARNING: the penalty is too small for this graph, and this run will not show it")
    if not r["penalty_wrong"] and r["verdict"] == "shows":
        print("WARNING: the penalty is large enough, but this run's most frequent string will still be infeasible")


# ============================================================ validation against this repository's 340 jobs
TARGET_JOB = {"2bm2": "d95ti2otcv6s73dj4f7g", "1hsg": "d96imekqp3as739qlehg"}
GROUPS = {"2bm2": {"P38": [0], "P75": [1], "P76": [2, 3, 4], "P79": [5, 6, 7], "P85": [8, 9, 10]},
          "1hsg": {"P136": [0], "P139": [1, 2, 3], "P147": [4], "P51": [5, 6, 7], "P52": [8, 9, 10]}}


def modpi(b):
    return (b + math.pi / 2) % math.pi - math.pi / 2


def utc(s):
    return datetime.datetime.fromisoformat(str(s)).astimezone(datetime.timezone.utc)


def hw_mode(counts, n, infeas, empty):
    top = max(counts.values())
    classes = {cls(int(k.replace(" ", ""), 2), infeas, empty) for k, v in counts.items() if v == top}
    k = max(counts, key=counts.get)
    return k, (classes.pop() if len(classes) == 1 else "tie"), top / sum(counts.values())


def circuits_from_repo(data):
    """One entry per executed logical circuit: its instance, noiseless distribution, jobs and calibration key."""
    J = lambda f: json.load(open(os.path.join(data, f)))
    ext, rb = J("extracted_hamiltonians.json"), J("results_backup.json")
    tgt = {}
    for t, jid in TARGET_JOB.items():
        m = ext[jid]["monolithic"]
        tgt[t] = (np.array([m["w_relative"][str(i)] for i in range(11)]), [tuple(e) for e in m["nonedges"]])
    out, notes = [], []

    def sub_instance(t, nodes):
        w, ne = tgt[t]
        idx = {v: k for k, v in enumerate(nodes)}
        return w[nodes], [(idx[a], idx[b]) for a, b in ne if a in idx and b in idx]

    # July: monolithic p=1 from the reconstructed Hamiltonian; three-node subproblems from their stored noiseless
    # distributions (their bit-to-node assignment was not reconstructed; every pair in a group is a non-edge, so the
    # classes and the ground-state class do not depend on it); single-node subproblems have nothing to show
    vst = {r["job"]: r for r in J("valid_subspace_test.json")}
    jr = J("job_records.json")["jobs"]
    mono_cache = {}
    for jid, v in ext.items():
        t = "2bm2" if v["backend"] == "ibm_marrakesh" else "1hsg"
        snap = ("2BM2" if t == "2bm2" else "1HSG") + " originals " + ("mono" if "monolithic" in v else "subs")
        if "trivial" in v:
            out.append(dict(key=f"July {t} single-node {jr[jid]['tag'].split('/')[-1]}", experiment="July originals",
                            target=t, trivial=True, jobs=[jid], backend=v["backend"]))
            continue
        if "monolithic" in v:
            m = v["monolithic"]
            if t not in mono_cache:
                w, ne = tgt[t]
                gw = np.array([m["gamma_w"][str(i)] for i in range(11)])
                k = int(np.argmax(np.abs(gw)))
                gamma = gw[k] / w[k]
                P = m["gammaP"] / gamma
                beta = modpi(m["beta"])
                ref = vst[TARGET_JOB[t]]["ideal_valid_frac"]
                infeas, empty, clique = masks(11, ne)
                best = None
                for sg, sb in ((1, 1), (1, -1)):          # (g, b) and (-g, -b) give the same distribution
                    p = noiseless(w, P, ne, [sg * gamma], [sb * beta])
                    d = abs(float(p[clique].sum()) - ref)
                    if best is None or d < best[0]:
                        best = (d, p, sg, sb)
                notes.append(f"July {t} monolithic: reconstructed P = {P:.6f}, valid mass {best[1][clique].sum():.6f} "
                             f"against stored {ref:.6f} (signs {best[2]:+d}, {best[3]:+d})")
                mono_cache[t] = dict(w=w, ne=ne, P=P, probs=best[1])
            c = mono_cache[t]
            key = f"July {t} monolithic p=1"
            e = next((x for x in out if x["key"] == key), None)
            if e is None:
                out.append(dict(key=key, experiment="July originals", target=t, n=11, depth_p=1, pf=round(c["P"], 3),
                                w=c["w"], ne=c["ne"], P=c["P"], probs=c["probs"], jobs=[jid], cz=v["ops"]["cz"],
                                backend=v["backend"], snapshot=snap))
            else:
                e["jobs"].append(jid)
            continue
        g = jr[jid]["tag"].split("/")[-1]
        key = f"July {t} subproblem {g} p=3"
        e = next((x for x in out if x["key"] == key), None)
        if e is None:
            w3, ne3 = sub_instance(t, GROUPS[t][g])
            pr = v["ideal"]["probs"]
            probs = np.zeros(8)
            for s, val in pr.items():
                probs[int(s, 2)] = val
            out.append(dict(key=key, experiment="July originals", target=t, n=3, depth_p=3, pf=0.5, w=w3, ne=ne3, P=0.5,
                            probs=probs, jobs=[jid], cz=v["ops"]["cz"], backend=v["backend"], snapshot=snap))
        else:
            e["jobs"].append(jid)

    # corrected penalty: monolithic p=1 and three-node subproblems p=3 (angles re-derived with the executed optimiser)
    for f in ("corrected_penalty_arm_executed.json", "corrected_penalty_arm_1hsg-subs.json"):
        d = J(f)
        for j in d["jobs"]:
            t, arm = j["target"], j["arm"]
            T = d["targets"][t]
            key = f"corrected {t} {arm}"
            e = next((x for x in out if x["key"] == key), None)
            if e is None:
                snap = {"ibm_marrakesh": "corrected arm Marrakesh", "ibm_fez": "corrected arm Fez"}[j["backend"]]
                if arm == "monolithic_p1":
                    w, ne = np.array(T["w"]), [tuple(x) for x in T["nonedges"]]
                    mono = T["monolithic"] if isinstance(T["monolithic"], dict) else json.loads(T["monolithic"])
                    probs = noiseless(w, T["P"], ne, [mono["gamma"]], [mono["beta"]])
                    infeas, empty, clique = masks(11, ne)
                    notes.append(f"corrected {t} monolithic: valid mass {probs[clique].sum():.6f} against stored "
                                 f"{mono['ideal_valid_frac']:.6f}")
                    e = dict(key=key, experiment="Corrected arm", target=t, n=11, depth_p=1, pf=T["P"], w=w, ne=ne,
                             P=T["P"], probs=probs, jobs=[], cz=j["ops"]["cz"], backend=j["backend"], snapshot=snap)
                else:
                    g = arm.split("_")[-1]
                    subs = T["subproblems"] if isinstance(T["subproblems"], dict) else json.loads(T["subproblems"])
                    S = subs[g]
                    w3 = np.array(S["weights"])
                    ne3 = list(itertools.combinations(range(3), 2))
                    # The executed angles were not stored. Re-running the executed optimiser here need not land on the
                    # same optimum (a newer SciPy COBYLA), so the six stored noiseless values (single and two-contact
                    # strings) are used as they are, and only the split of the remainder between 000 and 111 comes
                    # from the re-derived angles.
                    g3, b3, _ = optimise_p3(w3, T["P"])
                    probs = noiseless(w3, T["P"], ne3, g3, b3)
                    stored = {**S.get("singles_ideal", {}), **S.get("pairs_ideal", {})}
                    dev = max(abs(probs[int(s, 2)] - val) for s, val in stored.items())
                    rest = 1.0 - sum(stored.values())
                    split = probs[0] / (probs[0] + probs[7]) if probs[0] + probs[7] > 0 else 0.5
                    for s, val in stored.items():
                        probs[int(s, 2)] = val
                    probs[0], probs[7] = rest * split, rest * (1 - split)
                    notes.append(f"corrected {t} {g} p=3: re-derived angles differ from the stored noiseless values by up "
                                 f"to {dev:.1e}; stored values used, remainder {rest:.4f} split between 000 and 111")
                    if f.endswith("1hsg-subs.json"):
                        snap = "1HSG corrected subs"
                    e = dict(key=key, experiment="Corrected arm" if t == "2bm2" else "1HSG corrected p=3", target=t,
                             n=3, depth_p=3, pf=T["P"], w=w3, ne=ne3, P=T["P"], probs=probs, jobs=[], cz=j["ops"]["cz"],
                             backend=j["backend"], snapshot=snap)
                out.append(e)
            e["jobs"].append(j["job_id"])

    # depth sweep: the three 2BM2 subproblems at p = 1, 2, 3 under both penalties
    d = J("depth_penalty_sweep.json")
    for c in d["cases"]:
        w3, ne3 = np.array(c["weights"]), list(itertools.combinations(range(3), 2))
        probs = noiseless(w3, c["P"], ne3, c["gammas"], c["betas"])
        stored = {**c["ideal_singles"], **c["ideal_pairs"]}
        dev = max(abs(probs[int(s, 2)] - val) for s, val in stored.items())
        jobs = [j for j in d["jobs"] if (j["group"], j["penalty_factor"], j["p"]) == (c["group"], c["penalty_factor"], c["p"])]
        out.append(dict(key=f"sweep {c['group']} P={c['penalty_factor']} p={c['p']}", experiment="Depth sweep",
                        target="2bm2", n=3, depth_p=c["p"], pf=c["penalty_factor"], w=w3, ne=ne3, P=c["P"], probs=probs,
                        jobs=[j["job_id"] for j in jobs], cz=jobs[0]["ops"]["cz"], backend=d["backend"],
                        snapshot="sweep + size test", dev=dev))
    notes.append(f"depth sweep: largest difference from the stored noiseless values "
                 f"{max(x['dev'] for x in out if x['experiment'] == 'Depth sweep'):.1e}")

    # size chains: unions of whole protein groups at p=1; the 1HSG chain ran against two calibrations
    snaps = J("snapshot_medians.json")
    # the 1HSG chain ran on 3 Oct 2026 in two batches, against two calibrations; a job's recorded last_update is the
    # property time at submission (5 Sep), so the calibration is chosen from its execution start where that is stored
    exec_start = {}
    if os.path.exists(os.path.join(data, "analysis_size_test_1hsg.json")):
        exec_start = {r["job_id"]: utc(r["exec_running"]) for r in J("analysis_size_test_1hsg.json") if r.get("exec_running")}
    cal_1hsg = ("1HSG size test (cal. 1)", "1HSG size test (cal. 2)")
    for f, t in (("size_test.json", "2bm2"), ("size_test_1hsg.json", "1hsg")):
        d = J(f)
        devs = []
        for c in d["cases"]:
            w, ne = sub_instance(t, c["nodes"])
            probs = noiseless(w, c["P"], ne, [c["gamma"]], [c["beta"]])
            infeas, empty, clique = masks(c["n"], ne)
            devs.append(abs(float(probs[clique].sum()) - c["ideal_valid_frac"]))
            for j in d["jobs"]:
                if (j["union"], j["penalty_factor"]) != (c["union"], c["penalty_factor"]):
                    continue
                if t == "2bm2":
                    snap = "sweep + size test"
                elif j["job_id"] in exec_start:  # the latest calibration published before the job started running
                    ran = exec_start[j["job_id"]]
                    before = [k for k in cal_1hsg if utc(snaps[k]["properties_last_update"]) <= ran]
                    snap = max(before, key=lambda k: utc(snaps[k]["properties_last_update"])) if before else cal_1hsg[0]
                else:  # no execution time stored: the calibration nearest the job's recorded property time
                    snap = min(cal_1hsg, key=lambda k: abs((utc(snaps[k]["properties_last_update"]) - utc(j["last_update"])).total_seconds()))
                key = f"size {t} {c['union']} P={c['penalty_factor']} [{snap}]"
                e = next((x for x in out if x["key"] == key), None)
                if e is None:
                    e = dict(key=key, experiment="Size chain " + t.upper(), target=t, n=c["n"], depth_p=1,
                             pf=c["penalty_factor"], w=w, ne=ne, P=c["P"], probs=probs, jobs=[], cz=j["ops"]["cz"],
                             backend=d["backend"] if t == "2bm2" else "ibm_fez", snapshot=snap)
                    out.append(e)
                e["jobs"].append(j["job_id"])
        notes.append(f"size chain {t}: largest difference in valid mass from the stored values {max(devs):.1e}")
    return out, rb, snaps, notes


def validate(data, out=None):
    circs, rb, snaps, notes = circuits_from_repo(data)
    for s in notes:
        print(s)
    rows = []
    for c in circs:
        if c.get("trivial"):
            for jid in c["jobs"]:
                rows.append(dict(job_id=jid, experiment=c["experiment"], circuit=c["key"], backend=c["backend"], n=1,
                                 trivial=True))
            continue
        s = snaps[c["snapshot"]]
        F = fidelity(c["n"], c["cz"], s["median_cz_error"], s["median_readout_error"])
        r = check(c["w"], c["ne"], c["P"], probs=c["probs"], shots=4096, F=F)
        r0 = check(c["w"], c["ne"], c["P"], probs=c["probs"], shots=4096, F=1.0, ladder=False)
        infeas, empty, _ = masks(c["n"], c["ne"])
        for jid in c["jobs"]:
            mode, mcls, share = hw_mode(rb[jid]["counts"], c["n"], infeas, empty)
            agrees = None if r["verdict"] == "cannot tell" or mcls == "tie" else \
                (mcls == "infeasible") == (r["verdict"] == "shows")
            rows.append(dict(job_id=jid, experiment=c["experiment"], circuit=c["key"], backend=c["backend"], n=c["n"],
                             depth_p=c["depth_p"], penalty_factor=c["pf"], trivial=False,
                             penalty_wrong=r["penalty_wrong"], ground_state_class=r["ground_state_class"],
                             noiseless_top_class=r["noiseless_top_class"],
                             noiseless_top_prob=round(r["noiseless_top_prob"], 6), cz=c["cz"],
                             calibration=c["snapshot"], fidelity=round(F, 4), p_show=r["p_show"],
                             p_show_no_noise=r0["p_show"], verdict=r["verdict"], verdict_no_noise=r0["verdict"],
                             shots_needed=r["shots_needed"], hw_mode=mode, hw_mode_class=mcls,
                             hw_mode_share=round(share, 5), agrees=agrees))
    path = out or os.path.join(data, "visibility_check_validation.csv")
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        cw = csv.DictWriter(fh, fieldnames=keys)
        cw.writeheader()
        cw.writerows(rows)
    scoreboard(rows)
    print(f"wrote {path}")
    return rows


def scoreboard(rows):
    nt = [r for r in rows if not r["trivial"]]
    print(f'\n{len(rows)} jobs: {len(rows) - len(nt)} single-node (nothing to show), {len(nt)} with at least one non-edge; '
          f'{sum(r["hw_mode_class"] == "tie" for r in nt)} with a tie for the most frequent string across classes')
    for label, vk in (("with the noise estimate", "verdict"), ("noiseless distribution, shot noise only", "verdict_no_noise")):
        print(f"\nverdict {label} (rows) against the class of the hardware's most frequent string (columns)")
        print(f'{"":14s}{"infeasible":>12s}{"clique":>9s}{"empty":>8s}{"tie":>6s}')
        for v in ("shows", "hides", "cannot tell"):
            sub = [r for r in nt if r[vk] == v]
            print(f'{v:14s}' + "".join(f'{sum(r["hw_mode_class"] == k for r in sub):{w}d}'
                                      for k, w in (("infeasible", 12), ("clique", 9), ("empty", 8), ("tie", 6))))
        conf = [r for r in nt if r[vk] != "cannot tell" and r["hw_mode_class"] != "tie"]
        ok = sum((r["hw_mode_class"] == "infeasible") == (r[vk] == "shows") for r in conf)
        print(f"confident verdicts: {len(conf)} of {len(nt)} jobs; correct {ok} of {len(conf)}")
    y = [(r["p_show"], r["p_show_no_noise"], r["hw_mode_class"] == "infeasible") for r in nt if r["hw_mode_class"] != "tie"]
    b1 = sum((a - t) ** 2 for a, _, t in y) / len(y)
    b0 = sum((a - t) ** 2 for _, a, t in y) / len(y)
    print(f"\nBrier score of p_show against 'hardware mode infeasible' ({len(y)} jobs): with the noise estimate {b1:.3f}, "
          f"shot noise only {b0:.3f}")
    print("\nby penalty status (with the noise estimate):")
    for pw in (True, False):
        sub = [r for r in nt if r["penalty_wrong"] == pw]
        txt = ", ".join(f'{v} {sum(r["verdict"] == v for r in sub)}' for v in ("shows", "hides", "cannot tell"))
        conf = [r for r in sub if r["agrees"] is not None]
        print(f'  penalty {"wrong" if pw else "sufficient"}: {len(sub)} jobs; {txt}; '
              f'confident and correct {sum(bool(r["agrees"]) for r in conf)} of {len(conf)}')
    circuits = {}
    for r in nt:
        circuits.setdefault(r["circuit"], []).append(r)
    conf = {k: v for k, v in circuits.items() if v[0]["verdict"] != "cannot tell"}
    full = sum(all(bool(r["agrees"]) for r in v if r["agrees"] is not None) for v in conf.values())
    print(f"\nby circuit (the runs of one circuit are not independent tests): {len(circuits)} circuits, "
          f"{len(conf)} with a confident verdict; every run agrees in {full} of {len(conf)}; "
          f"{len(circuits) - len(conf)} cannot tell")
    print("\nby experiment (with the noise estimate):")
    for e in dict.fromkeys(r["experiment"] for r in nt):
        sub = [r for r in nt if r["experiment"] == e]
        conf = [r for r in sub if r["agrees"] is not None]
        print(f'  {e:20s} {len(sub):3d} jobs; confident {len(conf):3d}, correct {sum(bool(r["agrees"]) for r in conf):3d}; '
              f'cannot tell {sum(r["verdict"] == "cannot tell" for r in sub):3d}')


if __name__ == "__main__":
    if "--validate" in sys.argv:
        rest = [a for a in sys.argv[1:] if a != "--validate"]
        here = os.path.dirname(os.path.abspath(__file__))
        validate(rest[0] if rest else os.path.join(os.path.dirname(here), "data"))
    elif len(sys.argv) > 1:
        case = json.load(open(sys.argv[1]))
        n = len(case["weights"])
        F = fidelity(n, case.get("cz", 0), case.get("cz_error", 0.0), case.get("readout_error", 0.0))
        report(check(case["weights"], case["nonedges"], case["P"], case["gammas"], case["betas"],
                     shots=case.get("shots", 4096), F=F))
    else:
        print(__doc__)
