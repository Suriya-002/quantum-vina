"""witness_gatecounts.py -- transpiled gate counts, depth and duration of every witness-scale circuit, and of the
December witness test's circuits, for the noise model of section 5.

The witness-scale map (scripts/witness_scale.py) modelled each circuit's fidelity with three CZ gates per conflict, an
assumption about routing. This script measures it instead. It regenerates the 780 graphs of witness_scale.py (seed
20261225, sizes 10 to 22, the four conflict families, the generator's conflict order), builds each graph's depth-one
circuit with witness_test.qaoa_circuit at its r = 0.5 grid-rule angles (both ratios share a graph's gates) and
transpiles it for the fake ibm_fez backend of qiskit-ibm-runtime with optimization level 3 and seed_transpiler 2026, the
call used at submission. It records the CZ count, the depth, the depth counted in CZ layers and the scheduled duration
(QuantumCircuit.estimate_duration with the backend's target, final measurement excluded).

With --december it does the same for the 20 runs of the December witness test (data/witness_test_plan.json, both
devices, the plan's conflict order), whose observed witness counts test the noise model.

With --order colour the conflicts of each witness-scale graph are applied in layers of disjoint conflicts (a greedy edge
colouring in the generator's order, colour by colour) instead of in the generator's order; the gates commute, so the
unitary and the conflicts are unchanged, but the transpiled depth and duration fall.

With --paths it measures one path of each length of data/path_scale.csv (20 to 100 nodes; draw 0 of
scripts/path_scale.py, its r = 0.5 grid-rule angles) on both fake devices, with the conflicts applied in path order
(serial, as in the December test) and in two layers (as in the scale test).

    python scripts/witness_gatecounts.py data/witness_gatecounts.csv [--sizes 10-22]
    python scripts/witness_gatecounts.py data/witness_gatecounts_colour.csv --order colour
    python scripts/witness_gatecounts.py data/witness_gatecounts_december.csv --december
    python scripts/witness_gatecounts.py data/path_gatecounts.csv --paths
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import load_law as ll  # noqa: E402
import witness_test as wt  # noqa: E402

FAMS = [("conflicts", None, 2), ("conflicts", None, 3), ("density", 0.35, None), ("density", 0.65, None)]


def measure(qc, be):
    from qiskit import transpile
    isa = transpile(qc, backend=be, optimization_level=3, seed_transpiler=wt.SEED_TRANSPILER)
    ops = isa.count_ops()
    body = isa.remove_final_measurements(inplace=False)
    twoq = body.depth(filter_function=lambda ins: ins.operation.name == "cz")
    return dict(cz=int(ops.get("cz", 0)), depth=int(isa.depth()), cz_depth=int(twoq),
                duration_us=float(body.estimate_duration(be.target, unit="s")) * 1e6)


def colour_order(ne):
    """The conflicts sorted into layers of disjoint conflicts: a greedy edge colouring that gives each conflict, in the
    given order, the smallest colour not yet used at either of its nodes; then colour by colour, in the given order
    within a colour. On a path in path order this is (0,1), (2,3), ... then (1,2), (3,4), ..."""
    used = {}
    tagged = []
    for k, (i, j) in enumerate(ne):
        c = 0
        while c in used.get(i, ()) or c in used.get(j, ()):
            c += 1
        used.setdefault(i, set()).add(c)
        used.setdefault(j, set()).add(c)
        tagged.append((c, k, (i, j)))
    return [e for _, _, e in sorted(tagged)], 1 + max((c for c, _, _ in tagged), default=-1)


def witness_scale_graphs(data, lo, hi, seed=20261225):
    wn = ll.docking_pool(data)
    for n in range(lo, hi + 1):
        per = 20 if n <= 18 else 10
        for fam, q, d in FAMS:
            if d is not None and (n * d) % 2:
                continue
            rng = np.random.default_rng([seed, n, int(100 * (q or 0)), d or 0])
            for inst in range(per):
                w = rng.choice(wn, n)
                ne = ll.bernoulli(rng, n, q) if fam == "density" else ll.regular(rng, n, d)
                yield dict(family=fam, q=q, d_target=d, inst=inst, n=n), w, ne


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--data", default=os.path.join(os.path.dirname(HERE), "data"))
    ap.add_argument("--sizes", default="10-22")
    ap.add_argument("--december", action="store_true")
    ap.add_argument("--paths", action="store_true")
    ap.add_argument("--order", choices=("generator", "colour"), default="generator")
    a = ap.parse_args()
    from qiskit_ibm_runtime.fake_provider import FakeFez, FakeKingston
    import qiskit
    import qiskit_ibm_runtime
    ver = dict(qiskit=qiskit.__version__, qiskit_ibm_runtime=qiskit_ibm_runtime.__version__)
    t0 = time.time()
    rows = []
    if a.december:
        plan = json.load(open(os.path.join(a.data, "witness_test_plan.json")))
        bes = dict(ibm_fez=FakeFez(), ibm_kingston=FakeKingston())
        for g in plan["graphs"]:
            ne = [tuple(e) for e in g["conflicts"]]
            qc = wt.qaoa_circuit(g["n"], g["weights"], g["P"], ne, g["gamma"], g["beta"])
            for dev, be in bes.items():
                rows.append(dict(graph=g["id"], n=g["n"], conflicts=len(ne), device=dev, **measure(qc, be), **ver))
                print(f'{g["id"]:20s} {dev:13s} cz {rows[-1]["cz"]:4d} depth {rows[-1]["depth"]:4d} '
                      f'duration {rows[-1]["duration_us"]:.2f} us', flush=True)
    elif a.paths:
        PS = {}
        with open(os.path.join(a.data, "path_scale.csv"), newline="") as fh:
            for r in csv.DictReader(fh):
                if int(r["draw"]) == 0 and float(r["r"]) == 0.5:
                    PS[int(r["n"])] = (float(r["gamma"]), float(r["beta"]), float(r["P"]))
        wn = ll.docking_pool(a.data)
        bes = dict(ibm_fez=FakeFez(), ibm_kingston=FakeKingston())
        for n in sorted(PS):
            w = np.random.default_rng([20261228, n]).choice(wn, n)          # draw 0 of scripts/path_scale.py
            g, b, P = PS[n]
            if not np.isclose(P, 0.5 * float(np.max(w)), rtol=1e-12):
                sys.exit(f"path of {n} nodes: the regenerated weights do not match path_scale.csv")
            serial = [(i, i + 1) for i in range(n - 1)]
            for order, ne in (("serial", serial), ("two_layers", colour_order(serial)[0])):
                qc = wt.qaoa_circuit(n, w, P, ne, g, b)
                for dev, be in bes.items():
                    rows.append(dict(n=n, conflicts=n - 1, order=order, device=dev, **measure(qc, be), **ver))
                    print(f'path {n:3d} {order:10s} {dev:13s} cz {rows[-1]["cz"]:4d} depth {rows[-1]["depth"]:4d} '
                          f'duration {rows[-1]["duration_us"]:.2f} us, {time.time() - t0:.0f} s', flush=True)
    else:
        lo, hi = map(int, a.sizes.split("-"))
        WS = {}
        with open(os.path.join(a.data, "witness_scale.csv"), newline="") as fh:
            for r in csv.DictReader(fh):
                if float(r["r"]) == 0.5:
                    key = (r["family"], r["q"] or None, r["d_target"] or None, int(r["inst"]), int(r["n"]))
                    WS[key] = (float(r["gamma"]), float(r["beta"]), int(r["conflicts"]))
        be = FakeFez()
        for meta, w, ne in witness_scale_graphs(a.data, lo, hi):
            key = (meta["family"], None if meta["q"] is None else str(meta["q"]),
                   None if meta["d_target"] is None else str(meta["d_target"]), meta["inst"], meta["n"])
            g, b, m = WS[key]
            if m != len(ne):
                sys.exit(f"{key}: {len(ne)} conflicts here, {m} in witness_scale.csv; the graphs do not match")
            layers = None
            if a.order == "colour":
                ne, layers = colour_order(ne)
            qc = wt.qaoa_circuit(meta["n"], w, 0.5 * float(np.max(w)), ne, g, b)
            extra = dict(order=a.order, colour_layers=layers) if a.order == "colour" else {}
            rows.append(dict(**meta, conflicts=len(ne), **extra, device="ibm_fez (fake)", **measure(qc, be), **ver))
            if meta["inst"] == 0:
                print(f'n {meta["n"]:2d} {meta["family"]:9s} q {meta["q"]} d {meta["d_target"]}: cz {rows[-1]["cz"]} '
                      f'({rows[-1]["cz"] / max(1, len(ne)):.2f} per conflict), depth {rows[-1]["depth"]}, '
                      f'{time.time() - t0:.0f} s', flush=True)
    with open(a.out, "w", newline="") as fh:
        w_ = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w_.writeheader()
        w_.writerows(rows)
    print(f"wrote {a.out}: {len(rows)} rows in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
