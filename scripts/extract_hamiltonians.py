"""
extract_hamiltonians.py  --  recover the executed instance from the submitted circuits

Run inside qpyenv after pull_job_records.py. For every job whose PUB circuit is
retrievable:

  11-qubit (monolithic, p=1):
      statevector of the reduced circuit  ->  scan beta so |amp| is uniform after
      undoing the mixer  ->  phases = -gamma*E(x) mod 2pi  ->  node weights
      (relative), edge/non-edge classification, argmin state.
  3-qubit (subproblem, p=3):
      IDEAL noiseless distribution of the reduced circuit in clbit order
      (exact, no fitting): which single-assignment state the circuit was
      designed to concentrate on, to compare with the hardware counts.
      The old unconstrained Hamiltonian fit was unreliable (5 Sep 2026): its
      weights, penalty and angles traded scale freely. FIT_SUBPROBLEMS=1 now
      runs the any-depth reading below instead.
  1-qubit: recorded as trivial.

Any-depth reading (added 22 Dec 2026), for circuits of up to 8 measured qubits:
  python extract_hamiltonians.py --layers
      pulls one submitted circuit per three-qubit circuit of the July and
      September ledgers, reads its depth, per-layer angles, relative weights,
      non-edges and P / w_max from the full unitary (analyse_layers), compares
      the September readings with the ledgers' known instances and, for July,
      tests the two penalty scopings the record leaves open. Writes
      layer_readings.json. Reads job inputs only; spends no QPU time.
  python extract_hamiltonians.py --synthetic
      offline test, no IBM account needed: transpiles the September ledger
      circuits and July-like circuits for fake Marrakesh and Fez backends
      (optimization level 3, seed 2026, as executed), reads them back and
      prints the recovery errors. Writes layer_synthetic_test.json.

Bitstring convention: same as get_counts() (classical bit n-1 leftmost), so the
argmin printed here is directly comparable to the JSON's "01010001000".

Writes extracted_hamiltonians.json and prints a summary. Nothing is modified
on the IBM side.
"""
import json, sys, os, itertools
import numpy as np
from scipy.optimize import least_squares

from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector, Operator
from qiskit_ibm_runtime import QiskitRuntimeService

OUT = "extracted_hamiltonians.json"


# ----------------------------------------------------------------------------
def reduce_circuit(circ):
    """Keep only qubits that carry gates; return (reduced circuit without
    measurements, list mapping clbit index -> reduced qubit index)."""
    active = []
    meas_map = {}
    for inst in circ.data:
        name = inst.operation.name
        qs = [circ.find_bit(q).index for q in inst.qubits]
        if name == "barrier":
            continue
        if name == "measure":
            c = circ.find_bit(inst.clbits[0]).index
            meas_map[c] = qs[0]
            continue
        for q in qs:
            if q not in active:
                active.append(q)
    active = sorted(active)
    idx = {q: i for i, q in enumerate(active)}
    red = QuantumCircuit(len(active))
    for inst in circ.data:
        name = inst.operation.name
        if name in ("barrier", "measure"):
            continue
        qs = [idx[circ.find_bit(q).index] for q in inst.qubits]
        red.append(inst.operation, qs)
    n_cl = len(meas_map)
    cl2red = [idx[meas_map[c]] for c in range(n_cl)]
    red.phys2red = idx
    return red, cl2red


def permute_to_clbit_order(vec_or_mat, cl2red, n):
    """Reorder a statevector (or unitary, on the output side) so that qubit k
    (little-endian) is the qubit measured into classical bit k."""
    # build permutation of basis indices
    perm = np.zeros(2 ** n, dtype=int)
    for src in range(2 ** n):
        bits = [(src >> r) & 1 for r in range(n)]  # reduced-qubit little endian
        dst = 0
        for k, r in enumerate(cl2red):
            dst |= bits[r] << k
        perm[dst] = src
    if vec_or_mat.ndim == 1:
        return vec_or_mat[perm]
    return vec_or_mat[perm, :]


def bitstr(x, n):
    return format(x, f"0{n}b")  # clbit n-1 leftmost, matches get_counts


# ----------------------------------------------------------------------------
def analyse_monolithic(red, cl2red):
    n = red.num_qubits
    psi = Statevector(red).data
    psi = permute_to_clbit_order(psi, cl2red, n)

    def undo_mixer(beta):
        c, s = np.cos(beta), np.sin(beta)
        rx_dag = np.array([[c, 1j * s], [1j * s, c]])  # Rx(-2beta)
        v = psi.reshape([2] * n)
        for q in range(n):
            v = np.moveaxis(np.tensordot(rx_dag, v, axes=([1], [n - 1 - q])), 0, n - 1 - q)
        return v.reshape(-1)

    # The uniformity condition has TWO exact minima per period, beta0 and beta0 - pi/2 (10 Oct 2026):
    # undoing with the wrong one equals applying X to every qubit and reads the phases of the
    # bit-complemented Hamiltonian C(x-bar) = const + sum_i (w_i - P d_i) x_i + P sum_NE x_i x_j,
    # itself a QUBO on the same non-edges. Both candidates are kept; the reading is selected by
    # membership of the 30-point grid -pi/2 + k pi/29 that the July angles were drawn from
    # (pi/2 is not a multiple of pi/29, so only one candidate can lie on it).
    betas = np.linspace(0, np.pi, 3601)
    spread = np.array([np.std(np.abs(undo_mixer(b))) for b in betas])
    thr = 0.05 * float(spread.max())
    idx = [i for i in range(len(betas)) if spread[i] < thr and spread[i] <= spread[max(i - 1, 0)] and spread[i] <= spread[min(i + 1, len(betas) - 1)]]
    modpi = lambda b: (b + np.pi / 2) % np.pi - np.pi / 2  # noqa
    cands = []
    for i in idx:
        bf = np.linspace(betas[i] - 0.002, betas[i] + 0.002, 401)
        b = float(bf[int(np.argmin([np.std(np.abs(undo_mixer(x))) for x in bf]))])
        if any(abs(modpi(b - c)) < 0.01 for c in cands):
            continue
        cands.append(b)
    grid30 = [-np.pi / 2 + k * np.pi / 29 for k in range(30)]
    gdist = {b: min(abs(modpi(b - g)) for g in grid30) for b in cands}
    beta = min(cands, key=lambda b: gdist[b])
    beta_candidates = [{"beta": float(modpi(b)), "grid30_distance": float(gdist[b]), "selected": b == beta} for b in cands]
    phi = undo_mixer(beta)
    uniformity = float(np.std(np.abs(phi)) / np.mean(np.abs(phi)))

    theta = -np.angle(phi)               # = gamma*E(x) + const  (mod 2pi)
    theta = theta - theta[0]
    single = {i: float(np.angle(np.exp(1j * theta[1 << i]))) for i in range(n)}
    pair = {}
    for i, j in itertools.combinations(range(n), 2):
        d = theta[(1 << i) | (1 << j)] - single[i] - single[j]
        pair[(i, j)] = float(np.angle(np.exp(1j * d)))
    # classify pairs: edges ~0, non-edges ~ gamma*P (common value)
    vals = np.array(list(pair.values()))
    edges, nonedges = [], []
    for (i, j), v in pair.items():
        (edges if abs(v) < 0.05 else nonedges).append((i, j))
    ne_vals = [pair[e] for e in nonedges]
    gammaP = float(np.median(ne_vals)) if ne_vals else 0.0
    gammaP_spread = float(np.std(ne_vals)) if ne_vals else 0.0
    # weights: single-bit phase = gamma*(-w_i)  -> w_i proportional to -single
    gw = {i: -single[i] for i in range(n)}
    wmax = max(abs(v) for v in gw.values())
    w_rel = {i: gw[i] / wmax for i in range(n)}
    # argmin over valid (non-empty) states using recovered structure
    best, bestE = None, None
    valid = 0
    for x in range(1, 2 ** n):
        bits = [(x >> i) & 1 for i in range(n)]
        if any(bits[i] and bits[j] for (i, j) in nonedges):
            continue
        valid += 1
        E = -sum(gw[i] * bits[i] for i in range(n))
        if bestE is None or E < bestE:
            best, bestE = x, E
    return {"beta": float(beta), "uniformity": uniformity, "beta_candidates": beta_candidates,
            "n_edges": len(edges), "n_nonedges": len(nonedges),
            "edges": edges, "nonedges": nonedges,
            "gammaP": gammaP, "gammaP_spread": gammaP_spread,
            "gamma_w": gw, "w_relative": w_rel,
            "valid_nonempty_cliques": valid,
            "argmin_bits": bitstr(best, n), "argmin_gamma_weight": float(-bestE)}


# ----------------------------------------------------------------------------
def perm_matrix(order, n):
    """Basis permutation: bit k of the output index is bit order[k] of the input index."""
    Pm = np.zeros((2 ** n, 2 ** n))
    for src in range(2 ** n):
        Pm[sum(((src >> order[k]) & 1) << k for k in range(n)), src] = 1
    return Pm


def analyse_layers(red, cl2red, in_order=None, max_p=4, starts=(40, 40, 200, 200), enough=6, tol=1e-7, seed=0,
                   depth_hint=None, hint_starts=400, below_hint_starts=60):
    """Any-depth reading of a small QAOA circuit from its full unitary (added 22 Dec 2026).

    Model, in clbit order on the output and virtual-qubit order on the input:
        U = Z(zeta) . prod_{l=p..1} [ Rx(2 beta_l)^n . D(gamma_l f) ] . H^n,
        f(x) = (sum_i a_i x_i + sum_{i<j} b_ij x_i x_j) / |(a, b)|,   D(g) = diag(exp(-i g(x))).
    With E(x) = -sum w x + P sum_NE x x the cost layer is exp(-i gamma_l E): f is E up to a factor, so a_i is
    proportional to -w_i and b_ij to P on non-edges (0 on edges), and the instance is read in relative units
    (w_max = 1): w_i / w_max = a_i / a_k with k the largest |a_i|, P / w_max = -b_ij / a_k, and gamma_l rescaled to
    those units. Normalising f inside the model leaves the angles O(1) at every layer (a ratio parametrisation does
    not when gamma_1 is small). Z(zeta), single-qubit Z rotations before the measurements, is fitted only if no
    depth is reproduced without it: at depth one it is not identifiable (beta -> -beta with every a_i shifted by pi
    gives the same unitary up to such rotations).

    Assumptions, each a property of the circuits in this repository: a Hadamard on every qubit first; one mixer
    Rx(2 beta) on every qubit per layer; a diagonal cost with at most pairwise terms, the same up to a factor in
    every layer. beta is defined modulo pi. The input order comes from the circuit's layout when stored, otherwise
    every order is tried. The smallest depth whose fit reaches `tol` (Frobenius norm of the phase-aligned
    difference, relative to that of U) is reported, with the spread of the readings over all exact fits found
    (up to `enough` per depth), so a reading that is not unique says so. A random-start search can miss the true
    depth and land one layer higher, where a redundant layer (beta = 0 or gamma = 0) also fits exactly; so every
    exact fit is then pushed down a layer, by deleting each layer in turn (alone, or merging its gamma into the next
    layer's or its beta into the previous one's) and refitting from there, until no lower depth fits. One layer too
    deep, a fit can also reproduce the circuit with a different instance, so a reading is trusted only at the
    smallest depth that fits. When the designed depth is known (`depth_hint`, as for every executed circuit here),
    it is searched first and harder, and every smaller depth is then checked so the reading is the minimal one."""
    n = red.num_qubits
    if n > 8 or len(cl2red) != n:
        return {"error": f"any-depth reading needs every active qubit measured and at most 8 of them "
                         f"({n} active, {len(cl2red)} measured)"}
    N = 2 ** n
    U = Operator(red).data
    Pout = perm_matrix(cl2red, n)
    xs = ((np.arange(N)[:, None] >> np.arange(n)) & 1).astype(float)
    pairs = list(itertools.combinations(range(n), 2))
    m = len(pairs)
    Q = np.stack([xs[:, i] * xs[:, j] for i, j in pairs], axis=1) if m else np.zeros((N, 0))
    H1 = np.array([[1, 1], [1, -1]]) / np.sqrt(2)

    def kron_all(ms):
        out = np.array([[1.0 + 0j]])
        for mm in ms:
            out = np.kron(mm, out)
        return out

    Hn = kron_all([H1] * n)
    zbits = 1 - 2 * xs                      # Z eigenvalue of each qubit in each basis state

    def unpack(th, p, with_z):
        v = th[:n + m]
        g = th[n + m:n + m + p]
        be = th[n + m + p:n + m + 2 * p]
        zeta = th[n + m + 2 * p:] if with_z else np.zeros(n)
        return v, g, be, zeta

    def model(th, p, with_z):
        v, g, be, zeta = unpack(th, p, with_z)
        f = (xs @ v[:n] + Q @ v[n:]) / max(np.linalg.norm(v), 1e-12)
        M = Hn.astype(complex)
        for l in range(p):
            cb, sb = np.cos(be[l]), np.sin(be[l])
            M = kron_all([np.array([[cb, -1j * sb], [-1j * sb, cb]])] * n) @ (np.exp(-1j * g[l] * f)[:, None] * M)
        return np.exp(-0.5j * (zbits @ zeta))[:, None] * M

    def resid(M, T):
        ph = np.vdot(M.ravel(), T.ravel())
        ph = ph / abs(ph) if abs(ph) > 1e-12 else 1.0
        d = (M * ph - T).ravel()
        return np.concatenate([d.real, d.imag])

    def read(th, p, with_z):
        v, g, be, _ = unpack(th, p, with_z)
        a, b = v[:n], v[n:]
        k = int(np.argmax(np.abs(a)))
        kappa = -a[k] / np.linalg.norm(v)       # f = kappa * E in units where w_max = 1
        b_rel = b / (-a[k])
        ne = [pairs[i] for i in range(m) if abs(b_rel[i]) > 0.05]
        vals = [b_rel[pairs.index(e)] for e in ne]
        return {"depth": p, "w_relative": [float(x) for x in a / a[k]],
                "nonedges": [list(e) for e in ne],
                "P_over_wmax": float(np.median(vals)) if vals else 0.0,
                "P_spread": float(np.ptp(vals)) if vals else 0.0,
                "edge_coefficient_max": float(max([abs(b_rel[i]) for i in range(m) if pairs[i] not in ne], default=0.0)),
                "gammas": [float(x) for x in np.asarray(g) * kappa],
                "betas": [float((x + np.pi / 2) % np.pi - np.pi / 2) for x in be],
                "final_z_rotations_fitted": with_z}

    rng = np.random.default_rng(seed)
    orders = [list(in_order)] if in_order is not None else [list(o) for o in itertools.permutations(range(n))]
    best = [np.inf]

    def search(p, with_z, n_starts):
        out = []
        for order in orders:
            T = Pout @ U @ perm_matrix(order, n).T
            found = 0
            for _ in range(n_starts):
                th0 = np.r_[rng.normal(0, 1, n + m), rng.uniform(-np.pi, np.pi, p),
                            rng.uniform(-np.pi / 2, np.pi / 2, p), np.zeros(n if with_z else 0)]
                r = least_squares(lambda th: resid(model(th, p, with_z), T), th0, xtol=1e-15, ftol=1e-15,
                                  gtol=1e-15, max_nfev=3000)
                res = float(np.linalg.norm(r.fun) / np.sqrt(N))
                best[0] = min(best[0], res)
                if res < tol:
                    out.append((res, read(r.x, p, with_z), order, r.x.copy()))
                    found += 1
                    if found >= enough:
                        break
        return out

    depths = list(range(1, max_p + 1))
    if depth_hint:
        depths = [depth_hint] + [q for q in depths if q > depth_hint]
    sols, depth, below_hint_checked = [], None, []
    for with_z in (False, True):
        for p in depths:
            sols = search(p, with_z, hint_starts if p == depth_hint else starts[min(p, len(starts)) - 1])
            if sols:
                depth = p
                break
        if sols:
            break
    if not sols:
        return {"error": f"no depth up to {max_p} reproduces the circuit", "best_residual": best[0]}
    if depth_hint and depth == depth_hint:
        for q in range(depth_hint - 1, 0, -1):
            below_hint_checked.append(q)
            low = search(q, with_z, below_hint_starts)
            if not low:
                break
            sols, depth = low, q
    descended = 0
    while depth > 1:
        lower = []
        for res, _, order, x in sorted(sols, key=lambda t: t[0])[:3]:
            v, g, be, zeta = unpack(x, depth, with_z)
            T = Pout @ U @ perm_matrix(order, n).T
            for l in range(depth):
                for variant in ("drop", "gamma into next", "beta into previous"):
                    g2, b2 = list(np.delete(g, l)), list(np.delete(be, l))
                    if variant == "gamma into next":
                        if l + 1 >= depth:
                            continue
                        g2[l] = g[l] + g[l + 1]
                    if variant == "beta into previous":
                        if l == 0:
                            continue
                        b2[l - 1] = be[l - 1] + be[l]
                    th0 = np.r_[v, g2, b2, zeta if with_z else np.zeros(0)]
                    r = least_squares(lambda th: resid(model(th, depth - 1, with_z), T), th0, xtol=1e-15, ftol=1e-15,
                                      gtol=1e-15, max_nfev=3000)
                    res2 = float(np.linalg.norm(r.fun) / np.sqrt(N))
                    if res2 < tol:
                        lower.append((res2, read(r.x, depth - 1, with_z), order, r.x.copy()))
        if not lower:
            break
        sols, depth, descended = lower, depth - 1, descended + 1
    res0, r0, order0, _ = min(sols, key=lambda t: t[0])
    spread = {"w_relative": max(float(np.max(np.abs(np.subtract(r["w_relative"], r0["w_relative"])))) for _, r, _, _ in sols),
              "P_over_wmax": max(abs(r["P_over_wmax"] - r0["P_over_wmax"]) for _, r, _, _ in sols),
              "gammas": max(float(np.max(np.abs(np.subtract(r["gammas"], r0["gammas"])))) for _, r, _, _ in sols),
              "betas": max(float(np.max(np.abs(np.angle(np.exp(2j * np.subtract(r["betas"], r0["betas"]))) / 2)))
                           for _, r, _, _ in sols),
              "nonedge_sets": len({json.dumps(r["nonedges"]) for _, r, _, _ in sols}),
              "input_orders": len({json.dumps(o) for _, _, o, _ in sols})}
    return {**r0, "residual": res0, "input_order": order0, "n_exact_fits": len(sols), "layers_removed_by_descent": descended,
            "depth_hint": depth_hint, "smaller_depths_checked": below_hint_checked,
            "spread_over_exact_fits": spread,
            "unique": spread["w_relative"] < 1e-5 and spread["P_over_wmax"] < 1e-5 and spread["gammas"] < 1e-5
            and spread["betas"] < 1e-5 and spread["nonedge_sets"] == 1 and spread["input_orders"] == 1,
            "assumptions": "H first; Rx(2 beta) mixer on every qubit; pairwise diagonal cost, same up to a factor in every "
                           "layer; beta mod pi; final Z rotations only if needed; input order " +
                           ("from the stored layout" if in_order is not None else "searched over all orders")}


def analyse_subproblem(red, cl2red, in_order=None):
    """Kept for FIT_SUBPROBLEMS=1: now the any-depth reading above."""
    return analyse_layers(red, cl2red, in_order)


def noiseless_distribution(red, cl2red):
    """Ideal statevector probabilities of the reduced circuit in clbit order:
    what the circuit was designed to concentrate on."""
    n = red.num_qubits
    psi = permute_to_clbit_order(Statevector(red).data, cl2red, n)
    pr = np.abs(psi) ** 2
    probs = {bitstr(x, n): float(pr[x]) for x in range(2 ** n)}
    singles = {bitstr(1 << k, n): float(pr[1 << k]) for k in range(n)}
    return {"probs": probs, "single_assignment_probs": singles,
            "most_probable_single": max(singles, key=singles.get),
            "valid_fraction_ideal": float(pr[0] + sum(singles.values()))}


def initial_order(circ, cl2red, red_active_map):
    """Reduced-qubit index of virtual qubit k at the INPUT, from the stored
    initial layout. Returns None if the layout is not available."""
    try:
        lay = circ.layout
        init = lay.initial_index_layout(filter_ancillas=True)  # virtual k -> physical
        return [red_active_map[init[k]] for k in range(len(cl2red))]
    except Exception:
        return None


# ----------------------------------------------------------------------------
def main():
    rec = json.load(open("job_records.json"))["jobs"]
    service = QiskitRuntimeService()
    out = {}
    for jid, r in rec.items():
        if "error" in r and "counts" not in r:
            continue
        try:
            job = service.job(jid)
            circ = job.inputs["pubs"][0][0]
        except Exception as e:  # noqa
            out[jid] = {"error": f"no PUB circuit: {e}"}
            continue
        red, cl2red = reduce_circuit(circ)
        n = red.num_qubits
        entry = {"backend": r.get("backend"), "created": r.get("created"),
                 "n_qubits": n, "depth": red.depth(), "ops": dict(red.count_ops())}
        try:
            if n == 11:
                entry["monolithic"] = analyse_monolithic(red, cl2red)
            elif n == 3:
                entry["ideal"] = noiseless_distribution(red, cl2red)
                if os.environ.get("FIT_SUBPROBLEMS") == "1":
                    io = initial_order(circ, cl2red, red.phys2red)
                    entry["subproblem"] = analyse_subproblem(red, cl2red, io)
                else:
                    entry["subproblem"] = {"note": "Hamiltonian fit disabled: the nonlinear fit was shown unreliable on synthetic data (5 Sep 2026). Set FIT_SUBPROBLEMS=1 to attempt it; trust only residual < 1e-6."}
            else:
                entry["trivial"] = True
        except Exception as e:  # noqa
            entry["error"] = f"analysis failed: {e}"
        out[jid] = entry
        print(jid, entry.get("backend"), f"n={n}",
              entry.get("monolithic", {}).get("argmin_bits", ""),
              entry.get("monolithic", {}).get("n_edges", ""),
              entry.get("monolithic", {}).get("n_nonedges", ""),
              entry.get("ideal", {}).get("most_probable_single", ""),
              {k: round(v, 3) for k, v in entry.get("ideal", {}).get("single_assignment_probs", {}).items()},
              [round(v, 3) for v in entry.get("subproblem", {}).get("w_fitted", [])],
              entry.get("subproblem", {}).get("fit_residual", ""),
              entry.get("error", ""))
    json.dump(out, open(OUT, "w"), indent=1)
    print("written", OUT)


# ----------------------------------------------------------------------------
# any-depth readings of the three-qubit circuits: September ledgers (known instances) and July (unknown scoping)
GROUPS = {"2bm2": {"P38": [0], "P75": [1], "P76": [2, 3, 4], "P79": [5, 6, 7], "P85": [8, 9, 10]},
          "1hsg": {"P136": [0], "P139": [1, 2, 3], "P147": [4], "P51": [5, 6, 7], "P52": [8, 9, 10]}}
TARGET_JOB = {"2bm2": "d95ti2otcv6s73dj4f7g", "1hsg": "d96imekqp3as739qlehg"}


def target_weights(t):
    m = json.load(open(OUT))[TARGET_JOB[t]]["monolithic"]
    return np.array([m["w_relative"][str(i)] for i in range(11)])


def ledger_cases(rederive=False):
    """The September three-qubit circuits with their known instances (bit k <-> node group[k]). The corrected-arm
    angles were not stored; with rederive=True they are re-derived with the executed optimiser, which a newer SciPy
    need not bring to the same optimum, so they serve to build test circuits but not as the executed truth."""
    from corrected_penalty_arm import optimise_p3
    cases = []
    d = json.load(open("depth_penalty_sweep.json"))
    for c in d["cases"]:
        jobs = [j["job_id"] for j in d["jobs"] if (j["group"], j["penalty_factor"], j["p"]) == (c["group"], c["penalty_factor"], c["p"])]
        cases.append(dict(name=f"sweep {c['group']} P={c['penalty_factor']} p={c['p']}", target="2bm2", backend=d["backend"],
                          w=list(c["weights"]), P=c["P"], gammas=list(c["gammas"]), betas=list(c["betas"]), jobs=jobs))
    for f in ("corrected_penalty_arm_executed.json", "corrected_penalty_arm_1hsg-subs.json"):
        d = json.load(open(f))
        for arm in sorted({j["arm"] for j in d["jobs"] if j["arm"].startswith("sub_p3")}):
            js = [j for j in d["jobs"] if j["arm"] == arm]
            t, g = js[0]["target"], arm.split("_")[-1]
            T = d["targets"][t]
            subs = T["subproblems"] if isinstance(T["subproblems"], dict) else json.loads(T["subproblems"])
            w3 = np.array(subs[g]["weights"])
            g3, b3 = optimise_p3(w3, T["P"])[:2] if rederive else (None, None)
            cases.append(dict(name=f"corrected {t} {g} p=3", target=t, backend=js[0]["backend"], w=list(w3), P=T["P"],
                              gammas=None if g3 is None else list(g3), betas=None if b3 is None else list(b3), depth=3,
                              jobs=[j["job_id"] for j in js]))
    return cases


def compare(reading, w, P, gammas, betas, depth=None):
    """Errors of a reading against a known instance, in the reading's units (w_max of the circuit = 1)."""
    if "error" in reading:
        return {"error": reading["error"]}
    w = np.asarray(w, float)
    wm = float(np.max(np.abs(w)))
    ne_true = [list(e) for e in itertools.combinations(range(len(w)), 2)]   # every pair of a group is a non-edge
    depth = depth or len(gammas)
    known = gammas is not None and reading["depth"] == depth
    db = np.angle(np.exp(2j * (np.asarray(reading["betas"]) - np.asarray(betas)))) / 2 if known else None
    return {"depth_true": depth, "depth_read": reading["depth"],
            "w_error": float(np.max(np.abs(np.asarray(reading["w_relative"]) - w / wm))),
            "P_over_wmax_true": P / wm, "P_error": abs(reading["P_over_wmax"] - P / wm),
            "nonedges_exact": sorted(reading["nonedges"]) == ne_true,
            "gamma_error": float(np.max(np.abs(np.asarray(reading["gammas"]) - np.asarray(gammas) * wm))) if known else None,
            "beta_error_mod_pi": float(np.max(np.abs(db))) if known else None}


def july_scoping(reading, t, g):
    """Which penalty scoping the July subproblem circuit carries: P = 0.5 of the global or of the group's max weight.
    The reading is in units of the circuit's own largest weight; its weights are matched to the group's by value,
    since the July bit-to-node assignment was not recorded."""
    if "error" in reading:
        return {"error": reading["error"]}
    wg = target_weights(t)[GROUPS[t][g]]
    wmax = float(wg.max())
    match = float(np.max(np.abs(np.sort(reading["w_relative"]) - np.sort(wg / wmax))))
    hyp = {"global": 0.5 / wmax, "subproblem": 0.5}
    near = min(hyp, key=lambda k: abs(reading["P_over_wmax"] - hyp[k]))
    return {"weights_match_group_by_value": match, "P_over_wmax_read": reading["P_over_wmax"],
            "P_over_wmax_if_global_max": hyp["global"], "P_over_wmax_if_group_max": hyp["subproblem"],
            "nearer": near, "distance_to_nearer": abs(reading["P_over_wmax"] - hyp[near]),
            "distance_to_other": abs(reading["P_over_wmax"] - hyp["subproblem" if near == "global" else "global"])}


def layers_main():
    service = QiskitRuntimeService()
    out = {"built": __import__("datetime").datetime.now().isoformat(timespec="seconds"), "july": [], "september": []}
    jr = json.load(open("job_records.json"))["jobs"]
    seen = set()
    for jid, r in jr.items():
        if r.get("n_qubits") != 3:
            continue
        t = "1hsg" if "1hsg" in r["tag"] else "2bm2"
        g = r["tag"].split("/")[-1]
        if (t, g) in seen:
            continue
        seen.add((t, g))
        circ = service.job(jid).inputs["pubs"][0][0]
        red, cl2red = reduce_circuit(circ)
        rd = analyse_layers(red, cl2red, initial_order(circ, cl2red, red.phys2red), depth_hint=3)   # July subproblems: p = 3
        sc = july_scoping(rd, t, g)
        out["july"].append({"job": jid, "target": t, "group": g, "reading": rd, "scoping": sc})
        print(f"July {t} {g}: depth {rd.get('depth')}, residual {rd.get('residual', rd.get('best_residual'))}, "
              f"P/w_max {sc.get('P_over_wmax_read')}, nearer {sc.get('nearer')} "
              f"(global {sc.get('P_over_wmax_if_global_max')}, group {sc.get('P_over_wmax_if_group_max')})")
    for c in ledger_cases():
        jid = c["jobs"][0]
        circ = service.job(jid).inputs["pubs"][0][0]
        red, cl2red = reduce_circuit(circ)
        rd = analyse_layers(red, cl2red, initial_order(circ, cl2red, red.phys2red),
                            depth_hint=c.get("depth") or len(c["gammas"]))
        cmp_ = compare(rd, c["w"], c["P"], c["gammas"], c["betas"], c.get("depth"))
        out["september"].append({"job": jid, "case": c["name"], "reading": rd, "against_ledger": cmp_})
        print(f"{c['name']:28s} {cmp_}")
    json.dump(out, open("layer_readings.json", "w"), indent=1)
    print("written layer_readings.json")


def synthetic_main(seed=7):
    """Offline test of analyse_layers on circuits transpiled here as the executed ones were."""
    from qiskit import transpile
    from qiskit_ibm_runtime.fake_provider import FakeFez, FakeMarrakesh
    from corrected_penalty_arm import qaoa_circuit, SEED_TRANSPILER
    backends = {"ibm_marrakesh": FakeMarrakesh(), "ibm_fez": FakeFez()}
    cases = ledger_cases(rederive=True)
    rng = np.random.default_rng(seed)
    for t, gs in (("2bm2", ("P76", "P79", "P85")), ("1hsg", ("P139", "P51", "P52"))):
        W = target_weights(t)
        for g in gs:
            w3 = W[GROUPS[t][g]]
            gam, bet = rng.uniform(-1.5, 1.5, 3), rng.uniform(-1.5, 1.5, 3)
            for scope, P in (("global max", 0.5), ("group max", 0.5 * float(w3.max()))):
                cases.append(dict(name=f"July-like {t} {g} P=0.5x{scope}", target=t,
                                  backend="ibm_marrakesh" if t == "2bm2" else "ibm_fez", w=list(w3), P=P,
                                  gammas=list(gam), betas=list(bet), jobs=[]))
    rows = []
    for c in cases:
        qc = qaoa_circuit(3, np.array(c["w"]), c["P"], list(itertools.combinations(range(3), 2)), c["gammas"], c["betas"])
        isa = transpile(qc, backend=backends[c["backend"]], optimization_level=3, seed_transpiler=SEED_TRANSPILER)
        red, cl2red = reduce_circuit(isa)
        io = initial_order(isa, cl2red, red.phys2red)
        rd = analyse_layers(red, cl2red, io, depth_hint=len(c["gammas"]))
        cmp_ = compare(rd, c["w"], c["P"], c["gammas"], c["betas"])
        rows.append({"case": c["name"], "cz": dict(isa.count_ops()).get("cz", 0), "layout_used": io is not None,
                     "reading": rd, "against_truth": cmp_})
        print(f"{c['name']:40s} cz {rows[-1]['cz']:3d} depth {cmp_.get('depth_read')}/{cmp_.get('depth_true')} "
              f"res {rd.get('residual', rd.get('best_residual')):.1e} unique {rd.get('unique')} "
              f"w {cmp_.get('w_error', float('nan')):.1e} P {cmp_.get('P_error', float('nan')):.1e} "
              f"NE {cmp_.get('nonedges_exact')} gamma {cmp_.get('gamma_error')} beta {cmp_.get('beta_error_mod_pi')}")
    json.dump(rows, open("layer_synthetic_test.json", "w"), indent=1, default=float)
    ok = [r for r in rows if "error" not in r["against_truth"]]
    print(f"\n{len(ok)} of {len(rows)} circuits read; depth right in "
          f"{sum(r['against_truth']['depth_read'] == r['against_truth']['depth_true'] for r in ok)}; "
          f"largest errors: w {max(r['against_truth']['w_error'] for r in ok):.1e}, "
          f"P/w_max {max(r['against_truth']['P_error'] for r in ok):.1e}; "
          f"non-edges exact in {sum(r['against_truth']['nonedges_exact'] for r in ok)}; "
          f"unique in {sum(bool(r['reading'].get('unique')) for r in ok)}")
    print("written layer_synthetic_test.json")
    return rows


if __name__ == "__main__":
    if "--layers" in sys.argv:
        layers_main()
    elif "--synthetic" in sys.argv:
        synthetic_main()
    else:
        main()
