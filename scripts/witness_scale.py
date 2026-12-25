"""Where the cost witness fails as the instance grows: depth one, up to about 22 qubits.

Same penalty QUBO, weights and grid rule as scripts/load_law.py (closed-form expected cost, exact output distribution at
the chosen angles). Families: conflict graphs with a fixed number of conflicts per node (2 or 3; the load stays fixed as
n grows) and Bernoulli conflict graphs at a fixed conflict probability (0.35 or 0.65; the load grows with n). For each
case the script records p(L), the probability on strings whose cost lies below the best feasible cost, |L| / 2^n, the
number of conflicts, the mode's class and probability, and whether the ground state is infeasible. Detection chances for
any shot count and fidelity follow from these: 1 - (1 - (F p(L) + (1 - F) |L| / 2^n))^shots.

    python scripts/witness_scale.py OUT.csv [--sizes 10-22] [--seed 20261225]
"""
import argparse
import csv
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import load_law as ll  # noqa: E402

RATIOS = (0.5, 0.75)


def run_case(w, ne, r):
    n = len(w)
    P = r * float(np.max(w))
    E, xs = ll.energies(w, P, ne)
    infeas = np.zeros(2 ** n, bool)
    for i, j in ne:
        infeas |= (xs[:, i] & xs[:, j]).astype(bool)
    best_feas = float(E[~infeas].min())
    tol = ll.TOL * max(1.0, abs(best_feas))
    gs_inf = bool(E[infeas].min() < best_feas - tol) if infeas.any() else False
    L = infeas & (E < best_feas - tol)
    vals, _ = ll.closed_form_grid(w, P, ne)
    k = int(np.argmin(vals))
    gi, bi = divmod(k, ll.GRID)
    p = np.abs(ll.statevector(E, n, ll.GAM[gi], ll.BET[bi])) ** 2
    top = int(np.argmax(p))
    empty = np.zeros(2 ** n, bool)
    empty[0] = True
    d = np.zeros(n)
    for i, j in ne:
        d[i] += 1; d[j] += 1
    return dict(n=n, r=r, conflicts=len(ne), mean_d=float(d.mean()), gamma=float(ll.GAM[gi]), beta=float(ll.BET[bi]),
                gs_infeasible=gs_inf, pL=float(p[L].sum()), L_size=int(L.sum()), L_frac=float(L.mean()),
                mode_cls=ll.cls_of(top, infeas, empty), mode_prob=float(p[top]),
                expected_cost_check=float(abs(vals[gi, bi] - p @ E)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--data", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"))
    ap.add_argument("--sizes", default="10-22")
    ap.add_argument("--seed", type=int, default=20261225)
    a = ap.parse_args()
    lo, hi = map(int, a.sizes.split("-"))
    wn = ll.docking_pool(a.data)
    fams = [("conflicts", None, 2), ("conflicts", None, 3), ("density", 0.35, None), ("density", 0.65, None)]
    keys = ["family", "q", "d_target", "inst"] + list(run_case(np.array([1.0, 0.6, 0.8]), [(0, 1)], 0.5).keys())
    t0 = time.time()
    with open(a.out, "w", newline="") as fh:
        cw = csv.DictWriter(fh, fieldnames=keys)
        cw.writeheader()
        for n in range(lo, hi + 1):
            per = 20 if n <= 18 else 10
            for fam, q, d in fams:
                if d is not None and (n * d) % 2:
                    continue
                rng = np.random.default_rng([a.seed, n, int(100 * (q or 0)), d or 0])
                for inst in range(per):
                    w = rng.choice(wn, n)
                    ne = ll.bernoulli(rng, n, q) if fam == "density" else ll.regular(rng, n, d)
                    for r in RATIOS:
                        row = dict(family=fam, q=q, d_target=d, inst=inst)
                        row.update(run_case(w, ne, r))
                        cw.writerow(row)
                fh.flush()
            print(f"n={n} done, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
