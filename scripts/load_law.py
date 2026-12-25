"""Depth-one visibility of a too-small penalty against the penalty load, with both witnesses.

For the penalty QUBO C(x) = -sum_i w_i x_i + P sum_{(i,j) conflict} x_i x_j (maximum-weight clique on the non-edges,
equivalently weighted independent set on the conflict graph), with P = r max_i w_i, the depth-one angles are chosen by
the grid rule of the paper (first minimum of the expected cost on a 32 x 32 grid, gamma outer, beta inner), the expected
cost coming from the closed-form depth-one expectation values of Ozaeta, van Dam and McMahon (QST 2022), checked here
against exact simulation. The output distribution at those angles is then computed exactly, and for each case the script
records:
  - whether the ground state is infeasible (strictly: the lowest infeasible cost lies below the lowest feasible cost);
  - the class of the most probable string (the mode witness);
  - p(L), the probability on strings whose cost lies below the best feasible cost (the cost witness), and |L| / 2^n;
  - the class of the string built from the closed-form single-qubit marginals (x_i = 1 where <Z_i> < 0).

    python scripts/load_law.py OUT.csv [--sizes 4-16] [--per 100] [--seed 20261224]
"""
import argparse
import csv
import itertools
import json
import os
import time

import numpy as np

GRID = 32
GAM = np.linspace(-np.pi, np.pi, GRID)
BET = np.linspace(-np.pi / 2, np.pi / 2, GRID)
RATIOS = (0.25, 0.5, 0.75, 0.9)
TOL = 1e-9


# ------------------------------------------------------------------ instances
def docking_pool(data):
    ext = json.load(open(os.path.join(data, "extracted_hamiltonians.json")))
    wn = []
    for jid in ("d95ti2otcv6s73dj4f7g", "d96imekqp3as739qlehg"):
        m = ext[jid]["monolithic"]
        w = np.array([m["w_relative"][str(i)] for i in range(11)], float)
        wn.extend(list(w / w.max()))
    return np.array(wn)


def weights(rng, pool, n, wn):
    if pool == "docking":
        return rng.choice(wn, n)
    if pool == "uniform":
        return rng.uniform(0.0, 1.0, n)
    if pool == "constant":
        return np.ones(n)
    raise ValueError(pool)


def bernoulli(rng, n, q):
    return [(i, j) for i, j in itertools.combinations(range(n), 2) if rng.random() < q]


def regular(rng, n, d):
    """Random d-regular conflict graph: circulant start, then degree-preserving double-edge swaps."""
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


# ------------------------------------------------------------------ depth one
_bits = {}


def bits(n):
    if n not in _bits:
        b = np.arange(2 ** n)
        _bits[n] = ((b[:, None] >> np.arange(n)) & 1).astype(np.int8)
    return _bits[n]


def energies(w, P, ne):
    xs = bits(len(w))
    E = -(xs @ np.asarray(w, float)).astype(float)
    for i, j in ne:
        E = E + P * (xs[:, i] & xs[:, j])
    return E, xs


def ising(w, P, ne):
    n = len(w)
    d = np.zeros(n)
    for i, j in ne:
        d[i] += 1; d[j] += 1
    return np.asarray(w, float) / 2 - P / 4 * d, d


def closed_form_grid(w, P, ne, gam=GAM, bet=BET):
    """<C> on the (gamma, beta) grid and <Z_i> as functions of gamma, from the closed form. Conflicts carry
    J = P/4, so products of cosines reduce to powers of cos(gamma P / 2) and cos(gamma P)."""
    n = len(w)
    h, d = ising(w, P, ne)
    g = gam[:, None]                      # (G, 1)
    s2b, s4b = np.sin(2 * bet)[None, :], np.sin(4 * bet)[None, :]   # (1, B)
    ch = np.cos(g * P / 2)                # cos(2 g J)
    cf = np.cos(g * P)                    # cos(2 g (J + J))
    Zg = np.sin(2 * g * h[None, :]) * ch ** d[None, :]                # (G, n): <Z_i> / sin(2 beta)
    total = (Zg @ h)[:, None] * s2b                                      # sum_i h_i <Z_i>
    nb = [set() for _ in range(n)]
    for i, j in ne:
        nb[i].add(j); nb[j].add(i)
    for u, v in ne:
        c = len(nb[u] & nb[v])
        e = (len(nb[u]) - 1 - c) + (len(nb[v]) - 1 - c)
        t1 = 0.5 * s4b * np.sin(g * P / 2) * (np.cos(2 * g * h[u]) * ch ** (d[u] - 1) + np.cos(2 * g * h[v]) * ch ** (d[v] - 1))
        t2 = 0.5 * s2b ** 2 * (np.cos(2 * g * (h[u] + h[v])) * cf ** c * ch ** e - np.cos(2 * g * (h[u] - h[v])) * ch ** e)
        total = total + (P / 4) * (t1 - t2)
    const = -np.sum(w) / 2 + P / 4 * len(ne)
    return const + total, Zg


def statevector(E, n, g, b):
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


def cls_of(k, infeas, empty):
    return "infeasible" if infeas[k] else ("empty" if empty[k] else "clique")


def case(w, ne, r):
    n = len(w)
    P = r * float(np.max(w))
    E, xs = energies(w, P, ne)
    infeas = np.zeros(2 ** n, bool)
    for i, j in ne:
        infeas |= (xs[:, i] & xs[:, j]).astype(bool)
    empty = xs.sum(1) == 0
    best_feas = float(E[~infeas].min())
    best_inf = float(E[infeas].min()) if infeas.any() else np.inf
    gs_inf = best_inf < best_feas - TOL * max(1.0, abs(best_feas))
    L = infeas & (E < best_feas - TOL * max(1.0, abs(best_feas)))
    vals, Zg = closed_form_grid(w, P, ne)
    k = int(np.argmin(vals))
    gi, bi = divmod(k, GRID)
    g, b = GAM[gi], BET[bi]
    p = np.abs(statevector(E, n, g, b)) ** 2
    top = int(np.argmax(p))
    Z = np.sin(2 * b) * Zg[gi]                                    # closed-form <Z_i> at the chosen angles
    marg = int(sum(1 << i for i in range(n) if Z[i] < 0))         # x_i = 1 where P(x_i = 1) > 1/2
    _, d = ising(w, P, ne)
    return dict(n=n, r=r, gamma=float(g), beta=float(b), expected_cost=float(vals[gi, bi]),
                expected_cost_exact=float(p @ E), gs_infeasible=bool(gs_inf), mode_cls=cls_of(top, infeas, empty),
                mode_prob=float(p[top]), mode_size=int(xs[top].sum()), pL=float(p[L].sum()), L_size=int(L.sum()),
                marg_cls=cls_of(marg, infeas, empty), marg_is_mode=bool(marg == top),
                mean_d=float(d.mean()), max_d=float(d.max()), mean_w_rel=float(np.mean(w) / np.max(w)),
                min_ratio=float(np.min(P * d / np.asarray(w))) if np.all(np.asarray(w) > 0) else np.nan)


# ------------------------------------------------------------------ sweep
def families(n):
    out = [("density", q, None) for q in (0.2, 0.35, 0.5, 0.65)]
    for d in (2, 3, 5):
        if d < n and (n * d) % 2 == 0:
            out.append(("conflicts", None, d))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--data", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"))
    ap.add_argument("--sizes", default="4-16")
    ap.add_argument("--per", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20261224)
    ap.add_argument("--pools", default="docking,uniform,constant")
    a = ap.parse_args()
    lo, hi = map(int, a.sizes.split("-"))
    wn = docking_pool(a.data)
    keys = ["pool", "family", "q", "d_target", "inst"] + list(case(np.array([1.0, 0.5, 0.7]), [(0, 1)], 0.5).keys())
    t0 = time.time()
    with open(a.out, "w", newline="") as fh:
        cw = csv.DictWriter(fh, fieldnames=keys)
        cw.writeheader()
        for n in range(lo, hi + 1):
            for pool in a.pools.split(","):
                for fam, q, d in families(n):
                    # one stream per (n, pool, family) so that any cell can be redrawn alone
                    rng = np.random.default_rng([a.seed, n, ["docking", "uniform", "constant"].index(pool),
                                                 int(100 * (q or 0)), d or 0])
                    for inst in range(a.per):
                        w = weights(rng, pool, n, wn)
                        ne = bernoulli(rng, n, q) if fam == "density" else regular(rng, n, d)
                        for r in RATIOS:
                            row = dict(pool=pool, family=fam, q=q, d_target=d, inst=inst)
                            row.update(case(w, ne, r))
                            cw.writerow(row)
                fh.flush()
            print(f"n={n} done, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
