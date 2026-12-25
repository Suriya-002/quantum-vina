"""Both witnesses on a second constraint type: choose exactly k of n (cardinality-constrained mean-variance selection).

C(x) = -sum_i mu_i x_i + lam * x^T S x + P (sum_i x_i - k)^2, with mu_i uniform on (0, 1) divided by its largest value,
S = A A^T / n for a Gaussian A (entries of standard deviation 0.5), lam = 1, and P = r * max_i mu_i. A string is feasible
when it has exactly k ones. The depth-one angles come from the grid rule of the paper (first minimum of the expected
cost on a 32 x 32 grid), the expected cost from the closed-form depth-one expectation values for a general Ising
cost (Ozaeta, van Dam and McMahon, QST 2022), checked here against exact simulation; the output distribution at those
angles is exact. For each case: ground state infeasible (strictly), mode class, p(L) on strings below the best
feasible cost, |L|, and the penalty's share of each variable's local field.

    python scripts/cardinality_law.py OUT.csv [--sizes 4-14] [--per 50] [--seed 20261226]
    python scripts/cardinality_law.py --selftest
"""
import argparse
import csv
import itertools
import time

import numpy as np

GRID = 32
GAM = np.linspace(-np.pi, np.pi, GRID)
BET = np.linspace(-np.pi / 2, np.pi / 2, GRID)
RATIOS = (0.1, 0.25, 0.5, 0.75)
TOL = 1e-9

_bits = {}


def bits(n):
    if n not in _bits:
        b = np.arange(2 ** n)
        _bits[n] = ((b[:, None] >> np.arange(n)) & 1).astype(np.int8)
    return _bits[n]


def qubo_matrix(mu, S, lam, P, k):
    """Upper-triangular QUBO Q and constant c with C(x) = x^T Q x + c (x binary, Q_ii the linear terms)."""
    n = len(mu)
    Q = lam * (S + S.T) / 2.0
    Q = np.triu(Q) + np.triu(Q, 1)          # off-diagonal pairs counted once with weight 2 S_ij
    Q[np.diag_indices(n)] = lam * np.diag(S) - mu + P * (1 - 2 * k)
    Q[np.triu_indices(n, 1)] += 2 * P
    return Q, P * k * k


def energies(Q, c):
    n = Q.shape[0]
    xs = bits(n).astype(float)
    E = np.einsum("ki,ij,kj->k", xs, np.triu(Q), xs) + c
    return E


def to_ising(Q, c):
    """C = const + sum h_i Z_i + sum_{i<j} J_ij Z_i Z_j with x = (1 - Z) / 2."""
    n = Q.shape[0]
    lin = np.diag(Q).copy()
    J = np.zeros((n, n))
    h = -lin / 2.0
    const = c + lin.sum() / 2.0
    for i, j in itertools.combinations(range(n), 2):
        q = Q[i, j]
        if q == 0:
            continue
        J[i, j] = J[j, i] = q / 4.0
        h[i] -= q / 4.0
        h[j] -= q / 4.0
        const += q / 4.0
    return h, J, const


def closed_form_grid(h, J, const, gam=GAM, bet=BET):
    """Expected cost on the grid from the general depth-one closed form; also <Z_i>/sin(2 beta) against gamma."""
    n = len(h)
    g = gam[:, None, None]
    C = np.cos(2 * g * J[None, :, :])                    # (G, n, n), 1 where J = 0 (diagonal included)
    s2b, s4b = np.sin(2 * bet)[None, :], np.sin(4 * bet)[None, :]
    Zg = np.sin(2 * gam[:, None] * h[None, :]) * np.prod(C, axis=2)          # (G, n)
    total = (Zg @ h)[:, None] * s2b
    gg = gam[:, None]
    for u, v in itertools.combinations(range(n), 2):
        if J[u, v] == 0:
            continue
        m = np.ones(n, bool)
        m[[u, v]] = False
        pu = np.prod(C[:, u, m], axis=1)[:, None]
        pv = np.prod(C[:, v, m], axis=1)[:, None]
        plus = np.prod(np.cos(2 * gg * (J[u, m] + J[v, m])[None, :]), axis=1)[:, None]
        minus = np.prod(np.cos(2 * gg * (J[u, m] - J[v, m])[None, :]), axis=1)[:, None]
        t1 = 0.5 * s4b * np.sin(2 * gg * J[u, v]) * (np.cos(2 * gg * h[u]) * pu + np.cos(2 * gg * h[v]) * pv)
        t2 = 0.5 * s2b ** 2 * (np.cos(2 * gg * (h[u] + h[v])) * plus - np.cos(2 * gg * (h[u] - h[v])) * minus)
        total = total + J[u, v] * (t1 - t2)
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


def instance(rng, n):
    mu = rng.uniform(0, 1, n)
    mu = mu / mu.max()
    A = rng.normal(0, 0.5, (n, n))
    return mu, A @ A.T / n


def case(mu, S, k, r, lam=1.0):
    n = len(mu)
    P = r * float(mu.max())
    Q, c = qubo_matrix(mu, S, lam, P, k)
    E = energies(Q, c)
    ones = bits(n).sum(1)
    infeas = ones != k
    best_feas = float(E[~infeas].min())
    tol = TOL * max(1.0, abs(best_feas))
    gs_inf = bool(E[infeas].min() < best_feas - tol)
    L = infeas & (E < best_feas - tol)
    h, J, const = to_ising(Q, c)
    vals, Zg = closed_form_grid(h, J, const)
    kk = int(np.argmin(vals))
    gi, bi = divmod(kk, GRID)
    p = np.abs(statevector(E, n, GAM[gi], BET[bi])) ** 2
    top = int(np.argmax(p))
    # the penalty's share of each variable's local field: h = h_obj + h_pen, h_pen = P (2k - n) / 2
    Qo, co = qubo_matrix(mu, S, lam, 0.0, k)
    h_obj, _, _ = to_ising(Qo, co)
    h_pen = h - h_obj
    Z = np.sin(2 * BET[bi]) * Zg[gi]
    marg = int(sum(1 << i for i in range(n) if Z[i] < 0))
    return dict(n=n, k=k, r=r, gamma=float(GAM[gi]), beta=float(BET[bi]),
                expected_cost_check=float(abs(vals[gi, bi] - p @ E)), gs_infeasible=gs_inf,
                mode_infeasible=bool(infeas[top]), mode_ones=int(ones[top]), mode_prob=float(p[top]),
                pL=float(p[L].sum()), L_size=int(L.sum()), marg_infeasible=bool(infeas[marg]),
                marg_is_mode=bool(marg == top), h_pen=float(h_pen[0]), median_h_obj=float(np.median(h_obj)),
                pen_share=float(np.median(np.abs(h_pen) / (np.abs(h_pen) + np.abs(h_obj)))))


def selftest():
    rng = np.random.default_rng(5)
    err = 0.0
    for _ in range(25):
        n = int(rng.integers(3, 9))
        mu, S = instance(rng, n)
        k = int(rng.integers(1, n))
        P = rng.uniform(0.05, 1.0)
        Q, c = qubo_matrix(mu, S, 1.0, P, k)
        E = energies(Q, c)
        xs = bits(n).astype(float)
        direct = -xs @ mu + np.einsum("ki,ij,kj->k", xs, S, xs) + P * (xs.sum(1) - k) ** 2
        err = max(err, np.max(np.abs(E - direct)))
        h, J, const = to_ising(Q, c)
        Zs = 1 - 2 * xs
        ising_E = const + Zs @ h + np.einsum("ki,ij,kj->k", Zs, np.triu(J, 1), Zs)
        err = max(err, np.max(np.abs(E - ising_E)))
        g, b = rng.uniform(-np.pi, np.pi), rng.uniform(-np.pi / 2, np.pi / 2)
        vals, _ = closed_form_grid(h, J, const, gam=np.array([g]), bet=np.array([b]))
        p = np.abs(statevector(E, n, g, b)) ** 2
        err = max(err, abs(vals[0, 0] - p @ E))
    print(f"self-test, 25 random instances of 3 to 8 items: largest error {err:.2e}")
    return err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?")
    ap.add_argument("--sizes", default="4-14")
    ap.add_argument("--per", type=int, default=50)
    ap.add_argument("--seed", type=int, default=20261226)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest or not a.out:
        selftest()
        return
    lo, hi = map(int, a.sizes.split("-"))
    keys = ["inst"] + list(case(np.array([1.0, 0.5, 0.7]), np.eye(3) * 0.1, 1, 0.5).keys())
    t0 = time.time()
    with open(a.out, "w", newline="") as fh:
        cw = csv.DictWriter(fh, fieldnames=keys)
        cw.writeheader()
        for n in range(lo, hi + 1):
            for k in sorted({max(1, n // 4), n // 2}):
                rng = np.random.default_rng([a.seed, n, k])
                for inst in range(a.per):
                    mu, S = instance(rng, n)
                    for r in RATIOS:
                        row = dict(inst=inst)
                        row.update(case(mu, S, k, r))
                        cw.writerow(row)
            fh.flush()
            print(f"n={n} done, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
