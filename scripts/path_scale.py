"""The cost witness on long paths: exact depth-one QAOA at 40 to 100 qubits.

On a path (conflicts between neighbours only) everything the witness needs stays computable at any size:
  - the best feasible cost C* = -W* and the ground state, by dynamic programming along the path;
  - the depth-one QAOA state, which is exactly a matrix product state of bond dimension 2 (the cost layer couples only
    neighbours and the mixer acts on single qubits), so strings can be sampled from it exactly, one site at a time;
  - the chance that one uniformly random string lands below C*, bracketed exactly by dynamic programming over the cost
    in steps of 1e-4 (weights rounded up and down), and checked against a Chernoff bound,
    P(C < t) <= min_theta exp(theta t) E[exp(-theta C)], where E[exp(-theta C)] is a product of 2 x 2 transfer matrices.
Sampling runs in a small C routine compiled at first use (gcc), or in numpy where no compiler is found; the self-test
checks both against exact simulation.
Weights are drawn from the docking pool of scripts/load_law.py and the angles follow the paper's grid rule (first
minimum of the closed-form <C> on the 32 x 32 grid). For each path and penalty ratio the script records p(L), the
probability that one shot of the noiseless circuit lands below C* (estimated from SAMPLES exact samples, with its
standard error), the uniform bound, the sample mean of the cost beside the closed-form <C> as a check, and detection
chances 1 - (1 - q)^shots with q = F p(L) + (1 - F) u, for F from the paper's noise model (three CZ gates per conflict)
and from two CZ gates per conflict (the transpiled paths of the December test), each also scaled by 0.67 (the December
test's median ratio of observed to predicted witness counts) and 0.13 (its lowest).

    python scripts/path_scale.py OUT.csv [--sizes 20,30,40,60,80,100] [--draws 20] [--samples 1000000]
    python scripts/path_scale.py --selftest
"""
import argparse
import csv
import os
import sys
import time

import numpy as np
from scipy.optimize import minimize_scalar

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import load_law as ll  # noqa: E402

SEED = 20261228
RATIOS = (0.25, 0.5, 0.75)
E_CZ, E_RO = 0.0024, 0.0107           # December calibration medians, as in sim_tables.py
SCALES = (1.0, 0.67, 0.13)
SHOTS = (4096, 16384)
CHUNK = 250_000
TOL = 1e-9


# ------------------------------------------------------------------ exact classical quantities on a path
def path_energies_of(bits, w, P):
    """Cost of strings given as an (N, n) 0/1 array."""
    b = bits.astype(float)
    return -(b @ w) + P * np.sum(b[:, 1:] * b[:, :-1], axis=1)


def best_feasible(w):
    """W* on a path and one optimal conflict-free string."""
    n = len(w)
    take, skip = np.zeros(n), np.zeros(n)
    take[0], skip[0] = w[0], 0.0
    for i in range(1, n):
        take[i] = skip[i - 1] + w[i]
        skip[i] = max(take[i - 1], skip[i - 1])
    x = np.zeros(n, int)
    state = 1 if take[-1] >= skip[-1] else 0
    for i in range(n - 1, -1, -1):
        x[i] = state
        if i and state == 1:
            state = 0
        elif i:
            state = 1 if take[i - 1] >= skip[i - 1] else 0
    return float(max(take[-1], skip[-1])), x


def ground(w, P):
    """Minimum of C(x) = -sum w_i x_i + P sum x_i x_{i+1} and a minimizer, by dynamic programming."""
    n = len(w)
    c = np.array([0.0, -w[0]])
    arg = []
    for i in range(1, n):
        new = np.empty(2)
        a = np.empty(2, int)
        for xi in (0, 1):
            cand = [c[0] + (-w[i] * xi), c[1] + (-w[i] * xi) + P * xi]
            a[xi] = int(np.argmin(cand))
            new[xi] = cand[a[xi]]
        arg.append(a)
        c = new
    x = np.zeros(n, int)
    x[-1] = int(np.argmin(c))
    for i in range(n - 1, 0, -1):
        x[i - 1] = arg[i - 1][x[i]]
    return float(c.min()), x


def uniform_reach(w, P, t, delta=1e-4):
    """P(C < t) for one uniformly random string, bracketed exactly: dynamic programming over the cost in integer steps
    of delta, once with every weight rounded up and P rounded down (costs never above the true ones: upper value) and
    once the other way round (lower value)."""
    out = []
    for up in (True, False):
        wi = np.ceil(np.asarray(w) / delta) if up else np.floor(np.asarray(w) / delta)
        Pi = np.floor(P / delta) if up else np.ceil(P / delta)
        wi, Pi = wi.astype(np.int64), int(Pi)
        lo_c, hi_c = -int(wi.sum()), Pi * (len(w) - 1)
        size = hi_c - lo_c + 1
        off = -lo_c
        d0 = np.zeros(size)                       # last bit 0
        d1 = np.zeros(size)                       # last bit 1
        d0[off] = 0.5
        d1[off - wi[0]] = 0.5
        for i in range(1, len(w)):
            n0 = 0.5 * (d0 + d1)
            n1 = np.zeros(size)
            k = wi[i]
            n1[: size - k] += 0.5 * d0[k:]       # x_{i-1} = 0: cost - w_i
            s = k - Pi                            # x_{i-1} = 1: cost - w_i + P
            if s >= 0:
                n1[: size - s] += 0.5 * d1[s:]
            else:
                n1[-s:] += 0.5 * d1[: size + s]
            d0, d1 = n0, n1
        costs = (np.arange(size) - off) * delta
        out.append(float((d0 + d1)[costs < t].sum()))
    return out[0], out[1]          # upper, lower


def uniform_bound(w, P, t):
    """log10 of min_theta exp(theta t) E_uniform[exp(-theta C)] >= P(C < t) for one uniform string."""
    n = len(w)

    def log_bound(theta):
        # E[exp(-theta C)] = 2^-n sum_x prod_i exp(theta w_i x_i) prod_i exp(-theta P x_i x_{i+1}), in log space
        lv = np.array([0.0, theta * w[0]])
        lk = np.array([[0.0, 0.0], [0.0, -theta * P]])
        for i in range(1, n):
            m = lv[:, None] + lk + np.array([0.0, theta * w[i]])[None, :]
            top = m.max(axis=0)
            lv = top + np.log(np.exp(m - top).sum(axis=0))
        top = lv.max()
        logZ = top + np.log(np.exp(lv - top).sum())
        return theta * t + logZ - n * np.log(2.0)

    res = minimize_scalar(log_bound, bounds=(1e-6, 60.0), method="bounded", options=dict(xatol=1e-6))
    return float(min(0.0, res.fun) / np.log(10.0))


# ------------------------------------------------------------------ the depth-one state as a bond-2 chain
def site_tensors(w, P, g, b):
    """T[i][s] (2 x 2, rows = x_{i-1}, columns = x_i): exp(-i g P x_{i-1} x_i) U[s, x_i] exp(i g w_i x_i) / sqrt 2,
    with U = exp(-i b X). The state is psi(s) = [1, 0] T[0][s_0] ... T[n-1][s_{n-1}] [1, 1]^T."""
    U = np.array([[np.cos(b), -1j * np.sin(b)], [-1j * np.sin(b), np.cos(b)]])
    out = []
    for i, wi in enumerate(w):
        T = np.empty((2, 2, 2), complex)
        for s in (0, 1):
            for a in (0, 1):
                for x in (0, 1):
                    cpl = 0.0 if i == 0 else P * a * x
                    T[s, a, x] = np.exp(-1j * g * cpl) * U[s, x] * np.exp(1j * g * wi * x) / np.sqrt(2.0)
        out.append(T)
    return out


def all_amplitudes(T):
    """Every amplitude, bit i of the index = s_i (small n only, for the self-test)."""
    v = np.array([[1.0, 0.0]], complex)
    for Ti in T:
        v = np.concatenate([v @ Ti[0], v @ Ti[1]], axis=0)
    return v @ np.ones(2)


def right_envs(T):
    """R[i] = sum over s_{i+1..n-1} of (T...[1,1])(T...[1,1])^dagger; R[n-1] = [1,1][1,1]^dagger."""
    n = len(T)
    R = [None] * n
    R[-1] = np.ones((2, 2), complex)
    for i in range(n - 1, 0, -1):
        M = sum(T[i][s] @ R[i] @ T[i][s].conj().T for s in (0, 1))
        R[i - 1] = M / np.real(np.trace(M))      # scale is irrelevant to the conditionals; keeps numbers in range
    return R


def quad(c, R):
    """Re(c R c^dagger) row by row, for c of shape (N, 2) and Hermitian R."""
    return (np.real(R[0, 0]) * (c[:, 0].real ** 2 + c[:, 0].imag ** 2)
            + np.real(R[1, 1]) * (c[:, 1].real ** 2 + c[:, 1].imag ** 2)
            + 2.0 * np.real(c[:, 0] * R[0, 1] * np.conj(c[:, 1])))


def sample(T, R, w, P, N, rng):
    """N exact samples of the depth-one output; returns their costs and whether each is infeasible."""
    n = len(T)
    v = np.zeros((N, 2), complex)
    v[:, 0] = 1.0
    cost = np.zeros(N)
    prev = np.zeros(N, bool)
    infeas = np.zeros(N, bool)
    for i in range(n):
        c0 = v @ T[i][0]
        c1 = v @ T[i][1]
        p0 = quad(c0, R[i])
        p1 = quad(c1, R[i])
        s = rng.random(N) < p1 / (p0 + p1)
        v = np.where(s[:, None], c1, c0)
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        cost += np.where(s, -w[i], 0.0) + np.where(s & prev, P, 0.0)
        infeas |= s & prev
        prev = s
    return cost, infeas


C_SOURCE = r"""
#include <stddef.h>
#include <stdint.h>
#include <math.h>
#include <complex.h>
static inline uint64_t sm64(uint64_t *x) {
    uint64_t z = (*x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL; z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL; return z ^ (z >> 31);
}
/* Same algorithm as sample() in path_scale.py: T is (n, 2, 2, 2) complex [s][a][x], R is (n, 2, 2) complex. */
void sample_path(int n, long N, const double *T, const double *R, const double *w, double P, uint64_t seed,
                 double *out_cost, unsigned char *out_inf) {
    for (long k = 0; k < N; k++) {
        uint64_t st = seed ^ (0xD1B54A32D192ED03ULL * (uint64_t)(k + 1));
        double complex v0 = 1.0, v1 = 0.0, c[2][2];
        double cost = 0.0; int prev = 0; unsigned char inf = 0;
        for (int i = 0; i < n; i++) {
            const double *Ti = T + (size_t)i * 16, *Ri = R + (size_t)i * 8;
            for (int s = 0; s < 2; s++)
                for (int x = 0; x < 2; x++) {
                    const double *t0 = Ti + ((s * 2 + 0) * 2 + x) * 2, *t1 = Ti + ((s * 2 + 1) * 2 + x) * 2;
                    c[s][x] = v0 * (t0[0] + I * t0[1]) + v1 * (t1[0] + I * t1[1]);
                }
            double complex r01 = Ri[2] + I * Ri[3];
            double p[2];
            for (int s = 0; s < 2; s++)
                p[s] = Ri[0] * (creal(c[s][0]) * creal(c[s][0]) + cimag(c[s][0]) * cimag(c[s][0]))
                     + Ri[6] * (creal(c[s][1]) * creal(c[s][1]) + cimag(c[s][1]) * cimag(c[s][1]))
                     + 2.0 * creal(c[s][0] * r01 * conj(c[s][1]));
            double u = (double)(sm64(&st) >> 11) * 0x1.0p-53;
            int b = u * (p[0] + p[1]) < p[1];
            double complex a0 = c[b][0], a1 = c[b][1];
            double nrm = sqrt(creal(a0) * creal(a0) + cimag(a0) * cimag(a0) + creal(a1) * creal(a1) + cimag(a1) * cimag(a1));
            v0 = a0 / nrm; v1 = a1 / nrm;
            if (b) { cost -= w[i]; if (prev) { cost += P; inf = 1; } }
            prev = b;
        }
        out_cost[k] = cost; out_inf[k] = inf;
    }
}
"""
_CLIB = None


def c_sampler():
    """Compile the C version of sample() once (gcc -O3); None where no compiler is found, so numpy is used instead."""
    global _CLIB
    if _CLIB is not None:
        return _CLIB or None
    import ctypes
    import hashlib
    import subprocess
    import tempfile
    try:
        d = os.path.join(tempfile.gettempdir(), "path_scale_" + hashlib.sha256(C_SOURCE.encode()).hexdigest()[:12])
        os.makedirs(d, exist_ok=True)
        so = os.path.join(d, "sampler.so")
        if not os.path.exists(so):
            src = os.path.join(d, "sampler.c")
            open(src, "w").write(C_SOURCE)
            subprocess.run(["gcc", "-O3", "-march=native", "-shared", "-fPIC", "-o", so, src, "-lm"], check=True,
                           capture_output=True)
        lib = ctypes.CDLL(so)
        dp = ctypes.POINTER(ctypes.c_double)
        lib.sample_path.argtypes = [ctypes.c_int, ctypes.c_long, dp, dp, dp, ctypes.c_double, ctypes.c_uint64, dp,
                                    ctypes.POINTER(ctypes.c_ubyte)]
        _CLIB = lib
    except Exception:                       # no compiler: fall back to numpy
        _CLIB = False
    return _CLIB or None


def sample_fast(T, R, w, P, N, rng):
    lib = c_sampler()
    if lib is None:
        return sample(T, R, w, P, N, rng)
    import ctypes
    Ta = np.ascontiguousarray(np.array(T), complex).view(float)
    Ra = np.ascontiguousarray(np.array(R), complex).view(float)
    wa = np.ascontiguousarray(w, float)
    cost = np.empty(N)
    inf = np.empty(N, np.uint8)
    dp = ctypes.POINTER(ctypes.c_double)
    lib.sample_path(len(T), N, Ta.ctypes.data_as(dp), Ra.ctypes.data_as(dp), wa.ctypes.data_as(dp), float(P),
                    int(rng.integers(0, 2 ** 63)), cost.ctypes.data_as(dp), inf.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte)))
    return cost, inf.astype(bool)


# ------------------------------------------------------------------ one case
def fidelity(n, cz_per_conflict, scale=1.0):
    return scale * (1 - E_CZ) ** (cz_per_conflict * (n - 1)) * (1 - E_RO) ** n


def run_case(w, r, samples, rng):
    n = len(w)
    P = r * float(np.max(w))
    ne = [(i, i + 1) for i in range(n - 1)]
    W, _ = best_feasible(w)
    Cs = -W
    E0, _ = ground(w, P)
    tol = TOL * max(1.0, abs(Cs))
    gs_inf = E0 < Cs - tol
    vals, _ = ll.closed_form_grid(w, P, ne)
    gi, bi = divmod(int(np.argmin(vals)), ll.GRID)
    g, b = ll.GAM[gi], ll.BET[bi]
    T = site_tensors(w, P, g, b)
    R = right_envs(T)
    hits, tot, s1, s2, inf = 0, 0, 0.0, 0.0, 0
    best_seen = np.inf
    left = samples
    while left > 0:
        k = min(CHUNK, left)
        cost, infeas = sample_fast(T, R, w, P, k, rng)
        hits += int(np.sum(cost < Cs - tol))
        tot += k
        s1 += float(cost.sum()); s2 += float((cost ** 2).sum())
        inf += int(infeas.sum())
        best_seen = min(best_seen, float(cost.min()))
        left -= k
    pL = hits / tot
    mean = s1 / tot
    sd = np.sqrt(max(s2 / tot - mean ** 2, 0.0))
    logu = uniform_bound(w, P, Cs - tol) if gs_inf else -np.inf
    u_hi, u_lo = uniform_reach(w, P, Cs - tol) if gs_inf else (0.0, 0.0)
    u = u_hi
    row = dict(n=n, r=r, P=P, mean_w_rel=float(np.mean(w) / np.max(w)), load=float(r / (np.mean(w) / np.max(w)) * 2 * (n - 1) / n),
               W_exact=W, best_feasible=Cs, ground=E0, gs_infeasible=bool(gs_inf), gamma=float(g), beta=float(b),
               samples=tot, pL=pL, pL_se=float(np.sqrt(max(pL * (1 - pL), 1.0 / tot) / tot)), hits=hits,
               sample_mean_cost=mean, sample_sd_cost=sd, closed_form_mean_cost=float(vals[gi, bi]),
               mean_check_z=float((mean - vals[gi, bi]) / (sd / np.sqrt(tot))) if sd > 0 else 0.0,
               infeasible_share=inf / tot, lowest_sampled_cost=best_seen, uniform_reach_hi=u_hi, uniform_reach_lo=u_lo,
               log10_uniform_chernoff=logu)
    for N in SHOTS:
        row[f"uniform_detect_{N}"] = float(1.0 - (1.0 - u_hi) ** N)
    for cz in (3, 2):
        for sc in SCALES:
            F = fidelity(n, cz, sc)
            q = F * pL + (1 - F) * u
            for N in SHOTS:
                row[f"detect_cz{cz}_x{sc:g}_{N}"] = float(1.0 - (1.0 - q) ** N)
    return row


# ------------------------------------------------------------------ checks and sweep
def selftest(data):
    rng = np.random.default_rng(11)
    wn = ll.docking_pool(data)
    worst = 0.0
    for n in (6, 9, 12):
        w = rng.choice(wn, n)
        for r in RATIOS:
            P = r * w.max()
            ne = [(i, i + 1) for i in range(n - 1)]
            E, xs = ll.energies(w, P, ne)
            for g, b in ((ll.GAM[7], ll.BET[20]), (ll.GAM[25], ll.BET[3])):
                psi = ll.statevector(E, n, g, b)
                worst = max(worst, float(np.max(np.abs(all_amplitudes(site_tensors(w, P, g, b)) - psi))))
            infeas = np.zeros(2 ** n, bool)
            for i, j in ne:
                infeas |= (xs[:, i] & xs[:, j]).astype(bool)
            assert abs(-best_feasible(w)[0] - E[~infeas].min()) < 1e-12
            assert abs(ground(w, P)[0] - E.min()) < 1e-12
            Cs = E[~infeas].min()
            lb = uniform_bound(w, P, Cs - 1e-9)
            exact_u = np.mean(E < Cs - 1e-9)
            assert 10 ** lb >= exact_u - 1e-15
            hi, lo = uniform_reach(w, P, Cs - 1e-9)
            assert lo - 1e-12 <= exact_u <= hi + 1e-12, (lo, exact_u, hi)
    assert worst < 1e-12, worst
    # sampling against the exact distribution at 14 qubits
    n = 14
    w = rng.choice(wn, n)
    P = 0.5 * w.max()
    ne = [(i, i + 1) for i in range(n - 1)]
    E, _ = ll.energies(w, P, ne)
    vals, _ = ll.closed_form_grid(w, P, ne)
    gi, bi = divmod(int(np.argmin(vals)), ll.GRID)
    p = np.abs(ll.statevector(E, n, ll.GAM[gi], ll.BET[bi])) ** 2
    Cs = -best_feasible(w)[0]
    exact = float(p[E < Cs - 1e-9].sum())
    T = site_tensors(w, P, ll.GAM[gi], ll.BET[bi])
    cost, _ = sample(T, right_envs(T), w, P, 400_000, rng)
    est = float(np.mean(cost < Cs - 1e-9))
    se = np.sqrt(exact * (1 - exact) / 400_000)
    assert abs(est - exact) < 5 * se + 1e-6, (est, exact, se)
    assert abs(cost.mean() - p @ E) < 5 * cost.std() / np.sqrt(400_000)
    costc, _ = sample_fast(T, right_envs(T), w, P, 1_000_000, rng)
    estc = float(np.mean(costc < Cs - 1e-9))
    assert abs(estc - exact) < 5 * np.sqrt(exact * (1 - exact) / 1_000_000) + 1e-6, (estc, exact)
    assert abs(costc.mean() - p @ E) < 5 * costc.std() / 1000.0
    print(f"selftest ok: amplitudes match the statevector to {worst:.1e}; at 14 qubits sampled p(L) {est:.4f} (numpy) "
          f"and {estc:.4f} ({'C' if c_sampler() else 'numpy again'}) against exact {exact:.4f}; dynamic programs, the "
          f"uniform bracket and the Chernoff bound agree with enumeration")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?")
    ap.add_argument("--data", default=os.path.join(os.path.dirname(HERE), "data"))
    ap.add_argument("--sizes", default="20,30,40,60,80,100")
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--samples", type=int, default=1_000_000)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest(a.data)
        return
    wn = ll.docking_pool(a.data)
    t0 = time.time()
    with open(a.out, "w", newline="") as fh:
        cw = None
        for n in map(int, a.sizes.split(",")):
            rng_w = np.random.default_rng([SEED, n])
            for draw in range(a.draws):
                w = rng_w.choice(wn, n)
                for ri, r in enumerate(RATIOS):
                    row = dict(graph=f"path{n}-d{draw}", draw=draw)
                    row.update(run_case(w, r, a.samples, np.random.default_rng([SEED, n, draw, ri])))
                    if cw is None:
                        cw = csv.DictWriter(fh, fieldnames=list(row.keys()))
                        cw.writeheader()
                    cw.writerow(row)
                fh.flush()
            print(f"n={n} done, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
