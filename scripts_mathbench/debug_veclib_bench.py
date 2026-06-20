"""Direct-numba microbenchmarks (no vector library linked) for the softplus /
log1p / expm1 lowerings, over float64 and float32. Each kernel mirrors exactly
what pytensor's numba dispatch emits."""

import math
import time

import numba
import numpy as np


def make_kernels(dtype):
    np_dt = np.float32 if dtype == "float32" else np.float64
    one_lit = np_dt(1.0)  # used where the real code keeps the input dtype

    # ---- softplus ----
    @numba.njit(fastmath=False, cache=True)
    def softplus_cascade(x, out):
        for i in range(x.shape[0]):
            xi = x[i]
            if xi < -37.0:
                out[i] = np.exp(xi)
            elif xi < 18.0:
                out[i] = np.log1p(np.exp(xi))
            elif xi < 33.3:
                out[i] = xi + np.exp(-xi)
            else:
                out[i] = xi

    @numba.njit(fastmath=False, cache=True)
    def softplus_branchless(x, out):
        for i in range(x.shape[0]):
            xi = x[i]
            out[i] = max(xi, np_dt(0)) + np.log1p(np.exp(-abs(xi)))

    # ---- log1p ----
    @numba.njit(fastmath=False, cache=True)
    def log1p_naive(x, out):
        for i in range(x.shape[0]):
            out[i] = np.log1p(x[i])

    @numba.njit(fastmath=False, cache=True)
    def log1p_corrected(x, out):
        for i in range(x.shape[0]):
            xi = x[i]
            u = one_lit + xi
            um1 = u - one_lit
            out[i] = xi if um1 == 0 else np.log(u) * xi / um1

    # ---- expm1 ----
    # term count sized to the dtype, matching _expm1_numba_src: 8 holds float32 to 1 ulp,
    # float64 needs 15.
    n_terms = 8 if dtype == "float32" else 15
    coeffs = tuple(np_dt(1.0 / math.factorial(j + 2)) for j in range(n_terms))

    @numba.njit(fastmath=False, cache=True)
    def expm1_naive(x, out):
        for i in range(x.shape[0]):
            out[i] = np.expm1(x[i])

    ln2 = math.log(2.0)

    @numba.njit(fastmath=False, cache=True)
    def expm1_poly(x, out):
        for i in range(x.shape[0]):
            xi = x[i]
            if abs(xi) < ln2:
                p = coeffs[n_terms - 1]
                for j in range(n_terms - 2, -1, -1):
                    p = p * xi + coeffs[j]
                out[i] = xi + xi * xi * p
            else:
                out[i] = np.exp(xi) - one_lit

    # ---- log1mexp ----
    # log1mexp(x) = log1p(-exp(x))  for x < log(0.5),  else  log(-expm1(x)). The PR routes
    # the first branch through the corrected `log` (new) instead of scalar `log1p` (old);
    # the second branch is unchanged. Branch-bound either way, so this is a scalar-only
    # comparison (no vectorization in play).
    log_half = math.log(0.5)

    @numba.njit(fastmath=False, cache=True)
    def log1mexp_old(x, out):
        for i in range(x.shape[0]):
            xi = x[i]
            out[i] = np.log1p(-np.exp(xi)) if xi < log_half else np.log(-np.expm1(xi))

    @numba.njit(fastmath=False, cache=True)
    def log1mexp_new(x, out):
        for i in range(x.shape[0]):
            xi = x[i]
            if xi < log_half:
                a = -np.exp(xi)
                u = one_lit + a
                um1 = u - one_lit
                out[i] = a if um1 == 0 else np.log(u) * a / um1
            else:
                out[i] = np.log(-np.expm1(xi))

    return locals()


def bench(fn, x, out, n=50):
    fn(x, out)  # compile
    best = float("inf")
    for _ in range(n):
        t = time.perf_counter()
        fn(x, out)
        best = min(best, time.perf_counter() - t)
    return best * 1e3  # ms


N = 5_000_000
for dtype in ("float64", "float32"):
    np_dt = np.float32 if dtype == "float32" else np.float64
    k = make_kernels(dtype)
    rng = np.random.default_rng(0)

    def col(data):
        return data.astype(np_dt), np.empty(N, dtype=np_dt)

    print(f"\n################  {dtype}  ################")

    print("\n--- softplus (branchless vs 4-arm cascade) ---")
    for name, lo, hi in [
        ("all-positive", 0, 30),
        ("all-negative", -30, 0),
        ("mixed-sign", -30, 30),
    ]:
        x, out = col(rng.uniform(lo, hi, N))
        tc = bench(k["softplus_cascade"], x, out)
        tb = bench(k["softplus_branchless"], x, out)
        print(f"  {name:13s}: cascade {tc:7.2f}ms  branchless {tb:7.2f}ms  {tc/tb:.2f}x")

    print("\n--- log1p (corrected log vs scalar log1p) ---")
    x, out = col(rng.uniform(-0.5, 5.0, N))
    tn = bench(k["log1p_naive"], x, out)
    tcr = bench(k["log1p_corrected"], x, out)
    print(f"  scalar log1p {tn:7.2f}ms  corrected {tcr:7.2f}ms  speedup {tn/tcr:.2f}x")

    print("\n--- expm1 (poly+exp vs scalar expm1) ---")
    for name, lo, hi in [
        ("near-zero |x|<ln2", -0.5, 0.5),
        ("all-large |x|>ln2", 2.0, 5.0),
        ("mixed -5..5", -5.0, 5.0),
    ]:
        x, out = col(rng.uniform(lo, hi, N))
        te = bench(k["expm1_naive"], x, out)
        tp = bench(k["expm1_poly"], x, out)
        print(
            f"  {name:18s}: expm1 {te:7.2f}ms  poly+exp {tp:7.2f}ms  ratio {tp/te:.2f}x"
        )

    print("\n--- log1mexp (corrected-log branch vs scalar log1p branch) ---")
    x, out = col(rng.uniform(-5.0, -0.01, N))  # spans both branches (log 0.5 ~ -0.693)
    to = bench(k["log1mexp_old"], x, out)
    tn = bench(k["log1mexp_new"], x, out)
    print(f"  old {to:7.2f}ms  new {tn:7.2f}ms  speedup {to/tn:.2f}x")
