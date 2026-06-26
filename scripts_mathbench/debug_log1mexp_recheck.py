"""Re-check the surprising log1mexp result: isolated log1p (corrected) is faster, yet
log1mexp (which reuses it) is slower on float64. Run both in one process, several trials,
to see if it is real and consistent. Hypothesis: isolated log1p is branchless (the um1==0
ternary lowers to a select) so the extra mul/div pipeline and dropping the slow log1p
libcall wins; log1mexp has a hard data-dependent branch (x < log(0.5)) so the division
cannot be hidden and only adds latency over a single log1p call.
"""

import math
import time

import numba
import numpy as np


def make(dtype):
    np_dt = np.float32 if dtype == "float32" else np.float64
    one = np_dt(1.0)
    log_half = math.log(0.5)

    @numba.njit(fastmath=False)
    def log1p_old(x, o):
        for i in range(x.shape[0]):
            o[i] = np.log1p(x[i])

    @numba.njit(fastmath=False)
    def log1p_new(x, o):  # branchless (select on um1==0)
        for i in range(x.shape[0]):
            xi = x[i]
            u = one + xi
            um1 = u - one
            o[i] = xi if um1 == 0 else np.log(u) * xi / um1

    @numba.njit(fastmath=False)
    def log1mexp_old(x, o):
        for i in range(x.shape[0]):
            xi = x[i]
            o[i] = np.log1p(-np.exp(xi)) if xi < log_half else np.log(-np.expm1(xi))

    @numba.njit(fastmath=False)
    def log1mexp_new(x, o):  # hard branch
        for i in range(x.shape[0]):
            xi = x[i]
            if xi < log_half:
                a = -np.exp(xi)
                u = one + a
                um1 = u - one
                o[i] = a if um1 == 0 else np.log(u) * a / um1
            else:
                o[i] = np.log(-np.expm1(xi))

    return locals()


def bench(fn, x, out, n=50):
    fn(x, out)
    best = float("inf")
    for _ in range(n):
        t = time.perf_counter()
        fn(x, out)
        best = min(best, time.perf_counter() - t)
    return best * 1e3


N = 5_000_000
TRIALS = 4
rng = np.random.default_rng(0)

for dtype in ("float64", "float32"):
    np_dt = np.float32 if dtype == "float32" else np.float64
    k = make(dtype)
    out = np.empty(N, np_dt)
    x_l1p = rng.uniform(-0.5, 5.0, N).astype(np_dt)
    x_lm = rng.uniform(-5.0, -0.01, N).astype(np_dt)

    print(f"\n############ {dtype} ############")
    print("log1p (isolated, branchless):")
    for t in range(TRIALS):
        to = bench(k["log1p_old"], x_l1p, out)
        tn = bench(k["log1p_new"], x_l1p, out)
        print(f"  trial {t}: old {to:7.2f}  new {tn:7.2f}  speedup {to/tn:.2f}x")
    print("log1mexp (hard branch):")
    for t in range(TRIALS):
        to = bench(k["log1mexp_old"], x_lm, out)
        tn = bench(k["log1mexp_new"], x_lm, out)
        print(f"  trial {t}: old {to:7.2f}  new {tn:7.2f}  speedup {to/tn:.2f}x")
