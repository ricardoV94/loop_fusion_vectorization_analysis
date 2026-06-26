"""Is branchless log1mexp = log(-expm1(x)) a better version (speed + accuracy) than the
two-branch Mächler form? Branchless uses ONE transcendental (expm1) and no data-dependent
branch, so it pipelines and can vectorize. Cost: the deep tail (x < ~-37 f64) where
-expm1(x) rounds to 1.0 and log -> 0 instead of ~-exp(x) (a sub-epsilon value).

Compares old (Mächler scalar), pr_new (corrected-log branch, current PR), and branchless,
for speed (best-of-50 x4 trials) and accuracy vs mpmath@60 over the normal range and the
deep tail.
"""

import math
import time

import mpmath as mp
import numba
import numpy as np


mp.mp.dps = 60
log_half = math.log(0.5)


def make(dtype):
    np_dt = np.float32 if dtype == "float32" else np.float64
    one = np_dt(1.0)

    @numba.njit(fastmath=False)
    def old(x, o):  # Mächler, scalar log1p
        for i in range(x.shape[0]):
            xi = x[i]
            o[i] = np.log1p(-np.exp(xi)) if xi < log_half else np.log(-np.expm1(xi))

    @numba.njit(fastmath=False)
    def pr_new(x, o):  # current PR: corrected-log in the far branch
        for i in range(x.shape[0]):
            xi = x[i]
            if xi < log_half:
                a = -np.exp(xi)
                u = one + a
                um1 = u - one
                o[i] = a if um1 == 0 else np.log(u) * a / um1
            else:
                o[i] = np.log(-np.expm1(xi))

    @numba.njit(fastmath=False)
    def branchless(x, o):  # log(-expm1(x)) everywhere
        for i in range(x.shape[0]):
            o[i] = np.log(-np.expm1(x[i]))

    return locals()


def bench(fn, x, out, n=50):
    fn(x, out)
    best = float("inf")
    for _ in range(n):
        t = time.perf_counter()
        fn(x, out)
        best = min(best, time.perf_counter() - t)
    return best * 1e3


def max_ulp(fn, x, dt):
    out = np.empty_like(x)
    fn(x, out)
    worst = 0.0
    for a, xv in zip(out.tolist(), x.tolist()):
        a_dt = dt(a)
        sp = float(np.spacing(a_dt))
        if sp == 0 or not np.isfinite(a_dt):
            continue
        r = mp.log(-mp.expm1(mp.mpf(float(xv))))
        worst = max(worst, float(abs(mp.mpf(float(a_dt)) - r) / sp))
    return worst


N = 5_000_000
rng = np.random.default_rng(0)

for dtype in ("float64", "float32"):
    np_dt = np.float32 if dtype == "float32" else np.float64
    k = make(dtype)
    out = np.empty(N, np_dt)
    x = rng.uniform(-5.0, -0.01, N).astype(np_dt)

    print(f"\n############ {dtype} ############")
    print("speed (best-of-50, x4):")
    for t in range(4):
        to = bench(k["old"], x, out)
        tp = bench(k["pr_new"], x, out)
        tb = bench(k["branchless"], x, out)
        print(f"  trial {t}: old {to:6.1f}  pr_new {tp:6.1f}  branchless {tb:6.1f}"
              f"   (bl/old {tb/to:.2f}x time)")

    # accuracy over the normal range
    xs = rng.uniform(-5.0, -0.01, 40_000).astype(np_dt)
    print(f"accuracy (-5..-0.01): old {max_ulp(k['old'], xs, np_dt):.2f}  "
          f"pr_new {max_ulp(k['pr_new'], xs, np_dt):.2f}  "
          f"branchless {max_ulp(k['branchless'], xs, np_dt):.2f} ulp")

    # deep tail: where branchless underflows the sub-eps result to 0
    tail = np.array([-50, -40, -38, -37, -36, -35, -30, -20, -10], dtype=np_dt)
    o_old = np.empty_like(tail); o_bl = np.empty_like(tail)
    k["old"](tail, o_old); k["branchless"](tail, o_bl)
    print("deep tail (x: old -> branchless, true):")
    for xv, a_o, a_b in zip(tail.tolist(), o_old.tolist(), o_bl.tolist()):
        true = float(mp.log(-mp.expm1(mp.mpf(xv))))
        print(f"  x={xv:6.1f}: old {a_o: .3e}  branchless {a_b: .3e}  true {true: .3e}")
