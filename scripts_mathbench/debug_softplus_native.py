"""Branchless softplus with NATIVE np.log1p vs the current branchless+corrected vs the old
cascade. Hypothesis: the branchless restructuring is what wins (no cascade branch); using
native log1p keeps that win while restoring ~1 ulp accuracy and avoiding the corrected form's
small-argument slowness. Trade-off: native log1p has no libmvec vector form, so it would not
vectorize under a library (the corrected form's only remaining advantage).

Speed across |x| regimes + accuracy vs mpmath@60, both dtypes. No vector library.
"""

import math
import time

import mpmath as mp
import numba
import numpy as np


mp.mp.dps = 60


def make(dtype):
    np_dt = np.float32 if dtype == "float32" else np.float64
    zero = np_dt(0)
    one = np_dt(1.0)

    @numba.njit(fastmath=False)
    def cascade(x, o):  # old 4-arm
        for i in range(x.shape[0]):
            xi = x[i]
            if xi < -37.0:
                o[i] = np.exp(xi)
            elif xi < 18.0:
                o[i] = np.log1p(np.exp(xi))
            elif xi < 33.3:
                o[i] = xi + np.exp(-xi)
            else:
                o[i] = xi

    @numba.njit(fastmath=False)
    def bl_corrected(x, o):  # current PR: branchless + _log1p_via_log
        for i in range(x.shape[0]):
            xi = x[i]
            a = np.exp(-abs(xi))
            u = one + a
            um1 = u - one
            lp = a if um1 == 0 else np.log(u) * a / um1
            o[i] = max(xi, zero) + lp

    @numba.njit(fastmath=False)
    def bl_native(x, o):  # proposal: branchless + native log1p
        for i in range(x.shape[0]):
            xi = x[i]
            o[i] = max(xi, zero) + np.log1p(np.exp(-abs(xi)))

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
        r = mp.log(1 + mp.e ** mp.mpf(float(xv)))
        worst = max(worst, float(abs(mp.mpf(float(a_dt)) - r) / sp))
    return worst


N = 5_000_000
rng = np.random.default_rng(0)

for dtype in ("float64", "float32"):
    np_dt = np.float32 if dtype == "float32" else np.float64
    k = make(dtype)
    out = np.empty(N, np_dt)
    print(f"\n################  {dtype}  ################")
    print("speed (ms), old/new = cascade/X:")
    for label, lo, hi in [
        ("small (-1,1)    ", -1.0, 1.0),
        ("med   (-5,5)    ", -5.0, 5.0),
        ("mixed (-30,30)  ", -30.0, 30.0),
        ("largepos (10,30)", 10.0, 30.0),
    ]:
        x = rng.uniform(lo, hi, N).astype(np_dt)
        tc = min(bench(k["cascade"], x, out) for _ in range(2))
        tco = min(bench(k["bl_corrected"], x, out) for _ in range(2))
        tn = min(bench(k["bl_native"], x, out) for _ in range(2))
        print(f"  {label}: cascade {tc:6.1f}  bl_corrected {tco:6.1f} ({tc/tco:.2f}x)"
              f"  bl_native {tn:6.1f} ({tc/tn:.2f}x)")

    xs = rng.uniform(-30, 30, 40_000).astype(np_dt)
    print(f"accuracy (mixed -30..30): cascade {max_ulp(k['cascade'], xs, np_dt):.2f}  "
          f"bl_corrected {max_ulp(k['bl_corrected'], xs, np_dt):.2f}  "
          f"bl_native {max_ulp(k['bl_native'], xs, np_dt):.2f} ulp")
