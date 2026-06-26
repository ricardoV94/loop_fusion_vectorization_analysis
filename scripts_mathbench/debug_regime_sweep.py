"""Quantify the corrected-log1p exposure for the DEFAULT (no vector library): how log1p and
softplus old-vs-new speed varies with the ARGUMENT REGIME. The corrected form is fast for
args away from 0 but slow for args near 0 (glibc `log` slow near 1, `log1p` fast near 0) --
and "near 0" is exactly what log1p exists for. Kernels mirror the real numba lowerings.

log1p sweep: x from deep-near-0 (log1p's core regime) out to large (log's favorable regime).
softplus sweep: by |x|; the internal log1p sees exp(-|x|), which -> 0 as |x| grows, so large
|x| pushes softplus into the slow regime.
Speedup is old/new (>1 = the PR's new lowering faster).
"""

import math
import time

import numba
import numpy as np


def make(dtype):
    np_dt = np.float32 if dtype == "float32" else np.float64
    one = np_dt(1.0)

    @numba.njit(fastmath=False)
    def log1p_old(x, o):
        for i in range(x.shape[0]):
            o[i] = np.log1p(x[i])

    @numba.njit(fastmath=False)
    def log1p_new(x, o):
        for i in range(x.shape[0]):
            xi = x[i]
            u = one + xi
            um1 = u - one
            o[i] = xi if um1 == 0 else np.log(u) * xi / um1

    @numba.njit(fastmath=False)
    def softplus_old(x, o):  # 4-arm cascade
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
    def softplus_new(x, o):  # branchless via corrected log1p
        for i in range(x.shape[0]):
            xi = x[i]
            a = np.exp(-abs(xi))
            u = one + a
            um1 = u - one
            lp = a if um1 == 0 else np.log(u) * a / um1
            o[i] = max(xi, np_dt(0)) + lp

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
rng = np.random.default_rng(0)

for dtype in ("float64", "float32"):
    np_dt = np.float32 if dtype == "float32" else np.float64
    k = make(dtype)
    out = np.empty(N, np_dt)
    print(f"\n################  {dtype}  ################")

    print("log1p  (old=scalar log1p, new=corrected) -- by argument range:")
    for label, lo, hi in [
        ("deep    x~(-1e-4,1e-4)", -1e-4, 1e-4),
        ("near0   x~(-1e-2,1e-2)", -1e-2, 1e-2),
        ("small   x~(-0.1,0.1)  ", -0.1, 0.1),
        ("mid     x~(-0.5,0.5)  ", -0.5, 0.5),
        ("BENCH   x~(-0.5,5)    ", -0.5, 5.0),
        ("large   x~(0,100)     ", 0.0, 100.0),
    ]:
        x = rng.uniform(lo, hi, N).astype(np_dt)
        to = min(bench(k["log1p_old"], x, out) for _ in range(2))
        tn = min(bench(k["log1p_new"], x, out) for _ in range(2))
        flag = "  <-- regression" if to / tn < 0.97 else ""
        print(f"  {label}: old {to:6.1f}  new {tn:6.1f}  speedup {to/tn:.2f}x{flag}")

    print("softplus  (old=cascade, new=branchless) -- by |x| (internal log1p sees exp(-|x|)):")
    for label, lo, hi in [
        ("small   |x|~(-1,1)    ", -1.0, 1.0),
        ("med     |x|~(-5,5)    ", -5.0, 5.0),
        ("BENCH   |x|~(-30,30)  ", -30.0, 30.0),
        ("largepos x~(10,30)    ", 10.0, 30.0),
        ("largeneg x~(-30,-10)  ", -30.0, -10.0),
    ]:
        x = rng.uniform(lo, hi, N).astype(np_dt)
        to = min(bench(k["softplus_old"], x, out) for _ in range(2))
        tn = min(bench(k["softplus_new"], x, out) for _ in range(2))
        flag = "  <-- regression" if to / tn < 0.97 else ""
        print(f"  {label}: old {to:6.1f}  new {tn:6.1f}  speedup {to/tn:.2f}x{flag}")
