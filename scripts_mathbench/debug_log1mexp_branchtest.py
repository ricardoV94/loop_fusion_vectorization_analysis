"""Falsification test: is log1mexp's float64 corrected-log regression caused by branch
MISPREDICTION (runtime), or by the branch preventing LLVM optimization (compile-time)?

If misprediction: forcing all values into ONE branch (perfectly predicted) makes the
slowdown vanish -- new should behave like the straight-line Log1p loop (faster). If the
slowdown persists with all values in one branch, it is a compile-time effect, not
misprediction.

Ranges per dtype:
  all-far  (-5, -1)      : every x < log(0.5) -> always the corrected/log1p branch
  all-near (-0.6, -0.01) : every x >= log(0.5) -> always the else branch (old==new; control)
  mixed    (-5, -0.01)   : spans both -> the regressing case
"""

import math
import time

import numba
import numpy as np


log_half = math.log(0.5)


def make(dtype):
    np_dt = np.float32 if dtype == "float32" else np.float64
    one = np_dt(1.0)

    @numba.njit(fastmath=False)
    def old(x, o):
        for i in range(x.shape[0]):
            xi = x[i]
            o[i] = np.log1p(-np.exp(xi)) if xi < log_half else np.log(-np.expm1(xi))

    @numba.njit(fastmath=False)
    def new(x, o):
        for i in range(x.shape[0]):
            xi = x[i]
            if xi < log_half:
                a = -np.exp(xi)
                u = one + a
                um1 = u - one
                o[i] = a if um1 == 0 else np.log(u) * a / um1
            else:
                o[i] = np.log(-np.expm1(xi))

    return old, new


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
    old, new = make(dtype)
    out = np.empty(N, np_dt)
    print(f"\n############ {dtype} ############")
    for label, lo, hi in [
        ("all-far  (always corrected branch)", -5.0, -1.0),
        ("all-near (always else branch)      ", -0.6, -0.01),
        ("mixed    (both branches)           ", -5.0, -0.01),
    ]:
        x = rng.uniform(lo, hi, N).astype(np_dt)
        speeds = []
        for _ in range(3):
            to = bench(old, x, out)
            tn = bench(new, x, out)
            speeds.append(to / tn)
        s = sorted(speeds)[1]  # median of 3
        print(f"  {label}: old/new speedup {s:.2f}x  (trials {[f'{v:.2f}' for v in speeds]})")
