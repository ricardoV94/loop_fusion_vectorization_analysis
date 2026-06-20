"""Confirm the ULP-accuracy claims in veclib_math_bench.md for the PR's lowerings.

The kernel arithmetic is done vectorized in the target dtype (matching numba's rounding);
the reference is mpmath at 60 digits, rounded to the target dtype. ULP error is measured
per input region, since the term-count claims ("7 give 3, 8 give 1") live specifically in
the polynomial branch (|x| < ln2) and would be masked by a global max.
"""

import math

import mpmath as mp
import numpy as np


mp.mp.dps = 60
ln2 = math.log(2.0)


def max_ulp(approx, xs, dt, ref_fn):
    """Max ULP error of vectorized `approx` (target dtype) vs mpmath ref over inputs xs."""
    approx = approx.astype(dt)
    worst = 0.0
    for a, x in zip(approx.tolist(), xs.tolist()):
        r = ref_fn(mp.mpf(float(x)))
        a_dt = dt(a)
        ulp = float(np.spacing(a_dt))
        if ulp == 0:
            continue
        err = abs(mp.mpf(float(a_dt)) - r) / ulp
        worst = max(worst, float(err))
    return worst


def log1p_corrected(x, dt):
    one = dt(1)
    u = (one + x).astype(dt)
    um1 = (u - one).astype(dt)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(um1 == 0, x, (np.log(u) * x / um1))
    return out.astype(dt)


def expm1_poly(x, dt, n_terms):
    coeffs = [dt(1.0 / math.factorial(j + 2)) for j in range(n_terms)]
    p = np.full_like(x, coeffs[-1])
    for c in reversed(coeffs[:-1]):
        p = (p * x + c).astype(dt)
    near = (x + x * x * p).astype(dt)
    far = (np.exp(x) - dt(1)).astype(dt)
    return np.where(np.abs(x) < ln2, near, far).astype(dt)


def softplus_branchless(x, dt):
    inner = log1p_corrected(np.exp(-np.abs(x)).astype(dt), dt)
    return (np.maximum(x, dt(0)) + inner).astype(dt)


rng = np.random.default_rng(0)
M = 40_000  # mpmath is scalar; keep the sample modest


def sample(lo, hi, dt):
    return rng.uniform(lo, hi, M).astype(dt)


for dt, name, poly_terms in [(np.float32, "float32", (7, 8)), (np.float64, "float64", (14, 15))]:
    print(f"\n############ {name} ############")

    # ---- log1p ----
    for lbl, lo, hi in [("near-0", -1e-3, 1e-3), ("wide", -0.9, 5.0)]:
        x = sample(lo, hi, dt)
        e = max_ulp(log1p_corrected(x, dt), x, dt, mp.log1p)
        print(f"log1p    {lbl:7s}        : {e:.2f} ulp")

    # ---- expm1: split by branch, the term-count claim lives in the |x|<ln2 branch ----
    for lbl, lo, hi in [("poly|x|<ln2", -ln2 * 0.99, ln2 * 0.99), ("exp|x|>ln2", ln2 * 1.01, 5.0)]:
        x = sample(lo, hi, dt)
        for n in poly_terms:
            e = max_ulp(expm1_poly(x, dt, n), x, dt, mp.expm1)
            print(f"expm1 n={n:<2d} {lbl:11s}  : {e:.2f} ulp")

    # ---- softplus ----
    x = sample(-30, 30, dt)
    e = max_ulp(softplus_branchless(x, dt), x, dt, lambda v: mp.log(1 + mp.e ** v))
    print(f"softplus mixed-sign    : {e:.2f} ulp")
