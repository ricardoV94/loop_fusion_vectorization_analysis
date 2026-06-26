"""ULP accuracy of the lowerings WHEN VECTORIZED under libmvec (vs the scalar numbers from
debug_ulp_real.py). Under a vector library the corrected/poly forms call libmvec's VECTOR
log/exp, which the GNU vector-math ABI only spec's to ~4 ulp -- so the SIMD path may be less
accurate than the scalar path. Reference: mpmath@60.

libmvec is wired before importing numba; numba__veclib='libmvec' so the lowerings vectorize.
"""

import math

import llvmlite.binding as llvm


llvm.set_option("", "-vector-library=LIBMVEC-X86")
llvm.load_library_permanently("libmvec.so.1")

import mpmath as mp
import numpy as np

import pytensor
import pytensor.tensor as pt
from pytensor.scalar.basic import upgrade_to_float
from pytensor.scalar.math import Softplus
from pytensor.tensor.elemwise import Elemwise


pytensor.config.numba__veclib = "libmvec"
pytensor.config.numba__cache = False
mp.mp.dps = 60
ln2 = math.log(2.0)
rng = np.random.default_rng(0)
M = 40_000


def build(expr_fn, dt):
    x = pt.vector("x", dtype=dt)
    return pytensor.function([x], expr_fn(x), mode="NUMBA")


def max_ulp(fn, x, dt, ref_fn):
    approx = fn(x).astype(dt)
    worst = 0.0
    for a, xv in zip(approx.tolist(), x.tolist()):
        a_dt = dt(a)
        sp = float(np.spacing(a_dt))
        if sp == 0 or not np.isfinite(a_dt):
            continue
        worst = max(worst, float(abs(mp.mpf(float(a_dt)) - ref_fn(mp.mpf(float(xv)))) / sp))
    return worst


def softplus_expr(x):
    return Elemwise(Softplus(upgrade_to_float))(x)


for dt, name in [(np.float32, "float32"), (np.float64, "float64")]:
    print(f"\n############ {name} (libmvec) ############")

    f = build(pt.log, dt)
    x = rng.uniform(0.1, 100.0, M).astype(dt)
    print(f"log   (libmvec vector)  : {max_ulp(f, x, dt, mp.log):.2f} ulp")

    f = build(pt.exp, dt)
    x = rng.uniform(-5.0, 5.0, M).astype(dt)
    print(f"exp   (libmvec vector)  : {max_ulp(f, x, dt, mp.exp):.2f} ulp")

    f = build(pt.log1p, dt)
    x = rng.uniform(-0.9, 5.0, M).astype(dt)
    print(f"log1p (corrected/vec)   : {max_ulp(f, x, dt, mp.log1p):.2f} ulp")

    f = build(pt.expm1, dt)
    for lbl, lo, hi in [("poly |x|<ln2", -ln2 * 0.99, ln2 * 0.99), ("exp |x|>ln2", ln2 * 1.01, 5.0)]:
        x = rng.uniform(lo, hi, M).astype(dt)
        print(f"expm1 {lbl:12s}      : {max_ulp(f, x, dt, mp.expm1):.2f} ulp")

    f = build(softplus_expr, dt)
    x = rng.uniform(-30, 30, M).astype(dt)
    print(f"softplus (corrected/vec): {max_ulp(f, x, dt, lambda v: mp.log(1 + mp.e ** v)):.2f} ulp")
