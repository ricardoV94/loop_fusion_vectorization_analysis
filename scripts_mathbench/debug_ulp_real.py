"""ULP accuracy of the REAL pytensor numba lowerings (not a numpy emulation) vs mpmath.

numba lowers np.exp/np.log to libm expf/logf (<1 ulp), whereas numpy 2.x ships its own
~2-3 ulp float32 transcendentals -- so only the real kernel reflects the PR's accuracy.
numba__veclib is set to a dummy non-empty name ("fake") purely to ungate Expm1's
polynomial source. No vector library is wired into LLVM, so the loop stays scalar -- which
is irrelevant to accuracy: only the emitted source matters here.
"""

import math

import mpmath as mp
import numpy as np

import pytensor
import pytensor.tensor as pt
from pytensor.scalar.basic import upgrade_to_float
from pytensor.scalar.math import Softplus
from pytensor.tensor.elemwise import Elemwise


pytensor.config.numba__veclib = "fake"  # any non-empty name ungates Expm1's poly source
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
        ulp = float(np.spacing(a_dt))
        if ulp == 0:
            continue
        worst = max(worst, float(abs(mp.mpf(float(a_dt)) - ref_fn(mp.mpf(float(xv)))) / ulp))
    return worst


def softplus_expr(x):
    return Elemwise(Softplus(upgrade_to_float))(x)


for dt, name in [(np.float32, "float32"), (np.float64, "float64")]:
    print(f"\n############ {name} ############")
    f_l = build(pt.log1p, dt)
    for lbl, lo, hi in [("near-0", -1e-3, 1e-3), ("wide", -0.9, 5.0)]:
        x = rng.uniform(lo, hi, M).astype(dt)
        print(f"log1p    {lbl:7s}        : {max_ulp(f_l, x, dt, mp.log1p):.2f} ulp")

    f_e = build(pt.expm1, dt)
    for lbl, lo, hi in [("poly|x|<ln2", -ln2 * 0.99, ln2 * 0.99), ("exp|x|>ln2", ln2 * 1.01, 5.0)]:
        x = rng.uniform(lo, hi, M).astype(dt)
        print(f"expm1    {lbl:11s}    : {max_ulp(f_e, x, dt, mp.expm1):.2f} ulp")

    f_sp = build(softplus_expr, dt)
    x = rng.uniform(-30, 30, M).astype(dt)
    print(f"softplus mixed-sign    : {max_ulp(f_sp, x, dt, lambda v: mp.log(1 + mp.e ** v)):.2f} ulp")

    f_lm = build(pt.log1mexp, dt)
    x = rng.uniform(-5.0, -0.01, M).astype(dt)
    print(f"log1mexp -5..-0.01     : {max_ulp(f_lm, x, dt, lambda v: mp.log(-mp.expm1(v))):.2f} ulp")
