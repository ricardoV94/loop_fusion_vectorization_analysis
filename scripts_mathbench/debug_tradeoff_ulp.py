"""Per-op, per-dtype ULP of the OLD vs NEW numba lowerings, measured (not estimated) vs
mpmath @ 60 digits. The kernels call libm exp/log/log1p/expm1 inside numba njit (matching
the real lowerings), so this is faithful -- numpy 2.x's own float32 exp/log are not used.

Pairs with the speed table to show the default accuracy/speed tradeoff. NOTE the gating:
by default (no vector library) float64 expm1 stays on the OLD scalar path, so it has no
default tradeoff; float32 expm1 is ungated (new poly is default). log1p/softplus/log1mexp
are unconditional, so their new lowerings are the default for both dtypes.
"""

import math

import mpmath as mp
import numba
import numpy as np


mp.mp.dps = 60
ln2 = math.log(2.0)
log_half = math.log(0.5)
rng = np.random.default_rng(0)
M = 30_000


def kernels(dtype):
    np_dt = np.float32 if dtype == "float32" else np.float64
    one = np_dt(1.0)
    n_terms = 8 if dtype == "float32" else 15
    coeffs = tuple(np_dt(1.0 / math.factorial(j + 2)) for j in range(n_terms))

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
    def expm1_old(x, o):
        for i in range(x.shape[0]):
            o[i] = np.expm1(x[i])

    @numba.njit(fastmath=False)
    def expm1_new(x, o):
        for i in range(x.shape[0]):
            xi = x[i]
            if abs(xi) < ln2:
                p = coeffs[n_terms - 1]
                for j in range(n_terms - 2, -1, -1):
                    p = p * xi + coeffs[j]
                o[i] = xi + xi * xi * p
            else:
                o[i] = np.exp(xi) - one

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

    @numba.njit(fastmath=False)
    def log1mexp_old(x, o):
        for i in range(x.shape[0]):
            xi = x[i]
            o[i] = np.log1p(-np.exp(xi)) if xi < log_half else np.log(-np.expm1(xi))

    @numba.njit(fastmath=False)
    def log1mexp_new(x, o):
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


def run(old, new, xs, dt, ref_fn):
    oo = np.empty_like(xs)
    nn = np.empty_like(xs)
    old(xs, oo)
    new(xs, nn)
    eo = en = 0.0
    for a_o, a_n, xv in zip(oo.tolist(), nn.tolist(), xs.tolist()):
        r = ref_fn(mp.mpf(float(xv)))
        for a, acc in ((a_o, "o"), (a_n, "n")):
            a_dt = dt(a)
            sp = float(np.spacing(a_dt))
            if sp == 0 or not np.isfinite(a_dt):
                continue
            e = float(abs(mp.mpf(float(a_dt)) - r) / sp)
            if acc == "o":
                eo = max(eo, e)
            else:
                en = max(en, e)
    return eo, en


for dtype in ("float64", "float32"):
    np_dt = np.float32 if dtype == "float32" else np.float64
    k = kernels(dtype)
    print(f"\n############ {dtype} ############")

    def s(lo, hi):
        return rng.uniform(lo, hi, M).astype(np_dt)

    xs = np.concatenate([s(-1e-3, 1e-3), s(-0.9, 5.0)])
    eo, en = run(k["log1p_old"], k["log1p_new"], xs, np_dt, mp.log1p)
    print(f"log1p    old {eo:.2f}  ->  new {en:.2f} ulp")

    xs = np.concatenate([s(-ln2 * 0.99, ln2 * 0.99), s(-5.0, 5.0)])
    eo, en = run(k["expm1_old"], k["expm1_new"], xs, np_dt, mp.expm1)
    print(f"expm1    old {eo:.2f}  ->  new {en:.2f} ulp")

    xs = s(-30.0, 30.0)
    eo, en = run(k["softplus_old"], k["softplus_new"], xs, np_dt, lambda v: mp.log(1 + mp.e**v))
    print(f"softplus old {eo:.2f}  ->  new {en:.2f} ulp")

    xs = s(-5.0, -0.01)
    eo, en = run(k["log1mexp_old"], k["log1mexp_new"], xs, np_dt, lambda v: mp.log(-mp.expm1(v)))
    print(f"log1mexp old {eo:.2f}  ->  new {en:.2f} ulp")
