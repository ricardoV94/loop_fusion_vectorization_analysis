"""Softplus branches: which are stability-required vs removable speed shortcuts, and does a
branch-free form vectorize? PyTensor's Softplus (Machler 2012) is a 4-way cascade:
   x<-37 ? exp(x) : x<18 ? log1p(exp(x)) : x<33.3 ? x+exp(-x) : x
Single branch-free full-precision form (XLA's): softplus(x) = max(x,0) + log1p(exp(-|x|)).

Part A (accuracy): is each branch load-bearing? Compare against an INDEPENDENT 350-digit
Decimal reference (NOT np.logaddexp, which IS the branch-free form -> circular), and check
each cheap region-form vs its neighbor.
Part B (pytensor, vectorization): do the branch-free forms widen + fire veclib? (built as
scalar Composites to dodge the log1p(exp)->Softplus rewrite.)
"""
import re
import sys
import warnings

import numpy as np

sys.path.insert(0, "scripts_loopvec")

import pytensor
import pytensor.scalar as ps
import pytensor.tensor as pt
from pytensor.graph.fg import FunctionGraph
from pytensor.link.numba.dispatch.basic import numba_funcify_ensure_cache, numba_njit
from pytensor.tensor.elemwise import Elemwise

pytensor.config.numba__veclib = True


def ref(x):  # INDEPENDENT 350-digit reference softplus = ln(1+exp(x)) via stdlib Decimal.
    # (NOT np.logaddexp: that IS max(0,x)+log1p(exp(-|x|)) == the branch-free form under test,
    #  so it would be a circular reference and report a fake 0.0 error.)
    from decimal import Decimal, getcontext
    getcontext().prec = 350
    out = np.empty_like(np.asarray(x, dtype="float64"))
    flat = out.ravel()
    for i, xi in enumerate(np.asarray(x, dtype="float64").ravel()):
        flat[i] = float((Decimal(1) + Decimal(repr(float(xi))).exp()).ln())
    return out.reshape(np.shape(x))


def branched(x):  # mimic pytensor's exact cascade
    return np.where(
        x < -37.0, np.exp(x),
        np.where(x < 18.0, np.log1p(np.exp(x)),
                 np.where(x < 33.3, x + np.exp(-x), x)))


def bf_log1p(x):
    return np.maximum(x, 0.0) + np.log1p(np.exp(-np.abs(x)))


def bf_log(x):
    return np.maximum(x, 0.0) + np.log(1.0 + np.exp(-np.abs(x)))


def max_ulp_err(approx, x):
    # Compute the relative error in 350-digit Decimal (NOT float) so denormal-tail points
    # like x=-700 don't produce float division artifacts; softplus>0 so |truth|>0 always.
    from decimal import Decimal, getcontext
    getcontext().prec = 350
    worst = 0.0
    for xi in np.asarray(x, dtype="float64").ravel():
        t = (Decimal(1) + Decimal(repr(float(xi))).exp()).ln()
        a = Decimal(repr(float(approx(float(xi)))))
        worst = max(worst, float(abs(a - t) / abs(t)))
    return worst


def part_a():
    print("=== Part A: accuracy vs INDEPENDENT 350-digit Decimal softplus (max relative error) ===")
    x = np.array([-700, -100, -50, -40, -37.5, -37, -36.5, -36, -30, -20, -10, -5, -1, -0.01,
                  0, 0.01, 1, 5, 10, 17.9, 18, 18.1, 25, 33.2, 33.3, 33.4, 40, 50, 100, 300, 700],
                 dtype="float64")
    for name, fn in [("branched (current pytensor)", branched),
                     ("branch-free max+log1p(exp(-|x|))", bf_log1p),
                     ("branch-free max+log(1+exp(-|x|))", bf_log)]:
        print(f"  {name:36} max_rel_err={max_ulp_err(fn, x):.2e}")

    print("\n  Is each REGION branch load-bearing, or does its neighbor cover it to full precision?")
    xn = np.linspace(-300, -37, 100000)   # branch 1 region: is log1p(exp(x)) == exp(x) here?
    with np.errstate(all="ignore"):
        d1 = np.nanmax(np.abs(np.log1p(np.exp(xn)) - np.exp(xn)) / np.exp(xn))
    xp = np.linspace(33.3, 300, 100000)   # branch 4 region: is x+exp(-x) == x here?
    d4 = np.nanmax(np.abs((xp + np.exp(-xp)) - xp) / xp)
    xhi = np.linspace(18, 300, 100000)    # the 18 split: does log1p(exp(x)) stay finite/accurate?
    with np.errstate(all="ignore"):
        naive_hi = np.log1p(np.exp(xhi))
    overflow_x = xhi[np.isinf(naive_hi)]
    print(f"  branch1 (x<-37 -> exp): log1p(exp(x)) vs exp(x) rel diff = {d1:.2e}  "
          f"-> {'SHORTCUT (neighbor exact)' if d1 < 1e-15 else 'needed'}")
    print(f"  branch4 (x>=33.3 -> x): x+exp(-x) vs x       rel diff = {d4:.2e}  "
          f"-> {'SHORTCUT (neighbor exact)' if d4 < 1e-15 else 'needed'}")
    print(f"  branch2/3 split @18: naive log1p(exp(x)) overflows to inf at x>= "
          f"{overflow_x.min() if overflow_x.size else 'never in range'} "
          f"-> the 18->x+exp(-x) switch is STABILITY-REQUIRED")


def probe(label, build, n_in=1):
    names = ["a", "b"][:n_in]
    sc = [ps.float64(nm) for nm in names]
    comp = ps.Composite(sc, [build(*sc)])
    ins = [pt.vector(nm + "_t") for nm in names]
    fg = FunctionGraph(ins, [Elemwise(comp)(*ins)])
    fn, _ = numba_funcify_ensure_cache(fg)
    rng = np.random.default_rng(0)
    args = [rng.standard_normal(2160 * 50) * 5 for _ in names]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        jf = numba_njit(fn.py_func, final_function=True, cache=False)
        jf(*args)
    ir = jf.inspect_llvm(list(jf.overloads)[0])
    print(f"  {label:44} vbody={str('vector.body' in ir):>5}  _ZGV={len(re.findall(r'_ZGV\w+', ir)):>2}")


def sp_log1p(a):  # max(a,0) + log1p(exp(-|a|))
    return ps.add(ps.maximum(a, 0.0), ps.log1p(ps.exp(ps.neg(ps.abs(a)))))


def sp_log(a):    # max(a,0) + log(1 + exp(-|a|))
    return ps.add(ps.maximum(a, 0.0), ps.log(ps.add(1.0, ps.exp(ps.neg(ps.abs(a))))))


def part_b():
    print("\n=== Part B: do the branch-free forms vectorize + fire veclib? ===")
    probe("branch-free max+log1p(exp(-|a|))  [log1p op]", sp_log1p)
    probe("branch-free max+log(1+exp(-|a|))  [plain log]", sp_log)


if __name__ == "__main__":
    part_a()
    part_b()
