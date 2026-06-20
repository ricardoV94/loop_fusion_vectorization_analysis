"""Experiment 14: mixed dtypes / float32 / integer — the f64-only study's biggest gap.

The whole poison/fusion/scatter study (Exp 1-13) was float64. Here we re-probe the core
codegen questions in f32, mixed f32+f64, and integer dtypes via hand-built Composites
(ASM ground truth). Markers:
  packed float64 = ...pd   packed float32 = ...ps   packed int = vpadd*/vpmul*/vpsub*
  scalar = ...sd / ...ss   convert/shuffle = vcvt* / vperm*/vshuf*/vpack*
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

PSI = pt.psi(pt.scalar()).owner.op.scalar_op


def njit_elemwise(scalar_inputs, scalar_out, np_inputs):
    comp = ps.Composite(scalar_inputs, [scalar_out])
    ins = [pt.tensor(s.name + "_t", dtype=s.dtype, shape=(None,)) for s in scalar_inputs]
    fg = FunctionGraph(ins, [Elemwise(comp)(*ins)])
    fn, _ = numba_funcify_ensure_cache(fg)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        jf = numba_njit(fn.py_func, final_function=True, cache=False)
        jf(*np_inputs)
    ov = list(jf.overloads)[0]
    return jf.inspect_llvm(ov), jf.inspect_asm(ov)


def counts(llvm_ir, asm):
    return {
        "vbody": "vector.body" in llvm_ir,
        "pd": len(re.findall(r"v(?:mul|add|sub|fmadd[0-9]*|fmsub[0-9]*)pd", asm)),
        "ps": len(re.findall(r"v(?:mul|add|sub|fmadd[0-9]*|fmsub[0-9]*)ps", asm)),
        "pint": len(re.findall(r"vp(?:add|mull|muldq|mulld|sub)[bwdq]", asm)),
        "sd": len(re.findall(r"v(?:mul|add|sub|div)sd", asm)),
        "ss": len(re.findall(r"v(?:mul|add|sub|div)ss", asm)),
        "expvN": len(re.findall(r"@llvm\.exp\.v\d+f\d+", llvm_ir)),
        "expf_veclib": len(re.findall(r"_ZGV\w+_expf?\b", asm)),
        "cvt": len(re.findall(r"vcvt\w+", asm)),
    }


def row(name, c, simd_key):
    simd = c[simd_key] > max(c["sd"], c["ss"]) if simd_key in ("pd", "ps") else c[simd_key] > 0
    print(f"{name:34} vbody={str(c['vbody']):>5} pd={c['pd']:>2} ps={c['ps']:>2} "
          f"pint={c['pint']:>2} sd={c['sd']:>2} ss={c['ss']:>2} expvN={c['expvN']} "
          f"veclib={c['expf_veclib']} cvt={c['cvt']:>2}  {'SIMD' if simd else 'scalar'}")


def main():
    n = 4096
    rng = np.random.default_rng(0)

    def f32(x): return (rng.random(n) + 0.5).astype("float32")
    def f64(x): return (rng.random(n) + 0.5).astype("float64")
    def i64(x): return (rng.integers(1, 100, n)).astype("int64")
    def i32(x): return (rng.integers(1, 100, n)).astype("int32")

    print("=== float32 vs float64 arithmetic & exp (veclib OFF then ON) ===")
    for veclib in (False, True):
        pytensor.config.numba__veclib = veclib
        # f32 arith
        a, b, c = ps.float32("a"), ps.float32("b"), ps.float32("c")
        cc = counts(*njit_elemwise([a, b, c], ps.add(ps.mul(a, b), c), [f32(0), f32(0), f32(0)]))
        row(f"f32 a*b+c  (veclib={veclib})", cc, "ps")
        # f32 exp
        a, b = ps.float32("a"), ps.float32("b")
        cc = counts(*njit_elemwise([a, b], ps.add(ps.exp(a), b), [f32(0), f32(0)]))
        row(f"f32 exp(a)+b  (veclib={veclib})", cc, "ps")
        # f64 exp for contrast
        a, b = ps.float64("a"), ps.float64("b")
        cc = counts(*njit_elemwise([a, b], ps.add(ps.exp(a), b), [f64(0), f64(0)]))
        row(f"f64 exp(a)+b  (veclib={veclib})", cc, "pd")

    print("\n=== mixed f32+f64 in one Composite (width reconciliation) ===")
    pytensor.config.numba__veclib = False
    # (a32*b32) + c64  -> mul in f32, upcast, add in f64
    a, b, c = ps.float32("a"), ps.float32("b"), ps.float64("c")
    out = ps.add(ps.mul(a, b), c)
    cc = counts(*njit_elemwise([a, b, c], out, [f32(0), f32(0), f64(0)]))
    row("mixed (a32*b32)+c64", cc, "pd")
    # heavier: exp(a32) + b64
    pytensor.config.numba__veclib = True
    a, b = ps.float32("a"), ps.float64("b")
    out = ps.add(ps.cast(ps.exp(a), "float64"), b)
    cc = counts(*njit_elemwise([a, b], out, [f32(0), f64(0)]))
    row("mixed exp(a32)->f64 + b64 [veclib]", cc, "pd")

    print("\n=== integer Elemwise (int64 / int32): add/mul, div, mod, int<->float ===")
    pytensor.config.numba__veclib = False
    for dt, mk in (("int64", i64), ("int32", i32)):
        ctor = getattr(ps, dt)
        a, b, c = ctor("a"), ctor("b"), ctor("c")
        cc = counts(*njit_elemwise([a, b, c], ps.add(ps.mul(a, b), c), [mk(0), mk(0), mk(0)]))
        row(f"{dt} a*b+c", cc, "pint")
        cc = counts(*njit_elemwise([a, b], ps.int_div(a, b), [mk(0), mk(0)]))
        row(f"{dt} a//b", cc, "pint")
        cc = counts(*njit_elemwise([a, b], ps.mod(a, b), [mk(0), mk(0)]))
        row(f"{dt} a%b", cc, "pint")
    # int->float cast then arith
    a, b = ps.int64("a"), ps.float64("b")
    out = ps.add(ps.cast(a, "float64"), b)
    cc = counts(*njit_elemwise([a, b], out, [i64(0), f64(0)]))
    row("int64->f64 + b64", cc, "pd")


if __name__ == "__main__":
    main()
