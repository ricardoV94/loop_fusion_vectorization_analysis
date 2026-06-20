"""Per-case LLVM/ASM probe for fused Numba elemwise/reduction/gather-scatter kernels.

Usage: python scripts_loopvec/probe.py <case>

Builds a fused op BY HAND (no rewrites), njit-compiles the *final* funcified graph
function with cache disabled, and reports whether LLVM auto-vectorized the loop.
Only the top-level final function is compiled/inspected (inner intrinsic-generated
functions are not standalone-callable).
"""

import re
import sys

import numpy as np

import pytensor.scalar as ps
import pytensor.tensor as pt
from pytensor.graph.fg import FunctionGraph
from pytensor.link.numba.dispatch.basic import (
    numba_funcify_ensure_cache,
    numba_njit,
)
from pytensor.tensor.elemwise import CAReduce, Elemwise


def build(case):
    """Return (inputs, [output], example_args)."""
    if case == "arith":
        a, b, c = ps.float64("a"), ps.float64("b"), ps.float64("c")
        comp = ps.Composite([a, b, c], [ps.add(ps.mul(a, b), c)])
        A, B, C = pt.vector("A"), pt.vector("B"), pt.vector("C")
        out = Elemwise(comp)(A, B, C)
        return [A, B, C], [out], [np.random.randn(4096) for _ in range(3)]

    if case == "exp_only":
        a = ps.float64("a")
        comp = ps.Composite([a], [ps.exp(a)])
        A = pt.vector("A")
        return [A], [Elemwise(comp)(A)], [np.random.randn(4096)]

    if case == "exp_add":
        a, b = ps.float64("a"), ps.float64("b")
        comp = ps.Composite([a, b], [ps.add(ps.exp(a), b)])
        A, B = pt.vector("A"), pt.vector("B")
        out = Elemwise(comp)(A, B)
        return [A, B], [out], [np.random.randn(4096), np.random.randn(4096)]

    if case == "mixed_dt":
        a = ps.float32("a")
        b = ps.float64("b")
        comp = ps.Composite([a, b], [ps.add(ps.cast(a, "float64"), b)])
        A = pt.vector("A", dtype="float32")
        B = pt.vector("B", dtype="float64")
        out = Elemwise(comp)(A, B)
        return [A, B], [out], [
            np.random.randn(4096).astype("float32"),
            np.random.randn(4096),
        ]

    if case == "sum_axis":
        X = pt.matrix("X")
        out = pt.sum(X, axis=1)
        return [X], [out], [np.random.randn(256, 256)]

    if case == "sum_total":
        X = pt.vector("X")
        out = pt.sum(X)
        return [X], [out], [np.random.randn(4096)]

    if case == "gather":
        X = pt.vector("X")
        idx = pt.lvector("idx")
        out = X[idx] * 2.0
        return [X, idx], [out], [
            np.random.randn(4096),
            np.random.randint(0, 4096, size=4096),
        ]

    if case == "scatter":
        X = pt.vector("X")
        idx = pt.lvector("idx")
        y = pt.vector("y")
        out = X[idx].inc(y)
        return [X, idx, y], [out], [
            np.random.randn(4096),
            np.random.randint(0, 4096, size=4096),
            np.random.randn(4096),
        ]

    raise SystemExit(f"unknown case {case!r}")


VEC_ASM = ("vfmadd", "vmulpd", "vaddpd", "vsubpd", "vdivpd", "vmaxpd", "vminpd")
GATHER_ASM = ("vgatherqpd", "vgatherdpd", "vpgather", "vscatter")


def main():
    case = sys.argv[1]
    inputs, outputs, args = build(case)
    fgraph = FunctionGraph(inputs, outputs)
    fn, _ = numba_funcify_ensure_cache(fgraph)
    jf = numba_njit(fn.py_func, final_function=True, cache=False)
    jf(*args)
    sig = list(jf.overloads)[0]
    llvm = jf.inspect_llvm(sig)
    asm = jf.inspect_asm(sig)

    n_vecbody = len(re.findall(r"vector\.body", llvm))
    # scalar transcendental call left in the IR (not substituted/vectorized)
    scalar_exp = len(re.findall(r"call (?:fast )?double @(?:exp|llvm\.exp)", llvm))
    vec_exp = len(re.findall(r"call .*<\d+ x double> @", llvm))
    vec_asm = {m: len(re.findall(m, asm)) for m in VEC_ASM}
    gather_asm = {m: len(re.findall(m, asm)) for m in GATHER_ASM}
    vec_asm_total = sum(vec_asm.values())

    print(f"=== case: {case} ===")
    print(f"vector.body blocks : {n_vecbody}   -> {'VECTORIZED' if n_vecbody else 'SCALAR'}")
    print(f"scalar exp/log calls in IR : {scalar_exp}")
    print(f"vector libcalls in IR      : {vec_exp}")
    print(f"packed-FP asm ops total    : {vec_asm_total}  {{" +
          ", ".join(f'{k}:{v}' for k, v in vec_asm.items() if v) + "}")
    g = {k: v for k, v in gather_asm.items() if v}
    print(f"gather/scatter asm         : {g if g else 'none'}")


if __name__ == "__main__":
    main()
