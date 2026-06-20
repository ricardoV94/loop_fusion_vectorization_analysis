"""Does fusing gather/exp/objmode into a sum(axis) poison the reduction loop itself?

A reduction vectorizes via partial-sum vectors + horizontal reduce (needs reassoc, which
PyTensor sets). Question: when the elemwise (gather / exp / objmode) is fused INTO the
reduction loop, does the partial-sum SIMD survive — and is it worse than NOT fusing
(materialize elemwise vectorized, then a separate vectorized reduction)?

Compiles each via full NUMBA mode (fusion fires) and re-funcifies the optimized fgraph
with cache off to inspect asm. Reports vector.body, packed adds (vaddpd ~ partial sums),
scalarized exp, objmode markers, and whether a FusedElemwise(reduce) node was produced.
"""

import re
import warnings

import numpy as np

import pytensor.tensor as pt
from pytensor import function, get_mode
from pytensor.link.numba.dispatch.basic import numba_funcify_ensure_cache, numba_njit
from pytensor.tensor.rewriting.fused_elemwise import FusedElemwise

MODE = get_mode("NUMBA")
M, K = 256, 256  # reduce a (M,K) matrix over axis=1


def build(kind):
    rng = np.random.default_rng(0)
    X = pt.matrix("X")
    xv = rng.normal(size=(M, K))
    if kind == "sum_plain":
        return [X], pt.sum(X, axis=1), [xv]
    if kind == "sum_exp":
        return [X], pt.sum(pt.exp(X), axis=1), [xv]
    if kind == "sum_objmode":
        return [X], pt.sum(pt.tri_gamma(X), axis=1), [xv]
    if kind == "sum_gather":
        x = pt.vector("x")
        I = pt.lmatrix("I")
        xv1 = rng.normal(size=4096)
        iv = rng.integers(0, 4096, size=(M, K)).astype(np.int64)
        return [x, I], pt.sum(x[I] + 1.0, axis=1), [xv1, iv]
    if kind == "sum_gather_exp":
        x = pt.vector("x")
        I = pt.lmatrix("I")
        xv1 = rng.normal(size=4096)
        iv = rng.integers(0, 4096, size=(M, K)).astype(np.int64)
        return [x, I], pt.sum(pt.exp(x[I]) + 1.0, axis=1), [xv1, iv]
    raise ValueError(kind)


def inspect(kind, mode):
    inputs, out, args = build(kind)
    fn = function(inputs, out, mode=mode, trust_input=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fn(*args)
    fg = fn.maker.fgraph
    fused = any(isinstance(n.op, FusedElemwise) for n in fg.toposort())
    f2, _ = numba_funcify_ensure_cache(fg)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        jf = numba_njit(f2.py_func, final_function=True, cache=False)
        jf(*args)
    sig = list(jf.overloads)[0]
    llvm = jf.inspect_llvm(sig)
    asm = jf.inspect_asm(sig)
    return {
        "fused": fused,
        "vbody": llvm.count("vector.body"),
        "vaddpd": len(re.findall(r"vaddpd", asm)),
        "vaddsd": len(re.findall(r"vaddsd", asm)),
        "scal_exp": len(re.findall(r"movabsq\s+\$exp", asm)),
        "objmode": len(re.findall(r"objmode|cpython|PyObject", asm)),
    }


def main():
    print(f"{'case':16} {'fusedOp':8} {'vbody':6} {'vaddpd':7} {'vaddsd':7} "
          f"{'scalExp':8} {'objmode':8}  reduction SIMD?")
    for kind in ("sum_plain", "sum_exp", "sum_gather", "sum_gather_exp", "sum_objmode"):
        r = inspect(kind, MODE)
        simd = "YES" if r["vaddpd"] > 0 else "NO"
        print(f"{kind:16} {str(r['fused']):8} {r['vbody']:<6} {r['vaddpd']:<7} "
              f"{r['vaddsd']:<7} {r['scal_exp']:<8} {r['objmode']:<8}  {simd}")


if __name__ == "__main__":
    main()
