"""Verify Exp 17's claim: does a SERIAL log∘exp chain inherently fail to vectorize, or is the
failure (a) PyTensor rewriting log(1+exp(x)) -> softplus (branches) before codegen, or (b) a
cost-model decline that heavier surrounding vectorizable work can tip?

Built as PURE SCALAR Composites (numba_funcify on a hand FunctionGraph) so NO tensor-level
algebraic rewrites (log1p(exp)->softplus, log(exp(x))->x) interfere — isolates raw codegen.
veclib ON. Markers: vector.body present, count of libmvec _ZGV calls, br i1 (branches).
"""
import re
import sys
import warnings

import numpy as np

sys.path.insert(0, "scripts_loopvec")

import pytensor
import pytensor.scalar as ps
import pytensor.tensor as pt
from functools import reduce
from pytensor.graph.fg import FunctionGraph
from pytensor.link.numba.dispatch.basic import numba_funcify_ensure_cache, numba_njit
from pytensor.tensor.elemwise import Elemwise

pytensor.config.numba__veclib = True


def probe(label, build_scalar_out, n_in=1):
    names = ["a", "b", "c", "d", "e"][:n_in]
    sc = [ps.float64(nm) for nm in names]
    out = build_scalar_out(*sc)
    comp = ps.Composite(sc, [out])
    ins = [pt.vector(nm + "_t") for nm in names]
    fg = FunctionGraph(ins, [Elemwise(comp)(*ins)])
    fn, _ = numba_funcify_ensure_cache(fg)
    rng = np.random.default_rng(0)
    args = [rng.random(2160 * 50) * 2.0 for _ in names]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        jf = numba_njit(fn.py_func, final_function=True, cache=False)
        jf(*args)
    ov = list(jf.overloads)[0]
    ir = jf.inspect_llvm(ov)
    zgv = len(re.findall(r"_ZGV\w+", ir))
    br = len(re.findall(r"\bbr i1\b", ir))
    vb = "vector.body" in ir
    print(f"{label:42} vbody={str(vb):>5}  _ZGV={zgv:>2}  br_i1={br:>2}")


def fma_chain(x, depth=8):
    acc = x
    for _ in range(depth):
        acc = acc * x + x
    return acc


def main():
    print("=== isolating the serial-chain claim (pure scalar Composites, no tensor rewrites) ===")
    probe("exp(a)                 [single ctrl]", lambda a: ps.exp(a))
    probe("exp(a)+log(a)          [parallel ctrl]", lambda a: ps.add(ps.exp(a), ps.log(a)))
    probe("exp(exp(a))            [serial exp∘exp]", lambda a: ps.exp(ps.exp(a)))
    probe("log(exp(a))            [serial, no rewrite]", lambda a: ps.log(ps.exp(a)))
    probe("log(1+exp(a))          [serial log∘exp]", lambda a: ps.log(ps.add(1.0, ps.exp(a))))
    probe("log(exp(a)*2+1)        [serial]", lambda a: ps.log(ps.add(ps.mul(ps.exp(a), 2.0), 1.0)))
    print("\n=== cost-model test: does heavy vectorizable arith around the chain tip it? ===")
    probe("log(1+exp(a)) alone", lambda a: ps.log(ps.add(1.0, ps.exp(a))))
    probe("log(1+exp(a)) + fma^8", lambda a: ps.add(ps.log(ps.add(1.0, ps.exp(a))), fma_chain(a)))
    probe("log(1+exp(a)) + 4 parallel exp",
          lambda a, b, c, d: reduce(ps.add, [ps.log(ps.add(1.0, ps.exp(a))),
                                             ps.exp(b), ps.exp(c), ps.exp(d)]), n_in=4)

    print("\n=== does the tensor-level log(1+exp(x)) get rewritten to softplus? ===")
    x = pt.vector("x")
    fn = pytensor.function([x], pt.log(1 + pt.exp(x)), mode=pytensor.compile.get_mode("NUMBA"))
    pytensor.dprint(fn)


if __name__ == "__main__":
    main()
