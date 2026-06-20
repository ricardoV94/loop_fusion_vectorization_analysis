"""Does fusing an objmode-fallback scalar op poison a known-vectorizable add/mul loop?

Contrast three hand-built Composites over the SAME a*b+c (which we know vectorizes):
  addmul          : a*b + c                      (control: must vectorize)
  addmul_exp      : a*b + c + exp(d)             (libm exp: scalarized, should NOT poison)
  addmul_objmode  : a*b + c + tri_gamma(d)       (objmode: hypothesis = poisons everything)

Also time fused vs the unfused split (add/mul vectorized separately + the special op
separately) to size the wall-clock cost of fusing an objmode op into cheap arithmetic.
"""

import re
import time
import warnings

import numpy as np

import pytensor.scalar as ps
import pytensor.tensor as pt
from pytensor.graph.fg import FunctionGraph
from pytensor.link.numba.dispatch.basic import numba_funcify_ensure_cache, numba_njit
from pytensor.tensor.elemwise import Elemwise

# pull the scalar Ops out of the tensor-level elemwises
_s = ps.float64("s")
TRIGAMMA = pt.tri_gamma(pt.scalar()).owner.op.scalar_op
EXP = ps.exp


def composite(kind):
    a, b, c, d = (ps.float64(n) for n in "abcd")
    base = ps.add(ps.mul(a, b), c)
    if kind == "addmul":
        return ps.Composite([a, b, c], [base]), 3
    if kind == "addmul_exp":
        return ps.Composite([a, b, c, d], [ps.add(base, EXP(d))]), 4
    if kind == "addmul_objmode":
        return ps.Composite([a, b, c, d], [ps.add(base, TRIGAMMA(d))]), 4
    raise ValueError(kind)


def njit_elemwise(comp, nin):
    ins = [pt.vector(n) for n in "ABCD"[:nin]]
    fg = FunctionGraph(ins, [Elemwise(comp)(*ins)])
    fn, _ = numba_funcify_ensure_cache(fg)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        jf = numba_njit(fn.py_func, final_function=True, cache=False)
    return jf


def asm_scan(kind):
    comp, nin = composite(kind)
    jf = njit_elemwise(comp, nin)
    args = [np.random.default_rng(i).random(4096) + 0.5 for i in range(nin)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        jf(*args)
    asm = jf.inspect_asm(list(jf.overloads)[0])
    packed = sum(len(re.findall(m, asm)) for m in ("vfmadd", "vmulpd", "vaddpd"))
    objmode = len(re.findall(r"objmode|cpython|PyObject|call_cfunc|NRT_", asm))
    vbody = "vector.body" in jf.inspect_llvm(list(jf.overloads)[0])
    print(f"  {kind:16} packed-FP(add/mul)={packed:3d}  "
          f"objmode/python markers={objmode:4d}  add/mul vectorized={'YES' if packed else 'NO'}")


def time_fused_vs_split(kind, special_pt):
    """fused: one elemwise a*b+c+special(d); split: (a*b+c) and special(d) separately."""
    n = 200_000
    rng = np.random.default_rng(0)
    A, B, C, D = (rng.random(n) + 0.5 for _ in range(4))
    a, b, c, d = (ps.float64(x) for x in "abcd")

    if kind == "addmul_exp":
        sp = EXP(d)
    else:
        sp = TRIGAMMA(d)
    fused_comp = ps.Composite([a, b, c, d], [ps.add(ps.add(ps.mul(a, b), c), sp)])
    jf_fused = njit_elemwise(fused_comp, 4)

    addmul = njit_elemwise(ps.Composite([a, b, c], [ps.add(ps.mul(a, b), c)]), 3)
    Sp, Dv = pt.vector("Dv"), None
    fg_sp = FunctionGraph([Dv := pt.vector("D")], [special_pt(Dv)])
    fn_sp, _ = numba_funcify_ensure_cache(fg_sp)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        jf_sp = numba_njit(fn_sp.py_func, final_function=True, cache=False)

    def warm():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            jf_fused(A, B, C, D)
            jf_sp(D)
            addmul(A, B, C)
    warm()

    def t(f, *a, rep=20):
        best = 1e9
        for _ in range(rep):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                s = time.perf_counter(); f(*a); best = min(best, time.perf_counter() - s)
        return best * 1e6

    tf = t(jf_fused, A, B, C, D)
    ts = t(addmul, A, B, C) + t(jf_sp, D)
    print(f"  {kind:16} fused={tf:9.1f}us  split(addmul+special)={ts:9.1f}us  "
          f"ratio={tf/ts:.2f}  {'FUSED TOO MUCH' if tf/ts>1.08 else '~tie/win'}")


def main():
    print("ASM: does the add/mul vectorize when fused with each op?")
    for k in ("addmul", "addmul_exp", "addmul_objmode"):
        asm_scan(k)
    print("\nTiming: fused vs unfused split (n=200000):")
    time_fused_vs_split("addmul_exp", pt.exp)
    time_fused_vs_split("addmul_objmode", pt.tri_gamma)


if __name__ == "__main__":
    main()
