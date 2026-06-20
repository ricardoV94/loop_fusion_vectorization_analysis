"""The MIDDLE tier: an opaque-but-fast cython_special C call (psi) fused into add/mul.

Three tiers on the SAME a*b+c:
  exp  (libm)            -> LLVM recognizes it, widens to @llvm.exp.vNf64; does NOT poison
  psi  (cython_special)  -> opaque C-pointer call, no intrinsic; HYPOTHESIS: poisons SIMD
  tri_gamma (objmode)    -> Python callback; catastrophic (~21us/elem), Exp 6

We check (a) does add/mul still vectorize (packed pd vs scalar sd), and (b) fused-vs-unfused
wall-clock (real graph, excluding elemwise_fusion) -- is NOT fusing a win for the opaque
cython tier (vectorize add/mul separately + call psi separately)?
"""
import re
import sys
import time
import warnings

import numpy as np

sys.path.insert(0, "scripts_loopvec")

import pytensor.scalar as ps
import pytensor.tensor as pt
from pytensor import function, get_mode
from pytensor.graph.fg import FunctionGraph
from pytensor.link.numba.dispatch.basic import numba_funcify_ensure_cache, numba_njit
from pytensor.tensor.elemwise import Elemwise

NUMBA = get_mode("NUMBA")
NOFUSE = NUMBA.excluding("elemwise_fusion")

PSI = pt.psi(pt.scalar()).owner.op.scalar_op
SPECIALS = {"exp": (ps.exp, pt.exp), "psi": (PSI, pt.psi)}


def njit_composite(scalar_special):
    a, b, c, d = (ps.float64(n) for n in "abcd")
    comp = ps.Composite([a, b, c, d], [ps.add(ps.add(ps.mul(a, b), c), scalar_special(d))])
    ins = [pt.vector(n) for n in "ABCD"]
    fg = FunctionGraph(ins, [Elemwise(comp)(*ins)])
    fn, _ = numba_funcify_ensure_cache(fg)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        jf = numba_njit(fn.py_func, final_function=True, cache=False)
    return jf


def t(f, *a, rep=40):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f(*a)
        best = 1e9
        for _ in range(rep):
            s = time.perf_counter()
            f(*a)
            best = min(best, time.perf_counter() - s)
    return best * 1e6


def main():
    print("=== ASM: does a*b+c stay SIMD when fused with each special op? ===")
    # control
    a, b, c = (ps.float64(n) for n in "abc")
    ins = [pt.vector(n) for n in "ABC"]
    fn, _ = numba_funcify_ensure_cache(
        FunctionGraph(ins, [Elemwise(ps.Composite([a, b, c], [ps.add(ps.mul(a, b), c)]))(*ins)])
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        jc = numba_njit(fn.py_func, final_function=True, cache=False)
        jc(*[np.random.random(4096) + 0.5 for _ in range(3)])
    asm = jc.inspect_asm(list(jc.overloads)[0])
    print(f"  {'control a*b+c':22} packed_pd={len(re.findall(r'v(?:mul|add|fmadd[0-9]*)pd', asm)):2d}  "
          f"scalar_sd={len(re.findall(r'v(?:mul|add)sd', asm)):2d}")
    for name, (sc, _) in SPECIALS.items():
        jf = njit_composite(sc)
        args = [np.random.random(4096) + 0.5 for _ in range(4)]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            jf(*args)
        asm = jf.inspect_asm(list(jf.overloads)[0])
        pd = len(re.findall(r"v(?:mul|add|fmadd[0-9]*)pd", asm))
        sd = len(re.findall(r"v(?:mul|add)sd", asm))
        vbody = "vector.body" in jf.inspect_llvm(list(jf.overloads)[0])
        print(f"  {'a*b+c + ' + name + '(d)':22} packed_pd={pd:2d}  scalar_sd={sd:2d}  "
              f"vector.body={vbody}  -> add/mul {'SIMD' if pd > sd else 'SCALAR(poisoned)'}")

    print("\n=== Timing fused vs unfused (real graph, n=100000) ===")
    n = 100000
    rng = np.random.default_rng(0)
    A, B, C, D = (rng.random(n) + 0.5 for _ in range(4))
    for name, (_, pt_special) in SPECIALS.items():
        va = [pt.vector(x) for x in "abcd"]
        out = va[0] * va[1] + va[2] + pt_special(va[3])
        ff = function(va, out, mode=NUMBA, trust_input=True)
        fu = function(va, out, mode=NOFUSE, trust_input=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ok = np.allclose(ff(A, B, C, D), fu(A, B, C, D))
        tf, tu = t(ff, A, B, C, D), t(fu, A, B, C, D)
        print(f"  a*b+c+{name}(d):  fused={tf:8.1f}us unfused={tu:8.1f}us "
              f"ratio={tf / tu:.2f}  ok={ok}  "
              f"{'(fusion wins)' if tf/tu < 0.92 else '(fused too much)' if tf/tu > 1.08 else '(~tie)'}")


if __name__ == "__main__":
    main()
