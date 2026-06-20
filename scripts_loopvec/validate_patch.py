"""Validate the veclib monkeypatch inside the real PyTensor->numba compile path.

Compares the generated kernel for a transcendental Composite WITH vs WITHOUT the patch:
expect the scalar `callq exp` in the hot loop to collapse to a libmvec vector call.
Also checks numerical correctness vs a pure-numpy reference.
"""

import re
import sys

import numpy as np


def compile_case():
    import pytensor.scalar as ps
    import pytensor.tensor as pt
    from pytensor.graph.fg import FunctionGraph
    from pytensor.link.numba.dispatch.basic import (
        numba_funcify_ensure_cache,
        numba_njit,
    )
    from pytensor.tensor.elemwise import Elemwise

    a, b = ps.float64("a"), ps.float64("b")
    comp = ps.Composite([a, b], [ps.add(ps.exp(a), b)])
    A, B = pt.vector("A"), pt.vector("B")
    out = Elemwise(comp)(A, B)
    fgraph = FunctionGraph([A, B], [out])
    fn, _ = numba_funcify_ensure_cache(fgraph)
    jf = numba_njit(fn.py_func, final_function=True, cache=False)
    x = np.random.default_rng(0).normal(size=1023)
    y = np.random.default_rng(1).normal(size=1023)
    res = jf(x, y)
    sig = list(jf.overloads)[0]
    asm = jf.inspect_asm(sig)
    return asm, res, np.exp(x) + y


def scan(tag, asm):
    vexp = sorted(set(re.findall(r"_ZGV\w+_(?:exp|log|sin|cos)", asm)))
    scal = len(re.findall(r"movabsq\s+\$exp,", asm)) + len(re.findall(r"callq\s+exp", asm))
    vec_pd = sum(len(re.findall(m, asm)) for m in ("vfmadd", "vaddpd", "vmulpd"))
    print(f"[{tag}] libmvec vector calls: {vexp or 'NONE'}")
    print(f"[{tag}] scalar exp refs in asm: {scal}   packed-FP ops: {vec_pd}")


def main():
    patched = "--patch" in sys.argv
    if patched:
        from veclib_patch import install

        syms = install()
        print(f"installed; registered {len(syms)} libmvec symbols")
    asm, res, ref = compile_case()
    scan("PATCH" if patched else "BASE", asm)
    print(f"correctness max abs err vs numpy: {np.max(np.abs(res - ref)):.3e}  "
          f"allclose={np.allclose(res, ref, rtol=1e-12, atol=0)}")


if __name__ == "__main__":
    sys.path.insert(0, "scripts_loopvec")
    main()
