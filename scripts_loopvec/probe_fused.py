"""Probe REAL FusedElemwise (indexed read/write/reduce) kernels for vectorization.

We let the `fuse_indexed_into_elemwise` rewrite fire (full NUMBA mode), grab the
optimized fgraph (which now contains a FusedElemwise OpFromGraph), then re-funcify
+ njit it with cache disabled so we can inspect the generated LLVM/ASM.

Usage: python scripts_loopvec/probe_fused.py <case>
"""

import re
import sys

import numpy as np

import pytensor.tensor as pt
from pytensor import function, get_mode
from pytensor.link.numba.dispatch.basic import (
    numba_funcify_ensure_cache,
    numba_njit,
)
from pytensor.tensor.rewriting.fused_elemwise import FusedElemwise

NUMBA_MODE = get_mode("NUMBA")


def build(case):
    rng = np.random.default_rng(0)
    n, m = 4096, 4096
    if case == "fread":  # indexed read + arithmetic
        x = pt.vector("x", shape=(n,))
        y = pt.vector("y", shape=(m,))
        idx = pt.lvector("idx")
        out = x[idx] * 2.0 + y
        args = [rng.normal(size=n), rng.normal(size=m), rng.integers(0, n, size=m)]
        return [x, y, idx], out, args

    if case == "fread_exp":  # indexed read + transcendental
        x = pt.vector("x", shape=(n,))
        y = pt.vector("y", shape=(m,))
        idx = pt.lvector("idx")
        out = pt.exp(x[idx]) + y
        args = [rng.normal(size=n), rng.normal(size=m), rng.integers(0, n, size=m)]
        return [x, y, idx], out, args

    if case == "fwrite":  # indexed write (scatter add)
        x = pt.vector("x", shape=(n,))
        y = pt.vector("y", shape=(m,))
        idx = pt.lvector("idx")
        out = x[idx].inc(y * 2.0)
        args = [rng.normal(size=n), rng.normal(size=m), rng.integers(0, n, size=m)]
        return [x, y, idx], out, args

    if case == "freduce":  # indexed read + arithmetic + reduce over axis
        x = pt.vector("x", shape=(n,))
        y = pt.matrix("y", shape=(64, 64))
        idx = pt.lmatrix("idx")
        out = pt.sum(x[idx] + y, axis=1)
        args = [
            rng.normal(size=n),
            rng.normal(size=(64, 64)),
            rng.integers(0, n, size=(64, 64)),
        ]
        return [x, y, idx], out, args

    raise SystemExit(f"unknown case {case!r}")


VEC_ASM = ("vfmadd", "vmulpd", "vaddpd", "vsubpd", "vmaxpd", "vminpd")
GATHER_ASM = ("vgatherqpd", "vgatherdpd", "vpgatherqq", "vscatterqpd")


def main():
    case = sys.argv[1]
    inputs, output, args = build(case)
    fn = function(inputs, output, mode=NUMBA_MODE, trust_input=True)
    fn(*args)
    fgraph = fn.maker.fgraph
    fused = [n for n in fgraph.toposort() if isinstance(n.op, FusedElemwise)]
    print(f"=== fused case: {case} ===")
    print(f"FusedElemwise nodes in graph: {len(fused)}  "
          f"{'(GOOD: fusion fired)' if fused else '(WARNING: no fusion!)'}")

    f2, _ = numba_funcify_ensure_cache(fgraph)
    jf = numba_njit(f2.py_func, final_function=True, cache=False)
    jf(*args)
    sig = list(jf.overloads)[0]
    llvm = jf.inspect_llvm(sig)
    asm = jf.inspect_asm(sig)

    n_vecbody = len(re.findall(r"vector\.body", llvm))
    scalar_exp = len(re.findall(r"@(?:exp|llvm\.exp\.f)", llvm))
    vec_exp = len(re.findall(r"<\d+ x double> @llvm\.exp", llvm))
    vec_asm = {k: len(re.findall(k, asm)) for k in VEC_ASM}
    gather_asm = {k: len(re.findall(k, asm)) for k in GATHER_ASM}
    print(f"vector.body blocks (module-global): {n_vecbody}")
    print(f"scalar exp refs in IR : {scalar_exp}   vector exp intrinsics: {vec_exp}")
    print(f"packed-FP asm ops     : {sum(vec_asm.values())}  "
          f"{{{', '.join(f'{k}:{v}' for k, v in vec_asm.items() if v)}}}")
    g = {k: v for k, v in gather_asm.items() if v}
    print(f"hw gather/scatter asm : {g if g else 'none'}")


if __name__ == "__main__":
    main()
