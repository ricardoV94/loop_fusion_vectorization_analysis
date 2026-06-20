"""Test the declarative -vector-library path via llvm.set_option (per llvmlite#1441).

Exp 2 concluded the declarative veclib path was unreachable through llvmlite, but it
only inspected PipelineTuningOptions / ModulePassManager. The actual knob is the global
CL option `-vector-library=`, set BEFORE numba initializes LLVM (the same mechanism
numba uses for SVML). This script sets it, loads the backing lib, and checks whether a
function vectorizes to a veclib call -- crucially log1p/expm1, which the trivially-
vectorizable-intrinsic path (our DIY rewrite) cannot reach.

Usage: python vector_library_option.py {none|LIBMVEC-X86|SLEEFGNUABI|AMDLIBM} [op]
One config per process (set_option is global and must precede numba import).
"""

import re
import sys

import numpy as np

import llvmlite.binding as llvm

CONFIG = sys.argv[1] if len(sys.argv) > 1 else "none"
OP = sys.argv[2] if len(sys.argv) > 2 else "log1p"

_LIBS = {
    "LIBMVEC-X86": "libmvec.so.1",
    "SLEEFGNUABI": "libsleef.so.3",
    "AMDLIBM": "libamdlibm.so",
}
if CONFIG != "none":
    llvm.set_option("x", f"-vector-library={CONFIG}")
    llvm.load_library_permanently(_LIBS[CONFIG])

import pytensor.scalar as ps  # noqa: E402
import pytensor.tensor as pt  # noqa: E402
from pytensor.graph.fg import FunctionGraph  # noqa: E402
from pytensor.link.numba.dispatch.basic import (  # noqa: E402
    numba_funcify_ensure_cache,
    numba_njit,
)
from pytensor.tensor.elemwise import Elemwise  # noqa: E402

OPS = {
    "exp": (ps.exp, np.exp, lambda r, n: r.normal(size=n)),
    "log1p": (ps.log1p, np.log1p, lambda r, n: r.uniform(-0.5, 100.0, n)),
    "expm1": (ps.expm1, np.expm1, lambda r, n: r.normal(size=n)),
    "tanh": (ps.tanh, np.tanh, lambda r, n: r.normal(size=n)),
}
pt_fn, np_fn, sampler = OPS[OP]

a, b = ps.float64("a"), ps.float64("b")
comp = ps.Composite([a, b], [ps.add(pt_fn(a), b)])
A, B = pt.vector("A"), pt.vector("B")
fn, _ = numba_funcify_ensure_cache(FunctionGraph([A, B], [Elemwise(comp)(A, B)]))
jf = numba_njit(fn.py_func, final_function=True, cache=False)

rng = np.random.default_rng(0)
x = sampler(rng, 1023)
y = rng.normal(size=1023)
res = jf(x, y)
ref = np_fn(x) + y
sig = list(jf.overloads)[0]
asm = jf.inspect_asm(sig)
ir = jf.inspect_llvm(sig)

vec_syms = sorted(set(re.findall(r"(?:_ZGV\w+|Sleef_\w+|amd_\w+|__\w+)", asm)))
vec_syms = [s for s in vec_syms if OP[:3] in s.lower()]
vbody = "vector.body" in ir
scalar = len(re.findall(rf"callq\s+{OP}", asm)) + len(re.findall(rf"\${OP}@?\w*,", asm))
maxerr = float(np.max(np.abs(res - ref)))
print(f"[{CONFIG}/{OP}] vector.body={vbody}  vec_call={vec_syms or 'NONE'}  scalar_refs={scalar}")
print(f"[{CONFIG}/{OP}] max abs err vs numpy={maxerr:.3e}  allclose={np.allclose(res, ref, rtol=1e-9)}")
