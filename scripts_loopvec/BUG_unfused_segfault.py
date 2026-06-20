"""REPRODUCER (for another day): segfault compiling an UNFUSED multi-exp + cython graph.

Status: documented, NOT yet investigated. Discovered during the fusion-vectorization study
(loop_vectorization.md, Experiment 12).

What crashes: `exp(a)+exp(b)+exp(c)+exp(d)+psi(e)` compiled with elemwise fusion DISABLED
(`get_mode("NUMBA").excluding("elemwise_fusion")`) -> core dump (SIGSEGV/SIGABRT) during
compile/first call. `psi` resolves to scipy.special.cython_special via a function pointer
(see pytensor/link/numba/dispatch/scalar.py wrap_cython_function).

What does NOT crash (known):
  - The SAME graph compiled FUSED (default NUMBA mode) -> fine.
  - The same graph unfused WITH the veclib monkeypatch installed
    (scripts_loopvec/veclib_patch.py) -> fine. The patch rewrites the vector exp intrinsics
    to libmvec and registers symbols before final codegen; something in that path avoids the
    crash (symbol registration? module reparse? unknown).

Env when found: numba 0.64, llvmlite 0.46 (LLVM 20.1.8), Python 3.13, Fedora, znver1.

Leads to try another day (delta-debug from here):
  - Reduce: does `exp(a)+psi(b)` unfused crash, or is the multi-exp count required?
  - Is it the cython function-pointer call (wrap_cython_function) or the scalarized
    @llvm.exp.vNf64 lowering, or their interaction, or NRT refcount pruning?
  - Try NUMBA_DUMP_OPTIMIZED / NUMBA_DEBUG and a faulthandler traceback to find the frame.
  - Try other cython_special ops (gamma, erf via generic path) + multi-exp to see scope.
  - Bisect: does it reproduce on numba 0.61/llvmlite 0.44 (the #10060 issue stack)?

Run (WILL CRASH the process): .venv/bin/python scripts_loopvec/BUG_unfused_segfault.py
"""
import faulthandler
import warnings

import numpy as np

faulthandler.enable()

import pytensor.tensor as pt
from pytensor import function, get_mode

NOFUSE = get_mode("NUMBA").excluding("elemwise_fusion")


def main():
    n = 16384
    rng = np.random.default_rng(0)
    vals = [rng.random(n) + 0.5 for _ in range(5)]
    a, b, c, d, e = (pt.vector(x) for x in "abcde")
    out = pt.exp(a) + pt.exp(b) + pt.exp(c) + pt.exp(d) + pt.psi(e)
    print("compiling UNFUSED exp*4 + psi (expected to crash)...", flush=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f = function([a, b, c, d, e], out, mode=NOFUSE, trust_input=True,
                     on_unused_input="ignore")
        r = f(*vals)
    print("did NOT crash; finite:", np.isfinite(r).all())


if __name__ == "__main__":
    main()
