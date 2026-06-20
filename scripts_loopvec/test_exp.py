"""Quick before/after for the veclib exp patch. Run with/without --patch.

  .venv/bin/python scripts_loopvec/test_exp.py            # baseline
  .venv/bin/python scripts_loopvec/test_exp.py --patch    # libmvec vector exp

Uses a cache-resident size (compute-bound) so the SIMD exp speedup is visible; at large
sizes the op is memory-bound and all converge.
"""
import sys
import time

import numpy as np

sys.path.insert(0, "scripts_loopvec")
PATCHED = "--patch" in sys.argv
if PATCHED:
    from veclib_patch import install

    print("installed libmvec symbols:", len(install()))

import pytensor.tensor as pt
from pytensor.graph.fg import FunctionGraph
from pytensor.link.numba.dispatch.basic import numba_funcify_ensure_cache, numba_njit


def t(fn, *a, rep=500):
    fn(*a)
    best = 1e9
    for _ in range(rep):
        s = time.perf_counter()
        fn(*a)
        best = min(best, time.perf_counter() - s)
    return best * 1e6


# compile with cache=False so the patch's compile-time rewrite always applies
# (numba's on-disk cache otherwise returns a stale unpatched binary)
x = pt.vector("x")
fn_src, _ = numba_funcify_ensure_cache(FunctionGraph([x], [pt.exp(x)]))
f = numba_njit(fn_src.py_func, final_function=True, cache=False)

for n in (2000, 10000):
    xv = np.random.default_rng(0).standard_normal(n)
    np.testing.assert_allclose(np.ravel(f(xv)), np.exp(xv), rtol=1e-9)
    tp, tn = t(f, xv), t(lambda: np.exp(xv))
    tag = "PATCHED" if PATCHED else "baseline"
    print(f"[{tag}] n={n:6d}  pytensor {tp:7.2f}us  numpy {tn:7.2f}us  pt/np={tp/tn:.2f}")
