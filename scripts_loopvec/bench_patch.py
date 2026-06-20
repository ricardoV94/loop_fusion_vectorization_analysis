"""Time exp(x)+y: PyTensor-numba kernel (base or patched) vs numpy. Run per-process."""
import sys
import time

import numpy as np

sys.path.insert(0, "scripts_loopvec")
if "--patch" in sys.argv:
    from veclib_patch import install

    install()

import pytensor.scalar as ps
import pytensor.tensor as pt
from pytensor.graph.fg import FunctionGraph
from pytensor.link.numba.dispatch.basic import numba_funcify_ensure_cache, numba_njit
from pytensor.tensor.elemwise import Elemwise

a, b = ps.float64("a"), ps.float64("b")
comp = ps.Composite([a, b], [ps.add(ps.exp(a), b)])
A, B = pt.vector("A"), pt.vector("B")
fn, _ = numba_funcify_ensure_cache(FunctionGraph([A, B], [Elemwise(comp)(A, B)]))
jf = numba_njit(fn.py_func, final_function=True, cache=False)

n = 1_000_000
x = np.random.default_rng(0).normal(size=n)
y = np.random.default_rng(1).normal(size=n)
jf(x, y)  # warm/compile


def timeit(f, *a, rep=50):
    best = float("inf")
    for _ in range(rep):
        t = time.perf_counter()
        f(*a)
        best = min(best, time.perf_counter() - t)
    return best * 1e6  # us


tag = "PATCH" if "--patch" in sys.argv else "BASE "
t_pt = timeit(jf, x, y)
t_np = timeit(lambda: np.exp(x) + y)
print(f"[{tag}] pytensor-numba: {t_pt:8.1f} us   numpy: {t_np:8.1f} us   "
      f"ratio pt/np = {t_pt / t_np:.2f}x")
