"""Compare veclib backends in the real PyTensor->numba path: codegen + accuracy + speed.

One backend per process (the rewrite hook & any dump env are global). Usage:
    python scripts_loopvec/sleef_compare.py {base|libmvec|sleef-u10|sleef-u35} [op]

`op` defaults to `log`; pick any of the keys in OPS below (e.g. `log1p`, `expm1`).
Reports the vector-math symbol that appears in the asm (proof the rewrite fired), max
abs err vs numpy (accuracy tier), and cache-resident timing vs numpy at a few sizes.
"""

import re
import sys
import time

import numpy as np

sys.path.insert(0, "scripts_loopvec")

BACKEND = sys.argv[1] if len(sys.argv) > 1 else "base"
if BACKEND != "base":
    from veclib_multi import install

    syms = install(BACKEND)
    print(f"[{BACKEND}] registered {len(syms)} symbols, e.g. {syms[:3]}")

import pytensor.scalar as ps
import pytensor.tensor as pt
from pytensor.graph.fg import FunctionGraph
from pytensor.link.numba.dispatch.basic import numba_funcify_ensure_cache, numba_njit
from pytensor.tensor.elemwise import Elemwise

# op key -> (pytensor scalar fn, numpy fn, input sampler, llvm intrinsic stem)
OPS = {
    "log": (ps.log, np.log, lambda r, n: r.uniform(0.1, 100.0, n), "log"),
    "log1p": (ps.log1p, np.log1p, lambda r, n: r.uniform(-0.5, 100.0, n), "log1p"),
    "expm1": (ps.expm1, np.expm1, lambda r, n: r.normal(size=n), "expm1"),
    "exp": (ps.exp, np.exp, lambda r, n: r.normal(size=n), "exp"),
    "exp2": (ps.exp2, np.exp2, lambda r, n: r.normal(size=n), "exp2"),
    "log2": (ps.log2, np.log2, lambda r, n: r.uniform(0.1, 100.0, n), "log2"),
}
OP = sys.argv[2] if len(sys.argv) > 2 else "log"
pt_fn, np_fn, sampler, stem = OPS[OP]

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

vec_syms = sorted(set(re.findall(r"(?:_ZGV\w+|Sleef_\w+)", asm)))
vec_syms = [s for s in vec_syms if stem in s]
has_intrinsic = bool(re.search(rf"@llvm\.{stem}\.v\d+f64", str(jf.inspect_llvm(sig))))
scalar_call = len(re.findall(rf"callq\s+{stem}", asm)) + len(re.findall(rf"\${stem},", asm))
maxerr = float(np.max(np.abs(res - ref)))
ulp = maxerr / np.spacing(np.abs(ref)).max()
print(f"[{BACKEND}/{OP}] llvm.{stem}.vNf64 intrinsic emitted: {has_intrinsic}")
print(f"[{BACKEND}/{OP}] vec symbol in asm: {vec_syms or 'NONE (scalar)'}  scalar_{stem}_refs={scalar_call}")
print(f"[{BACKEND}/{OP}] max abs err vs numpy: {maxerr:.3e}  (~{ulp:.1f} ULP)  "
      f"allclose={np.allclose(res, ref, rtol=1e-9, atol=0)}")


def timeit(f, *a, rep=100):
    best = float("inf")
    for _ in range(rep):
        t = time.perf_counter()
        f(*a)
        best = min(best, time.perf_counter() - t)
    return best * 1e6


for n in (2000, 10000):
    xs = sampler(rng, n)
    ys = rng.normal(size=n)
    jf(xs, ys)
    t_pt = timeit(jf, xs, ys)
    t_np = timeit(lambda: np_fn(xs) + ys)
    print(f"[{BACKEND}/{OP}] n={n:>6}: pt {t_pt:7.1f} us | numpy {t_np:7.1f} us | "
          f"pt/np {t_pt / t_np:.2f}x")
