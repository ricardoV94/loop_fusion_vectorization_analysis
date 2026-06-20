"""Benchmark the real PyTensor numba lowerings for softplus / log1p / expm1 /
log1mexp, over float64 and float32, under different vector-math backends.

Usage:
    python debug_pytensor_veclib.py scalar    # no vector library, numba__veclib=""
    python debug_pytensor_veclib.py libmvec    # glibc libmvec (AVX2 ifunc)
    python debug_pytensor_veclib.py amdlibm    # AOCL AMDLIBM (crashes on Zen1 for log)

The vector library must be wired before numba builds its target machine, so it
happens at the very top, before importing pytensor."""

import sys
import time


MODE = sys.argv[1] if len(sys.argv) > 1 else "scalar"
AMDLIB = "/home/ricardo/.local/opt/amd-libm/lib/libalm.so"

if MODE == "libmvec":
    import llvmlite.binding as llvm

    llvm.set_option("", "-vector-library=LIBMVEC-X86")
    llvm.load_library_permanently("libmvec.so.1")
elif MODE == "amdlibm":
    import llvmlite.binding as llvm

    llvm.set_option("", "-vector-library=AMDLIBM")
    llvm.load_library_permanently(AMDLIB)

import numpy as np

import pytensor
import pytensor.tensor as pt
from pytensor.scalar.basic import upgrade_to_float
from pytensor.scalar.math import Softplus
from pytensor.tensor.elemwise import Elemwise


pytensor.config.numba__veclib = MODE if MODE in ("libmvec", "amdlibm") else ""


def build(expr_fn, dtype):
    x = pt.vector("x", dtype=dtype)
    return pytensor.function([x], expr_fn(x), mode="NUMBA")


def softplus_expr(x):
    return Elemwise(Softplus(upgrade_to_float))(x)


def bench(fn, data, n=50):
    fn(data)  # compile
    best = float("inf")
    for _ in range(n):
        t = time.perf_counter()
        fn(data)
        best = min(best, time.perf_counter() - t)
    return best * 1e3  # ms


N = 5_000_000
rng = np.random.default_rng(0)
print(f"==== MODE={MODE}  numba__veclib={pytensor.config.numba__veclib!r} ====")

for dtype in ("float64", "float32"):
    np_dt = np.float32 if dtype == "float32" else np.float64
    print(f"\n######## {dtype} ########")

    f_sp = build(softplus_expr, dtype)
    print("-- softplus --")
    for name, lo, hi in [("all-pos", 0, 30), ("all-neg", -30, 0), ("mixed", -30, 30)]:
        d = rng.uniform(lo, hi, N).astype(np_dt)
        print(f"  {name:8s}: {bench(f_sp, d):7.2f} ms")

    f_l = build(pt.log1p, dtype)
    d = rng.uniform(-0.5, 5.0, N).astype(np_dt)
    print(f"-- log1p (-0.5..5): {bench(f_l, d):7.2f} ms")

    f_e = build(pt.expm1, dtype)
    print("-- expm1 --")
    for name, lo, hi in [("near0", -0.5, 0.5), ("large", 2.0, 5.0), ("mixed", -5.0, 5.0)]:
        d = rng.uniform(lo, hi, N).astype(np_dt)
        print(f"  {name:8s}: {bench(f_e, d):7.2f} ms")

    f_lm = build(pt.log1mexp, dtype)
    d = rng.uniform(-5.0, -0.01, N).astype(np_dt)  # spans both branches of log1mexp
    print(f"-- log1mexp (-5..-0.01): {bench(f_lm, d):7.2f} ms")
