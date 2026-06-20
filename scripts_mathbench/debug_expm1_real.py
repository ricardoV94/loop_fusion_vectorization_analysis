"""Real pytensor expm1 lowering: scalar fallback vs ungated poly, NO vector library.

Confirms Part 1's hand-written microkernel ratios on the actual emitted code. veclib=""
gates expm1 to scalar np.expm1; veclib="fake" ungates the polynomial but wires no library
into LLVM, so `exp` stays scalar. Ratio is poly/scalar (>1 = poly slower).
"""

import time

import numpy as np

import pytensor
import pytensor.tensor as pt


pytensor.config.numba__cache = False
N = 5_000_000
rng = np.random.default_rng(0)


def build(dtype):
    x = pt.vector("x", dtype=dtype)
    return pytensor.function([x], pt.expm1(x), mode="NUMBA")


def bench(fn, data, n=50):
    fn(data)
    best = float("inf")
    for _ in range(n):
        t = time.perf_counter()
        fn(data)
        best = min(best, time.perf_counter() - t)
    return best * 1e3


for dtype in ("float64", "float32"):
    np_dt = np.float32 if dtype == "float32" else np.float64
    pytensor.config.numba__veclib = ""
    f_scalar = build(dtype)
    pytensor.config.numba__veclib = "fake"
    f_poly = build(dtype)

    print(f"\n######## {dtype} ########")
    for name, lo, hi in [("near0", -0.5, 0.5), ("large", 2.0, 5.0), ("mixed", -5.0, 5.0)]:
        d = rng.uniform(lo, hi, N).astype(np_dt)
        ts = bench(f_scalar, d)
        tp = bench(f_poly, d)
        print(f"  {name:6s}: scalar {ts:7.2f}ms  poly {tp:7.2f}ms  ratio {tp/ts:.2f}x")
