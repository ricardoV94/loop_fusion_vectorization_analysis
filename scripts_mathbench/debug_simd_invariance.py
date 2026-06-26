"""Is libmvec-vectorized transcendental timing INVARIANT over the input domain (unlike scalar
glibc log/log1p, which have data-dependent fast/slow paths)? If so, the corrected log1p's
domain-dependent slowdown disappears under a vector library.

Wires libmvec into LLVM before importing numba. Times, across input ranges:
  vec_log      : np.log(x)            -- vectorizes -> libmvec vector log
  vec_corr_l1p : corrected log1p      -- vectorizes (branchless select + log)
  scalar_l1p   : np.log1p(x)          -- NO libmvec vector form, stays scalar (control)
Constant ms across ranges => time-invariant.
"""

import time

import llvmlite.binding as llvm


llvm.set_option("", "-vector-library=LIBMVEC-X86")
llvm.load_library_permanently("libmvec.so.1")

import re

import numba
import numpy as np


one = np.float64(1.0)


@numba.njit(fastmath=False)
def vec_log(x, o):
    for i in range(x.shape[0]):
        o[i] = np.log(x[i])


@numba.njit(fastmath=False)
def vec_corr_l1p(x, o):
    for i in range(x.shape[0]):
        xi = x[i]
        u = one + xi
        um1 = u - one
        o[i] = xi if um1 == 0 else np.log(u) * xi / um1


@numba.njit(fastmath=False)
def scalar_l1p(x, o):
    for i in range(x.shape[0]):
        o[i] = np.log1p(x[i])


def bench(fn, x, out, n=50):
    fn(x, out)
    best = float("inf")
    for _ in range(n):
        t = time.perf_counter()
        fn(x, out)
        best = min(best, time.perf_counter() - t)
    return best * 1e3


# Confirm libmvec is actually engaged (vector symbol in the asm of vec_log).
vec_log.compile((numba.float64[::1], numba.float64[::1]))
asm = vec_log.inspect_asm(vec_log.signatures[0])
syms = sorted(set(re.findall(r"_ZGV\w*", asm)))
print(f"libmvec vector symbols in vec_log asm: {syms if syms else 'NONE (not vectorized!)'}")

N = 5_000_000
rng = np.random.default_rng(0)
out = np.empty(N)

# log domain is x>0; pick ranges that stress scalar log's near-1 vs elsewhere paths.
print("\nvec_log (np.log) across positive ranges:")
for label, lo, hi in [
    ("near1 (0.9,1.1)", 0.9, 1.1),
    ("near0 (1e-4,1e-2)", 1e-4, 1e-2),
    ("mid   (0.5,6)", 0.5, 6.0),
    ("large (1,100)", 1.0, 100.0),
]:
    x = rng.uniform(lo, hi, N)
    print(f"  {label:18s}: {min(bench(vec_log, x, out) for _ in range(2)):6.1f} ms")

print("\nvec_corr_l1p (corrected log1p, vectorizes) vs scalar_l1p (np.log1p, scalar) by arg range:")
for label, lo, hi in [
    ("deep  (-1e-4,1e-4)", -1e-4, 1e-4),
    ("small (-0.1,0.1)", -0.1, 0.1),
    ("mid   (-0.5,0.5)", -0.5, 0.5),
    ("bench (-0.5,5)", -0.5, 5.0),
    ("large (0,100)", 0.0, 100.0),
]:
    x = rng.uniform(lo, hi, N)
    tv = min(bench(vec_corr_l1p, x, out) for _ in range(2))
    ts = min(bench(scalar_l1p, x, out) for _ in range(2))
    print(f"  {label:19s}: corrected(SIMD) {tv:6.1f} ms   native log1p(scalar) {ts:6.1f} ms")
