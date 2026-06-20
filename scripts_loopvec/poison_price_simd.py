"""Experiment 19: how the "poison price" shifts once log1p/expm1/softplus vectorize.

Background (loop_vectorization.md, Exp 12 & 16): fusing a *poison* op -- a cython_special
opaque C call (`psi`), an objmode fallback, or an `inc`-scatter RMW -- into a vectorizable
loop scalarizes the WHOLE loop. The wall-clock cost of that scalarization is real only when
the co-fused value-compute is HEAVY and VECTORIZABLE. Formally:

    poison_price  =  cost_fused - cost_unfused
                 ~=  (scalar_V - vector_V)  -  (one saved array pass)

so fusion LOSES (price > 0) exactly when V's vectorization speedup `scalar_V - vector_V`
exceeds the array pass fusion saves. Before this branch that bit only for the libmvec MVP
set {exp, log, sin, cos, pow, tan}. `softplus`, `log1p`, `expm1` did NOT vectorize (Exp 17:
LoopVectorizer cost-model refuses log1p/expm1; softplus's `log1p` op + branches), so
`scalar_V == vector_V` for them and the price was <= 0 -- co-fusing a poison was a wash.

This branch (commit ac8772a0, "SIMD/cache friendly log1p, expm1, softplus") reformulates
those ops to lower to a vectorizable `exp`/`log` (log1p -> corrected log(1+x)*x/((1+x)-1);
expm1 -> poly-near-0 + exp; softplus -> max(x,0)+log1p(exp(-|x|)) via the log form). Under
`numba__veclib` they now vectorize -- so `scalar_V > vector_V` for them too, and the poison
price flips positive when they are heavy. They move from the "free to co-fuse with a poison"
column into the "co-fusing a poison costs Nx" column. softplus is THE dominant ADVI/logp
transcendental, so the blast radius is far larger than the original exp-only finding.

Run in TWO processes to compare the two worlds cleanly (veclib is a process-global LLVM
option):

    python poison_price_simd.py scalar    # old world: no vector library, numba__veclib=""
    python poison_price_simd.py libmvec    # new world: glibc libmvec wired, numba__veclib set

For each heavy op H it times, at a cache-resident size:
  Part A  fused `H(a)+psi(b)` vs unfused (excluding elemwise_fusion)
  Part B  fused `out[idx].inc(H(y))` vs unfused (excluding fuse_indexed_into_elemwise)
The hypothesis: ratios ~1.0 (wash) under `scalar`, and >1.10 (FUSED LOSES) for
softplus/log1p/expm1 under `libmvec` -- the same flip exp already showed pre-branch.
"""
import sys
import time
import warnings

# Vector library must be wired before numba builds its target machine.
MODE = sys.argv[1] if len(sys.argv) > 1 else "scalar"
if MODE == "libmvec":
    import llvmlite.binding as llvm

    llvm.set_option("", "-vector-library=LIBMVEC-X86")  # "LIBMVEC" on LLVM >= 21
    llvm.load_library_permanently("libmvec.so.1")

import numpy as np

import pytensor
import pytensor.tensor as pt
from pytensor import function, get_mode

pytensor.config.numba__veclib = "libmvec" if MODE == "libmvec" else ""

NUMBA = get_mode("NUMBA")
NOFUSE_ELEM = NUMBA.excluding("elemwise_fusion")
NOFUSE_IDX = NUMBA.excluding("fuse_indexed_into_elemwise")

# Heavy vectorizable value-compute. exp/log are the pre-branch MVP set (control: already
# vectorized before this branch); softplus/log1p/expm1 are the NEW ones this branch added.
# Each is applied 4x (stacked) so the per-element compute is heavy relative to one array
# pass -- the regime where the poison price is visible in wall-clock.
HEAVY = {
    "exp   (control, MVP)": lambda x: pt.exp(x) + pt.exp(2.0 * x) + pt.exp(3.0 * x) + pt.exp(0.5 * x),
    "softplus (NEW)": lambda x: pt.softplus(x) + pt.softplus(2.0 * x) + pt.softplus(3.0 * x) + pt.softplus(0.5 * x),
    "log1p (NEW)": lambda x: pt.log1p(x) + pt.log1p(2.0 * x) + pt.log1p(3.0 * x) + pt.log1p(0.5 * x),
    "expm1 (NEW)": lambda x: pt.expm1(x) + pt.expm1(2.0 * x) + pt.expm1(3.0 * x) + pt.expm1(0.5 * x),
}


def t(f, *a, rep=60):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f(*a)
        best = 1e9
        for _ in range(rep):
            s = time.perf_counter()
            f(*a)
            best = min(best, time.perf_counter() - s)
    return best * 1e6


def verdict(r):
    return "FUSED LOSES" if r > 1.10 else ("fused wins" if r < 0.90 else "~wash")


def part_a(n, dtype):
    """cython psi poison co-fused with a heavy op."""
    print(f"\n=== Part A: H(a) + psi(b), fused vs unfused (excluding elemwise_fusion), "
          f"n={n} {dtype} ===")
    print(f"{'heavy op':22} {'fused us':>9} {'unfused us':>11} {'ratio':>7}  verdict")
    rng = np.random.default_rng(0)
    # in-domain: log1p needs x > -1; keep positive so all four ops are well-defined.
    a = (rng.random(n) * 0.5 + 0.1).astype(dtype)
    b = (rng.random(n) * 0.5 + 0.1).astype(dtype)
    for label, hfn in HEAVY.items():
        va = pt.vector("a", dtype=dtype)
        vb = pt.vector("b", dtype=dtype)
        out = hfn(va) + pt.psi(vb)
        ff = function([va, vb], out, mode=NUMBA, trust_input=True)
        fu = function([va, vb], out, mode=NOFUSE_ELEM, trust_input=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ok = np.allclose(ff(a, b), fu(a, b), rtol=1e-4)
        tf, tu = t(ff, a, b), t(fu, a, b)
        r = tf / tu
        print(f"{label:22} {tf:9.1f} {tu:11.1f} {r:7.2f}  {verdict(r)}  ok={ok}")


def part_b(W, dtype):
    """inc-scatter RMW poison co-fused with a heavy op."""
    print(f"\n=== Part B: out[idx].inc(H(y)), fused vs unfused "
          f"(excluding fuse_indexed_into_elemwise), W={W} {dtype} ===")
    print(f"{'heavy op':22} {'target n':>9} {'fused us':>9} {'unfused us':>11} {'ratio':>7}  verdict")
    rng = np.random.default_rng(0)
    y = (rng.random(W) * 0.5 + 0.1).astype(dtype)
    for label, hfn in HEAVY.items():
        for n in (256, 65536):  # tiny (L1-resident RMW) and large scatter target
            out = pt.vector("out", dtype=dtype)
            idx = pt.vector("idx", dtype="int64")
            vy = pt.vector("y", dtype=dtype)
            res = out[idx].inc(hfn(vy))
            ff = function([out, idx, vy], res, mode=NUMBA, trust_input=True)
            fu = function([out, idx, vy], res, mode=NOFUSE_IDX, trust_input=True)
            ov = rng.random(n).astype(dtype)
            iv = rng.integers(0, n, W)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ok = np.allclose(ff(ov.copy(), iv, y), fu(ov.copy(), iv, y), rtol=1e-4)
            tf = t(ff, ov.copy(), iv, y)
            tu = t(fu, ov.copy(), iv, y)
            r = tf / tu
            print(f"{label:22} {n:>9} {tf:9.1f} {tu:11.1f} {r:7.2f}  {verdict(r)}  ok={ok}")


def main():
    print(f"==== MODE={MODE}  numba__veclib={pytensor.config.numba__veclib!r} ====")
    part_a(16384, "float64")
    part_b(65536, "float64")


if __name__ == "__main__":
    main()
