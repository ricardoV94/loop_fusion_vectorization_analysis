"""Follow-up: is CONSTANT division leaving money on the table?

Exp 14 found runtime-variable `a//b` scalarizes (scalar idiv). With a COMPILE-TIME constant
divisor LLVM *could* replace integer division with magic-number multiply+shift (vectorizable
for int32; power-of-2 floor-div is a pure arithmetic shift). Does PyTensor's numba backend get
that? Ground truth is TIMING + the hot-loop asm (magic-number lowering is a BACKEND/isel
transform — it never shows in LLVM IR, which keeps `sdiv i64 %x, 7` regardless; so IR is
misleading and we measure wall-clock + asm mnemonics instead).

Verdict (see HEADLINE): float `/const` vectorizes (reciprocal mul); integer `//const` does NOT
(scalar idiv ~10x slower than a vector op) — even for powers of 2 — because PyTensor's `//` is
Python FLOOR division (trunc-divide + remainder + sign-correction), and that multi-op pattern
neither simplifies to a shift nor magic-number-vectorizes. int64 additionally has no AVX2
64-bit vector high-multiply, so magic-number vectorization is impossible there regardless.
"""
import re
import sys
import time
import warnings

import numpy as np

sys.path.insert(0, "scripts_loopvec")

import pytensor
import pytensor.tensor as pt
from pytensor import function, get_mode
from pytensor.link.numba.dispatch.basic import numba_funcify_ensure_cache, numba_njit

pytensor.config.numba__veclib = False
NUMBA = get_mode("NUMBA")


def t(f, *a, rep=200):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f(*a)
        best = 1e9
        for _ in range(rep):
            s = time.perf_counter()
            f(*a)
            best = min(best, time.perf_counter() - s)
    return best * 1e6


def hotloop_markers(inputs, out, npin):
    fn = function(inputs, out, mode=NUMBA, trust_input=True)
    fn(*npin)
    f2, _ = numba_funcify_ensure_cache(fn.maker.fgraph)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        jf = numba_njit(f2.py_func, final_function=True, cache=False)
        jf(*npin)
    asm = jf.inspect_asm(list(jf.overloads)[0])
    return {
        "idiv": len(re.findall(r"\bidiv[lq]\b", asm)),       # scalar integer divide
        "magic_mul": len(re.findall(r"vpmul[a-z]*dq", asm)),  # vector magic-number multiply
        "vec_shift": len(re.findall(r"vps[rl]a?[dq]", asm)),  # vector shift
        "vmulpd": len(re.findall(r"vmulpd", asm)),            # float reciprocal multiply
    }


def main():
    n = 16384
    rng = np.random.default_rng(0)
    ai = rng.integers(1, 10000, n).astype("int64")
    bi = rng.integers(1, 100, n).astype("int64")
    a32 = rng.integers(1, 10000, n).astype("int32")
    af = rng.random(n) + 0.5

    x = pt.vector("x", dtype="int64")
    b = pt.vector("b", dtype="int64")
    x32 = pt.vector("x32", dtype="int32")
    xf = pt.vector("xf", dtype="float64")

    cases = [
        ("int64 x+7    (vec control)", [x], x + np.int64(7), [ai]),
        ("float64 x/2  (true_div const)", [xf], xf / 2.0, [af]),
        ("int64 x//2   (const pow2)", [x], x // 2, [ai]),
        ("int64 x//4   (const pow2)", [x], x // 4, [ai]),
        ("int64 x//7   (const)", [x], x // 7, [ai]),
        ("int64 x//pt.constant(7)", [x], x // pt.constant(7, dtype="int64"), [ai]),
        ("int64 x//b   (variable)", [x, b], x // b, [ai, bi]),
        ("int32 x//2   (const pow2)", [x32], x32 // 2, [a32]),
        ("int32 x//7   (const)", [x32], x32 // 7, [a32]),
    ]
    print(f"{'case':30} {'us':>7}  idiv magic_mul vec_shift vmulpd  vectorized?")
    for name, ins, out, npin in cases:
        f = function(ins, out, mode=NUMBA, trust_input=True)
        tm = t(f, *npin)
        m = hotloop_markers(ins, out, npin)
        vec = m["idiv"] == 0 and (m["magic_mul"] or m["vmulpd"] or tm < 20)
        print(f"{name:30} {tm:7.1f}  {m['idiv']:>4} {m['magic_mul']:>9} {m['vec_shift']:>9} "
              f"{m['vmulpd']:>6}  {'YES' if vec else 'no (scalar div)'}")


if __name__ == "__main__":
    main()
