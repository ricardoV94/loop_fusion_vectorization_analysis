"""Is fusing a cython_special op (psi) a wash, or does it lose for HEAVY surrounding work?

psi is an opaque C call that poisons the whole fused loop (no vector.body). With light
arithmetic around it (Exp 9) that's a wash -- psi dominates. But heavy VECTORIZABLE work
fused with psi all goes scalar, whereas splitting lets it vectorize. veclib patch installed
so exp actually vectorizes (else exp scalarizes in both and it's a wash again).

For each loop shape: fused (NUMBA) vs unfused (excluding elemwise_fusion), cache-resident n.
"""
import sys
import time
import warnings

import numpy as np

sys.path.insert(0, "scripts_loopvec")
from veclib_patch import install

install()

import pytensor.tensor as pt
from pytensor import function, get_mode

NUMBA = get_mode("NUMBA")
NOFUSE = NUMBA.excluding("elemwise_fusion")


def t(f, *a, rep=80):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f(*a)
        best = 1e9
        for _ in range(rep):
            s = time.perf_counter()
            f(*a)
            best = min(best, time.perf_counter() - s)
    return best * 1e6


def shapes(v):
    a, b, c, d, e = v
    arith_heavy = a
    for _ in range(8):  # long fma chain, all vectorizable
        arith_heavy = arith_heavy * b + c
    return {
        "light:    a*b+c+psi(d)": a * b + c + pt.psi(d),
        "arith_heavy: fma^8 + psi": arith_heavy + pt.psi(e),
        "exp_heavy: 4*exp + psi": pt.exp(a) + pt.exp(b) + pt.exp(c) + pt.exp(d) + pt.psi(e),
        "control_nopsi: 4*exp": pt.exp(a) + pt.exp(b) + pt.exp(c) + pt.exp(d) + e,
    }


def main():
    n = 16384  # cache-resident -> compute-bound, exposes vectorization difference
    rng = np.random.default_rng(0)
    vals = [rng.random(n) + 0.5 for _ in range(5)]
    print(f"n={n} (cache-resident). veclib patch ON.\n")
    print(f"{'shape':28} {'fused us':>9} {'unfused us':>11} {'ratio':>7}  verdict")
    keys = list(shapes([pt.vector(x) for x in "abcde"]).keys())
    for key in keys:
        vv = [pt.vector(x) for x in "abcde"]
        out = shapes(vv)[key]
        ff = function(vv, out, mode=NUMBA, trust_input=True, on_unused_input="ignore")
        fu = function(vv, out, mode=NOFUSE, trust_input=True, on_unused_input="ignore")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ok = np.allclose(ff(*vals), fu(*vals))
        tf, tu = t(ff, *vals), t(fu, *vals)
        r = tf / tu
        verdict = "FUSED LOSES" if r > 1.10 else ("fused wins" if r < 0.90 else "~wash")
        print(f"{key:28} {tf:9.1f} {tu:11.1f} {r:7.2f}  {verdict}  ok={ok}")


if __name__ == "__main__":
    main()
