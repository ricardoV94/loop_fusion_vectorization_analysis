"""Hunt for 'fusing too much': time fused vs unfused indexed kernels.

Uses PyTensor's own toggle: NUMBA_MODE vs NUMBA_MODE.excluding(
"fuse_indexed_into_elemwise"). Same graph, compiled both ways, verified equal, timed at a
cache-resident size. ratio = fused/unfused; >1.0 means fusion LOST (fused too much).
"""

import sys
import time

import numpy as np

sys.path.insert(0, "scripts_loopvec")
if "--patch" in sys.argv:
    from veclib_patch import install

    install()

import pytensor.tensor as pt
from pytensor import function, get_mode
from pytensor.tensor.rewriting.fused_elemwise import FusedElemwise

MODE = get_mode("NUMBA")
NOFUSE = MODE.excluding("fuse_indexed_into_elemwise")

N = 8192      # source size (~64KB, L2-resident)
W = 65536     # work size (gather/scatter length, ~512KB)


def cases():
    rng = np.random.default_rng(0)
    idx = rng.integers(0, N, size=W).astype(np.int64)
    x = rng.normal(size=N)
    y = rng.normal(size=W)
    a = rng.normal(size=W)

    # gather + cheap arithmetic
    def c_gather_cheap():
        X, Y, I = pt.vector("X"), pt.vector("Y"), pt.lvector("I")
        return [X, Y, I], X[I] * 2.0 + Y, [x, y, idx]

    # gather + heavy VECTORIZABLE transcendental chain (exp is veclib-mappable);
    # does the scalar gather drag the otherwise-vectorizable exp chain scalar?
    def c_gather_heavy():
        X, Y, A, I = pt.vector(), pt.vector(), pt.vector(), pt.lvector()
        g = X[I]
        return [X, Y, A, I], pt.exp(g) * A + pt.exp(g * 0.5) + Y, [x, y, a, idx]

    # scatter + cheap
    def c_scatter_cheap():
        X, Y, I = pt.vector("X"), pt.vector("Y"), pt.lvector("I")
        return [X, Y, I], X[I].inc(Y * 2.0), [x, y, idx]

    # scatter + heavy VECTORIZABLE compute on the scattered value. Fusing pulls the
    # veclib-vectorizable exp chain into the SERIAL scatter loop -> prime 'fused too
    # much' suspect: unfused can vectorize the value, then scatter.
    def c_scatter_heavy():
        X, Y, A, I = pt.vector(), pt.vector(), pt.vector(), pt.lvector()
        val = pt.exp(Y) * A + pt.exp(A * 0.5) + Y
        return [X, Y, A, I], X[I].inc(val), [x, y, a, idx]

    # reduce over gathered + arithmetic
    def c_reduce_gather():
        X = pt.vector("X")
        Y = pt.matrix("Y")
        I = pt.lmatrix("I")
        ym = rng.normal(size=(256, 256))
        im = rng.integers(0, N, size=(256, 256)).astype(np.int64)
        return [X, Y, I], pt.sum(pt.exp(X[I]) + Y, axis=1), [x, ym, im]

    return {
        "gather_cheap": c_gather_cheap,
        "gather_heavy": c_gather_heavy,
        "scatter_cheap": c_scatter_cheap,
        "scatter_heavy": c_scatter_heavy,
        "reduce_gather": c_reduce_gather,
    }


def timeit(f, args, rep=200):
    f(*args)
    best = float("inf")
    for _ in range(rep):
        t = time.perf_counter()
        f(*args)
        best = min(best, time.perf_counter() - t)
    return best * 1e6


def main():
    print(f"{'case':16} {'fused us':>10} {'unfused us':>11} {'ratio':>7}  verdict")
    for name, builder in cases().items():
        inputs, out, args = builder()
        ff = function(inputs, out, mode=MODE, trust_input=True)
        fu = function(inputs, out, mode=NOFUSE, trust_input=True)
        fused = any(isinstance(n.op, FusedElemwise) for n in ff.maker.fgraph.toposort())
        # correctness
        r1, r2 = ff(*args), fu(*args)
        ok = np.allclose(np.asarray(r1), np.asarray(r2), rtol=1e-10, atol=1e-12)
        tf, tu = timeit(ff, args), timeit(fu, args)
        ratio = tf / tu
        verdict = "FUSED TOO MUCH" if ratio > 1.08 else ("win" if ratio < 0.92 else "~tie")
        flag = "" if fused else " (no fusion fired!)"
        chk = "" if ok else "  !!MISMATCH!!"
        print(f"{name:16} {tf:10.1f} {tu:11.1f} {ratio:7.2f}  {verdict}{flag}{chk}")


if __name__ == "__main__":
    main()
