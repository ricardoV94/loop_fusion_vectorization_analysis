"""Experiment 15: the scatter-fusion latent-loss case (Exp 8 follow-up).

Exp 8: fusing the value-compute into an `inc` scatter scalarizes it (the serial RMW poisons
the whole loop). Exp 5 found tie-or-win in wall-clock because the scatter MEMORY cost
dominated. Exp 8's open question: is there a graph where heavy VECTORIZABLE value-compute +
a CHEAP scatter makes fusing actually LOSE?

The lever: make the scatter cheap by scattering into a TINY (L1-resident) target with few
unique indices (RMW hits cache), while the value-compute is heavy & veclib-vectorizable
(several exps). Then fusing scalarizes the exps for ~nothing saved, and NOT fusing lets them
vectorize. veclib ON (else exp scalarizes in both -> nothing to lose).

fused = NUMBA ; unfused = NUMBA.excluding("fuse_indexed_into_elemwise") (keeps the value
Composite fused via regular elemwise_fusion, only stops it being pulled INTO the scatter).
"""
import sys
import time
import warnings

import numpy as np

sys.path.insert(0, "scripts_loopvec")

import pytensor
import pytensor.tensor as pt
from pytensor import function, get_mode

pytensor.config.numba__veclib = True
NUMBA = get_mode("NUMBA")
NOFUSE = NUMBA.excluding("fuse_indexed_into_elemwise")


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


def value(y, heavy):
    if heavy:  # heavy vectorizable: 4 veclib exps
        return pt.exp(y) + pt.exp(2.0 * y) + pt.exp(3.0 * y) + pt.exp(0.5 * y)
    return y * 2.0 + 1.0  # cheap arith


def main():
    W = 65536  # number of scattered elements (== value-compute iterations)
    rng = np.random.default_rng(0)
    yv = (rng.random(W) * 0.5).astype("float64")  # small args -> in-domain exp

    print("inc-scatter: fused (into scatter) vs unfused (value vectorizes separately), "
          "veclib ON\n")
    print(f"{'value':18} {'target n':>9} {'fused us':>9} {'unfused us':>11} {'ratio':>7}  verdict")
    for heavy in (False, True):
        vlabel = "4*exp(y)" if heavy else "y*2+1"
        for n in (256, 2048, 65536):  # tiny(L1)/mid/large scatter target
            out = pt.vector("out")
            idx = pt.vector("idx", dtype="int64")
            y = pt.vector("y")
            res = out[idx].inc(value(y, heavy))
            ff = function([out, idx, y], res, mode=NUMBA, trust_input=True)
            fu = function([out, idx, y], res, mode=NOFUSE, trust_input=True)
            ov = rng.random(n)
            iv = rng.integers(0, n, W)  # few unique indices when n small -> cache-resident RMW
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ok = np.allclose(ff(ov.copy(), iv, yv), fu(ov.copy(), iv, yv))
            tf = t(ff, ov.copy(), iv, yv)
            tu = t(fu, ov.copy(), iv, yv)
            r = tf / tu
            verdict = ("FUSED LOSES" if r > 1.10 else
                       "fused wins" if r < 0.90 else "~tie")
            print(f"{vlabel:18} {n:>9} {tf:>9.1f} {tu:>11.1f} {r:>7.2f}  {verdict}  ok={ok}")


if __name__ == "__main__":
    main()
