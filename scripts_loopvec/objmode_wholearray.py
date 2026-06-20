"""Would lowering Elemwise(tri_gamma) to ONE whole-array objmode call beat per-element
objmode, and does that justify SPLITTING an objmode op out of a fused Composite?

Compares, on a*b+c + tri_gamma(d):
  (A) current per-element objmode (tri_gamma inside the vectorize inner loop)
  (B) "split": vectorized a*b+c  +  ONE whole-array objmode tri_gamma  +  a vector add
  plus the building blocks (raw scipy ufunc, single-objmode wrapper).
"""
import time
import warnings

import numpy as np
import scipy.special

import numba
import pytensor.scalar as ps
import pytensor.tensor as pt
from pytensor.graph.fg import FunctionGraph
from pytensor.link.numba.dispatch.basic import numba_funcify_ensure_cache, numba_njit
from pytensor.tensor.elemwise import Elemwise

TRIGAMMA = pt.tri_gamma(pt.scalar()).owner.op.scalar_op


def t(f, *a, rep=10):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f(*a)
        best = 1e9
        for _ in range(rep):
            s = time.perf_counter()
            f(*a)
            best = min(best, time.perf_counter() - s)
    return best * 1e6


@numba.njit
def whole_array_objmode(x):
    out = np.empty_like(x)
    with numba.objmode(out="float64[:]"):
        out = scipy.special.polygamma(1, x)
    return out


def main():
    n = 50000
    rng = np.random.default_rng(0)
    A, B, C, D = (rng.random(n) + 0.5 for _ in range(4))

    # sanity: pt.tri_gamma == polygamma(1, .)
    ref = scipy.special.polygamma(1, D)
    print(f"tri_gamma == polygamma(1,.): "
          f"{np.allclose(whole_array_objmode(D), ref)}")

    # building blocks
    t_scipy = t(lambda: scipy.special.polygamma(1, D))          # raw numpy/scipy ufunc
    t_obj1 = t(whole_array_objmode, D)                          # single objmode wrapper

    # (A) current: per-element objmode inside fused Composite a*b+c+tri_gamma(d)
    a, b, c, d = (ps.float64(x) for x in "abcd")
    comp = ps.Composite([a, b, c, d], [ps.add(ps.add(ps.mul(a, b), c), TRIGAMMA(d))])
    ins = [pt.vector(x) for x in "ABCD"]
    fn, _ = numba_funcify_ensure_cache(FunctionGraph(ins, [Elemwise(comp)(*ins)]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        per_elem = numba_njit(fn.py_func, final_function=True, cache=False)
    t_fused = t(per_elem, A, B, C, D)

    # (B) split: vectorized a*b+c (numba) + single-objmode tri_gamma + vector add
    # split = whole-array objmode tg  +  one vectorized 4-input elemwise a*b+c+tg
    va, vb, vc, vt = (pt.vector(x) for x in ("va", "vb", "vc", "vt"))
    e = ps.float64("e")
    am_out = Elemwise(
        ps.Composite([a, b, c, e], [ps.add(ps.add(ps.mul(a, b), c), e)])
    )(va, vb, vc, vt)
    am, _ = numba_funcify_ensure_cache(FunctionGraph([va, vb, vc, vt], [am_out]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        addmul4 = numba_njit(am.py_func, final_function=True, cache=False)
    TG = scipy.special.polygamma(1, D)
    t_vecpart = t(addmul4, A, B, C, TG)
    t_split = t_obj1 + t_vecpart  # what PyTensor would pay if it split tri_gamma out

    print(f"\nn={n}")
    print(f"  raw scipy polygamma ufunc (lower bound)  : {t_scipy:10.1f} us")
    print(f"  single whole-array objmode wrapper       : {t_obj1:10.1f} us")
    print(f"  vectorized 4-input a*b+c+tg               : {t_vecpart:10.1f} us")
    print(f"  (A) FUSED, per-element objmode           : {t_fused:10.1f} us")
    print(f"  (B) SPLIT = 1-objmode tg + vec elemwise  : {t_split:10.1f} us")
    print(f"\n  speedup of SPLIT over FUSED: {t_fused / t_split:.0f}x")


if __name__ == "__main__":
    main()
