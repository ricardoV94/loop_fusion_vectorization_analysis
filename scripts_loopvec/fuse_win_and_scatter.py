"""(1) proper fused-vs-unfused for exp via the elemwise_fusion toggle; (2) scatter ASM."""
import re
import sys
import time
import warnings

import numpy as np

sys.path.insert(0, "scripts_loopvec")
from veclib_patch import install

install()  # so exp can vectorize to libmvec

import pytensor.tensor as pt
from pytensor import function, get_mode
from pytensor.link.numba.dispatch.basic import numba_funcify_ensure_cache, numba_njit
from pytensor.tensor.rewriting.fused_elemwise import FusedElemwise

NUMBA = get_mode("NUMBA")
NOFUSE = NUMBA.excluding("elemwise_fusion")


def t(f, *a, rep=40):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f(*a)
        best = 1e9
        for _ in range(rep):
            s = time.perf_counter()
            f(*a)
            best = min(best, time.perf_counter() - s)
    return best * 1e6


def part1():
    print("=== PART 1: proper fused vs unfused (real graph, elemwise_fusion toggle) ===")
    n = 100000
    rng = np.random.default_rng(0)
    A, B, C, D, E = (rng.random(n) + 0.5 for _ in range(5))
    specs = {
        "arith_only (a*b+c+d*e)": lambda a, b, c, d, e: a * b + c + d * e,
        "with_exp (a*b+c+exp(d)+e)": lambda a, b, c, d, e: a * b + c + pt.exp(d) + e,
    }
    for name, fn in specs.items():
        va = [pt.vector(x) for x in "abcde"]
        out = fn(*va)
        ff = function(va, out, mode=NUMBA, trust_input=True)
        fu = function(va, out, mode=NOFUSE, trust_input=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ok = np.allclose(ff(A, B, C, D, E), fu(A, B, C, D, E))
        tf, tu = t(ff, A, B, C, D, E), t(fu, A, B, C, D, E)
        print(f"  {name:24} fused={tf:7.1f}us unfused={tu:7.1f}us "
              f"ratio={tf / tu:.2f}  ok={ok}")


def part2():
    print("\n=== PART 2: scatter ASM — does serial scatter poison its value-compute? ===")
    rng = np.random.default_rng(0)
    x, idx, y, a = pt.vector("x"), pt.lvector("idx"), pt.vector("y"), pt.vector("a")
    out = x[idx].inc(pt.exp(y) * a + y)  # vectorizable value, scattered
    args = [
        rng.normal(size=4096),
        rng.integers(0, 4096, size=65536),
        rng.normal(size=65536),
        rng.normal(size=65536),
    ]
    fn = function([x, idx, y, a], out, mode=NUMBA, trust_input=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fn(*args)
    fused = any(isinstance(n.op, FusedElemwise) for n in fn.maker.fgraph.toposort())
    f2, _ = numba_funcify_ensure_cache(fn.maker.fgraph)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        jf = numba_njit(f2.py_func, final_function=True, cache=False)
        jf(*args)
    asm = jf.inspect_asm(list(jf.overloads)[0])
    vexp = len(re.findall(r"_ZGVdN4v_exp", asm))
    packed = len(re.findall(r"v(?:mul|add|fmadd[0-9]*)pd", asm))
    scatter = len(re.findall(r"vmovsd\s+%xmm[0-9]+, \(%r\w+,%r\w+,8\)", asm))
    print(f"  FusedElemwise present: {fused}")
    print(f"  value-compute vectorized: _ZGVdN4v_exp={vexp}  packed_pd={packed}")
    print(f"  scatter store serial: scalar indexed vmovsd stores={scatter}")
    print(f"  verdict: value-compute {'VECTORIZED (not poisoned)' if vexp or packed else 'SCALAR'}, "
          f"scatter store {'serial' if scatter else 'vectorized'}")


if __name__ == "__main__":
    part1()
    part2()
