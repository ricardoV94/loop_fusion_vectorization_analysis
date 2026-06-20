"""Experiment 13: switch/domain-guard interaction with the veclib rewrite.

PyTensor guards transcendental domains two structurally different ways:
  (A) SELECT guard:  where(x>0, log(x), -inf)  -- log is computed on the RAW vector
      (incl. out-of-domain lanes); the guard only PICKS the result. So if the loop
      vectorizes, libmvec still runs log on the negative lanes -> slow per-element fixup
      is NOT avoided. Vectorization (rewrite fires) is the only question.
  (B) CLIP guard:    log(clip(x, tiny, huge))   -- the ARGUMENT is clamped in-domain, so
      libmvec stays on its fast path for every lane. This is the one that could turn the
      out-of-domain libmvec loss (loop_vectorization.md edge-case note) into a win.
      CAVEAT (found here): pytensor's Clip lowers its lower-bound check to a REAL `br i1`
      branch (guarding a constant-folded log(tiny)), which DEFEATS the LoopVectorizer ->
      no intrinsic, no rewrite. The branch-free way to clamp the argument is
  (C) MIN/MAX clamp: log(maximum(minimum(x, huge), tiny)) -- if-converts to vectorized
      compare+select, stays vectorized AND keeps the argument in-domain.

For each: (1) does the optimized IR still emit @llvm.<fn>.vNxx (so the veclib rewrite
fires) and does it become a vectorized `select` vs a real branch; (2) wall-clock guarded
vs unguarded, veclib ON vs OFF, on IN-DOMAIN vs EDGE (half out-of-domain) data.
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

NUMBA = get_mode("NUMBA")


def build_graphs():
    x = pt.vector("x")
    tiny = np.asarray(1e-300, dtype="float64")
    huge = np.asarray(1e300, dtype="float64")
    return {
        "unguarded log(x)": (x, pt.log(x)),
        "select where(x>0,log,-inf)": (x, pt.where(x > 0, pt.log(x), -np.inf)),
        "clip log(clip(x,tiny,huge))": (x, pt.log(pt.clip(x, tiny, huge))),
        "minmax log(max(min(x,huge),tiny))": (x, pt.log(pt.maximum(pt.minimum(x, huge), tiny))),
        "unguarded exp(x)": (x, pt.exp(x)),
        "select where(x<88,exp,inf)": (x, pt.where(x < 88.0, pt.exp(x), np.inf)),
    }


def get_ir_asm(inp, out):
    """Compile fused, re-njit the optimized fgraph standalone, return (llvm, asm)."""
    fn = function([inp], out, mode=NUMBA, trust_input=True)
    fn(np.random.random(64) + 0.5)  # force compile
    f2, _ = numba_funcify_ensure_cache(fn.maker.fgraph)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        jf = numba_njit(f2.py_func, final_function=True, cache=False)
        jf(np.random.random(1024) + 0.5)
    ov = list(jf.overloads)[0]
    return jf.inspect_llvm(ov), jf.inspect_asm(ov)


def t(f, *a, rep=100):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f(*a)
        best = 1e9
        for _ in range(rep):
            s = time.perf_counter()
            f(*a)
            best = min(best, time.perf_counter() - s)
    return best * 1e6


def ir_report():
    print("=== IR/ASM: does the guard stay vectorized & emit the math intrinsic? ===")
    print("(veclib OFF here so we can see the @llvm.<fn>.vNxx intrinsic the rewrite targets)")
    pytensor.config.numba__veclib = False
    graphs = build_graphs()
    print(f"{'graph':32} {'vbody':>5} {'llvm.fn.vN':>11} {'vec-select':>11} {'pd':>4} {'sd':>4}")
    for name, (inp, out) in graphs.items():
        llvm_ir, asm = get_ir_asm(inp, out)
        vbody = "vector.body" in llvm_ir
        intr = len(re.findall(r"@llvm\.(?:exp|log)\.v\d+f\d+", llvm_ir))
        # a VECTORIZED select has a vector-typed condition/result: `select <N x i1>`
        vsel = len(re.findall(r"select <\d+ x", llvm_ir))
        pd = len(re.findall(r"v(?:mul|add|fmadd[0-9]*|sub)pd", asm))
        sd = len(re.findall(r"v(?:mul|add|sub)sd", asm))
        print(f"{name:32} {str(vbody):>5} {intr:>11} {vsel:>11} {pd:>4} {sd:>4}")


def bench():
    print("\n=== Wall-clock: guarded vs unguarded, veclib ON/OFF, in-domain vs edge ===")
    n = 16384  # cache-resident -> compute-bound
    rng = np.random.default_rng(0)
    indomain = rng.random(n).astype("float64") + 0.5            # all in (0.5, 1.5): log/exp fine
    edge = np.linspace(-1.0, 1.0, n).astype("float64")           # ~half <=0 -> log NaN / fixup
    datasets = {"in-domain": indomain, "edge(half<=0)": edge}

    cases = ["unguarded log(x)", "select where(x>0,log,-inf)", "clip log(clip(x,tiny,huge))",
             "minmax log(max(min(x,huge),tiny))"]
    print(f"{'graph':32} {'veclib':>6} {'in-domain us':>13} {'edge us':>10}")
    for veclib in (False, True):
        pytensor.config.numba__veclib = veclib
        graphs = build_graphs()
        for name in cases:
            inp, out = graphs[name]
            f = function([inp], out, mode=NUMBA, trust_input=True)
            times = {}
            for dname, data in datasets.items():
                times[dname] = t(f, data)
            print(f"{name:32} {str(veclib):>6} {times['in-domain']:>13.1f} "
                  f"{times['edge(half<=0)']:>10.1f}")


if __name__ == "__main__":
    ir_report()
    bench()
