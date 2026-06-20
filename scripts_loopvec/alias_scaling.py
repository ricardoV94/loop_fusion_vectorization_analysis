"""Experiment 16: does a WIDE fused body trigger O(n^2) runtime alias checks (rule 5),
and does the scoped-noalias metadata (commit 605789e) suppress them?

LLVM's LoopVectorizer, when it can't prove pointers don't overlap, inserts a `vector.memcheck`
block of pairwise pointer-range comparisons that grows ~O(k^2) in the number of distinct
buffers. PyTensor tags input loads / output stores with alias scopes AND marks the output ptr
`noalias`, so the vectorizer should skip those checks. We compile a k-input Elemwise sum
(a1+...+ak) for k = 2,4,8,16,32 and count the runtime bound comparisons WITH the alias hints
(current in-tree code) vs WITHOUT (monkeypatched off), to see the scaling and whether the
metadata is load-bearing.
"""
import re
import sys
import warnings
from contextlib import contextmanager

import numpy as np

sys.path.insert(0, "scripts_loopvec")

import llvmlite.ir as ir

import pytensor.scalar as ps
import pytensor.tensor as pt
from functools import reduce
from pytensor.graph.fg import FunctionGraph
from pytensor.link.numba.dispatch.basic import numba_funcify_ensure_cache, numba_njit
from pytensor.tensor.elemwise import Elemwise

_ALIAS_KEYS = {"alias.scope", "noalias"}


@contextmanager
def alias_hints(enabled: bool):
    """When disabled, drop the noalias arg attribute and alias.scope/noalias metadata."""
    if enabled:
        yield
        return
    md_cls = ir._utils._HasMetadata
    arg_cls = ir.values._BaseArgument
    orig_set = md_cls.set_metadata
    orig_attr = arg_cls.add_attribute

    def set_md(self, name, node):
        if name in _ALIAS_KEYS:
            return
        return orig_set(self, name, node)

    def add_attr(self, attr):
        if attr == "noalias":
            return
        return orig_attr(self, attr)

    md_cls.set_metadata = set_md
    arg_cls.add_attribute = add_attr
    try:
        yield
    finally:
        md_cls.set_metadata = orig_set
        arg_cls.add_attribute = orig_attr


def k_input_sum_ir(k):
    sc = [ps.float64(c) for c in [f"a{i}" for i in range(k)]]
    out = reduce(ps.add, sc)
    comp = ps.Composite(sc, [out])
    ins = [pt.vector(f"v{i}") for i in range(k)]
    fg = FunctionGraph(ins, [Elemwise(comp)(*ins)])
    fn, _ = numba_funcify_ensure_cache(fg)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        jf = numba_njit(fn.py_func, final_function=True, cache=False)
        jf(*[np.random.random(1024) for _ in range(k)])
    return jf.inspect_llvm(list(jf.overloads)[0])


def metrics(ir_text):
    return {
        "vbody": "vector.body" in ir_text,
        "memcheck": len(re.findall(r"vector\.memcheck", ir_text)),
        # runtime pointer-range bound checks emitted by the memcheck
        "icmp_bound": len(re.findall(r"icmp (?:ult|ugt|ule|uge) ptr", ir_text)),
        "noalias_md": len(re.findall(r"!noalias ", ir_text)),
    }


def main():
    # process-wide on/off via argv so two fresh processes avoid any cross-compile caching
    enabled = not (len(sys.argv) > 1 and sys.argv[1] == "off")
    label = "WITH alias hints (in-tree)" if enabled else "WITHOUT (hints stripped)"
    ks = [2, 4, 8, 16, 32, 64]
    print(f"=== {label} ===")
    print(f"{'k':>3} {'vbody':>6} {'memcheck':>9} {'icmp_bound':>11} {'!noalias':>9}")
    with alias_hints(enabled):
        for k in ks:
            m = metrics(k_input_sum_ir(k))
            print(f"{k:>3} {str(m['vbody']):>6} {m['memcheck']:>9} "
                  f"{m['icmp_bound']:>11} {m['noalias_md']:>9}")


if __name__ == "__main__":
    main()
