"""IR confirmation for Exp 19: does co-fusing psi actually strip softplus's _ZGV calls?

Wall-clock (poison_price_simd.py) shows softplus+psi fused loses ~2x under libmvec. This
checks the MECHANISM directly: count libmvec `_ZGV` vector calls and `vector.body` blocks in
the optimized LLVM of the FUSED `softplus(a)+psi(b)` vs the UNFUSED value-compute alone.

NUMBA_DUMP_OPTIMIZED is process-global, so pass which case to dump:
    python poison_price_ir.py fused     # softplus(a)+psi(b), one Composite
    python poison_price_ir.py unfused   # softplus(a) alone (what the unfused path vectorizes)
"""
import io
import os
import re
import sys
from contextlib import redirect_stdout

CASE = sys.argv[1] if len(sys.argv) > 1 else "fused"

import llvmlite.binding as llvm

llvm.set_option("", "-vector-library=LIBMVEC-X86")
llvm.load_library_permanently("libmvec.so.1")

os.environ["NUMBA_DUMP_OPTIMIZED"] = "1"

import numpy as np

import pytensor
import pytensor.tensor as pt
from pytensor import function

pytensor.config.numba__veclib = "libmvec"
pytensor.config.numba__cache = False

a = pt.vector("a")
b = pt.vector("b")
out = pt.softplus(a) + pt.psi(b) if CASE == "fused" else pt.softplus(a)

f = function([a, b] if CASE == "fused" else [a], out, mode="NUMBA", trust_input=True)
args = [np.random.random(4096) * 0.5 + 0.1]
if CASE == "fused":
    args.append(np.random.random(4096) * 0.5 + 0.1)

buf = io.StringIO()
with redirect_stdout(buf):
    f(*args)
ir = buf.getvalue()

zgv = len(re.findall(r"_ZGV\w+", ir))
vbody = len(re.findall(r"vector\.body", ir))
scalar_calls = len(re.findall(r"call (?:double|float) @(?:exp|log)\b", ir))
print(f"CASE={CASE}: _ZGV vector calls={zgv}  vector.body blocks={vbody}  "
      f"scalar exp/log calls={scalar_calls}")
