"""Restore SVML-like behavior on stock llvmlite, as a numba monkeypatch.

`install()` patches numba's `CPUCodeLibrary._optimize_final_module` so that, right after
numba's full optimization (which runs the LoopVectorizer and emits `@llvm.<fn>.vNf64`
math intrinsics), we rewrite those intrinsics into glibc libmvec vector calls and
register the libmvec symbols with the JIT. Feasibility validation for the design in
loop_vectorization.md (Experiment 3) inside the real PyTensor->numba compile path.
"""

import ctypes
import re

import llvmlite.binding as llvm

# width -> libmvec ISA letter (x86): 2=SSE(b), 4=AVX2(d), 8=AVX512(e)
_ISA_BY_WIDTH = {2: "b", 4: "d", 8: "e"}
_LIBMVEC_FNS = ("exp", "log", "sin", "cos", "pow", "exp2", "log2", "log10", "expm1")
_INTRINSIC_RE = re.compile(r"@llvm\.(\w+)\.v(\d+)f64")

_libmvec = ctypes.CDLL("libmvec.so.1")
_installed = False


def _veclib_name(fn, width):
    isa = _ISA_BY_WIDTH.get(width)
    if isa is None or fn not in _LIBMVEC_FNS:
        return None
    return f"_ZGV{isa}N{width}v_{fn}"


def _register_symbols():
    """Register every libmvec symbol the rewrite might emit (those that exist)."""
    registered = []
    for fn in _LIBMVEC_FNS:
        for width in _ISA_BY_WIDTH:
            name = _veclib_name(fn, width)
            try:
                ptr = ctypes.cast(getattr(_libmvec, name), ctypes.c_void_p).value
            except AttributeError:
                continue
            llvm.add_symbol(name, ptr)
            registered.append(name)
    return registered


def rewrite_module_text(ir_text):
    """Swap @llvm.<fn>.vNf64 -> libmvec _ZGV..v_<fn>; append decls. Returns (ir, used)."""
    used = {}  # name -> width

    def sub(m):
        fn, width = m.group(1), int(m.group(2))
        name = _veclib_name(fn, width)
        if name is None:
            return m.group(0)
        used[name] = width
        return f"@{name}"

    new_ir = _INTRINSIC_RE.sub(sub, ir_text)
    # the substitution already turns the existing `declare @llvm.<fn>.vNf64` line into a
    # libmvec declaration; only append a decl for names not already declared post-rewrite.
    decls = "".join(
        f"\ndeclare <{w} x double> @{n}(<{w} x double>)"
        for n, w in used.items()
        if f"@{n}(" not in new_ir
    )
    return new_ir + decls + "\n", used


def install():
    global _installed
    if _installed:
        return
    from numba.core import codegen

    syms = _register_symbols()
    orig = codegen.CPUCodeLibrary._optimize_final_module

    def patched(self):
        orig(self)
        try:
            ir_text = str(self._final_module)
            if not _INTRINSIC_RE.search(ir_text):
                return
            new_ir, used = rewrite_module_text(ir_text)
            if not used:
                return
            newmod = llvm.parse_assembly(new_ir)
            newmod.verify()
            newmod.name = self._final_module.name
            self._final_module = newmod
        except Exception as e:  # never break compilation on rewrite failure
            import warnings

            warnings.warn(f"veclib rewrite skipped: {type(e).__name__}: {e}")

    codegen.CPUCodeLibrary._optimize_final_module = patched
    _installed = True
    return syms
