"""Backend-parameterized veclib monkeypatch: libmvec | sleef-u10 | sleef-u35.

Same mechanism as veclib_patch.py (rewrite `@llvm.<fn>.vNf{32,64}` math intrinsics
emitted by LLVM's LoopVectorizer into direct vector-math-library calls, register the
symbols with the JIT), but the target library is selectable so we can compare glibc
libmvec against SLEEF's u10 (<1 ULP) and u35 (~3.5 ULP) accuracy tiers.

`install(backend)` returns the list of registered symbols. Only one backend may be
installed per process (the rewrite hook is global), matching the dump-env constraint of
the other probes.
"""

import ctypes
import re

import llvmlite.binding as llvm

# LLVM emits these vector math intrinsics; map each to the chosen library's symbol.
_FNS = ("exp", "log", "sin", "cos", "pow", "exp2", "log2", "log10", "expm1", "log1p")
_INTRINSIC_RE = re.compile(r"@llvm\.(\w+)\.v(\d+)(f64|f32)")

# glibc libmvec: width -> x86 ISA letter (2=SSE b, 4=AVX2 d, 8=AVX512 e).
_LIBMVEC_ISA = {2: "b", 4: "d", 8: "e"}
# SLEEF: total vector width in bits -> ISA build suffix on this AVX2 host.
_SLEEF_ISA_BY_BITS = {128: "avx2128", 256: "avx2", 512: "avx512f"}

_installed = None  # backend name once installed


def _libmvec_name(fn, width, ftype):
    if ftype != "f64" or fn not in _FNS:
        return None  # libmvec f32 uses a different suffix scheme; keep f64-only here
    isa = _LIBMVEC_ISA.get(width)
    if isa is None:
        return None
    return f"_ZGV{isa}N{width}v_{fn}"


def _sleef_name(fn, width, ftype, acc):
    if fn not in _FNS:
        return None
    typ = "d" if ftype == "f64" else "f"
    bits = width * (64 if ftype == "f64" else 32)
    isa = _SLEEF_ISA_BY_BITS.get(bits)
    if isa is None:
        return None
    return f"Sleef_{fn}{typ}{width}_{acc}{isa}"


def _namer(backend):
    if backend == "libmvec":
        return lambda fn, w, ft: _libmvec_name(fn, w, ft)
    if backend == "sleef-u10":
        return lambda fn, w, ft: _sleef_name(fn, w, ft, "u10")
    if backend == "sleef-u35":
        return lambda fn, w, ft: _sleef_name(fn, w, ft, "u35")
    raise ValueError(f"unknown veclib backend {backend!r}")


def _libpath(backend):
    return "libmvec.so.1" if backend == "libmvec" else "libsleef.so.3"


def _register_symbols(lib, namer):
    """Register every symbol the rewrite might emit that the library actually exports."""
    registered = []
    for fn in _FNS:
        for width in (2, 4, 8, 16):
            for ftype in ("f64", "f32"):
                name = namer(fn, width, ftype)
                if name is None:
                    continue
                try:
                    ptr = ctypes.cast(getattr(lib, name), ctypes.c_void_p).value
                except AttributeError:
                    continue
                llvm.add_symbol(name, ptr)
                registered.append(name)
    return sorted(set(registered))


def _rewrite_module_text(ir_text, namer, available):
    used = {}  # name -> (width, ftype)

    def sub(m):
        fn, width, ftype = m.group(1), int(m.group(2)), m.group(3)
        name = namer(fn, width, ftype)
        # Only substitute symbols the library actually exports (e.g. SLEEF ships exp
        # at u10 only); otherwise leave the intrinsic for LLVM to scalarize.
        if name is None or name not in available:
            return m.group(0)
        used[name] = (width, ftype)
        return f"@{name}"

    new_ir = _INTRINSIC_RE.sub(sub, ir_text)
    elt = {"f64": "double", "f32": "float"}
    decls = "".join(
        f"\ndeclare <{w} x {elt[ft]}> @{n}(<{w} x {elt[ft]}>)"
        for n, (w, ft) in used.items()
        if f"@{n}(" not in new_ir
    )
    return new_ir + decls + "\n", used


def install(backend="libmvec"):
    global _installed
    if _installed is not None:
        if _installed != backend:
            raise RuntimeError(f"veclib already installed as {_installed!r}")
        return []
    from numba.core import codegen

    namer = _namer(backend)
    lib = ctypes.CDLL(_libpath(backend))
    syms = _register_symbols(lib, namer)
    available = set(syms)
    orig = codegen.CPUCodeLibrary._optimize_final_module

    def patched(self):
        orig(self)
        try:
            ir_text = str(self._final_module)
            if not _INTRINSIC_RE.search(ir_text):
                return
            new_ir, used = _rewrite_module_text(ir_text, namer, available)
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
    _installed = backend
    return syms
