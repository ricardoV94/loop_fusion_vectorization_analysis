"""Reproduce what SVML used to do: lower vector math intrinsics -> vector lib calls.

SVML's llvmlite patch taught LLVM's TargetLibraryInfo to replace `@llvm.exp.v4f64`
with `__svml_exp4`. That hook is gone / unexposed. We reproduce the *effect* manually:

  1. let the LoopVectorizer widen a scalar exp loop -> it emits `@llvm.exp.vNf64`
  2. post-process the optimized module: rewrite each `@llvm.<fn>.v<W>f64` intrinsic
     call into the matching glibc libmvec symbol (`_ZGV<isa>N<W>v_<fn>`)
  3. register the libmvec symbols, JIT, execute over a full array, compare to numpy

If this matches numpy AND uses a real vector call, we've reproduced SVML-style behavior
on a stock (non-SVML) llvmlite -- as an IR rewrite PyTensor could run itself.
"""

import ctypes
import re

import numpy as np

import llvmlite.binding as llvm

for _i in ("initialize_native_target", "initialize_native_asmprinter"):
    try:
        getattr(llvm, _i)()
    except Exception:
        pass

# libmvec ISA letter by vector width (x86): b=SSE/2, c=AVX/4(no-fma), d=AVX2/4, e=AVX512/8
_ISA_BY_WIDTH = {2: "b", 4: "d", 8: "e"}
# functions glibc libmvec provides as _ZGV..v_<fn>
_LIBMVEC_FNS = {"exp", "log", "sin", "cos", "pow", "exp2", "log10", "log2", "expm1"}

_libmvec = ctypes.CDLL("libmvec.so.1")


def _veclib_name(fn: str, width: int) -> str | None:
    isa = _ISA_BY_WIDTH.get(width)
    if isa is None or fn not in _LIBMVEC_FNS:
        return None
    return f"_ZGV{isa}N{width}v_{fn}"


def _make_tm():
    return llvm.Target.from_default_triple().create_target_machine(
        cpu=llvm.get_host_cpu_name(),
        features=llvm.get_host_cpu_features().flatten(),
        opt=3,
    )


def _optimize(mod, tm):
    pto = llvm.create_pipeline_tuning_options(speed_level=3, size_level=0)
    pto.loop_vectorization = True
    pto.slp_vectorization = True
    pb = llvm.create_pass_builder(tm, pto)
    pb.getModulePassManager().run(mod, pb)


def replace_vector_math_intrinsics(ir_text: str) -> tuple[str, set[str]]:
    """Rewrite `@llvm.<fn>.v<W>f64` -> libmvec `_ZGV..v_<fn>`; return (ir, symbols used)."""
    pat = re.compile(r"@llvm\.(\w+)\.v(\d+)f64")
    used: set[str] = set()

    def sub(m):
        fn, width = m.group(1), int(m.group(2))
        name = _veclib_name(fn, width)
        if name is None:
            return m.group(0)
        used.add(f"{name}|{width}")
        return f"@{name}"

    rewritten = pat.sub(sub, ir_text)
    # add declarations for the libmvec symbols we introduced
    decls = "\n".join(
        f"declare <{w} x double> @{n}(<{w} x double>)"
        for n, w in (u.split("|") for u in used)
        if f"declare <{w} x double> @{n}(" not in rewritten
        for w in [int(u.split("|")[1])]
    )
    if decls:
        rewritten += "\n" + decls + "\n"
    return rewritten, {u.split("|")[0] for u in used}


def build_loop_ir():
    triple = llvm.get_default_triple()
    return f"""
target triple = "{triple}"
define void @kernel(double* noalias nocapture readonly %in,
                    double* noalias nocapture %out, i64 %n) {{
entry:
  %z = icmp sgt i64 %n, 0
  br i1 %z, label %loop, label %exit
loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %pin = getelementptr inbounds double, double* %in, i64 %i
  %x = load double, double* %pin, align 8
  %e = call fast double @exp(double %x)
  %pout = getelementptr inbounds double, double* %out, i64 %i
  store double %e, double* %pout, align 8
  %i.next = add nuw nsw i64 %i, 1
  %c = icmp slt i64 %i.next, %n
  br i1 %c, label %loop, label %exit
exit:
  ret void
}}
declare double @exp(double) #0
attributes #0 = {{ nounwind willreturn mustprogress memory(none) }}
"""


def main():
    tm = _make_tm()

    # step 1: vectorize the scalar exp loop
    mod = llvm.parse_assembly(build_loop_ir())
    mod.verify()
    _optimize(mod, tm)
    opt_ir = str(mod)
    intr = re.findall(r"@llvm\.\w+\.v\d+f64", opt_ir)
    print(f"step1: LoopVectorizer emitted vector intrinsics: {sorted(set(intr))}")
    assert intr, "loop did not vectorize / no vector intrinsic to lower"

    # step 2: DIY replace-with-veclib
    new_ir, symbols = replace_vector_math_intrinsics(opt_ir)
    print(f"step2: rewrote -> libmvec symbols: {sorted(symbols)}")
    still_intr = re.findall(r"@llvm\.(?:exp|log|sin|cos)\.v\d+f64", new_ir)
    print(f"       leftover lowerable intrinsics after rewrite: {still_intr}")

    # step 3: register symbols, JIT, execute over a full array
    for s in symbols:
        addr = ctypes.cast(getattr(_libmvec, s), ctypes.c_void_p).value
        llvm.add_symbol(s, addr)
    mod2 = llvm.parse_assembly(new_ir)
    mod2.verify()
    ee = llvm.create_mcjit_compiler(mod2, _make_tm())
    ee.finalize_object()
    fptr = ee.get_function_address("kernel")
    cfn = ctypes.CFUNCTYPE(
        None,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int64,
    )(fptr)

    rng = np.random.default_rng(0)
    x = rng.normal(size=1023)  # odd size -> exercises vector body + scalar tail
    out = np.empty_like(x)
    cfn(
        x.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        x.size,
    )
    ref = np.exp(x)
    print(f"step3: max abs err vs np.exp = {np.max(np.abs(out - ref)):.3e}")
    print(f"       allclose(rtol=1e-14): {np.allclose(out, ref, rtol=1e-14, atol=0)}")


if __name__ == "__main__":
    main()
