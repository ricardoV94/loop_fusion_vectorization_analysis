"""Does the `vector-function-abi-variant` attribute make LLVM substitute a vector
exp through llvmlite (no -vector-library, no SVML-patched build)?

We hand-write a scalar exp loop in textual IR, attach the VFABI attribute pointing at
glibc libmvec's `_ZGVdN4v_exp` / `_ZGVeN8v_exp`, run the O3 pipeline, and check the
optimized IR for a vectorized exp call inside vector.body.
"""

import llvmlite.binding as llvm

for _init in ("initialize_native_target", "initialize_native_asmprinter"):
    try:
        getattr(llvm, _init)()
    except Exception:
        pass


def make_ir(with_attr: bool) -> str:
    # #0 = call-site attrs (VFABI variant list lives here); #1 = purity on @exp decl
    call_attr = (
        '#0 = { "vector-function-abi-variant"='
        '"_ZGVbN2v_exp,_ZGVdN4v_exp,_ZGVeN8v_exp" }'
        if with_attr
        else "#0 = { nounwind }"
    )
    return f"""
target triple = "{llvm.get_default_triple()}"

define void @kernel(double* noalias nocapture readonly %in,
                    double* noalias nocapture %out, i64 %n) {{
entry:
  %z = icmp sgt i64 %n, 0
  br i1 %z, label %loop, label %exit
loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %pin = getelementptr inbounds double, double* %in, i64 %i
  %x = load double, double* %pin, align 8
  %e = call fast double @exp(double %x) #0
  %pout = getelementptr inbounds double, double* %out, i64 %i
  store double %e, double* %pout, align 8
  %i.next = add nuw nsw i64 %i, 1
  %c = icmp slt i64 %i.next, %n
  br i1 %c, label %loop, label %exit
exit:
  ret void
}}

declare double @exp(double) #1
declare <2 x double> @_ZGVbN2v_exp(<2 x double>) #1
declare <4 x double> @_ZGVdN4v_exp(<4 x double>) #1
declare <8 x double> @_ZGVeN8v_exp(<8 x double>) #1

attributes {call_attr}
attributes #1 = {{ nounwind willreturn mustprogress memory(none) }}
"""


def optimize(ir_text: str) -> str:
    mod = llvm.parse_assembly(ir_text)
    mod.verify()
    target = llvm.Target.from_default_triple()
    features = llvm.get_host_cpu_features().flatten()
    tm = target.create_target_machine(
        cpu=llvm.get_host_cpu_name(), features=features, opt=3
    )
    pto = llvm.create_pipeline_tuning_options(speed_level=3, size_level=0)
    pto.loop_vectorization = True
    pto.slp_vectorization = True
    pb = llvm.create_pass_builder(tm, pto)
    mpm = pb.getModulePassManager()
    mpm.run(mod, pb)
    return str(mod)


def report(tag: str, opt_ir: str):
    import re
    vecbody = len(re.findall(r"vector\.body", opt_ir))
    vexp = re.findall(r"<\d+ x double> @_ZGV\w+_exp", opt_ir)
    scal = len(re.findall(r"call (?:fast )?double @exp", opt_ir))
    print(f"\n--- {tag} ---")
    print(f"  vector.body              : {vecbody}")
    print(f"  vector exp calls (libmvec): {len(vexp)}  {sorted(set(vexp))}")
    print(f"  leftover scalar exp calls : {scal}")


if __name__ == "__main__":
    for with_attr in (False, True):
        tag = "WITH vfabi attr" if with_attr else "baseline (no attr)"
        try:
            report(tag, optimize(make_ir(with_attr)))
        except Exception as e:
            print(f"\n--- {tag} ---\n  ERROR: {type(e).__name__}: {e}")
