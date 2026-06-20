"""Can promising LLVM 'no duplicate indices' let a scatter loop vectorize its value-compute?

PyTensor already has `ignore_duplicates` on AdvancedIncSubtensor1. With unique indices there
is NO cross-iteration memory dependency, so the vectorizer may widen the value-compute (and
scalarize just the indexed stores). We tell LLVM via `llvm.loop.parallel_accesses` +
`llvm.access.group` metadata on the indexed store. Compare WITHOUT vs WITH that promise.

Loop modeled:  for i in 0..n:  out[idx[i]] += exp(in[i]) * 2 + 1   (an 'inc' RMW scatter)
Result: inc WITHOUT promise -> value-compute SCALAR (vector.body=0); WITH promise ->
VECTORIZED (vector.body=6). (A pure 'set' store-only scatter vectorizes either way, since
scalarized in-order stores are safe even with duplicates; only the RMW 'inc' needs it.)
"""
import re

import llvmlite.binding as llvm

for _i in ("initialize_native_target", "initialize_native_asmprinter"):
    try:
        getattr(llvm, _i)()
    except Exception:
        pass

TRIPLE = llvm.get_default_triple()


def make_ir(promise: bool):
    # access-group + parallel_accesses metadata only when we promise uniqueness
    if promise:
        store_md = ", !llvm.access.group !0"
        loop_md = "!1 = distinct !{!1, !2}\n!2 = !{!\"llvm.loop.parallel_accesses\", !0}\n!0 = distinct !{}"
        latch_md = ", !llvm.loop !1"
    else:
        store_md = ""
        loop_md = ""
        latch_md = ""
    return f"""
target triple = "{TRIPLE}"
define void @scatter(double* noalias nocapture readonly %in,
                     i64* noalias nocapture readonly %idx,
                     double* noalias nocapture %out, i64 %n) {{
entry:
  %z = icmp sgt i64 %n, 0
  br i1 %z, label %loop, label %exit
loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %pin = getelementptr inbounds double, double* %in, i64 %i
  %x = load double, double* %pin, align 8{store_md}
  %e = call fast double @exp(double %x)
  %v0 = fmul fast double %e, 2.000000e+00
  %v = fadd fast double %v0, 1.000000e+00
  %pj = getelementptr inbounds i64, i64* %idx, i64 %i
  %j = load i64, i64* %pj, align 8{store_md}
  %pout = getelementptr inbounds double, double* %out, i64 %j
  %old = load double, double* %pout, align 8{store_md}
  %new = fadd fast double %old, %v
  store double %new, double* %pout, align 8{store_md}
  %i.next = add nuw nsw i64 %i, 1
  %c = icmp slt i64 %i.next, %n
  br i1 %c, label %loop, label %exit{latch_md}
exit:
  ret void
}}
declare double @exp(double) #0
attributes #0 = {{ nounwind willreturn mustprogress memory(none) }}
{loop_md}
"""


def optimize(ir_text):
    mod = llvm.parse_assembly(ir_text)
    mod.verify()
    tm = llvm.Target.from_default_triple().create_target_machine(
        cpu=llvm.get_host_cpu_name(), features=llvm.get_host_cpu_features().flatten(), opt=3
    )
    pto = llvm.create_pipeline_tuning_options(speed_level=3, size_level=0)
    pto.loop_vectorization = True
    pb = llvm.create_pass_builder(tm, pto)
    pb.getModulePassManager().run(mod, pb)
    return str(mod)


def report(tag, ir):
    opt = optimize(ir)
    vbody = len(re.findall(r"vector\.body", opt))
    vexp = len(re.findall(r"<\d+ x double> @llvm\.exp", opt))
    vmul = len(re.findall(r"fmul[^\n]*<\d+ x double>", opt))
    print(f"  {tag:28} vector.body={vbody}  vector_exp_intrinsic={vexp}  "
          f"vector_fmul={vmul}  -> value-compute {'VECTORIZED' if vbody else 'scalar'}")


if __name__ == "__main__":
    print("Scatter value-compute vectorization (host CPU has no AVX512 scatter; stores stay scalar):")
    report("WITHOUT no-dup promise", make_ir(False))
    report("WITH no-dup promise (parallel_accesses)", make_ir(True))
