import ctypes, time, sys, numba, numpy as np
@numba.njit(cache=False)
def _w(): return 0
_w()
import llvmlite.binding as llvm
libm  = ctypes.CDLL('libm.so.6')
libmv = ctypes.CDLL('libmvec.so.1')
llvm.add_symbol('log1p', ctypes.cast(libm.log1p, ctypes.c_void_p).value)
llvm.add_symbol('_ZGVdN4v_log1p', ctypes.cast(libmv._ZGVdN4v_log1p, ctypes.c_void_p).value)
triple=llvm.get_default_triple()

# scalar baseline (what numba emits today)
scalar_ir=f'''target triple = "{triple}"
define void @f(ptr noalias %out, ptr noalias %in, i64 %n) {{
entry:
  %c = icmp sgt i64 %n, 0
  br i1 %c, label %loop, label %exit
loop:
  %i = phi i64 [0,%entry],[%inext,%loop]
  %pin = getelementptr double, ptr %in, i64 %i
  %v = load double, ptr %pin
  %l = call double @log1p(double %v)
  %pout = getelementptr double, ptr %out, i64 %i
  store double %l, ptr %pout
  %inext = add i64 %i, 1
  %done = icmp eq i64 %inext, %n
  br i1 %done, label %exit, label %loop
exit:
  ret void
}}
declare double @log1p(double) memory(none) nounwind willreturn
'''

# OWN-THE-VECTORIZATION: 4-wide libmvec call + scalar tail
vec_ir=f'''target triple = "{triple}"
define void @f(ptr noalias %out, ptr noalias %in, i64 %n) {{
entry:
  %n4 = and i64 %n, -4
  br label %vcond
vcond:
  %i = phi i64 [0,%entry],[%inext,%vbody]
  %lt = icmp slt i64 %i, %n4
  br i1 %lt, label %vbody, label %tcond
vbody:
  %pin = getelementptr double, ptr %in, i64 %i
  %v = load <4 x double>, ptr %pin, align 8
  %r = call <4 x double> @_ZGVdN4v_log1p(<4 x double> %v)
  %pout = getelementptr double, ptr %out, i64 %i
  store <4 x double> %r, ptr %pout, align 8
  %inext = add i64 %i, 4
  br label %vcond
tcond:
  %j = phi i64 [%n4,%vcond],[%jnext,%tbody]
  %lt2 = icmp slt i64 %j, %n
  br i1 %lt2, label %tbody, label %exit
tbody:
  %pin2 = getelementptr double, ptr %in, i64 %j
  %sv = load double, ptr %pin2
  %sr = call double @log1p(double %sv)
  %pout2 = getelementptr double, ptr %out, i64 %j
  store double %sr, ptr %pout2
  %jnext = add i64 %j, 1
  br label %tcond
exit:
  ret void
}}
declare <4 x double> @_ZGVdN4v_log1p(<4 x double>)
declare double @log1p(double) memory(none) nounwind willreturn
'''

def jit_time(ir, label):
    tm=llvm.Target.from_default_triple().create_target_machine(cpu=llvm.get_host_cpu_name(),features=llvm.get_host_cpu_features().flatten(),opt=3)
    m=llvm.parse_assembly(ir); m.verify()
    pto=llvm.create_pipeline_tuning_options(speed_level=3,size_level=0); pto.loop_vectorization=True
    pb=llvm.create_pass_builder(tm,pto); pb.getModulePassManager().run(m,pb)
    tm2=llvm.Target.from_default_triple().create_target_machine(cpu=llvm.get_host_cpu_name(),features=llvm.get_host_cpu_features().flatten(),opt=3)
    ee=llvm.create_mcjit_compiler(m, tm2); ee.finalize_object()
    cf=ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64)(ee.get_function_address('f'))
    n=2160*50; inp=(np.random.default_rng(0).random(n)+0.5); out=np.empty(n)
    ip=inp.ctypes.data_as(ctypes.c_void_p); op=out.ctypes.data_as(ctypes.c_void_p)
    cf(op, ip, n); err=np.max(np.abs(out-np.log1p(inp))); best=1e9
    for _ in range(400):
        s=time.perf_counter(); cf(op, ip, n); best=min(best, time.perf_counter()-s)
    print(f'{label:34} {best*1e6:7.1f} us  max_abs_err={err:.2e}')
    return ee  # keep alive

keep=[jit_time(scalar_ir if sys.argv[1]=='scalar' else vec_ir, sys.argv[1])]
