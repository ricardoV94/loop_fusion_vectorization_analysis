#!/usr/bin/env bash
# Proof that glibc's libmvec ships vectorized kernels for exp2/tanh/log1p that
# gcc auto-vectorizes and links, but clang's -fveclib=libmvec leaves scalar --
# i.e. the gap is purely LLVM's TLI_DEFINE_LIBMVEC_X86_VECFUNCS table, not the .so.
# no `set -e`/`pipefail`: greps legitimately return nonzero on the scalar cases,
# and `head` closing pipes early would otherwise abort via SIGPIPE.
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT

echo "================ system ================"
gcc --version | head -1
clang --version | head -1
ldd --version | head -1
printf 'cpu flags: '; grep -oE '\b(sse2|avx|avx2|avx512f|fma)\b' /proc/cpuinfo | sort -u | tr '\n' ' '; echo
printf 'libmvec  : '; ls -l /lib64/libmvec.so.1 2>/dev/null | awk '{print $NF, "("$5" bytes)"}'

# control = exp (in LLVM's table); the rest are NOT in LLVM's x86 table
FNS="exp exp2 tanh log1p"

echo
echo "============ does libmvec.so export the kernels? (nm) ============"
for fn in $FNS; do
  printf '  %-6s: ' "$fn"
  nm -D /lib64/libmvec.so.1 | grep -oE "_ZGV[A-Za-z0-9]+_${fn}\b" | sort -u | tr '\n' ' '; echo
done

echo
echo "==== auto-vectorization: gcc vs clang -fveclib=libmvec (per function) ===="
printf '  %-6s | %-22s | %-22s\n' fn gcc "clang -fveclib=libmvec"
printf '  %-6s-+-%-22s-+-%-22s\n' "------" "----------------------" "----------------------"
for fn in $FNS; do
  cat > "$tmp/f.c" <<EOF
#include <math.h>
void f(double *restrict y,const double *restrict x,long n){for(long i=0;i<n;i++) y[i]=${fn}(x[i]);}
EOF
  g=$(gcc   -O3 -ffast-math -march=native               -S "$tmp/f.c" -o - 2>/dev/null | grep -oE "_ZGV[A-Za-z0-9]+_${fn}\b" | sort -u | head -1)
  c=$(clang -O3 -ffast-math -march=native -fveclib=libmvec -S "$tmp/f.c" -o - 2>/dev/null | grep -oE "_ZGV[A-Za-z0-9]+_${fn}\b" | sort -u | head -1)
  printf '  %-6s | %-22s | %-22s\n' "$fn" "${g:-scalar (call $fn)}" "${c:-scalar (call $fn)}"
done

echo
echo "============ gcc links libmvec and runs correctly ============"
cat > "$tmp/run.c" <<'EOF'
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#define N 100003
static double x[N], y[N];
void v_exp2 (double *restrict y,const double *restrict x,long n){for(long i=0;i<n;i++) y[i]=exp2 (x[i]);}
void v_tanh (double *restrict y,const double *restrict x,long n){for(long i=0;i<n;i++) y[i]=tanh (x[i]);}
void v_log1p(double *restrict y,const double *restrict x,long n){for(long i=0;i<n;i++) y[i]=log1p(x[i]);}
int main(void){
  for(long i=0;i<N;i++) x[i] = (i%200)/100.0 - 1.0;          /* in [-1,1) */
  double m=0; v_exp2(y,x,N);  for(long i=0;i<N;i++){double e=fabs(y[i]-exp2 (x[i])); if(e>m)m=e;} printf("  exp2  max abs err vs libm: %.2e\n", m);
  m=0;        v_tanh(y,x,N);  for(long i=0;i<N;i++){double e=fabs(y[i]-tanh (x[i])); if(e>m)m=e;} printf("  tanh  max abs err vs libm: %.2e\n", m);
  m=0;        v_log1p(y,x,N); for(long i=0;i<N;i++){double e=fabs(y[i]-log1p(x[i])); if(e>m)m=e;} printf("  log1p max abs err vs libm: %.2e\n", m);
  return 0;
}
EOF
gcc -O3 -ffast-math -march=native "$tmp/run.c" -o "$tmp/run" -lm
"$tmp/run"
printf '  links   : '; ldd "$tmp/run" | grep -oE 'libmvec[^ ]*' | head -1
printf '  _ZGV in binary: '; objdump -d "$tmp/run" | grep -oE '_ZGV[A-Za-z0-9]+_(exp2|tanh|log1p)' | sort -u | tr '\n' ' '; echo
