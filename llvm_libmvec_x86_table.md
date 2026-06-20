# Extend the x86_64 libmvec table in VecFuncs.def to the modern glibc set

### Description

On x86_64, `-fveclib=libmvec` only vectorizes `sin cos tan pow exp log` — that's all the `TLI_DEFINE_LIBMVEC_X86_VECFUNCS` block in `VecFuncs.def` maps (same on `release/20.x`, `release/21.x`, and `main`). Everything else glibc's libmvec exports (`exp2 log2 log10 expm1 log1p tanh sinh cosh asin acos atan cbrt …`) stays scalar — even though the kernels are present and **gcc auto-vectorizes and links them fine on the same machine**.

Output from [`libmvec_table_proof.sh`](scripts_loopvec/libmvec_table_proof.sh) on glibc 2.40 / AVX2, gcc 14.3.1 vs clang 19.1.7:

```
==== auto-vectorization: gcc vs clang -fveclib=libmvec (per function) ====
  fn     | gcc                    | clang -fveclib=libmvec
  -------+------------------------+-----------------------
  exp    | _ZGVbN2v_exp           | _ZGVbN2v_exp            <- the only one in LLVM's x86 table
  exp2   | _ZGVbN2v_exp2          | scalar (call exp2)
  tanh   | _ZGVbN2v_tanh          | scalar (call tanh)
  log1p  | _ZGVbN2v_log1p         | scalar (call log1p)

# kernels are right there: nm -D /lib64/libmvec.so.1
  exp2  : _ZGVbN2v_exp2 _ZGVcN4v_exp2 _ZGVdN4v_exp2 _ZGVeN8v_exp2
  log1p : _ZGVbN2v_log1p _ZGVcN4v_log1p _ZGVdN4v_log1p _ZGVeN8v_log1p

# the gcc binary links libmvec.so.1 and runs, bit-identical to scalar libm:
  exp2 max abs err vs libm: 0.00e+00   (tanh, log1p likewise)
```

So glibc ships the kernels and gcc uses them — only LLVM's table is missing the entries.

The small set is just the original MVP from D88154 (sin/cos/exp/pow/log "initial version", commit [`57cdc52c4df0`](https://github.com/llvm/llvm-project/commit/57cdc52c4df0)), never a deliberate cap — no review thread ever discussed the function list. AArch64 (#143696) and RISC-V (#119844) recently got the full glibc-2.40 set, so x86 now lags both its own glibc and the other arches. The `SLEEFGNUABI` and `AMDLIBM` tables in the same file already carry the full set for x86-class targets, so the VFABI machinery handles these functions today — the libmvec-x86 block just hasn't been grown.

Ask: mirror the AArch64 glibc-2.40 list (#143696) into `TLI_DEFINE_LIBMVEC_X86_VECFUNCS`, with the masked + AVX-512 widths and glibc-version gating. One x86-specific thing to sort out: `-fveclib=libmvec` implies `-fno-math-errno` on AArch64/ArmPL/SLEEF but not on x86 (#112580), so the errno handling for the errno-setting functions needs aligning.

I don't work on LLVM internals, so I may be misjudging the effort or missing a reason the x86 list is kept minimal — happy to be corrected.
