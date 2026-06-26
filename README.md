# Loop fusion & vectorization analysis (PyTensor / Numba / LLVM)

An investigation into two coupled questions in PyTensor's Numba backend:

1. **Does eager elemwise/reduction/gather-scatter fusion produce loop bodies that LLVM can
   actually auto-vectorize**, or is fusion silently throwing away SIMD?
2. **Can vectorized transcendentals (`exp`/`log`/`log1p`/`expm1`/`softplus`/…) be recovered**
   on a stock llvmlite now that SVML is gone — and what does shipping them do to (1)?

All experiments were run on an AMD Ryzen 5 2400G (**znver1, AVX2, no AVX-512**), LLVM 20 /
llvmlite 0.46–0.47 / numba 0.64–0.65. Version-dependent findings are flagged; the LLVM-15
`#10060` laptop is the load-bearing re-check still outstanding.

> Provenance: distilled from work on PyTensor's `numba_simd` / `vectorizable_log1p_expm1`
> branches. The detailed logs are `loop_vectorization.md` and `veclib_math_bench.md`; this
> README is the executive summary.

## Repository layout

| path | what |
|---|---|
| `loop_vectorization.md` | the full investigation log — 19 experiments, fusion poison map, veclib design, productionization, dtype battery |
| `veclib_math_bench.md` | microbenchmarks + ULP accuracy for the new `softplus`/`log1p`/`expm1` SIMD lowerings (f32 & f64, vs scalar and vs libmvec/AMDLIBM) |
| `veclib_tli_proposal.md` | upstream ask: expose LLVM's `-vector-library` (TLI veclib) in llvmlite/numba |
| `llvm_libmvec_x86_table.md` | upstream LLVM issue: extend the x86 `libmvec` `VecFuncs.def` table to the modern glibc set (it stops at `sin cos tan pow exp log`) |
| `llvm_amdlibm_issue.md` | upstream LLVM bug: `-vector-library=AMDLIBM` selects a 512-bit `amd_vrd8_log` on an AVX2-only target → SIGILL |
| `scripts_loopvec/` | the fusion/vectorization probes & benchmarks (incl. `poison_price_*` = Experiment 19) |
| `scripts_mathbench/` | the `softplus`/`log1p`/`expm1` microbenchmark & ULP harnesses |

## Headline findings

### Fusion is win-or-tie almost everywhere — but veclib creates the exceptions

On LLVM 20, **eager fusion is win-or-tie in nearly every case measured**, even when it reduces
SIMD: fusing `a*b+c+d*e` or `a*b+c+exp(d)+e` is ~30% *faster* than unfused, because the saved
intermediate / single memory pass outweighs reduced unrolling. What survives fusion:

- **arithmetic, reductions (total & axis), reduce-of-indexed-read**: vectorize fine when fused.
- **an unmapped transcendental (libm `exp`/`log`)**: scalarized *in place*, does **not** poison
  vectorizable neighbors (LLVM 20 — rule-1 "poisoning" refuted for libm calls).
- **gather (`x[I]`)**: scalar element loads, but surrounding compute/reduction still vectorize.

The genuine scalar cliffs are about the **nature of the op**, not fusion eagerness:

#### Mechanism: scalarize-in-place vs whole-loop poison

The table below hinges on one distinction. When LLVM meets an op it can't do 4-wide, it does
one of two things:

- **scalarize in place** (libm `exp`/`log`): LLVM still vectorizes the *loop* (4 elements per
  iteration); it just unpacks the vector for that one op, calls scalar `exp` 4×, and repacks. The
  arithmetic on either side **stays packed**. It recognizes `exp` (widens to `@llvm.exp.v4f64`,
  then the backend lowers the call per-lane), so only the call is scalar:
  ```
  vmulpd  %ymm…        ; a*b        — PACKED (4 lanes)
  call exp ×4          ; exp(c)     — scalar, in place
  vaddpd  %ymm…        ; a*b+exp(c) — PACKED
  ```
- **poison the whole loop** (cython `psi`, objmode, `inc`-scatter): the op is opaque or carries a
  cross-iteration dependency LLVM can't reason about, so it **refuses to vectorize the loop at
  all** — *everything* goes scalar (`vmulsd`/`vaddsd`, 1 element per iteration), dragging the
  arithmetic down with it.

So "poisons the loop? NO" means *the surrounding SIMD survives*, not that the op itself is fast.
That's why fusing libm `exp` in is ~perf-neutral (only the call scalarizes, and fusion still saves
a memory pass) while fusing a poison op scalarizes its vectorizable neighbors — the whole basis of
Experiment 19.

| poison tier | mechanism | cost | poisons the loop? |
|---|---|---|---|
| libm `exp`/`log` | LLVM widens then scalarizes the call in place | ~3 ns/call | **NO** |
| cython_special (`psi`/digamma) | opaque C pointer call, no LLVM intrinsic | ~18 ns/call | **YES** (whole loop scalar) |
| `inc`-scatter (`x[I].inc`) | serial read-modify-write, duplicate-index hazard | memory-bound | **YES** (serial RMW) |
| objmode (`tri_gamma`) | per-element Python callback | ~21 µs/elem (!) | YES + catastrophic |

### ⭐ The poison price equation, and how the new SIMD hook re-prices it (Experiment 19)

This is the **new result** in this repo. Co-fusing a poison op P with heavy value-compute V
scalarizes the whole loop; the wall-clock price is

```
poison_price  ≈  (scalar_V − vector_V)  −  (one saved array pass)
```

Fusion **loses** only when V is *heavy and vectorizable*, so `scalar_V − vector_V` is large.
Before the new branch, the only heavy vectorizable transcendentals were the libmvec MVP set
`{exp, log, sin, cos, pow, tan}`. **`softplus`, `log1p`, `expm1` did not vectorize at all**
(the LoopVectorizer cost-model refuses `log1p`/`expm1`; softplus carried the `log1p` op +
branches), so for them `scalar_V == vector_V` and co-fusing a poison was a **wash**.

The branch *"SIMD/cache-friendly log1p, expm1, softplus"* reformulates those three to lower to a
vectorizable `exp`/`log`, so under `numba__veclib` they now vectorize — and the poison price
**flips positive**. Measured fused/unfused ratio (>1.10 = fusion loses), veclib OFF → ON:

| co-fused heavy op | cython `psi` poison | `inc`-scatter poison |
|---|---|---|
| `exp` (control, pre-branch MVP) | 0.91 → **1.51** | 0.90 → **2.45** |
| **`softplus`** (newly SIMD) | 1.11 → **2.12** | 1.15 → **2.59** |
| **`log1p`** (newly SIMD) | 0.92 → **1.55** | 0.96 → **2.12** |
| **`expm1`** (newly SIMD) | 0.97 → **1.64** | 1.02 → 1.00 (stays wash*) |

IR confirms the mechanism: `softplus(a)` alone has **12** `vector.body` blocks; fused with
`psi` it has **0** — the poison scalarizes the entire loop.

**Why it matters:** `softplus` is *the* dominant ADVI/logp transcendental and `log1p`/`expm1` are
ubiquitous in log-likelihoods. The set of graphs that hit the Exp 12/16 fusion loss grew from
"uses bare `exp`/`log` next to a poison" to "uses `softplus`/`log1p`/`expm1` next to a poison" —
a much larger blast radius. The loss is **contingent on veclib**: shipping the SIMD lowerings is
exactly what creates the fusion-policy concern. *(\*`expm1`'s heavy 15-term-poly+branch lowering
vectorizes less cleanly, so its price stays near zero under the memory-bound scatter.)*

**Mitigations** (already scoped in the log, now higher-value):
1. **No-dup scatter promise** — emit `llvm.loop.parallel_accesses` when indices are unique
   (`ignore_duplicates`) so a `softplus`/`log1p` value-compute fused into an `inc` scatter still
   vectorizes (recovers `vector.body` 0 → 6).
2. **Fusion split/guard** — keep a cython/objmode poison op out of a Composite when the co-fused
   value-compute contains veclib-mappable transcendentals; the rule must now key on the expanded
   set `{exp, log, sin, cos, pow, tan, log1p, expm1, softplus}`.

### Vectorized transcendentals are recoverable on stock llvmlite (SVML is gone)

Since llvmlite 0.45 / numba 0.62, `USING_SVML` is `False` and every `exp`/`log` lowers to a
scalar libm call. Two working routes restore SIMD, neither needing a patched LLVM:

- **Declarative (clean, in-tree)** — `set_option("", "-vector-library=LIBMVEC-X86")` +
  `load_library_permanently("libmvec.so.1")` *before* importing numba makes LLVM's own
  `inject-tli-mappings` + `replace-with-veclib` passes emit `_ZGVdN4v_exp` calls. This is what
  the in-tree `numba__veclib` flag uses. Coverage = the active library's LLVM TLI table.
- **DIY regex rewrite** — let the LoopVectorizer widen to `@llvm.<fn>.vNf64`, then text-rewrite
  the intrinsics to libmvec symbols in `_optimize_final_module`. Needed only for libraries/ops the
  TLI table doesn't cover (e.g. SLEEF on x86, which has *no* x86 TLI table).

Measured **~2–3× faster than numpy** on cache-resident `exp`/`log` (compute-bound regime). The
`softplus`/`log1p`/`expm1` lowerings get **1.2–1.9× (f64)** and **3.8–9.0× (f32)** under libmvec,
and **sigmoid** (via a division-guard select) **2.7× / 5.8×**; ULP accuracy is `expm1 ≤1`,
`log1p ≤2`, `softplus ~2` (inherits log1p's error). Full numbers in `veclib_math_bench.md`.

### The x86 libmvec coverage wall

The clean declarative knob only vectorizes what LLVM's **x86 TLI table** lists, which lags glibc:

- `LIBMVEC-X86`: only `exp log sin cos tan pow` (the original D88154 MVP). `log1p`/`expm1`/… stay
  scalar **even though glibc ships the kernels and gcc auto-vectorizes them** → `llvm_libmvec_x86_table.md`.
- `SLEEFGNUABI`: **nothing** on x86 (it's an AArch64/RISC-V-only table).
- `AMDLIBM`: broad (`exp2 log2 log10 expm1 log1p cbrt …`) but needs AOCL-LibM installed, and on
  AVX2-only CPUs LLVM mis-selects a **512-bit `amd_vrd8_log` → SIGILL** → `llvm_amdlibm_issue.md`.

So for `log1p`/`expm1` on stock x86 glibc today, **owning the vector call directly**
(`_ZGVdN4v_log1p`, prototyped at 3.7×) is the only route that both runs and gets 4-wide — which is
why the in-tree lowerings reformulate to `exp`/`log` (covered by the MVP table) rather than calling
`log1p`/`expm1` veclib symbols.

### ⭐ A division blocks the reformulation — a guard `select` rescues it (sigmoid)

Reformulating to `exp`/`log` is necessary but **not sufficient**: a division in the loop body
silently keeps it scalar even when the transcendental is covered. `exp(x)` and `1 + exp(x)`
vectorize, but `1/(1+exp(-x))` (sigmoid), `1/exp(x)`, and `exp(x)/(1+x)` all stay scalar. The
fix is a **division-guard `select`**: `d = 1 + exp(-x); 0 if d == 0 else 1/d` vectorizes — and
the guard can be *dead* (`d ≥ 1` always); it just lets the LoopVectorizer pull the division
through. This is the same mechanism behind `_log1p_via_log`'s `um1 == 0` select — remove the
select and the identical division goes scalar. It generalizes the "`select` stays vectorizable"
note below to **"a `select` can *enable* vectorization a bare division would block."**

Payoff: a vectorizable **sigmoid** at **2.74× (f64) / 5.77× (f32)** under libmvec, with the dead
select ~neutral when no library is wired. Reverse caveat — `exp2` as `exp(x·ln2)` **cannot** be a
float32 helper: the argument rounds and `exp` amplifies it (~17 ulp at `x=127`), so a dedicated
`exp2` is justified. Empirical primitive survey (what actually fires) + numbers in
`veclib_math_bench.md` (Part 5).

### Other confirmed results

- **No O(n²) alias-check blowup** for wide fan-in fused bodies (2→64 inputs): zero runtime
  memchecks, flat — numba's default per-pointer `noalias` already suppresses them.
- **float32 behaves exactly like float64** (8-wide SIMD, veclib fires as `_ZGV..N8v_expf`, same
  fusion/poison verdicts). Mixed f32+f64 vectorizes with `vcvt` overhead (not a poison).
- **Integer divide/modulo don't vectorize** (no packed `idiv`); even `// constant` and `//2^k`
  stay scalar because PyTensor's floor-division lowering blocks magic-number vectorization — a
  recoverable ~10× cliff that *looks* free.
- **Domain guards**: `switch`/`where` and `max(min(...))` if-convert to vector `select` and stay
  vectorizable (veclib fires); **`clip` lowers to a real branch and kills vectorization**.

## Running the scripts

All scripts run against a PyTensor checkout's virtualenv with numba/llvmlite installed:

```bash
# fusion/vectorization probes (run from a dir containing scripts_loopvec/)
.venv/bin/python scripts_loopvec/probe.py arith          # un-fused primitive codegen
.venv/bin/python scripts_loopvec/fusion_tradeoff.py      # fused vs unfused wall-clock

# Experiment 19 — the poison price (two processes: old world vs new world)
OMP_NUM_THREADS=1 taskset -c 0 .venv/bin/python scripts_loopvec/poison_price_simd.py scalar
OMP_NUM_THREADS=1 taskset -c 0 .venv/bin/python scripts_loopvec/poison_price_simd.py libmvec
.venv/bin/python scripts_loopvec/poison_price_ir.py fused   # IR mechanism check

# math-bench: SIMD speedup & ULP of the new lowerings
.venv/bin/python scripts_mathbench/debug_pytensor_veclib.py libmvec
.venv/bin/python scripts_mathbench/debug_ulp_real.py
```

Notes:
- `numba__veclib` is a **string** naming the library (default `""`); wire the library into LLVM
  yourself first (see above) and verify with PyTensor's `scripts/check_numba_veclib.py`.
- Heavy benchmarks are pinned to one core (`taskset -c 0`, `OMP/NUMBA_NUM_THREADS=1`) for stable
  best-of-N timings; the codegen probes set `NUMBA_DUMP_OPTIMIZED`/`NUMBA_DUMP_ASSEMBLY` and must
  run one case per process (the dump env is global).
- Trust **ASM packed ops** / `vector.body` for the *compute* loop, not module-global `_ZGV`/
  `vector.body` string counts (they include numba runtime helpers and VFABI attribute strings).
