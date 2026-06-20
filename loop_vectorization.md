# Loop vectorization of fused Numba kernels — investigation log

Goal: find out whether PyTensor's (eager) elemwise/reduction/gather-scatter fusion
in the Numba backend produces loop bodies that LLVM can actually auto-vectorize, or
whether fusion is silently throwing away SIMD perf.

## HEADLINE RESULTS

0. **Fusion is win-or-tie in every case measured (LLVM 20), even when it reduces SIMD.**
   Proper fused-vs-unfused (real graph, `elemwise_fusion` toggle): arith `a*b+c+d*e`
   0.70x, `a*b+c+exp(d)+e` 0.71x — fusion ~30% FASTER even though the fused loop is less
   vectorized (reduced unrolling, scalarized exp), because it avoids materializing
   intermediates / makes one pass. (Exp 8; supersedes Exp 6's flawed two-kernel baseline.)
   Poisoning breakdown — what stays SIMD when fused:
   - arithmetic + libm `exp`: add/mul keep packed SIMD, exp scalarized in place, NO poison.
   - arithmetic + `scipy.special.cython_special` op (e.g. `psi`/digamma): opaque C-pointer
     call, no LLVM intrinsic -> **POISONS** the whole loop (no vector.body, add/mul go
     scalar). The true rule-1 poison. ~18ns/call (vs objmode's ~21us). Fused-vs-unfused is a
     WASH for light/cheap surrounding work, but **fused LOSES ~1.67x when heavy vectorizable
     ops (veclib transcendentals) are co-fused** — the poison scalarizes them (Exp 12).
   - gather (`x[I]`): never poisons; compute + reduction vectorize (loads are scalar).
   - reduction `sum(axis)`: partial-sum `vaddpd` survives fusion with gather/exp.
   - **scatter `inc` (`x[I].inc`): DOES poison — the RMW load+store forces the whole fused
     loop scalar, scalarizing the value-compute that would vectorize if unfused.** (Exp 8.)
     Tie-or-win in wall-clock (Exp 5, 0.95x) anyway, but it's the one genuine
     vectorization-loss case. FIX (Exp 10): with `ignore_duplicates`/known-unique indices,
     emit `llvm.loop.parallel_accesses` -> value-compute vectorizes again (vbody 0->6).
     (Note: XLA avoids this by NOT fusing scatter at all — keeps value-compute separate &
     vectorizable; PyTensor fuses + can promise no-dup to get both. `set` scatter is fine
     either way.)
   - objmode ops (`tri_gamma`): kill all SIMD, but catastrophic fused or not
     (~21us/element) → fix is nopython impls, not fusion policy.
   See Experiments 1, 5, 6, 7, 8. (Re-check on LLVM 15.)


1. **Vectorized transcendentals are recoverable on stock llvmlite (SVML is gone).**
   The LoopVectorizer already widens `exp`/`log`/... to `@llvm.<fn>.vNf64` intrinsics;
   we just need to lower those to a vector math lib ourselves (SVML's old job).
   A ~60-line numba monkeypatch (`scripts_loopvec/veclib_patch.py`) rewrites them to
   glibc **libmvec** calls + registers the symbols. Validated in the real PyTensor->numba
   path: correct, and **~3x faster than base pytensor / ~2-3x faster than numpy** on
   cache-resident `exp` (n=10000: 19us vs 54us numpy). Zero `vectorize_codegen` changes.
   See Experiments 2-4. Caveats: compute-bound only; libmvec ~4 ULP; LLVM-version & x86/
   glibc dependent; re-validate on the LLVM-15 laptop where #10060's 6x gap lives.
2. **Eager fusion is mostly NOT throwing away SIMD on LLVM 20** — arithmetic, reductions
   (total+axis), and reduce-of-indexed-read all vectorize when fused; an unmapped
   transcendental is scalarized *in place* without poisoning fused neighbors. The genuine
   scalar cliffs are scatter (`inc`/`set`, serial RMW) and indexed gather loads. See
   Experiment 1 and the fusion-tradeoff investigation below.

## Background / mental model (established before this log)

- PyTensor's Numba `vectorize_codegen` emits a **scalar** `cgutils.for_range` loop
  (zero `VectorType` in the file) and **relies on LLVM's LoopVectorizer** to widen it.
  The recent `noalias` / scoped-`alias.scope` metadata work (branch
  `reduction_fusion_with_scope_markers`) exists precisely to let the LoopVectorizer
  skip runtime overlap checks. So we are already in the "emit scalar, let LLVM fuse
  iterations" regime.
- `Composite` = higher-level op-graph fusion (one pass, no materialized intermediates).
  Open question: does the fused scalar body survive *iteration-level* vectorization.

### LLVM LoopVectorizer rules that matter for a fused body (hypotheses to test)

1. **One opaque call poisons the whole loop.** A `call` with no vector variant that
   doesn't inline (e.g. `exp`/`log` with no SVML/libmvec/SLEEF mapping) makes the
   vectorizer bail on the ENTIRE loop — so fusing a transcendental into otherwise
   vectorizable arithmetic scalarizes the arithmetic too. **Highest-leverage claim.**
2. Mixed dtype narrows effective vector width.
3. Reductions vectorize only with `reassoc` fastmath + a recognized pattern.
4. Non-unit stride → gather/scatter → often judged unprofitable → scalar.
5. Alias-pair runtime checks grow ~O(n^2) in #inputs (noalias work attacks this).
6. Loop must be countable / single-latch / no early exit.
7. Cost model can decline even a legal vectorization.

Fastmath flags PyTensor sets (basic.py `numba_njit`, when `config.numba__fastmath`):
`{arcp, contract, afn, reassoc, nsz}` — note `afn`+`reassoc` present (license SVML/
reduction vectorization); `nnan`/`ninf` deliberately absent (keep NaN/Inf semantics).
On this machine: `USING_SVML=False`, no `__svml_*`/libmvec/SLEEF symbols registered.

## Methodology

Build scalar `Composite`s by hand and wrap in `Elemwise` (and reduction / advanced
subtensor for gather/scatter), so a single fused loop is produced **without relying on
rewrites**. Compile with `Mode("numba", optimizer=None)`. Capture ground-truth codegen
via env vars set before importing numba:

- `NUMBA_DUMP_OPTIMIZED=1` → optimized LLVM IR (look for `vector.body`, `<4 x double>`,
  scalar `call double @exp`, `llvm.fmuladd.v*`).
- `NUMBA_DUMP_ASSEMBLY=1` → x86 asm (ground truth: `vfmadd`/`vmulpd`/`vaddpd` = SIMD;
  `vgatherqpd`/`vscatter` = gather/scatter; `call exp` = scalar transcendental).

Harness: `scripts_loopvec/probe.py <case>` (one case per process; dump env is global).
Each case prints whether a `vector.body` exists and counts SIMD vs scalar markers.

## Cases

- `arith`    : Composite([a,b,c], a*b+c)            — expect clean SIMD (baseline win)
- `exp_only` : Composite([a], exp(a))               — baseline transcendental
- `exp_add`  : Composite([a,b], exp(a)+b)           — RULE 1 poisoning test
- `mixed_dt` : float32/float64 mix                  — RULE 2 width narrowing
- `sum_axis` : CAReduce sum over one axis           — RULE 3 reduction
- `gather`   : AdvancedSubtensor1 read              — RULE 4 gather
- `scatter`  : x[idx].inc(y)                         — RULE 4 scatter

## Environment (this run)

- LLVM **20.1.8**, llvmlite 0.46, numba 0.64 (desktop). `USING_SVML=False`, no
  `__svml_*`/libmvec/SLEEF symbols registered.
- `config.numba__fastmath = True` by default → flags `{arcp, contract, afn, reassoc,
  nsz}` were ACTIVE in every case below. `afn`+`reassoc` present.
- **CAUTION**: the numba issue #10060 laptop ran **LLVM 15**. Several findings below
  (esp. "transcendental scalarizes but doesn't poison neighbors") are LLVM-version
  dependent and MUST be re-checked on the laptop / numba's bundled LLVM before acting.

## Methodology that works (for the next agent)

- Build a fused op, get the **optimized** fgraph, re-funcify and njit it standalone:
  ```python
  fn = function(inputs, output, mode=get_mode("NUMBA"), trust_input=True); fn(*args)
  f2, _ = numba_funcify_ensure_cache(fn.maker.fgraph)
  jf = numba_njit(f2.py_func, final_function=True, cache=False); jf(*args)
  llvm = jf.inspect_llvm(list(jf.overloads)[0]); asm = jf.inspect_asm(...)
  ```
  `cache=False` is REQUIRED — cached code returns "Inspection disabled" garbage.
  Only the **top-level final function** (`final_function=True`) is callable/inspectable;
  inner intrinsic-generated functions are not standalone.
- For un-fused primitives use `optimizer=None` + hand-built `Composite`/`Elemwise`.
- `vector.body` counts are **module-global** (include numba runtime helpers) — noisy,
  do not trust as proof the *compute* loop vectorized. Trust **ASM packed ops**
  (`vfmadd`/`vmulpd`/`vaddpd` over `%ymm`) and direct inner-loop inspection.
  `vmovsd ...(%rXX,8)` with an index reg = scalar (per-element) load = NOT vectorized.
- Harnesses: `scripts_loopvec/probe.py <case>` (un-fused primitives),
  `scripts_loopvec/probe_fused.py <case>` (real FusedElemwise via the rewrite).

## Findings

| case | what | verdict |
|------|------|---------|
| `arith`    | Composite `a*b+c`            | **Full SIMD** — `vfmadd %ymm` ×6. Pure-arith fusion is a clean win. |
| `exp_only` | Composite `exp(a)`          | Loop widens to `<4 x double>`, emits `@llvm.exp.v4f64`, but backend **scalarizes** it → 4× `callq $exp`. No vector exp lib. |
| `exp_add`  | Composite `exp(a)+b`        | **Add stays packed** (`vaddpd %ymm0`) right next to 4× scalar `callq $exp`. → **Rule-1 "poisoning" REFUTED on LLVM 20**: the lone unmapped call is scalarized, neighbors keep SIMD. |
| `mixed_dt` | f32→f64 cast + add          | Vectorizes (`vaddpd` ×5). Mixed dtype did not block, lane width handled. |
| `sum_total`| total reduction             | **SIMD reduction** — `vaddpd` ×10 (partial-sum vectors). `reassoc` did its job. |
| `sum_axis` | reduce over axis=1          | **SIMD** — `vaddpd` ×23. Axis reduction vectorizes well. |
| `gather` (unfused) | `x[idx]*2`          | gather materialized as separate op → the `*2` runs over a contiguous temp and vectorizes (`vmulpd %ymm`). Not a fused test. |
| `scatter` (unfused) | `x[idx].inc(y)`    | **Fully SCALAR** (no `vector.body`, 0 packed). Serial read-modify-write. |
| `fread`    | FusedElemwise `x[idx]*2+y`  | Compute partly SIMD (`vfmadd` ×2) but the indexed input is loaded **scalar** (`vmovsd (%rbp,%r10,8)`, no hw gather) then vector-stored. Memory side scalar, arithmetic side vector. |
| `fread_exp`| FusedElemwise `exp(x[idx])+y` | Same as exp_add: add packed (`vaddpd`), exp scalarized (6 scalar refs), gather scalar. |
| `fwrite`   | FusedElemwise `x[idx].inc(y*2)` | `y*2` vectorizes into a stack temp, but the **scatter store is serial scalar** (`vmovsd %xmm1,(%rdi,%rsi,8)`). Inherent RMW dependency. |
| `freduce`  | FusedElemwise `sum(x[idx]+y, axis=1)` | **Heavily SIMD** — `vaddpd` ×15. Read+add+reduce fuses and vectorizes. |

### Interpretation vs the "eager fusion throws away perf" worry

- **Pure arithmetic and reductions vectorize fine even when fused** (incl. the new
  axis-reduction and reduce-of-indexed-read fusion). Eager fusion is NOT losing SIMD here.
- **Unmapped transcendentals** (`exp`/`log`) are the real loss, but — on LLVM 20 —
  they're scalarized *in place* and do **not** de-vectorize the arithmetic fused around
  them. So fusing them in is roughly perf-neutral; the fix is a vector math lib
  (SVML/SLEEF/libmvec), not de-fusing. (Re-verify on LLVM 15 — may poison there.)
- **Scatter (`inc`/`set` on advanced index) is an inherent scalar cliff** — serial RMW,
  cannot vectorize regardless of fusion. Fusing the cheap compute in just rides along.
- **Gather (indexed read)** loads element-by-element (scalar `vmovsd`, no hw gather) but
  the surrounding compute still vectorizes. Fusion vs materialize-then-elemwise both pay
  the scalar-load cost; fusion saves the extra pass. Not a clear loss.

**Bottom line so far:** the cases where fused kernels stay scalar are explained by the
*nature of the op* (unmapped transcendental, scatter RMW), not by fusion eagerness.
No evidence yet that eager fusion is broadly destroying vectorization on LLVM 20.

## Experiment 2: can we reach a vector math lib through llvmlite? (the "exp" fix)

Script: `scripts_loopvec/vfabi_experiment.py` (+ inline probes). Host CPU `znver1`
(AVX2, no AVX512 → 4-wide). glibc **libmvec is present** at `/lib64/libmvec.so.1`
with `_ZGVdN4v_exp` (AVX2) and `_ZGVeN8v_exp` (AVX512).

**Negative result — the declarative "give LLVM the contract" path is a dead end here:**

- A scalar `exp` loop needs `@exp` marked `memory(none) willreturn` before LLVM will
  vectorize it (opaque decl with unknown memory effects → vectorizer refuses). With
  purity added, LLVM widens the loop and emits **`@llvm.exp.v4f64`** (the generic
  vector intrinsic) — in BOTH the attribute and no-attribute cases.
- Lowering `@llvm.exp.v4f64` → a libmvec call is a *separate* `replace-with-veclib`
  pass driven by the **vector library in TargetLibraryInfo** (`-vector-library=LIBMVEC`).
  llvmlite 0.46 exposes **no** such knob: `PipelineTuningOptions` is on/off booleans
  only, and `ModulePassManager` has no `replace-with-veclib` / `inject-tli-mappings`
  pass. So the intrinsic just gets scalarized at isel.
- The `vector-function-abi-variant` attribute (the bring-your-own-mapping form) was
  tested in 3 forms × placements (call-site redirect, decl redirect, non-redirected
  default name) on an **opaque** `@myexp` (can't become an intrinsic): **all inert** —
  vector.body=0, no substitution. The attribute is not honored by the loop vectorizer
  through llvmlite's exposed pipeline (likely needs `inject-tli-mappings` to run first,
  which isn't exposed).

**Conclusion:** through llvmlite as exposed, you CANNOT get the autovectorizer to
substitute a vector math routine. The only wired vector-library is SVML, and only via
numba's SVML-*patched* LLVM build (`USING_SVML`, build-time, not an API).

**Positive result — emit the vector call DIRECTLY (own-the-kernel) works end-to-end:**

```python
libmvec = ctypes.CDLL("libmvec.so.1")
llvm.add_symbol("_ZGVdN4v_exp", cast(libmvec._ZGVdN4v_exp, c_void_p).value)
# IR: %e = call <4 x double> @_ZGVdN4v_exp(<4 x double> %x)  -> JIT -> execute
```
Verified: result matches `np.exp` to **max abs err 4.4e-16 (<1 ULP)**. So registering a
libmvec/SLEEF symbol and emitting a direct width-N vector call in `vectorize_codegen`
(with 4/8-wide chunking + scalar tail) is THE viable route, and gives numpy-grade
accuracy. This is mechanism (1)/(2) from the design discussion — now empirically the
only path that works on a stock (non-SVML) llvmlite.

### What this means for the codegen design

Today `vectorize_codegen` emits a **scalar** body and leans on the LoopVectorizer. That
gets arithmetic + reductions vectorized for free (Experiment 1) but leaves every
transcendental scalarized, because the intrinsic→veclib lowering is unreachable. To fix
exp/log/etc. you must move (at least for transcendentals) toward **emitting the vector
call yourself**: detect the transcendental in the fused scalar op, and in the loop body
emit a width-N libmvec/SLEEF call over a vector register + a scalar remainder. That is a
bigger change than the noalias work (PyTensor starts owning the vectorization for those
ops) but it is the only thing that closes the numpy gap on stock toolchains.

## Experiment 3: reproduce SVML's effect as a DIY replace-with-veclib (WORKS)

Script: `scripts_loopvec/reproduce_svml.py`. SVML's old llvmlite patch lowered vector
math *intrinsics* to vector-lib calls (`@llvm.exp.v4f64` -> `__svml_exp4`). That hook is
gone/unexposed (Experiment 2). We reproduce the *effect* ourselves:

1. Let the LoopVectorizer widen a scalar `exp` loop — it already emits `@llvm.exp.v4f64`
   for free (needs `@exp` marked `memory(none) willreturn`, which numba/PyTensor's pure
   scalar ops satisfy).
2. Post-process the optimized module: regex-rewrite `@llvm.<fn>.v<W>f64` ->
   glibc libmvec `_ZGV<isa>N<W>v_<fn>` (width->ISA: 2=b/SSE, 4=d/AVX2, 8=e/AVX512;
   covers exp/log/sin/cos/pow/exp2/log2/log10/expm1).
3. Register libmvec symbols (`add_symbol`), JIT, run over a 1023-elem array
   (vector body + scalar tail).

Result: **max abs err vs np.exp = 3.6e-15, allclose** — correct incl. the scalar tail,
and it uses a real 4-wide vector call. So SVML-style behavior is fully reproducible on a
stock (non-SVML) llvmlite as an **IR rewrite PyTensor runs itself** — LLVM still does ALL
the fusion/widening, we only swap the math intrinsics. Much smaller than owning the loop.

### Integration hook (found)

numba `CodeLibrary._optimize_final_module` (site-packages/numba/core/codegen.py:691)
runs full optimization (incl. loop vectorization) on `self._final_module`. Immediately
after `mpm_full.run(...)` the module holds the `@llvm.<fn>.vNf64` intrinsics, before
object emission. PyTensor can monkeypatch/subclass to: `str(final_module)` -> rewrite ->
`parse_assembly` -> assign back; register libmvec symbols once at import. Same spirit as
the vendored `_llvmlite_self_ref` shim. Costs: numba-internal patch (version-fragile) +
one text round-trip reparse per module. Accuracy: libmvec default is ~4 ULP (vs numpy's
<1 ULP and SLEEF u10's <1 ULP) — pick the lib per the accuracy policy.

## Experiment 4: feasibility validation — the patch, in the real compile path (WORKS)

Scripts: `scripts_loopvec/veclib_patch.py` (the monkeypatch), `validate_patch.py`,
`bench_patch.py`. `install()` registers libmvec symbols and patches
`CPUCodeLibrary._optimize_final_module` to run the intrinsic->libmvec rewrite after
numba's optimization. Fail-safe: any rewrite error warns and keeps numba's module.

- **Codegen**: a `Composite([exp(a)+b])` Elemwise njit'd WITH the patch now contains a
  real `_ZGVdN4v_exp` vector call (absent in baseline); the `+b` add stays packed.
  Results `allclose` vs numpy. (Gotcha fixed: the regex also rewrites the existing
  `declare @llvm.exp.v4f64` line, so only append a decl if absent *post*-substitution.)
- **Performance** (znver1, AVX2, cache-resident — the compute-bound regime of #10060):

  | n | base pytensor | patched | numpy | patched vs np |
  |---|---|---|---|---|
  | 2000  | 11.5 us | **6.4 us**  | 11.5 us | **1.8x faster** |
  | 10000 | 52.3 us | **19.3 us** | 54.0 us | **2.8x faster** |

  Patched is ~3x faster than base pytensor and ~2-3x faster than numpy. (Base already
  matches numpy on THIS desktop — the 6x #10060 gap is laptop-only, as expected.) At
  n=1e6 the op is memory-bound (24MB traffic) and all three converge ~equal — SIMD exp
  only helps when compute-bound / cache-resident.

**Feasibility: confirmed.** The DIY replace-with-veclib restores SVML-style vectorized
transcendentals end-to-end through the real PyTensor->numba path, correct and fast, with
zero changes to `vectorize_codegen` (LLVM still does all fusion/widening). libmvec is
~4 ULP (faster); SLEEF u10 / numpy are <1 ULP — accuracy policy is the remaining choice.

## Experiment 5: hunting "fusing too much" (fused vs unfused wall-clock)

Script: `scripts_loopvec/fusion_tradeoff.py` (`--patch` to also vectorize transcendentals).
Compiles each graph with `NUMBA_MODE` vs `NUMBA_MODE.excluding("fuse_indexed_into_elemwise")`,
verifies equal results, times both at cache-resident sizes (N=8192 source, W=65536 work).
`ratio = fused/unfused`; >1.08 = fusion LOST. Hypothesis: with vectorized transcendentals
(patch), fusing a vectorizable `exp` chain into a SERIAL scatter/gather loop should lose.

Results (znver1; `*_heavy` use exp-only veclib-mappable compute):

| case | base ratio | patched ratio | verdict |
|------|-----------|---------------|---------|
| gather_cheap  | 0.48 | 0.68 | fusion **wins** (saves an array pass) |
| gather_heavy  | 1.02 | 1.03 | ~tie |
| scatter_cheap | 0.76 | 0.79 | fusion **wins** |
| scatter_heavy | 0.95 | 0.95 | ~tie |
| reduce_gather | 1.04 | 1.02 | ~tie |

**No "fusing too much" found in wall-clock on this desktop.** Indexed fusion is a win for
cheap compute and a tie for heavy compute. The patch barely moves the heavy cases — NOT
because the compute fails to vectorize, but because the gather/scatter memory cost
dominates. Verified directly: the *unfused* `scatter_heavy` value-Composite DOES vectorize
(`_ZGVdN4v_exp` + 4 packed-FP ops), yet total time is unchanged — the serial RMW scatter
(O(W) random accesses, present in BOTH configs) swamps the compute. Fusion also saves
materializing the value array, which offsets the scalar-exp penalty it incurs. Net wash.

**Why the theoretical risk doesn't bite here:** "fuse too much" requires fusing heavy
vectorizable compute into a serial op that is *cheap relative to that compute*. For
scatter/gather the serial memory cost scales with the same W as the compute, so it's never
cheap relative to it. The one shape that could still bite — fusing heavy compute into a
much smaller serial sink — isn't produced by the current indexed-fusion rewrites (and
reductions vectorize anyway, Exp 1). Shared-subexpression recomputation from fusion was
previously checked (see [[project_fuse_reduction_catalogue_bench]] "output-dup refuted").

Caveat: wall-clock at cache-resident sizes; an LLVM-IR-level "is the fused loop scalar that
shouldn't be" audit over a wider op catalogue could still find a latent case. Not a
guarantee, but no evidence the current eager indexed fusion hurts.

## Experiment 6: objmode-fallback ops (scipy.special etc.) fused into add/mul

Script: `scripts_loopvec/objmode_poison.py`. Some scalar ops have no numba impl and fall
back to **objmode** (a per-element Python callback) via `generate_fallback_impl`. Most
special funcs actually have nopython impls (erf/erfc/erfinv/gammaln/gamma/psi/sigmoid/
softplus/log1mexp = nopython); `tri_gamma` is a confirmed objmode one. Tested on the SAME
known-vectorizable `a*b+c`:

ASM (does add/mul still vectorize when fused?):

| fused Composite | packed-FP (add/mul) | objmode markers | add/mul SIMD |
|---|---|---|---|
| `a*b+c`              | 6 | 37 | yes (control) |
| `a*b+c + exp(d)`     | 3 | 38 | yes (exp scalarized, doesn't poison) |
| `a*b+c + tri_gamma(d)` | 1 | 52 | largely lost |

Precise packed(`pd`)/scalar(`sd`) asm split (8192 elems) confirms libm exp does NOT poison:
`a*b+c` -> packed_pd=5, scalar_sd=1 (full SIMD); `a*b+c+exp(d)` -> packed_pd=2, scalar_sd=2
(add/mul STILL packed; exp widened to `@llvm.exp.vNf64` then scalarized; the 5->2 packed
drop is reduced *unrolling*, not lost vectorization). objmode case: arithmetic SIMD gone.

Timing fused vs split (n=50000):

| fused with | special cost | add/mul cost | fused vs split | ratio |
|---|---|---|---|---|
| `exp` (libm)        | 260 us       | 19 us | 298 vs 278 us | 1.07 (~tie) |
| `tri_gamma` (objmode) | **1.08 s** | 19 us | ratio | **1.00** |

**Findings:**
- objmode is catastrophic in absolute terms: ~21 us/element (1.08 s for 50k), ~57,000x
  the vectorized add/mul it's fused with. And it's per-element whether fused OR standalone
  (the standalone `tri_gamma` Elemwise is also ~1.08 s — PyTensor's objmode fallback loops
  per element; it does NOT batch into one scipy ufunc call).
- Fusing an objmode op into add/mul DOES poison the add/mul SIMD (packed-FP 6->1), but the
  wall-clock impact is **moot** — the objmode cost dwarfs the lost ~19 us arithmetic by 5
  orders of magnitude. Same masking pattern as scatter (Exp 5), just far more extreme.
- So again: **no fusion-policy harm.** The catastrophe is *having an objmode op at all*;
  the fix is giving those ops nopython impls (or batching the standalone objmode Elemwise
  into a single vectorized scipy ufunc call — a separate, big win orthogonal to fusion),
  NOT changing what we fuse.
- Contrast confirms the spectrum on a KNOWN-vectorizable loop: pure add/mul (full SIMD) ->
  + libm exp (add/mul keep SIMD, exp scalarized, ~tie) -> + objmode (add/mul SIMD lost but
  irrelevant vs objmode cost). Only the libm-exp tier is improved by the veclib patch.

## Experiment 7: does fusing into a sum(axis) poison the REDUCTION loop?

Script: `scripts_loopvec/reduce_poison.py`. A reduction vectorizes via partial-sum vectors
+ horizontal reduce (needs `reassoc`, which PyTensor sets) — more fragile than plain
elemwise. Tested fusing gather/exp/objmode INTO `sum(.., axis=1)` over a (256,256) matrix.

Reduction SIMD (partial-sum `vaddpd`) under fusion:

| fused into sum | FusedElemwise | vaddpd | reduction SIMD |
|---|---|---|---|
| nothing (`sum_plain`, unfused) | no  | 23 | yes (baseline) |
| `exp`                          | yes | 10 (+scalarized exp) | **yes — not poisoned** |
| `gather` (`x[I]`)              | yes | 15 | **yes** |
| `gather + exp`                 | yes | 15 (+scalarized exp) | **yes** |
| `objmode` (`tri_gamma`)        | yes | 0 (vbody=0, all scalar) | **NO — fully poisoned** |

Fused vs unfused (excluding `fuse_indexed_into_elemwise`) wall-clock:

| case | fused | unfused | ratio |
|---|---|---|---|
| `sum(exp(x), axis)`            | 364 us | 354 us | 1.03 (~tie, exp-dominated) |
| `sum(x[I]+1, axis)`            | **33 us** | 68 us | **0.48 (fusion wins)** |
| `sum(exp(x[I])+1, axis)`       | 435 us | 518 us | **0.84 (fusion wins)** |

**Findings (gather/scatter/sum fusion poisoning summary):**
- **The reduction loop itself is NOT poisoned by gather or libm exp** — partial-sum
  `vaddpd` survives fusion (lower count = reduced unrolling, not lost SIMD). And fusion
  WINS for gather (0.48x) because it skips materializing the `x[I]` temp before reducing.
- **gather (indexed read)**: never poisons elemwise OR reduction loops. Index loads are
  scalar (no hw gather) but compute/reduction still vectorize. Fusion win-or-tie (Exp 5/7).
- **scatter (indexed write)**: the scatter STORE is inherently serial RMW (can't vectorize,
  duplicate-index hazard) — but it doesn't poison surrounding compute beyond being
  memory-bound anyway. Fusion win-or-tie (Exp 5).
- **objmode is the ONLY true poison** of the reduction (and of elemwise, Exp 6) — kills all
  SIMD — but its ~21us/element Python cost dominates so fusion stays neutral; fix is
  nopython impls, not fusion policy.

So across elemwise AND reductions, with gather/scatter/sum: **eager fusion never poisons a
loop that would otherwise vectorize, except via objmode ops (which are catastrophic
fused or not).** Net: fusion is win-or-tie everywhere measured on LLVM 20.

## Experiment 8: proper fused-vs-unfused (exp) + scatter poison ASM

Script: `scripts_loopvec/fuse_win_and_scatter.py` (patch installed so exp can vectorize).

Part 1 — real graph fused vs `excluding("elemwise_fusion")`, n=100000:
- `a*b+c+d*e`      : fused 147us vs unfused 210us -> **0.70x, fusion wins ~30%**
- `a*b+c+exp(d)+e` : fused 232us vs unfused 329us -> **0.71x, fusion wins ~30%**
=> Fusion wins even when the fused loop is LESS vectorized — the saved intermediate
materialization / single memory pass outweighs the reduced unrolling. Corrects Exp 6,
whose "split" baseline (two independent kernels) understated the true unfused cost.

Part 2 — fused `x[idx].inc(exp(y)*a + y)` ASM:
- FusedElemwise present: True
- value-compute: `_ZGVdN4v_exp=0`, `packed_pd=0` -> **SCALAR** (vs unfused value-Composite
  which vectorizes: `_ZGVdN4v_exp=1`, packed=4, per the Exp 5 IR spot-check)
- scatter store: 2 scalar indexed `vmovsd` stores (serial RMW)
=> **Scatter DOES poison**: the serial RMW store (duplicate-index hazard) forces the entire
fused loop scalar, dragging the otherwise-vectorizable value-compute down with it. This is
the one real vectorization-loss from fusion (gather does NOT do this). Wall-clock stays
tie-or-win (Exp 5) only because fusion avoids the intermediate and scatter dominates; a
graph with heavy vectorizable value-compute + a cheap scatter is the latent case where
fusing into a scatter could actually lose. Worth a targeted check / fusion guard.

## Experiment 9: the MIDDLE tier — opaque cython_special C calls (psi)

Script: `scripts_loopvec/cython_poison.py`. PyTensor's numba dispatch (scalar.py) resolves
any `scipy.special.*` scalar op not explicitly registered to a `scipy.special.cython_special`
C function via pointer (`wrap_cython_function` + `get_cython_function_address`). `psi`
(digamma) takes this path: nopython, but an OPAQUE C call LLVM can't widen.

Three tiers on the SAME `a*b+c` (4096 elems):

| fused with | add/mul packed_pd | vector.body | poisons? | ~per-call |
|---|---|---|---|---|
| control `a*b+c`         | 5 | yes | -          | - |
| `exp` (libm)            | 2 | yes | NO (widened+scalarized) | 2.6 ns |
| `psi` (cython_special)  | 0 | **no** | **YES (whole loop scalar)** | 18 ns |
| `tri_gamma` (objmode)   | 0 | no  | YES + catastrophic | 21000 ns |

Fused vs unfused (real graph, `excluding(elemwise_fusion)`, n=100000):
- `a*b+c+exp(d)` : fused 593 vs unfused 640 us -> 0.93 (~tie/win)
- `a*b+c+psi(d)` : fused 1825 vs unfused 1818 us -> 1.00 (~tie)

**Findings:**
- `psi` is the genuine rule-1 poison: opaque C call, no LLVM intrinsic -> the LoopVectorizer
  bails the ENTIRE loop (no vector.body), so the fused add/mul lose SIMD. This is the case
  libm `exp` is NOT (LLVM recognizes `exp` and widens it).
- But it's ~1000x cheaper than objmode (18ns vs 21us/call), so absolute cost is moderate,
  and fused-vs-unfused is a TIE — the per-element cython call dominates and fusion's saved
  intermediate offsets the lost add/mul vectorization. Same masking pattern, milder op.
- So the poison hierarchy is: libm (no poison) < cython_special (poisons SIMD, ~18ns) <<
  objmode (poisons SIMD, ~21us). Fusion is tie-or-win for ALL of them in wall-clock.
- Latent fuse-too-much for cython/psi: if such an op is applied to a BROADCAST (length-1)
  input but fused into a LARGE arithmetic loop, fusion would both poison that big loop AND
  recompute the opaque call N times. Not measured here (all inputs same length); worth a
  targeted check, alongside the scatter guard (Exp 8).

## Experiment 10: scatter no-duplicates promise + XLA/HLO comparison

Scripts: `scripts_loopvec/scatter_nodup.py`; jax HLO dump inline.

**XLA does NOT fuse scatter (confirmed via HLO).** For `x.at[idx].add(exp(y[idx])*2+1)`,
optimized XLA CPU HLO produces:
- `%fused_computation`: gather (`y[idx]`) + `exp` + arithmetic **fused together** -> value array
- `%wrapped_scatter_computation`: the scatter-add kept **SEPARATE**, consuming that value

So XLA fuses the gather (a read) into the elemwise but keeps the scatter (a write)
standalone. That asymmetry matches our poison findings exactly: gather fusion is safe
(Exp 7), scatter fusion poisons (Exp 8). XLA's policy keeps the value-compute vectorizable;
PyTensor fuses into the scatter to save the intermediate (CPU-numba win, tie-or-win
wall-clock) at the cost of scalarizing the value-compute. Different cost models: XLA
(GPU/TPU) optimizes for vectorizable/tileable standalone scatter; PyTensor (CPU numba)
optimizes for avoiding the materialized intermediate.

**But PyTensor can have BOTH — promise no-duplicates.** PyTensor already has
`ignore_duplicates` on `AdvancedIncSubtensor1` (commit 9842a1b7b). With unique indices an
`inc` scatter has no cross-iteration dependency, so the value-compute can vectorize. Told
to LLVM via `llvm.loop.parallel_accesses` + `llvm.access.group` metadata on the loop's
memory ops:

| inc scatter `out[idx[i]] += exp(in[i])*2+1` | vector.body | value-compute |
|---|---|---|
| WITHOUT promise (current Exp 8 behavior) | 0 | **scalar (poisoned)** |
| WITH no-dup promise (parallel_accesses)  | 6 | **VECTORIZED** |

(Pure `set` store-only scatter vectorizes either way — scalarized in-order stores are safe
with duplicates; only the RMW `inc` needs the promise.) The host CPU (znver1) has no AVX512
scatter so the indexed stores stay scalar, but the exp+arithmetic value-compute vectorizes.

=> **Actionable**: when `ignore_duplicates=True` (or indices are statically unique/constant
— "most indices are constant" per the user), the numba scatter codegen should emit
`llvm.loop.parallel_accesses` metadata. That recovers the value-compute SIMD that fusing
into a scatter currently loses (Exp 8) WHILE keeping the intermediate-saving — strictly
better than XLA's keep-scatter-separate for the cases where uniqueness is known.

### Correction: broadcast inputs are NOT a fuse-too-much risk

Per the user: PyTensor's fusion never fuses **broadcasted** operations — only already-
computed (full-iteration-domain) values. So the Exp 9 latent concern (a cython/objmode op
on a length-1/broadcast input getting fused into a large loop, poisoning it AND recomputing
N times) does NOT occur: such an op is computed once at its own (small) size, and only its
already-computed result is broadcast/read in the big loop. Scratch that risk. The single
remaining genuine fusion-vectorization-loss case is fusing the value-compute into a
duplicate-possible `inc` scatter (Exp 8) — addressable via the no-dup promise above.

## Experiment 11: whole-array objmode vs per-element — splitting fusion for objmode ops

Script: `scripts_loopvec/objmode_wholearray.py`. `tri_gamma == polygamma(1, .)` (verified).
Currently BOTH fused and standalone Elemwise(tri_gamma) do **per-element** objmode (a Python
callback per element). Compared against a SINGLE whole-array objmode call (op's vectorized
scipy ufunc over the entire array). n=50000:

| | time |
|---|---|
| raw scipy `polygamma(1,.)` ufunc (inherent, unavoidable) | 12,327 us |
| single whole-array objmode wrapper | 12,302 us (== raw; one boxing) |
| vectorized `a*b+c+tg` (tg precomputed) | 24 us |
| **(A) FUSED `a*b+c+tri_gamma(d)`, per-element objmode** | **1,060,846 us (~1.06 s)** |
| **(B) SPLIT: 1 whole-array objmode tg + vectorized elemwise** | **12,326 us (~12 ms)** |

=> **SPLIT is 86x faster than FUSED.** The ~1.05s difference is pure per-element objmode
overhead (~21us/element x 50k = entering the Python boundary 50,000 times instead of once).
The inherent scipy cost (~12ms) is the floor either way.

**Does this justify splitting fusion? YES — for objmode ops specifically.**
- Fusion STRUCTURALLY forces per-element objmode: the objmode scalar op is embedded in the
  Composite's per-element inner loop, so it can never become a single whole-array call.
- Two improvements, both needed and both pointing the same way:
  1. Make the objmode Elemwise fallback do ONE whole-array objmode call (op's vectorized
     perform) instead of per-element — an 86x win for ANY graph with a non-numba special
     func, fused or not. (Today even the standalone Elemwise is per-element — Exp 6.)
  2. SPLIT objmode scalar ops OUT of Composites so they can take that whole-array path AND
     let the surrounding arithmetic vectorize. This is the one clear case where breaking
     fusion is a large win (86x), unlike libm/cython where fusion is tie-or-win.
- Scope note: this is specific to OBJMODE ops. cython_special ops (psi) are nopython
  per-element C calls (~18ns, no Python boundary), so they have NO per-element catastrophe;
  splitting them buys vectorization of neighbors only (tie in wall-clock, Exp 9), not 86x.
  So the fusion-split rule should key on "objmode fallback", not "special function".

## Experiment 12: cython (psi) fusion is NOT always a wash — depends on surrounding work

Script: `scripts_loopvec/cython_loops.py` (veclib patch ON so exp vectorizes). Exp 9's
"wash" used only the LIGHT loop. Varying the work around psi (n=16384, cache-resident):

| loop shape | fused | unfused | ratio | verdict |
|---|---|---|---|---|
| `a*b+c+psi(d)` (light)            | 293 | 284 | 1.03 | wash (psi dominates) |
| `fma^8 + psi` (heavy cheap arith) | 300 | 335 | 0.90 | fused wins (1 pass vs many) |
| **`4*exp + psi` (heavy vectorizable)** | 675 | 405 | **1.67** | **FUSED LOSES** |
| `4*exp` (no psi, control)         | 135 | 132 | 1.02 | wash |

**Findings:**
- Cython fusion is a wash ONLY when surrounding work is light or cheap. With heavy
  VECTORIZABLE work (4 veclib exps), fusing psi in **poisons the whole loop -> all 4 exps
  go scalar -> fused loses 1.67x**. Splitting psi out lets the exps vectorize (unfused, in
  separate passes) and wins.
- The no-psi control (4*exp) is a wash -> the loss is psi's POISONING of vectorizable work,
  not exp itself. And `fma^8+psi` fused WINS -> for cheap scalar arithmetic, one poisoned
  pass still beats many vectorized passes; only *expensive vectorizable* ops (transcendentals)
  make fusion lose.
- **The loss is contingent on the veclib patch.** Without it exp scalarizes in BOTH fused
  and unfused -> nothing for psi to poison -> wash. So shipping vectorized transcendentals
  (project_veclib_exp) CREATES this fusion-policy concern: once exp/log vectorize, co-fusing
  them with a cython/objmode poison op becomes costly. Fusion economics change with veclib.
- Refines the split rule: split a poison op (objmode OR cython) out of a Composite when it
  is co-fused with expensive vectorizable ops (transcendentals). objmode always justifies
  splitting (86x, Exp 11); cython only when heavy veclib-mappable work rides along (1.67x).

**Side bug found:** `exp(a)+exp(b)+exp(c)+exp(d)+psi(e)` compiled UNFUSED
(`excluding("elemwise_fusion")`) **segfaults** on numba 0.64 / LLVM 20 (core dump); the
FUSED form compiles fine, and the veclib patch also avoids the crash. Fusion was masking a
latent numba codegen bug in the multi-exp + cython-call path. Worth a separate report.

## Experiment 13: switch / domain-guard interaction with veclib (LLVM 20)

Script: `scripts_loopvec/switch_guard.py`. PyTensor guards transcendental domains; does the
guard keep the loop vectorizable (so the `@llvm.<fn>.vNxx` intrinsic is emitted and the
veclib rewrite fires), and does it help/hurt on out-of-domain data? Three guard styles on
`log`/`exp`, n=16384 cache-resident, in-domain (all in (0.5,1.5)) vs edge (linspace(-1,1),
~half ≤0):

IR (veclib OFF, to see the intrinsic the rewrite targets):

| graph | vector.body | `@llvm.fn.vN` | vec `select` | verdict |
|---|---|---|---|---|
| `log(x)` (unguarded)              | yes | yes | 0 | vectorizes, rewrite fires |
| `where(x>0, log(x), -inf)` (SELECT) | yes | yes | 1 | **if-converts to vector select — stays vectorized, rewrite fires** |
| `log(clip(x, tiny, huge))` (CLIP)  | **no** | **no** | 0 | **clip ⇒ real `br i1` branch ⇒ NO vectorization, rewrite never fires** |
| `log(max(min(x,huge),tiny))` (MIN/MAX) | yes | yes | 3 | min/max if-convert to vector selects — vectorizes, rewrite fires |
| `where(x<88, exp(x), inf)` (SELECT) | yes | yes | 1 | same as log: if-converts, fires |

Wall-clock (veclib ON; machine is noisy run-to-run, structure is stable):

| graph | in-domain | edge(½≤0) |
|---|---|---|
| `log(x)` unguarded            | ~42-52 us | ~110-140 us |
| `where(x>0,log,-inf)` SELECT  | ~43 us | ~112 us |
| `log(clip(x,tiny,huge))` CLIP | ~110 us (scalar) | ~54 us (scalar) |
| `log(max(min(x,huge),tiny))` MIN/MAX | **~81 us** | **~81 us (FLAT — no cliff)** |

**Findings:**
- **`switch`/`where` guards if-convert to a vectorized `select` — they do NOT block
  vectorization, and the veclib rewrite fires right through them.** Select-guarded `log`/`exp`
  get the same ~2.5x veclib speedup as unguarded on in-domain data. So PyTensor's switch-based
  domain guards are SAFE for veclib. (The good half of the open question.)
- **BUT a select guard does NOT avoid libmvec's out-of-domain slow per-element fixup.** The
  transcendental is computed on the RAW vector (all lanes, incl. ≤0 → NaN); the select only
  PICKS afterward. So on edge data, select-guarded `log`+veclib (~112 us) ≈ unguarded (~110-140
  us), ~2.7x slower than in-domain — the guard buys correctness, not speed. The "guard steers
  inputs off the slow fixup → turns the loss into a win" hypothesis is **REFUTED for select-style
  guards**: only clamping the ARGUMENT (not selecting the result) can keep libmvec on the fast path.
- **`clip` is the BAD case: it lowers to a real `br i1` branch and blocks vectorization
  entirely** → no `@llvm.<fn>.vNxx`, so the veclib rewrite never fires; `log` stays scalar
  regardless of `numba__veclib`. Mechanism (confirmed in IR): numba lowers `Clip`'s lower-bound
  compare as a short-circuit branch guarding a **constant-folded `log(1e-300)`**. That also
  explains clip's odd timing — on edge data half the lanes take the branch and skip the `log`
  call (constant result), so scalar clip on edge (~54 us) is FASTER than on in-domain (~110 us)
  and even beats vectorized-but-fixup-laden select on edge. Data-specific, not a general win.
- **`log(maximum(minimum(x,huge),tiny))` is the best-of-both guard**: min/max if-convert to
  vector compare+select (vectorizes, rewrite fires) AND clamp the ARGUMENT in-domain, so libmvec
  stays on its fast path for every lane. Result: **FLAT ~81 us in-domain AND edge — the
  out-of-domain cliff is gone.** It costs ~2x vs bare veclib on clean in-domain data (~81 vs ~42
  us — the extra clamp compares/selects), so it's a HEDGE: pay a constant clamp overhead to
  remove the data-dependent libmvec cliff. Worth it only when inputs actually stray out of domain.

**Decision (should PyTensor prefer guards-as-selects to stay vectorizable?):**
- For veclib/vectorization: **prefer `switch`/`where` (select) and `maximum`/`minimum` over
  `clip`.** `clip` forfeits vectorization AND veclib entirely via its branch lowering; the
  others keep both. If clip-style argument clamping is wanted, emit it as `max(min(...))` (or
  fix numba's `Clip` lowering to branch-free `maxnum`/`minnum`) so it vectorizes.
- A select that only guards the RESULT (`where(x>0, log(x), …)`) does not save the libmvec
  edge cost; only an argument clamp does. So the real "turn the loss into a win" lever is the
  min/max ARGUMENT clamp, and it works (flat timing), at a constant overhead.
- Follow-up worth a separate look: numba lowering `Clip` as branch-free min/max selects would
  let the idiomatic `clip` guard vectorize too (today only the manual `max(min())` does).

## Experiment 14: mixed dtypes / float32 / integer (the f64-only gap)

Script: `scripts_loopvec/dtype_battery.py` (+ inline f32 scatter/fusion probes). Re-ran the
core codegen questions in f32, mixed f32+f64, and integer dtypes via hand-built Composites
(ASM ground truth). Markers: packed f64=`...pd`, packed f32=`...ps`, packed int=`vpadd*/
vpmul*`, scalar=`...sd/...ss`, conversions=`vcvt*`. n=4096, znver1/AVX2.

| case | vbody | packed | scalar | notes |
|---|---|---|---|---|
| f32 `a*b+c`              | yes | `ps`=5 (8-wide) | 0 | full SIMD, same as f64 |
| f32 `exp(a)+b` veclib OFF | yes | `ps` (add) | `ss`=1 (exp) | exp scalarized IN PLACE, add stays packed — **no poison, exactly like f64** |
| f32 `exp(a)+b` veclib ON  | yes | — | — | **`_ZGV..N8v_expf` 8-wide call fires — veclib works for f32** |
| f64 `exp(a)+b` veclib ON  | yes | — | — | `_ZGV..N4v_exp` (control) |
| mixed `(a32*b32)+c64`     | yes | `pd`=5 AND `ps`=5 | — | vectorizes WITH `vcvt`=6 conversions to reconcile `<8 x float>`/`<4 x double>` |
| mixed `exp(a32)->f64+b64` veclib | yes | `pd` | — | exp veclib'd, vectorizes + `vcvt`=2 |
| int64 `a*b+c`            | yes | `vpaddq/vpmullq`=15 | 0 | int add/mul vectorize richly |
| int32 `a*b+c`            | yes | `vpaddd/vpmulld`=10 | 0 | same |
| **int64 `a//b`**         | **no**  | 0 | 1× scalar `idiv` | **fully scalar — no packed int divide** |
| **int32 `a//b`**         | yes (struct) | — | 9× scalar `idiv` | loop widens but divide itself scalarized |
| int `a%b`                | ~ | marginal | scalar | same cliff as divide |
| int64->f64 `cast + b64`  | yes | `pd`=5 | — | vectorizes but **`vcvt`=21** (no AVX2 int64->f64 instr; needs AVX512 vcvtqq2pd) |

f32 fused-vs-unfused wall-clock (`a*b+c+d*e`, n=100000): f32 ratio **0.53** vs f64 **0.54** —
fusion win is dtype-independent (f32 ~4x faster absolute: half the bytes, double the lanes).
f32 inc-scatter poisons identically — the RMW serialization is a memory dependency,
structural and dtype-independent.

**Findings:**
- **float32 behaves exactly like float64 for the whole story**: pure arith vectorizes 8-wide,
  an unmapped `exp` scalarizes in place WITHOUT poisoning the packed add, and **the veclib
  rewrite fires for f32** (`_ZGV..N8v_expf`). Fusion win ratio identical (0.53 vs 0.54),
  scatter poison identical. Every Exp 1-12 verdict carries over to f32 unchanged.
- **Mixed f32+f64 fusion vectorizes but with conversion overhead, NOT a poison.** A
  width-narrowing cast emits both `...ps` and `...pd` packed ops + `vcvt` shuffles to reconcile
  lane widths; the loop stays vectorized at the wider element's width (4 doubles). "Mixed dtype
  narrows width" (RULE 2) = confirmed true, but it's overhead, not a scalar cliff — a cast does
  NOT act like a partial poison.
- **New integer-only scalar cliffs**: integer DIVIDE and MODULO do not vectorize — int64 fully
  scalar (vbody=False, scalar `idiv`), int32 loop widens but the divide is scalarized (9 `idiv`).
  x86 has no packed integer divide, and a runtime-variable divisor precludes magic-number
  vectorization. int64↔f64 casts vectorize but pay heavy `vcvt` (no AVX2 int64→f64 instruction).
  Integer add/mul are fine. veclib is irrelevant to ints (no transcendentals).
- **No fusion-policy implication from dtypes**: the only dtype-specific cliffs (int divide/mod,
  int64↔f64 cast) are inherent to the op/ISA, present fused or not — same conclusion as the
  f64 poison tiers. Nothing here changes what we should fuse. (NOT re-run: cython/objmode poison
  tiers in f32 — but those poisons are about the call's opacity, not element dtype, so expected
  identical; left as a minor open corner.)

### Follow-up to Exp 14: CONSTANT division — float wins, integer leaves money on the table

Script: `scripts_loopvec/const_div.py`. Exp 14 showed runtime-variable `a//b` scalarizes. Does a
COMPILE-TIME constant divisor help? Ground truth is WALL-CLOCK + hot-loop asm — NOT LLVM IR:
magic-number division is a backend/isel transform, so the optimized IR keeps `sdiv i64 %x, 7`
(literal 7 present) for BOTH the tensor-level `x//7` and a hand-`Composite(int_div(a, constant(7)))`;
the constant always reaches LLVM, so IR can't distinguish vectorized from not. n=16384:

| case | us | idiv | magic_mul | vmulpd | vectorized? |
|---|---|---|---|---|---|
| `int64 x+7` (vec control)        | 11.4 | 0 | 0 | 0 | YES |
| `float64 x/2.0` (true_div const) | 7.9  | 0 | 0 | 5 | **YES — reciprocal `vmulpd`** |
| `int64 x//2` (const, pow2)       | 85.4 | 5 | 0 | 0 | **no (scalar idiv)** |
| `int64 x//4` (const, pow2)       | 83.5 | 5 | 0 | 0 | no |
| `int64 x//7` (const)             | 83.5 | 5 | 0 | 0 | no |
| `int64 x//b` (variable, control) | 78.7 | 1 | 0 | 0 | no (baseline) |
| `int32 x//2` (const, pow2)       | 88.4 | 1 | 0 | 0 | no |
| `int32 x//7` (const)             | 84.9 | 1 | 0 | 0 | no |

**Findings (answering "do we leave money on the table?"):**
- **float `/ constant` is fine — fully vectorized.** `true_div(x, constant(2))` lowers to a packed
  reciprocal multiply (`vmulpd`, ~8us, == a vectorized add). No money left on the table; the user's
  `true_div(x_vector, pt.constant(2))` is optimal.
- **integer `// constant` is NOT vectorized — it runs at scalar-division speed (~85us, ~10x a
  vector op), the SAME as a runtime-variable divisor**, for int64 AND int32, and even for POWERS
  OF 2 (where it should be a pure `ashr`). The constant IS visible to LLVM; the blocker is that
  PyTensor's `//` is Python FLOOR division, lowered as truncating `sdiv` + remainder + sign-
  correction. That multi-op pattern (a) doesn't simplify `//2^k` to an arithmetic shift —
  `int64 x//2` still emits a real `idiv` — and (b) doesn't magic-number-vectorize even for int32
  (where AVX2 could). int64 additionally has no AVX2 64-bit vector high-multiply, so magic-number
  vectorization is impossible there regardless of the floor wrapper.
- **So there IS recoverable money for integer constant division** — but it's a PyTensor lowering
  opportunity, not an LLVM limitation: a scalar `sdiv i32 x, 7` alone WOULD magic-number-vectorize.
  Candidate rewrites for `int_div(x, const)`: (1) power-of-2 divisor → arithmetic shift `x >> k`
  (vectorizes, and for `>= 0` inputs trivially; floor `ashr` is correct for signed pow2 too);
  (2) statically-nonnegative `x` (indices/counts/shapes) → emit truncating divide so LLVM's
  magic-number pass fires (int32 vectorizes; int64 stays scalar by ISA). Until then, integer
  `//const` is a ~10x scalar cliff that looks free but isn't. (Not yet implemented — logged.)

## Productionization: is the veclib patch mergeable / safe / portable?

**CACHE-KEY REQUIREMENT (gotcha).** numba caches compiled objects on disk; the rewrite runs
at compile time, so a cached (unpatched) binary is returned unchanged and patched/unpatched
code collide in the cache. Any real integration MUST fold the veclib config (on/off, backend,
accuracy) into the numba cache key. For ad-hoc testing, compile with `cache=False` (see
`scripts_loopvec/test_exp.py`) or clear the numba cache.

**Hackiness (moderate).** Monkeypatches a numba PRIVATE method
(`CPUCodeLibrary._optimize_final_module`) -> version-fragile; text round-trips the module
(`str` -> regex -> `parse_assembly`) once per compile; regexes LLVM IR. Fails OPEN already
(any error -> keep numba's module). Precedent exists: the vendored `_llvmlite_self_ref`
shim already reaches into internals. Mergeable as an OPT-IN gated feature, not a default.

**Safe across CPUs? NO as written — real crash risk.** Confirmed libmvec has TWO 4-wide
exp variants: `_ZGVcN4v_exp` (AVX, no FMA) and `_ZGVdN4v_exp` (AVX2). The patch hardcodes
`d` (AVX2). On an AVX-but-not-AVX2 CPU (Sandy/Ivy Bridge) the vectorizer can emit `v4f64`
and we'd call AVX2/FMA code -> ILLEGAL INSTRUCTION. Fix: pick ISA from
`get_host_cpu_features()` (avx512f->e/8, avx2->d/4, avx-only->c/4, sse2->b/2), not width
alone. Also gate: Linux + glibc + x86_64 + libmvec present + `not USING_SVML` (else it
fights numba's SVML pass); mind numba cache-vs-CPU skew.

**Cross-OS extensibility — YES, core is portable; only symbol mapping is machine-specific.**
The LoopVectorizer emits `@llvm.<fn>.v<W>f64` AND `v<W>f32` (verified `@llvm.exp.v8f32`) on
every target. Design = a backend registry mirroring LLVM's own TLI veclib tables
(LIBMVEC-X86, SLEEFGNUABI, AMDLIBM, MASSV, ArmPL, Accelerate, SVML, Darwin_libsystem_m) —
we reimplement those in Python because llvmlite doesn't expose them.

Backend matrix:
| backend | OS | arch | install | ULP | naming |
|---|---|---|---|---|---|
| libmvec   | Linux+glibc only | x86-64 + aarch64 | ZERO | ~4 | `_ZGVdN4v_exp` / `_ZGVnN2v_exp` |
| SLEEF     | Linux/mac/Windows | x86 + ARM | dep (BSD, bundle) | u10<1 / u35 | `Sleef_expd4_u10avx2` |
| SVML      | Linux/Windows | x86 | numba USING_SVML | ~1-4 | `__svml_exp8` (defer to numba) |
| AMDLIBM   | any | x86 AMD | dep | ~1 | `amd_vrd4_exp` |
| Accelerate/libsystem_m | macOS | - | system | - | vForce is ARRAY-based (doesn't fit register substitution); `_simd_*` thin/version-dependent -> use SLEEF on mac |

**DESIGN DECISION (user): DETECT, DON'T BUNDLE.** PyTensor ships NO binaries. At
import/first-compile, probe for whatever vector-math lib the USER has installed and use it
if present; no-op (scalar, == today) otherwise. Consequences: zero packaging burden, free
on glibc-Linux (libmvec always there), opt-in-by-installing elsewhere, never worse than now.

Per-OS reality under detect-only:
- Linux glibc: libmvec auto-detected, works out of the box.
- musl/Alpine, macOS, Windows, ARM: works ONLY if the user installed a compatible lib
  (SLEEF via conda/brew/apt, AMDLIBM, ...) whose symbols resolve; else no-op. User's choice.
- macOS Accelerate vForce is array-based (wrong model) -> ignore; user installs SLEEF if wanted.

**Unifying trick:** SLEEF built `--enable-gnuabi` exposes the SAME `_ZGV*` symbols as
libmvec (why LLVM's SLEEFGNUABI veclib works). Canonicalize on `_ZGV<isa>N<W>v_<fn>` naming;
resolve from whichever lib the user has. ONE rewrite/mangling; only the resolved library
differs. (Also probe native `Sleef_*` names so a non-gnuabi SLEEF still works.)

Detection mechanism: for each candidate lib (`ctypes.util.find_library('mvec'|'sleef'|
'amdlibm'|...)` -> `CDLL`), and for the host's supported ISA only (from
`get_host_cpu_features()` — STILL required: a symbol exporting doesn't mean the CPU can run
that ISA), check which `(fn, width)` symbols resolve; register them via `llvm.add_symbol`
and build the rewrite table. Empty table -> rewrite no-ops. Priority order via config
(default: glibc libmvec; user can prefer SLEEF u10 for accuracy). Defer entirely to numba
if `USING_SVML`. Long-term cleaner: upstream `-vector-library` to numba/llvmlite (see proposal below).

## FEATURE PROPOSAL: expose `-vector-library` (TLI veclib) in llvmlite + numba

**The clean fix that would obsolete the veclib monkeypatch AND solve log1p/expm1.** Everything
the veclib patch does by hand (let LLVM widen `@llvm.<fn>.vN`, then text-rewrite to libmvec) is a
*reimplementation* of a mechanism LLVM already has: the **TargetLibraryInfo "vector library"**. Set
it (the moral equivalent of clang's `-fveclib=libmvec` / `opt -vector-library=LIBMVEC`) and LLVM:
(1) the **cost model** learns these scalar calls have vector forms → stops returning infinite cost
→ **agrees to widen them** (incl. `log1p`/`expm1`, which it refuses today — Exp 16/blocker-#2); and
(2) the `inject-tli-mappings` + `replace-with-veclib` passes emit the `_ZGV..` calls directly. No
IR text round-trip, no regex, no monkeypatch.

**Why we can't do it today (the gap):** the knob is `TargetLibraryInfoImpl::addVectorizableFunctionsFromVecLib(LIBMVEC, triple)`
(C++), driven by the LLVM enum `VectorLibrary::{LIBMVEC, SLEEFGNUABI, ArmPL, AMDLIBM, SVML, ...}`.
llvmlite exposes **none** of it: `PipelineTuningOptions` is on/off booleans, `PassBuilder` has no
vector-library setter, and the bring-your-own VFABI attribute (`"vector-function-abi-variant"`) is
**inert** through the exposed pipeline — re-verified on LLVM 20: attribute preserved, but
`vector.body=False`, zero vector calls (the `inject-tli-mappings` pass that consumes it isn't run).
The ONLY wired path is SVML, and only via numba's SVML-patched LLVM build (`USING_SVML`, build-time).

**The proposal (two upstream pieces):**
1. **llvmlite**: add a binding to set the TLI vector library on the optimization pipeline — either a
   `PipelineTuningOptions.vector_library = "LIBMVEC"|"SLEEFGNUABI"|...` field, or a
   `pass_builder.set_vector_library(...)` that calls `addVectorizableFunctionsFromVecLib` when
   building the TLI/TLII the PassBuilder uses. Small C++ binding; mirrors the existing SVML plumbing.
2. **numba**: when building its module pass pipeline, set the vector library if the host has a
   compatible lib (probe like the detect-only design above) and `not USING_SVML`. Generalizes the
   current SVML special-case to libmvec/SLEEF on stock builds.

**Consequences if it lands:**
- PyTensor's whole veclib feature collapses to "ask numba to enable it" — the
  `_optimize_final_module` monkeypatch, the regex rewrite, the `_LIBMVEC_FNS` table, and the
  cache-key/marker machinery can all be retired (LLVM owns it, with correct cost modeling),
  **for the functions LLVM's veclib table covers**.
- **CORRECTION (was over-optimistic): the knob does NOT vectorize `log1p`/`expm1` "for free".**
  Coverage is whatever LLVM's hardcoded `LIBMVEC_X86` table in `VecFuncs.def` lists for that LLVM
  version — which tracks only the ORIGINAL glibc-2.22 set (`sin cos pow exp log sincos`) and lags
  glibc's later additions. **Empirically confirmed** (clang-19 `-fveclib=libmvec`, the exact C++ TLI
  API this proposal exposes): `exp`/`log`/`sin`/`cos`/`pow` → `_ZGV..v_*` (vectorized), but
  `exp2`/`log2`/`log10`/`expm1`/`log1p`/`tanh` → **SCALAR even with the knob**, despite all being
  exported by `libmvec.so`. So TLI-veclib coverage = "what LLVM's table says," NOT "what the `.so`
  exports." This is the SAME wall the DIY autovectorize→rewrite path hits from the other side
  (LLVM won't emit `@llvm.log1p.vN` either) — x86 LLVM simply doesn't consider `log1p` vectorizable
  by default, by either route. So **option 2 alone does NOT fix softplus's `log1p`.**
- So for `log1p`/`expm1` you ADDITIONALLY need one of: (3a) extend LLVM's `VecFuncs.def` `LIBMVEC`
  table upstream to the modern glibc set (benefits clang/gcc too — the clean fix, but an LLVM patch);
  (3b) own the vectorization with a direct `_ZGVdN4v_log1p` call (the 3.7× prototype — the only route
  that doesn't depend on LLVM's table). See the standalone writeup `veclib_tli_proposal.md` (§5.2).
- Still needs: host CPU-feature gating (TLI/triple-based; a symbol exporting ≠ CPU can run that ISA),
  accuracy policy (libmvec ~4 ULP vs SLEEF u10 <1 ULP), and is LLVM-version dependent (the veclib
  tables/enum evolve). Defer to numba's SVML when `USING_SVML`.

**Effort/owner:** llvmlite C++ binding (small) + numba pipeline wiring (small-medium) + a llvmlite
release; then pytensor change is near-zero. It's an upstream contribution, not a pytensor-only change
— which is the catch (out of our hands / release cadence), but it is the *right* long-term home and
would benefit every numba user, not just PyTensor. Tracking: file an llvmlite feature request to
expose `addVectorizableFunctionsFromVecLib` + a numba issue to wire it. (Cross-ref Exp 2: the
declarative path being inert is exactly the gap this closes.)

## Experiment 15: does a WIDE fused body trigger O(n^2) alias checks? (rule 5) — NO

Script: `scripts_loopvec/alias_scaling.py`. LLVM's LoopVectorizer, when it can't prove
pointers don't overlap, inserts a `vector.memcheck` block of pairwise pointer-range
comparisons that grows ~O(k^2) in #buffers. Compiled a k-input elemwise sum (`a1+...+ak`)
for k = 2,4,8,16,32,64 and counted runtime bound checks (`icmp ult/ugt ptr`) and `vector.memcheck`
blocks, WITH the in-tree alias hints and WITHOUT (monkeypatched off: strip the `noalias` arg
attribute + `alias.scope`/`noalias` metadata). Two fresh processes to avoid compile caching.

| k | vbody | vector.memcheck | icmp bound checks | `!noalias` (WITH / WITHOUT) |
|---|---|---|---|---|
| 2  | yes | 0 | 0 | 39 / 24 |
| 4  | yes | 0 | 0 | 31 / 31 |
| 8  | yes | 0 | 0 | 28 / 28 |
| 16 | yes | 0 | 0 | 35 / 35 |
| 32 | yes | 0 | 0 | 67 / 67 |
| 64 | yes | 0 | 0 | 131 / 131 |

**Findings:**
- **No O(n^2) alias-check cost: a 2→64-input fused body emits ZERO runtime memchecks, flat,
  WITH OR WITHOUT PyTensor's scope markers.** The loop vectorizes (`vbody=yes`) at every width
  with no `vector.memcheck` block. Rule 5 simply does not bite for a wide unit-stride elemwise
  body on LLVM 20.
- **Why: numba already marks each array-data pointer `noalias` by default** — the `!noalias`
  count scales ~2k and is essentially unchanged when PyTensor's markers are stripped (only k=2
  dropped 39→24; the bulk is numba's). That per-pointer noalias is what lets LLVM vectorize
  without runtime overlap checks; PyTensor's scoped `alias.scope`/`noalias` markers do NOT
  change the plain-case memcheck count.
- **So PyTensor's scope-marker work (commit 605789e) is not what prevents an O(n^2) blowup in
  the simple case** (numba's defaults already do). Its value is the HARDER aliasing cases plain
  `noalias` can't express — inplace outputs, indexed/multi-output kernels — where an input may
  legitimately alias one specific output buffer; the per-buffer scopes disambiguate those while
  staying correct. The wide-many-input fan-in is not a cost concern.
- (Confirmed the strip actually fired — k=2 `!noalias` 39→24 — so the WITHOUT column is a real
  no-markers build, not a no-op patch.)

## Experiment 16: the scatter-fusion latent loss CONFIRMED (Exp 8 follow-up)

Script: `scripts_loopvec/scatter_guard.py`. Exp 8 predicted (IR-level) that fusing heavy
vectorizable value-compute into a duplicate-possible `inc` scatter scalarizes it, and asked
whether a real wall-clock LOSS exists. It does. `out[idx].inc(value)`, W=65536 scatters into
a target of n elements, veclib ON. fused=NUMBA vs unfused=`excluding("fuse_indexed_into_elemwise")`
(the value Composite still fuses via regular `elemwise_fusion`; only its pull INTO the scatter
is disabled).

| value | target n | fused us | unfused us | ratio | verdict |
|---|---|---|---|---|---|
| `y*2+1` (light)  | 256   | 62.6  | 78.1  | 0.80 | fused wins |
| `y*2+1` (light)  | 2048  | 50.9  | 103.4 | 0.49 | fused wins |
| `y*2+1` (light)  | 65536 | 95.3  | 116.2 | 0.82 | fused wins |
| **`4*exp(y)` (heavy)** | 256   | 1473.8 | 565.3 | **2.61** | **FUSED LOSES** |
| **`4*exp(y)` (heavy)** | 2048  | 1476.9 | 566.1 | **2.61** | **FUSED LOSES** |
| **`4*exp(y)` (heavy)** | 65536 | 1566.7 | 632.1 | **2.48** | **FUSED LOSES** |

veclib contingency (heavy, n=2048): veclib OFF -> ratio **0.94** (wash); veclib ON -> **2.54**.

**Findings:**
- **The latent loss is real and large (~2.5x), at EVERY target size — not just cache-resident.**
  Fusing `4*exp` into the `inc` scatter scalarizes the four veclib exps (Exp 8's IR result);
  unfused, they vectorize (~580us) then a cheap separate scatter runs. Light arithmetic still
  fuses as a WIN (0.49-0.82, matches Exp 5), so the loss is specific to HEAVY VECTORIZABLE value.
- **The loss is contingent on veclib** (0.94 without -> 2.54 with), exactly parallel to Exp 12's
  cython case: the scatter RMW is just another poison, and only EXPENSIVE VECTORIZABLE co-fused
  work (transcendentals) makes the poison cost real. Without veclib the exps scalarize either
  way -> wash (why Exp 5's single-exp `scatter_heavy` was 0.95). Shipping veclib
  (project_veclib_exp) is what turns this from wash to 2.5x loss.
- **Two fixes, both already scoped in this log:**
  1. **No-dup scatter promise (Exp 10)** — when `ignore_duplicates`/indices statically unique,
     emit `llvm.loop.parallel_accesses` so the fused value-compute vectorizes DESPITE the
     scatter (Exp 10 showed vbody 0->6). This keeps fusion's intermediate-saving AND recovers
     SIMD — strictly better. Preferred fix.
  2. **Fusion cost-model guard** — when duplicates are possible AND the value-compute contains
     expensive vectorizable ops (veclib transcendentals), do NOT pull it into the scatter
     (vectorize separately, then scatter). Same shape as the Exp 12 split rule, for scatter.
- This is the genuine "fusing too much" case the study had been hunting (Exp 5 found none in
  wall-clock; it needed heavy veclib compute + the veclib patch to surface). It does NOT occur
  for gather (loads don't serialize the loop) — only the `inc` scatter RMW.

## Experiment 17: veclib is INERT on `softplus`/`log1pexp` — the log∘exp serial chain never vectorizes

Context: drove the in-tree `numba__veclib` flag through the real `pymc_extras.advi` step on the
hierarchical forecasting model (the graph `numba_jax_disparity.md` root-caused — softplus over the
full `(2160,50)` param array every step is the dominant single-thread cost, ~5.5x slower than XLA).
**Toggling `numba__veclib` was flat-to-slightly-negative** (84.3 -> 79.7 steps/s, noise). All prior
experiments (1-16) tested **isolated or parallel** transcendentals (`exp_only`, `exp_add`,
`a*b+c+exp`); none tested the **`log∘exp` serial chain** that `softplus = log1p(exp(x))` requires.
That is the gap between the microbench wins and the real-model flatness.

Probe (`numba__veclib=True`, optimized LLVM via `numba_funcify_ensure_cache` + `final_function=True`,
n=2160*50, f64). Markers: `vector.body` present, count of libmvec `_ZGV` calls:

| expr | vector.body | libmvec | note |
|---|---|---|---|
| `exp(x)`, `log(x)`               | yes | 2 | single transcendental — widens, veclib fires |
| `exp(x)+1`, `exp(x)*2`, `sqrt(exp(x))` | yes | 2 | arith∘exp — fine |
| `log(2+x)` (log∘arith)           | yes | 2 | fine |
| `exp(x)+log(x)` (two, **parallel**) | yes | 4 | both widen independently — fine |
| **`log(1+exp(x))` (log∘exp)**    | **no** | **0** | serial exp->log dependency — vectorizer BAILS |
| **`log(exp(x)*2+1)`**            | **no** | **0** | same |
| **`log1p(x)` (alone)**           | **no** | **0** | LoopVectorizer refuses to widen log1p (see CORRECTION below) |
| **`pt.softplus(x)`**             | **no** | **0** | 3 compounding blockers (below); `br i1` from piecewise |

Three compounding blockers, each independently fatal, all present in `softplus`:
1. **Piecewise branches.** `Softplus.c_code` (and the numba lowering) is `x<-37 ? exp(x) : x<18 ?
   log1p(exp(x)) : x<33.3 ? x+exp(-x) : x` -> real `br i1` control flow -> LoopVectorizer bails
   entirely (same mechanism as `clip` in Exp 13).
2. **`log1p` doesn't widen.** numba lowers it to an opaque libm call that poisons the loop;
   `log1p(x)` alone fails to widen. [CORRECTED — see box below: the cause is NOT a missing
   intrinsic. `@llvm.log1p.f64` AND `@llvm.log1p.v4f64` DO exist in LLVM 20; the LoopVectorizer's
   x86 cost model simply refuses to widen log1p/expm1 even when handed the scalar intrinsic.]
3. **`log∘exp` serial chains don't widen even branch-free.** This is the new finding. `exp` feeding
   `log` (the inherent shape of `log1pexp`) makes the LoopVectorizer give up, while the SAME two
   intrinsics applied in PARALLEL (`exp(x)+log(x)`) widen to 4 `_ZGV` calls. The dependency, not the
   op count, is the blocker. Rewriting softplus branch-free as `maximum(x,0)+log1p(exp(-|x|))` does
   NOT rescue it — still contains `log1p` AND a log∘exp chain.

### CORRECTION (blocker #2 — the intrinsic EXISTS; the vectorizer's cost model declines it)

Verified directly against LLVM 20 (`numba`-initialized llvmlite, hand-built loops + the same
PassBuilder pipeline numba uses):

| `@llvm.<fn>` | scalar decl verifies | `v4f64` decl verifies | identical loop widens? |
|---|---|---|---|
| `exp`   | YES | YES | **YES → `@llvm.exp.v4f64`** |
| `log`   | YES | YES | YES |
| **`log1p`** | **YES** | **YES** | **NO (vector.body=False, 0 vec calls)** |
| **`expm1`** | **YES** | **YES** | **NO** |

So "log1p has no `@llvm.log1p` intrinsic" (repeated above and in earlier notes) is **FALSE for
LLVM 20** — both the scalar `@llvm.log1p.f64` and vector `@llvm.log1p.v4f64` exist and verify. The
real blocker is the **LoopVectorizer's x86 cost model**: given an identical loop it widens
`@llvm.exp.f64`→`@llvm.exp.v4f64` but flatly refuses `@llvm.log1p`/`@llvm.expm1` (no vector
lowering/cost is wired for them on x86 the way it is for exp/log/sin/cos/pow/log2/...), so TTI
returns an invalid/huge cost and it bails the whole loop. On top of that numba emits an opaque
libm `@log1p` CALL, not even the scalar intrinsic.

**Consequence for "give it as a new intrinsic":** doesn't help — the intrinsic already exists and
the vectorizer still won't emit the vector form, so the autovectorize→veclib-rewrite path is dead
at step 1 (no `@llvm.log1p.vN` is ever produced for the rewrite to map to libmvec's
`_ZGVdN4v_log1p`, which IS present).

**Sub-correction: patching numba to emit the SCALAR intrinsic instead of the opaque call also
doesn't help (verified).** In a mixed loop `(in*2+1)+exp(in)+log1p(in)`, BOTH `@log1p` (opaque
external call) and `@llvm.log1p.f64` (scalar intrinsic) poison the WHOLE loop identically
(vbody=False, exp doesn't widen, arithmetic stays scalar); the same loop without log1p vectorizes
(control: vbody=True, `exp.v4`, packed arithmetic). So the opaque-vs-intrinsic axis is IRRELEVANT —
what matters is widen-able-vs-not. `exp` doesn't poison because the vectorizer CAN widen it to
`@llvm.exp.v4f64` (loop vectorizes; backend scalarizes only the exp); `log1p` is one it REFUSES to
widen, and instead of vectorizing-the-loop-while-scalarizing-just-log1p it bails the entire loop —
the same whether log1p is a call or an intrinsic. (Earlier hypothesis that the intrinsic would
"scalarize in place without poisoning, like exp" is REFUTED.) The intrinsic gives only a marginal
scalar-side benefit (constant-folding `log1p(const)`); for runtime loop values it lowers to the
same scalar libm call at isel, and numba already marks the opaque call pure. The viable paths are: (1) reformulate softplus to use only
intrinsics that DO widen — `log(1+·)` (log widens) + `exp` + a `select` guarding the
large-negative tail where `log(1+tiny)→0` is inaccurate — i.e. drop the `log1p` op entirely; or
(2) own the vectorization and emit a direct `_ZGVdN4v_log1p` vector call. Probe:
`scripts_loopvec/` (inline log1p-intrinsic test).

### CORRECTION (blocker #3 REFUTED — verified rewrite-free, `scripts_loopvec/serial_chain.py`)

Blocker #3 as stated is **WRONG**, and it changes the strategy below. The Exp 17 probe of
`log(1+exp(x))` was measuring **`Softplus`, not a raw log∘exp chain**: PyTensor's `log1p(exp)->
softplus` stabilization rewrites tensor-level `pt.log(1+pt.exp(x))` straight to `Softplus`
(verified by `dprint` — the graph is a single `Softplus` node). So that row failed for blocker #1
(softplus's piecewise `br i1`), not a serial-chain law.

Rebuilt as PURE SCALAR Composites (hand `FunctionGraph` -> `numba_funcify`, so NO tensor rewrites),
veclib ON, n=2160*50, f64:

| expr (rewrite-free Composite) | vector.body | `_ZGV` | verdict |
|---|---|---|---|
| `exp(a)` (single ctrl)          | yes | 2 | widens |
| `exp(a)+log(a)` (parallel ctrl) | yes | 4 | widens |
| **`exp(exp(a))` (serial exp∘exp)** | yes | 3 | **WIDENS — serial is fine** |
| **`log(1+exp(a))` (serial log∘exp)** | yes | **4** | **WIDENS + veclib fires** |
| **`log(exp(a)*2+1)` (serial)**  | yes | **4** | **WIDENS + veclib fires** |

(`br i1`=25 in EVERY row including the single-`exp` control -> that count is numba boilerplate, not
compute branches.) So **a serial `log∘exp` dependency is NOT a vectorization blocker** — it widens
and veclib fires. The two real blockers remain: (#1) softplus's piecewise `br i1` branches, and (#2)
the dedicated **`log1p` op** (vectorizer refuses to widen it — cost-model, not a missing intrinsic;
see blocker-#2 correction). Crucially, plain
`log(1 + ·)` (NOT the `log1p` op) DOES widen — so the choice of op spelling, not the chain, decides it.

**Strategy impact:** route (b) — a branch-free `Softplus` lowering — vectorizes, but there is a real
ACCURACY↔VECTORIZATION tension (quantified next), so it is NOT the clean drop-in my first pass implied.

### Softplus branch analysis + the log1p accuracy wall (`scripts_loopvec/softplus_branchfree.py`)

Answering "are the branches shortcuts or stability?" PyTensor's cascade is
`x<-37 ? exp(x) : x<18 ? log1p(exp(x)) : x<33.3 ? x+exp(-x) : x` (Mächler 2012). Verified vs
`np.logaddexp(0,x)` over [-100,100] + extremes:

| branch | role (verified) |
|---|---|
| `x<-37 -> exp(x)`     | **pure SHORTCUT** — `log1p(exp(x))` is bit-identical there (rel diff 0.0) |
| `x>=33.3 -> x`        | **pure SHORTCUT** — `x+exp(-x)` is bit-identical there (rel diff 0.0) |
| `x<18 ? log1p(exp(x)) : x+exp(-x)` | **the one STABILITY-required split** (avoids `exp` of large +x overflow at ~709) |

**The Mächler (2012) paper confirms this VERBATIM** (read in full; eq. 10 IS pytensor's cascade,
footnote 5, p.7): *"only the cutoff x1 = 18 is important and the other cutoffs just save
computations."* And eq. 9 (`g(x)=x+log(1+e^{-x})`, `g→e^x` as `x→-∞`) shows the paper KNEW the
reformulation the branch-free form is built from — it chose the piecewise cascade deliberately for a
FAST SCALAR method that "saves computations" (skips log1p/exp in extreme regions). The branch-free
`max(x,0)+log1p(exp(-|x|))` is not a missed optimization — it's the standard logsumexp form at a
different point on the accuracy/op-count/vectorizability tradeoff (vectorizability wasn't a 2012 concern).

So 2 of 4 branches are removable speed shortcuts; the 18-split is the genuine stability boundary. AND
all four are eliminable by the single branch-free `max(x,0)+log1p(exp(-|x|))` (XLA's form), which is
JUST AS ACCURATE as the cascade. Accuracy vs INDEPENDENT 350-digit Decimal reference (NOT
`np.logaddexp`, which == the branch-free form → circular; an earlier pass wrongly reported 0.0 from
that circular ref):

| form | accuracy (max rel err, Decimal ref) | vector.body | `_ZGV` |
|---|---|---|---|
| branched (current pytensor)        | 1.86e-16 (~1 ULP) | — | — |
| branch-free `max+log1p(exp(-|x|))` | **1.86e-16 (same as cascade)** | **no** | 0 (the `log1p` op blocks it) |
| branch-free `max+log(1+exp(-|x|))` | **1.0 (100%! in x∈[-100,-37] tail)** | yes | **4 (veclib fires)** |

**The wall:** the accurate branch-free form needs the `log1p` op → doesn't vectorize (#2). Swapping to
plain `log(1+·)` to vectorize (vbody, _ZGV=4) introduces a **100% relative error** in the small-output
tail (x≲-37, where softplus≈exp(x)≈1e-16): `log(1+y)` flushes `y` to 0 once `y<eps`. The ABSOLUTE error
is ~1e-16 (negligible for the softplus value itself), but it is **catastrophic when the small output is
then logged** — exactly the autoguide entropy `log(softplus(scale))`, where 0 vs 1e-16 is `-inf` vs -37.

So: removing branches clears blocker #1 (the `br i1`), but does NOT by itself give an accurate vectorized
softplus — you still hit the `log1p` accuracy wall. Honest options:
- **route (b′)**: branch-free + plain `log(1+·)`, ACCEPTING the tail error — safe only where the output
  isn't subsequently logged/inverted; NOT safe for the entropy term. Cheapest, vectorizes today.
- **route (a), narrowly scoped to `log1p`**: own a vectorizable `log1p` (a small-argument polynomial /
  branch-free SIMD expansion) so the accurate `max+log1p(exp(-|x|))` form vectorizes. This is the only
  way to get BOTH full accuracy and veclib — but it's the "own the math" change, now scoped to one op.
- For the autoguide specifically, the `softplus->exp` reparameterization (below) sidesteps all of this
  and stays the cleanest fix for that workload.

### Numba reality check + bench (refines Exp 17 blocker #1; `softplus_branchfree.py` + inline)

Measured what numba actually emits and whether branchless/veclib already buys anything:
- **`pt.softplus` in numba lowers to SELECTS, not branches**: `br i1`=25, identical to the plain-`exp`
  baseline → NO extra compute branches. **Exp 17's "piecewise `br i1` blocks it" premise is WRONG for
  the numba path** (it may be right for the C backend's `?:`). The real blocker is the opaque scalar
  `@log1p` call that the LoopVectorizer won't widen (cost-model declines log1p even though
  `@llvm.log1p.v4f64` exists — see blocker-#2 correction) → rule-1 poison → `vbody=False`, scalar.
- **PyTensor rewrites EVERY log1pexp form to the `Softplus` op.** Both `max(x,0)+log1p(exp(-|x|))` and
  `max(x,0)+log(1+exp(-|x|))` optimize to `max(i0,0)+softplus(-abs(i0))` (dprint confirmed). So the
  Part-B scalar-Composite result (plain-`log` vectorizes + veclib) does NOT survive in a real graph —
  the rewrite undoes it. **A vectorized softplus MUST be implemented in the `Softplus`/`Log1p` numba
  lowering, not via a graph rewrite or a user-written formula.**
- **libmvec HAS the kernel**: `_ZGVdN4v_log1p` / `_ZGVeN8v_log1p` (and expm1) exist on this glibc. But
  there is NO `@llvm.log1p.vN` intrinsic (unlike exp/log/sin/cos/pow/exp2/log2/log10), so neither the
  LoopVectorizer nor the veclib intrinsic-rewrite can reach it automatically. Reaching it needs a
  DIRECT emitted vector call (Exp 2's "own the vectorization" route), scoped to log1p.
- **Bench (n=108000, f64, veclib on AND off — no difference either way):**

  | form | time |
  |---|---|
  | `pt.softplus(x)` (cascade over raw x) | ~2685 us |
  | `max(x,0)+log1p(exp(-|x|))` → rewritten to `max+softplus(-abs(x))` | ~1778 us |
  | `max(x,0)+log(1+exp(-|x|))` → same rewrite | ~1789 us |

  veclib ON==OFF for all (none vectorize the transcendental). So **branchless buys nothing via branch
  removal** (no branches to remove) and **veclib buys nothing** (no vector-log1p plumbing). The ~1.5x
  `softplus(x)` → `max+softplus(-abs(x))` gap is an algebraic-form/scalar effect (the cascade over raw x
  eagerly computes more arms), NOT vectorization — a curiosity worth a separate look, not the SIMD goal.

**Net for "path forward":** it is NOT "branchless"; it is **own a vectorized `log1p` in the `Softplus`
numba lowering** (libmvec kernel exists; the LLVM intrinsic exists too but the vectorizer won't emit
it, so emit the vector call directly — or reformulate to `log(1+·)`+`select`). Branchlessness is
irrelevant on numba (already selects). For the autoguide workload, `softplus->exp` still sidesteps it all.

### Why this is strategic, not a one-op wart

The veclib approach is *parasitic on the LLVM LoopVectorizer*: we let LLVM widen the scalar loop to
`@llvm.<fn>.vN` intrinsics, then rewrite those to libmvec. That works only for shapes the
LoopVectorizer chooses to widen — and it has NO leverage when the vectorizer declines (`log1p` op,
`br i1` branches). [CORRECTED: serial chains DO widen — see the correction box above; veclib's gap is
the `log1p` op and branches, not the chain.] The dominant transcendental in *any* mean-field Gaussian
ADVI guide is `log1pexp`, which PyTensor lowers to `Softplus` (branches) / `log1p` — and THOSE veclib
can't touch. But a branch-free `log(1+·)` softplus lowering could be reached by veclib (correction box).

### XLA reference (START HERE for the fix) — XLA does NOT rely on the LoopVectorizer

XLA optimized CPU HLO for `log1pexp` (`jnp.logaddexp(0., x)`, n=108000, f64):
```
maximum(x, 0)            ; branch-free numerical-stability split (NOT piecewise branches)
exp(neg(...))            ; exp on the clamped arg
log-plus-one(exp)        ; log1p
add(max, log1p)
select(isnan, x, add)    ; NaN handling via branch-free select
ROOT add_select_fusion = fusion(kind=kLoop)   ; the WHOLE thing fused into one loop kernel
```
-> **1.04 ms/call** (vs numba softplus ~3.3 ms scaled from the disparity-doc 132 ms/4.3M, scalar libm
+ branches). Two things XLA does that we don't:
- **Branch-free**: numerical stability via `maximum`/`select`, never `br i1`. Stays one vectorizable loop.
- **XLA owns the vectorized math**: its CPU backend lowers `exp`/`log1p` to its *own inlined SIMD
  polynomial expansions* at HLO->LLVM emission, so it never depends on the LoopVectorizer recognizing
  a libm call, and never calls libm/libmvec at all. That is exactly the leverage veclib lacks.

### Resolution for the autoguide (the actual workload) — sidestep softplus entirely

`autoguide.py:183` uses the non-centered form `value = loc + softplus(scale) * z` with the guide
entropy carrying `log(softplus(scale))` (a log∘softplus — the worst case: log of the unvectorizable
op). **Switching the scale transform `softplus -> exp` (the textbook ADVI log-std parameterization,
Kucukelbir et al.) removes both blockers:**
- Forward `loc + exp(scale)*z`: `exp(scale)` is a single transcendental -> **vectorizes, veclib
  fires (`_ZGV`=2)** (probe confirmed).
- Entropy `log(exp(scale))`: pytensor's `log(exp(x))->x` stabilization rewrites it to
  `DeepCopyOp(scale)` (probe confirmed) -> **the transcendental disappears entirely** (free linear
  term), and so does the catastrophic log∘softplus chain.
So exp parameterization leaves `exp(scale)` as the *only* transcendental, and it is veclib-mappable.
Tradeoff: `exp` can overflow for large `scale` where `softplus`≈linear is safe — standard ADVI
log-std caveat, handled by init/clipping; not a correctness blocker for typical fits.

### Next-agent instructions (compare against XLA as the starting point)

1. **Confirm the win end-to-end**: switch `autoguide.py` scale transform to `exp`, re-run the
   forecasting benchmark numba `veclib` on/off, and verify (a) the step graph now contains `_ZGV`
   exp calls, (b) a real on/off delta appears. Sanity-check posterior parity (ELBO/sigma).
2. **General fix for direct `softplus`/`log1pexp` users** (logp graphs, anyone calling `pt.softplus`):
   start from XLA's HLO above. Two routes, in order of leverage:
   a. **Own the vectorized math (XLA's approach)** — give `Softplus`/`Log1p` (and ideally `exp`/`log`)
      a dedicated numba vector lowering that emits a branch-free SIMD polynomial directly, instead of
      leaning on LoopVectorizer + the veclib intrinsic rewrite. The heaviest hammer; needed only for
      ops that genuinely can't widen via veclib (the `log1p` op). [SEE CORRECTION BOX: this is NOT
      required for the log∘exp chain, which widens fine — re-scope route (a) to `log1p` accuracy only.]
   b. **Branch-free `Softplus` lowering** — `maximum(x,0) + log1p(exp(-|x|))` via `select` (not `br i1`).
      Clears blocker #1 and is bit-exact, BUT the `log1p` op then blocks vectorization (#2). Substituting
      plain `log(1+·)` makes it widen + veclib-fire (_ZGV=4) but costs 100% rel err in the tiny-output
      tail (softplus-branch-analysis box) — UNSAFE where the output is later logged (e.g. the entropy
      term). So (b) alone is NOT a clean accurate+vectorized fix; it must pair with a vectorizable `log1p`
      (route a, scoped to that one op) to get both. Decision: accept tail error (b′) only off the
      log-of-softplus path.
3. [RESOLVED by the correction box — `serial_chain.py`] The LoopVectorizer does NOT bail on serial
   log∘exp: `log(1+exp(a))`, `log(exp(a)*2+1)`, and `exp(exp(a))` all widen + veclib fires when built
   rewrite-free. The original "serial chain bails" was an artifact of `log1p(exp)->Softplus` rewriting
   the tensor-level probe into a branched `Softplus`. Remaining real blockers: the `log1p` op (no
   intrinsic) and `Softplus`'s branches — both spelling/lowering issues, addressed by route (b).

## Mixed dtypes & float32 — NOW COVERED (Experiment 14)

UPDATE: Experiment 14 closed most of this gap. **float32 behaves exactly like float64**
(arith SIMD, exp scalarizes-not-poisons, veclib fires as `_ZGV..N8v_expf`, fusion win 0.53≈
0.54, scatter poison identical). **Mixed f32+f64** vectorizes with `vcvt` conversion overhead
(narrows to the wider element's lane count) — NOT a poison. **Integers**: add/mul vectorize
(`vpaddq/vpmull*`); the NEW scalar cliffs are integer divide/modulo (no packed int divide;
scalar `idiv`) and int64↔f64 casts (heavy `vcvt`, no AVX2 instruction). None imply a
fusion-policy change. Remaining minor corner: cython/objmode poison tiers not re-run in f32
(expected identical — poison is about call opacity, not element dtype). Original notes below.

The entire study (poison tiers, fusion win/tie/loss, scatter, reductions, objmode/cython,
veclib) was measured on **float64 only**. Mixed/low-precision is essentially unexplored:
- The lone data point is Exp 1 `mixed_dt` (f32->f64 cast + add, vectorized) — noted "mixed
  dtype narrows effective vector width" as a RULE but never quantified.
- float32 VECLIB now handled (the rewrite maps `@llvm.<fn>.vNf32` -> libmvec `_ZGV..v_<fn>f`,
  ISA keyed on register bits; f32 exp ~2x faster than numpy). BUT the fusion/poison ANALYSIS
  below is still f64-only — the *rewrite* covers f32, the *study* did not re-run in f32.
- **Mixed-width fusion** (f32 + f64 in one Composite): the vectorizer must reconcile
  `<8 x float>` vs `<4 x double>` -> reduced lane count / shuffles for casts. Whether this
  changes the poison/fusion verdicts (e.g. does a width-narrowing cast act like a partial
  poison?) is UNKNOWN. None of Exp 5-12 re-run in f32 or mixed.
- **Integers too** ("mixed dtype" includes ints, not just f32/f64): integer Elemwise has
  its OWN vectorization story — int add/mul use different SIMD (`vpaddq`/`vpmulld`...),
  integer divide/modulo vectorize poorly, int<->float casts add shuffles, and index math
  (int64) drives the gather/scatter address computation. veclib is irrelevant for ints (no
  transcendentals), but the poison/fusion/width verdicts could all differ. Entirely untested.
- Likely follow-up: re-run the poison/fusion/scatter battery in f32, f32+f64-mixed, AND
  integer / int+float-mixed dtypes; extend the veclib rewrite + backend registry to f32.

## Implementation status — veclib NOW LANDED IN-TREE (branch reduction_fusion_with_scope_markers)

The DIY replace-with-veclib is no longer just a script — it's wired into the package:
- `pytensor/link/numba/dispatch/veclib_patch.py`: the rewrite (libmvec). Auto-installs on
  import; **re-entrant** across `%autoreload` (stashes the pristine `_optimize_final_module`
  on numba's class so reloads re-wrap the original, never double-wrap).
- Config flag **`numba__veclib`**, default **False (opt-in)** (configdefaults). Set via
  `change_flags`, `config.numba__veclib=True`, or `PYTENSOR_FLAGS=numba__veclib=1`.
- **Both float64 AND float32** (`@llvm.<fn>.v<W>f32` -> `_ZGV..v_<fn>f`); ISA chosen from
  host features keyed on vector REGISTER bits (128=b/256=d|c/512=e), so the AVX-vs-AVX2
  4-wide crash risk is fixed; gated to glibc-Linux/x86-64, skips if USING_SVML, fail-to-no-op.
- **Bound at creation time, like fastmath** (basic.py): `is_active()` is read at funcify and
  baked into BOTH the cache key (`_veclib{0,1}`) AND the function name (marker
  `pytensor_veclib_on`). The rewrite gates on the marker IN THE IR, not the live flag — so a
  function compiled later / outside the `change_flags` block / under a different session
  config still honors the value it was built with. (Bug fixed: a live-config read at numba's
  deferred compile meant a `veclib=False` fn first-called outside the `with` wrongly got the
  fast rewrite and poisoned the `_veclib0` cache slot.)
- Verified: f64 exp ~2.2x, f32 exp ~2x vs numpy; toggle binds per-function; 75 numba
  elemwise tests pass.

### Known edge case: libmvec is SLOWER on heavily out-of-domain inputs

libmvec vector routines take the fast path for normal lanes but fall back to a per-element
SCALAR FIXUP for special lanes (NaN/inf/domain-error/subnormal). So on data that is mostly
out-of-domain, veclib can LOSE: `log(linspace(-1,1))` (50% negatives -> NaN) is ~82us with
veclib vs ~72us scalar, whereas `log` on positive data is ~25us vs ~50us (2x). Not a bug;
inherent to libmvec/SVML. Real workloads (log-likelihoods, logsumexp) stay in-domain, so the
speedup holds; synthetic ranges spanning the domain edge are the pathological case.

### TODO: explore `switch` / domain guards interaction (NOT YET DONE)

PyTensor often guards transcendental domains with `switch`/`where`
(e.g. `where(x>0, log(x), -inf)`, clips, `Log1mexp`). Unexplored, and it cuts both ways:
- GOOD: the guard can keep the common lane on libmvec's fast path and steer special inputs
  away from the slow per-element fixup above — potentially turning the out-of-domain loss
  into a win.
- BAD: a data-dependent branch may, depending on how it lowers (if-convert to select vs a
  real branch), BLOCK vectorization of the whole loop -> no rewrite at all.
Need to: build `switch`-guarded transcendental graphs, inspect whether they still emit
`@llvm.<fn>.vNxx` (so the rewrite fires) and whether the guard if-converts to a `select`,
and benchmark vs unguarded on in-domain and edge data. Decide whether PyTensor should prefer
emitting guards as selects to stay vectorizable.

## Parked bug: unfused multi-exp + cython segfault (for another day)

Found in Exp 12. `exp(a)+exp(b)+exp(c)+exp(d)+psi(e)` compiled UNFUSED
(`excluding("elemwise_fusion")`) cores on numba 0.64 / LLVM 20. FUSED is fine; the veclib
patch also avoids it. Self-contained reproducer + leads: `scripts_loopvec/BUG_unfused_segfault.py`.
NOT investigated — documented only. (Reduce to minimal op count, find the crashing frame
via faulthandler/NUMBA_DEBUG, check if it's the cython function-pointer call vs scalarized
exp lowering vs NRT pruning, and whether it bisects to an older numba/llvmlite.)

## Status / next steps

- [x] Harness runs and extracts IR/ASM reliably (two scripts, cache=False trick)
- [x] arith baseline confirms SIMD achievable; reductions (total+axis) vectorize
- [x] exp poisoning hypothesis (rule 1) **refuted on LLVM 20** (scalarized, not poisoned)
- [x] gather = scalar loads + vector compute; scatter = serial scalar cliff
- [x] Experiment 2: VFABI-attribute path is **inert** through llvmlite; no `-vector-library`
      knob exposed → declarative substitution impossible on stock llvmlite
- [x] Confirmed direct libmvec call via `add_symbol` + JIT works, <1 ULP vs numpy
- [x] Experiment 3: **DIY replace-with-veclib reproduces SVML** — LoopVectorizer emits
      `@llvm.exp.vNf64`, we rewrite to libmvec, JIT matches numpy (3.6e-15). Hook found at
      numba codegen `_optimize_final_module` (codegen.py:691).
- [x] Experiment 4: monkeypatch prototype works in the real compile path; collapses to
      `_ZGVdN4v_exp`, correct, ~2-3x faster than numpy on cache-resident data
- [x] Productionized in-tree: config flag `numba__veclib` (default off), f32+f64,
      feature-based ISA (incl. AVX512 width-8), platform/SVML gating, creation-time binding
      like fastmath, re-entrant install. See "Implementation status" section above.
- [x] **Explored `switch`/domain-guard interaction with veclib (Exp 13)**: `switch`/`where`
      if-convert to a vector `select` → stay vectorized, rewrite FIRES (safe). `clip` lowers
      to a real `br i1` branch → BLOCKS vectorization, rewrite never fires. A result-select
      (`where(x>0,log,…)`) does NOT avoid libmvec's out-of-domain fixup (log runs on raw lanes);
      only an ARGUMENT clamp does — `log(max(min(x,huge),tiny))` vectorizes AND clamps → FLAT
      timing in-domain==edge (cliff removed), at ~2x in-domain overhead. Prefer where/min-max
      over clip. Follow-up: fix numba `Clip` lowering to branch-free min/max so clip vectorizes too.
- [ ] Accuracy policy: still libmvec-only (~4 ULP). Add SLEEF u10 (<1 ULP) / AMDLIBM as
      detect-only backends behind the flag; maybe an accuracy sub-option.
- [ ] Re-validate on the LLVM-15 laptop: does the LoopVectorizer still emit
      `@llvm.exp.vNf64` there (the rewrite depends on that intrinsic existing)?
- [x] Experiment 5: no "fusing too much" found in wall-clock (indexed fusion wins-or-ties;
      gather/scatter memory cost dominates and masks any compute-vectorization loss)
- [x] Experiment 6: objmode ops (e.g. tri_gamma) poison add/mul SIMD but cost is moot vs
      objmode itself (~21us/elem); fusion-neutral. Real fix = nopython impls / batch the
      standalone objmode Elemwise into one scipy ufunc call (orthogonal to fusion).
- [ ] Separate opportunity (not fusion): make the objmode Elemwise fallback call the op's
      perform ONCE over the whole array (vectorized scipy ufunc) instead of per-element —
      potential huge win for any graph using a non-numba special function.
- [x] Experiment 8: fusion wins ~30% even for the exp case (proper toggle); scatter is the
      one real poison (serial RMW scalarizes the fused value-compute)
- [x] **Scatter fusion guard — CONFIRMED (Exp 16)**: `out[idx].inc(4*exp(y))` fused LOSES
      ~2.5x vs unfused at every target size (light arith still wins 0.49-0.82). Contingent on
      veclib (0.94 without -> 2.54 with), same mechanism as Exp 12. Fix: emit
      `llvm.loop.parallel_accesses` when no-dup (Exp 10, preferred), else a cost-model gate
      that won't pull veclib-transcendental value-compute into a dup-possible inc scatter.
- [x] Experiment 9: cython_special opaque calls (psi) are the true rule-1 poison (whole
      loop scalar) but ~18ns/call; fused-vs-unfused still a tie. Three-tier hierarchy:
      libm < cython_special << objmode.
- [x] Broadcast-input fuse-too-much: N/A — PyTensor never fuses broadcasted ops, only
      already-computed values (per user). Scratched.
- [x] Experiment 10: XLA HLO fuses gather+elemwise but keeps scatter SEPARATE (matches our
      poison map). PyTensor can fuse scatter AND keep value-compute SIMD by emitting
      `llvm.loop.parallel_accesses` when `ignore_duplicates`/indices-unique.
- [ ] **Implement the no-dup scatter promise**: thread `ignore_duplicates` (and a static
      "indices are constant & unique" check) into the numba scatter codegen ->
      `llvm.loop.parallel_accesses` + `llvm.access.group` metadata on the fused inc loop.
- [x] Experiment 11: whole-array single-objmode is 86x faster than per-element for
      tri_gamma; fusion structurally forces per-element. Splitting objmode ops out of
      fusion IS justified (86x), unlike libm/cython.
- [ ] **Two concrete changes for objmode ops**: (1) make the objmode Elemwise fallback emit
      ONE whole-array objmode call (op.perform over the full array) instead of per-element;
      (2) make the fusion rewrite NOT pull objmode-fallback scalar ops into a Composite
      (key on objmode, not "special function").
- [x] Experiment 12: cython fusion not always a wash — fused LOSES 1.67x when heavy veclib
      transcendentals co-fused with psi (poison scalarizes them); wash for light; contingent
      on veclib patch (it changes fusion economics).
- [ ] Refine split rule to also split a poison op out when co-fused with expensive
      vectorizable ops (transcendentals) — value depends on veclib shipping.
- [x] Productionization/portability assessed: monkeypatch is mergeable as opt-in; NOT
      CPU-safe as written (AVX-vs-AVX2 4-wide -> illegal instr; need feature-based ISA);
      cross-OS via `_ZGV` GNU-ABI naming + libmvec(Linux)/bundled-SLEEF(elsewhere).
- [ ] Harden veclib backend (DETECT-ONLY, no bundling): probe user-installed libs
      (libmvec/SLEEF/AMDLIBM) via find_library+CDLL+symbol-resolve; `_ZGV` canonical naming
      (+ native `Sleef_*`); feature-based ISA; defer if USING_SVML; f32 support; accuracy
      config + priority order; fail-to-no-op when nothing resolves.
- [x] **Mixed dtypes / float32 (Exp 14)**: f32 == f64 for the whole story (arith SIMD, exp
      scalarizes-not-poisons, veclib fires `_ZGV..N8v_expf`, fusion win 0.53≈0.54, scatter
      poison identical). Mixed f32+f64 vectorizes with `vcvt` overhead (narrows width, NOT a
      poison). Integers: add/mul vectorize; NEW cliffs = int divide/mod (scalar `idiv`) +
      int64↔f64 cast (heavy `vcvt`). No fusion-policy change. (veclib f32 already in-tree.)
- [ ] **(parked) unfused multi-exp+psi segfault** — repro + leads in
      `scripts_loopvec/BUG_unfused_segfault.py`; reduce, find frame, bisect, then report.
- [ ] Optional: IR-level audit over a wider op catalogue for latent "fused loop is scalar
      when an unfused split would vectorize" cases (wall-clock can't see small ones)
- [ ] **Re-run on LLVM 15 / numba's bundled llvmlite (the #10060 laptop)** to check if
      the no-poisoning result (Exp 1) holds — load-bearing version caveat
- [ ] **(Exp 17, CORRECTED) veclib is INERT on `softplus`/`log1pexp`** — but NOT because of the
      serial chain (that widens fine, `serial_chain.py`). The real blockers are `Softplus`'s piecewise
      `br i1` branches and the dedicated `log1p` op (LoopVectorizer cost-model refuses to widen it —
      the `@llvm.log1p.v4f64` intrinsic exists but isn't emitted; see blocker-#2 correction). ACTIONS: (1)
      switch `advi/autoguide.py` scale transform `softplus -> exp` (forward `exp(scale)` vectorizes +
      veclib; entropy `log(exp(scale))` -> `scale` for free) — verify on the forecasting benchmark;
      (2) **PRIMARY** — branch-free `Softplus` lowering `maximum(x,0)+log(1+exp(-|x|))` via `select`,
      using plain `log(1+·)` (widens + veclib) not the `log1p` op; correction box shows this should
      widen WITHOUT owning-the-math. Validate `log(1+·)` vs `log1p` accuracy for softplus's range.
      (3) own-the-math (route a) re-scoped to just the `log1p` op if (2)'s accuracy proves insufficient.
- [ ] Quantify: `%timeit` fused-with-exp vs split vs numpy ufunc, to size the actual gap
- [x] **Prototyped a direct width-N libmvec vector call (own-the-vectorization) — WORKS, 3.7x**
      (`scripts_loopvec/vec_log1p_prototype.py`). Hand-emitted LLVM IR: 4-wide `_ZGVdN4v_log1p`
      over `<4 x double>` chunks + scalar tail, JIT'd and executed. log1p over n=108k: scalar
      libm (= today) **1305 us** vs vector **350 us = 3.7x faster**, accuracy **1.11e-16 (<1 ULP)**.
      This is the ONLY path that vectorizes log1p (the LoopVectorizer/veclib-rewrite route is dead —
      blocker-#2 correction). For `Softplus` it means owning the whole fused loop body
      (max/abs/neg/exp/log1p/add as vector ops, exp→`_ZGVdN4v_exp`, log1p→`_ZGVdN4v_log1p`, scalar
      tail) in `vectorize_codegen` rather than leaning on the LoopVectorizer — the bigger change
      Exp 2 anticipated, now de-risked at the core (the vector log1p call is correct + fast).
- [ ] Decide policy: is owning the vectorization (emit vector IR for the whole fused body)
      worth it, or only emit the vector call for the transcendental while keeping the rest
      scalar-loop+LoopVectorizer? (Mixing a hand-vector call into a scalar loop LLVM is
      about to widen needs care — likely emit the whole body as vector IR for those loops.)
- [x] **Wide fused body alias-check cost (Exp 15)**: NO O(n^2) blowup — a 2→64-input fused
      sum emits ZERO runtime memchecks (flat) and vectorizes at every width. numba's default
      per-pointer `noalias` already suppresses the checks; PyTensor's scope markers matter for
      the harder inplace/indexed-output aliasing, not the wide-fan-in cost.
- [ ] Confirm whether scalarized indexed loads in `fread` flip the cost model to fully
      scalar for larger realistic fused bodies

## Experiment 18: `-vector-library` IS reachable (set_option) — and AMDLIBM vectorizes log1p (corrects Exp 2 + FEATURE PROPOSAL)

Scripts: `scripts_loopvec/vector_library_option.py`, `sleef_compare.py`, `veclib_multi.py`,
`libmvec_table_proof.sh`. Triggered by llvmlite#1441 (numba/llvmlite) + llvm#204678 (the user's
x86-libmvec-table issue). Env: clang 19.1.7, llvmlite 0.46 / numba 0.64 / LLVM 20.1.8, znver1
(Ryzen 5 2400G, AVX2, no AVX512).

**CORRECTION 1 — the declarative `-vector-library` path IS exposed (Exp 2 & the FEATURE PROPOSAL
"llvmlite exposes none of it" were WRONG).** It's not a `PipelineTuningOptions`/`PassBuilder` field
— it's the global LLVM command-line option, settable before numba initializes, exactly how numba
wires SVML:
```python
import llvmlite.binding as llvm
llvm.set_option("x", "-vector-library=LIBMVEC-X86")   # "LIBMVEC" on LLVM 21+
llvm.load_library_permanently("libmvec.so.1")
```
Verified end-to-end in BOTH plain numba njit AND the real PyTensor→numba Composite path: a stock
`exp` loop emits `_ZGVdN4v_exp` with the VFABI variant attached, runs, correct. **No regex, no
`_optimize_final_module` monkeypatch.** This is the minimum clean hook and obsoletes the regex for
the functions the active table covers.

**CORRECTION 2 — `set_option` coverage is the active library's TLI table, and they differ a lot on
x86.** Swept `exp exp2 log log2 log10 expm1 log1p sin cos tan sinh cosh tanh ...` through the plain
numba path under each `-vector-library`:
- `LIBMVEC-X86`: vectorizes ONLY `exp log sin cos tan pow` (the MVP-6). `exp2/log2/log10/expm1/
  log1p/tanh` → SCALAR. Direct confirmation of llvm#204678.
- `sleefgnuabi`: vectorizes **NOTHING** on x86. Root cause from LLVM source (`VecFuncs.def`,
  `release/20.x`, via `gh api`): the SLEEFGNUABI table uses only `_ZGVn` (NEON), `_ZGVs` (SVE),
  `_ZGVr` (RISC-V) — **zero `_ZGVb/c/d/e` x86 entries**. SLEEFGNUABI is an AArch64/RISC-V table.
  Also `clang -fveclib=SLEEF` HARD-ERRORS on x86_64 ("unsupported option 'SLEEF'"). So the
  llvm#204678 sentence "SLEEFGNUABI ... carry the full set for x86" is **WRONG**; only the AMDLIBM
  half is right. **SLEEF is not reachable on x86 by ANY declarative/attribute path — regex-only.**
- `AMDLIBM`: vectorizes the BROAD set. `VecFuncs.def` AMDLIBM uses `amd_vrd2/4/8` (x86 double) and
  covers `exp exp2 exp10 log log2 log10 expm1 log1p pow sin cos tan cbrt asin atan cosh`. Through
  numba's pipeline (compile-only inspect; executing segfaults with no lib loaded): emits
  `amd_vrd4_exp`, `amd_vrd4_exp2`, `amd_vrd4_log2`, AND **`amd_vrd2_log1p` / `amd_vrd2_expm1`**.

**CORRECTION 3 — log1p/expm1 ARE vectorizable by the knob (the "ONLY own-the-kernel" / "knob does
NOT do log1p for free" claims were WRONG, they were only tested against libmvec).** The blocker was
never "LLVM refuses to vectorize log1p" in general — it's "the *active table* must list it." With
`-vector-library=AMDLIBM` the `inject-tli-mappings` pass (which numba's pipeline DOES run when the
TLI vector library is set) attaches the VFABI mapping to the bare `@log1p` libcall and the
LoopVectorizer widens it to `amd_vrd2_log1p`. Width caveat: AMDLIBM's table has `amd_vrd2` ONLY for
`log1p/expm1/log10/cbrt` (2-wide SSE, 2×), vs `amd_vrd4` (AVX2, 4×) for `exp/exp2/log/log2/pow`.
`tanh/erf/sinh` are absent from AMDLIBM. (The hand-attached `"vector-function-abi-variant"`
attribute alone, WITHOUT a `-vector-library` table set, remains inert — confirmed across ~10
functions, zero substitutions — because nothing runs `inject-tli-mappings` for it. So the attribute
is not a standalone hook; the *table* is.)

**Does this mean we can emit vectorized log1p on THIS machine? YES for codegen, not yet for run.**
`-vector-library=AMDLIBM` emits a real `amd_vrd2_log1p` (2-wide) with no regex — but it only
EXECUTES once AMD AOCL-LibM is installed so the `amd_vr*` symbols resolve (not packaged for Fedora;
build `github.com/amd/aocl-libm-ose`, BSD/scons, or the AOCL tarball). Without it the kernel
compiles then segfaults at the call. The own-the-kernel `_ZGVdN4v_log1p` prototype (Exp 16 TODO,
3.7×, 4-wide) is still the only route that (a) runs today with the already-present glibc libmvec and
(b) gets 4-wide log1p.

**Net decision matrix (x86, this stack), no-regex paths:**
- MVP-6 (`exp log sin cos tan pow`) → `set_option(LIBMVEC-X86)` + glibc (present, 4-wide, runs today).
- `exp2 log2 log10 expm1 log1p cbrt` → `set_option(AMDLIBM)` + install AOCL-LibM (log1p/expm1 are
  2-wide). This is the no-regex way to beat glibc's MVP-6 — and it's an AMD CPU, AMD's native lib.
- SLEEF on x86 → not possible without the DIY regex (no x86 TLI table).
- Full glibc set through the clean libmvec keyword → blocked until llvm#204678 extends the x86 table.

## Experiment 19: the poison price equation, re-priced by the log1p/expm1/softplus SIMD hook

Scripts: `scripts_loopvec/poison_price_simd.py` (wall-clock, two processes), `poison_price_ir.py`
(IR mechanism). Triggered by the new in-tree lowerings (commit ac8772a0 "SIMD/cache friendly
log1p, expm1, softplus") + the clean `numba__veclib` / `-vector-library=LIBMVEC-X86` hook (Exp 18).
Env: znver1 (Ryzen 5 2400G, AVX2), LLVM 20, single-core/`taskset -c 0`, f64, cache-resident.

**The equation.** When a poison op P (cython `psi`, objmode, or an `inc`-scatter RMW) is co-fused
with heavy value-compute V in one loop, the whole loop scalarizes (Exp 9/12/16). The wall-clock
price is
```
poison_price = cost_fused - cost_unfused  ≈  (scalar_V - vector_V) - (one saved array pass)
```
so fusion LOSES only when V's *vectorization speedup* `scalar_V - vector_V` exceeds the array pass
fusion saves — i.e. when V is **heavy AND vectorizable**. Before this branch the only heavy
vectorizable transcendentals were the libmvec MVP set {exp, log, sin, cos, pow, tan}; `softplus`,
`log1p`, `expm1` did NOT vectorize (Exp 17), so for them `scalar_V == vector_V`, the price was ≤0,
and co-fusing a poison next to them was a **wash**. This branch reformulates those three to lower to
a vectorizable `exp`/`log` (log1p → corrected `log(1+x)·x/((1+x)−1)`; expm1 → poly-near-0 + `exp`;
softplus → `max(x,0)+log1p(exp(-|x|))` via the log form), so under `numba__veclib` they vectorize —
`scalar_V > vector_V` — and the price flips positive when heavy. **They move from the "free to
co-fuse with a poison" column into the "co-fusing a poison costs ~2×" column.**

Each op applied 4× (heavy), fused vs unfused, `ratio = fused/unfused` (>1.10 = FUSED LOSES):

### Part A — cython `psi` poison: `H(a)+psi(b)`, n=16384 (excluding `elemwise_fusion`)

| heavy op H | scalar (veclib OFF) | libmvec (veclib ON) | shift |
|---|---|---|---|
| `exp` (control, MVP)  | 0.91 wash | **1.51 LOSES** | exp already flipped pre-branch (Exp 12) |
| **`softplus` (NEW)**  | 1.11 | **2.12 LOSES** | **wash → 2.1× loss** |
| **`log1p` (NEW)**     | 0.92 wash | **1.55 LOSES** | **wash → 1.55× loss** |
| **`expm1` (NEW)**     | 0.97 wash | **1.64 LOSES** | **wash → 1.64× loss** |

### Part B — `inc`-scatter RMW poison: `out[idx].inc(H(y))`, W=65536 (excluding `fuse_indexed_into_elemwise`)

| heavy op H | target n | scalar | libmvec | shift |
|---|---|---|---|---|
| `exp` (control)     | 256 / 65536 | 0.89 / 0.90 win | **2.57 / 2.45 LOSES** | matches Exp 16 |
| **`softplus` (NEW)**| 256 / 65536 | 1.06 / 1.15 | **2.64 / 2.59 LOSES** | **→ 2.6× loss** |
| **`log1p` (NEW)**   | 256 / 65536 | 0.95 / 0.96 wash | **2.12 / 2.12 LOSES** | **→ 2.1× loss** |
| `expm1` (NEW)       | 256 / 65536 | 1.01 / 1.02 wash | 1.02 / 1.00 **wash** | stays wash (see below) |

### Mechanism (IR, `poison_price_ir.py`): the poison strips softplus's SIMD

| optimized LLVM of | `vector.body` blocks | reading |
|---|---|---|
| `softplus(a)` alone (the unfused path) | **12** | softplus loop vectorizes (libmvec) |
| `softplus(a)+psi(b)` fused into one Composite | **0** | psi poisons → whole loop scalar |

Direct confirmation that the wall-clock loss is the poison scalarizing softplus's exp/log, not a
timing artifact. (The raw `_ZGV` *string* count is module-global noise — it counts VFABI-variant
attribute strings and `declare`s on scalar call sites, NOT calls inside a `vector.body`; per the
Methodology caveat, trust `vector.body`, which goes 12 → 0.)

**Findings:**
- **The hook re-prices the whole poison map.** Every prior "co-fusing a poison op is a wash"
  verdict for `softplus`/`log1p`/`expm1` is now a **~1.5–2.6× fusion LOSS** under veclib — same
  flip `exp` showed in Exp 12/16, but for the ops that actually dominate real graphs. The loss is
  **contingent on veclib** (scalar column ≈ wash, libmvec column = loss): shipping the SIMD
  lowerings is precisely what creates the fusion-policy concern, exactly as Exp 12 predicted for exp.
- **Blast radius is much larger than the exp-only finding.** `softplus` is THE dominant ADVI / logp
  transcendental; `log1p`/`expm1` are ubiquitous in log-likelihoods. Pre-branch these were immune
  to the poison (they scalarized anyway); post-branch any graph that co-fuses one of them with a
  `psi`/objmode/dup-possible-scatter now pays ~2×. The set of graphs hitting the Exp 12/16 loss grew
  from "uses bare exp/log next to a poison" to "uses softplus/log1p/expm1 next to a poison."
- **`expm1` is the partial exception** — it flips in the cython case (1.64×) but stays a wash under
  the scatter (≈1.0×). Its f64 lowering is a 15-term polynomial + an `|x|<ln2 ? poly : exp−1`
  select, so it vectorizes less cleanly than softplus/log1p (heavier scalar fallback, branch); its
  `scalar_V − vector_V` gap is smaller, so the poison price stays near zero where the scatter memory
  cost also dominates. softplus and log1p are the clean, consistent losers.
- **softplus already mildly loses even with veclib OFF** (1.11 / 1.15) — its NEW branchless
  `max(x,0)+log1p(exp(-|x|))` form carries more vectorizable arithmetic (max/abs/neg/FMAs) than the
  old branchy cascade, so even without a vector library the loop vectorizer widens that arithmetic
  and the poison scalarizes it. Minor next to the veclib effect, but it means the branchless
  rewrite *itself* (independent of veclib) slightly sharpens the poison price for softplus.

**Decision impact (reinforces, does not change, the Exp 12/16 fixes):** the two already-scoped
mitigations now matter for a far bigger op set, not just exp —
1. **No-dup scatter promise (Exp 10)** — emit `llvm.loop.parallel_accesses` when
   `ignore_duplicates`/indices-unique so a softplus/log1p value-compute fused into an `inc` scatter
   still vectorizes. Now the high-value fix, because softplus-into-scatter is a real ADVI shape.
2. **Fusion split/guard for poison ops (Exp 11/12)** — keep a cython/objmode poison op OUT of a
   Composite when the co-fused value-compute contains veclib-mappable transcendentals; the rule must
   now key on the *expanded* set {exp, log, sin, cos, pow, tan, **log1p, expm1, softplus**}, not just
   bare exp/log. (objmode still always splits, 86×, Exp 11.)
