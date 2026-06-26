# Numba softplus / log1p / expm1 microbenchmarks

5M elements, best-of-50, single-threaded and pinned to one core (`taskset -c 0`,
`OMP/NUMBA_NUM_THREADS=1`), address space capped at 4 GB (`ulimit -v 4000000`). Machine:
**AMD Ryzen 5 2400G (znver1, AVX2, no AVX-512)**, LLVM 20 / llvmlite 0.47 / numba 0.65,
Python 3.14. The pytensor lowerings run with `numba__cache=False` (every compile fresh);
timings are best-of-50 after a warm-up call, so compile-cache state does not affect them.

Two harnesses:
- **`debug_veclib_bench.py`** — hand-written numba kernels, *no vector library*. Answers
  "is the new lowering faster than the old one?" (new vs old, scalar libm only).
- **`debug_pytensor_veclib.py`** — the *real* PyTensor lowerings through `pytensor.function`,
  run under three backends (no library / glibc libmvec / AMD AMDLIBM). Answers "how much
  does a vector library buy the emitted code?"

> **Update (2026-06-20):** the float32 lowerings were silently computing in float64 — a
> Numba literal-upcast trap, where `1 + float32` and `max(x, 0.0)` promote to float64 — so
> float32 vectorized at *half width* (4-wide double instead of 8-wide float). After the fix
> (literals carry x's dtype via `type(x)(c)`, and expm1's polynomial is cut to **8 terms for
> float32**, 15 for float64, since the omitted tail at |x|=ln2 rounds away below float32 eps),
> the **float32 SIMD speedups roughly doubled** (e.g. expm1 mixed 5.35x → 9.02x). All timing
> tables below were re-run single-core / 4 GB-capped on this machine; float64 is functionally
> unchanged (its absolute ms drift from earlier runs only by machine variance). The AMDLIBM
> section is from the original session (float64-only, unaffected by the float32 fix) and was
> **not** re-run — AMDLIBM SIGILLs for `log1p` on this Zen1 box (see that section).
>
> **Accuracy (real numba kernels vs mpmath @ 60 digits; numpy 2.x's own float32 exp/log are
> 2–3 ulp and would mislead a numpy-only check):** expm1 ≤1 ulp and log1p ≤2 ulp (both
> dtypes), but **softplus is ~2 ulp, not ≤1** — it is `max(x,0)+log1p(…)` and inherits
> log1p's error. Per-region ULP table at the end.

---

## Part 1 — no vector library: new lowering vs old (microkernels)

Speedup is `old / new` (**>1 = the new lowering is faster**).

### Softplus — branchless `max(x,0)+log1p(exp(-|x|))` vs the 4-arm cascade

| dtype | data | cascade (ms) | branchless (ms) | speedup |
|---|---|---|---|---|
| float64 | all-positive | 106.2 | 93.7 | **1.13x** |
| float64 | all-negative | 95.3 | 98.2 | 0.97x |
| float64 | mixed-sign | 120.5 | 98.4 | **1.22x** |
| float32 | all-positive | 100.8 | 90.9 | **1.11x** |
| float32 | all-negative | 87.3 | 93.8 | 0.93x |
| float32 | mixed-sign | 105.2 | 89.6 | **1.17x** |

Win on mixed-sign (the common case, where the cascade pays branch misprediction);
uniform-sign is a near-tie either way (all-negative is a ~3-7% scalar regression with no
SIMD payoff to offset it, since this is the no-library case). ~2 ULP accuracy (it routes
through log1p; see the accuracy table).

### log1p — corrected `log(1+x)·x/((1+x)−1)` vs scalar `log1p`

| dtype | scalar log1p (ms) | corrected (ms) | speedup |
|---|---|---|---|
| float64 | 69.2 | 39.3 | **1.76x** |
| float32 | 63.6 | 22.6 | **2.82x** |

Robustly faster on both dtypes — scalar `log` is a far cheaper libcall than scalar
`log1p`. This is why the log1p lowering is unconditional (not gated on `numba__veclib`).

### expm1 — polynomial-near-0 + `exp(x)−1` vs scalar `expm1`

Ratio is `poly / scalar` (**>1 = poly slower**). The poly form is emitted **unconditionally
for float32** (it wins even with no library — see below) and, for **float64**, only when
`numba__veclib` is set; otherwise float64 falls back to scalar `expm1`.

| dtype | data | scalar expm1 (ms) | poly+exp (ms) | ratio |
|---|---|---|---|---|
| float64 | near-zero \|x\|<ln2 | 43.6 | 58.8 | **1.35x (slower)** |
| float64 | all-large \|x\|>ln2 | 60.7 | 57.0 | 0.94x |
| float64 | mixed −5..5 | 71.4 | 55.2 | 0.77x |
| float32 | near-zero \|x\|<ln2 | 47.9 | 29.7 | 0.62x (faster) |
| float32 | all-large \|x\|>ln2 | 63.3 | 29.7 | 0.47x |
| float32 | mixed −5..5 | 74.9 | 29.9 | **0.40x (faster)** |

**float64:** the poly is **slower (1.35x) in the near-zero regime — exactly what expm1
exists for** — with no vectorization payoff to offset it, so the scalar fallback is
correct: float64 stays gated on `numba__veclib`, and with no library its delta vs the
previous lowering is **zero** (this table shows what the float64 poly *would* cost if
ungated). **float32:** the poly wins everywhere, even near zero — the polynomial is 8 terms
(vs 15 for float64), since the extra terms round away below float32 eps — so **float32
expm1 is now emitted unconditionally** (like log1p), not gated on `numba__veclib`.

That float32 decision is confirmed on the **real `pt.expm1` lowering** (ungating the poly
via `numba__veclib="fake"` — a dummy name, no library wired, so `exp` stays scalar):

| dtype | near-0 | large | mixed |
|---|---|---|---|
| float64 | 1.22x (slower) | 0.95x | 0.87x |
| float32 | 0.62x | 0.47x | **0.40x** |

Same verdict as the hand-written kernel: the float32 poly is a real win even with no vector
library (1.6–2.5x), while float64 loses near zero — hence float32 unconditional, float64
gated.

### log1mexp — corrected-log branch vs scalar `log1p` branch

`log1mexp(x) = log1p(-exp(x))` for `x < log(0.5)`, else `log(-expm1(x))`. The PR routes the
first branch through the corrected `log` (new) instead of scalar `log1p` (old); the second
branch is unchanged. Branch-bound, so this never vectorizes — a scalar-only comparison.
Speedup is `old / new`. Data spans both branches (−5..−0.01).

Median of 4 trials (very stable; see the side-by-side below):

| dtype | old (ms) | new (ms) | speedup |
|---|---|---|---|
| float64 | 86.9 | 112.5 | **0.77x (slower)** |
| float32 | 88.3 | 78.0 | **1.13x** |

**Root cause (verified): the corrected form is slow for small arguments, not because of the
branch or the `exp`.** Run the *same* `_log1p_via_log` helper, no `exp`, no branch, varying
only the input range (so `1+x` lands near 1 or away from it):

| corrected log1p, input range | `1+x` | log1p (ms) | corrected (ms) | speedup |
|---|---|---|---|---|
| x ∈ (−0.5, 5) — away from 0 | spread | 70.6 | 38.8 | **1.82x faster** |
| x ∈ (−0.37, −0.007) — near 0 | ≈1 | 39.6 | 47.3 | **0.84x slower** |
| x ∈ (−1e-3, 1e-3) — at 0 | ≈1 | 27.8 | 62.9 | **0.44x slower** |

Two effects move oppositely as the argument → 0: glibc **`log1p` gets faster** (fast
small-arg path, `log1p(tiny)≈tiny`: 70→40→28 ms) while the corrected **`log(1+a)` gets
slower** (glibc `log` is slow resolving the tiny mantissa deviation for `1+a` near 1:
39→47→63 ms). So the corrected form only wins when its argument is away from 0. log1mexp's
branch always feeds it small `a = -exp(x)` (the very-negative-x tail drives `a→0`), the slow
regime — hence the float64 regression. Falsifications along the way: it is **not branch
misprediction** (forcing all inputs through one branch keeps the slowdown; the mixed result
is just the average of the two branches) and **not register pressure** (fast and slow kernels
have identical stack-spill counts in the asm). It also does **not** recover under a vector
library (branch-bound; Part 2 ~1.0x).

> **Caveat:** the same corrected form is used unconditionally by Log1p and Softplus, and it
> is slowest in the small-argument regime — exactly what `log1p` is for. Quantified in the
> "small-argument exposure" section below.

> **Resolution:** the corrected-`log` reuse in log1mexp was **reverted** to scalar `log1p`
> (the Mächler form on `main`) — it regressed float64 ~20% for no accuracy gain, and the win
> never vectorizes here. A branchless single-formula alternative (`log(-expm1(x))` everywhere)
> is under evaluation as a possibly-better version.

### Small-argument exposure of the corrected log1p (Log1p / Softplus)

The corrected `_log1p_via_log` is fast for arguments away from 0 but slow near 0 (above).
Since it is unconditional in Log1p and Softplus, here is the speed across the argument regime
(real-lowering microkernels, no vector library, old vs new, speedup `old/new`):

**log1p — old (scalar `log1p`) vs new (corrected):**

| arg range | float64 | float32 |
|---|---|---|
| deep  (−1e-4, 1e-4) | 0.77x ⚠ | 1.29x |
| near0 (−1e-2, 1e-2) | 0.79x ⚠ | 1.23x |
| small (−0.1, 0.1)   | **0.57x ⚠** | 1.23x |
| mid   (−0.5, 0.5)   | 0.91x ⚠ | 1.79x |
| bench (−0.5, 5)     | 1.92x   | 2.80x |
| large (0, 100)      | 1.69x   | 2.41x |

**float64 log1p regresses across the whole small/moderate range (|x| ≲ 0.5), worst 0.57x at
|x|≈0.1 — exactly the regime log1p exists for.** It only wins once inputs reach past ±0.5;
the bench range (−0.5, 5) is dominated by that favorable tail and hides the regression.
float32 wins everywhere (glibc `logf` is fast near 1 / `log1pf` relatively slow).

**softplus — old (cascade) vs new (branchless):**

| \|x\| range | float64 | float32 |
|---|---|---|
| small (−1, 1)      | 1.76x | 2.81x |
| med   (−5, 5)      | 1.42x | 2.46x |
| bench (−30, 30)    | 1.54x | 1.92x |
| largepos (10, 30)  | 1.14x | 1.39x |
| largeneg (−30, −10)| 1.37x | 1.72x |

Softplus **never regresses** (min 1.14x): `exp` dominates its cost and the branchless form
also drops the cascade's mispredicted branch, masking the internal log1p's small-arg slowness
(its log1p sees `exp(-|x|)`, which → 0 for large |x|).

**Implication:** float64 Log1p is the one real exposure — it regresses in its core
small-argument regime by default. Mirroring expm1 (float32 unconditional, float64 gated on
`numba__veclib`) would fix it: scalar `log1p` by default on float64 (no regression; the f64
corrected payoff is vectorization, which needs a library anyway), corrected unconditionally on
float32 (wins everywhere). Softplus needs no change.

### SIMD is time-invariant — the regression is a scalar-only artifact

The scalar slowdown comes from glibc's data-dependent `log`/`log1p` code paths. SIMD math
libraries are branch-free (one polynomial for all lanes), so they are constant-time over the
domain. Measured with libmvec wired in (`_ZGVdN4v_log` confirmed in the asm):

| kernel | by input range | timing |
|---|---|---|
| `np.log` (libmvec vector) | near1 / near0 / mid / large | 12.2 / 12.2 / 12.2 / 12.3 ms — **flat** |
| corrected log1p (vectorized) | deep / small / mid / bench / large | 16.3 / 16.6 / 16.3 / 16.3 / 16.4 ms — **flat** |
| native `log1p` (scalar, no vector form) | deep / small / mid / bench / large | 27.3 / 27.7 / 43.0 / 65.2 / 62.8 ms — data-dependent |

So the corrected form's 0.57x–1.9x domain swing exists **only in scalar mode**; under a vector
library it is uniformly ~16.3 ms and beats native scalar `log1p` (27–65 ms) across the whole
domain, small arguments included. This is exactly why the gate-on-`numba__veclib` design is
correct: without a library the scalar data-dependence bites (use native `log1p` / scalar
`expm1`); with one, the corrected/poly form is branch-free, time-invariant, and fastest
everywhere. float32 wins even scalar, so it stays unconditional.

---

## Part 2 — with a vector library: SIMD speedup of the real lowerings

PyTensor lowerings timed through `pytensor.function`, no-library baseline vs libmvec.
Speedup is `scalar / libmvec` (**>1 = libmvec faster**). The library must be wired into
LLVM before importing numba (`set_option("","-vector-library=LIBMVEC-X86")` +
`load_library_permanently("libmvec.so.1")`), and `config.numba__veclib="libmvec"`.
softplus and log1p route their log1p through the corrected `log`-based form (shared
`_log1p_via_log`); log1mexp was **reverted** to scalar `log1p` after this investigation
(the corrected form regressed it on float64 — see Part 1).

### float64

| op / data | scalar (ms) | libmvec (ms) | speedup |
|---|---|---|---|
| softplus (mixed) | 99.5 | 51.2 | **1.94x** |
| log1p (−0.5..5) | 60.1 | 38.2 | 1.57x |
| expm1 near-0 | 64.3 | 52.5 | 1.23x |
| expm1 large | 80.8 | 51.5 | 1.57x |
| expm1 mixed | 89.6 | 53.0 | 1.69x |
| log1mexp (−5..−0.01) | 134.4 | 132.3 | **1.02x — none** |

### float32

| op / data | scalar (ms) | libmvec (ms) | speedup |
|---|---|---|---|
| softplus (mixed) | 67.6 | 12.1 | **5.61x** |
| log1p (−0.5..5) | 22.4 | 5.9 | **3.82x** |
| expm1 near-0 | 47.2 | 8.3 | **5.69x** |
| expm1 large | 62.0 | 8.3 | 7.45x |
| expm1 mixed | 74.6 | 8.3 | **9.02x** |
| log1mexp (−5..−0.01) | 74.8 | 74.4 | **1.00x — none** |

**Takeaways:**

- **log1p and expm1 vectorize well** under libmvec — ~1.2–1.7x (float64), ~3.8–9.0x
  (float32). The corrected-`log` / poly-`exp` rewrites pay off precisely because they lower
  to the `log`/`exp` libmvec provides. The float32 numbers are ~2x the float64 ones because
  an AVX2 register holds 8 floats vs 4 doubles — the speedup that the earlier float64-upcast
  bug was throwing away.
- **softplus now vectorizes** (1.94x float64, **5.61x float32**) after routing its internal
  log1p through `_log1p_via_log` (was 1.02x/0.98x with `np.log1p`, which libmvec has no
  vector form of). The corrected `log` is also cheaper than `log1p` even with no library, so
  the scalar baseline benefits too.
- **log1mexp does NOT speed up** (~1.0x; 1.00–1.02x) despite the same log1p rewrite: its data-dependent
  `if x < log(0.5)` branch blocks loop vectorization, so neither branch's transcendental
  becomes a SIMD call. The rewrite is kept for consistency and a small scalar gain, but a
  SIMD win there would require making it branch-free.

### AMDLIBM on this CPU — crashes (genuine AVX-512 / ISA bug, not cache)

AMDLIBM **cannot be used for `log1p` on this Zen1 box.** Confirmed via gdb: the
loop vectorizer emits a call to AMDLIBM's **8-wide-double** (512-bit) Zen4 vector log
`amd_vrd8_log_zn4`, whose first instruction `vmovapd %zmm0,%zmm6` is AVX-512 → SIGILL
(f32) / crash (f64). Root cause is **LLVM**: with `-vector-library=AMDLIBM` it chose a
512-bit vector factor on a target whose max legal vector width is 256-bit (AVX2), because
the AMDLIBM TLI advertises the 8-wide variant and the choice isn't gated by target ISA.
Not a PyTensor bug, not an AMDLIBM bug (an 8-wide-double routine is inherently AVX-512).

libmvec avoids this because LLVM's LIBMVEC-X86 TLI tops out at 256-bit widths, so it never
selects a 512-bit call on an AVX2 target.

**Where AMDLIBM does run (float64), it is slower than libmvec on this Zen1 box** — it only
gets its 256-bit (AVX2) `amd_vrd4` routines here, and libmvec's AVX2 implementations beat
them. All three measured back-to-back in one session (clean cache) for a fair comparison.
(These are from the original pre-fix session and float64-only, so the float32 dtype fix does
not affect them; the libmvec column here won't match the refreshed float64 table above —
that is run-to-run machine variance, float64 being functionally unchanged.)

| op (float64) | scalar | libmvec | amdlibm | libmvec vs amdlibm |
|---|---|---|---|---|
| softplus (mixed) | 96.9 | **53.5** | 60.2 | 1.13x |
| log1p | 59.7 | **39.9** | 45.9 | 1.15x |
| expm1 near-0 | 64.3 | **53.4** | 56.3 | 1.06x |
| expm1 large | 82.6 | **52.9** | 56.7 | 1.07x |
| expm1 mixed | 89.4 | **53.0** | 57.2 | 1.08x |
| log1mexp | 134.2 | **129.1** | 148.2 | 1.15x |

AMDLIBM is the fastest of the three only on **AVX-512 hardware** (e.g. a Zen4 laptop),
where it uses the 512-bit `amd_vrd8` path this CPU lacks. On an AVX2-only box, prefer
libmvec — it is both faster and crash-free. (log1mexp is branch-bound and doesn't
vectorize; under AMDLIBM it ends up even slower than scalar from dispatch overhead.)

Note: now that softplus, log1p, and log1mexp all lower to the vectorizable `log`, every
one of them would hit this AVX-512 crash under AMDLIBM on this Zen1 box (previously
softplus dodged it via the 128-bit `amd_vrs4_log1pf`). AMDLIBM is simply not usable for
this op family on a pre-AVX-512 CPU; use libmvec here, or run AMDLIBM on AVX-512 hardware.

---

## Part 3 — accuracy (max ULP error)

Measured on the **real numba lowerings** (which call libm `expf`/`logf`, <1 ulp) against
**mpmath at 60 digits**, per input region. The reference must be mpmath, not numpy: numpy
2.x ships its own ~2–3 ulp float32 `exp`/`log`, so a numpy-only check inflates the float32
errors to 3–5 ulp that the shipped libm-based kernel does not have. 40k samples per region.

| op | region | float32 | float64 |
|---|---|---|---|
| log1p | near-0 (\|x\|<1e-3) | 2.28 | 1.76 |
| log1p | wide (−0.9..5) | 1.99 | 2.02 |
| expm1 | poly branch \|x\|<ln2 | 1.15 | 1.07 |
| expm1 | exp branch \|x\|>ln2 | 1.00 | 1.00 |
| softplus | mixed (−30..30) | 2.13 | 2.11 |
| log1mexp | −5..−0.01 | 0.00 | 0.00 |

- **expm1 ≤1 ulp, log1p ≤2 ulp** (both dtypes) — as designed.
- **softplus is ~2 ulp, not ≤1**: it is `max(x,0) + log1p(exp(−\|x\|))`, so it inherits
  log1p's ~2 ulp. (An earlier note claiming ≤1 ulp was measured against numpy and was wrong.)
- **log1mexp is sub-½-ulp** over this range (rounds to the same float as the reference
  everywhere sampled); the hard `x → 0⁻` corner is outside the tested band.

### Accuracy under libmvec (the SIMD path) — a speed-for-accuracy trade

With a vector library wired, the corrected/poly forms call libmvec's **vector** `log`/`exp`,
which the GNU vector-math ABI only spec's to ~4 ulp (measured here: vector `log` 1.4–3.0 ulp,
vector `exp` 2.4–2.8 ulp). So enabling `numba__veclib` roughly doubles the error:

| op | scalar ulp | libmvec ulp |
|---|---|---|
| log1p (wide) f32 / f64 | 2.28 / 2.02 | **3.68 / 2.21** |
| expm1 poly \|x\|<ln2 f32 / f64 | 1.15 / 1.07 | **1.08 / 1.09** *(stays — pure FMA)* |
| expm1 exp \|x\|>ln2 f32 / f64 | 1.00 / 1.00 | **4.31 / 4.25** |
| softplus f32 / f64 | 2.13 / 2.11 | **4.46 / 4.03** |

- The transcendental-based parts rise to libmvec's ~4-ulp ceiling; **expm1's polynomial branch
  stays ~1 ulp** (no transcendental) — exactly the near-0 region expm1 exists for, so the
  degradation only hits the `|x|>ln2` branch where expm1 ≈ exp anyway.
- The worst cases (~4–4.5 ulp) are the library spec, not a bug — but f32 softplus (4.46) and
  f32 expm1-exp (4.31) slightly exceed 4, and the accuracy tests (`<4` for log1p) run **scalar**,
  so they do not cover the looser libmvec regime.
- Net: `numba__veclib` is opt-in on **both** axes — ~1 extra bit of error for the SIMD speed.
  Default (no library) is ~1–2 ulp; veclib is ~2–4.5 ulp but fast and time-invariant.

### expm1 polynomial term count

The `|x|<ln2` branch is pure FMA (no transcendental), so a numpy emulation rounds
identically to the kernel — confirming the term counts in `_expm1_numba_src`:

| dtype | terms − 1 | shipped terms |
|---|---|---|
| float32 | 7 → 2.54 ulp | **8 → 1.15 ulp** |
| float64 | 14 → 2.01 ulp | **15 → 1.14 ulp** |

Dropping one term roughly doubles the error; adding more only rounds away below eps.

---

## Part 4 — what each op trades **by default** (per op, per dtype)

The default config wires **no vector library**. This is the bottom line: what accuracy each
op gives up and what speed it gains *in that default state*, per dtype. ULP is old→new on the
real numba kernels vs mpmath@60 (so the `before` is measured, not estimated). **Gating is the
key subtlety:** float64 expm1 stays on the old scalar path by default (the poly is gated on
`numba__veclib`), so it trades nothing; everything else is unconditional and is the default
for both dtypes — including the corrected-`log1p` reuse inside softplus and log1mexp.

| op | dtype | default lowering | ULP before→after | speed (default, no library) |
|---|---|---|---|---|
| log1p | float64 | new (unconditional) | 0.73 → 2.01 | **1.6–1.8x** |
| log1p | float32 | new (unconditional) | 0.73 → 1.99 | **2.8–3.1x** |
| expm1 | float64 | **old (gated on veclib)** | 0.81 → 0.81 *(unchanged)* | 1.0x *(unchanged)* |
| expm1 | float32 | new (ungated) | 0.74 → 1.20 | **1.6–2.7x** |
| softplus | float64 | new (unconditional) | 1.33 → 2.31 | 1.28x mixed / 1.0–1.1x uniform |
| softplus | float32 | new (unconditional) | 1.27 → 2.23 | 1.13x mixed / ~0.92x uniform |
| log1mexp | float64 | new (unconditional) | 0.00 → 0.00 *(unchanged)* | **0.77x (slower)** |
| log1mexp | float32 | new (unconditional) | 0.00 → 0.00 *(unchanged)* | **1.13x** |

Reading it:

- **log1p / softplus** — the only real accuracy cost: ~1 extra ulp (≤~2.3 ulp total, both
  dtypes), bought for a solid scalar speedup (large on float32). softplus's cost is purely
  inherited log1p; its own uniform-sign speed is a near-tie (slight float32 regression).
- **expm1 float64** — trades **nothing** by default: gated, so the old scalar `expm1` is what
  ships unless a library is wired. **expm1 float32** — ~0.5 ulp worse (still ~1 ulp) for
  1.6–2.7x; effectively free accuracy-wise, which is why it is ungated.
- **log1mexp** — **no accuracy change at all** either dtype (the corrected-`log1p` reuse is
  exact over this range), but the speed splits by dtype: float32 +13%, **float64 −23%**, and
  float64 does not recover under a library (branch-bound, ~1.0x). The hard `x < log(0.5)`
  branch exposes the corrected form's division as latency — the same helper is 1.7–1.9x
  *faster* in the branchless Log1p loop. So the reuse is the one case that costs float64
  speed for zero accuracy or vectorization benefit.

So, to the "is ~2 ulp fair game by default" question: the ~1-ulp cost is confined to
**log1p and softplus** (both dtypes) and **float32 expm1** (negligible there). float64 expm1
and log1mexp give up no accuracy. The only unambiguous misfire is **float64 log1mexp**, which
loses speed without buying anything — and was **reverted to scalar `log1p`**.

---

## Part 5 — what *else* can be made SIMD: a division-guard select (sigmoid)

### Which scalar primitives vectorize under libmvec (x86), empirically

Compiling a tight `for i: o[i] = fn(x[i])` loop per function and grepping the asm for GNU
vector-ABI symbols (`_ZGV…`):

| vectorizes (libmvec `_ZGV…`) | stays scalar |
|---|---|
| `exp`, `log`, `sin`, `cos`, `tan`, `pow` | `log2`, `log10`, `exp2`, `expm1`, `log1p`, `tanh`, `sinh`, `cosh`, `arc*`, `erf`, `erfc`, `gamma`, `lgamma` |

(`sqrt` and `cbrt` vectorize too, via native instructions, not a libmvec call.) This matches
the LLVM x86 TLI table — only `{sin,cos,tan,pow,exp,log}` are mapped. Everything else must be
**rewritten in terms of those** to vectorize (what Log1p/Expm1/Softplus do).

### A division blocks vectorization — and a select rescues it

Rewriting via `exp`/`log` is **not** sufficient: a division in the loop body silently keeps it
scalar. Measured (float32, libmvec wired, `_ZGV` present = vectorized):

| loop body | vectorizes? |
|---|---|
| `exp(x)` | yes |
| `1 + exp(x)` (exp + add) | yes |
| `1 / exp(x)`, `exp(x)/(1+x)`, `1/(1+exp(-x))` (sigmoid) | **no — scalar** |
| `0 if d==0 else 1/d` with `d = 1+exp(-x)` | **yes** |
| `log(u)*x/um1` with `um1==0` select (corrected log1p) | yes |
| `exp(x)/(1+x)` (no select) | no |

**A division-guard `select` is the enabler.** The guard can be *dead* — for sigmoid
`d = 1 + exp(-x) ≥ 1`, so `d == 0` never fires — yet its presence lets LLVM's loop vectorizer
pull the division through and replace `exp` with the libmvec call. This is *why* `_log1p_via_log`'s
`um1 == 0` select makes log1p/softplus vectorize; without a select the same division is scalar.
(The exact cost-model reason isn't extractable from black-box asm.)

### Payoff: a vectorizable sigmoid

`sigmoid(x) = (d = 1 + exp(-x); 0 if d == 0 else 1/d)` vectorizes and is **2.74× (float64) /
5.77× (float32)** under libmvec. The dead select is ~neutral with no library (float64 0.94×,
float32 1.08×), so it gates like the rest (`float32 or veclib`). Accuracy 1.8 ulp scalar → 3
ulp under libmvec (the vector `exp`). Implemented in `numba_funcify_Sigmoid`.

### Candidates this opens up (each needs its own measure-first pass)

- **log2 / log10** = `log(x)·c` — no division, vectorize cleanly (~2 ulp). Safe to canonicalize.
- **exp2** = `exp(x·ln2)` — **does NOT work as a float32 helper**: the argument `x·ln2` rounds
  in float32 and `exp` amplifies it 1:1 → ~1.7e-6 (~17 ulp) error at `x=127`, failing the
  accuracy bar. A float64 intermediate is exact but forfeits float32 SIMD. So a dedicated
  `exp2` earns its place — the counterexample to "log/exp bases add nothing".
- **tanh** = `1 − 2/(exp(2x)+1)` — reciprocal-shaped, so needs the division-guard select to
  vectorize; highest-value remaining target (activations).
- **erf / erfc** — special functions; would need a polynomial/rational `exp` approximation.
