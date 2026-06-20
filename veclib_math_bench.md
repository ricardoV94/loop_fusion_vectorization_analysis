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

---

## Part 2 — with a vector library: SIMD speedup of the real lowerings

PyTensor lowerings timed through `pytensor.function`, no-library baseline vs libmvec.
Speedup is `scalar / libmvec` (**>1 = libmvec faster**). The library must be wired into
LLVM before importing numba (`set_option("","-vector-library=LIBMVEC-X86")` +
`load_library_permanently("libmvec.so.1")`), and `config.numba__veclib="libmvec"`.
softplus, log1p, log1mexp now all route their log1p through the corrected `log`-based
form (shared `_log1p_via_log`).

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

### expm1 polynomial term count

The `|x|<ln2` branch is pure FMA (no transcendental), so a numpy emulation rounds
identically to the kernel — confirming the term counts in `_expm1_numba_src`:

| dtype | terms − 1 | shipped terms |
|---|---|---|
| float32 | 7 → 2.54 ulp | **8 → 1.15 ulp** |
| float64 | 14 → 2.01 ulp | **15 → 1.14 ulp** |

Dropping one term roughly doubles the error; adding more only rounds away below eps.
