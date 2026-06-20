# Expose LLVM's vector-library (TLI veclib) so numba can use libmvec/SLEEF

Disclaimer: I have been hacking around dangerously on llvmlite/numba codegen internals, and may be doing a complete xy problem! I'm certainly out of my area of expertise.

Since llvmlite 0.45 / numba 0.62 SVML no longer works (`USING_SVML` is `False`), so every `exp`/`log`/`sin`/`cos` in a numba kernel lowers to a scalar call, one element at a time.

In reply to very well crafted bot prompts /s, the bots tell me that LLVM already has the general mechanism SVML was just one case of: TargetLibraryInfo's vector library (`-fveclib=` in clang, enum `LIBMVEC-X86`/`SLEEFGNUABI`/`AMDLIBM`/…). On glibc-Linux libmvec is already on the machine and clang's `-fveclib=libmvec` autovectorizes `exp` & co straight to it.

Hijacking the way numba wires SVML (`set_option('SVML', '-vector-library=SVML')` in `numba/__init__.py`), these two lines before importing numba give a stock njit'd `exp` loop a real `_ZGVdN4v_exp` libmvec call (runs, max abs err vs `np.exp` 1.8e-15):

```python
import llvmlite.binding as llvm
llvm.set_option("x", "-vector-library=LIBMVEC-X86")   # "LIBMVEC" on LLVM 21+
llvm.load_library_permanently("libmvec.so.1")
```

Question: could numba set `-vector-library` to `LIBMVEC-X86` (or `SLEEF`) and load the lib when `not USING_SVML` and a compatible one is found, the same way it already does for SVML? Unlike SVML it needs no Intel runtime and no patched LLVM. (The enum string is version-dependent: `LIBMVEC-X86` ≤ LLVM 20, renamed `LIBMVEC` from 21.)

Best regards!
