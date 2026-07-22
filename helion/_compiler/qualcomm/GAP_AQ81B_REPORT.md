A-Q8.1b -- PATH_FAST (HVX vrmpy) int8 PARTIAL: EMITTER + DISASSEMBLY GATE
=========================================================================
Worker-A (compiler emitter track), from 4c6fcda3. Wires the gap Step 0 found.
No board, no numerics status, no fast numerical claim -- Worker-B judges the
partial bit-exact on silicon (T4). The A-Q8.1a PATH_SLOW artifact is unchanged.

1. THE FAST PARTIAL IS NOW REGION-LOWERED
------------------------------------------
The real chain -- `@helion.kernel matmul_u8_i8` -> matmul-region recognition ->
internal `q8_partial_i32` target -> requested `path=fast` -- now emits the HVX
vrmpy partial compute kernel from `_emit_q8_partial_region_c`, symbol
`_hexkl_q8_partial_helion_matmul_u8_i8`. Nothing hand-written substitutes: the
compute source is the shared generator `q8_partial_emit.partial_hvx_compute_c`,
which reuses `q8_partial.KERNEL_HVX_C` (mode 10's frozen literal) VERBATIM with
only the entry symbol renamed -- a test asserts
`partial_hvx_compute_c("q8_partial_hvx") == KERNEL_HVX_C`, so it cannot drift.

2. THE #include / extern "C" HAZARD IS FIXED (Step 0 point 7)
-------------------------------------------------------------
The HVX source leads with `#include <hexagon_types.h>` etc. `kernel_cpp` now
HOISTS every `#include` ABOVE the `extern "C"` block and wraps only the body, so
the C++ headers are never pulled into `extern "C"` scope. The SLOW body has no
includes, so hoisting is a no-op there and its bytes -- hence the delivered slow
build id `72575b673d1b6eb6888b62ef4152e108` -- do NOT move (verified).

3. v73 DISASSEMBLY HARD GATE -- PASS (compiler-generated object)
----------------------------------------------------------------
The compiler-generated fast object was cross-compiled for v73 and its compute
symbol disassembled (frozen in `test/qualcomm_aq81b_audit/fast_compiler_generated.json`):

```
vrmpy 4   vmem 6   qf32 0   sfadd 0   sfmpy 0   call 0   (mpyi 4 = address math)
```

* **vrmpy > 0** -- 4 (the K-block dot via `Q6_Vw_vrmpyacc_VwVubVb`);
* **vector load/store present** -- `vmem` 6 (`vmemu` unaligned);
* **qf32 / IEEE-fp arithmetic == 0** -- `qf32`/`sfadd`/`sfmpy` all 0; integer path;
* **no call to a slow/fast_fake symbol** -- `call` 0; the K-reduction is inline
  vrmpy;
* **no scalar K-dot degeneration** -- the reduction is `vrmpy`, not a scalar
  `for kk: acc += a*w` loop; the 4 `mpyi` are ADDRESS/stride arithmetic, so the
  anti-degeneration signal is "vrmpy>0 and no scalar accumulation loop", not
  "mpyi==0";
* **output int32 `[M,D,N]`**, packed layout Q8X4X2 K-block v1 -- unchanged from
  slow (same closed-form body addressing, K-blocks kept apart).

4. BUILD IDENTITY -- FAST IS A DISTINCT ARTIFACT
-------------------------------------------------
```
slow  build_id 72575b673d1b6eb6888b62ef4152e108   (delivered A-Q8.1a, unchanged)
fast  build_id 8c440af7518f8956b9afe19b1e16c7dd
```
The difference comes from PATH + SOURCE + SPEC, never from case/shape/input:
`lowering_path` flips slow->fast in the LaunchSpec build canonical, and the
generated source changes (scalar body -> HVX body). All three fast shapes
(S0/S1/S2) share the one fast build id (shape-agnostic), exactly as slow does.

5. PROPOSED manifest `disassembly` FIELDS (for Worker-B to freeze)
------------------------------------------------------------------
```
"disassembly": { "vrmpy": 4, "vmem": 6, "qf32": 0, "sfadd": 0, "sfmpy": 0,
                 "call": 0, "scalar_kdot_loops": 0 }
```
Hard gate: `vrmpy > 0`, `vmem > 0`, `qf32 == sfadd == sfmpy == 0`, `call == 0`,
`scalar_kdot_loops == 0`. These are a PROPOSAL grounded in the real object; the
six committed fast manifests are DEFERRED until Worker-B freezes the disassembly
judge, so A does not guess the final field names.

6. WHAT A-Q8.1b DELIVERS / DOES NOT
------------------------------------
Delivers: the region-lowered fast emitter, the include-hoisting fix, the
compiler-generated fast disassembly evidence, the fast build id, host guards
(byte-identical gate, region emit, include hoisting, build-id separation,
disassembly hard gate). Does NOT: board the fast kernel, register a numerics
status, emit the six fast manifests (deferred), or claim any fast numerical
result. The int32 partial is bit-exact ONLY once Worker-B's independent ruler
says so on v73 -- the same integer bit-exact gate as slow, no envelope.

7. CONVERGENCE
---------------
Per the Tech Lead's order, PATH_FAST silicon acceptance runs AFTER Worker-B's
PATH_SLOW T4 is green. If the slow acceptance surfaces a compiler defect, A-Q8.1b
pauses and the slow fix takes priority (the fast emitter shares the slow body's
layout addressing, so a slow addressing bug would implicate fast too).
