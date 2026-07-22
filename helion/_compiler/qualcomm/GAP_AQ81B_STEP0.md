A-Q8.1b STEP 0 -- PATH_FAST CONTRACT AUDIT (READ-ONLY / PRECOMPILE)
===================================================================
Worker-A (compiler emitter track), from ddbde32b. Low-priority PARALLEL audit;
does not touch the A-Q8.1a PATH_SLOW assets, does not board, registers no
numerics status, claims no fast numerical pass.

PRIMARY QUESTION (work order point 4): does a REAL region-lowered PATH_FAST
partial emitter already exist?

ANSWER: **No.** It is a gap. This report freezes where the chain currently falls,
what lowering must be added, and -- via a precompile of the mode-10 HVX
REFERENCE (not a compiler artifact) -- that the disassembly hard gate is
achievable. Per point 4 the implementation is NOT done here; it is proposed.

1. THE GAP, TRACED ON THE REAL CHAIN
-------------------------------------
`@helion.kernel matmul_u8_i8` -> matmul-region recognition -> internal
`q8_partial_i32` target -> requested `path=fast` lands in
`c_ast_walker._emit_q8_partial_region_c(name=_helion_matmul_u8_i8, m=1, n=128,
k=512, path='fast')` and raises:

```
BackendUnsupported: q8_partial target: path 'fast' is not wired yet
                    (A-Q8.1a is slow; the vrmpy fast path is A-Q8.1b)
```

So the compiler emits NOTHING for a region-lowered fast partial today. The two
things that MUST NOT be mistaken for it (work order point 3):

* **mode-10 `q8_partial.KERNEL_HVX_C`** (symbol `q8_partial_hvx`) -- a fixed C
  literal on the quantized-dispatch path, not region-lowered;
* **`matmul_region_codegen.emit_microkernel_matmul_region_c`** -- a real region
  vrmpy microkernel, but it writes the MERGED `[M,N]` result (`out+mm*N`), not
  the partial `[M,D,N]`.

Neither is the compiler-generated PATH_FAST partial.

2. WHAT LOWERING MUST BE ADDED (PROPOSED, NOT IMPLEMENTED HERE)
---------------------------------------------------------------
Mirror the slow design exactly:

* a shared generator `q8_partial_emit.partial_hvx_compute_c(symbol)` producing
  the partial HVX compute kernel, **byte-identical to `q8_partial.KERNEL_HVX_C`**
  (gated by a test, as slow is gated against `KERNEL_SLOW_C`), parametrized only
  by the entry symbol;
* wire the `path == PATH_FAST` branch of `_emit_q8_partial_region_c` to call it
  with the region-derived symbol;
* the device bridge is already ready: `device_jit.build_q8_partial` threads
  `lowering_path`, and the adapter is path-independent (marshalling only), so no
  bridge change is needed. The fast artifact reuses the same mode-256 hpk_check
  adapter and the same full-HPK1 ABI.

3. INCLUDE / extern "C" HAZARD (work order point 7)
----------------------------------------------------
`KERNEL_HVX_C` begins with `#include <hexagon_types.h>` / `<hexagon_protos.h>` /
`<string.h>`. The slow build wraps the compute source in `extern "C" { ... }`
(`q8_partial_device.kernel_cpp`) so its symbol is unmangled. Wrapping a source
that begins with `#include` would pull those C++ headers INTO the `extern "C"`
scope -- a real defect, not merely ugly. The fast `kernel_cpp` MUST hoist the
HVX includes ABOVE the `extern "C"` block and wrap only the function body. A
structural host test (below) pins this so it cannot be reintroduced by relying on
"it compiled once".

4. PRECOMPILE FEASIBILITY -- THE mode-10 HVX REFERENCE (NOT A COMPILER ARTIFACT)
--------------------------------------------------------------------------------
To de-risk the future emitter and ground the proposed disassembly fields, the
EXISTING mode-10 HVX reference (`q8_partial.KERNEL_HVX_C`, symbol
`q8_partial_hvx`) was cross-compiled for v73 and disassembled. This is the
byte-identical target the future region-lowered fast must reproduce; it is
labelled a reference, never presented as compiler-generated. Frozen in
`test/qualcomm_aq81b_audit/hvx_reference_precompile.json`.

Compute body (82 instr lines) counts:

```
vrmpy 4   vmem 6   qf32 0   sfadd 0   sfmpy 0   call 0   mpyi 4
```

Against the work order's hard gate:

* **vrmpy > 0** -- yes, 4 (the K-block dot via `Q6_Vw_vrmpyacc_VwVubVb`);
* **qf32 / fp32 arithmetic == 0** -- yes (`qf32`/`sfadd`/`sfmpy` all 0); integer
  throughout;
* **no call to a slow/fast_fake symbol** -- yes, no `call` in the body;
* **no scalar K-dot degeneration** -- yes: the K-reduction is `vrmpy`, not a
  scalar `for kk: acc += a*w` loop. NOTE the 4 `mpyi` are ADDRESS/stride
  arithmetic (computing `m*K`, tile/K-block offsets), not an inner product -- so
  the anti-degeneration signal is "vrmpy>0 and no scalar accumulation loop", NOT
  "mpyi==0". A naive `mpyi==0` gate would false-reject legal address math;
* **output int32 [M,D,N]** -- the reference writes `out[(m*D+d)*N + ...]` as int32
  vectors; layout stays Q8X4X2 K-block v1 (it reads the packed body by the same
  closed-form addressing).

Conclusion: the hard gate is achievable; nothing about qf32/scalar-fallback
blocks a region-lowered fast partial once the emitter is wired.

5. PROPOSED manifest `disassembly` FIELDS (for Worker-B to freeze later)
------------------------------------------------------------------------
```
"disassembly": {
    "vrmpy":  <int > 0>,          # the K-block dot; hard gate vrmpy > 0
    "vmem":   <int > 0>,          # vector load/store present
    "qf32":   0,                  # hard gate == 0 (no qf32 arithmetic)
    "sfadd":  0, "sfmpy": 0,      # hard gate == 0 (no IEEE fp vector math)
    "call":   0,                  # hard gate == 0 (no slow/fast_fake trampoline)
    "scalar_kdot_loops": 0        # hard gate == 0 (no scalar inner-product K-loop;
                                  #   distinct from address `mpyi`, which is allowed)
}
```
These are a PROPOSAL; Worker-B freezes the judge once A-Q8.1b produces the real
region-lowered fast manifest with actual counts.

6. BUILD IDENTITY EXPECTATION
------------------------------
The fast artifact's build id MUST differ from the delivered slow id
`72575b673d1b6eb6888b62ef4152e108`, and the difference must come from PATH and
SOURCE and SPEC, never from case/shape/input: `lowering_path` flips slow->fast in
`Q8PartialLaunchSpec.build_canonical` (already in the id), and the compute source
(`kernel_sha`) changes (scalar body -> HVX body). The A-Q8.1a.1 identity contract
already guarantees path is in the id; the fast build simply exercises it.

7. WHAT STEP 0 DELIVERS / DOES NOT
-----------------------------------
Delivers: this report; the frozen reference precompile evidence
(`hvx_reference_precompile.json`); the proposed `disassembly` fields; host guard
tests pinning the gap and the include hazard. Does NOT: wire the fast emitter,
board anything, register a numerics status, touch the slow manifests, or claim
any fast numerical result. Implementation is A-Q8.1b proper, a later commit, and
only after Worker-B's PATH_SLOW silicon acceptance is green (if slow fails, this
audit pauses and the slow fix takes priority).
