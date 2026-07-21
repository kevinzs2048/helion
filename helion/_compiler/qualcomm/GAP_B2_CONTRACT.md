GAP-B2.0 -- THE THREE LOWERING PATHS, AND WHAT PATH_FAST ASKS THE HARDWARE FOR
==============================================================================
branch qualcomm-compiler-device-bridge, base 420e038c
tests  test/test_qualcomm_b20_paths.py (20, host only)
scope  the same B1 fp32 add. No new operator. PATH_FAST is compiled and
       disassembled here and NOT run: its numerics contract is not decided.

1. THE EXECUTION SELECTION WAS A PROCESS-WIDE SWITCH. IT ISN'T ANY MORE.
-------------------------------------------------------------------------
B1.1 shipped `set_execution("device")`, a module global. The report called it
"a function call, not an environment variable", which was true and not the
point: it was still a process-level mutable switch, so

* one thread choosing the device would silently reroute another thread's host
  call, and
* an exception between `set_execution("device")` and the restore would leave the
  whole process in device mode, with every later "host" measurement quietly
  wrong.

Neither failure announces itself. Replaced by a `ContextVar` plus a scope:

```python
with hexagon_jit.execution_scope("device"):
    out = kernel(x, y)          # this context only
```

`set_execution` is gone -- a test asserts the attribute does not exist, because
leaving it as a deprecated alias would leave the hazard reachable. The scope
restores on every exit path including exceptions, nests correctly, and is
per-thread and per-async-task. Two threads and two asyncio tasks are run against
each other in the tests; neither sees the other's choice. Route evidence records
the execution read ONCE at call entry, so it reports what the call ran under
rather than what the context holds when somebody later reads it.

2. THE THREE PATHS, CAPTURED
-----------------------------
Same kernel, n = 128 (tail-free), captured from the real emitter:

| path | generated source SHA256 (12) | includes | body |
|---|---|---|---|
| `slow` | `f9ca2cfda44f` | `<cmath>` | scalar lane loop |
| `fast_fake` | `f9ca2cfda44f` | `<cmath>` | **identical text to slow** |
| `fast` | `612a0a0b94a4` | `<hexagon_types.h>`, `<hexagon_protos.h>`, `<cmath>` | HVX vector loop + scalar tail loop |

**slow and fast_fake are byte-identical for this kernel.** That is by design --
fake IS the slow body routed through the fast selection, so the tile/index/tail
skeleton can be validated at zero residual before any vector instruction exists.
It has a consequence B2 had to handle: the path is NOT recoverable from the
source, so it is carried in the `LaunchSpec` and therefore in the build key.
Measured:

```
slow       src f9ca2cfda44f   build 26ff519924b99e43
fast_fake  src f9ca2cfda44f   build de7b531bd859bff5
```

Same characters, two artifacts, two evidences. A result can therefore never be
labelled with a path it did not run.

Everything else is shared: the symbol `_helion_gap_b1_add`, the signature
`(float*, float*, float*, const int*)`, C++ as the source language, block size
32, grid rank 1, and the same tail policy (`EXACT_NUMEL` when a mask is present,
`MULTIPLE_OF_BLOCK` when it is elided). **The generated adapter is reused
unchanged across paths** -- marshalling does not depend on how the body was
lowered -- and a test asserts the two adapters are identical modulo their
comment.

3. FINDING: PATH_FAST REFUSES TAIL SIZES
-----------------------------------------
```
helion.exc.BackendUnsupported: Backend 'qualcomm' does not support:
HVX: masked vector access (tail goes to the scalar loop)
```
At 31, 33, 127 and 129 the emitter raises before producing anything. Only the
tail-free sizes (32, 128) lower to PATH_FAST today. This is a pre-existing
property of the HVX emitter, not something B2 introduced, and it bounds any
future PATH_FAST board work to tail-free shapes until it is addressed.

4. PATH_FAST: COMPILED, LINKED, DISASSEMBLED
---------------------------------------------
Cross-compiled with the real v73 toolchain (`hexagon-clang++` compile,
`hexagon-clang` link), build `b6d71641b7871b70`, ELF32 DYN, QUALCOMM DSP6.

Disassembly of `_helion_gap_b1_add`, complete:

```
r3 = memw(r3+#0x0)                  read pid[0]
r4 = addasl(r0,r3,#0x7)             x + pid*32*4
r5 = addasl(r1,r3,#0x7)             y + ...
r2 = addasl(r2,r3,#0x7)             out + ...
v0 = vmemu(r4+#0x0)                 UNALIGNED vector load, 32 fp32 lanes
v1 = vmemu(r5+#0x0)                 UNALIGNED vector load
v2.qf32 = vadd(v0.sf,v1.sf)         the add, in qf32
v3.sf = v2.qf32                     narrow back to IEEE sf
vmemu(r2+#0x0) = v3                 UNALIGNED vector store
jumpr r31
```

Read off that listing:

* vector load/store: `vmemu` (unaligned), two loads and one store;
* the arithmetic: **`vadd(.sf,.sf) -> .qf32`, then a `.sf = .qf32` narrow**;
* scalar tail: **absent from the object**. The emitted C++ does contain a scalar
  tail loop, but with a 32-lane vector and `_BLOCK_SIZE_0 = 32` it provably runs
  zero times and the compiler removed it. At tail-free sizes PATH_FAST is pure
  vector;
* it has NOT degenerated: the symbol contains HVX instructions, not a scalar
  loop, and the slow emit contains no `Q6_` intrinsic at all.

5. NUMERICS RULING INPUT -- THE SEQUENCE MATCHES M4.4
------------------------------------------------------
M4.4 declared `FP32_V73_QF32` for exactly this, in its own words:

> the only compilable path is `v2.qf32 = vadd(v0.sf,v1.sf)` followed by
> `v3.sf = v2.qf32` (confirmed in the disassembly)

PATH_FAST emits that pair and nothing else. On the condition the work order set
-- reuse the envelope only if the sequence is equivalent to what M4.4 validated
-- the sequence IS equivalent, so reusing `fp32_v73_qf32` may be PLANNED.

Two corrections to the numbers, so the next stage quotes them right:

* the pre-declared envelope is **`FP32_MAX_ULP = 64`**, with a companion
  absolute term `FP32_ABS_TERM = 5e-7`; both conditions must hold;
* **32** is `ANCHOR_MAX_ULP_OBSERVED`, the frozen anchor fixture's OBSERVED
  maximum (ULP set {0,1,2,4,8,32} over 64 differing lanes of 128), not the
  envelope. The work order's "permanent 32-ULP fixture" is this anchor.

What is NOT settled and is not decided here: whether the anchor fixture's
observed values transfer to a kernel whose vector region is a whole tile rather
than M4.4's shape, and what the acceptance rule for a Helion-generated fast add
should be. That is the next checkpoint's ruling, and B2 deliberately does not
pre-empt it by running anything.

6. WHAT B2.0 DOES NOT CLAIM
----------------------------
No PATH_FAST kernel has been executed. No HVX result exists. FAST_FAKE has not
run on the device yet either -- that is B2.1. The only thing proven on silicon
so far remains B1.1's single PATH_SLOW add.
