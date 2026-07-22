GAP-B2.1 -- PATH_FAST_FAKE ON HEXAGON v73, AND WHAT THE OBJECT ACTUALLY CONTAINS
================================================================================
branch  qualcomm-compiler-device-bridge, base a620218b (B2.0)
driver  test/qualcomm_b21_board.py     results test/qualcomm_b21_results.json
board   QCS8550, Hexagon v73 DSP/HVX, one live device
result  91 checks, 0 failures

Scope, stated before the numbers: ONE `@helion.kernel` fp32 elementwise add,
lowered at PATH_FAST_FAKE, six sizes. **FAST_FAKE has a scalar body. No HVX
instruction has been executed by this stage or any earlier one.** PATH_FAST was
compiled and disassembled in B2.0 and is deliberately not run. Reductions, 2-D
and matmul remain untouched and unproven.

1. THE FOUR-WAY EQUALITY
-------------------------
For each of n = 31, 32, 33, 127, 128, 129, four results compared bit for bit:

    1  torch
    2  host PATH_SLOW
    3  device PATH_SLOW
    4  device PATH_FAST_FAKE

All four identical at every size; `max|d| = 0.000e+00` in all 12 device rows.

Both device columns went through the PUBLIC path -- `gap_b1_add(x, y)` inside
`hexagon_jit.execution_scope("device")`, launcher included. The driver does not
hand-feed the runner except in the negative controls, where it has to.

Per row, also checked: one RPC (`rpc_count == 1`), mode 256 both compiled and
executed, `source_origin == "helion_codegen"`, symbol `_helion_gap_b1_add`,
inputs unchanged (SHA-256 before/after), output canary intact, and grid + tail
policy matching the LaunchSpec (`grid == ceil(n/32)`, `exact_numel` at the four
tail sizes with the numel baked in, `multiple_of_block` at 32 and 128).

2. THE PATH IS AN IDENTITY, NOT AN INSTRUCTION -- SAID PLAINLY
---------------------------------------------------------------
B2.0 measured that slow and fast_fake emit byte-identical C++ for this kernel.
B2.1 re-measured it rather than trusting it, at all six sizes, and then went one
level further: the two ARTIFACTS disassemble identically too.

`_helion_gap_b1_add` in the fast_fake object, complete (14 instructions):

```
loop0(0xae0,#0x20)                  hardware loop, 32 iterations
r5 = memw(r3+#0x0)                  read pid[0]
r3 = addasl(r0,r5,#0x7)             x + pid*32*4
r4 = addasl(r1,r5,#0x7)             y + ...
r2 = addasl(r2,r5,#0x7)             out + ...
r5 = memw(r3++#0x4)                 SCALAR load
r6 = memw(r4++#0x4)                 SCALAR load
r5 = sfadd(r5,r6)                   the add, IEEE fp32, scalar
memw(r2++#0x4) = r5.new  :endloop0  SCALAR store
jumpr r31
```

The slow object's disassembly of the same symbol is character-for-character the
same listing. So for THIS kernel the honest statement is:

> fast_fake and slow are the same machine code. What separates them is the build
> key and the evidence, not the instructions.

That is exactly what fast_fake is for -- it is the slow body routed through the
fast selection so the tile/index/tail skeleton can be validated at zero residual
before any vector instruction exists -- and it means one requirement in the work
order cannot be met as literally written: **there is no distinct "fast_fake
compute symbol" for a disassembly to point at.** What was proved instead, and
what the driver checks:

* identical `generated_source_sha256`, but different `launch_spec_sha256`,
  different `build_cache_id` and different `build_id`, at every one of the six
  sizes. Two artifacts, two sessions, two evidence records;
* `_helion_gap_b1_add` carries the computation itself: `call` count 0, so it is
  not a trampoline into a slow symbol, and `sfadd` count 1, so the add is in it;
* running the same generated text with `lowering_path="slow"` lands on the slow
  build id and reports `path=slow`. Asking for a path does not relabel a result;
  the evidence carries the path the ARTIFACT was built for, read from its
  LaunchSpec, never the caller's request.

A residual limit, stated rather than papered over: because the two objects are
identical machine code, this stage cannot distinguish them by execution. The
separation is enforced at the identity layer only. That is sufficient here (the
numbers are provably the same) and will NOT be sufficient for PATH_FAST, where
the instructions differ and the evidence has to be checkable against them.

3. A FINDING WORTH RECORDING: -mhvx DID NOT AUTO-VECTORIZE
------------------------------------------------------------
`CODEGEN_FLAGS` is `("-mhvx", "-mhvx-length=128B", "-O2", "-ffp-contract=off")`.
HVX codegen is therefore ENABLED for every build on this path, including the
scalar ones, so "the slow path contains no HVX" was an assumption, not a fact --
an auto-vectorized lane loop would have run vector instructions under a label
that says scalar.

Measured: it did not. Both objects keep the lane loop scalar (`sfadd` in a
hardware `loop0`), zero `vmem`, zero `qf32`, zero `vadd`. Two consequences:

* B2.1's "no HVX has executed" claim is checked, not assumed;
* retroactively, B1.1's PATH_SLOW silicon result also ran no vector instruction.
  That was claimed at the time on the strength of the source; it is now true on
  the strength of the object.

4. LIFECYCLE
-------------
102 fast_fake calls (6 sizes x 17 rotations), all bit-identical to the host
reference and all reporting `path=fast_fake`:

* 5 sessions -- one per ARTIFACT, since the four tail sizes do not share a build
  and 32/128 do. Request ids strictly increasing WITHIN each session; a global
  ordering was not asserted, because five independent counters interleaving is
  not a contract anyone offered;
* `fd_count` flat at 15 across all 102 calls;
* zero new builds and zero new sessions opened during the rotations
  (`builds` 10 and `sessions_opened` 10 before and after; `build_cache_hits`
  104, `session_reuses` 104). The 32/128 shared-artifact rule survives: at both
  paths, 128 hits the cache 32 populated, and each of the four tails owns its
  own artifact;
* rpcmem allocations equal frees on every row.

**Session death.** `kill_runner()` on the n=33 fast_fake session, then a call:

* it raised `SessionInvalidatedError`. No host result was returned in its place;
* the dead session stayed INVALIDATED under its own id (`se2a08bfe8338`) -- it
  was not quietly reopened under the same identity;
* the host path kept working and stayed bit-identical;
* the next independent device call opened a NEW session (`s576c2bcdc937`) with
  `request_id == 1` and was bit-identical again.

5. NEGATIVE CONTROLS -- ALL REFUSED FOR THE DECLARED REASON
-------------------------------------------------------------
| control | expected | got |
|---|---|---|
| fast_fake build handed the wrong tail size (129's object, 127 elements) | `DeviceJitError` | `DeviceJitError` |
| full-tile fast_fake build handed a non-multiple (128's object, 33) | `DeviceJitError` | `DeviceJitError` |
| PATH_FAST requested on the device | `BackendUnsupported` | `BackendUnsupported` |
| a refused device path silently returning a host result | must raise | raised; no tensor returned |
| the same generated text run as slow claiming to be fast_fake | slow id, `path=slow` | slow id, `path=slow` |
| a one-bit tamper of the expected output | caught | caught (one ULP visible) |
| one input bit changed | output changes | output changes |
| a concurrent host thread inside a device scope | stays host | stayed host, 0 crossings |

The last one is B2.0's ContextVar under load: 500 reads from a second thread
while the main thread held `execution_scope("device")`, zero observed as
"device", and the scope restored to "host" on exit.

6. PERFORMANCE -- REPORTED, NOT GATED
---------------------------------------
There is no speed gate in B2.1, and there must not be one: **fast_fake has a
scalar body, so none of these numbers say anything whatever about HVX
performance and must not be quoted as if they did.**

Device invoke (us), by path and size:

```
slow       31:344  32:380  33:326  127:343  128:459  129:350
fast_fake  31:337  32:340  33:375  127:332  128:437  129:333
```

Slow and fast_fake are indistinguishable, which is what identical machine code
predicts. Cross-compile time is 0.26-0.28 s per artifact at both paths. Host
PATH_SLOW for n=129 is ~141 us in-process; the device wall time per first call
is dominated by build + push + session open, not by the add.

7. WHAT B2.1 DOES NOT CLAIM
-----------------------------
No HVX instruction has been executed. No PATH_FAST result exists. The Hexagon
backend is not finished: this is one 1-D fp32 elementwise add. What is now true
on silicon is that the compiler's fast-lowering SKELETON -- tile indexing, the
tail policy, the grid on the device, the build identity, the session lifecycle --
carries a Helion-generated kernel end to end at zero residual, which is the
precondition for attributing a future PATH_FAST divergence to an instruction
rather than to the harness.
