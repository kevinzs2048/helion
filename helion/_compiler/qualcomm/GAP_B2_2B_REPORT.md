GAP-B2.2b -- PATH_FAST: THE COMPILER'S HVX qf32 ADD, ON v73 SILICON
====================================================================
branch  qualcomm-compiler-device-bridge, base 92046778 (B2.2a)
driver  test/qualcomm_b22b_board.py     results test/qualcomm_b22b_results.json
board   QCS8550, Hexagon v73 DSP/HVX, one live device
result  50 checks + 7 negative controls, 0 failures.

This is the first HVX ARITHMETIC the compiler runs on silicon. B1.1 was scalar
PATH_SLOW; B2.1 was scalar PATH_FAST_FAKE; here `@helion.kernel`'s `x + y` lowers
through PATH_FAST to `Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(...))` and runs on
the DSP.

Scope, per the Tech Lead's option-A ruling: PATH_FAST is exercised only at the
two tail-free sizes 32 and 128 -- the 1-D HVX emitter refuses a masked vector
access, so 31/33/127/129 have no PATH_FAST object and are run as refusals. No
tail emitter was written; no reduction, 2-D or matmul was touched.

1. THE NORMAL MATRIX (32, 128) -- FIVE PATHS
----------------------------------------------
Per size: torch, host PATH_SLOW, device PATH_SLOW, device PATH_FAST_FAKE, device
PATH_FAST. Results:

* **torch == host_slow == device_slow == device_fast_fake, bit for bit** at both
  sizes;
* **device_fast is NOT bit-identical to slow** -- 16/32 lanes differ at n=32,
  62/128 at n=128. It is real qf32 arithmetic, not a scalar body relabelled;
* **device_fast is inside the fixed `fp32_v73_qf32` envelope** at both sizes:

  | n | max ULP | max abs | max rel | verdict |
  |---|---|---|---|---|
  | 32 | 32 | 2.38e-7 | 2.23e-6 | inside (<=64 ULP, <=5e-7+5e-6·\|slow\|) |
  | 128 | 8 | 4.77e-7 | 6.91e-7 | inside |

  The envelope is M4.4's, declared in advance for exactly this instruction
  sequence, and is NOT widened here;
* `requested == compiled == executed == fast` at every call (route evidence
  carries the requested path, the LaunchSpec's `lowering_path`, and the executed
  path -- all three read `fast`);
* mode 256, RPC=1, inputs unchanged (SHA-256 before/after), output canary intact;
* the fast build id (`1fbf72ce...`) and its generated source differ from slow
  (`88489743...`) and fast_fake -- three distinct artifacts.

2. THE PERMANENT ANCHOR REPRODUCES
------------------------------------
The 128-element worst-case qf32 sample, stored verbatim (not regenerated from a
seed, so no RNG/library change can swap it for an easier one):

* device PATH_SLOW is bit-identical to torch on the anchor;
* device PATH_FAST vs slow reproduces its recorded worst case **exactly**:
  64/128 lanes differing, **max 32 ULP**, max rel 2.7467e-06 (the file records
  2.747e-06). It stays inside the 64-ULP envelope. If it ever exceeded, that
  would be a finding, not a reason to widen the envelope.

3. THE v73 OBJECT
------------------
`_helion_gap_b1_add` in the PATH_FAST object, complete:

```
r3 = memw(r3+#0x0)                  read pid[0]
r4 = addasl(r0,r3,#0x7)             x + pid*32*4
r5 = addasl(r1,r3,#0x7)             y + ...
r2 = addasl(r2,r3,#0x7)             out + ...
v0 = vmemu(r4+#0x0)                 UNALIGNED 128-B vector load
v1 = vmemu(r5+#0x0)                 UNALIGNED 128-B vector load
v2.qf32 = vadd(v0.sf,v1.sf)         the add: sf inputs -> qf32
v3.sf = v2.qf32                     narrow qf32 -> sf
vmemu(r2+#0x0) = v3                 UNALIGNED 128-B vector store
jumpr r31
```

Mnemonic counts, against the work order's checklist:

```
vmemu 3   qf32 2   vadd 1   sfadd 0   call 0   fma 0   vmpy 0   mpy 0
```

* `vmemu` present (two loads, one store); the qf32 vector add present;
* **`sfadd` 0** -- the scalar tail loop is in the C++ but at block 32 it runs
  zero times and the compiler removed it; no scalar add survives in the object;
* **`fma` 0** (and no `vmpy`/`mpy`) -- it is an add, no fused multiply anywhere;
* `call` 0 -- it does not trampoline into a slow or fast_fake symbol.

4. TAIL REFUSAL (31, 33, 127, 129)
------------------------------------
At each tail size, PATH_FAST:

* raises `BackendUnsupported`, message `HVX: masked vector access (tail goes to
  the scalar loop)`;
* does NOT silently degrade to slow or fast_fake, and does NOT fall back to host;
* leaves route evidence unchanged -- no record claims PATH_FAST executed (the
  refusal is raised in codegen, before any device call).

At the same sizes, slow / fast_fake / torch remain four-way bit-identical, so the
tail sizes are still covered, just not by PATH_FAST. `n=1` continues to be
refused by the frozen B1.0 contract ("expected exactly one block size"); no
emitter was touched to reach any of this.

5. LIFECYCLE & CACHE
----------------------
102 PATH_FAST rotations over `{32, 128}`, each re-judged in-envelope and each
reporting `path=fast`:

* one session for all 102 (32 and 128 share the fast artifact), request ids
  strictly increasing within it;
* 32 and 128 hit the SAME PATH_FAST build/cache id; the fast id is distinct from
  slow and fast_fake, so a fast result can never be served by the wrong artifact;
* `fd_count` flat at 15, rpcmem allocations balanced, zero new builds/sessions
  during the rotations (`session_reuses` climbs, `sessions_opened` does not);
* **session death**: `kill_runner()` on the fast session, then a call raised
  `SessionInvalidatedError` -- no transparent restart. The dead session stayed
  INVALIDATED under its own id; the next independent call opened a NEW session
  (`request_id == 1`) and was back inside the envelope.

A note on the driver, not the backend: the board tops out near ten concurrent
FastRPC sessions, and the tail sizes each mint a throwaway slow/fast_fake
artifact. The driver now closes those one-shot sessions right after use so its
peak session count stays low; the resident-per-artifact contract is unchanged.
(An early run without this hit an EOF/`process died` at the eleventh session --
a driver resource ceiling, not a kernel fault.)

6. NEGATIVE CONTROLS -- EACH HITS ITS OWN GATE
------------------------------------------------
| control | how it is caught |
|---|---|
| PATH_FAST request actually running slow | fast provably diverges from slow (32 ULP on the anchor); a bit-identical "fast" would mean slow ran |
| PATH_FAST request actually running fast_fake | same -- fast diverges from the scalar fast_fake body |
| a fast build bound to scalar source | its disassembly has `vmemu` 0 and `sfadd` >= 1; the disasm gate rejects it |
| a lane pushed to 65 ULP (B+1) | envelope judge rejects (`ok=False`, `ulp=65`) |
| a single-ULP wobble | judge ACCEPTS (inside envelope) -- the gate is the envelope, not bit-exactness |
| tail PATH_FAST falling back to host | refused, no host result |
| a concurrent context under a fast `path_scope` | 400 reads from a second thread, zero saw `fast`; scope restored to None on exit |

7. PERFORMANCE -- REPORTED, NO GATE
-------------------------------------
FastRPC invoke (us): slow 32/128 = 423/363, fast_fake = 370/373, fast = 379/357.
Cross-compile 0.28 s per fast artifact. There is no speed gate: PATH_FAST is one
32-lane HVX op against a 32-iteration scalar loop, and at this size the FastRPC
and marshalling costs dominate -- the arithmetic is not what is being timed, and
these numbers are not an HVX throughput claim.

8. WHAT B2.2b DOES NOT CLAIM
------------------------------
Nothing about tail-size PATH_FAST numerics (there is no such object). Nothing
about reductions, 2-D or matmul. No speedup. What is now true on silicon: the
compiler lowers a 1-D fp32 add to a real HVX qf32 vector add, it runs at 32 and
128, it lands inside the pre-declared envelope, and the permanent worst-case
anchor reproduces its 32 ULP and passes.
