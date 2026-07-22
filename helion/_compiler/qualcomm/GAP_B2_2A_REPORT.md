GAP-B2.2a -- THE FORMAL PATH API, AND WHAT PATH_FAST COMPILES TO ON v73
========================================================================
branch  qualcomm-compiler-device-bridge, base ea7a771e (B2.1)
host    test/test_qualcomm_b22a_path_api.py   (22 tests, host only)
audit   test/qualcomm_b22a_audit.py           report test/qualcomm_b22a_results.json
board   used ONLY for the FAST_FAKE re-smoke; PATH_FAST is NOT run on the device.
result  22 host tests pass; audit 26 checks, 0 failures.

1. THE PATH SELECTION IS A REAL API NOW, NOT A TEST MONKEYPATCH
----------------------------------------------------------------
B2.1 chose the lowering path by patching `_HexagonKernel.__init__` from the
driver. That was acceptable as historical evidence; it is not how the backend
selects a path. The formal selection is `hexagon_jit.path_scope(...)`:

```python
with hexagon_jit.path_scope("fast"):
    out = kernel(x, y)          # this context only
```

Design, and why each property is there:

* it is a `ContextVar` override, **not** a module-level global -- a global would
  be the exact process-wide hazard `set_execution` was removed for. A test
  asserts `hexagon_jit` has no `set_path` / `PATH` / `CURRENT_PATH`;
* it **takes precedence over the instance `.path`** while active, and the
  instance attribute stays supported because the accepted quantized machinery
  (verify.py, the mode 16/17/18 boards) sets `device_fn.path` directly. Effective
  path = `path_override() or self.path`, read fresh at every call;
* it **does not mutate the shared instance.** A `_HexagonKernel` is shared across
  every call of its shape; mutating `.path` on it would let one context's choice
  leak into another's and would silently re-label an already-built slow instance
  as fast. The scope leaves the instance untouched -- a test checks `.path` is
  unchanged inside the scope -- and the path is carried in the build key, so a
  cached slow artifact is never re-interpreted as fast;
* it **restores on every exit** including exceptions, **nests**, and is
  **per-thread / per-async-task** -- two threads (fast vs none) and two asyncio
  tasks are run against each other and neither sees the other's selection.

The host compile cache is now keyed by effective path (`_cfn_path`), so a scope
or `.path` change recompiles rather than returning the previous path's object;
verify.py's older `_cfn = None` force-recompile still works.

The FAST_FAKE 32/33 smoke was re-run on the board through `path_scope` with NO
patch installed: both bit-identical, `requested_path == path == fast_fake`.

2. PATH_FAST'S GENERATED CONTRACT, FROZEN
-------------------------------------------
Same 1-D fp32 add. Captured from the real emitter at the two sizes that compile:

| item | value |
|---|---|
| generated source SHA256 (12) | `612a0a0b94a4` (identical at 32 and 128) |
| includes | `<hexagon_types.h>`, `<hexagon_protos.h>`, `<cmath>` |
| intrinsics | `Q6_Vqf32_vadd_VsfVsf` (×1), `Q6_Vsf_equals_Vqf32` (×1) |
| symbol / signature | `_helion_gap_b1_add(float*, float*, float*, const int*)` |
| block size / grid rank | 32 / 1 |
| LaunchSpec shape policy | `MULTIPLE_OF_BLOCK` (mask elided at 32/128) |
| source structure | HVX vector loop + a scalar tail loop (two `for`s) |

Build identities, all distinct at both sizes (v73 flags
`-mhvx -mhvx-length=128B -O2 -ffp-contract=off`, `hexagon-clang++` compile,
`hexagon-clang` link):

```
fast  build c7658e8b4e80de3f   src 612a0a0b
slow  build 269133dfe7d2ab19   src f9ca2cfd
fake  build b0a7e93f5fcd2f41   src f9ca2cfd
```

fast is a third artifact with its own source; slow and fast_fake share source
but differ by build key. 32 and 128 share the one fast artifact.

3. THE v73 OBJECT -- COMPILED, LINKED, DISASSEMBLED (SECTION-2 GATE: PASS)
---------------------------------------------------------------------------
`_helion_gap_b1_add` in the PATH_FAST object, complete:

```
r3 = memw(r3+#0x0)                  read pid[0]
r4 = addasl(r0,r3,#0x7)             x + pid*32*4
r5 = addasl(r1,r3,#0x7)             y + ...
r2 = addasl(r2,r3,#0x7)             out + ...
v0 = vmemu(r4+#0x0)                 UNALIGNED 128-B vector load, 32 fp32 lanes
v1 = vmemu(r5+#0x0)                 UNALIGNED 128-B vector load
v2.qf32 = vadd(v0.sf,v1.sf)         the add: sf inputs -> qf32
v3.sf = v2.qf32                     narrow qf32 -> sf
vmemu(r2+#0x0) = v3                 UNALIGNED 128-B vector store
jumpr r31
```

Read off it, against section 2's checklist:

* **128-B vector load/store present** -- `vmemu` ×3 (two loads, one store);
* **a real vector add** -- `v2.qf32 = vadd(v0.sf,v1.sf)`, one `vadd`;
* **the qf32 narrowing, in the M4.4 order** -- `vadd(.sf,.sf) -> .qf32`, then
  `.sf = .qf32`. Two `qf32` mnemonics, in that sequence;
* **scalar tail path** -- the C++ has one, but at block 32 with a 32-lane vector
  the tail loop provably runs zero times and the compiler removed it: `sfadd` 0.
  At tail-free sizes PATH_FAST is pure vector;
* **no call into slow/fast_fake** -- `call` 0; the symbol computes in its own body;
* **not degenerated to scalar** -- zero `sfadd`, the compute is all HVX.

The object compiles and has vector instructions, so the gate passes and the next
stage MAY go to the board -- subject to section 4 below.

4. FINDING THAT BOUNDS B2.2b -- PATH_FAST REFUSES TAIL SIZES
-------------------------------------------------------------
The 1-D HVX emitter will not emit a masked vector access:

```
helion.exc.BackendUnsupported: HVX: masked vector access (tail goes to the
scalar loop)
```

Helion bakes a tail mask into every size that is not a multiple of 32, and the
HVX translator refuses it (the alternative is an out-of-bounds vector load past
the buffer). So **PATH_FAST compiles only at 32 and 128; it raises at 31, 33,
127 and 129** -- confirmed at all four. This is a pre-existing property of the
emitter, not something B2.2 introduced, and it is now pinned by a host test.

Consequence for the work order's section 4 board matrix, which lists all six
sizes for PATH_FAST and expects "n=31: no vector iteration, fast == slow bit for
bit": **that matrix cannot run as written.** For n=31/33/127/129 there is no
PATH_FAST object to run. Two ways forward, for the Tech Lead to rule on before
B2.2b:

* **(A) reduced matrix.** Run PATH_FAST on the board only at 32 and 128 (the
  sizes that compile). Keep the four-way slow/fast_fake/torch equality at all six
  sizes, and freeze 31/33/127/129 as PATH_FAST *refusals* -- the same way n=1 is
  frozen as a codegen refusal. No emitter change; the numerics envelope is
  exercised only on tail-free tiles.
* **(B) extend the 1-D HVX emitter to handle a masked tail.** Give it the
  padded-scratch treatment the 2-D HVX path already uses (scalar-copy the valid
  lanes into an aligned zero-padded scratch, run the same HVX block, copy back),
  so tail sizes emit a vector body plus a real scalar tail. This is new lowering
  with its own numerics surface (the scratch padding and the tail must both be
  proven bit-exact), and it looks like the kind of "new basic op" the work order
  reserved for a separate defrock. I did NOT write it in B2.2a; the audit stops
  at freezing what exists.

My recommendation is **(A)** for B2.2b: it keeps the acceptance honest (every
size that PATH_FAST claims to run, it runs) and does not smuggle a new emitter
into a stage scoped as a board judge. (B) is a clean follow-on if tail HVX is
wanted, but as its own work order.

5. NUMERICS GATE (SECTION 3) -- AUDIT VERDICT, NOT APPLIED
-----------------------------------------------------------
The generated intrinsic order is `Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(
load, load_1))` -- narrow OUTER, add INNER -- i.e.

```
Vsf inputs -> Q6_Vqf32_vadd_VsfVsf -> Q6_Vsf_equals_Vqf32 -> Vsf output
```

which is exactly the sequence M4.4 validated for the fp32 add. On the work
order's condition (reuse the envelope only if the sequence is equivalent), the
verdict is **PLANNED**: the frozen envelope

```
max_ulp <= 64
abs_err <= 5e-7 + 5e-6*|slow|
no new NaN/Inf
scalar tail bit-identical
permanent 32-ULP anchor fixture reproduced
```

MAY be reused for PATH_FAST. It is not applied here -- B2.2a runs no PATH_FAST
kernel. Applying it, reproducing the anchor on v73, and judging the tail-free
sizes against it is B2.2b's job.

6. WHAT B2.2a DOES NOT CLAIM
------------------------------
No PATH_FAST kernel has executed. No HVX numerical result exists. The only HVX
that has touched silicon remains nothing -- B2.1's FAST_FAKE was scalar, and this
stage's board use was another FAST_FAKE smoke. What is proved is that PATH_FAST
compiles to the right instructions on v73, that its identity is distinct from
slow/fast_fake, and that a formal API selects it without a monkeypatch.
