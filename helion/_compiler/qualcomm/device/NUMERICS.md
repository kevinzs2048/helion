# Hexagon backend numerics: what is bit-exact and what is not

This records a hardware finding, so that a future reader does not re-diagnose a
known ISA limitation as an implementation regression.

## fp32 vector add on v73 is NOT bit-identical to scalar

**Measured, not assumed.** On the target board (Hexagon v73, toolchain
`QuIC LLVM Hexagon Clang 19.0.07`, flags `-mv73 -mhvx -mhvx-length=128B -O2
-ffp-contract=off`), a real-HVX fp32 add differs from the scalar reference in
the vector region while matching bitwise in the scalar tail.

### Why

v73 has no IEEE fp32 vector add. Both `Q6_Vsf_vadd_VsfVsf` and
`Q6_Vqf32_equals_Vsf` are v79+ and fail to compile here (verified by probe).
The only compilable path goes through the `qf32` intermediate, and the
disassembly of the generated kernel shows exactly that:

```
b40:  v0 = vmemu(r5++#0x1)          <- HVX vector load
b44:  v1 = vmemu(r6++#0x1)          <- HVX vector load
b48:  v2.qf32 = vadd(v0.sf,v1.sf)   <- vector add, qf32 result
b4c:  v3.sf = v2.qf32               <- convert back to IEEE; precision lost here
b54:  vmemu(r7++#0x1) = v3          <- HVX vector store
      :endloop0
...
b88:  r3 = sfadd(r3,r4)             <- scalar tail: true IEEE add, exact
```

`qf32` carries fewer mantissa bits than IEEE fp32, so the vector lanes differ
while the tail does not. This predicts — and matches — the observed pattern:
sizes with **zero** vector iterations (n=1, n=31 at 32 lanes) are bitwise
identical; every size with at least one vector iteration diverges.

### Measured magnitude

| corpus | mismatching lanes | max ULP | max relative |
|---|---|---|---|
| random normal | ~half | 32 | 2.747e-06 |
| deterministic (signs, cancellation, 2^-10..2^10) | ~3/4 | 1 | 1.19e-07 |

### The judge policy

fp32 true-HVX vs slow is therefore compared under a **fixed, pre-declared**
envelope, not bit-exactness (`FP32_V73_QF32` in `test/qualcomm_m44_judge.py`):

```
max_ulp <= 64
abs_err <= 5e-7 + 5e-6 * abs(slow)
no new NaN/Inf
```

Both conditions must hold. The envelope is fixed in advance and must **not** be
widened after a rerun; if a corpus exceeds it, that is a finding to report, not
a number to adjust. Scope: ordinary finite values. NaN, Inf and subnormals are
deliberately out of scope for this round.

## Everything else stays bit-exact

The envelope above is narrow and specific. It does **not** license tolerance
elsewhere:

* `slow` vs `fast_fake` — bit-exact for every dtype. The fake-fast path emits
  the vector skeleton with a scalar body, so any difference is a bug in the
  split/index/tail arithmetic, never in an instruction.
* **every integer path** — bit-exact. Integer HVX does not round. A uint8
  modulo-256 add probe (`Q6_Vb_vadd_VbVb`) is bitwise identical to the scalar
  reference across 1/127/128/129/255/256/257 bytes, which is the evidence that
  the judge retains strict integer capability.
* int8 / int4 production microkernels, when they land, are integer and stay
  under the bit-exact policy. **The fp32 limitation above does not apply to
  them**: `vrmpy` accumulates in integer, and nibble unpacking is `vand`/`vlsr`.

## Routing evidence is required, not inferred

Matching results do not prove the fast path ran — a fast path that silently
degenerated to scalar would also match. Every claim that `PATH_FAST` was taken
is backed by disassembling the built skel and counting vector loads/stores/adds
in the kernel body (`hvx_evidence`). Note the mnemonic is `vmemu`, not `vmem`;
grepping for the latter reports zero on a body full of vector traffic.
