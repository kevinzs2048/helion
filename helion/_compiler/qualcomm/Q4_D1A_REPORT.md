Q4 D1a -- PHYSICAL VTCM FOR THE C KERNEL
=========================================
branch qualcomm-q4-epilogue-fidelity
target QCS8550 Hexagon v73 DSP/HVX, SDK 6.4.0.2, hexagon-clang 19.0.07, -mv73

This report covers D1a only. It does not restate, revise or reinterpret
Q4_D1_REPORT.md; that document stands as written.

WHAT EACH COMMIT ESTABLISHES, AND WHAT IT DOES NOT
--------------------------------------------------
  8f5ede08  D1/D1.5. The ALGORITHM and a DIRECTIONAL cost. The qf32 fidelity
            idea is refuted on silicon; candidate C (HVX integer dot + scalar
            IEEE epilogue) is bit-exact. Its cost was measured with the partial
            in a 128-byte-aligned tile-local array. "partial_ddr_bytes = 0" in
            that report is an argument from the C source, not a physical fact:
            a tile-local array may live on the stack, and the stack is DDR.

  68db82d7  D1a-1. The per-RPC VTCM LIFECYCLE, as one shared device helper
            (device/helion_vtcm.{h,c}), plus a build fingerprint that tracks
            the helper by path, content hash and order. Board: 100 consecutive
            leases, four distinct failure statuses each followed by a
            successful call, counters conserved, zero 0x8000040D.
            It establishes nothing about the matmul.

  (this)    D1a-2. PHYSICAL VTCM residency for the C kernel, zero partial DDR
            proven rather than asserted, and a fresh-build performance
            re-measurement in which the lease cost is fully included.

D1a-2 SETUP
-----------
One object, two kernels. `fused_hvx` is `fused.KERNEL_C` verbatim -- the mode-17
algorithm, unmodified -- and `fused_hvx_vtcm` is derived from it by rewriting one
region, so the integer dot cannot drift (a host test asserts the dot region
appears verbatim in the derived text). `eps` selects the variant per call, so A
and C share the build, the session, the validator, the buffer sizes and the fixed
per-call overheads; `eps=2` runs the device's own `fused_scalar`, which is the
gold C must match. No mode is registered. Mode 17 is not modified. The parked
modes 18/19 are not involved.

  build 028db57dce608271, fresh, remote directory removed before the session
  opened; the session's READY reports the same build id it was given.
  dependencies:     helion_vtcm.h, helion_f32_epilogue.h
  support sources:  helion_vtcm.c

THE THREE SIZES, NEVER CONFLATED
---------------------------------
  partial_vtcm_peak_bytes    768 (D=3) / 3072 (D=12)   what the algorithm touches
  vtcm_requested_bytes      1152 (D=3) / 3456 (D=12)   + 128B alignment slack
                                                        + two 128B canaries
  vtcm_granted_bytes                        262144     what the hardware charges

The lease the resource scheduler sees is 256 KiB, on every call, at every shape.
This kernel's VTCM footprint is NOT "about 3 KB": 3 KB is what it writes, 256 KiB
is what it holds. Both numbers are reported everywhere the other one is.

PHYSICAL EVIDENCE (measured, not argued)
-----------------------------------------
Per call the kernel reports the lease base and the scratch address it derived.
At every shape and both M:

  base 0x20140000   scratch 0x20140080   = align128(base) + 128 (one canary block)
  scratch is 128-byte aligned, and scratch + peak is inside base + grant
  partial_ddr_bytes = 0
  vtcm_acquires = 1, vtcm_releases = 1 per RPC
  canary_checks = M * (N/64) -- both canaries checked after EVERY tile, and
                  intact every time
  zero 0x8000040D across the whole run

DISASSEMBLY (same object, both symbols)
----------------------------------------
  symbol            instr  vrmpy  sfmpy  sfadd  qf32  FMA  allocframe
  fused_hvx (A)       479     16      2      1    10    0  0x300 (768 B)
  fused_hvx_vtcm (C)  460     16      5      4     0    0  0x98  (152 B)

  * C's vrmpy count equals A's: the integer dot is the same dot.
  * C has no qf32 and no FMA; the epilogue is scalar IEEE.
  * C's partial vector stores are based on a general register, never r29/r30.
  * one call site for helion_vtcm_acquire; three for helion_vtcm_release, one
    per exit (numeric overflow, canary failure, success).
  * the 128-byte alignment appears as `and(rX,#-0x80)` applied to the lease
    pointer returned by the helper.

  STATED PLAINLY: SP-relative accesses DO exist in C. They carry the lease
  struct, the derived scratch POINTER and ordinary loop bookkeeping -- the
  pointer is spilled and reloaded, which is not the same as the partial living
  on the stack. What the gate requires, and what holds, is that no vector store
  or load OF THE PARTIAL is SP/FP-based.

  Stack frame: 152 B for the VTCM kernel against 4480 B for the D1.5
  stack-scratch build of the same kernel. The D1.5 version reserved
  HFU_MAX_D x 64 int32 (4096 B) regardless of D, so its frame never varied with
  D either; the point is that the VTCM kernel reserves NO scratch at all, and
  the 2304 B that a D=3 -> D=12 stack scratch would have added does not exist to
  be measured.

CORRECTNESS MATRIX (4 shapes x M=1/28, Q4)
-------------------------------------------
  C is BIT-IDENTICAL to the device's own scalar IEEE kernel at every shape and
  both M: 0 mismatching elements, 0 ULP. The device scalar kernel is in turn
  bit-identical to the host's frozen per-operation fp32 order (0 mismatches), so
  the chain device-C == device-scalar == host order is closed by measurement at
  both links rather than by transitivity from an old run.

  A remains inside V73_QF32_EPILOGUE at every shape (max_ratio 5.7e-05 .. 2.1e-04).
  RPC = 1 per call, weights resident, warm upload 0 B, all guards intact.

PERFORMANCE, LEASE COST INCLUDED
---------------------------------
Same build, same session, A and C alternating call for call, weights preloaded,
warmup 10, timed 50, device-side invoke_us only. The per-RPC acquire/release and
the 256 KiB lease are inside every C number; nothing is cached across calls and
nothing is subtracted.

  shape        M    A invoke_us   C invoke_us   C/A
  K768 N2304   1        1868          2743      1.47
  K768 N2304  28       16108         41239      2.56
  K768 N768    1         970          1428      1.47
  K768 N768   28        5473         13838      2.53
  K768 N3072   1        2290          3724      1.63
  K768 N3072  28       23402         43837      1.87
  K3072 N768   1        2111          3348      1.59
  K3072 N768  28       22836         47013      2.06

  48-projection weighted (12 of each of the four projections):
    M=1     A  86.9 ms    C 134.9 ms    C/A = 1.553
    M=28    A 813.8 ms    C 1751.1 ms   C/A = 2.152
    one M=28 prefill + 15 M=1 decodes:
            A 2116.7 ms   C 3774.7 ms   C/A = 1.783

  M=1 weighted C/A = 1.553 <= 2.0, so C KEEPS its production-candidate status
  under the pre-registered rule.

THIS IS WORSE THAN D1.5 REPORTED, AND THAT IS THE POINT
--------------------------------------------------------
D1.5 measured M=1 weighted C/A = 0.906 with the partial in a stack array and no
lease at all. With a real per-RPC VTCM lease the same comparison is 1.553. The
difference is the cost of acquiring and releasing 256 KiB of VTCM 48 times per
decode step, and it is a real cost that the earlier number did not contain.
D1.5's ratio should not be quoted for the VTCM kernel; this one supersedes it for
that kernel, and D1.5 remains correct for the kernel it actually measured.

The M=28 penalty also grew (1.097 -> 2.152). M=28 has never been the gate -- the
Q4 token failure is a decode-time, M=1 failure -- and it is reported here as the
cost it is rather than argued down.

WHAT IS STILL NOT MEASURED
---------------------------
  * the six device-side buckets inside the kernel (integer dot / VTCM write /
    VTCM read / scalar epilogue / output write / validator). Not an exit
    requirement, and not estimated from a host-side residual;
  * whether a smaller or shared lease would recover the M=1 gap. Nothing here
    caches a lease across calls, because that is the discipline the 0x8000040D
    fault exists to enforce;
  * anything about end-to-end token behaviour. That is D4 and it has not run
    against this kernel.

STATUS
------
D1a-2 exits green: 67 of 67 checks, including every physical, disassembly and
correctness gate, and the M=1 production-candidate rule. Results are committed
alongside as test/qualcomm_d1a2_results.json.
