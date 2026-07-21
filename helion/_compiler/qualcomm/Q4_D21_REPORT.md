Q4 D2.1 -- MODE 18 AS A PRODUCTION BUILD
=========================================
branch qualcomm-q4-epilogue-fidelity
target QCS8550 Hexagon v73 DSP/HVX, SDK 6.4.0.2, hexagon-clang 19.0.07, -mv73

D1a proved the kernel as a diagnostic. D2.1 promotes it into the production
generation path as `Q4_FUSED_U8_F32_SCALAR_EPILOGUE_V1 = 18` and re-earns every
gate against the artifact `HexagonDeviceRunner.build_for(18)` actually produces.
Moving a kernel does not move its evidence.

WHAT MODE 18 IS, AND WHAT IT IS NOT
------------------------------------
It is the **Q4 fidelity candidate**: the mode-17 integer dot, the int32 partial in
a per-RPC VTCM lease, and a scalar IEEE epilogue that is bit-equal to the frozen
fp32 order.

It is NOT the default and NOT production-ready. Its numerics status is
`q4_fused_scalar_ieee_vtcm_validated_v73_pending_model`, which is deliberately
absent from `PRODUCTION_READY_STATUSES`. Consequences, each asserted rather than
described:

  * AUTO routing refuses it and says why;
  * FORCE_FAST on it raises;
  * default Q4 still selects mode 17;
  * a Q8 blob is refused with 212, and there is no mode 19 -- Q8 already passes
    and does not need a symmetric kernel.

There is no D4 evidence for this kernel. Nothing here may be read as token
alignment; that run has not happened.

ONE ALGORITHM, ONE GENERATOR
-----------------------------
`fused.scalar_epi_kernel_fn` is the only place the kernel is written. Production
mode 18 and the D1a diagnostic both call it; the diagnostic asks for the
fault-injecting variant, which adds a parameter and three injection sites and
changes nothing inside the dot, the scratch derivation or the epilogue -- tests
compare those three regions text-for-text between the two emissions. Production
never emits a branch that exists only to break itself.

The body is `fused_hvx` with exactly ONE region rewritten, so the integer dot is
the shipped mode-17 text rather than a retyped copy (asserted in source, and
confirmed on the board: both symbols disassemble to vrmpy 16).

MODE 16/17 DID NOT MOVE
------------------------
Their generated C is byte-identical to literals recorded at 8f5ede08, for all
three variants each (HVX, scalar, fast_fake). Mode 17 still disassembles with
qf32 10 and vrmpy 16.

Their hexagon_cross BUILD ID does move, because `helion_f32_epilogue.h` -- which
every fused kernel reads and nothing used to track -- is now a declared
dependency. That is the D1a-1 fix working as intended, and a test pins the
declaration so it cannot silently disappear again.

BUILD AND CACHE CONTRACT
-------------------------
Mode 18's build key carries: mode id, v73, the Q4 layout, the scalar IEEE
numerics contract, the generated source, the codegen flags, and the content
hashes of `helion_vtcm.c`, `helion_vtcm.h` and `helion_f32_epilogue.h` in order.

  mode 16  build fe88857b913387c2   numerics q8_fused_qf32_validated_v73
  mode 17  build be15fbfe59be80db   numerics q4_fused_qf32_validated_v73
  mode 18  build 0333d45d80d8f22a   numerics q4_fused_scalar_ieee_vtcm_
                                             validated_v73_pending_model

Editing any one of the three device files changes mode 18's key (tested by
touching each file and restoring it), so an object built from the old text
cannot be reused. Packed weights are unaffected: their cache id is a function of
weight/scale content, K, N, layout and packer version, and mentions no mode --
choosing mode 18 does not repack a weight.

BOARD RESULTS (75 checks, all green)
-------------------------------------
Disassembly of the production symbol `fused_q4_scalar_epi_vtcm`:

  vrmpy 16 (== mode 17), sfmpy 5, sfadd 4, qf32 0, FMA 0
  2 partial vector stores, neither based on SP or FP
  1 acquire call site, 3 release call sites (overflow, canary, success)
  allocframe 0x80 = 128 B -- no scratch array on the stack

Correctness, four GPT-2 projection shapes x M=1/28:

  * mode 18 is BIT-IDENTICAL to the device's own scalar IEEE kernel: 0
    mismatching elements, 0 ULP, every shape, both M;
  * the device scalar kernel is itself bit-identical to the host's frozen
    per-operation fp32 order, so both links of the chain are measured;
  * mode 17 stays inside V73_QF32_EPILOGUE (max_ratio 5.7e-05 .. 1.9e-04);
  * mode 16 Q8 regression at K768 N768, both M: gold matches host, envelope
    passes;
  * RPC = 1 per call, input blob unmodified, zero 0x8000040D.

Per call, every shape: acquire 1 / release 1, canaries checked M*(N/64) times
and intact, `partial_ddr_bytes = 0`, and the scratch address equals
align128(lease base) + one canary block, inside the grant.

THE THREE SIZES
----------------
  partial_vtcm_peak_bytes    768 (D=3) / 3072 (D=12)   what the algorithm touches
  vtcm_requested_bytes      1152 (D=3) / 3456 (D=12)   + alignment + 2 canaries
  vtcm_granted_bytes                        262144     what the hardware charges

The lease the resource scheduler sees is 256 KiB on every call at every shape.
Mode 18's VTCM footprint is not "about 3 KB": 3 KB is what it writes.

NEGATIVE CONTROLS -- each on its own gate
------------------------------------------
  Q8 blob into mode 18                          212  (layout unsupported)
  mode 17's selector into the mode-18 entry     1003 (bad mode)
  wrong out0 length                             245  (epilogue out len)
  D = 17, beyond the VTCM scratch               244  (partial len)
  the session still serves mode 18 afterwards   yes

Host-side, separately: AUTO refuses mode 18; FORCE_FAST raises; the status is
absent from PRODUCTION_READY_STATUSES and `assert_production_ready` raises on it;
N beyond the per-column array is refused by routing.

Covered at the HELPER level rather than re-induced here: VTCM acquire failure and
a corrupted canary. Both are exercised on silicon by the D1a-1 probe (statuses
201 and 207, each followed by a successful call) and by the D1a diagnostic twin's
injection sites, which run the same generated body. Production mode 18 has no
fault-injection hook, so these two cannot be induced through it without adding a
branch whose only purpose is to break the kernel -- which the "no second path"
rule forbids. Stated here rather than left as an unexplained gap.

PERFORMANCE, LEASE COST INCLUDED
---------------------------------
Modes 17 and 18 alternating call for call, one session per build, warmup 10,
timed 50, device-side invoke_us. The per-RPC acquire/release and the 256 KiB
lease are inside every mode-18 number; nothing is cached across calls and
nothing is subtracted.

  shape        M    mode17 us   mode18 us   18/17
  K768 N2304   1        2203        3318    1.51
  K768 N2304  28       16285       41408    2.54
  K768 N768    1        1167        1628    1.40
  K768 N768   28        5700       14033    2.46
  K768 N3072   1        2536        3908    1.54
  K768 N3072  28       24150       45664    1.89
  K3072 N768   1        2264        3499    1.55
  K3072 N768  28       22209       43378    1.95

  48-projection weighted (12 of each of the four projections):
    M=1     mode17  98.0 ms   mode18  148.3 ms   18/17 = 1.512
    M=28    mode17 820.1 ms   mode18 1733.8 ms   18/17 = 2.114
    one M=28 prefill + 15 M=1 decodes:
            mode17 2290.6 ms  mode18 3957.6 ms   18/17 = 1.728

  M=1 weighted 1.512 <= 2.0, so mode 18 KEEPS its candidate status under the
  pre-registered rule.

D1a BASELINES, CARRIED FORWARD UNCHANGED
-----------------------------------------
D1a-2 measured, with the same discipline and the diagnostic build:
M=1 1.553, M=28 2.152, prefill+15 decodes 1.783. D2.1's production numbers
(1.512 / 2.114 / 1.728) are the same picture at run-to-run scale; neither set
supersedes the other's claim, and both must be quoted with the M=28 figure
attached. The M=1 gate is the one that matters because the Q4 token failure is a
decode-time, M=1 failure -- but M=28 is over 2x and stays visible.

The much older D1.5 ratio of 0.906 measured a kernel with NO lease at all and
must not be quoted for mode 18.

STATUS AND WHAT IS NEXT
------------------------
Mode 18 exists, is built by the production path, is bit-exact on silicon, and is
unreachable by routing. Promotion requires D4, which has not run and is not
authorised here. `production_ready` stays False.
