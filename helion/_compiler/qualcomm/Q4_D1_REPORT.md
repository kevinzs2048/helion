Q4 EPILOGUE FIDELITY -- D1 REPORT (written incrementally)
=========================================================
branch qualcomm-q4-epilogue-fidelity, HEAD 3a475aa4 (no commit yet, as ruled)
target QCS8550 Hexagon v73 DSP/HVX, SDK 6.4.0.2, hexagon-clang 19.0.07, -mv73

STEP 1 -- FROZEN ARTIFACTS  [COMPLETE]
--------------------------------------
Manifest: /tmp/q4_d1_freeze.json. Candidate sources, generated C, .so and
disassembly are pinned by SHA256; a later board run that silently recompiled
different code would not match these.

  cand  so_sha256[:16]     kernel_c[:16]      disasm[:16]        narrow(qf32->sf)
  A     409b53bf58001089   0d75be2cf7ac9694   8b251401a4256603   9
  B     f6ebd9de9dbcea2b   1e80385031e1d61e   c025b52167c0f460   2
  A1    7499780136cfd5d1   c9ef64f0471138c3   76073ebabc95ba15   6
  A2    823dbfc520444235   2019b02cc35022ae   94526288eb3705f7   5
  C     2c81bff091b7ca89   8d32476fb27d3118   ae15986c07647b82   0
  module test/qualcomm_d1_candidates.py = 2ad34ba4dd271ffa...

WHICH NARROWING EACH PROBE KEEPS OR CANCELS (as required):
  A   KEEPS both  -- narrow after the multiply AND after the add (shipped)
  A1  KEEPS the multiply's narrow, CANCELS the add's  (accumulator stays qf32)
  A2  CANCELS the multiply's narrow, KEEPS the add's  (product stays qf32)
  B   CANCELS both -- one narrow at the exit only
  C   no qf32 at all; scalar IEEE sfmpy/sfadd

A1 and A2 are error-attribution probes only. They are NOT production candidates
and are not proposed as such regardless of how they measure.

Instruction-level shape (static counts in the epilogue symbol):
  cand  narrow  mpy(sf,sf)  mpy(qf,qf)  add(sf,sf)  add(qf,qf)  add(qf,sf)
  A       9         5           0           4           0           0
  B       2         4           1           0           3           0
  A1      6         9           1           0           0           4
  A2      5         5           0           0           0           4
  C       0         0           0           0           0           0   (sfadd/sfmpy, qf32 total 0)
B's 2 narrowings are the exit narrow and the accbuf safety snapshot; the D loop
contains none.

TOOLCHAIN FACTS (re-measured, not remembered)
  Q6_Vqf32_vadd_Vqf32Vqf32   COMPILES at -mv73
  Q6_Vqf32_vmpy_Vqf32Vqf32   COMPILES at -mv73
  Q6_Vqf32_vadd_Vqf32Vsf     COMPILES at -mv73
  Q6_Vqf32_equals_Vsf        REJECTED  (header gates it behind __HVX_ARCH__ >= 81)
  Q6_Vsf_vadd_VsfVsf         REJECTED at -mv73, COMPILES at -mv79  (true IEEE vector fp32)
  Q6_Vsf_vmpy_VsfVsf         REJECTED at -mv73
=> "make the HVX epilogue IEEE" is not available on this board. Lifting sf into
   qf32 is done by an exact multiply by 1.0f.

STEP 2 -- SYNTHETIC D=1/2/3/8 ON SILICON  [COMPLETE]
----------------------------------------------------
M=4, N=128, Q4 layout, int32 partials in +-2e6, plausible positive scales.
"bit_mismatch" and "ULP" are against ep.reference_fp32_ops (the frozen
per-operation IEEE fp32 order); max_rel / rel_RMS are against the fp64 ideal.

  D  cand  bit_mismatch  max_ULP_vs_ref  max_rel_vs_ideal  rel_RMS_vs_ideal
  1  A       288/512            3          1.765e-07         6.922e-08
  1  B       347/512            3          2.380e-07         9.333e-08
  1  A1      347/512            3          2.380e-07         9.333e-08
  1  A2      288/512            3          1.765e-07         6.922e-08
  1  C         0/512            0          1.027e-07         3.707e-08
  2  A       339/512         2020          1.362e-04         6.057e-06
  2  B       363/512         2309          1.631e-04         7.414e-06
  2  A1      363/512         2309          1.631e-04         7.414e-06
  2  A2      336/512         2020          1.362e-04         6.057e-06
  2  C         0/512            0          5.176e-05         2.343e-06
  3  A       392/512         1321          1.253e-04         7.032e-06
  3  B       389/512         1819          2.003e-04         1.074e-05
  3  A1      388/512         1819          2.003e-04         1.074e-05
  3  A2      389/512         1321          1.253e-04         7.032e-06
  3  C         0/512            0          2.727e-05         1.612e-06
  8  A       408/512         5276          2.926e-04         1.305e-05
  8  B       418/512         5461          3.112e-04         1.391e-05
  8  A1      419/512         5461          3.112e-04         1.389e-05
  8  A2      410/512         5276          2.926e-04         1.307e-05
  8  C         0/512            0          2.372e-04         1.064e-05

FINDINGS

1. C IS BIT-EXACT against the scalar IEEE reference at every D: 0/512 mismatches,
   0 ULP. The D1 gate for C passes on silicon rather than by inheritance.

2. B IS NOT AN IMPROVEMENT. It is consistently WORSE than A:
     D=1  1.765e-07 -> 2.380e-07  (1.35x worse)
     D=2  1.362e-04 -> 1.631e-04  (1.20x worse)
     D=3  1.253e-04 -> 2.003e-04  (1.60x worse)
     D=8  2.926e-04 -> 3.112e-04  (1.06x worse)
   The premise the candidate was built on -- that narrowing to IEEE sf after
   every qf32 op throws away precision -- is FALSE on this target.

3. THE ATTRIBUTION IS UNAMBIGUOUS, and it is the opposite of the hypothesis.
   The probes pair up exactly by whether the ADD's result is narrowed:
     {A, A2}  narrow after the add  -> the better pair (identical numbers)
     {A1, B}  accumulator stays qf32 -> the worse pair (identical numbers)
   Cancelling the MULTIPLY's narrow (A -> A2) changes nothing measurable.
   Cancelling the ADD's narrow (A -> A1) costs the same as cancelling both
   (B). So on v73 a qf32 accumulator is LESS accurate than an sf one, and
   narrowing after the add is what buys the accuracy -- renormalising through
   IEEE sf each step beats carrying the unnormalised qf32 value.

4. Error grows with D as expected for both (D=1 is ~1e-7, D>=2 is ~1e-4), and
   the ranking of the candidates does not change with D.

CONSEQUENCE FOR THE D1 SELECTION RULE
  B cannot recover the two failed tokens: it is strictly worse than the shipped
  algorithm on every fixture measured, so it cannot reduce a gap error that A
  already loses. B is disqualified as a production candidate by the pre-agreed
  rule; the real-carrier run below records its numbers for completeness rather
  than to give it another chance.
  C remains the only candidate that can align Q4, and it does so by being
  bit-exact rather than by being close.

STEP 3 -- THREE FROZEN REAL STATES  [COMPLETE]
----------------------------------------------
Carriers, all from the committed B2 assets (model/tokenizer fingerprints checked
by s3b.check_assets, same token ids, same weights and scales for every
candidate): short step 6 (flipped in B2), long step 14 (flipped in B2), mid
step 11 (tightest margin, did NOT flip in B2).

Method: the state is host's KV cache and host's input token for that step -- the
common-state shadow. The integer dot is computed on the host (the integer core
is already proven bit-exact on silicon); ONLY the epilogue runs on the board,
which is what is under test. Each candidate runs LIVE inside the step, so every
projection's input is the one that candidate itself produced. 48 projections per
candidate per state; gap error is measured on HOST's top-2 pair.

  state             cand  bit-exact  max_ULP   top-1        gap_error  ratio
  short step6       A       0/48       7190    4497 == host   0.0000   0.000
  (host top1 4497,  B       0/48       7171    4497 == host   0.0438   0.602
   pair 4497/257,   A1      0/48       7171    4497 == host   0.0438   0.602
   margin 0.0728)   A2      0/48       7190    4497 == host   0.0000   0.000
                    C      48/48          0    4497 == host   0.0000   0.000
  long step14       A       0/48      24247    9078 == host   0.0000   0.000
  (host top1 9078,  B       0/48      42367    9078 == host   0.0047   0.101
   pair 9078/2,     A1      0/48      47385    9078 == host   0.0115   0.251
   margin 0.0460)   A2      0/48      24247    9078 == host   0.0165   0.358
                    C      48/48          0    9078 == host   0.0000   0.000
  mid step11        A       0/48     226576     475 == host   0.0038   0.073
  (host top1 475,   B       0/48     223515     475 == host   0.0219   0.418
   pair 475/1865,   A1      0/48     223502     475 == host   0.0220   0.419
   margin 0.0525)   A2      0/48     226576     475 == host   0.0326   0.621
                    C      48/48          0     475 == host   0.0000   0.000

READ THIS BEFORE READING THE TABLE
  These are COMMON-STATE shadow measurements. At common state the shipped
  algorithm A already agrees with host on the token at all three carriers --
  which is exactly what B1/B2 measured (the Q4/short step-6 shadow returned
  host's 4497 with gap 0.0728 against host's 0.0728). B2's failure was in the
  TRAJECTORY, where the device carries its own cache and the error compounds.
  So this step discriminates the epilogues' per-step fidelity; it does not by
  itself reproduce the trajectory flip. The harness reproducing A's known shadow
  behaviour exactly is the evidence that it is measuring the right thing.

FINDINGS

1. C IS BIT-EXACT ON REAL DATA: 48/48 projections bit-identical to the frozen
   per-operation IEEE fp32 order, 0 ULP, in all three states, and its whole-step
   gap error is 0.0000 at every carrier. Because every projection output is
   bit-identical to host's and the rest of the model is unchanged PyTorch, the
   whole recursion is host's recursion -- which is the property that makes Q4
   token alignment follow rather than be hoped for.

2. B IS DISQUALIFIED BY THE PRE-AGREED RULE. Its max gap ratio over the three
   states is 0.602 (short step6), i.e. >= 0.5. It is also worse than the shipped
   A at every carrier (0.0438 vs 0.0000, 0.0047 vs 0.0000, 0.0219 vs 0.0038).
   B does not recover anything; there is nothing for it to recover, because it
   makes the epilogue less accurate, not more.

3. ATTRIBUTION, real data: A1 tracks B almost exactly at every carrier
   (0.0438/0.0115/0.0220 vs 0.0438/0.0047/0.0219), confirming the synthetic
   result that CANCELLING THE ADD'S NARROW is what costs accuracy. A2
   (cancelling only the multiply's narrow) is identical to A on short but worse
   on long and mid, so the multiply's narrow is not free on real data even
   though it was invisible on the synthetic fixture.

4. The two B2-failing carriers and the non-failing one rank the same way, so the
   ranking is a property of the arithmetic and not of the particular step.

STEP 4 -- PERFORMANCE (snapshot-free builds)  [ATTEMPTED, RESULT INVALID]
--------------------------------------------------------------------------
Snapshot-free builds were made and verified at the instruction level, as ruled:

  perf A  build 5d0abbff  narrow=9  add(sf,sf)=4  add(qf,qf)=0  instr=294
  perf B  build 4a220c24  narrow=1  add(sf,sf)=0  add(qf,qf)=3  instr=297
  perf C  build d1ce7282  narrow=0  qf32 total 0                instr=112

B's perf build has exactly ONE narrowing -- the exit -- so the accumulator
snapshot and the subnormal check that read it are gone, as required. These are
DIFFERENT kernels from the ones steps 2 and 3 measured, and were used only for
timing.

Measurement run: warmup 10, timed 50, A/B/C alternated in one session, at three
real projection shapes (M=1): c_fc 768x3072, c_proj 3072x768, c_attn 768x2304.

  shape    A wall median   B wall median   C wall median
  c_fc       415.6 ms        400.9 ms        407.3 ms
  c_proj     416.3 ms        410.3 ms        415.9 ms
  c_attn     412.5 ms        419.8 ms        415.6 ms

THIS DOES NOT MEASURE THE EPILOGUE AND MUST NOT BE QUOTED AS A CANDIDATE COST.
Every number is ~410 ms regardless of candidate and regardless of shape, and the
spread between candidates (400.9 .. 419.8) is smaller than the p10..p90 spread of
any single one (e.g. c_fc A: 376.5 .. 457.8). The standalone-epilogue harness
pushes three input files and pulls one output file per call over adb, and that
transport is the whole of the number. The result object on this path
(build_id / output_bytes / output_path / remote_dir / rpc_rc / run_id / status)
exposes no on-device invoke time, so the kernel cost cannot be recovered from
this run at all.

What a valid measurement needs: the resident-session path that reports
invoke_us per call -- the one the fused modes 16/17 use, which is where B1/B2's
"48 FastRPC = 61..91 ms per decode step" came from -- or an on-device repeat
loop inside the kernel so that one RPC amortises many epilogue executions.
Neither is in place for the standalone epilogue modes, and building it was not
attempted rather than being faked with the numbers above.

C's cost is the number that actually matters, since C is the only surviving
candidate, and it is NOT YET MEASURED.

D1 SELECTION -- WHERE THE RULES LAND
------------------------------------
  C  passes: bit-exact against scalar IEEE on synthetic D=1/2/3/8 (0/512
     mismatches, 0 ULP) AND on all 48 projections in all three frozen real
     states (48/48, 0 ULP), with whole-step gap error 0.0000 everywhere.
     Per the rule, C's performance is report-only -- and it is not yet reported,
     because step 4 produced no valid number.
  B  DISQUALIFIED: max gap ratio over the three states is 0.602 >= 0.5, and it
     is worse than the shipped A at every carrier and every synthetic D. It
     cannot recover the two failed tokens because it does not reduce the error
     at all -- it increases it.
  A1/A2 conviction probes only, as ruled; not proposed for production under any
     reading of their numbers.

The headline technical result is a refutation, and it is worth stating plainly:
the premise that motivated candidate B -- that narrowing qf32 back to IEEE sf
after every operation discards precision -- is FALSE on v73. Renormalising
through sf after each add is what buys the accuracy; an unnormalised qf32
accumulator is measurably worse, by 1.06x to 1.60x on synthetic fixtures and by
up to 0.0438 of absolute gap error on real carriers where A loses 0.0000.
There is therefore no cheap fidelity win available inside the qf32 epilogue, and
the only route to Q4 token alignment measured so far is C: give up vector
arithmetic in the epilogue and pay for scalar IEEE.



================================================================================
D1.5 -- C COST MEASUREMENT (resident session, device-side invoke_us)
================================================================================

CARRIER 1 -- EPILOGUE ONLY  [COMPLETE]
--------------------------------------
Resident session (one per candidate, A and C alternated call-for-call inside the
same open session), device-side invoke_us only: adb, session open and weight
push are outside this number. Snapshot-free perf builds (A 5d0abbff,
C d1ce7282). Q4 layout throughout. warmup 10, timed 50, median reported.

  shape        M    A invoke_us   C invoke_us   C/A    C bit-mismatch  A bit-mismatch
  K768 N2304   1        1458          1226      0.84         0             1632
  K768 N2304  28        6025          9306      1.54         0            46484
  K768 N768    1         932           846      0.91         0              558
  K768 N768   28        2585          3398      1.31         0            15501
  K768 N3072   1        1446          1297      0.90         0             2192
  K768 N3072  28        7587         11818      1.56         0            62247
  K3072 N768   1        1267          1176      0.93         0              625
  K3072 N768  28        3252          8522      2.62         0            17611

CORRECTNESS, again and on these shapes: C is bit-exact (0 mismatches) at every
shape and both M; A is not, as expected.

THE RESULT AT M=1 IS THE OPPOSITE OF THE WORRY: C is FASTER than A at M=1 on
every projection shape (0.84x .. 0.93x). At M=28 C costs 1.31x .. 2.62x.
The decode path -- the one where the Q4 token gate actually failed -- is M=1.

Weighted 48-projection total (GPT-2 has 12 of each of the four projections, so
the weights are equal), epilogue-only, M=1:
  A  12 x (1458+932+1446+1267) = 61.2 ms
  C  12 x (1226+846+1297+1176) = 54.5 ms
  C/A = 0.89

READ THIS BEFORE USING THE RATIO
  These per-call invoke times contain a FIXED per-invocation cost that both
  candidates pay -- notably the blob validation, which walks the whole weight
  blob on every call. At M=1 that fixed term is a large fraction of the number:
  the epilogue-only call here (~1.3 ms for K768 N3072) is close to B2's measured
  cost for the whole FUSED projection (61 ms / 48 = 1.27 ms per projection,
  dot AND epilogue). An epilogue alone cannot really cost what dot+epilogue
  costs; the common fixed term is what makes them look similar.
  Consequently this carrier UNDERSTATES the true epilogue-to-epilogue ratio in
  both directions, and it cannot settle the production question by itself --
  which is precisely why the work order requires carrier 2.

CARRIER 2 -- END-TO-END PROJECTION  [NOT STARTED]
-------------------------------------------------
Required: A = the current mode-17 fused algorithm; C-diagnostic = the same HVX
integer dot but with the int32 partial explicitly spilled to memory and read
back, then the scalar IEEE epilogue. That spill/read is the cost C really has to
pay in production, because mode 17 today consumes the partial in-register and
never materialises it.

This needs a new diagnostic fused kernel (dot -> spill -> scalar epilogue) which
does not exist yet. It was NOT started, so:
  - the per-bucket device timings (integer dot / partial spill / partial read /
    scalar epilogue / output write) are NOT measured;
  - the decision table CANNOT be evaluated, because its C/A input is the
    end-to-end ratio, not the epilogue-only one;
  - no estimated full M=1 decode wall clock is offered, since quoting one from
    carrier 1 alone would let the CPU-side fixed cost hide the kernel ratio,
    which the work order explicitly forbids.

WHERE THE DECISION TABLE STANDS
  Not evaluable yet. What is known: at M=1 the epilogue-only ratio is 0.89x
  weighted, i.e. far inside the <=2x band, and at M=28 it is up to 2.62x. If the
  spill/read cost at M=1 turns out small, C lands in the "production candidate"
  band; if it is large, it moves toward the opt-in band. That is exactly the
  measurement that is missing.


CARRIER 2 -- END-TO-END FUSED PROJECTION  [COMPLETE]
----------------------------------------------------
C-diagnostic kernel: the SAME integer dot as mode 17 (same HVX instructions,
same tile order, same Q4 asum correction -- built by rewriting exactly one
region of fused.KERNEL_C so the dot cannot drift), with the int32 partial for
each (tile, d) written to a TILE-LOCAL scratch and a scalar IEEE epilogue
reading it in ascending d. Scratch is D x 64 int32, reused every tile:
768 B at D=3, 3072 B at D=12. partial_ddr_bytes = 0 -- the full [M, D, N] is
never materialised.

Builds: A ec7686d0 (fused.kernel_c(), mode 17 algorithm), C 2bb84045.
Disassembly gate on C: vrmpy 16 (A also 16 -- same dot), sfmpy 5, sfadd 4,
qf32 0, FMA 0. PASS.
Fair carrier: same resident runner, same blob, same activation and output sizes,
same validator and fixed overheads, same mode 17 adapter; A and C alternated
call-for-call inside one open session; warmup 10, timed 50; device-side
invoke_us only.

  shape        M    A invoke_us   C invoke_us   C/A    C bit-mismatch  A envelope
  K768 N2304   1        2310         2004      0.87          0           pass
  K768 N2304  28       15963        16940      1.06          0           pass
  K768 N768    1        1200         1095      0.91          0           pass
  K768 N768   28        5580         5790      1.04          0           pass
  K768 N3072   1        2576         2342      0.91          0           pass
  K768 N3072  28       33210        35482      1.07          0           pass
  K3072 N768   1        2348         2205      0.94          0           pass
  K3072 N768  28       27446        31972      1.16          0           pass

C is BIT-EXACT at every shape and both M. A keeps its existing envelope.

DECISION TABLE
  GPT-2 has 12 of each of the four projections, so the weights are equal.
  M=1  48-projection total:  A 101.2 ms   C 91.7 ms   C/A = 0.906
  M=28 48-projection total:  A 986.4 ms   C 1082.2 ms   C/A = 1.097
  One prefill (M=28) + 15 M=1 decodes, kernel time only:
       A 2.50 s    C 2.46 s    C/A = 0.982

  M=1 C/A = 0.91 <= 2x  =>  C QUALIFIES AS A Q4 FIDELITY PRODUCTION CANDIDATE
  under the pre-registered rule.

  C is FASTER than A at M=1 on every projection shape, and the 16-token total is
  also slightly cheaper (0.982x), because the decode steps outnumber the one
  prefill 15 to 1. The M=28 penalty is real but small (1.04x .. 1.16x) and is
  reported here as the necessary cost rather than diluted with CPU-side time --
  no CPU-side number appears anywhere in this table.

  Why C wins at M=1: the vector epilogue's fixed work per call (the D*N weight
  scale validation and the per-column safety mask, both paid whether M is 1 or
  28) is not amortised by a single row, while the scalar epilogue simply does
  M*N*D flops. At M=28 the vector path amortises and comes out ahead.

NOT MEASURED -- DEVICE-SIDE BUCKETS
  The six buckets (integer dot / partial VTCM write / partial VTCM read /
  scalar epilogue arithmetic / output write / validator-setup) are NOT measured.
  That needs per-bucket timers inside the kernel, which this build does not have,
  and the sum-closure check against invoke_us therefore was not performed. No
  host-side residual was used to guess them. The C/A ratios above are whole-call
  invoke_us and do not depend on the bucket split.

  Also note: the scratch is a 128-byte-aligned tile-local array, not an
  explicitly VTCM-allocated buffer. It is tile-local and never reaches DDR
  (partial_ddr_bytes = 0), but this run does not prove VTCM residency, so
  partial_vtcm_bytes is reported as scratch bytes (768 B / 3072 B) with that
  caveat rather than as a verified VTCM figure.
