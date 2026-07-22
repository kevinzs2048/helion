D-A1 -- REAL torchao ACTIVATION ZERO-POINT CORRECTION CONTRACT (Q8)
==================================================================
Worker-A. The D-A0 chain was bit-exact vs the Gap B activation contract (uint8 dot,
sumw unconsumed) but NOT equivalent to real torchao GPT-2, which uses per-token
ASYMMETRIC activation quantization. D-A1 freezes and implements the missing zero-
point correction. `8e11cca8` (D-A0) is retained; its bare path is the "Gap B
activation contract", not torchao-compatible.

1. INTEGRATION CONTRACT (read-only, from activation_bridge.py + pack_format)
   * activation: torchao per-token int8 dynamic. Quantized q_s8 [M,K] int8; carried
     to the kernel as uint8 u8 = q_s8 + 128 (exact [-128,127]->[0,255]).
   * per-token scale ascale [M] fp32 (finite); zero point z_s8 [M] int8 in
     [-128,127] (0 in the symmetric case); carried as z_u8 = z_s8 + 128, int32
     [M] in [0,255].
   * weight scale group: per (K-block, column) [D,N], D=K/256, group size 256
     along K (wscale, fp32).
   * HPK1 sumw section IS the per-[d,n] LOGICAL weight sum:
     sumw[d,n] = SUM_{k in K-block d} w_i8[k,n] (pack_format.sumw_for), int32,
     validated since M5 but never consumed by the partial until now.
   * Q4 sumw is the LOGICAL [-8,7] weight sum (build_blob calls sumw_for on the
     logical int8 tensor), NOT the stored-nibble sum -- so the future Q4 double
     correction uses logical_sumw. (Q4 is deferred; noted for the record.)
   * zero point nonzero in real c_fc M1/M28: torchao dynamic per-token ASYMMETRIC
     quantization produces generally-nonzero z per token for real GPT-2
     activations; the exact per-case values are Worker-B's frozen canonical
     (D-B0 must report any case where z happens to be 0 and add a nonzero probe).

2. FROZEN CORRECTION (Tech Lead ruling) -- IN the compiler partial kernel
   ```
   Q8: corrected[m,d,n] = SUM_k u8[m,k]*w_i8[k,n]  -  z_u8[m] * sumw[d,n]
   ```
   The correction is applied PER (m,d,n), BEFORE the epilogue reduces D, so it is
   EXACT (unlike the existing host rank-one bridge, which corrects after D-collapse
   and is only envelope-correct). sumw is read from the SAME full HPK1 blob; the
   accepted scalar epilogue still consumes only corrected-partial + wscale + ascale
   and is NOT modified. Host must not alter the first-RPC output.

3. Q8 PHASE-D TARGET (Gap B q8_partial source/build id NOT modified)
   New `q8_corrected_partial_emit.emit_q8_corrected_partial_slow_c` +
   `q8_corrected_partial_device` (mode 256): in0 uint8 act[M,K]; in1 full Q8 HPK1
   blob (kernel reads body@packed_off + sumw@sumw_off); in2 int32 azp[M] (a
   different frozen torchao dtype would be losslessly widened in the adapter);
   out0 corrected int32[M,D,N]. Adapter validates + slices + calls; the azp*sumw
   correction is IN the kernel. New reproducible build id
   e654b0ccb69d8b9e303d31b69e49404c (SLOW), distinct from the Gap B q8 partial ids.
   FAST HVX corrected kernel is DEFERRED (its int32 vector-by-scalar multiply
   intrinsic must be pinned and confirmed on silicon; an HVX kernel cannot be
   host-verified). SLOW is the host-bit-exact golden D-A1 ships.

4. VERIFIED (host, board-free; Worker-B owns the QCS8550 authority)
   real layer-0 mlp.c_fc (K768,N3072), Q8, M=1/M=28:
   * corrected partial == the independent (raw - azp*sumw) formula;
   * azp=0 degenerates to the Gap B raw partial bit-exact;
   * the old uncorrected path is proven NON-equivalent for nonzero azp;
   * negative controls falsified: missing correction, sign reversal, per-token
     mis-applied as per-tensor, wrong sumw group;
   * chain: corrected-partial RPC -> scalar epilogue RPC -> host bias-after; RPC=2;
   * evidence adds activation_zero_point_correction, correction_owner=partial_kernel,
     torchao_compatible, sumw/azp hashes, sumw_consumed_by_partial=True /
     _by_epilogue=False.
   Tests: test/test_qualcomm_phase_d_projection.py (15).
