D-A2 -- Q4 DOUBLE-CORRECTED COMPILER PARTIAL (Worker-A)
======================================================
Q8 board-validated (D-B1 `dc86f20c`) and frozen; `9c529c67`/`a0355e06` and all
build ids untouched. D-A2 adds the Q4 double correction. No manifest, no board, no
48-projection, no lm_head.

CONTRACT (both corrections IN the partial kernel)
    corrected[m,d,n] = Σ_k a_u8[m,k]·stored_nibble[k,n]      (stored = logical+8)
                       - 8·Σ_k a_u8[m,k]                       (weight midpoint)
                       - zp_u8[m]·logical_sumw[d,n]            (activation zero point)
logical weight [-8,7]; logical_sumw[d,n]=Σ_{k in block d} logical_int4[k,n] is the
Q4 blob's own sumw section (LOGICAL, not stored-nibble); the accepted scalar
epilogue consumes the corrected partial unchanged and reads no sumw.

DELIVERED
* q4_corrected_partial_emit.py -- SLOW emitter (Gap B q4 nibble decode + -8·Σact +
  -zp_u8·logical_sumw). FAST HVX deferred (host-unverifiable intrinsic).
* q4_corrected_partial_device.py + device_jit.build_q4_corrected_partial -- mode
  256, in0 uint8 act, in1 full Q4 blob (layout 2, body K*N/2; kernel reads body +
  logical sumw), in2 int32 zp_u8[M], out0 corrected int32[M,D,N]; adapter only
  validates + slices + calls (no nibble/sum_act/zp arithmetic). Reproducible
  shape-agnostic build id 807eb63ccc5d9c3c2d25fa0a04bab0ad -- distinct from Gap B Q4 slow/fast, the
  Phase-D Q8 corrected id (e654b0cc), and the epilogue (1bad9fa3).
* phase_d_projection: Q4 backend wired (corrected partial -> scalar epilogue ->
  host bias; RPC=2; first-RPC partial not host-altered; Q8 path byte-for-byte
  unchanged). Evidence adds weight_midpoint_correction=True,
  activation_zero_point_correction=True, correction_owner=partial_kernel,
  sumw_semantics=logical_int4, sumw_consumed_by_partial=True/_epilogue=False, and
  zp/sumw/body/intermediate-partial hashes. HostRefRunner.run_q4_corrected_partial
  is the board-free device reference.

VERIFIED (host, board-free; Worker-B owns QCS8550)
* the emitted Q4 kernel is FULL-ELEMENT bit-exact vs B's frozen Q4_M1/Q4_M28
  corrected_partial (3b6603b6); the full chain matches B's prebias and postbias;
* zp=0 degenerates to the Gap B corrected-logical Q4 partial;
* stored-nibble-sumw (instead of logical) is falsified; missing/flipped
  corrections falsified;
* fresh v73 build = DSP6 ELF, scalar nibble decode, both integer corrections, and
  qf32/vrmpy/FMA/old-Q4-symbol = 0.
Tests: test/test_qualcomm_phase_d_q4.py + the phase-d projection suite (92 green).

NEXT (after B freezes the Q4 schema, D-B2 Part 0): A generates Q4_M1/Q4_M28
manifests against `phase_d.gpt2_projection_codegen_q4.v1`. Q8/Q4 four cases green
unlocks the 48-projection expansion + end-to-end generation. lm_head stays
UNSUPPORTED.
