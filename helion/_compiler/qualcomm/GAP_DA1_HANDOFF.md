D-A1 HANDOFF -- Q8 zero-point-corrected compiler partial (Worker-A)
==================================================================
Retains D-A0 `8e11cca8`; not on board, not expanded to 48; Q4 not implemented.

DELIVERED
* GAP_DA1_CONTRACT_AUDIT.md -- the frozen torchao Q8 activation contract.
* q8_corrected_partial_emit.py -- SLOW corrected partial emitter
  (corrected = raw uint8 dot - azp[m]*sumw[d,n], in-kernel). FAST HVX deferred.
* q8_corrected_partial_device.py + device_jit.build_q8_corrected_partial /
  run_q8_corrected_partial -- mode 256, in2=azp int32[M], reads sumw from the blob;
  build id e654b0cc... (!= Gap B q8 partial ids), fresh v73 = DSP6 scalar, qf32/
  vrmpy=0.
* phase_d_projection.py -- Q8 projection re-wired: corrected-partial RPC -> scalar
  epilogue RPC -> host bias. RPC=2; the first-RPC partial is not host-altered;
  evidence carries the correction provenance. Q4 fails loud (deferred).
* 15 host + structural + device tests.

FOR WORKER-B (D-B0 §2): the exact contract A binds --
  u8 = q_s8+128 ; z_u8 = z_s8+128 (int32 [M]) ; sumw[d,n] = SUM_{k in d} w_i8[k,n]
  corrected[m,d,n] = SUM_k u8*w_i8 - z_u8[m]*sumw[d,n]
  out = bias + ascale[m] * SUM_d (fp32(corrected[m,d,n]) * wscale[d,n])
A needs from B's frozen c_fc canonical: quantized act bytes (u8), ascale, z_u8
(or z_s8 + the +128 convention), logical/packed weight, per-group wscale, logical
sumw, bias, and torchao output; plus a report of whether z is nonzero per case
(and a nonzero probe if some case is 0).

CONVERGENCE: A ships Q8 corrected partial -> B validates Q8 M1/M28 corrected
partial + epilogue + bias + RPC/provenance on QCS8550 -> then A implements the Q4
double-correction target -> Q8/Q4 four cases green -> expand to 48 projections.
lm_head stays explicitly UNSUPPORTED (N-tail 17), adjudicated separately.
