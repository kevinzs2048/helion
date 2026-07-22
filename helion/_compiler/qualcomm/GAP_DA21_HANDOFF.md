D-A2.1 -- Q4 corrected-partial DEVICE RUN ENTRY (runtime fix)
============================================================
Baseline `a19ef27b`. Worker-B correctly found the D-A2 handoff had the Q4 kernel /
build / manifests all passing the pre-gates but no real device invoke method --
only HostRefRunner (a host mock). This adds the missing runner method. RUNTIME
ONLY: the numeric kernel, generated source, build id and both Q4 manifests are
byte-for-byte unchanged.

WHAT CHANGED
* HelionDeviceJitRunner.run_q4_corrected_partial(compute_source, act, blob, azp,
  m, n, k, path="slow") -> (int32[M,D,N], evidence). Symmetric to
  run_q8_corrected_partial: path='slow' only (else fail-loud), calls the existing
  build_q4_corrected_partial, B2.3 bounded session pool, ONE RPC, no host
  fallback, no transparent retry.
* Marshalling: in0 contiguous uint8 act (M*K) | in1 full Q4 HPK1 blob | in2
  contiguous int32 zp_u8[M] (M*4) | out0 M*(K//256)*N*4, mode 256; output decoded
  int32 [M,D,N] order [m][d][n]. Fail-loud on wrong dtype / act shape / azp shape /
  short blob / non-slow path.
* Evidence: execution="device", build_id=807eb63ccc5d9c3c2d25fa0a04bab0ad,
  symbol=_hexkl_q4_corrected_partial_slow, mode 256, rpc 1, request/session id,
  act/blob/body/sumw/azp/output SHA256 + exact byte counts, layout_id 2, M/N/K/D,
  weight_midpoint_correction + activation_zero_point_correction + correction_owner=
  partial_kernel, sumw_semantics=logical_int4, bounded pool + canary + resident/
  cache, host_fallback=False.

IDENTITY PRESERVED (verified)
* Q4 build id still 807eb63ccc5d9c3c2d25fa0a04bab0ad; generated source unchanged;
* Q4_M1/Q4_M28 manifests byte-identical (compiler_commit stays d0d0b846 -- the
  ARTIFACT SOURCE commit, per the work order; this runtime commit is reported
  separately below);
* Q8 runtime unregressed.
Tests: test/test_qualcomm_phase_d_q4_runtime.py (10) -- method symmetry, fail-loud,
a fake device session sees the three in-buffers + out length, device evidence, and
that a HostRefRunner cannot masquerade as device. 97 phase-d + regression green.

DELIVERY
* runtime commit / effective tip = this commit;
* compiler_commit in the manifests unchanged = d0d0b846 (artifact source);
* Q4 partial build id 807eb63c... ; epilogue 1bad9fa3... ; manifests + kernel
  identical. B rebuilds the integration branch from THIS tip and calls
  HelionDeviceJitRunner.run_q4_corrected_partial (HostRefRunner is host-test only).
