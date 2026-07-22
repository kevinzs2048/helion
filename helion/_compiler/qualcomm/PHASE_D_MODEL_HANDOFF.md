D-A3.1 -- PHASE-D MODEL BACKEND INTERFACE HANDOFF (Worker-A -> Worker-B)
=======================================================================
This declares the ACTUAL model-level compiler interface Worker-B's D-B3.0 model
schema must consume, VERBATIM -- not to be guessed from the source. It freezes the
D-A3 backend (`44b3369b`), the two build ids per dtype, and the 48-module routing.
The `lm_head` N-tail is NOT developed here (host_tail_reference only). Numeric
correctness of a projection is the D-A1/D-A2 canonical tests; this document is the
orchestration/provenance contract, board-free-verified through `HostRefRunner`.

Source of truth: `helion/_compiler/qualcomm/phase_d_model.py` (backend) and
`phase_d_projection.py::run_projection_helion_codegen` (per-projection chain).
Contract tests: `test/test_qualcomm_phase_d_model.py` (13, all passing host-side).


1. `GPT2CompilerBackend` -- CONSTRUCTION AND CALL SIGNATURES
-----------------------------------------------------------
    GPT2CompilerBackend(runner, dtype)
      runner : a device runner object (the real `HelionDeviceJitRunner` on
               silicon; `HostRefRunner` for host verification). ONE instance is
               shared for the whole generation session (see 3).
      dtype  : "q8" | "q4"  (anything else raises ValueError -- explicit selector,
               no env var, no monkeypatch, no global mutable state).

  Per-projection call (invoked 48x per model forward):

    res = backend.run_projection(layer, module, act_u8, weight_blob,
                                 ascale, azp, bias, n)
      layer       : int 0..11
      module      : one of ("attn.c_attn","attn.c_proj","mlp.c_fc","mlp.c_proj");
                    anything else raises ValueError (fail-loud, see 9).
      act_u8      : np.uint8  [M, K]   activation, torchao (q_s8 + 128)
      weight_blob : bytes               the COMPLETE HPK1 blob (body+scale+sumw)
      ascale      : np.float32 [M]      activation per-row (per-token) scale
      azp         : np.int32  [M]       u8-domain activation zero point (z_s8 + 128)
      bias        : np.float32 [N]      GPT-2 projection bias
      n           : int                 output columns N (must equal PROJECTION
                                        shape's N for that module)
    Returns a `ProjectionResult` (see 6). Internally accumulates one evidence
    record onto `backend.ev` (see 7).

  Boundary recorders (non-compiler ops, recorded truthfully -- see 8):

    backend.record_host_boundary(kind, layer=None, detail="")
    backend.record_lm_head(M=<int>)


2. Q8/Q4 INPUT QUANTIZATION, BLOB, BIAS, LAYOUT, OUTPUT
------------------------------------------------------
  * Activation: per-token asymmetric uint8. `act_u8 = q_s8 + 128`,
    `azp = z_s8 + 128` (u8 domain). `ascale` is the per-row fp32 scale [M].
  * Weight blob: the complete HPK1 blob. Layouts:
      Q8 -> LAYOUT_HELION_Q8X4X2_KBLOCK_V1 (layout_id 1)
      Q4 -> LAYOUT_HELION_Q4X4X2_KBLOCK_V1 (layout_id 2)
    `wscale` [D,N] is read from the blob's OWN scale section (D = K/256); it is the
    exact wscale the epilogue consumes. The HPK1 `sumw` section is read by the
    corrected-partial kernel for the zero-point correction and consumed by neither
    the epilogue nor the host recompute.
  * Corrections (owner = the partial kernel, "correction_owner":"partial_kernel"):
      Q8: corrected_partial = Sum(act_u8 * w_i8) - azp[m] * sumw[d,n]
      Q4: stored nibble = logical+8, logical range [-8,7];
          corrected_partial = Sum(act_u8 * logical_int4)
                              - azp[m] * logical_sumw[d,n]   (double correction;
          the -8*Sum_act weight-midpoint term is folded in the partial kernel).
      "sumw_semantics": "logical_int8" (Q8) / "logical_int4" (Q4).
  * Bias: added on the HOST, AFTER the fp32 epilogue (GPT-2 semantics). Never
    moved into a compiler kernel. "bias_executed_on":"host",
    "bias_after_epilogue":true.
  * Output: fp32 [M, N] (post-bias) in `res.output`; the epilogue's pre-bias fp32
    [M,N] is `res.pre_bias`.


3. RUNNER LIFECYCLE / SHARING
-----------------------------
  * ONE runner instance is injected at construction and used for EVERY projection
    of EVERY forward in the generation session. The backend never swaps or
    reconstructs it (contract test: `test_single_shared_runner_across_a_
    generation_session`).
  * The corrected-partial and scalar-epilogue artifacts are SHAPE-AGNOSTIC
    (M/N/K/D are runtime). So a whole session uses exactly TWO device build ids
    per dtype (one partial + one epilogue). The build cache hits after the first
    build of each; the static weight blobs are uploaded once and reused -- no
    per-token recompile, no per-token re-upload (contract test:
    `test_static_artifacts_and_weights_not_recompiled_per_token`).
  * `HostRefRunner` is board-free (no SDK/ADB/registry); it computes the exact
    int32 partial and scalar-IEEE epilogue the device produces. It is NOT the
    silicon authority -- board numerics are Worker-B's.


4. THE FOUR SUPPORTED MODULES (K/N) + lm_head
---------------------------------------------
    module        |  K   |  N   | per model
    --------------|------|------|----------
    attn.c_attn   | 768  | 2304 | 1 (x12 layers)
    attn.c_proj   | 768  |  768 | 1 (x12 layers)
    mlp.c_fc      | 768  | 3072 | 1 (x12 layers)
    mlp.c_proj    | 3072 |  768 | 1 (x12 layers)
  => 12 layers x 4 = 48 compiler projections per model forward.
    lm_head       | 768  |50257 | host_tail_reference (N%64=17; NOT compiler,
                                   NOT one of the 48; see 8).
  Support rule: compiler artifact requires K%256==0 AND N%64==0. Any other shape
  raises `ProjectionUnsupported` (see 9).


5. THE TWO RPCs PER PROJECTION (ORDER IS FIXED)
-----------------------------------------------
    RPC 1  corrected integer partial -> int32 [M, D, N]
             Q8 symbol `_hexkl_q8_corrected_partial_slow`
             Q4 symbol `_hexkl_q4_corrected_partial_slow`
             (path "slow"; corrections IN this kernel)
    RPC 2  scalar fp32 epilogue -> fp32 [M, N]
             symbol `_hexkl_q8_epilogue_helion_q8_scalar_epilogue`
             consumes the SAME partial bytes from RPC 1 + wscale[D,N] + ascale[M].
    (host)  bias add, after RPC 2.
  Exactly two device RPCs per projection ("rpc_total":2). No mode 16/17/18
  handwritten kernel, no host recompute/golden substitution of the partial, no
  layout change between the RPCs. Continuity: the sha256 of the RPC-1 output
  equals the RPC-2 input partial sha ("intermediate_partial_continuous":true).


6. `ProjectionResult` (per-call return)
---------------------------------------
    res.output    : fp32 [M,N]   AFTER host bias
    res.pre_bias  : fp32 [M,N]   epilogue output BEFORE bias
    res.partial   : int32 [M,D,N] the RPC-1 corrected partial
    res.evidence  : dict          (see 7; also accumulated on backend.ev)


7. EVIDENCE STRUCTURE
---------------------
  7a. PER-PROJECTION -- `res.evidence` (also appended to
      `backend.ev.compiler_projections`), with `layer`/`module`/`dtype` added by
      the backend. Keys B's schema should freeze:
        module, backend="helion_codegen", source_origin="helion_codegen", quant,
        layer, module, dtype,
        execution, partial_execution, epilogue_execution,   <-- see 7c (NEW)
        M, N, K, D,
        partial_path="slow",
        partial_build_id, epilogue_build_id, partial_symbol, epilogue_symbol,
        rpc_total=2,
        intermediate_partial_sha256, intermediate_partial_continuous=true,
        activation_zero_point_correction=true,
        weight_midpoint_correction (true iff Q4),
        correction_owner="partial_kernel",
        sumw_semantics ("logical_int8"|"logical_int4"),
        torchao_compatible=true,
        input_act_sha256, input_blob_sha256, packed_body_sha256,
        sumw_sha256, wscale_sha256, ascale_sha256, azp_sha256,
        output_sha256, pre_bias_sha256,
        bias_executed_on="host", bias_after_epilogue=true,
        sumw_consumed_by_partial=true, sumw_consumed_by_epilogue=false,
        resident_hit, session_pool, canary_ok,           <-- see 10
        handwritten_mode_16_17_18_used=false, host_fallback=false.

  7b. PER-FORWARD -- `backend.ev.summary()`:
        dtype,
        n_compiler_projections   (must be 48),
        total_rpc                (must be 96 = 48x2),
        distinct_partial_build_ids   (exactly one id, per dtype),
        distinct_epilogue_build_ids  (exactly one id),
        distinct_execution,          <-- see 7c (NEW)
        all_execution_device,        <-- see 7c (NEW)
        any_host_fallback=false,
        any_handwritten=false,
        lm_head (see 8),
        n_host_boundaries.

  7c. EXECUTION PROVENANCE (added in D-A3.1). Each RPC's runner evidence carries
      `execution` ("device" on the real runner, "host-ref" on HostRefRunner).
      run_projection lifts BOTH into the per-projection evidence:
        partial_execution   = RPC-1 runner execution
        epilogue_execution  = RPC-2 runner execution
        execution           = that value iff BOTH agree, else "mixed"
      ("mixed" is a fail-loud tell that one stage was substituted). The summary
      rolls up `distinct_execution` and `all_execution_device`. This is an
      evidence-only addition: build ids, routing, and numerics are unchanged.


8. ASSERTING `execution="device"`
---------------------------------
  On silicon (`HelionDeviceJitRunner`), assert per call:
        p["execution"] == "device"
        p["partial_execution"] == "device" and p["epilogue_execution"] == "device"
  and per forward:
        summary()["all_execution_device"] is True
        summary()["distinct_execution"] == ["device"]
  Under `HostRefRunner` these read "host-ref"/False (contract test
  `test_execution_field_present_and_propagated`) -- proving the field propagates
  and would read "device" on the board. B's D-B3.0 schema requires per-call
  `execution=device`; this field is how it is asserted.


9. FAIL-LOUD BOUNDARIES (never silently downgraded)
---------------------------------------------------
  * Unknown `module` (not one of the 4) -> ValueError.
  * Unknown `dtype` -> ValueError.
  * Unsupported (K,N) under helion_codegen -> `ProjectionUnsupported` -- never
    downgraded to a handwritten kernel or the host (contract tests
    `test_unsupported_shape_fails_loud_not_downgraded`,
    `test_unsupported_module_fails_loud`).
  * `host_fallback` and `handwritten_mode_16_17_18_used` are always False on the
    compiler path; a True in either is a contract violation, not a fallback.


10. CACHE / BUILD / UPLOAD / POOL / CANARY FIELDS
-------------------------------------------------
  Propagated from the RPC-1 runner evidence into per-projection evidence:
    resident_hit   (ev_p "session_cache_hit") -- build cache / weight residency hit
    session_pool   (ev_p "session_pool")      -- the bounded device pool identity
    canary_ok      (ev_p "canary_ok")         -- device canary check passed
  Under HostRefRunner: resident_hit=True, session_pool="host-ref (no board)",
  canary_ok=True. On silicon B reads the real pool/cache/canary from the device
  runner; "no per-token recompile/upload" is asserted via one build id per dtype
  across the whole session AND resident_hit True on every RPC.


11. lm_head BOUNDARY
--------------------
  `backend.record_lm_head(M=...)` sets `backend.ev.lm_head`:
    {module:"lm_head", K:768, N:50257, M, status:"host_tail_reference",
     execution:"host", compiler:false, reason:"N=50257 not a multiple of 64
     (tail 17)"}.
  It is NOT counted among the 48 compiler projections and NOT a compiler kernel.
  N-tail compiler support is a separate future task, out of scope for Phase D.


12. ARTIFACT IDENTITY (frozen -- from GPT2_48_PROJECTION_IDENTITY.md)
--------------------------------------------------------------------
    dtype  partial build id                       partial symbol
    Q8     e654b0ccb69d8b9e303d31b69e49404c        _hexkl_q8_corrected_partial_slow
    Q4     807eb63ccc5d9c3c2d25fa0a04bab0ad        _hexkl_q4_corrected_partial_slow
    epilogue (both): 1bad9fa393cb3975518b883bdeae6a6e
             symbol   _hexkl_q8_epilogue_helion_q8_scalar_epilogue
  `pdm.artifact_identity_table(dtype)` returns the full {module: {...}} table;
  `pdm.verify_artifact_identity(dtype)` (SDK-gated) re-derives the ids from a
  fresh build and asserts no drift.


13. CONVERGENCE (per Tech Lead)
-------------------------------
  This handoff is D-A3.1. Next, B freezes the model schema (e.g.
  `phase_d.gpt2_model_codegen.v1`) against THIS interface -- do not guess it.
  Then A does D-A3.2: emit Q8/Q4 model-level handoff/manifests binding the 48
  modules' static assets + the identity table above. Then B builds the final
  integration (Q8 then Q4) and runs three prompts x 16 tokens. Every model forward
  must show 48 device projections, each exactly 2 RPCs; the TOTAL RPC count is
  derived from B's AUDITED real forward count (do not hard-code 48x(1+16); the
  usual semantics is 16 forwards -> 768 projections -> 1536 RPCs, but the audited
  number governs). Phase D closes only when Q8/Q4 tokens align with torchao,
  projections are bit-exact vs B's host bridge, logits/hidden/KV pass the judge,
  and provenance is all green.


OPEN ITEM FOR THE TECH LEAD
---------------------------
The execution-provenance field (7c/8) is an evidence-only addition made in D-A3.1
because B's schema requires a per-call `execution=device` assertion and the D-A3
projection evidence had no top-level `execution` field (only the per-RPC runner ev
carried it). Build ids, 48-module routing, and numerics are unchanged; 13 host
tests pass. If you consider this outside the D-A3 freeze, say so and I will revert
it and instead document assertion via `session_pool`/`canary_ok` only.
