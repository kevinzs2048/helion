D-A1 Part 2 -- TWO Q8 REAL c_fc PROJECTION BOARD MANIFESTS (Worker-A)
====================================================================
Two `phase_d.gpt2_projection_codegen.v1` manifests for the real GPT-2 layer-0
`transformer.h.0.mlp.c_fc`, bound to Worker-B's frozen schema (`c57aba84`) and
canonical (`3b6603b6`). No board, no Q4, no 48-projection expansion. No kernel or
build-id change.

BOARD MANIFEST DIRECTORY (Phase-D only, separate from Gap B / Q4)
`test/qualcomm_phase_d_manifests/` : `Q8_M1.json`, `Q8_M28.json`.

FROZEN IDENTITY (real artifacts)
```
schema        phase_d.gpt2_projection_codegen.v1
module        transformer.h.0.mlp.c_fc   layout Q8   N=3072 K=768 D=3   M=1 / 28
compiler_commit 9c529c67a1f2b2d80d77f41f0d83285dd2af529d   (D-A1)
partial_build_id  e654b0ccb69d8b9e303d31b69e49404c
partial_symbol    _hexkl_q8_corrected_partial_slow
epilogue_build_id 1bad9fa393cb3975518b883bdeae6a6e   (accepted scalar epilogue)
epilogue_symbol   _hexkl_q8_epilogue_helion_q8_scalar_epilogue
model_state_sha256 dba84d2c855de566de82c528dfbb95cca860ca1e9fe345cfc0abbb53fb7460af
activation_zero_point_domain uint8   correction_owner partial_kernel   rpc_total 2
wscale_and_sumw_same_blob true   bias_on_host_after_epilogue true
forbidden {mode16,mode17,mode18,old_gap_b_partial,handwritten,host_fallback} all false
silicon_numerics not_tested
```
The eleven canonical hashes (act_u8, blob, body, scale, sumw, ascale, zp_u8, bias,
corrected_partial, prebias, postbias) are bound VERBATIM from B's
`cfc_golden/manifest.json` via B's own `_HASH_MAP` (blob=hpk1_blob, body=packed,
scale=wscale, sumw=logical_sumw); A recomputes none.

GATES (all green)
* both pass Worker-B's REAL `validate_projection_manifest` (c57aba84);
* both bind B's canonical hashes verbatim + shape (layout/M/N/K/D) == golden;
* exactly the two Q8 cases (preflight_q8's requirement);
* rejection controls (B's validator): zp int8 domain, old/forbidden partial id,
  correction_owner=host/epilogue, rpc != 2, bias-order false, same-blob false,
  partial==epilogue id -- all rejected.
Tests: test/test_qualcomm_phase_d_manifests.py (11) + the D-A1 projection suite.

API B's harness drives (unchanged from D-A1): the two-RPC chain corrected partial
(build e654b0cc, in2=zp_u8 int32[M], sumw from the blob) -> scalar epilogue
(1bad9fa3) -> host bias-after; RPC=2, intermediate partial hash continuous.

DELIVERY: effective Q8 Phase-D board tip = this commit; content commit = same
(schema has no self-reference field, so one commit). Stop: no board, no Q4, no 48.
Worker-B (D-B1) runs the QCS8550 two-case bit-exact + provenance judgement.
