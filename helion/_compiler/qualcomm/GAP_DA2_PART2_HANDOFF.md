D-A2 Part 2 -- TWO Q4 REAL c_fc PROJECTION BOARD MANIFESTS (Worker-A)
====================================================================
Two `phase_d.gpt2_projection_codegen_q4.v1` manifests for real GPT-2 layer-0
`transformer.h.0.mlp.c_fc`, against Worker-B's Q4 schema (`04e65fb1`) + canonical
(`3b6603b6`). No board, no 48-projection. Q8 manifests / assets untouched.

BOARD DIR (Phase-D Q4 only, separate from Q8): `test/qualcomm_phase_d_q4_manifests/`
: `Q4_M1.json`, `Q4_M28.json`.

FROZEN IDENTITY
```
schema        phase_d.gpt2_projection_codegen_q4.v1
module        transformer.h.0.mlp.c_fc   layout Q4 / id 2   N=3072 K=768 D=3   M=1 / 28
body_length   1179648  (K*N/2, int4)
compiler_commit d0d0b846ab7f4b5ae1601ac50d8e7bf6b705981a   (D-A2)
partial_build_id  807eb63ccc5d9c3c2d25fa0a04bab0ad   (Q4 double-corrected;
                  distinct from Gap B Q4 slow/fast, Phase-D Q8 e654b0cc, epilogue)
partial_symbol    _hexkl_q4_corrected_partial_slow
epilogue_build_id 1bad9fa393cb3975518b883bdeae6a6e   (accepted scalar epilogue)
epilogue_symbol   _hexkl_q8_epilogue_helion_q8_scalar_epilogue
correction { stored_nibble=logical+8, logical_range=[-8,7],
             weight_midpoint_correction=-8*sum_act_per_m_d,
             activation_zero_point_correction=-zp_u8*logical_sumw,
             correction_owner=partial_kernel, sumw_semantics=logical_int4,
             sumw_consumed_by_partial=true, sumw_consumed_by_epilogue=false }
rpc_total 2   wscale_and_sumw_same_blob true   bias_on_host_after_epilogue true
forbidden {mode16,mode17,mode18,old_q4_partial,handwritten,host_fallback} all false
silicon_numerics not_tested
```
The eleven canonical hashes bound VERBATIM from B's `cfc_golden/manifest.json`
via the same `_HASH_MAP` (blob=hpk1_blob, body=packed, scale=wscale,
sumw=logical_sumw); A recomputes none.

GATES (all green)
* both pass Worker-B's REAL `validate_q4_projection_manifest` (04e65fb1);
* eleven canonical hashes + shape == golden; exactly the two Q4 cases;
* rejection controls: stored-nibble sumw, a missing correction, old/Q8 partial id,
  body_length != K*N/2, rpc != 2, bias-order false, Q8 schema-string -- all rejected.
Tests: test/test_qualcomm_phase_d_q4_manifests.py (11).

DELIVERY: effective Q4 board tip = this commit (one commit; the Q4 schema has no
self-reference field); dir `test/qualcomm_phase_d_q4_manifests/`; compiler_commit
d0d0b846; Q4 partial 807eb63c...; epilogue 1bad9fa3. Stop: no board, no 48.
Worker-B (D-B2 Part 1) runs the QCS8550 two-case verdict. Q8/Q4 four cases green
unlocks the 48-projection expansion; lm_head stays UNSUPPORTED.
