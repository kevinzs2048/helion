# Phase F-A4.2 HANDOFF — native MLP kernels 515/516/517/519 + DSP dispatcher routing

**Track:** Worker-A (compiler emitter/runtime).
**Baseline parent (exact):** `c3b030db6ad48e0655cc38663ebcda2b82f2073b`
(`[qualcomm] docs: Phase F-A4.1 HANDOFF (docs-only)`).
**Code-only commit:** `fc0018f771e5a059a154eb0c4b9cd01528e3a335`.

## Scope delivered

The four DSP-side resident native MLP kernels, routed by the resident
dispatcher, board-free:

| mode | symbol | behavior |
|------|--------|----------|
| 515 | `helion_resident_gelu_new_f32` | GELU-new, fp64 `tanh` then cast fp32 |
| 516 | `helion_resident_requant_u8`   | asymmetric per-token requant → full 3080B envelope, u8-domain zp=12 |
| 517 | `helion_resident_cproj_q8_projection` | c_proj Q8 projection, forwards to frozen `helion_resident_q8_projection`, own symbol/call-graph node |
| 519 | `helion_resident_residual_add_f32` | fp32 tensor-tensor residual add |

Locked-requirement conformance:
- (a) each mode enters only its own native symbol;
- (b) 514 still routes to the shape-generic bias (unchanged);
- (c) **518 never introduced** — absent from generated `.c`, renderer, and dispatcher;
- (d) unknown mode keeps the explicit `HEX_ERR_BAD_MODE` rejection;
- (e) every path inherits K3 (input invalidate → entry → output flush) via the
  mode-agnostic entry seam;
- (f) 516 emits the full 3080B envelope and writes u8-domain zp=12;
- (g) 517 consumes the resident envelope directly, no host-side conversion;
- (h) 519 is an op-by-op fp32 add.

## Regression attribution — 0 new failures versus parent

**This is NOT a full-suite-clean claim.** The full regression at this tree is:

```
19 failed, 1639 passed, 10 skipped, 2832 deselected, 17 warnings in 490.64s
```

The 19 failures are **pre-existing branch baseline** (build-identity / manifest /
frozen-descriptor audits), not F-A4.2 findings. Proof by stash diagnostic:

```
git stash push -u -m fa42-wip   # exactly the 9 F-A4.2 files
# -> clean tree (only untracked PHASE_F_A3_9_DESIGN_REVIEW.md remains)
pytest <the 19 failing files>   # on the clean tree
# -> 19 failed, 212 passed  (identical node IDs, byte-for-byte)
git stash pop                   # restored, no work lost
# -> Dropped refs/stash@{0} (56e93c8e9cb07651cc9041fe50df3191551c044a)
```

**Conclusion: 0 new failures versus parent `c3b030db` (delta = 0).**

### The 19 pre-existing failing node IDs

```
test_qualcomm_phase_d_model.py::TestArtifactIdentityTable::test_identity_matches_a_fresh_rebuild
test_qualcomm_q4_epilogue_reuse_audit.py::TestEpilogueIdentityUnchanged::test_build_id_unchanged_and_distinct_from_q4_partials
test_qualcomm_q4_partial_fast_audit.py::TestFreshBuildMatchesFrozen::test_fresh_fast_disasm_and_identity
test_qualcomm_q4_partial_fast_manifests.py::TestHashesMatchFreshDescriptor::test_fresh_fast_build_matches_manifest
test_qualcomm_q4_partial_s3_audit.py::TestS3ReusesAcceptedArtifacts::test_build_ids_unchanged
test_qualcomm_q4_partial_s3_audit.py::TestS3FastStructureUnchanged::test_fresh_s3_fast_build_reproduces_frozen_structure
test_qualcomm_q4_partial_s3_stress_manifests.py::TestHashesMatchFreshDescriptor::test_fresh_build_matches
test_qualcomm_q4_partial_slow_handoff.py::TestBuildIdentity::test_shape_agnostic_one_slow_id
test_qualcomm_q4_partial_slow_handoff.py::TestV73SlowCrossCompileAudit::test_slow_is_dsp6_pure_integer_no_mode11
test_qualcomm_q4_partial_slow_manifests.py::TestHashesMatchFreshDescriptor::test_manifest_hashes_match_a_fresh_build
test_qualcomm_q4_partial_slow_v2_manifests.py::TestHashesMatchFreshDescriptor::test_manifest_hashes_match_a_fresh_build
test_qualcomm_q8_epilogue.py::TestBuildIdentity::test_shape_agnostic_distinct_from_partials
test_qualcomm_q8_partial_bridge.py::TestManifestsConformToV2::test_manifest_hashes_match_a_fresh_descriptor
test_qualcomm_q8_partial_fast_audit.py::TestFastArtifactIdentityAndCodegen::test_fast_build_id_differs_from_slow_via_path_and_source
test_qualcomm_q8_partial_fast_handoff.py::TestSixFastManifests::test_manifests_match_a_fresh_descriptor
test_qualcomm_q8_partial_stress_audit.py::TestS3ShapeAgnostic::test_s3_reuses_the_accepted_build_ids
test_qualcomm_q8_partial_stress_audit.py::TestS3FastDisasmUnchanged::test_fast_object_at_s3_has_the_frozen_counts
test_qualcomm_q8_partial_stress_handoff.py::TestStressRejectionMatrix::test_manifests_match_a_fresh_descriptor
test_qualcomm_t1_transport.py::TestRunnerLinksTheKernelsValidator::test_validator_source_is_shared_not_copied
```

None of these subjects lie in the F-A4.2 production diff.

## Targeted verification — 96 PASS

```
pytest test_qualcomm_hexagon_f_a4_2_native_kernels.py \
       test_qualcomm_hexagon_f_a2_6_mode_binding.py \
       test_qualcomm_hexagon_f_a3_4_multiinput_entry.py \
       test_qualcomm_hexagon_f_a3_4_native_artifact_gate.py \
       test_qualcomm_hexagon_f_a3_4_native_kernels.py
# -> 96 passed
```

## Renderer drift-pin

`render_resident_mlp_native_c()` == checked-in `helion_resident_mlp_native.c`,
**byte-identical**, 6039 bytes each.

## DSP6 cross-compile evidence (real SDK 6.5.0.0, hexagon-clang 19.0.07, arch v73)

- ELF machine: **QUALCOMM DSP6 Processor**
- `so_sha256`: `d11924adf5e4fbe1fbabab06e4bedc0e5480f6f3865bd5bb34cc693664cee3ed`
- `build_id`: `e9020c6200183649`
- Four native symbols, all **T (defined text)**, zero undefined:
  `helion_resident_gelu_new_f32` (0x3280), `helion_resident_requant_u8`
  (0x33d0), `helion_resident_cproj_q8_projection` (0x3664),
  `helion_resident_residual_add_f32` (0x3690).
- Dispatcher `helion_resident_kernel_entry` call graph: `jump`
  (tail-call) → gelu_new_f32 / requant_u8; `call` → cproj_q8_projection /
  residual_add_f32 / q8_projection / bias_add. GELU body `call <tanh@plt>` (fp64).
- **518 absent** from the ELF.
- fingerprint carries new key `resident_mlp_native_sha256` =
  `05f5a0cb5c1f98a7a3c5381f557b14fd43141b21fda0bb496fa89ebcd63b6422`.

## Test-build link adjustments (test closure only, no production change)

Four host-compile helpers build the shared dispatcher
`helion_resident_kernels.c` with host `cc`. That dispatcher now references the
four new native externs, so each helper must also link the defining TU
`helion_resident_mlp_native.c` (and `-lm` for GELU's libm `tanh`), or the `.so`
carries undefined symbols. Affected: `f_a2_6_mode_binding`,
`f_a3_4_multiinput_entry`, `f_a3_4_native_artifact_gate`,
`f_a3_4_native_kernels`. Production cross-build is fixed symmetrically in
`hexagon_cross.py` (source list + fingerprint).

## Files in the code-only commit (exactly 9)

Production/generated:
`helion/_compiler/qualcomm/device/helion_resident_kernels.c` (M),
`helion/_compiler/qualcomm/device/hexagon_cross.py` (M),
`helion/_compiler/qualcomm/device/helion_resident_mlp_native.c` (new),
`helion/_compiler/qualcomm/device/resident_mlp_native.py` (new).
Tests:
`test/test_qualcomm_hexagon_f_a4_2_native_kernels.py` (new),
`test/test_qualcomm_hexagon_f_a2_6_mode_binding.py` (M),
`test/test_qualcomm_hexagon_f_a3_4_multiinput_entry.py` (M),
`test/test_qualcomm_hexagon_f_a3_4_native_artifact_gate.py` (M),
`test/test_qualcomm_hexagon_f_a3_4_native_kernels.py` (M).

Excluded (not F-A4.2): `helion/_compiler/qualcomm/PHASE_F_A3_9_DESIGN_REVIEW.md`
(pre-existing untracked design doc).

## Next

F-A4.3 = PyTorch dispatcher + 7-core resident driver. Runs after these two
commits close. If Worker-B returns a definite finding, pause F-A4.3 and process
it linearly from this HANDOFF line.
