A-Q8.1a.1 -- BUILD-IDENTITY AUDIT + ERRATUM, AND THE EFFECTIVE HANDOFF
======================================================================
Worker-A (compiler emitter track). Blocks Worker-B's T4 until resolved.

VERDICT: case (4) -- a REPORTING wording error, not a source defect. The lowering
PATH is already in the build id. No change to the buildable artifact `a08b0168`;
this adds the hard identity tests and this erratum, and names the effective
handoff tip below.

1. THE ERRATUM
---------------
The A-Q8.1a report called the build id "path-independent". That phrase was about
the TOOLCHAIN identity: the key uses the toolchain VERSION (`tc.version`) plus
arch and flags, NOT the absolute compiler path -- so a build id reproduces across
a fresh build even if the SDK lives at a different path (the A->B contract's
caution against absolute paths in the id). It was NEVER about the lowering path.

The lowering PATH (`slow` / `fast_fake` / `fast`) IS in the build id, so the three
lowerings are distinct artifacts and cannot be reused for one another.

2. WHAT THE BUILD ID CONTAINS -- MEASURED
------------------------------------------
`build_id = compute_build_id(abi_version, mode, arch, kernel_sha, adapter_sha,
spec_build_sha, tool_sha, deps_sha)` (helion/_compiler/qualcomm/q8_partial_jit.py).
Every field, and where the contract's required inputs live:

| required input | where in the id |
|---|---|
| requested/compiled PATH | inside `spec_build_sha` -- `Q8PartialLaunchSpec.build_canonical` carries `lowering_path` |
| source | `kernel_sha` = sha256(kernel TU: blob-check + region-lowered compute) |
| adapter | `adapter_sha` = sha256(mode-256 hpk_check adapter) |
| LaunchSpec/BufferSpec | `spec_build_sha` -- symbol, mode, layout id/version, k_block, n_tile, grid_rank, shape_binding, and the four BufferSpecs |
| ABI / mode / layout / arch | `abi_version`, `mode` (256), layout id/version (in spec), `arch` |
| toolchain / flags / deps | `tool_sha` (version+arch+flags), `deps_sha` (the three device headers' contents) |

Measured sensitivity (`test_every_identity_component_changes_the_build_id`):
mutating ANY of the eight fields changes the id; identical inputs reproduce it.

3. WHAT IS NOT IN THE ID (runtime / per-case, by design)
---------------------------------------------------------
`M/N/K/D`, the golden case, and the activation/blob bytes are ABSENT from the
build canonical (`test_shape_and_case_and_inputs_are_absent_from_the_key`). The
compute source does not bake the shape, so one artifact serves every accepted
shape; the shape lives in the per-call LaunchSpec (adapter length checks) and the
per-case manifest, never in the id. This is what lets the six cases share one id
while binding six distinct runtime shapes / golden cases.

4. HARD TESTS ADDED (test_qualcomm_q8_partial_bridge.py, TestBuildIdIdentityContract)
-------------------------------------------------------------------------------------
* path `slow` -> `fast_fake`: build id CHANGES;
* runtime shape S0/S1/S2: build id UNCHANGED (spec build hash equal);
* inputs (coord/extreme) and golden case: absent from the key -> build id
  UNCHANGED by construction (the descriptor takes no input);
* source / adapter / spec / abi / mode / arch / toolchain / deps: each CHANGES
  the id;
* two independent fresh builds: SAME id.

Full suite: 34 tests in this file; the six manifests re-verified unchanged
(build id `72575b673d1b6eb6888b62ef4152e108`, path `slow`, blob == B canonical).

5. EFFECTIVE HANDOFF TO WORKER-B
---------------------------------
No re-emit of manifests is required (the artifact and its build id did not
change). The effective handoff:

* **effective manifest tip**: this commit (the A-Q8.1a.1 identity commit; it
  carries the same six manifests from `1288a1f5` plus these tests + erratum).
* **exact compiler_commit (fresh-build this)**: `a08b0168` -- the buildable
  compiler source; every manifest's `compiler_commit` points to it.
* **expected build id**: `72575b673d1b6eb6888b62ef4152e108` (all six cases;
  fresh build of `a08b0168` must reproduce it; compiled == executed == manifest).
* **manifest_commit vs integration_commit**: B builds the integration branch off
  this tip but fresh-builds `a08b0168`; the T4 report records `compiler_commit`,
  `manifest_commit` (this tip), and `integration_commit` separately.

`run_q8_partial(act, full_blob, N)` return + evidence:

```
returns: (partial: np.ndarray int32 shape [M, D, N] order [m][d][n],  evidence: dict)
evidence keys:
  source_origin = "helion_codegen"
  path / requested_path / compiled_path / executed_path = "slow"
  mode = 256 ; executed_mode = 256 ; rpc = 1 ; rpc_count = 1 ; rpc_rc = 0
  build_id = build_cache_id = 72575b673d1b...   (== manifest)
  generated_symbol via `symbol` = _hexkl_q8_partial_helion_matmul_u8_i8
  generated_source_sha256 / kernel_cpp_sha256 / adapter_sha256 / launch_spec_sha256
  input_act_sha256          (sha256 of the exact activation bytes sent)
  input_blob_sha256         (sha256 of the FULL HPK1 blob sent  == B canonical full)
  packed_body_sha256        (sha256 of blob[128 : 128+K*N]      == B canonical body)
  packed_body_off = 128 ; packed_body_len = K*N
  session_pool = "b2.3-bounded" ; session_id ; request_id ; session_cache_hit
  canary_ok ; fd_count ; M,N,K,D ; output_shape=[M,D,N] ; output_order="[m][d][n]"
```

The caller passes the COMPLETE HPK1 blob; A transports it byte-for-byte and never
wraps a bare body or normalises the caller's bytes.
