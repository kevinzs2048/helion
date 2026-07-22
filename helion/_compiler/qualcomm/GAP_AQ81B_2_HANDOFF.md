A-Q8.1b.2 -- SIX PATH_FAST MANIFESTS (gapb.q8_partial_fast_artifact.v1)
=======================================================================
Worker-A (compiler emitter track), from efa8a4f5, per Worker-B's frozen fast
judge `92b593e5`. No board, no numerics status, no fast numerical claim.

1. DELIVERABLE
---------------
Six FAST manifests under `test/qualcomm_aq81b_manifests/`:
`S0_coord, S0_extreme, S1_coord, S1_extreme, S2_coord, S2_extreme`. All validate
against B's `fast_disasm_judge.validate_fast_manifest` (checked read-only from
`92b593e5`); S1_coord is field-for-field identical to B's frozen example.

2. IDENTITY (every manifest)
-----------------------------
```
schema           gapb.q8_partial_fast_artifact.v1
path             fast
compiler_commit  861f0966d395939a31b29a861ecf555838f49b66   (fresh-build THIS)
manifest_commit  <this handoff's parent commit>             (the manifest source)
fast_build_id    8c440af7518f8956b9afe19b1e16c7dd            (six share it, != slow)
slow_build_id    72575b673d1b6eb6888b62ef4152e108            (accepted slow, for the != check)
target_symbol    _hexkl_q8_partial_helion_matmul_u8_i8       (region-lowered, NOT mode-10 q8_partial_hvx)
source_origin    helion_region_lowering
mode/arch/layout 256 / v73 / 1 / 1                           output_order [m][d][n]
sdk / toolchain  6.5.0.0 / 19.0.07                           silicon_numerics not_tested
```
`hashes` = {generated_source, kernel, adapter, spec, ir, artifact} -- all six
byte-match B's independent measurement of `efa8a4f5`.

3. DISASSEMBLY -- RECOMPUTED FROM A FRESH SDK-6.5 BUILD (not copied)
--------------------------------------------------------------------
`disasm_counts` was recomputed by disassembling a fresh SDK-6.5.0.0 build of the
fast target and parsing the assembly text of each packet line (evidence +
sha256 in `test/qualcomm_aq81b_manifests/fast_disasm_evidence.json` and
`fast_disasm_fresh.txt`):
```
vrmpy 4   vmem 6   qf32 0   sfadd 0   sfmpy 0   fma 0   call 0   scalar_mac 0
```
`mpyi` is present (4x) for ADDRESS arithmetic only (`rX = mpyi(...)`, an assign,
never a `+= mpyi` accumulation) -- so `scalar_mac == 0` (no scalar K-dot). Matches
B's frozen set exactly.

4. BLOB -- BYTE-IDENTICAL TO THE SLOW / CANONICAL FIELDS
--------------------------------------------------------
Each manifest's `blob` (full/body/scale_meta/sumw_meta sha256 + body_offset 128 +
body_length K*N) is Worker-B's canonical HPK1 identity, reused verbatim from the
slow manifest -- a test asserts the fast `blob` byte-matches the slow manifest's
`blob` for the same case. A never builds a second blob; `full_sha256 != body_sha256`.

5. INVARIANTS HELD
-------------------
* six cases share one `fast_build_id`; shape / case / input bytes are absent from
  the build id; `fast_build_id != slow_build_id`, the difference from path+source+
  spec (A-Q8.1a.1 identity contract);
* mode 256, output `[M,D,N]`, order `[m][d][n]`;
* the default slow behaviour and the six slow manifests are unchanged (verified);
  the only compiler-source change since slow was adding the HVX generator, which
  slow does not use.

6. PUBLIC CALL (fast)
----------------------
```python
from helion._compiler.qualcomm.q8_partial_jit import run_q8_partial
partial, evidence = run_q8_partial(act_uint8, full_hpk1_blob, N,
                                   lowering_path="fast")
```
Explicit `lowering_path="fast"` (no env read, no shared-instance mutation); the
evidence reports `requested_path == compiled_path == executed_path == "fast"`,
`build_id == 8c440af7...`, `source_origin == "helion_codegen"`, `mode 256`,
`session_pool == "b2.3-bounded"`, and both `input_blob_sha256` (full) and
`packed_body_sha256` (body).

7. STOP POINT
--------------
No board run, no B executor wired, no numerics status registered, no numerical
pass claimed. If B's PATH_FAST silicon surfaces a shared-lowering defect, the fix
returns to the slow line first (fast and slow share the packed-body addressing).
Rejection matrix (host): slow-schema-as-fast, fast==slow id, missing vrmpy, any
float/qf32/call, wrong symbol/path/source_origin, full==body, missing field.
