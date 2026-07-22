A-Q8.2 Part 2 -- FOUR S3 STRESS MANIFESTS
==========================================
Worker-A (compiler emitter track), from f9e917a2, per Worker-B's S3 ground truth
`6dc0d0f7`. No board, no numerics status, no fp32 epilogue.

S3: M=8, K=2048, N=512, D=8; out int32[8,8,512], order [m][d][n].

1. DELIVERABLE
---------------
Four manifests in a SEPARATE stress dir `test/qualcomm_aq82_stress_manifests/`:
`S3_coord_slow, S3_extreme_slow` (schema `gapb.q8_partial_artifact.v2`) and
`S3_coord_fast, S3_extreme_fast` (schema `gapb.q8_partial_fast_artifact.v1`). All
four validate against B's real schemas (v2 `validate_for_t4`, fast
`validate_fast_manifest`, checked read-only). The six-case S0-S2 slow/fast dirs
are untouched (still exactly six each) -- the stress preflight is separate.

2. IDENTITY (reused, not new)
------------------------------
| | slow pair | fast pair |
|---|---|---|
| schema | gapb.q8_partial_artifact.v2 | gapb.q8_partial_fast_artifact.v1 |
| path | slow | fast |
| compiler_commit | a08b0168 | 861f0966 |
| build id | 72575b673d1b… (accepted slow) | 8c440af7… (accepted fast) |

The shape (M/K/N/D) is absent from the build key, so S3 reuses the accepted build
ids -- no new kernel, no new mode, no id move. fast != slow.

3. GEOMETRY + BLOB (B's canonical, bound verbatim)
---------------------------------------------------
Each manifest binds M=8, N=512, K=2048, D=8, output_shape [8,8,512], order
[m][d][n]. Runtime bytes: act 16,384, packed body 1,048,576, out 131,072. The
`blob` block is Worker-B's canonical S3 identity, transcribed verbatim (A builds
no blob; source `s3_canonical_blobs.json`, from B's 6dc0d0f7):

```
S3_coord   full 8143e7bf…  body b1a472fa…  scale 3035aac5…  sumw 1428ee66…
S3_extreme full 8b64b96a…  body f55c8a93…  scale 3035aac5…  sumw ea312bab…
           body_offset 128, body_length 1,048,576, full != body
```
coord and extreme share the build id (same artifact) but differ by full/sumw hash
(different corpus).

4. FAST DISASSEMBLY -- RECOMPUTED, UNCHANGED BY SHAPE
-----------------------------------------------------
The fast manifests' `disasm_counts` were recomputed from a fresh SDK-6.5 build
(not copied): `vrmpy=4, vmem=6, qf32/sfadd/sfmpy/fma/call/scalar_mac=0` -- the
frozen set, unchanged by the shape (the object is shape-agnostic).

5. HARD TESTS (test/test_qualcomm_q8_partial_stress_handoff.py, 11)
-------------------------------------------------------------------
Exactly four present; the six-case dirs not widened; shape/geometry binding;
slow/fast ids equal the accepted values; coord/extreme share a build id; fast !=
slow; blob == B canonical verbatim (drift rejected); S3 cannot impersonate an
S0-S2 case (golden_case S3_*, M=8); a fresh descriptor reproduces the hashes and
ids.

6. HANDOFF FACTS
-----------------
| identity | value |
|---|---|
| slow compiler_commit | `a08b0168` |
| fast compiler_commit | `861f0966` |
| stress audit commit | `f9e917a2` |
| manifest commit | this handoff's content commit |
| effective stress tip | the self-reference closeout child |
| expected slow build id | `72575b673d1b6eb6888b62ef4152e108` |
| expected fast build id | `8c440af7518f8956b9afe19b1e16c7dd` |
| SDK / toolchain | 6.5.0.0 / 19.0.07 |

B fresh-builds slow from `a08b0168` and fast from `861f0966` under SDK 6.5.0.0,
reproduces the two ids, runs FAST through its independent disassembly judge, then
runs the four cases (slow/fast x coord/extreme) bit-exact on v73. No pre-built
`.so` is delivered. `run_q8_partial(act, full_blob, N, lowering_path=...)` is the
public call for both paths.
