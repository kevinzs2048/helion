A-Q4.3 Part 2 -- NINE FINAL Q4 EPILOGUE MANIFESTS
=================================================
Worker-A. Baseline `0a54b09c`. Nine `gapb.q4_scalar_epilogue_artifact.v1`
manifests binding Worker-B's canonical (`8e83a3c6`). The int4 chain reuses the
accepted layout-agnostic scalar fp32 epilogue UNCHANGED. No epilogue construct /
build id / API / Q8 schema change; A builds no input or output. No board.

TWO-COMMIT (the schema requires ``manifest_commit``)
----------------------------------------------------
```
content commit    a716f808fb6a0116350ff56e3f53debd233f9d1c   (nine manifests + test)
identity closeout this commit -- finalizes every manifest_commit -> a716f808
```
History is not amended; the closeout only sets the nine `manifest_commit` fields
to the content commit.

MANIFEST DIRECTORY
------------------
`test/qualcomm_aq43_epilogue_manifests/` -- nine, in an independent dir:
```
S0_coord S0_extreme S1_coord S1_extreme S2_coord S2_extreme
S3_coord S3_extreme S3_scale_probe
```
plus B's nine-case canonical evidence.

FROZEN CONTRACT (each manifest)
-------------------------------
```
schema  gapb.q4_scalar_epilogue_artifact.v1   path slow   mode 256   layout 2
epilogue build_id 1bad9fa393cb3975518b883bdeae6a6e   (distinct from every partial id)
compiler_commit   8a7a957bda677dccc24439a6b616463dcfbe9f84  (the epilogue commit)
accepted_partial_build_ids  slow d2e31b54... / fast 30266ae9...
wscale_equals_canonical_scale = true
correction = { partial_is_corrected_logical_int32: true,
               correction_owner: partial_kernel,
               blob_sumw_consumed_by_partial: false,
               blob_sumw_consumed_by_epilogue: false }
arithmetic_order ascale_m*sum_d_ascending(fp32(partial)*wscale)_sep_mul_add
ffp_contract off   forbidden {qf32:0, fma:0}   silicon_numerics not_tested
```
Each binds Worker-B's canonical `partial / wscale / ascale / output` sha256
verbatim; all nine share the one epilogue artifact (six content hashes identical).
The original eight cases' hashes are byte-identical to B's `9f1d792c` ruler.

S3_scale_probe (silicon wscale-observability)
---------------------------------------------
The ninth case (M8 K2048 N512 D8) reuses the frozen S3 corrected partial but binds
B's NON-UNIFORM canonical scale: its `wscale_sha256` and `output_sha256` both
differ from the `+1.0f` S3 cases. A device epilogue that ignored wscale, read
all-ones, or mis-indexed `[D,N]` would produce a different output and be rejected
by B's numeric judge -- the manifest hash gate alone could not have caught that.

GATES (all green)
-----------------
Against Worker-B's REAL `validate_q4_epilogue_manifest` (read-only from
`8e83a3c6`): all nine pass. Rejection controls: epilogue build_id colliding a
partial id; wrong accepted_partial_build_ids; correction / sumw drift; wscale not
canonical; the all-ones-scale probe binding. Structural: exactly nine; the eight
frozen hashes unchanged; all nine share one epilogue build id and one
`manifest_commit` (a real content commit).

DELIVERY
--------
| item | value |
|---|---|
| effective epilogue tip | this commit |
| content commit | `a716f808fb6a0116350ff56e3f53debd233f9d1c` |
| epilogue compiler commit | `8a7a957b...` |
| epilogue build id | `1bad9fa393cb3975518b883bdeae6a6e` |
| accepted partial ids | slow `d2e31b54...` / fast `30266ae9...` |
| manifest dir | `test/qualcomm_aq43_epilogue_manifests/` |
| tests | `test/test_qualcomm_q4_epilogue_manifests.py` (15) |
Stop here: no board, no numerics registration. B consumes this tip for the final
two-level silicon run -- isolated 9/9 (frozen partial -> device epilogue -> frozen
fp32) and staged 18/18 (device Q4 slow/fast partial -> device epilogue), with the
S3_scale_probe device differential gate. Only when both pass, all element-wise
bit-exact, is the Gap B north star complete.
