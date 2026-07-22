A-Q4.1b.1 -- SIX FORMAL int4 PATH_FAST MANIFESTS
================================================
Worker-A. Baseline `232c7d02` (FAST audit tip). Six `gapb.q4_partial_fast_artifact.v1`
manifests against Worker-B's frozen fast judge (`4491425f`, read-only). No board,
no numerics acceptance, no S3. Compiler source (`0296e7b2`), the slow build id,
the six slow-v2 manifests, the FAST build id, B's schema/judge, and the public API
are NOT modified.

BOARD DIRECTORY
---------------
`test/qualcomm_aq41b_fast_manifests/` -- FAST v1 ONLY, separate from the slow-v2
board dir and the historical v1 dir. Six manifests S0/S1/S2 x coord/extreme, plus
B's canonical fast evidence and a fresh raw disassembly.

IDENTITY (frozen; A/B fresh-builds agree byte-for-byte)
-------------------------------------------------------
```
schema          gapb.q4_partial_fast_artifact.v1
path=fast  mode=256  layout_id=2  body_length=K*N/2  output_order=[m][d][n]
compiler_commit 0296e7b223513641075fcd788c56edbc63057222
fast_build_id   30266ae9cefbd1bf18c365e120736d09   (!= slow d2e31b54, != q8, != epilogue)
slow_build_id   d2e31b54a5176705df3e07bc3043a144
target_symbol   _hexkl_q4_partial_helion_matmul_u8_i4   (region-lowered)
source_origin   helion_codegen        silicon_numerics = not_tested
```
The six content hashes (generated_source / kernel / adapter / spec / ir /
artifact) are BYTE-IDENTICAL to Worker-B's independent fresh-build measurement in
`4491425f` -- A and B built the fast object from `0296e7b2` under SDK 6.5.0.0 and
got the same hashes and the same build id. They are distinct from the slow-v2
content hashes (fast and slow are different artifacts).

SAME AS SLOW-V2 (verbatim), by contract
---------------------------------------
* canonical blob per case: full / body / scale_meta / sumw_meta sha256 +
  body_offset=128 + body_length=K*N/2 -- identical to the slow-v2 manifest and to
  B's canonical Q4 blob;
* the seven-field correction block: `logical_range=[-8,7]`,
  `stored_nibble="logical+8"`, `body_length="K*N/2"`,
  `correction_owner="partial_kernel"`, `correction="-8*sum_act_per_m_d"`,
  `partial_is_logical_int32=true`, `blob_sumw_consumed=false` -- no aliases, no
  extras.

DISASSEMBLY CONTRACT (measured fresh, not transcribed)
------------------------------------------------------
`disasm_counts` in every manifest = a SDK-6.5.0.0 fresh build's real objdump of
the target symbol, and equal the frozen structural contract:
```
vrmpy=12  vand=6  vlsr=6  vsub=2  vmem=8
qf32=sfadd=sfmpy=fma=call=scalar_kdot=0
```
Frozen raw disassembly: `.../q4_fast_disasm.txt`.

GATES (all green)
-----------------
Against Worker-B's REAL fast judge (loaded read-only from `4491425f`):
* all six pass `validate_q4_fast_manifest` AND `judge_q4_fast_disasm` (the latter
  RE-COMPUTES every count from the real disassembly, not the manifest);
* rejection controls: fast_id == slow/q8/epilogue; correction drift; extra
  correction key; wrong symbol / path / source; declared-count drift; and the
  independence check -- a schema-valid manifest with a doctored disassembly
  (vrmpy stripped) is refused by the judge.
Host-only; B's silicon judge remains the numeric authority.

PUBLIC API (unchanged)
----------------------
```python
run_q4_partial(act, full_blob, N, *, runner=None, lowering_path="fast")
```
uint8 `[M,K]` act; complete Q4 HPK1 blob (layout id 2); int32 `[M,D,N]` `[m][d][n]`
out; mode 256 / RPC 1; evidence carries executed path=`fast`, the FAST build id,
`correction_applied=True` + `correction_owner=partial_kernel` +
`blob_sumw_consumed=False`.

DELIVERY
--------
| item | value |
|---|---|
| effective FAST manifest tip / content commit | this commit |
| compiler commit | `0296e7b2` |
| FAST build id | `30266ae9cefbd1bf18c365e120736d09` |
| formal FAST manifest dir | `test/qualcomm_aq41b_fast_manifests/` |
The FAST schema carries no self-reference field, so one commit suffices. Stop
here: no board, no numerics registration, no S3.
