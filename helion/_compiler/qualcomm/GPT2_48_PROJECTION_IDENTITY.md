GPT-2 48-PROJECTION COMPILER ARTIFACT IDENTITY TABLE (D-A3)
==========================================================
The 48 supported transformer projections (12 layers x 4 types) route through the
accepted Phase-D staged chain. The corrected-partial and epilogue artifacts are
SHAPE-AGNOSTIC (M/N/K are runtime, absent from the build key), so ONE partial build
id per dtype + ONE epilogue serve all four shapes -- reported explicitly so a shape
drift or a host fallback can never be hidden as reuse.

| dtype | module        |  K   |  N   | partial build id                     | epilogue build id |
|-------|---------------|------|------|--------------------------------------|-------------------|
| Q8    | attn.c_attn   | 768  | 2304 | e654b0ccb69d8b9e303d31b69e49404c     | 1bad9fa393cb...   |
| Q8    | attn.c_proj   | 768  |  768 | e654b0ccb69d8b9e303d31b69e49404c     | 1bad9fa393cb...   |
| Q8    | mlp.c_fc      | 768  | 3072 | e654b0ccb69d8b9e303d31b69e49404c     | 1bad9fa393cb...   |
| Q8    | mlp.c_proj    | 3072 |  768 | e654b0ccb69d8b9e303d31b69e49404c     | 1bad9fa393cb...   |
| Q4    | attn.c_attn   | 768  | 2304 | 807eb63ccc5d9c3c2d25fa0a04bab0ad     | 1bad9fa393cb...   |
| Q4    | attn.c_proj   | 768  |  768 | 807eb63ccc5d9c3c2d25fa0a04bab0ad     | 1bad9fa393cb...   |
| Q4    | mlp.c_fc      | 768  | 3072 | 807eb63ccc5d9c3c2d25fa0a04bab0ad     | 1bad9fa393cb...   |
| Q4    | mlp.c_proj    | 3072 |  768 | 807eb63ccc5d9c3c2d25fa0a04bab0ad     | 1bad9fa393cb...   |

partial_symbol: Q8 `_hexkl_q8_corrected_partial_slow`, Q4 `_hexkl_q4_corrected_partial_slow`.
epilogue_symbol: `_hexkl_q8_epilogue_helion_q8_scalar_epilogue`.

* Q8: build id REUSED across all four shapes (1 distinct partial id).
* Q4: build id REUSED across all four shapes (1 distinct partial id).
* So a whole 48-projection forward uses exactly TWO device build ids per dtype
  (partial + epilogue). With one shared runner the build cache hits after the first
  build of each and the static weight blobs are reused -- no per-token recompile,
  0 B warm upload. `phase_d_model.verify_artifact_identity(dtype)` re-derives the
  ids from a fresh build (SDK-gated) and asserts no drift.

lm_head (K768, N50257) is NOT in this table: N%64=17, so it is `host_tail_reference`,
not a compiler projection and not one of the 48.
