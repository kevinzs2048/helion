A-Q4.3 Part 1 -- Q4 REUSE OF THE SCALAR fp32 EPILOGUE (compatibility audit)
=========================================================================
Worker-A. Audit + tests + report ONLY: no manifests, no board, no numerics. The
accepted epilogue artifact (compiler commit `8a7a957b`, build id
`1bad9fa393cb3975518b883bdeae6a6e`) is proven reusable UNCHANGED for the Q4
pipeline. Nothing in the epilogue source / adapter / spec is modified.

1. THE EPILOGUE IS LAYOUT-AGNOSTIC BY CONSTRUCTION (proven)
----------------------------------------------------------
ABI (mode 256): `in0 int32 partial [M,D,N]`, `in1 fp32 wscale [D,N]`,
`in2 fp32 ascale [M]`, `out0 fp32 [M,N]`. The whole-region kernel signature is
`(const int* partial, const float* wscale, const float* ascale, float* out,
int M, int N, int D)`.
* it reads NO HPK header/body/sumw, has NO Q8/Q4 layout branch, NO nibble decode,
  NO `packed_off`, NO vrmpy -- the adapter and kernel contain none of
  `hpk / sumw / nibble / layout / packed_off / Q4X4X2 / Q8X4X2 / vrmpy / 0x0F`
  (a test parses both);
* it never re-applies the midpoint correction -- the partial arrives already
  corrected (logical int32), and the epilogue only casts, scales and sums.
The weight, the blob and the nibble are simply not visible to this stage, so
"int8 vs int4" is not a distinction it can make.

2. NUMERICAL CONTRACT UNCHANGED (proven)
----------------------------------------
```
out[m,n] = ascale[m] * fp32_sum_{d ascending}( fp32(partial[m,d,n]) * wscale[d,n] )
```
`+0.0f` accumulator init; D strictly ascending; a SEPARATE fp32 multiply and a
SEPARATE fp32 add per step; `ascale[m]` applied once at the end; built with
`-ffp-contract=off`; no qf32 / FMA / fp64 anywhere.
A REAL corrected-logical Q4 partial (produced by the accepted Q4 slow kernel) fed
through this epilogue is FULL-ELEMENT bit-exact vs `f32_epilogue.reference_fp32_ops`
for M1K512N128, M4K512N128 and the S3 shape M8K2048N512 -- i.e. the epilogue
consumes a Q4 partial correctly with no change.

3. BUILD IDENTITY UNCHANGED + DISTINCT (proven)
-----------------------------------------------
```
epilogue build_id  1bad9fa393cb3975518b883bdeae6a6e   (unchanged)
Q4 slow partial    d2e31b54a5176705df3e07bc3043a144   (distinct)
Q4 fast partial    30266ae9cefbd1bf18c365e120736d09   (distinct)
```
Source / adapter / spec / six hashes / build id are the accepted epilogue's,
unmodified; the id differs from both Q4 partial ids.

4. v73 DISASSEMBLY (fresh SDK-6.5 build)
----------------------------------------
Real DSP6 ELF. `convert_*sf` present (int32 -> sf), scalar `sfmpy` + `sfadd`
present (separate float multiply/add); `qf32 = fma = vrmpy = call = 0`; no
hand-written mode-10/11/18 epilogue symbol is called. The out-gate is scalar IEEE
float, exactly as accepted for int8.

5. PUBLIC API (historical naming recorded, NOT renamed)
-------------------------------------------------------
```python
run_q8_scalar_epilogue(partial, wscale, ascale, *, runner=None) -> (fp32[M,N], evidence)
```
The entry is named `run_q8_scalar_epilogue` and the symbol prefix is
`_hexkl_q8_epilogue_` -- the `q8` is HISTORICAL. The contract is layout-agnostic
(int32 partial in / fp32 out). Per the work order the API is NOT refactored just
for naming this phase; the discrepancy is recorded here so B binds the real entry.

DELIVERY / NEXT
---------------
`test/test_qualcomm_q4_epilogue_reuse_audit.py` (7 tests; disasm + identity
SDK-gated, the Q4-partial-through-epilogue numeric check needs only g++). Part 1
stops here (no manifests, no board). Part 2 -- eight Q4 epilogue manifests
(S0-S3 x coord/extreme) in a separate dir, binding B's frozen corrected-partial /
Q4-blob-scale-segment / ascale / final-fp32 hashes + the accepted partial build
ids + the epilogue id, all sumw-free -- begins on receipt of Worker-B's Q4 final
fp32 schema/canonical. No kernel, mode, or numerics change.
