A-Q4.2 Part 2 -- FOUR int4 S3 STRESS MANIFESTS (M=8,K=2048,N=512,D=8)
====================================================================
Worker-A. Baseline `ad542445`. Four S3 stress manifests binding Worker-B's S3
canonical (`f5949555`, read-only). No board, no epilogue. The accepted slow/fast
artifacts, build ids, and the six-case slow-v2 / fast-v1 manifest dirs are NOT
modified; A builds no input.

STRESS DIRECTORY
----------------
`test/qualcomm_aq42_stress_manifests/` -- exactly four, separate from the accepted
six-case dirs:
```
S3_coord_slow    S3_extreme_slow    (gapb.q4_partial_artifact.v2)
S3_coord_fast    S3_extreme_fast    (gapb.q4_partial_fast_artifact.v1)
```
plus B's stress canonical evidence and a fresh SDK-6.5 fast disassembly.

FIXED CONTRACT
--------------
```
M=8 K=2048 N=512 D=8   output [8,8,512] order [m][d][n]
slow schema  gapb.q4_partial_artifact.v2      slow build_id d2e31b54...  (reused)
fast schema  gapb.q4_partial_fast_artifact.v1 fast build_id 30266ae9...  (reused)
compiler_commit 0296e7b2   body_offset/length 128 / 524288 (K*N/2)
seven-field correction contract unchanged; sumw not consumed
```
S3 is the SAME artifact as S0-S2 at a larger runtime shape -- the build ids, the
six content hashes and the symbol are byte-identical to the accepted manifests
(M/N/K/D are runtime, absent from the build key). The fast manifests' disasm
counts (`vrmpy=12 vand=6 vlsr=6 vsub=2 vmem=8`, rest 0) are re-measured from a
fresh S3 build, not transcribed.

CANONICAL BINDING
-----------------
Each manifest binds Worker-B's S3 canonical full/body/scale_meta/sumw_meta sha256
+ body_offset=128 + body_length=524288 VERBATIM (from `f5949555`). coord and
extreme share the build id (same path) but bind DIFFERENT canonical input hashes.
A never rebuilds an input or recomputes sumw.

GATES (all green)
-----------------
Against Worker-B's REAL validators (read-only):
* slow: `validate_q4_manifest_v2` + `validate_for_q4_t4` (14624d22) -- both pass;
* fast: `validate_q4_fast_manifest` + `judge_q4_fast_disasm` (4491425f), the judge
  RE-MEASURING the real disassembly -- both pass;
* rejection: geometry drift (M=4 vs output_shape), fast==slow id, slow/fast id
  mismatch, correction drift, blob drift -- all fail loud;
* the accepted six-case slow-v2 and fast-v1 dirs still hold exactly six each with
  the accepted schemas/build ids (no S3 leaked in, no preflight widened).

DELIVERY
--------
| item | value |
|---|---|
| effective stress tip / content commit | this commit |
| stress manifest dir | `test/qualcomm_aq42_stress_manifests/` |
| compiler commit | `0296e7b2` |
| slow build id | `d2e31b54a5176705df3e07bc3043a144` |
| fast build id | `30266ae9cefbd1bf18c365e120736d09` |
| tests | `test/test_qualcomm_q4_partial_s3_stress_manifests.py` (15) |
Stop here: no board, no epilogue. B consumes this tip for the four-case S3 silicon
run (slow/fast x coord/extreme). After S3 is green, the final milestone is feeding
the Q4 slow/fast real partial into the accepted scalar epilogue `1bad9fa3…`.
