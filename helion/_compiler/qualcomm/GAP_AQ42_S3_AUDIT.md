A-Q4.2 Part 1 -- int4 S3 SHAPE-AGNOSTIC ARTIFACT AUDIT (no golden, no manifests)
==============================================================================
Worker-A. Baseline frozen at `aa706d57`. Audit + tests + report ONLY: no S3
manifests (those are Part 2, after Worker-B's S3 canonical). No compiler source,
build id, mode, or numerics-status change. Worker-B owns the S3 golden + silicon
verdict.

S3 = M=8, K=2048, N=512, D=8: act 16,384 B, packed body 524,288 B (K*N/2), out
int32 `[8,8,512]` 131,072 B, 8 N-tiles of 64 columns.

1. S3 REUSES THE ACCEPTED ARTIFACTS (proven)
--------------------------------------------
```
slow build_id  d2e31b54a5176705df3e07bc3043a144   (unchanged)
fast build_id  30266ae9cefbd1bf18c365e120736d09   (unchanged)
symbol         _hexkl_q4_partial_helion_matmul_u8_i4   (== S0-S2)
```
At S3 the slow and fast build ids, the six content hashes, and the generated
symbol are BYTE-IDENTICAL to S1 -- M/N/K/D are runtime and absent from the build
canonical, so no new kernel, mode, or numerics status is introduced. S3 is the
same artifact, launched at a larger runtime shape.

2. RUNTIME GEOMETRY + ADDRESS BOUNDS (proven)
---------------------------------------------
The real mode-256 adapter + slow kernel were host-compiled with the device
headers and run at S3 (A-corpus inputs, a real Q4 HPK1 blob):
* full `[8,8,512]` output is bit-exact vs `q4_partial.reference_partial`;
* the last coordinate `(7,7,511)` is written and correct; every one of the 8 M
  rows x 8 D blocks carries judged-live data (non-constant span);
* the last packed nibble body byte (offset 128+524287) reaches the output (flip
  it -> output changes);
* body addressing, the output flat index (max 32,767) and every length are far
  inside int32 (max body byte 524,287; max |partial| = 256*255*15 = 979,200 and
  the correction 8*256*255 = 522,240, both < 2^31);
* NO hidden M<=4 / D<=2 / N<=128 limit: M=8, D=8, N=512 are accepted and run;
* short act / body / out (each -1 byte) and a non-empty in2 all FAIL LOUD
  (non-zero status), never silent wrong bytes.

3. CORRECTION CONTRACT UNCHANGED AT S3 (proven)
-----------------------------------------------
The S3 output equals `nibble_dot - 8*Sigma_act` with the `-8*Sigma_act` computed
PER `(m,d)` from that block's own activation window; the result is the corrected
LOGICAL int32 partial (matches the plain `Sum act*logical` reference). The blob
`sumw` section is NOT consumed -- proven behaviorally: flipping the last body byte
changes the output, but flipping the last sumw byte does NOT. The slow kernel
signature takes only `(act, wp=packed body, out, M, K, N)` -- no sumw operand --
and the correction cannot overflow int32.

4. FAST STRUCTURE STILL FROZEN AT S3 (SDK-gated)
------------------------------------------------
A fresh SDK-6.5.0.0 build at S3 reproduces `30266ae9…` and a DSP6 ELF, and its
disassembly matches Worker-B's frozen structural contract exactly:
`vrmpy=12, vand=6, vlsr=6, vsub=2, vmem=8`, all float / call / scalar-K-dot = 0.
(The object is shape-agnostic, so this is the same build as S0-S2; the audit
re-measures it fresh to prove no drift.)

TESTS
-----
`test/test_qualcomm_q4_partial_s3_audit.py` (12 tests; the fast one SDK-gated,
the behavioral ones need only g++): identity reuse, geometry + overflow, no hidden
limit, host bit-exact + corner reachability + edge participation, fail-loud short
buffers, correction contract + sumw non-consumption, fast structure.

DELIVERY / NEXT
---------------
Part 1 stops here (audit + tests + report; no S3 manifests). Part 2 (four stress
manifests `S3_{coord,extreme}_{slow,fast}` in a dedicated stress dir, binding B's
S3 canonical blob + the seven-field correction, reusing the accepted build ids)
begins on receipt of Worker-B's S3 ground-truth commit. No board, no epilogue.
