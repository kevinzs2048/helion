A-Q8.2 -- STRESS-SHAPE (S3) ARTIFACT AUDIT, NO GOLDEN
======================================================
Worker-A (compiler emitter track), from 736753cf. Part 1: the no-golden audit
that runs in parallel with Worker-B's S3 ground-truth. No board, no numerics
status, no S3 manifests yet (they wait on B's S3 canonical/golden commit).

S3: M=8, K=2048, N=512, D=8; out int32[8,8,512], order [m][d][n].

1. THE ARTIFACTS ARE TRULY SHAPE-AGNOSTIC (no new kernel, no new mode)
----------------------------------------------------------------------
Building the existing slow and fast at S3:

* slow build id at S3 = `72575b673d1b6eb6888b62ef4152e108` (the accepted slow id);
* fast build id at S3 = `8c440af7518f8956b9afe19b1e16c7dd` (the accepted fast id);
* the S3 compute SOURCE, the six hashes, and the symbol are BYTE-IDENTICAL to
  S1's for both paths -- the compiler emits no new kernel and no new mode for S3;
* M/N/K/D are absent from the spec build canonical, so the shape is not in the
  build key. S3 is the same artifact serving a bigger runtime shape.

2. RUNTIME GEOMETRY AND BYTE COUNTS -- EXACT, NO HIDDEN CAP
-----------------------------------------------------------
| quantity | value | check |
|---|---|---|
| activation `M*K` | 16,384 B | = 8*2048 |
| packed body `K*N` | 1,048,576 B | = blob_geometry.packed_bytes |
| output `M*D*N*4` | 131,072 B | = 8*8*512*4 |
| D = K/256 | 8 | |
| N tiles = N/64 | 8 | |
| M rows | 8 | |
| packed_off | 128 | HPK1 header |
| blob total | 1,081,472 B | header + body + scale(16,384) + sumw(16,384) |

No path in the emitter caps D<=2, N<=128 or M<=4: the slow loops run `m<M`,
`d<D`, `n<N`; the fast loops run `m<M`, `nt<N/64`, `d<D` with the two-N-block
tile -- every bound is the runtime value.

3. NO INTEGER OVERFLOW; LAST ELEMENT REACHABLE
-----------------------------------------------
* the slow closed-form body index maxes at `flat = 1,048,575` for
  (nt=7,d=7,nb=1,kc=63,lane=31,j=3) -- exactly `packed_bytes-1`, in bounds; the
  addressing uses `long` casts (`(long)(...)`) so a 1 MB body never overflows an
  `int`;
* the last output element `(m=7,d=7,n=511)` maps to flat index 32,767 =
  `M*D*N-1`, in bounds and reachable.

4. FAIL-LOUD LENGTH GUARDS; SHARED HPK BODY ABI
------------------------------------------------
The mode-256 adapter carries exact-length checks (`in0Len != M*K`,
`out0Len != M*mp.d*N*4`, `in2Len != 0`), so an input or output short by even one
byte returns a status rather than reading past the buffer. The slow and fast
adapters are byte-identical -- both validate the FULL HPK1 blob with hpk_check
and take the packed body at `mp.packed_off`; slow and fast share the same body
ABI at S3 as at S0-S2.

5. COVERAGE -- HOST SELF-CHECK (A-side, not a T4 result)
---------------------------------------------------------
The slow compute kernel was compiled on the host (g++) at S3 and run against an
independent int64 NumPy reference (A's own random corpus): the full `[8,8,512]`
output is bit-exact, every one of the 8 M rows, 8 D blocks and 8 N-tiles is
non-zero (each is exercised), and `(7,7,511)` matches. This is A's structural
self-check; the silicon bit-exact verdict at S3 is Worker-B's, against B's frozen
golden.

The fast object at S3 is byte-identical to the accepted fast artifact (same build
id), so its frozen disassembly counts hold by construction; a fresh recompute
confirms `vrmpy=4, vmem=6, qf32/sfadd/sfmpy/fma/call/scalar_mac=0`.

6. WHAT IS NOT DONE HERE
-------------------------
No S3 manifests (they wait on B's S3 canonical/golden commit; A will then read it
and emit FOUR stress manifests -- S3_coord/extreme x slow/fast -- reusing the
slow-v2 and fast-v1 schemas, in a separate stress directory, binding B's
canonical full/body/scale/sumw hashes, without touching the S0-S2 six-case
preflight). No board, no numerics registration, no fp32 epilogue. S3 did NOT
change any build id or require a new kernel -- so there is nothing to escalate.
Tests: test/test_qualcomm_q8_partial_stress_audit.py (10).
