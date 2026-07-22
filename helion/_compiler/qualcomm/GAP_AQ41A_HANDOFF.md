A-Q4.1a -- int4 PATH_SLOW COMPILER-DEVICE HANDOFF + FAST DISASM AUDIT
====================================================================
Worker-A (compiler emitter track). Built on the A-Q4.1 step-1 recognition/emit
(`8b6b06d5`), against Worker-B's frozen int4 ruler (`dfd5156a`, `b98648b3`). No
board, no numerics status registered, no fast manifests. Accepted Q8
source/manifests/build-ids and the epilogue source/build-id are untouched.

Frozen contract (A/B converged):
```
partial[m,d,n] = Σ_k act_u8[m,k] * unsigned_nibble[k,n]  - 8 * Σ_k act_u8[m,k]
              == Σ_k act_u8[m,k] * logical_int4[k,n]        (the out-gate)
```
logical int4 `[-8,7]`; stored nibble `logical+8` in `[0,15]`; correction folded
PER (m,d) INSIDE the partial kernel; out0 is the corrected LOGICAL int32 `[M,D,N]`
order `[m][d][n]`; the blob `sumw` section is NOT read. No raw nibble dot is
exposed and nothing is pushed to the epilogue.

1. DEVICE ABI (mode 256, layout id 2)
-------------------------------------
```
in0 uint8 act [M,K] (M*K B)   in1 FULL Q4 HPK1 blob (layout id 2, body K*N/2)
in2 empty (strictly 0 B)       out0 int32 partial [M,D,N] (M*D*N*4 B)
D = K/256 ; M/N/K runtime ; RPC=1
```
The mode-256 adapter validates the FULL blob with the single `hpk_check` (Q4
layout passed explicitly, so a Q8 blob is refused by dtype + `K*N/2` body-length),
takes the packed nibble-body pointer at `mp.packed_off`, and calls the compute
kernel with an UNSIGNED weight pointer. No nibble decode / correction / dot /
vrmpy in the adapter (a test parses it).

2. EMITTER (re-emits the mode-11 golden, byte-identical)
--------------------------------------------------------
A real matmul region (`matmul_u8_i4`) lowers under the internal `q4_partial_i32`
target to `_hexkl_q4_partial_helion_matmul_u8_i4` via `_emit_q4_partial_region_c`,
whose body is the shared `q4_partial_emit` generator -- byte-identical to
`q4_partial.py` mode-11 (`KERNEL_SLOW_C` / `KERNEL_HVX_C`), only the symbol
renamed (test asserts string equality). Nothing hand-written substitutes for the
compiler output; no mode-11 handwritten symbol is called (disassembly-checked).

3. BUILD IDENTITY (shape-agnostic, distinct from q8 + epilogue)
---------------------------------------------------------------
```
Q4 slow build_id  d2e31b54a5176705df3e07bc3043a144
Q4 fast build_id  30266ae9cefbd1bf18c365e120736d09   (audit only)
q8 slow           72575b673d1b6eb6888b62ef4152e108   (distinct)
q8 fast           8c440af7518f8956b9afe19b1e16c7dd   (distinct)
epilogue          1bad9fa393cb3975518b883bdeae6a6e   (distinct)
```
S0/S1/S2 share the one Q4-slow id; M/N/K are runtime, absent from the key;
path/source/spec/layout are IN the key (slow != fast); case/shape/blob are not.
Six distinct source/kernel/adapter/spec/ir/artifact hashes; two fresh builds
reproduce the id.

4. v73 PATH_SLOW CROSS-COMPILE AUDIT (fresh SDK-6.5 build)
---------------------------------------------------------
Real DSP6 ELF ("QUALCOMM DSP6 Processor"). PATH_SLOW is pure integer: scalar
coordinate-addressed nibble decode (`and`/`asr`), int64 accumulate + range-check,
scalar `-8*actsum` correction. `vrmpy=vand=vlsr=vsub=vmem=0`,
`qf32=sfmpy=fma=0`, no hand-written mode-11 symbol call. Frozen in
`test/qualcomm_aq41a_manifests/q4_slow_disasm.json`.

5. HOST BIT-EXACT vs WORKER-B CANONICAL (A-side, NOT the silicon authority)
--------------------------------------------------------------------------
The emitted slow kernel (host-compiled, `-ffp-contract=off`) is FULL-ELEMENT
bit-exact vs Worker-B's canonical golden int32 `[M,D,N]` partial for all six cases
(S0/S1/S2 x coord/extreme). A binds B's canonical inputs (read-only from the
pinned `dfd5156a`) and self-builds NO input. This proves the in-kernel nibble
decode + `-8*actsum` correction reaches B's independent logical partial by its own
route. B's silicon judge remains the authority.

6. FAST PRECOMPILE AUDIT (no fast manifests)
--------------------------------------------
Fresh v73 build of PATH_FAST, real counts (indicative -- B independently freezes
`gapb.q4_partial_fast_artifact.v1` from its own fresh-build/objdump, not from this
report): `vrmpy=12`, `vand=6` (low nibble in-register), `vlsr=6` (high nibble
in-register), `vsub=2` (the `-8*actsum` correction), `vmem=8`; `qf32=fma=call=0`.
The nibble unpack and correction are in-register -- no int8 weight image is
materialised. Frozen in `test/qualcomm_aq41a_manifests/q4_fast_disasm_audit.json`.

7. PUBLIC API
-------------
```python
from helion._compiler.qualcomm.q4_partial_jit import run_q4_partial
partial_i32_MDN, evidence = run_q4_partial(act_u8_MK, full_q4_blob, N,
                                           lowering_path="slow")
```
Returns `(np.int32[M,D,N], evidence)`. `act` is uint8 `[M,K]`; `full_q4_blob` is
the COMPLETE Q4 HPK1 blob (layout id 2), transported byte-for-byte. Evidence:
source_origin=helion_codegen, requested/compiled/executed path=slow, mode 256,
rpc 1, build_id, layout_id/version, input_act/blob/packed_body sha256 +
off/length, M/N/K/D, output_shape/order, canary_ok, session_pool=b2.3-bounded,
`correction_applied=True` + `correction_owner=partial_kernel` +
`blob_sumw_consumed=False`. The correction is proven by the source / disassembly,
NEVER inferred from these labels.

8. EPILOGUE REUSE (unchanged)
-----------------------------
The Q4 partial out-gate is the LOGICAL int32 partial, so the accepted scalar fp32
epilogue (`q8_epilogue_*`, build_id `1bad9fa393cb3975518b883bdeae6a6e`) consumes
it as-is: the epilogue reads no layout, no nibble, no sumw. Its source and
build-id are NOT modified. (Not wired in this handoff; stated as the convergence.)

9. HANDOFF FACTS
----------------
| identity | value |
|---|---|
| compiler_commit (fresh-build this) | the source commit of this handoff |
| effective Q4-slow tip | the manifest child commit |
| Q4 slow build_id | `d2e31b54a5176705df3e07bc3043a144` |
| schema | `gapb.q4_partial_artifact.v1` (B-frozen; A does not create v2) |
| SDK / toolchain | 6.5.0.0 / 19.0.07 |
Six `gapb.q4_partial_artifact.v1` manifests (S0/S1/S2 x coord/extreme) bind B's
canonical full/body/scale/sumw hashes verbatim, share the one build_id, and are
schema-valid; committed in the manifest child. No board, no fast manifests, no
numerics status. Any partial mismatch is fixed in the partial layer only -- never
by touching the epilogue or consuming HPK sumw.
