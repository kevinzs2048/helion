A-Q8.3a -- COMPILER-GENERATED SCALAR fp32 EPILOGUE + EIGHT MANIFESTS
====================================================================
Worker-A (compiler emitter track), per Worker-B's frozen epilogue judge
`6b4714fb`. No board, no numerics status, no int4.

Frozen contract (host bit-exact + disassembly verified):
```
out[m,n] = ascale[m] * fp32_sum_{d ascending}(fp32(partial[m,d,n]) * wscale[d,n])
```
separate fp32 multiply/add, ascale once at the end, `-ffp-contract=off`, no FMA /
qf32 / fp64, `+0.0f` accumulator init.

1. DEDICATED WHOLE-REGION EMITTER (option b)
---------------------------------------------
A real `@helion.kernel` reduction (`q8_scalar_epilogue`) is recognized under the
internal `q8_scalar_epilogue_f32` target and lowered by the dedicated
`emit_q8_scalar_epilogue_c` -- a whole-region `for m: for n: {acc=+0.0f; for d:
acc += (float)partial*wscale;} out = acc*ascale` -- NOT the generic RMSNorm
reduction emitter (which is byte-unchanged; 901-test suite green). Recognition is
strict: `recognize_scalar_epilogue` confirms the body is exactly
float(partial)*wscale summed then *ascale, and fails loud otherwise. Nothing is
copied from `f32_epilogue.py` or mode-10/18.

2. DEVICE ABI (mode 256)
-------------------------
```
in0 int32 partial [M,D,N]  (M*D*N*4 B)   in1 float32 wscale [D,N]  (D*N*4 B)
in2 float32 ascale [M]     (M*4 B)       out0 float32 out [M,N]   (M*N*4 B)
D = K/256 ; M/N/D runtime ; RPC=1
```
The mode-256 adapter validates the four lengths and the scale contract, then
calls the whole-region kernel -- no epilogue arithmetic. Scale contract (frozen,
from SCALE_CONTRACT.md): finite + non-negative, `+0.0` the only legal zero, `-0.0`
and negatives refused by the SIGN BIT; checked host-side (`validate_scales`) and
in the adapter by bit inspection (no libm).

3. BUILD IDENTITY
------------------
```
epilogue build_id  1bad9fa393cb3975518b883bdeae6a6e
partial slow       72575b673d1b6eb6888b62ef4152e108   (distinct)
partial fast       8c440af7518f8956b9afe19b1e16c7dd   (distinct)
```
Shape-agnostic: all eight cases (S0-S3 x coord/extreme) share the one id; M/N/K
are runtime, absent from the build key; two fresh builds reproduce it; six
distinct source/kernel/adapter/spec/ir/artifact hashes.

4. v73 DISASSEMBLY GATE (fresh SDK-6.5 build)
----------------------------------------------
`convert_w2sf 4` (int32->sf), `sfmpy 5` + `sfadd 4` (scalar float multiply/add),
`qf32 0`, `fma 0`, `vrmpy 0`, `call 0` -- no qf32/FMA/vector, no mode-18/handwritten
epilogue symbol. Frozen in `test/qualcomm_aq83_manifests/epilogue_disasm_*`.

5. HOST BIT-EXACT (A-side, NOT the silicon authority)
------------------------------------------------------
The whole-region kernel, host-compiled with `-ffp-contract=off`, is full-element
bit-exact vs `f32_epilogue.reference_fp32_ops` for all four shapes x coord/extreme
(A's own corpus). B's independent silicon judge remains the authority.

6. EIGHT MANIFESTS (gapb.q8_scalar_epilogue_artifact.v1)
--------------------------------------------------------
`S0/S1/S2/S3 x coord/extreme` under `test/qualcomm_aq83_manifests/`, all validating
against B's real `validate_epilogue_manifest` (read-only). Each binds Worker-B's
canonical `partial/wscale/ascale/output` sha256 verbatim (from 6b4714fb; A builds
no input), path=slow, mode 256, build_id above, arithmetic_order + ffp_contract=off
+ forbidden{qf32:0,fma:0}, silicon_numerics=not_tested.

7. PUBLIC API
--------------
```python
from helion._compiler.qualcomm.q8_epilogue_jit import run_q8_scalar_epilogue
out_f32_MN, evidence = run_q8_scalar_epilogue(partial_i32_MDN, wscale_f32_DN,
                                              ascale_f32_M)
```
Returns `(np.float32[M,N], evidence)`. Scales validated host-side first. Evidence:
source_origin=helion_codegen, path/requested/compiled/executed=slow, mode 256,
rpc 1, build_id, partial/wscale/ascale/output sha256, M/N/D + exact byte lengths,
canary_ok, session_pool=b2.3-bounded, compiled_symbol.

8. HANDOFF FACTS
-----------------
| identity | value |
|---|---|
| compiler_commit (fresh-build this) | the source commit below |
| manifest_commit | the content commit below |
| effective epilogue tip | the self-reference finalize child |
| expected build id | `1bad9fa393cb3975518b883bdeae6a6e` |
| SDK / toolchain | 6.5.0.0 / 19.0.07 |

No board, no numerics status registered, no fast qf32 path (path is fixed slow).
If B's silicon surfaces a defect, the fix returns here (the epilogue shares no
addressing with the partial). Rejection matrix (host): non-epilogue body refused;
NaN/Inf/negative/-0.0 scales refused, +0.0 legal; wrong shape/length; build/hash
drift.
