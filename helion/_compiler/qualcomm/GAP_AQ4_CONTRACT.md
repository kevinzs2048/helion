A-Q4.0 -- int4 COMPILER/EMITTER CONTRACT AUDIT
==============================================
Worker-A (compiler emitter track). AUDIT / PROBE / PROPOSE only -- no final
emitter, no manifests, no board. Does not touch any accepted Q8 source, manifest
or build id. The logical contract below is A's independent derivation; it is a
proposal for A/B convergence, not a freeze.

Target logical contract (what a compiler-generated Q4 partial MUST compute):

    partial[m, d, n] = SUM(k in K-block d) act_u8[m, k] * logical_weight_i4[k, n]

    out: int32 [M, D = K/256, N], memory order [m][d][n] (n fastest)

No nibble-bias or correction intermediate is ever exposed at the ABI: the encoded
nibble (0..15) and the `-8*actsum` midpoint fold live entirely inside the compute
kernel, and the out-gate carries the plain signed dot only. This is the int4
sibling of `q8_partial_i32`, one extra internal term, same output shape/order.


1. WHAT ALREADY EXISTS
----------------------
* `q4_partial.py` (mode 11, `MODE_Q4_PARTIAL_U8_V1`) -- the frozen-literal Q4
  partial kernels, the exact sibling of `q8_partial.py` (mode 10):
    - `KERNEL_SLOW_C`  (`q4_partial_slow`)  scalar, coordinate-addressed straight
      into the packed nibble, `long long` accumulate, range-check, `acc -= 8*actsum`.
    - `KERNEL_FAST_FAKE_C` (`q4_partial_fast_fake`) HVX loop nest, scalar body.
    - `KERNEL_HVX_C`   (`q4_partial_hvx`)   true HVX: `Q6_V_vand_VV(p,m0f)` low
      nibble, `Q6_Vub_vlsr_VubR(p,4)` high nibble, 4x `Q6_Vw_vrmpyacc_VwVubVb`
      per packed vector, `Q6_Vw_vsub_VwVw(_,8*actsum)` correction, no int8 weight
      image ever materialised.
    - `reference_partial` (host golden from the SIGNED logical values -- the plain
      `SUM act_u8*signed_q4`, deliberately NOT the encoded-minus-correction form),
      `reference_actsum`, and `adapter_c`/`kernel_c`/`render_c_header`.
  This is the byte-identical anchor for a shared parametrized emitter, exactly as
  `q8_partial.py` anchors `q8_partial_emit.py`.
* `pack_format.py` -- FULLY layout-parametrized for Q4 already:
  `LAYOUT_HELION_Q4X4X2_KBLOCK_V1 = 2`, `DT_INT4 = 2`, `body_bytes_for(2,K,N)=K*N/2`,
  `blob_geometry(2,...)` (packed_bytes=K*N/2, scale/sumw sections identical to Q8),
  `build_blob` packs via `pack_q4x4x2`, and both the Python `hpk_check` and the
  device `BLOB_CHECK_C` refuse a Q8 blob handed to the Q4 mode (`want_dtype=INT4`,
  `want_pb=K*N/2`, `is_q4` branch). No pack-format change is needed for Q4.
* `matmul_region_codegen.emit_dma_stream_matmul_region_c` -- an EXISTING int4
  region path (`HEXKL_Q4X4X2_V2`, the mode-17-class DMA-stream kernel). This is
  the MERGED `[M,N]` streaming matmul (raw and dequant), NOT the `[M,D,N]` partial:
  raw mode folds `-8*SUM_{all K}(act)` once at the very end and writes `out+t*64`
  (merged). Its nibble decode / correction reasoning agrees with `q4_partial.py`,
  but it is the wrong out-gate for the partial and is out of scope to reuse
  directly (see the A/B convergence gate, sec 9).
* The Q8 compiler-device bridge -- fully generalisable scaffolding: internal
  `matmul_target` ContextVar, `_emit_matmul_region_c` dispatch, `device_jit`
  runner + B2.3 bounded pool, content-derived shape-agnostic `build_id`, the
  two-commit manifest handoff, and the layout-agnostic scalar fp32 epilogue.


2. WHERE THE GAPS ARE
---------------------
1. No internal target. `matmul_target.VALID_TARGETS` has `merged_mn`,
   `q8_partial_i32`, `q8_scalar_epilogue_f32` -- NO `q4_partial_i32`.
2. No region dispatch. `c_ast_walker._emit_matmul_region_c` branches only on
   `TARGET_Q8_PARTIAL_I32` (-> `_emit_q8_partial_region_c`). There is no
   `_emit_q4_partial_region_c` and no Q4 branch.
3. No shared parametrized emitter. `q4_partial.py`'s kernels are frozen literals
   with hard-coded entry symbols; there is no `q4_partial_emit.py` renaming the
   entry so the region lowering can name it after the recognized matmul.
4. No device-JIT bridge. No `q4_partial_device.py` (BufferSpec/LaunchSpec,
   mode-256 adapter) and no `q4_partial_jit.py` (carrier matmul, build_descriptor,
   manifest, runner). `device_jit` has no `build_q4_partial`/`run_q4_partial`.
5. No schema binding / manifests (out of scope for A-Q4.0; noted for the next order).


3. RECOMMENDED EMITTER APPROACH
-------------------------------
Mirror the Q8 partial one-for-one; isolate only what genuinely diverges.

* `q4_partial_emit.py` (NEW): `partial_slow_compute_c(symbol)` and
  `partial_hvx_compute_c(symbol)`, each the corresponding `q4_partial.py` literal
  with ONLY the entry symbol renamed to `_hexkl_q4_partial_<region>`. A companion
  test asserts byte-identity against the mode-11 golden -- i.e.
  `partial_slow_compute_c("q4_partial_slow") == q4_partial.KERNEL_SLOW_C` and the
  HVX equivalent -- so the shared source can never drift from the mode-11 kernel
  (exactly the `q8_partial_emit.py` regression anchor). This is the "extractable
  to a shared parametrized emitter with byte-identical proof" the order asks for:
  YES, extractable, and the byte-identical proof is a literal string equality.
* `_emit_q4_partial_region_c(name,m,n,k,path)` in `c_ast_walker` (NEW): identical
  in shape to `_emit_q8_partial_region_c` -- fail-loud `K%256`/`N%64` guards,
  symbol `_hexkl_q4_partial_<name>`, `slow`->slow body, `fast`->HVX body,
  `fast_fake` refused. Dispatched from `_emit_matmul_region_c` under
  `TARGET_Q4_PARTIAL_I32` (one branch above the existing Q8 one).

The DMA-stream v2 path (`emit_dma_stream_matmul_region_c`) is deliberately NOT the
source: it is the merged out-gate, and porting it would both change the out-gate
and pre-empt the A/B correction convergence (sec 9). The mode-11 fixed kernels are
the correct, already-golden anchor.


4. SLOW / FAST EXPECTED DISASSEMBLY CONTRACT  (real v73 probe)
-------------------------------------------------------------
Fresh SDK 6.5.0.0 / hexagon-clang 19.0.07, `-mv73 -mhvx -mhvx-length=128B -O2
-ffp-contract=off`, compiling the `q4_partial.py` slow/HVX compute bodies in
isolation (2-symbol shim). Static instruction counts from `hexagon-llvm-objdump`:

| witness            | slow | hvx | meaning                                        |
|--------------------|-----:|----:|------------------------------------------------|
| vrmpy              |    0 |  12 | integer u8xu4 dot (fast only)                  |
| vand               |    0 |   6 | low-nibble mask `&0x0F` IN-REGISTER (fast)     |
| vlsr (Vub_vlsr)    |    0 |   6 | high-nibble shift `>>4` IN-REGISTER (fast)     |
| vsub (Vw_vsub)     |    0 |   2 | `-8*actsum` midpoint correction, hoisted (fast)|
| vmem / vmemu       |    0 |   8 | streamed vector load/store (fast)              |
| qf32               |    0 |   0 | NO qf32 anywhere                               |
| sfmpy / sfadd      |    0 |   0 | NO float multiply/add anywhere                 |
| call / callr       |    0 |   0 | no libcall                                     |
| mpyi (scalar)      |    4 |   4 | scalar int mul (slow: the dot; both: address)  |

Contract to assert on a manifest-grade fresh build (`entry_disassembly` on the
full skel, like Q8's `fresh_fast_disasm_counts`; exact multiplicities may shift
with unroll, the ZEROS and the ">0" witnesses are the contract):
  * SLOW: `vrmpy=vand=vlsr=vsub=vmem=0`, `qf32=sfmpy=sfadd=0` -- pure scalar
    integer nibble decode (`and`/`asr`) + int accumulate + scalar correction.
  * FAST: `vrmpy>0` AND `vand>0` AND `vlsr>0` (in-register nibble unpack -- the
    proof no int8 weight image is materialised) AND `vsub>0` (in-register
    correction) AND `vmem>0`; and `qf32=0`, `sfmpy=0`, `sfadd=0`, `fma=0`
    (fast is RAW integer, no float -- the "fast qf32/fp32 = 0" requirement).
`vand`+`vlsr` together are the Q4-specific fingerprint the Q8 fast contract does
not have; they must be first-class disasm keys (sec 5).


5. NEW SCHEMA FIELDS
--------------------
B owns the schemas; A proposes `gapb.q4_partial_artifact.v2` +
`gapb.q4_partial_fast_artifact.v1`, structurally the Q8 manifests with these
deltas (everything else -- mode 256, `output_order "[m][d][n]"`, `build_id`
scheme, `blob{full/body/scale/sumw sha256 + off/len}`, six hashes -- identical):
  * `layout_id = 2`, `layout_version = 1`, `weight_dtype = "int4"`.
  * `buffer_spec.in1 = "full_q4_hpk1_blob"`; `blob.body_length = K*N/2` (half).
  * A `q4_decode` block so B can independently confirm the decode contract:
    `{ encoding: "symmetric_q4_0", midpoint: 8, encoded_range: [0,15],
       signed_range: [-8,7],
       correction: "minus_8_times_actsum_per_(m,d)",
       correction_operand: "activations",
       sumw_consumed_by_partial: false }`.
  * fast disasm key set gains `nibble_and` (vand), `nibble_lsr` (vlsr),
    `correction_vsub` (vsub) alongside the Q8 keys (vrmpy/vmem/qf32/sfadd/sfmpy/
    fma/call/scalar_mac).
Note for B: the partial validates the FULL blob via `hpk_check` but dereferences
ONLY the packed body (`in1 + mp.packed_off`); the `scale` and `sumw` sections are
NOT read by the partial (sumw is the deferred zero-point extension, a different
mechanism). `sumw_consumed_by_partial: false` states that explicitly.


6. REUSE vs ISOLATE BOUNDARIES
------------------------------
REUSE (parametrize / call as-is, no Q4 fork):
  * `matmul_target` ContextVar -- ADD `TARGET_Q4_PARTIAL_I32 = "q4_partial_i32"`
    to `VALID_TARGETS` (one constant + one tuple entry). Mechanism unchanged.
  * `_emit_matmul_region_c` dispatch -- ADD one branch mirroring the Q8 line.
  * `device_jit` runner + B2.3 bounded pool -- ADD `build_q4_partial`/
    `run_q4_partial` mirroring the Q8 methods (Q4 header dep list differs).
  * `pack_format` (`hpk_check`, `blob_geometry`, `body_bytes_for`, `BLOB_CHECK_C`)
    -- ALREADY Q4-parametrized; pass `HPK_LAYOUT_HELION_Q4X4X2_KBLOCK_V1`. No edit.
  * `build_id` content scheme, two-commit handoff, shape-agnostic key -- verbatim.
  * scalar fp32 epilogue (`q8_epilogue_*`) -- reused UNCHANGED (sec 7).

ISOLATE (new Q4 files / branches, because the arithmetic genuinely diverges):
  * `q4_partial_emit.py` -- different kernels: `const unsigned char* wp` (nibbles),
    nibble decode, `-8*actsum` correction. Byte-anchored to `q4_partial.py`.
  * `_emit_q4_partial_region_c` -- separate emitter (symbol `_hexkl_q4_partial_*`).
  * `q4_partial_device.py` -- BufferSpec `in1 "q4_hpk1_blob" layout_id 2`; compute
    signature `const unsigned char* wp`; adapter passes the Q4 layout constant.
  * `q4_partial_jit.py` -- carrier `matmul_u8_i4` (int8 carrier holding logical
    values in [-8,7], a REAL matmul region -- no test-kernel impersonation),
    capture under `TARGET_Q4_PARTIAL_I32`, host self-check vs
    `q4_partial.reference_partial`.

Q8-only guards -- parametrize vs isolate:
  * weight pointer SIGNEDNESS is the hard divergence: Q8 compute takes
    `const signed char* wp`; Q4 takes `const unsigned char* wp` (encoded nibbles
    are unsigned-by-construction, 0..15 < 128, fed exactly to vrmpy's signed
    weight operand). This CANNOT be a flag on the Q8 emitter -- it is a separate
    emitter. ISOLATE.
  * `hpk_check` layout arg + `want_dtype` -- ALREADY parametrized in pack_format;
    just pass the Q4 constant. REUSE.
  * `K%256` / `N%64` shape guards -- identical constants; duplicated in the Q4
    emitter for locality (same as Q8). SHARED-by-value.


7. SCALAR fp32 EPILOGUE CAN CONSUME THE Q4 PARTIAL -- UNCHANGED
--------------------------------------------------------------
The epilogue is layout-independent: it consumes `int32 partial[M,D,N]` +
`float32 wscale[D,N]` + `float32 ascale[M]` and computes
`out[m,n] = ascale[m] * sum_d(fp32(partial[m,d,n]) * wscale[d,n])`. It never sees
the weight, the blob, or the nibble packing. The Q4 partial already folds the
midpoint out, so its out-gate is exactly `SUM act_u8*signed_q4` -- the same
integer quantity the epilogue expects from the Q8 partial. Therefore the Q4
pipeline reuses `q8_epilogue_*` AS-IS: its source, symbol and build_id
(`1bad9fa393cb3975518b883bdeae6a6e`) must NOT be modified. (Its name says "q8" but
it is layout-agnostic; keep the name, do not fork it.)


8. v73 COMPILE PROBES -- RESULT
-------------------------------
Both Q4 compute bodies compile clean on the target toolchain:
  * SLOW: scalar nibble decode (`and`/`asr`) + `long long` accumulate +
    `-8*actsum`; no vector, no float, no libcall (sec 4 table).
  * FAST (HVX): integer `vrmpy` dot with in-register nibble unpack (`vand`+`vlsr`)
    and in-register `vsub` correction; `qf32=0`, `sfmpy=0`, `sfadd=0` -- fast is
    raw integer, no float, exactly as required.
These are compute-body-in-isolation counts (indicative); the manifest-grade
numbers come from `entry_disassembly` on a full skel build in the implementation
order, keyed by B's frozen disasm set + the three Q4 keys (sec 5).


9. A/B CONVERGENCE GATES (blocking, before ANY implementation)
--------------------------------------------------------------
Per the standing rule ("no direct port of mode-17 or the existing hand-written Q4
kernel until A and B independently reach the same conclusion on nibble layout,
signed decode and correction"), these three must be agreed FIRST. A's independent
derivation, for B to confirm or refute:
  1. NIBBLE LAYOUT. A byte at `wp[(v>>1)*128 + lane*4 + j]` holds two consecutive
     K-chunks of the SAME N-block: low nibble (`&0x0F`) = K-chunk `2p` (even),
     high nibble (`>>4`) = K-chunk `2p+1` (odd). `KCHUNK=64` is even, so
     `parity(v)==parity(kc)`. Packed by `weight_pack.pack_q4x4x2`.
  2. SIGNED DECODE. `encoded_u4 = signed_q4 + 8` (midpoint 8), stored nibble
     `0..15`, symmetric range `[-8,7]` (Q4_0 symmetric, NO asymmetric zero-point).
  3. CORRECTION. `-8 * SUM_{k in K-block d} act_u8[m,k]`, recomputed PER `(m,d)`,
     over ACTIVATIONS (not weights), folded so `partial[m,d,n] = SUM act*signed_q4`
     with no bias intermediate exposed; the blob `sumw` section is NOT consumed by
     the partial.
Once A and B agree on 1-3, the sec 3 emitter is a mechanical mirror of Q8.


10. HANDOFF
-----------
| item                       | value                                            |
|----------------------------|--------------------------------------------------|
| internal target (proposed) | `q4_partial_i32`                                 |
| ABI                        | in0 uint8[M,K] / in1 full Q4 HPK1 blob / in2 empty / out0 int32[M,D,N], mode 256 |
| anchor kernels             | `q4_partial.py` mode 11 (slow / fast_fake / hvx) |
| SDK / toolchain probed     | 6.5.0.0 / hexagon-clang 19.0.07 (v73, 128B HVX)  |
| epilogue reuse             | `q8_epilogue_*` UNCHANGED (build_id 1bad9fa3...)  |
| accepted Q8 assets         | untouched                                        |
Scope of A-Q4.0 ends here: audit + probe + proposal, committed separately. No
emitter, no manifest, no board. Implementation waits on the sec 9 A/B gates.
