# Phase F-A5.3 HANDOFF — attention/KV PyTorch dispatcher + board-free resident driver

**Track:** Worker-A (compiler emitter / runtime). Board-free, code-only. NO board,
NO push, NO B-file edits. **HOLD after commit — do NOT enter F-A5.4 until an
explicit Tech-Lead release.**

**Parent:** frozen F-A5.2 `f25981ad` (native attention/KV kernels 520-526),
accepted SEGMENT_PASS by F-B6.3 `e9245852`. Ground truth is the F-B6 freeze
`72a8edb7` (single-value GPT-2 L0 M=1 attention/KV contract).

## What shipped

The GPT-2 layer-0 M=1 attention thin-slice now runs end-to-end through
`HexagonDeviceTensor.__torch_dispatch__` — ten resident kernel invokes, each
reached ONLY by a public `torch.ops.helion_hexagon.*` op. The driver never
selects a mode and never calls `invoke_resident`/session/context/runner itself.

### Files
- **M** `helion/_compiler/qualcomm/device/hexagon_torch.py` (+363): seven public
  custom ops (`c_attn_q8_projection_m1`, `kv_append_read`, `qk_scaled`,
  `softmax_causal_f32`, `v_aggregate`, `ctx_requant_u8`,
  `attn_cproj_q8_projection_m1`) + `register_fake` for each + seven `_DISPATCH`
  handlers (14 `_DISPATCH` entries: `.default` overload + packet per op). 514
  (`bias_add_f32`) and 519 (`residual_add_f32`) are REUSED as-is.
- **A** `helion/_compiler/qualcomm/device/resident_attention_driver.py` (new):
  `run_attention_residency_chain(session, fixture, pool=None)`.
- **A** `test/test_qualcomm_hexagon_f_a5_3_driver.py` (new): 20 board-free tests.
- **A** `test/qualcomm_f_a5_fixtures/` (new): 8 committed real material bins +
  `manifest.json` + `generate.py`.

## Contract compliance

- **Handler order (mandatory):** `520 → 514 → 521 → 522 → 523 → 524 → 526 → 525
  → 514 → 519`. Derived from the live dispatch trace, not asserted:
  ```
  520 f_a5_c_attn_q8_projection_m1     514 f_a3_bias_add_f32
  521 f_a5_kv_append_read              522 f_a5_qk_scaled
  523 f_a5_softmax_causal_f32          524 f_a5_v_aggregate
  526 f_a5_ctx_requant_u8              525 f_a5_attn_cproj_q8_projection_m1
  514 f_a3_bias_add_f32                519 f_a4_residual_add_f32
  ```
  mode 518 never appears. The two 514 invokes reuse the same op/mode/kernel_id
  but carry distinct shapes: `bias_add_shapes = [(1,2304), (1,768)]`.
- **mode source:** every handler takes its mode ONLY from
  `abi.resident_mode_for(kernel_id)`.
- **521 residency:** K/V are TWO independent slab storages (fds 504/505, distinct
  allocation ids, 49152B each). The op appends the decode row into each slab in
  place (row @ `append_byte_offset=18432`); the handler feeds `[qkv, v_slab] ->
  k_slab`, returning the K slab (no fresh alloc). `k_read`/`v_read` are slab
  VIEWS built AFTER the 521 invoke — offset 0, span 21504 (7×3072), sharing each
  slab's fd + `mapping_generation`. Slabs stay live through the reads
  (`slab_alive_through_read=True`). KV never D2H (`kv_d2h_count=0`).
- **526 envelope:** 776B (u8[1,768] ++ azp int32 ++ ascale fp32); activation +
  qparam are two views of the one resident output, offsets 0 / 768 — derived
  from frozen shapes.
- **Transfer ledger:** exactly 2 H2D (`[776, 3072]` = c_attn envelope +
  residual_in) / 1 D2H (`[3072]` = attn_out) / `intermediate_host_bytes=0` /
  `kv_d2h_count=0`. Weights, biases, and the two initial KV slabs cold-load OUT
  of window. Window opens at `cattn_activation_h2d`, closes at `attn_out_d2h`.
- **pool seam:** `pool=` kwarg is OPTIONAL and defaults `None`. Absent, the chain
  runs over a fresh `HexagonDeviceContext(session)` + `HexagonDeviceModule(ctx)`
  — NOT a silently-adopted host allocator. This segment does NOT implement the
  real fixed pool or the perf dual-arm; `pool_enabled=False` on the default path.
- **board guard:** the whole DSP chain runs under `board_path_guard()` when
  `is_board`; any board-session oracle recompute fails loud.

## Numeric result (board-free oracle = host source of truth)

`attn_out_sha256 = e2de6318…3064f6e` == frozen F-B6 golden.
`ctx_act_u8 = 62518ff2…c509b0` byte-exact.

**KEY NUMERIC PROOF (fp32 ABI faithfulness):** the driver carries fp32 across
EVERY ABI boundary — the softmax consumes the fp32 QK^T scores, NOT the F-B6
oracle's fp64-accumulator shortcut. Consequence: `probs` and `ctx` (the two fp32
boundaries downstream of the softmax divergence point) differ from the frozen
fp64-input goldens by less than the 2e-3+2e-3·|golden| envelope, and the mode-526
u8 requant collapses that sub-envelope diff so `ctx_act_u8` and every downstream
boundary are byte-exact again. Therefore:
- byte-exact `sha256` keys (9): cattn_pre_bias, qkv, kv_k_read, kv_v_read, scores,
  ctx_act_u8, cproj_pre_bias, attn_pre_res, attn_out — all == `_B_FREEZE_SHA`.
- envelope-judged `boundary_fp32` keys (10): the above fp32 set plus probs, ctx —
  all within 2e-3/2e-3. `probs`/`ctx` are intentionally NOT in the byte-exact
  `sha256` dict (they would drift; that is the proof, not a regression).

## Verification

- `test/test_qualcomm_hexagon_f_a5_3_driver.py`: **20 passed**.
- Full `-k qualcomm` sweep: **1817 passed, 19 failed, 10 skipped**. The 19 are the
  pre-existing baseline (Q4/Q8/phase-D build-identity + manifest + t1_transport
  tests needing the DSP6 cross toolchain). **Regression delta = 0** — no F-A5
  test among the failures, F-A5.2 native / F-A4 / legacy identity all green.

## Status / next

- Code-only commit on `phase-f-device-tensor`. NOT pushed.
- **HOLD.** Awaits B audit of the F-A5.3 dispatcher+driver segment and explicit
  Tech-Lead release before F-A5.4 (the real fixed pool + perf dual-arm over the
  `pool=` seam).
