# Phase F-A6.3 HANDOFF — Full-Block Runtime Driver + 527/528 Public Ops

**Worker-A → Tech Lead / Worker-B.** Board-free, code-only + docs-only. No
push, no board run, no B files touched.

## Binding

| Field | Value |
|---|---|
| Workorder | F-A6.3 GREEN (full-block runtime composition layer) |
| F-B7.4 runtime freeze | `61992815180c178a47cf22ada6370672821a6ece` |
| runtime_contract_sha256 | `f5319ade017de4ef44ff79babbec131b67670ecdc8885b08ea0e07958aebdae9` |
| Parent (F-A6.2 HANDOFF) | `7fbdab6709a1fbea03823c9461391101b7e3372e` |
| Code-only commit | `c133e0c702bceab36f0d2da0a95832e031040292` |
| Docs-only commit | *(this commit — see git log HEAD)* |
| Branch | `phase-f-device-tensor` |

## What F-A6.3 is

A **runtime composition layer** over already-accepted numeric slices — it
adds NO new native kernel. It lands the two remaining public torch ops
(528 LayerNorm, 527 LN→envelope requant) and a full-block driver that runs
the frozen 21-invoke GPT-2 layer-0 block decode entirely through
`torch.ops.helion_hexagon.*` → `HexagonDeviceTensor.__torch_dispatch__` →
handler. Numeric verdicts are delegated to the frozen F-A4/F-A5/F-A6.1/
F-A6.2 kernels; F-A6.3 only proves the runtime *composition* (op schema,
dispatch order, lifecycle, residency, transfer).

## Deliverables (blob SHAs at code-only commit c133e0c7)

| File | Blob | Status |
|---|---|---|
| `device/hexagon_torch.py` | `833fa5a7312c17eef6a634ba5c9e5ad52581a56c` | +126 lines (527/528 ops) |
| `device/resident_full_block_driver.py` | `e36ea91b3b3141bbd37458bc8eaadc8966416f91` | new (492 lines) |
| `device/resident_full_block_ref.py` | `5680544bc7795ed915cc2f766214ba166470fa5a` | +20/-1 (additive material) |
| `test/test_qualcomm_hexagon_f_a6_3_driver.py` | `9def9fd1047ca19dc0b4cd280a76398cfeca4c47` | new (563 lines) |
| `test/qualcomm_f_a6_fixtures/manifest.json` | `63ecc10d36425cf2fbbbea61620c46755c32fbb8` | new |

### Fixture (`test/qualcomm_f_a6_fixtures/`, sha256 of committed bytes)

```
x0.bin           428e5a205c715c08ccf8579d2b43ee471c9e45325304b6e78b98387c2bb21039
ln1_gamma.bin    87c92a5f0409ab2a8f2b92a9ebbb62ab9215590402d38929402c84357d53e4ae
ln1_beta.bin     5a4a949fb3e7a463e3f1aca6f5285979f5fd330d9432ef9f272adb8d55bfbb2d
ln2_gamma.bin    b9e28ffbdfcac5b56ba9a9e8ccd9fe0efcc603f4f0d00685615e1c9cc9994960
ln2_beta.bin     52af0f6c03edf6298c4819da6d63b831cae48de804a0a23b19aca674efadf3b2
cattn_blob.bin   15aef0974f9d723cb72ae8e018889a770b508af6e0d039ff9d668a338eb9bd6a
cattn_bias.bin   ef36c6f4fcc7f15fdb5882316834dc7e304ae5f9e8ae32673108c6efa441f787
acproj_blob.bin  c587c43202c2d9d8053b442a1b295585f27bb30470d7c731ae4d30610189b30e
acproj_bias.bin  52c55de1fa9685a50e5bd91c5741fc9ad80c03671c1eec71d92010194140e9a7
cfc_blob.bin     3dd6ca66ad7da9cca1d0247093f1ca29bcbbb582affdb8ee6f6e187f867e209f
cfc_bias.bin     d71a74a230d32edd0a3e2562ba65a4cbc8ca1d1ff918a5f53468b0d096ad0086
mcproj_blob.bin  985bec1037f0b4c30fc389bd3f3ffc43901fa22a4ee2e4399c454624c4ddf71d
mcproj_bias.bin  10a0e86f0d29a95ba16fa1a2cf5cca3ccc9b8c5cc21e82ed3169f40101e459be
k_slab_init.bin  da47c6675dd3bd1c225732eaf2f3dbb87bd459ef7a13057899199ececcd64c5f
v_slab_init.bin  8fd367b36710785f11cc6df8ad9817ae0b5dc49d130591d2e4633ef941ee9047
manifest.json    4a113e5b6c8af807028dd5c732f097956299f5e39c75164ab24066baccb2f26a
```

`manifest.json` schema `phase_f.a6.fixture.v1`. All bytes reproducible from
the cached `openai-community/gpt2` rev `607a30d7…` via
`resident_full_block_ref.generate_full_block_material_and_goldens`
(`test/qualcomm_f_a6_fixtures/generate.py`). `k_slab_init`/`v_slab_init`
SHAs match the F-A5 fixtures byte-for-byte (same checkpoint/prompt) — a
consistency signal, not a copy. `x0` is the sole in-window H2D (3072B) and
serves BOTH the ln_1 input and the attention 519 residual addend.

## Frozen 21-invoke torch-op order (DERIVED from `module.ledger.dispatch_trace`)

```
528 527  520 514 521 522 523 524 526 525 514 519  528 527  513 514 515 516 517 514 519
```

`n_kernel_invokes = 21`. Sub-orders: `o[0:2]=(528,527)` ln_1+requant;
`o[2:12]` attention-10; `o[12:14]=(528,527)` ln_2+requant; `o[14:21]`
MLP-7. Every mode resolved via `abi.resident_mode_for(kernel_id)` — no
numeric copy. 518 absent.

## Boundary goldens (bit-exact vs frozen F-B7.1 strict-fp32)

| Boundary | sha256 | Match |
|---|---|---|
| `attn_out` | `e2de63181fe2bd4ec94e7d03f51167c040912d32a703d8f54e27125c73064f6e` | ✅ F-B7.1 |
| `block_out` | `14dd915f826b8281d7031dc9f8afcac0a614a018fd74c58654a4f48a9e13affe` | ✅ F-B7.1 |
| `ln1_out` | `afac98b96874ee73387cb3e15d3da8c015e374593d7a1ddb40b0f209dc5509a8` | ✅ F-B7.1 |
| `ln2_out` | `ccaaa5e0daf500dddced9893a280ef4764506c8db0dc6a562774379ea96415f6` | ✅ F-B7.1 |

## Residency / lifecycle ledger (from driver evidence dict)

**Transfer (timed window):**
- `h2d_count=1`, `h2d_nbytes=[3072]` — block input x0 only.
- `d2h_count=1`, `d2h_nbytes=[3072]` — block output only.
- `intermediate_host_bytes=0`; `kv_d2h_count=0`.
- `window_open_event=block_input_h2d`, `window_close_event=block_out_d2h`.
- `kv_init_out_of_window=True`; `weight_bias_gamma_beta_cold_load_out_of_window=True`.

**Dual-consumer descriptors (same storage, alive through last consumer):**
- `x0_alias`: ln1_input and attn_residual share fd/allocation_id/generation
  (`blk14`); `x0_alive_through_last_consumer=True`.
- `attn_out_alias`: ln2_input and mlp_residual share fd/allocation_id/
  generation (`blk25`); `attn_out_alive_through_last_consumer=True`.

**527 envelope split-views (one 776B storage, offsets 0/768):**
- `ln1_env_alias` / `ln2_env_alias`: `act_storage_bytes=776`,
  `act_byte_offset=0`, `act_logical_bytes=768`, `qparam_byte_offset=768`,
  act_fd == qparam_fd, same generation.

**Entry discipline:** `main_chain_entrypoint=hexagon_device_tensor`;
`direct_invoke_resident_used=False`; `pool_enabled=False` (pool= seam
preserved, no fixed pool). Board path refuses the host reference.

## Verification

| Suite | Result |
|---|---|
| F-A6.3 driver suite (`test_qualcomm_hexagon_f_a6_3_driver.py`) | **25 passed** (23 RED→GREEN + 2 zero-drift) |
| Adjacent F-A6.1/A6.2 + attention (F-A5.2/5.3/5.4) + MLP (F-A4.3/4.4) | **171 passed** |
| Bounded drift regression¹ | **460 passed**, delta=0 |

¹ Drift regression = ABI/mode-binding/dispatcher/native/pack/session/
bridge/routing suites: `test_qualcomm_hexagon_torch`,
`…_f_a2{,_1,_2,_3,_5,_6_mode_binding}`, `…_f_a3_1_abi`,
`…_f_a3_4_native_kernels`, `…_f_a3_4_native_artifact_gate`,
`…_f_a3_5_dispatcher`, `…_f_a3_5_legacy_identity`, `test_qualcomm_mode18`,
`test_qualcomm_hexagon_device`, `test_qualcomm_device_tensor`,
`test_qualcomm_pack_format`, `test_qualcomm_resident_session`,
`test_qualcomm_torch_bridge`, `test_qualcomm_torch_contract`,
`test_qualcomm_routing`, `test_qualcomm_quantized_api`.

**Disclosed scope:** full `-k qualcomm` is NOT run — it hangs off-board in
`inet_csk_accept` (RPC listener; known environmental). The curated set
above covers every suite the 528/527 op additions could plausibly touch.
The 2 SwigPy `DeprecationWarning`s in `test_qualcomm_torch_bridge` are
pre-existing/environmental (identical on parent).

## Design doc

`helion/_compiler/qualcomm/PHASE_F_A6_3A_FULL_BLOCK_RUNTIME_DESIGN.md`
(read-only survey + runtime design; docs-only commit).

## Standing status

No board run, no perf, no push. Phase F not concluded. F-A6.3 is
board-free GREEN; awaits Worker-B's runtime-composition segment review
against the frozen F-B7.4 ruler.
