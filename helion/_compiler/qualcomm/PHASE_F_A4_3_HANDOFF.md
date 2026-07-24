# Phase F-A4.3 HANDOFF — PyTorch dispatcher + 7-kernel MLP resident driver

**Track:** Worker-A (compiler emitter/runtime).
**Baseline parent (exact):** `e01ab4d1f4b32b76207ee88318dae7bcf4d76704`
(`[qualcomm] docs: Phase F-A4.2 HANDOFF (docs-only)`).
**Code-only commit:** `26131ee7ce6348fe86812145adbf0cc113954341`.

## Scope delivered

The full GPT-2 layer-0 MLP thin-slice (`c_fc+bias -> GELU -> requant ->
c_proj+bias -> residual`, M=1) driven end-to-end through
`HexagonDeviceTensor.__torch_dispatch__`. Seven kernel invokes in the frozen
F-B5.2 order (`513 -> 514 -> 515 -> 516 -> 517 -> 514 -> 519`); mode 518 never
appears; mode 514 is REUSED for both bias-adds (distinct invoke order, same
dispatch mode).

| # | mode | public op | boundary |
|---|------|-----------|----------|
| K1 | 513 | `q8_projection_m1`         | c_fc Q8 proj -> cfc_pre_bias fp32[1,3072] |
| K2 | 514 | `bias_add_f32`             | c_fc bias -> cfc_final fp32[1,3072] |
| K3 | 515 | `gelu_new_f32`             | GELU-new -> gelu_out fp32[1,3072] |
| K4 | 516 | `requant_u8`               | requant -> cproj_act envelope u8[3072]+azp+ascale (3080B) |
| K5 | 517 | `cproj_q8_projection_m1`   | c_proj Q8 proj -> cproj_pre_bias fp32[1,768] |
| K6 | 514 | `bias_add_f32` (REUSE)     | c_proj bias -> cproj_final fp32[1,768] |
| K7 | 519 | `residual_add_f32`         | residual -> residual_out fp32[1,768] |

`hexagon_torch.py`: four new handlers (515/516/517/519) + 8 `_DISPATCH`
entries (`.default` + packet forms). `resident_mlp_driver.py`:
`run_mlp_residency_chain(session, fixture, pool=None)`.

## Delivery gate — main chain enters `__torch_dispatch__`, never invoke_resident

The `hexagon_...` gate the driver must pass: every main-chain kernel is reached
ONLY by a public `torch.ops.helion_hexagon.*` op entering
`HexagonDeviceTensor.__torch_dispatch__`; the driver itself selects no mode and
calls no runner op directly.

```
grep -nE "invoke_resident|\.session\.|context\.invoke|_request\(" resident_mlp_driver.py
# -> only lines 4/24/267 (docstring + evidence-key text); 0 real calls  -> PASS
grep -nE "torch\.ops\.helion_hexagon\." resident_mlp_driver.py
# -> 7 dispatch call sites (146/149/152/155/183/187/190) + 1 docstring line 22
```

Evidence keys the F-B5.2 judge reads: `main_chain_entrypoint ==
"hexagon_device_tensor"`, `direct_invoke_resident_used == False`,
`n_kernel_invokes == 7`, `dispatch_modes == [513,514,515,516,517,514,519]`,
all DERIVED from `module.ledger.dispatch_trace` (recorded by the handlers),
not caller-prefilled.

## Provenance of the per-boundary SHAs — board-free, NOT silicon readback

**The six per-boundary SHAs and the final `residual_out` SHA are the host
source of truth from a faithful board-free oracle chain
(`resident_q8_ref` + `resident_mlp_ref`), audited off-board. They are NOT read
back from silicon intermediate tensors.** The off-board runner model resolves
every operand by `fd + byte_offset` and dispatches by mode to those oracles;
on a real board session `board_path_guard` arms and any oracle call fails loud,
so the DSP — not the host — must author every resident boundary there. This
HANDOFF makes no silicon-intermediate claim.

## Transfer ledger (F-B5.2 c1)

2 H2D (776B c_fc envelope + 3072B residual_in) + 1 D2H (3072B residual_out),
`intermediate_host_bytes == 0`. Weights/biases (`cfc_blob`/`cfc_bias`/
`cproj_blob`/`cproj_bias`) cold-load explicitly OUT of window via
`copy_from_host`, referenced by fd+offset, never re-transferred. Every
inter-kernel boundary moves by resident view; no bytes touch the host between
kernels.

## Requant 3080B envelope — two views, one storage

The mode-516 output is one 3080B allocation exposed as two views: `act`
(byte_offset 0, 3072B, u8[1,3072]) and `qparam` (byte_offset 3072, 8B, azp
int32 + ascale fp32). Same `fd` + same `mapping_generation` + same 3080B
`storage_bytes`, disjoint spans (`act` ends exactly where `qparam` begins).
Mode 517 consumes both views by reference; the host does not read or rewrite
the qparams. `requant_azp_u8 == 12` (s8 −116 + 128). Captured in
`requant_alias_view` and asserted by
`test_requant_two_views_share_one_storage_disjoint_spans`.

## Injectable pool seam (for F-A4.4)

`run_mlp_residency_chain(..., pool=None)`: when a `HexagonSessionPool` is
given the module is built over `pool.context` and handlers acquire pooled,
role-keyed outputs; absent (the F-A4.3 default) the chain runs over a fresh
context/allocator exactly as the frozen F-A3.3 driver did. The production path
is the no-pool branch of the same seam — NOT written to a fixed allocator.

## Regression attribution — 0 new failures versus parent

```
19 failed, 1652 passed, 10 skipped, 2832 deselected, 17 warnings in 489.74s
```

The 19 failures are the **pre-existing branch baseline** (build-identity /
manifest / frozen-descriptor audits requiring the DSP6 cross-compile toolchain
absent from this env) — byte-identical node IDs to the F-A4.2 baseline recorded
in `PHASE_F_A4_2_HANDOFF.md`. None lie in the F-A4.3 diff.
**Conclusion: delta = 0 versus parent `e01ab4d1`.**

## Targeted verification — 13/13 PASS

```
pytest test/test_qualcomm_hexagon_f_a4_3_driver.py
# -> 13 passed
```

## Files in the code-only commit (exactly 8)

Production: `helion/_compiler/qualcomm/device/hexagon_torch.py` (M),
`helion/_compiler/qualcomm/device/resident_mlp_driver.py` (new).
Test: `test/test_qualcomm_hexagon_f_a4_3_driver.py` (new).
Fixtures: `test/qualcomm_f_a4_fixtures/{cproj_blob.bin, cproj_bias.bin,
residual_in.bin, manifest.json, generate.py}` (new).

Excluded (not F-A4.3): `helion/_compiler/qualcomm/PHASE_F_A3_9_DESIGN_REVIEW.md`
(pre-existing untracked design doc).

## Next

F-A4.4 = fixed pool + dual-arm lifecycle + full 7-core board-free soak, over
the injectable `pool=` seam. Runs after this HANDOFF commit closes. If
Worker-B returns a definite finding, pause and process it linearly from this
HANDOFF line.
