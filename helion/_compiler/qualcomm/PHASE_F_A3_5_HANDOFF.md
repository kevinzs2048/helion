# Phase F-A3.5 HANDOFF — Q8 residency chain reaches the resident kernels THROUGH the PyTorch dispatcher

**From:** Worker-A (Helion compiler emitter/runtime track)
**Baseline adjudicated:** F-B3.5 gate1 ruled `NOT_BOARD_READY /
pytorch_dispatcher_path_missing` — the Q8 513/514 kernels were reachable only by
`run_q8_residency_chain` calling `HexagonDeviceContext.invoke_resident`
DIRECTLY; there was no torch op, so `__torch_dispatch__` never routed the Q8
chain. A real model emitting `torch.ops.helion_hexagon.q8_projection_m1` /
`bias_add_f32` had nothing to dispatch to.
**Code commit:** `057a5b2fcfb022162b726db541f0d6f38bbbe71e`
**Parent (frozen tip):** `b31d19af31…` (F-A3.4 HANDOFF)
**HANDOFF commit:** `<this file>`
**Branch:** `phase-f-device-tensor` (linear append; no amend/rebase of any
committed SHA). Board-free. Not pushed.

---

## 1. What the work order asked, and where it is answered

| # | Requirement | Where |
|---|-------------|-------|
| 1 | Register TWO real torch ops: `helion_hexagon::q8_projection_m1` (act+blob+qparam+M,N,K → resident pre_bias, mode 513) and `helion_hexagon::bias_add_f32` (pre_bias+bias → resident final, mode 514); both ENTER `HexagonDeviceTensor.__torch_dispatch__` | `hexagon_torch.py`: `q8_projection_m1`/`bias_add_f32` custom ops + `_DISPATCH` entries (`.default` + packet) |
| 2 | Handler validates device/dtype/shape/same-context, allocates resident output, MAY call frozen `invoke_resident`; NO CPU fallback / host backing / host bias / file output; unsupported combos fail explicit | `_handle_q8_projection` / `_handle_bias_add` + `_require_same_module` / `_require_dtype`; op BODY raises for non-subclass inputs |
| 3 | Rewrite `run_q8_residency_chain`: only out-of-window preload + PyTorch orchestration; main chain is `public torch op → __torch_dispatch__ → 513` then `→ 514`; driver does NOT call `context/session.invoke_resident`; keep single final D2H; K1/K2 intermediate never materializes to host | `resident_q8_driver.py` `run_q8_residency_chain` rewrite |
| 4 | Machine-readable provenance `main_chain_entrypoint="hexagon_device_tensor"` + two overloads / two dispatch events / handler id / kernel id / mode / ordered invoke — DERIVED from the actual dispatch trace, not a caller flag | driver evidence dict: `dispatch_trace`, `dispatch_event_count`, `dispatch_overloads`, `dispatch_handler_ids`, `dispatch_kernel_ids`, `dispatch_modes`, `direct_invoke_resident_used` — all from `module.ledger.dispatch_trace` |
| 5 | Tests: both ops enter dispatch; trace 513→514 exactly two invokes; CPU/mixed-context/wrong-dtype/wrong-shape fail explicit; bit-exact + residency + native-artifact regression green; no drift of modes 1/2, legacy 512, ABI v3, native ELF, build identity | `test_qualcomm_hexagon_f_a3_5_dispatcher.py` (14) + provenance regression in `test_qualcomm_hexagon_f_a3_3_driver.py` |
| 6 | Code-only commit + independent HANDOFF, linear append, no amend/rebase; no board, no push, no B files | This commit + this file |

---

## 2. The dispatcher closure (live trace, board-free)

`run_q8_residency_chain` over the off-board runner model
(`_Q8ResidentRunnerModel`) yields a provenance record DERIVED from what actually
entered `__torch_dispatch__`:

```
main_chain_entrypoint     : hexagon_device_tensor
dispatch_event_count      : 2
direct_invoke_resident_used: False
dispatch_trace:
  [0] overload=helion_hexagon.q8_projection_m1.default  handler=q8_projection_m1  kernel=f_a3_q8_projection_m1  mode=513
  [1] overload=helion_hexagon.bias_add_f32.default      handler=bias_add_f32      kernel=f_a3_bias_add_f32      mode=514
z_output_sha256    : 6c26bf5a9db3bfcdf380d4aec901242301acc86f287779135db1164765cfc00c  (frozen golden Z, bit-exact)
pre_bias_ref_sha256: fa00950724fb110b0701f2ad7aa1ece51ef2c464abef1d2f0b21c015e26353fe  (frozen pre_bias, bit-exact)
```

The main chain no longer calls `ctx.invoke_resident`; the two kernel invokes are
reached ONLY as `torch.ops.helion_hexagon.q8_projection_m1(...)` and
`...bias_add_f32(...)` on hexagon device tensors, each entering
`HexagonDeviceTensor.__torch_dispatch__` and routing to the handler, which binds
the mode from the ABI table and reaches the frozen `invoke_resident`. Preload
(blob+bias, out of window) and the 776B envelope H2D / 12288B final D2H remain
host orchestration. K1's resident pre_bias is K2's resident input by reference
(same fd/generation/offset) — the projection handler allocates the buffer the
bias-add reads, so no host materialization sits between the two dispatched ops.

---

## 3. Files touched (delivery tree at head)

Production:
```
19b99325fc2d8a4252100a4dea825d7beddc830a6fb19ca8fc228fe1693fea0b  hexagon_torch.py
cdad322a944abb86d10f61cbff18a489fc72fde504a403b97c42f0aa59d2e2d0  resident_q8_driver.py
```
Tests:
```
e2fe7d2e8531a34539f3fe8b142ab4ca1f432f7ab9a328c431ba8422cb68fda1  test_qualcomm_hexagon_f_a3_3_driver.py  (provenance regression added)
d2f6388c3fb70e8408bc913128cee1d1aefb4191b5ae06162b0aef83b6562d22  test_qualcomm_hexagon_f_a3_5_dispatcher.py  (NEW)
```
Diffstat: 3 tracked files +249/−16, plus 1 new test file. NO frozen header,
native `.C`, ABI, or B-owned file touched.

---

## 4. What the dispatcher adds to `hexagon_torch.py`

- Two `torch.library.custom_op` registrations under `helion_hexagon`
  (`q8_projection_m1`, `bias_add_f32`) with `register_fake`; the op BODY raises
  `DeviceDispatchError` for non-hexagon inputs (no host path).
- `_handle_q8_projection` (mode 513) and `_handle_bias_add` (mode 514): strict
  operand validation, resident output allocation, ABI-bound `invoke_resident`,
  ledger `dispatch_trace` record.
- `_require_same_module` / `_require_dtype` guards.
- `_DISPATCH` entries keyed by both `.default` overload and `_overloadpacket`.
- `ResidencyLedger.dispatch_trace` + its `snapshot()` field.

---

## 5. No-drift

- ABI v3, `RESIDENT_KERNEL_MODES` {513, 514, and F-A1 1/2} unchanged
  (`TestNoDrift.test_mode_bindings_are_frozen`).
- F-A1 scalar-broadcast path (aten.add → mode 1) still routes through
  `__torch_dispatch__` (`test_f_a1_scalar_kernels_still_route_through_dispatch`).
- Legacy mode-512, native ELF, build-identity, native-artifact gate untouched:
  no production file outside the two above changed; F-A3.4 native suites green.

---

## 6. Test ledger (board-free; conda env `main`, torch 2.12.0+cpu; SDK present)

```
F_A3_5_DISPATCHER            14 passed   (register, 513/514 invoke, bit-exact, two-op chain, fail-loud x5, no-drift x2)
F_A3_3_DRIVER                11 passed   (incl. new: main chain went through the dispatcher)
F_A3_4_EVIDENCE / NATIVE_KERNELS / MULTIINPUT_ENTRY / BOARD_ORACLE_FENCE / NATIVE_ARTIFACT_GATE / F-A1 torch: all green
-----------------------------------------------------------------
Full board-free Qualcomm F_A2/F_A3/resident sweep: 326 passed, 10 skipped
```
`git diff --check` clean.

---

## 7. Scope discipline

NOT pushed. No board run. No Worker-B file touched (B's frozen worktree
`phase-f-verify @ b5475e7b` is independent). No amend/rebase of any committed
SHA. Frozen golden Z (`6c26bf5a…`) and pre_bias (`fa009507…`) reproduced
bit-exact through the dispatcher path.

Awaiting B audit / re-freeze / board trial.
