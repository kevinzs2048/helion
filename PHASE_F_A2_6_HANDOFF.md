# Phase F-A2.6 HANDOFF — resident kernel-id/mode binding closure (Worker-A → Worker-B)

Board-free freeze of F-A2.6. This closes one item: the resident DSP dispatcher
`helion_resident_kernel_entry(int mode, …)` selects a kernel by an integer
`mode`, never by the kernel-id string — the string never crosses to the DSP.
F-A2.2/F-A2.3 left the host dispatcher calling `invoke_resident` with **no
mode**, so it defaulted to 0; on silicon the first K1 invoke returned
`HEX_ERR_BAD_MODE` (1003), and the board-free model masked it by computing on
the kernel-id string alone. F-A2.6 binds each resident kernel-id to a unique
mode in the shared ABI and threads that mode through every layer, closing every
place the binding could be skipped.

Phase F is **not** complete: no silicon bit-exact, no real residency, no
transport ledger. This is the mode-binding closure + test freeze only. A stays
off the board and does not push.

## Scope (exactly what changed, and what did not)

Changed: the shared kernel-id→mode table in `abi.py` + its rendered header
defines; the DSP dispatcher now switches on those defines not integer literals;
the PyTorch dispatcher passes the bound mode explicitly; `invoke_resident`
rejects unset/unknown/mismatched modes pre-RPC and re-verifies the DSP evidence
mode; the off-board runner model dispatches by mode; a new test file; this
HANDOFF. **Not** changed: the resident descriptor ABI (no bump — `mode` is an
existing invoke payload field, not a descriptor field), `run_resident`, runner
control-protocol 5, the resident-only link closure, or any numeric result.

## Commit chain (full 40-hex, linear; no amend/rebase)

| step | SHA | responsibility |
|------|-----|----------------|
| parent | `b82c26b47d048e4e3efd3d6fe9f8df2a1b72b24f` | F-A2.5 HANDOFF freeze (prior HEAD) |
| code-only | `2d794197db8b1e4b341d6af3520499010cfaedc5` | mode binding + header render + C dispatcher + dispatcher + invoke guard/re-verify + model + tests |
| HANDOFF | _(this commit; parent = code-only)_ | this document |

- **code-only HEAD:** `2d794197db8b1e4b341d6af3520499010cfaedc5`
- **code-only parent:** `b82c26b47d048e4e3efd3d6fe9f8df2a1b72b24f`
- branch `phase-f-device-tensor`; ancestry strictly linear parent → code-only → HANDOFF.

## code-only diffstat (10 files, +596 / −19)

```
 helion/_compiler/qualcomm/device/abi.py            |  47 +++
 helion/_compiler/qualcomm/device/helion_hexagon_abi.h |   8 +
 helion/_compiler/qualcomm/device/helion_resident_kernels.c |   8 +-
 helion/_compiler/qualcomm/device/hexagon_device_tensor.py |  44 +-
 helion/_compiler/qualcomm/device/hexagon_torch.py  |   9 +-
 test/test_qualcomm_device_tensor.py                |   4 +-
 test/test_qualcomm_hexagon_f_a2.py                 |  40 +-
 test/test_qualcomm_hexagon_f_a2_1_faultloud.py     |  10 +-
 test/test_qualcomm_hexagon_f_a2_2_resident_entry.py |   2 +-
 test/test_qualcomm_hexagon_f_a2_6_mode_binding.py  | 443 +++++++++++++++++++++
 10 files changed, 596 insertions(+), 19 deletions(-)
```

## Per-file SHA256 (working-tree content at code-only HEAD)

```
4b56d5f2211d30f7f5d59dc942cc707fee10e5b5c4201bd7fff5a134289528e9  abi.py
d2ab0aebb5dd9d8c3ecdaab62ee4082618be79abc951fec8d0fbea458ee58d9c  helion_hexagon_abi.h
c1454be1e271053a8fcace0a356c53d3b97c02753befda65b2858eb6236402cc  helion_resident_kernels.c
8b50ddd2c67f27dedc9757e277045f6ab9a41f3d7cf45c23c7d58e2476110960  hexagon_device_tensor.py
23bd6bfb18dda3672701310ea37e99b41649f71d6946fde361b006bc1c5f1279  hexagon_torch.py
a025fce9a952475edbcdaa8353408d15f5b63916392100101dcc344c0627a01b  test_qualcomm_device_tensor.py
a3f5e37dbc1213d5d4c18f662202489d8e68544b472c405206e453a1bb18bbdf  test_qualcomm_hexagon_f_a2.py
7468e515f3409115bedd3cc2f030182d4b612be07486326747db0dd227b15f74  test_qualcomm_hexagon_f_a2_1_faultloud.py
8843e43c7fa65cd6c39d15dad2cf96d78e0152f93e909e47cfc3c62bee21de93  test_qualcomm_hexagon_f_a2_2_resident_entry.py
b7566fc891ef007a78e4abd57a9ea5eaecbbbf2a04c71ab17dfcc8367011754f  test_qualcomm_hexagon_f_a2_6_mode_binding.py
```

## The defect (root cause)

The DSP dispatcher `helion_resident_kernel_entry(int mode, …)` selects K1 when
`mode == 1`, K2 when `mode == 2`, and returns `HEX_ERR_BAD_MODE` (1003)
otherwise — the kernel-id string is a host-side label that never crosses to the
DSP. The host dispatcher `_binary_scalar_kernel` called `invoke_resident(…)`
with no `mode`, so the payload defaulted to 0. On silicon the first K1 invoke
therefore hit the bad-mode branch and returned 1003. Board-free this was masked:
the runner model's `_apply_kernel` switched on the **kernel-id string**, so it
computed the right op regardless of the (absent) mode — a false green.

## The fix (unique binding threaded through every layer)

`f_a1_k1_add_scalar → 1`, `f_a1_k2_mul_scalar → 2`. The binding is 1:1 and the
reserved unset value 0 is never a valid selector.

- **abi.py (source of truth):** `RESIDENT_MODE_UNSET = 0`, `RESIDENT_KERNEL_MODES`
  (the 1:1 table), `RESIDENT_VALID_MODES = frozenset(table.values())`, and
  `resident_mode_for(kernel_id)` which **raises KeyError** for an unbound id —
  no default, no mode-0 path. `render_c_header()` emits
  `HELION_RESIDENT_MODE_UNSET` + one `HELION_RESIDENT_MODE_<KERNEL>` define per
  entry; `helion_hexagon_abi.h` regenerated (the drift test pins file == renderer).
- **helion_resident_kernels.c:** the DSP dispatcher switches on the rendered
  defines (`mode == HELION_RESIDENT_MODE_F_A1_K1_ADD_SCALAR` / `…_K2_MUL_SCALAR`),
  not integer literals, so it cannot drift from the host binding; unset 0 and any
  unknown selector fall through to `HEX_ERR_BAD_MODE`.
- **hexagon_torch.py:** `_binary_scalar_kernel` resolves `mode =
  abi.resident_mode_for(kernel_id)` and passes it **explicitly** to
  `invoke_resident` — never the default.
- **hexagon_device_tensor.py:** `invoke_resident` rejects `mode ∉
  RESIDENT_VALID_MODES` (unset 0 / unknown) **before the RPC** with
  `DeviceTensorABIError`, and rejects a valid-but-mismatched (kernel-id, mode)
  pair the same way — no silent inference, no CPU path. After a board success it
  re-verifies the DSP-authored evidence `mode` equals the expected binding;
  a mismatch (including evidence mode 0, or the other kernel's mode) invalidates
  the session.
- **off-board model (test_qualcomm_hexagon_f_a2.py):** `_apply_kernel` now
  dispatches by **mode** and pins the (kernel-id, mode) pairing to the abi
  binding, raising the same bad-mode signal the board returns for unset/swapped/
  mismatched inputs — it no longer computes by kernel-id alone.

The invoke payload's `mode` is a plain integer field; **no descriptor ABI bump**
(`RESIDENT_OPERAND_DESC_BYTES` and `RESIDENT_ENTRY_ABI_VERSION` are unchanged),
and no existing wire field changes meaning.

## Test coverage (`test_qualcomm_hexagon_f_a2_6_mode_binding.py`, 28 tests)

| class | gate | what it pins |
|-------|------|--------------|
| `TestModeBindingIsShared` (7) | board-free | binding is unique/explicit; unset 0 not a valid selector; `resident_mode_for` maps each id and **raises KeyError** for an unbound id; header renders the defines; checked-in header matches Python; the `.c` switches on the defines (no bare `mode == 1`/`mode == 2` literals) |
| `TestDispatcherPassesExplicitMode` (3) | board-free | add carries mode 1, mul carries mode 2; no invoke ever carries the unset mode; the mode survives JSON serialization |
| `TestInvokeRejectsBadModeBeforeRpc` (5) | board-free | unset 0, omitted (default), unknown 7, and mismatched (K1-id + mode 2) are each refused **before the wire** (`invoke_resident` absent from `session.ops`); a valid matching mode reaches the wire |
| `TestHostReverifiesEvidenceMode` (3) | board-free (stub board session) | matching evidence mode accepted; evidence mode 0 against a real selector invalidates; evidence claiming the other kernel invalidates |
| `TestNativeKernelEntryDispatchesByMode` (5) | native cc + ctypes | the **real** `helion_resident_kernels.c` compiled with host `cc`: mode 1 adds, mode 2 multiplies, mode 0 and unknown 9 return `HEX_ERR_BAD_MODE` with output untouched; native defines == Python binding |
| `TestOffboardModelNoLongerMasksMode` (3) | board-free | model `_apply_kernel` rejects mode 0 and swapped mode; a mode-0 `invoke_resident` request surfaces `HEX_ERR_BAD_MODE`, not a masked success |
| `TestExistingNumericPathsUnaffected` (2) | board-free | K1→K2 still bit-exact; nonzero-offset view still consumed (modes 1, 2) |

## Request + mode-evidence example (board-free, real host contract)

```
REQUEST  k1: kernel_id=f_a1_k1_add_scalar  mode=1
EVIDENCE k1: evidence.mode=1  rpc_rc=0  abi_path=fd_offset_dsp_map
REQUEST  k2: kernel_id=f_a1_k2_mul_scalar  mode=2
```

The host re-checks `evidence.mode == resident_mode_for(kernel_id)` on every board
success; the DSP stamps the mode it actually dispatched on, so the check proves
the kernel that ran is the kernel the host bound.

## Cross-build evidence (SDK: DSP6 ELF re-pin)

`helion_resident_kernels.c` changed (dispatcher now switches on the rendered
defines), so the resident DSP skel ELF moves. Cross-built via
`hexagon_cross.cross_compile_skel(KERNEL, "", w, omit_adapter_c=True, resident_only=True)`:

- `readelf`/`assert_hexagon_elf` machine: **QUALCOMM DSP6 Processor**.
- **resident-only DSP6 skel ELF sha256:** `5256f9ae81575fb8fbedf917fb66d54ff1d146de7a9139bcc80243121a6de2be`
  (was `2434fe2270c1c248bda374b75aeb80c92a9fa6c0d5bb717bcada175f0b6acf7e` at F-A2.5).
- **`nm -D` undefined set:** `{HAP_mmap_get, HAP_mmap_put, __hexagon_moddi3,
  __hexagon_udivdi3, __hexagon_umoddi3, __register_frame_info_bases, memset}` —
  `helion_kernel_entry` is **NOT** among them (the F-A2.5 link closure holds).
- **resident closure symbols present:** `helion_resident_kernel_entry`,
  `f_a1_k1_add_scalar`, `f_a1_k2_mul_scalar`, `helion_hexagon_run_resident`.
- fingerprint `resident_only == True`.

## Verification gates (run on committed code-only HEAD `2d794197`)

- **F-A2.6 file:** **28 passed** (native kernel-entry class ran, not skipped).
- **Combined regression: green, 0 failed** across the F device-tensor +
  hexagon-torch + q8/jit + phase-e suites:
  `test_qualcomm_device_tensor.py`, `test_qualcomm_hexagon_f_a2.py`,
  `test_qualcomm_hexagon_f_a2_1_faultloud.py`,
  `test_qualcomm_hexagon_f_a2_2_resident_entry.py`,
  `test_qualcomm_hexagon_f_a2_3_descriptor_semantics.py`,
  `test_qualcomm_hexagon_f_a2_5_resident_only.py` (14, SDK-gated ran),
  `test_qualcomm_hexagon_f_a2_6_mode_binding.py`,
  `test_qualcomm_hexagon_device.py`, `test_qualcomm_hexagon_torch.py`,
  `test_qualcomm_device_runner.py`, `test_qualcomm_b11_device_jit.py`,
  `test_qualcomm_phase_e_fused_device_runtime.py`.
- **`nm` / `nm -D` / `readelf`:** ran on the re-pinned resident-only DSP6 ELF;
  closure results above.
- **`compileall`** on the changed `.py` files: **OK**.
- **`git diff --check`:** **clean**.
- **`./lint.sh` (ruff/pyrefly):** NOT executed — no ruff/pyrefly module in the
  local `main` env and dependency installation is prohibited. Known gap;
  `compileall` + `git diff --check` stand in locally. Lint enforced at push/CI.

## Hand-off to Worker-B

This document + the code-only commit `2d794197…` are the sole trigger. The DSP
**skel ELF changes** with this fix (the dispatcher now switches on the rendered
`HELION_RESIDENT_MODE_*` defines), so B independently rebuilds the resident skel
and re-pins the skel ELF sha against `5256f9ae…`. On silicon the K1 invoke now
carries `mode=1` and K2 carries `mode=2`, so the first K1 invoke no longer
returns `HEX_ERR_BAD_MODE` (1003) — this closes the resident mode-selector block
recorded against the earlier board trial. The runner control-protocol is
unchanged from F-A2.4. A stays off the board and does not push; the working tree
is clean after the HANDOFF commit.
