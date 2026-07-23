# Phase F-A2.5 HANDOFF — resident-only skel dynamic-link closure (Worker-A → Worker-B)

Board-free freeze of F-A2.5. This closes one item: a resident skel cross-built
without a JIT adapter left the legacy `helion_kernel_entry` **undefined** in the
DSP ELF dynamic symbol table, so a FastRPC DSO-open of that object cannot
resolve the symbol and the module never loads — the preflight DSO-open failure
that hit before any chain window. F-A2.5 introduces an EXPLICIT resident-only
compile mode that removes the undefined symbol while keeping the IDL-required
legacy export present and failing loud.

Phase F is **not** complete: no silicon bit-exact, no real residency, no
transport ledger. This is the link-closure fix + test freeze only. A stays off
the board and does not push.

## Scope (exactly what changed, and what did not)

Changed: an explicit `resident_only` build mode in the cross backend; the fixed
wrapper's legacy-entry declaration/call now guarded by that mode; a new abi
status `HEX_ERR_LEGACY_UNSUPPORTED`; the two genuine resident-only build
callsites; a new test file; this HANDOFF. **Not** changed: `run_resident`, the
resident descriptor ABI, runner control-protocol 5, K1/K2 kernels, or any
numeric/execution logic. Legacy/JIT builds (mode unset) keep the original
behaviour and still call the real adapter's `helion_kernel_entry`.

## Commit chain (full 40-hex, linear; no amend/rebase)

| step | SHA | responsibility |
|------|-----|----------------|
| parent | `17d88f09aa7ef7f10813616d1f908e89f337aa42` | F-A2.4 HANDOFF freeze (prior HEAD) |
| code-only | `805225ea1759dece87349d4758f51f78c2f952fe` | resident-only mode + wrapper guard + abi status + callsites + tests |
| HANDOFF | _(this commit; parent = code-only)_ | this document |

- **code-only HEAD:** `805225ea1759dece87349d4758f51f78c2f952fe`
- **code-only parent:** `17d88f09aa7ef7f10813616d1f908e89f337aa42`
- branch `phase-f-device-tensor`; ancestry strictly linear parent → code-only → HANDOFF.

## code-only diffstat (7 files, +333 / −3)

```
 helion/_compiler/qualcomm/device/abi.py            |   3 +
 helion/_compiler/qualcomm/device/helion_hexagon_abi.h |   1 +
 helion/_compiler/qualcomm/device/hexagon_cross.py  |  25 +-
 helion/_compiler/qualcomm/device/skel_wrapper.c    |  28 +++
 test/test_qualcomm_hexagon_f_a2_2_resident_entry.py |   3 +-
 test/test_qualcomm_hexagon_f_a2_3_descriptor_semantics.py |   3 +-
 test/test_qualcomm_hexagon_f_a2_5_resident_only.py | 273 +++++++++++++++++++++
 7 files changed, 333 insertions(+), 3 deletions(-)
```

## Per-file SHA256 (working-tree content at code-only HEAD)

```
210d4b486533b0b369061d115ade6d706e45bb68ad5204a6160b80da3578f310  abi.py
bef76d5f4c394fcdc2073b8e78ff0b1183b10a553d2d5ca7d8c13780b78c4e0f  helion_hexagon_abi.h
fcb2ce5aac0c14df7b08ab5ed3dec3947aa9d8d04d7156717c325255e804c13a  hexagon_cross.py
8374ddd21cf2d9c0c30f40f4fc30d216c10fec096914b66c6c02a963d14145a4  skel_wrapper.c
0a6d72b5ee07247423336202a83ca6c536c0c9ccda671a42f56c284218dff68b  test_qualcomm_hexagon_f_a2_2_resident_entry.py
449db5464b053e2b0d77747e71fad08418b1815f4901e2cf49e185ba41100dd9  test_qualcomm_hexagon_f_a2_3_descriptor_semantics.py
023a6d736701641b9cdaee7aa5c9cc3282fd8551c01cdff3006287fd8515dfeb  test_qualcomm_hexagon_f_a2_5_resident_only.py
```
## The defect (root cause)

`skel_wrapper.c` declared `extern int helion_kernel_entry(...)` and called it
unconditionally in `helion_hexagon_run`. The F-A2.2/F-A2.3 resident skels
cross-build with `omit_adapter_c=True` — **nothing defines** that symbol — so it
stayed UNDEFINED in the DSP ELF dynsym. FastRPC's DSO-open resolves dynamic
symbols at load; an unresolved `helion_kernel_entry` fails the open and the
module never loads. This is a link-closure defect, not a numeric or ABI one:
the resident path (`helion_hexagon_run_resident`) never touches that symbol, but
its mere undefined presence in the same object blocks the whole DSO.

## The fix (explicit mode — never inferred)

An EXPLICIT `resident_only` build mode. Per work-order point 1 it is a **stated
argument**, never guessed from empty adapter content:

- `hexagon_cross.py`: `cross_compile_skel(..., resident_only=False)` and
  `build_fingerprint(..., resident_only=False)`. When set, `-DHELION_RESIDENT_ONLY=1`
  is threaded into **every** compile step (per-object C++ and the final link).
  The fingerprint records `resident_only: True` **only when set** — absent for
  legacy builds, so existing build ids never move; a resident-only object can
  never collide with a legacy build id.
- `skel_wrapper.c`:
  - the `extern helion_kernel_entry(...)` declaration is inside
    `#ifndef HELION_RESIDENT_ONLY … #endif` — not declared in resident-only mode,
    so no undefined dynsym/PLT entry is produced;
  - `helion_hexagon_run` runs the ABI-version handshake **first in both modes**,
    then under `#ifdef HELION_RESIDENT_ONLY` returns `HEX_ERR_LEGACY_UNSUPPORTED`
    (a defined "this path is unsupported here" status — never success, never a
    read of the operands) and does **not** call `helion_kernel_entry`; the
    `#else` branch keeps the original NULL/short-buffer checks + real delegation;
  - `helion_hexagon_run_resident` is **not** inside any resident-only guard — the
    resident FD+offset entry is the supported path in both modes.
- `abi.py`: `HEX_ERR_LEGACY_UNSUPPORTED = 1006` (abi_error band, ≥1000), with its
  `ERROR_NAMES` message and header-render entry. `helion_hexagon_abi.h`
  regenerated from `render_c_header()` (a drift test pins the file == renderer).

The IDL-required legacy `helion_hexagon_run` export **remains present** in both
modes (the qaic/skel signature is frozen); only its body differs.

## Callsites updated (only the genuine resident-only builds)

The two builds that link no adapter now pass `resident_only=True`:

- `test_qualcomm_hexagon_f_a2_2_resident_entry.py` `_build()`
- `test_qualcomm_hexagon_f_a2_3_descriptor_semantics.py` `_build()`

All JIT/adapter callsites (`device_jit.py`, `device_runner.py`) pass a real
adapter that **defines** `helion_kernel_entry`, so they were correctly left
untouched — their legacy path is unchanged and still covered.

## Test coverage (`test_qualcomm_hexagon_f_a2_5_resident_only.py`, 14 tests)

| class | gate | what it pins |
|-------|------|--------------|
| `TestResidentOnlyModeIsExplicit` | board-free | `resident_only` is a real signature param; fingerprint records it **only when set** (absent legacy / `is True` resident); `HEX_ERR_LEGACY_UNSUPPORTED` in abi band + `ERROR_NAMES` |
| `TestWrapperSourceGuard` | board-free (structural) | extern is inside `#ifndef HELION_RESIDENT_ONLY`; resident-only branch returns the status and does **not** call `helion_kernel_entry(`; `run_resident` is not inside a resident-only guard |
| `TestLegacyEntryFailsLoudInResidentOnly` | board-free (native cc + ctypes) | **exception-path (point 7):** resident-only `helion_hexagon_run` returns `HEX_ERR_LEGACY_UNSUPPORTED`, never success; legacy build returns `HEX_OK` (delegates to stub); ABI skew still returns `HEX_ERR_ABI_VERSION` **ahead** of the mode branch |
| `TestResidentOnlyElfClosure` | SDK-gated cross-build | resident-only DSP ELF has **no undefined** `helion_kernel_entry`; resident symbols closed; disassembly has no `helion_kernel_entry`; fingerprint marks `resident_only` |
| `TestLegacyAdapterBuildStillCovered` | SDK-gated cross-build | normal adapter build **defines** its own `helion_kernel_entry` (in `nm`, not in undefined set); fingerprint has **no** `resident_only` key |

The native probe compiles the **real** `skel_wrapper.c` `helion_hexagon_run`
slice with host `cc` (HAP/remote headers shimmed, a stub kernel entry), so the
resident-only status arithmetic is proven the same source the DSP compiles.

## Cross-build evidence (SDK: DSP6 ELF closure)

Resident-only skel cross-built via `hexagon_cross.cross_compile_skel(..., resident_only=True)`:

- `readelf -h` machine: **QUALCOMM DSP6** (real cross-compile, not a host fallback).
- **resident-only DSP6 skel ELF sha256:** `2434fe2270c1c248bda374b75aeb80c92a9fa6c0d5bb717bcada175f0b6acf7e`
- **`nm -D` undefined set:** `{HAP_mmap_get, HAP_mmap_put, __hexagon_moddi3,
  __hexagon_udivdi3, __hexagon_umoddi3, memset, __register_frame_info_bases}` —
  `helion_kernel_entry` is **NOT** among them (the defect is closed). The
  remaining undefineds are FastRPC/libgcc runtime symbols the loader resolves.
- **resident closure symbols present** (`nm`/`nm -D`):
  `helion_hexagon_run_resident`, `f_a1_k1_add_scalar`, `f_a1_k2_mul_scalar`,
  `helion_resident_resolve`, `helion_resident_pack_evidence`.
- **`objdump -d`:** no `helion_kernel_entry` reference anywhere in the object.
- fingerprint `resident_only == True`.

The normal adapter build (mode unset) **defines** `helion_kernel_entry` in `nm`,
keeps it out of the undefined set, and carries **no** `resident_only` key — the
legacy path stays covered.

## Verification gates (run on committed code-only HEAD `805225ea`)

- **F-A2.5 file:** **14 passed** (SDK-gated classes run when `HEXAGON_SDK_ROOT` set).
- **Combined regression: 237 passed, 0 failed** across
  `test_qualcomm_hexagon_f_a2_5_resident_only.py`,
  `test_qualcomm_device_tensor.py`, `test_qualcomm_hexagon_f_a2.py`,
  `test_qualcomm_hexagon_f_a2_1_faultloud.py`,
  `test_qualcomm_hexagon_f_a2_2_resident_entry.py`,
  `test_qualcomm_hexagon_f_a2_3_descriptor_semantics.py`,
  `test_qualcomm_hexagon_torch.py`, `test_qualcomm_q8_partial.py`,
  `test_qualcomm_resident_session.py`, `test_qualcomm_t1_transport.py`,
  `test_qualcomm_device_runner.py`, `test_qualcomm_hexagon_device.py`.
- **`nm` / `nm -D` / `objdump -d` / `readelf -h`:** ran on the resident-only and
  legacy DSP ELFs; closure results above.
- **`compileall`** on the changed `.py` files: **OK**.
- **`git diff --check`:** **clean**.
- **`./lint.sh` (ruff/pyrefly):** NOT executed — no ruff/pyrefly module in the
  local `main` env and dependency installation is prohibited. Known gap;
  `compileall` + `git diff --check` stand in locally. Lint enforced at push/CI.

## Hand-off to Worker-B

This document + the code-only commit `805225ea…` are the sole trigger. The DSP
**skel ELF changes** with this fix (resident-only objects now compile with
`-DHELION_RESIDENT_ONLY=1` and drop the undefined `helion_kernel_entry`), so B
independently rebuilds the resident skel, confirms the DSP6 ELF resolves on a
FastRPC DSO-open (the preflight open no longer fails on an undefined
`helion_kernel_entry`), and re-pins the skel ELF sha against `2434fe22…`. The
runner is unchanged from F-A2.4. A stays off the board and does not push; the
working tree is clean after the HANDOFF commit.
