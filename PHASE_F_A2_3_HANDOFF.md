# Phase F-A2.3 HANDOFF — descriptor semantic closure (Worker-A → Worker-B)

Board-free freeze of F-A2.3. This closes the three F-A2.3 items:

1. **Real descriptor semantics** — `dtype_code/rank/shape[4]/strides[4]` travel
   unchanged Python → ARM runner → FastRPC → DSP (no zero-fill); the DSP
   validates numel/itemsize/logical_bytes/contiguity/offset-alignment/storage
   range and rejects out-of-scope layouts in the ABI band. (commits 1/7–4/7)
2. **DSP-authored residency evidence** — the DSP fills a machine-readable record
   AFTER fd mapping + operand resolve; the runner only transcribes it; the host
   re-verifies it. (commit 7/7)
3. **E2 regression fix** — off-board/board provenance split via an authoritative
   `is_board` session property. (commit 6/7)

Phase F is **not** complete: no silicon bit-exact, no real residency, no
transport ledger yet. This is the board-free implementation + build freeze only.

## Commit chain (full 40-hex, linear; no amend/rebase of 1/7–6/7)

| step | SHA | responsibility |
|------|-----|----------------|
| 1/7 | `1e6b13365d988975a57d141082e39cc37bbfca14` | resident descriptor dtype itemsize + layout error codes + header |
| 2/7 | `1449a3d9ba7cd87b7996adc9cdf58a88daa70680` | pure-C `validate_layout` + `pack_desc` + native ctypes tests |
| 3/7 | `bb7aa1d472bab3970cc8886ce4bc02180ca4d589` | DSP validates layout before the kernel; kernel entry consumes descriptor element count |
| 4/7 | `c0dbd92e49b2f07722c8ce8e94be45406c57c104` | runner parses+packs real dtype/rank/shape/strides via single-source packer |
| 5/7 | `efbae674812ad2452512b403c83a7dee6f241e7f` | runner build links `helion_resident.c`; fingerprint tracks the packer source |
| 6/7 | `59d8848482ff896614a89c1789f10408b5602014` | executor-provenance split restores off-board suite (E2 fix) |
| 7/7 | `016532343b345134df0bbb0e5b936fea2b771d92` | DSP-authored residency evidence; runner transcribes, host re-verifies |

- **7/7 code-only HEAD:** `016532343b345134df0bbb0e5b936fea2b771d92`
- **7/7 parent:** `59d8848482ff896614a89c1789f10408b5602014`
- **HANDOFF commit:** `1b84797be6da3c5761c673e87e8f2ae230ca3419` (parent = 7/7 `016532343b345134df0bbb0e5b936fea2b771d92`)
- branch `phase-f-device-tensor`; ancestry is strictly linear 1/7→7/7→HANDOFF.

## 7/7 diffstat (13 files, +502 / −42)

```
 helion/_compiler/qualcomm/device/abi.py            | 108 +++++++++++++++++++++
 helion/_compiler/qualcomm/device/helion_hexagon.h  |   2 +-
 helion/_compiler/qualcomm/device/helion_hexagon.idl|   3 +-
 helion/_compiler/qualcomm/device/helion_hexagon_abi.h | 22 +++++
 helion/_compiler/qualcomm/device/helion_hexagon_skel.c| 29 ++++--
 helion/_compiler/qualcomm/device/helion_hexagon_stub.c| 31 +++---
 helion/_compiler/qualcomm/device/helion_resident.c | 35 +++++++
 helion/_compiler/qualcomm/device/helion_resident.h | 17 ++++
 helion/_compiler/qualcomm/device/hexagon_device_tensor.py | 69 ++++++++++++
 helion/_compiler/qualcomm/device/runner.cpp        | 83 ++++++++++++++--
 helion/_compiler/qualcomm/device/skel_wrapper.c    | 46 ++++++++-
 test/test_qualcomm_hexagon_f_a2.py                 | 35 ++++++-
 test/test_qualcomm_hexagon_f_a2_1_faultloud.py     | 64 +++++++++++-
 13 files changed, 502 insertions(+), 42 deletions(-)
```

## Per-file SHA256 (working-tree content at 7/7 HEAD)

```
b4604066ae0aae3dde84c6953f528a8be8f4011b626f9526695ff778148a060c  abi.py
682b540abc33244f6d49d8558e18df053f52e7e2e7a0462aaa6ee5b93e7aaa1f  helion_hexagon.h
2e57e06ba7827715ad46697efb5e6cb8b7ddf10a7ba8bcfd7d17b55d0ac1f65b  helion_hexagon.idl
5a1f7ced0ef11a90a7639bd0ce06d9a845903692ca75881c4fce2087ffb99939  helion_hexagon_abi.h
0fcd7882a8f2c41fc5d96116e1ca9e8319ad8cc822d6b0e7195f0512f1e0bbd1  helion_hexagon_skel.c
a2382e4ed333e90da936a73355b6d6e44a81ff2abb6ed5b7294334a262bc7be1  helion_hexagon_stub.c
b5490fc610979dc669068707da95949203f12d89c0be6e1b7ff92db55e77105b  helion_resident.c
76d8f7755f4191299d44e5ca62a40f5f9d05afb0cac433b8cbf3673f86dd4741  helion_resident.h
1a0de0b6fa5b46aacc12780020a510c0b3b7b24cb1f61a88dcf0b9d476d36b39  hexagon_device_tensor.py
09d0fc2509d1c9dcb70449d6676d7bd8e6d02416b6622b2e400d4b9d2753dc5b  runner.cpp
a16b66eb305487f201143d2d3bf55dd6a33637ccebd7fb772df7d5ebcc9b3dea  skel_wrapper.c
481a66fc93aaf038281eb1e1acc240dc2f1624f07217c15b369f534785443164  test_qualcomm_hexagon_f_a2.py
60b59dc05a1598118984fbd03e9e4ea346d3de46b259e6404a0d1bc52dd96fc5  test_qualcomm_hexagon_f_a2_1_faultloud.py
```

## ABI / protocol versions

- `RESIDENT_ENTRY_ABI_VERSION` = **2** (host requires ==2; skel rejects skew with `HEX_ERR_ABI_VERSION`).
- `RESIDENT_OPERAND_DESC_BYTES` = **112** (LE): fd@0, generation@8, storage_bytes@16, byte_offset@24, logical_bytes@32, dtype_code@40(i32), rank@44(i32), shape[4]@48, strides[4]@80.
- `RESIDENT_EVIDENCE_BYTES` = **112** (LE): magic@0(i32), abi_version@4(i32), rc@8(i32), mapping_status@12(i32), mode@16, n_operands@24(i32), reserved@28, in0@32, out@72; each 40-byte operand sub-record: fd@0, generation@8, byte_offset@16, span@24, dsp_addr@32.
- `RESIDENT_EVIDENCE_ABI_TAG` = **0x48524556** ('HREV' = 1213351254).

## Build IDs / toolchains

- DSP skel: **QUALCOMM DSP6 Processor** ELF; hexagon-clang **QuIC LLVM Hexagon Clang 19.0.07** (SDK 6.5.0.0). Reproducible skel .so sha256 (this build) `36c1335e4ce72352f230952ae843a0de339353df90d4e4f94aeaaf09fcf5feb6`.
- Runner: **ELF aarch64 LSB pie** (NDK r27c). runner sha256 (this build) `1d68765b766a2f5138c34bea1817c1a97eb1124773b8ad63af56c8b8a215b7dd`. No GNU build-id note emitted by the NDK link flags; the runner fingerprint uses the source+binary SHA256 set in `hexagon_runner.runner_fingerprint()` (`resident_c_sha256` / `resident_h_sha256` present).

## nm/objdump symbols + resident call graph

DSP skel (`nm` + `nm -D`) exports: `helion_resident_pack_evidence`,
`helion_resident_pack_desc`, `helion_resident_validate_layout`,
`helion_resident_resolve`, `helion_resident_kernel_entry`,
`helion_hexagon_run_resident`.

`helion_hexagon_run_resident` body (hexagon-llvm-objdump `-d`):

| symbol | refs in resident body |
|--------|-----------------------|
| `helion_resident_validate_layout` | 2 |
| `helion_resident_resolve` | 2 |
| `helion_resident_kernel_entry` | 1 |
| `helion_resident_pack_evidence` | 1 |
| `helion_kernel_entry` (legacy pointer entry) | **0** |

The resident path never calls the legacy pointer entrypoint.

## Evidence source chain (who authors what)

| field | DSP fills (skel_wrapper.c) | runner transcribes (runner.cpp) | host re-checks (hexagon_device_tensor.py) |
|-------|---------------------------|--------------------------------|-------------------------------------------|
| `magic` | `HELION_RESIDENT_ENTRY_ABI_VERSION` gate → `pack_evidence` stamps `HREV` | reads magic; `dsp_authored = magic==TAG`; derives `abi_path` | `_verify_board_evidence`: must == `RESIDENT_EVIDENCE_ABI_TAG` |
| `abi_version` | packed as `RESIDENT_ENTRY_ABI_VERSION` | copied | must == `RESIDENT_ENTRY_ABI_VERSION` |
| `rc` | actual resident-entry rc | copied | (band handling in `invoke_resident`) |
| `mapping_status` | `HEX_OK` only after **both** `HAP_mmap_get` succeed; else `HEX_ERR_RES_MAP_FAILED` | copied | must == `HEX_OK` |
| `mode`, `n_operands` | packed from entry args | copied | — |
| per-operand `fd/generation/byte_offset/span` | read from the descriptor the DSP actually addressed | copied into reply | used for K1.out↔K2.in pairing |
| per-operand `dsp_addr` | resolved base+offset (liveness) | copied | **excluded** from identity |

The runner authors **none** of these facts; a reply the DSP never produced
carries magic 0 and the host invalidates the session. A runner string constant
alone can no longer constitute a success proof.

**Example DSP evidence record** (native pack, in0/out on fd 500, gen 1, offset 0,
span 16 bytes):

```
{'magic': 1213351254, 'abi_version': 2, 'rc': 0, 'mapping_status': 0,
 'mode': 0, 'n_operands': 2,
 'in0': {'fd': 500, 'generation': 1, 'byte_offset': 0, 'span': 16, 'dsp_addr': 1073741824},
 'out': {'fd': 500, 'generation': 1, 'byte_offset': 0, 'span': 16, 'dsp_addr': 1073741824}}
```

## K1.out → K2.in mapping identity

`HexagonDeviceContext.resident_operand_identity(operand)` →
`(fd, generation, byte_offset, span)`. K1's output evidence sub-record and K2's
input evidence sub-record are paired on this 4-tuple; `dsp_addr` is deliberately
excluded (it is remapped per invoke — liveness, not identity). The board test
`test_k1_output_fd_is_k2_input_fd` confirms fd + byte_offset + generation match
across the two invokes with no transfer or release between them.

## E2 provenance isolation (off-board vs real executor)

`is_board` is an authoritative property of the **session object**, not inferred
from reply content:

- real `ResidentSession` sets `is_board=True` → the host requires
  `abi_path == "fd_offset_dsp_map"` **and** a valid DSP evidence record;
- off-board models default `is_board=False` → they use the model executor path
  (`in_process_model`) and may **never** claim the board marker.

A real executor therefore cannot lower its verification, and an off-board model
can never masquerade as board-sourced.

## Verification gates (run on committed 7/7 HEAD)

- **Full F-A2.3 suite: 109 passed, 0 failed** across
  `test_qualcomm_hexagon_f_a2_3_descriptor_semantics.py`,
  `test_qualcomm_device_tensor.py`, `test_qualcomm_hexagon_f_a2.py`,
  `test_qualcomm_hexagon_f_a2_1_faultloud.py`,
  `test_qualcomm_hexagon_f_a2_2_resident_entry.py`,
  `test_qualcomm_hexagon_torch.py`.
- Runner/device/resident-session: **49 passed** across
  `test_qualcomm_device_runner.py`, `test_qualcomm_hexagon_device.py`,
  `test_qualcomm_resident_session.py`.
- SDK/NDK build gate: DSP6 skel cross-build + aarch64 runner build **ran**
  (not skipped), symbols + call graph as above.
- `git diff --check`: **clean** (no whitespace/conflict markers).
- `python -m compileall` on the 4 changed `.py` files: **OK**.
- `./lint.sh` (ruff/pyrefly): **NOT executed** — the local `main` conda env has
  no `ruff`/`pyrefly` module and dependency installation is prohibited. Recorded
  as a known gap; `compileall` + `git diff --check` stand in for the local
  syntax/whitespace check. Lint is enforced at push/CI time (out of scope here).

## Test subtotals (the items the work order calls out)

- **F-A1 E2 regression: all 10 original items restored** (off-board suite green
  after the 6/7 provenance split).
- **Off-board model uses non-board provenance** — confirmed by the model
  executor path tests; models never carry the board marker.
- **Real executor still strictly verifies DSP return evidence** — the three
  fault-loud counter-examples (`test_board_marker_without_evidence_record_*`,
  `*_with_zero_magic_evidence_*`, `*_with_unmapped_status_*`) invalidate the
  session.
- **Resident path legacy-entrypoint call count = 0** (call-graph table above).

## Hand-off to Worker-B (F-B2b trigger)

This document + the 7/7 code commit are the sole trigger for F-B2b. B verifies
the two commit objects, re-runs the suite on the final HEAD (not the working
tree), independently cross-builds, and executes R1–R4 / C1–C4. A stays off the
board and does not push; the working tree is clean after the HANDOFF commit.

