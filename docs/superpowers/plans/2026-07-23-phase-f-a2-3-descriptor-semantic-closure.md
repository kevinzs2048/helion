# Phase F-A2.3: Descriptor semantic closure — Implementation Plan

> **For agentic workers:** implement task-by-task, TDD, one local commit per task on `phase-f-device-tensor`. No amend/rebase of frozen F-A0..F-A2.2. Steps use checkbox (`- [ ]`) syntax.

**Goal:** Carry the real `dtype_code / rank / shape[4] / strides[4]` from `DeviceTensorDesc` through the bridge → ARM runner → packed FastRPC descriptor → DSP unchanged (no fixed zeros, no DSP guessing), and have the **DSP** validate the layout before the kernel runs. F-A2.2 zero-filled those fields and validated only byte fields; that is not board-eligible because a complete-descriptor contract requires the real values reaching AND being checked on the far side.

**Architecture:** The 112-byte operand descriptor layout is UNCHANGED (`RESIDENT_ENTRY_ABI_VERSION` stays 2 — same offsets, previously-reserved fields now populated). The runner maps the wire `dtype` string to its stable code and writes real `dtype_code@40, rank@44, shape[4]@48, strides[4]@80`. A new pure-C `helion_resident_validate_layout(...)` (same file the resolver lives in, compiled on host `cc` for board-free ctypes tests AND on the DSP) checks, for the PoC scope (fp32, rank≤4, contiguous): dtype supported; rank in `[1,4]`; every dim ≥ 0; `logical_bytes == numel × itemsize`; strides == row-major contiguous strides for shape; `byte_offset` and `logical_bytes` aligned to itemsize. Any violation is an ABI-band rc (1000–1999) → host raises `DeviceTensorABIError`, the kernel never ran, the session survives (no retransmit, no CPU path, no legacy-pointer downgrade). K1/K2 consume the parsed element count from the descriptor, not `in0_bytes/sizeof(float)`.

**Tech Stack:** Hexagon SDK 6.5.0.0 (`hexagon-clang++` 19.0.07, DSP6/v73), Android NDK r27c (AArch64 runner), FastRPC, `HAP_mem.h`, Python 3.11 host + PyTest (`/home/kevin/miniconda3/envs/main/bin/pytest`).

**Terminology note (engineering-neutral):** boundary/exception-path cases, range/capacity validation, integrity marker values, counter-example inputs. No security-attack framing.

---

## Environment facts (verified before planning)

- Wire is already complete: `DeviceTensorDesc.to_wire()` emits `dtype`(str)/`rank`/`shape`/`strides`. The gap is entirely runner.cpp (parses/packs 5 fields, zero-fills the rest) + no DSP layout validation.
- `shape`/`strides` are element-unit, row-major (`_contiguous_strides`); `logical_bytes == numel × dtype_nbytes(dtype)`; host `HexagonTensor` already refuses non-contiguous / negative-dim layouts (`DeviceTensorABIError`).
- `helion_resident.c` is compiled into the skel today (`hexagon_cross.py` sources). The runner does NOT link it (its `resolve_operand`/`pack_operand_desc` are local); F-A2.3 links `helion_resident.c` into the runner so pack/validate are single-source.
- Descriptor offsets (abi.py): fd@0, mapping_generation@8, storage_bytes@16, byte_offset@24, logical_bytes@32, dtype_code@40 (i32), rank@44 (i32), shape[4]@48 (i64×4), strides[4]@80 (i64×4); total 112.
- Base commit for F-A2.3 series: current tip `5d4b9a91`.

## File structure

- `abi.py` — add resident dtype→itemsize helper mirror + new resident abi-error codes (BAD_DTYPE/BAD_RANK/BAD_SHAPE/MISALIGNED; reuse BAD_STRIDES); extend header renderer.
- `helion_resident.h` / `helion_resident.c` — add `helion_resident_pack_desc(...)` and `helion_resident_validate_layout(...)` (pure C, host + DSP).
- `helion_resident_kernels.c` — `helion_resident_kernel_entry` takes explicit element count from the descriptor.
- `skel_wrapper.c` — read dtype_code/rank/shape/strides from the descriptor, call `helion_resident_validate_layout` before the kernel, pass parsed element count.
- `runner.cpp` — extend `OperandDesc` (dtype_code/rank/shape[4]/strides[4]); `parse_operand` reads them from wire JSON (dtype string→code, rank, shape[], strides[]); `pack_operand_desc` writes real values via `helion_resident_pack_desc`.
- `hexagon_runner.py` — link `helion_resident.c` into the runner build + fingerprint.
- `test/test_qualcomm_hexagon_f_a2_3_descriptor_semantics.py` — NEW board-free suite.
- `helion/_compiler/qualcomm/PHASE_F_A2_3_HANDOFF.md` — NEW handoff.

---

## Tasks

- Task 1 — abi.py: resident dtype itemsize + new error codes + header renderer; assert header regen matches.
- Task 2 — helion_resident.{h,c}: `pack_desc` + `validate_layout` (pure C); native ctypes tests (positive fp32 rank1/2/4, nonzero-offset view, and boundary/exception-path counter-examples: bad dtype, bad rank, shape-product mismatch, negative dim, non-contiguous strides, misaligned offset/bytes).
- Task 3 — kernels + skel_wrapper: kernel entry consumes descriptor element count; wrapper validates layout before the kernel; DSP cross-build + `nm`/objdump symbols + call-graph references `helion_resident_validate_layout`.
- Task 4 — runner.cpp: extend `OperandDesc` + `parse_operand` (dtype str→code, rank, shape[], strides[]) + `pack_operand_desc` via `helion_resident_pack_desc`; source guard: real values, no zero-fill, legacy `helion_hexagon_run(` still absent in resident block.
- Task 5 — hexagon_runner.py: link `helion_resident.c`; AArch64 cross-build + `nm` symbol; runner fingerprint includes resident_c.
- Task 6 — full regression: 74 existing + new F-A2.3; confirm resident-block legacy-call count 0; SDK/NDK cross-builds green.
- Task 7 — HANDOFF: F-A2.2 final tip + F-A2.3 full 40-hex SHAs + parent; diffstat + per-file sha256; DSP/runner build ids; nm/objdump symbols + ABI version; a descriptor example proving nonzero shape/strides entered the DSP. Update memory file.
