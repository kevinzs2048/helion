# M5 merge preparation (`qualcomm-int-kernels`)

Prepared for review. **Nothing here has been merged, and the original worktree
has not been touched.** Target: QCS8550, Hexagon v73 DSP/HVX.

## Commit sequence, `cad4f364..HEAD`

| commit | responsibility |
|---|---|
| `2fc3ee60` | M5-A: freeze the packed-weight format; two layouts stop sharing a name |
| `1278a19e` | M5-B: `Q8_PARTIAL_U8_V1`, the int8 vrmpy integer out-gate |
| `ccd921a6` | M5-Ba: buffer guardrails; the two blob validators that disagreed |
| `dcf1a5ac` | M5-C: `Q4_PARTIAL_U8_V1`, the int4 nibble partial |
| `4c6ccc2b` | M5-Ca: the guardrails applied to the Q4 path |
| `96727009` | M5-D1: scalar float epilogue + the numerics-status gate |
| `1671fe1f` | M5-D2.0: convict the qf32 primitives before writing an envelope |
| `851b9e2e` | M5-D2.1/D2.2: `V73_QF32_EPILOGUE` + the qf32 HVX epilogue |
| `40acdc9d` | M5-E: fused Q8/Q4 matmul — one RPC, no partial round trip |
| `f266eb0e` | M5-F0/F5: routing contract + large-N codegen guards |
| `4da0d1fc` | M5-F1.1/F1.2: the explicit quantized API, handle and two caches |
| `5910dfb5` | M5-F1.3/F2: end-to-end through the public API, on silicon |
| `ba9a3a9f` | M5-F3/F4: full shape matrix + the performance gate |
| (this one) | M5-G: cache/session matrix, wall-clock baseline, docs |

Each is an evidence commit with its own board results in the message. **Do not
squash them** — the failures they record (and how each was caught) are the part
that is hard to reconstruct.

## File changes against the base

47 files, +10385 / −17. Production code is confined to
`helion/_compiler/qualcomm/`; everything else is `test/`.

New production modules: `pack_format.py`, `q8_partial.py`, `q4_partial.py`,
`f32_epilogue.py`, `qf32_envelope.py`, `fused.py`, `routing.py`,
`quantized_api.py`, `device_runner.py`, `numerics_status.py`, plus generated C
headers under `device/`.

Modified existing files: `device/runner.cpp` (additive JSON status fields and
buffer guards), `device/hexagon_runner.py`, `device/hexagon_cross.py`,
`device/NUMERICS.md`, `device/README.md`, `pack_format.py`, `tolerance.py`
(a **new** `V73_QF32_EPILOGUE` entry; the existing scalar entry is untouched).

## Repository hygiene

* **Binaries tracked**: exactly two, both deliberate M5-A test fixtures —
  `test/qualcomm_pack_fixtures/q8_k256_n64.blob` (17,024 B) and
  `q8_k512_n128.blob` (67,712 B). They exist so CI can check the packed layout
  without the prototype repo on disk.
* **Files over 50 KB**: one, the 67,712 B fixture above.
* **No** `.so`, `.elf`, model or checkpoint files; no board artifacts, no
  captured device dumps, no JSON run reports.

## Overlap with the original worktree

* This branch changes `matmul_region_codegen.py` by **0 lines**.
* The original worktree's uncommitted diff touches **only** that file,
  +37 / −24, entirely inside `emit_microkernel_matmul_region_c` (≈ lines
  123–176).
* **Predicted merge conflicts: none.**

## Recommended order

1. **Kevin** saves or commits the N-loop asset in `/home/kevin/helion`
   separately, on its own branch. It is uncommitted work that predates this
   branch and is not ours to move.
2. Then merge `qualcomm-int-kernels`.
3. Do not squash the evidence commits. Do not merge into `main` as part of this
   step.

Not done here, deliberately: the original worktree was not touched, the branches
were not merged, and nothing was pushed.

## Backlog (explicitly out of M5)

* graph-level scale matching, so a dequant pattern can reach the fused kernels
  from a plain `mm`;
* vectorising the subnormal fallback check (a mask instead of the per-lane loop);
* on-device caching of the packed blob — the wall-clock baseline in
  `QUANTIZED_API.md` shows 97 % of per-call transport is a blob that never
  changes.

---

# M6 merge preparation (`qualcomm-perf-transport`)

Branched from `93d8e792`, the tip of the M5 branch above. **Merge M5 first** —
these commits assume the packed format, the fused kernels and the explicit API
are already in.

| commit | responsibility |
|---|---|
| `f203690b` | M6-T1: activation, scale and output move onto the resident pipe; protocol **v2** |
| `115d1e29` | M6: erratum — M5-G blamed the blob; the cost was per adb invocation |
| `22d495e4` | M6-T2: the packed weight becomes resident; protocol **v3** |
| (this one) | M6: docs carry the finished numbers, not T1's |

Nothing in M5 is amended. The erratum is a separate commit precisely so the
mistake stays findable rather than being edited out of `93d8e792`.

## What changed for a caller

Nothing in the API. `prepare_hexagon_weight` and `hexagon_quantized_matmul` have
the same signatures and the same numerics — every judge in M5 still holds, and is
re-run on-board in `test/qualcomm_t2_board.py`. What changed is that a warm call
went from five adb processes and 1,081,472 weight bytes to **none of either**,
and from 173.0 ms to 8.5 ms at M8/K2048/N512.

Two new evidence fields, deliberately not one:

* `host_packed_cache_hit` — this process has seen the handle
* `device_weight_resident_hit` — this session still holds its bytes

They disagree after a runner death, which is the case worth being able to see.

## Ordering constraint

The runner binary and the host must move together: the control protocol is
version-matched exactly, with no negotiated downgrade. A stale deployed runner is
refused at the handshake rather than half-working, and `runner_manifest.json` now
also fingerprints the blob validator source, so a validator edit invalidates the
runner binary like any other source change.
