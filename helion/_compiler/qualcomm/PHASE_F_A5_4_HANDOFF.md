# Phase F-A5.4 HANDOFF — 23-role fixed-pool two-arm attention/KV soak driver

**Track:** Worker-A (compiler emitter / runtime). Board-free, code-only path.
NO board, NO push, NO B-file edits. Linear append on `phase-f-device-tensor`.
**FROZEN after this HANDOFF — B starts F-B6.6 only once all three baton
segments below have landed.**

**Authority:** the FROZEN F-B6.5 lifecycle/board-driver/perf contract
`7a626bb5` (`FB6_5_LIFECYCLE_CONTRACT.json`,
contract_sha256 `5a14e5db3b21e065c2198f1dcb6dadca7b301b157f298413af43909ea5f5428f`),
single-sourced from the F-B6.1 numeric anchor
`72a8edb78dd0023310fbc1b64e7c62b6648a1229`. The Tech-Lead ruled the F-B6.5
**23-role manifest is the sole authority**; my earlier F-A5.4a 26-role design
had two defects (omitted `residual_input`; mis-counted the 4 weight/bias blobs
as pool roles). This segment implements the corrected 23-role contract.

## Three committed baton segments (strict order)

1. **F-A5.4a.1 correction (docs-only)** —
   `207e89a938efd564d45e8161cbeb9bc0200e07fe`
   `helion/_compiler/qualcomm/PHASE_F_A5_4A_1_POOL_DESIGN_CORRECTION.md`:
   authoritative 23-role restatement (2 session-persistent KV slabs + 11
   resident_io + 10 baseline_scratch), n_acquire==n_recycle==450,
   physical-alloc upper bound == 23.
2. **F-A5.4 code (code-only)** —
   `815626b56aab6061ce745a0bb50cf28a995dec31`
   - **M** `helion/_compiler/qualcomm/device/resident_attention_driver.py`:
     23-role `POOL_ROLES_ATTN_TWO_ARM`, `reserve_attn_two_arm_pool`,
     `_attn_two_arm_schedule`, `_acquire_pooled_inputs`,
     `_run_attn_resident_arm`, `_run_attn_baseline_arm`,
     `run_attention_two_arm_soak`.
   - **M** `helion/_compiler/qualcomm/device/hexagon_torch.py`: 3 frozen
     F-B6.5 role-name constants (`cattn_act_envelope`,
     `ctx_requant_envelope`, `attn_pre_res`); no handler behavior change.
3. **F-A5.4 tests + this HANDOFF** — THIS commit (see bottom for its SHA):
   - **A** `test/test_qualcomm_hexagon_f_a5_4_two_arm_soak.py` (new): 15
     board-free tests over the F-A5.3 faithful off-board ten-mode runner.
   - **A** `helion/_compiler/qualcomm/PHASE_F_A5_4_HANDOFF.md` (this file).

## What shipped

The ten-invoke GPT-2 layer-0 M=1 attention/KV thin-slice now runs as the REAL
two-arm perf schedule over ONE sealed 23-role host-side pool, board-free. Both
arms drive the SAME `__torch_dispatch__` chain as F-A5.3; the difference is
transfer topology only (resident keeps intermediates as descriptors; baseline
bounces each boundary D2H→pooled scratch→H2D). Numeric recipe unchanged.

## 23-role manifest (frozen F-B6.5)

- **2 session-persistent KV slabs:** `k_slab`, `v_slab` — fp32[16,12,64]
  (49152 B each), TWO independent storages, mutated in place @byte 18432 by
  mode 521, never D2H, acquired ONCE and held checked-out the whole session,
  released only at close.
- **11 resident_io:** `cattn_act_envelope` (776 H2D input), `residual_input`
  (3072 H2D input), `cattn_pre_bias`, `qkv`, `scores`, `probs`, `ctx`,
  `ctx_requant_envelope`, `cproj_pre_bias`, `attn_pre_res`, `attn_out` (3072
  D2H output — the sole final D2H).
- **10 baseline_scratch (`baseline_scratch__*`):** cattn_pre_bias, qkv,
  kv_k_read, kv_v_read, scores, probs, ctx, ctx_act_u8, cproj_pre_bias,
  attn_pre_res — the ten baseline-arm bounce buffers.

## Acceptance evidence (fresh 28-arm soak, board-free)

- schedule: 28 arms = 4 warmup + 24 measured, AB/BA counterbalanced,
  14 resident / 14 baseline.
- **resident arm ledger:** H2D `[776, 3072]`, D2H `[3072]`,
  host_intermediate_bytes 0, kv_d2h_count 0, invoke_count 10, invoke_order
  `[520,514,521,522,523,524,526,525,514,519]` (== frozen; 518 absent).
- **baseline arm ledger:** 12 H2D
  `[776,3072,9216,9216,21504,21504,336,336,3072,776,3072,3072]`, 11 D2H
  `[9216,9216,21504,21504,336,336,3072,776,3072,3072,3072]`,
  roundtrip_boundaries `[9216,9216,21504,21504,336,336,3072,776,3072,3072]`,
  kv_d2h_count 0 (the two KV reads bounce the 21504 B slab VIEWS, never the
  49152 B slabs).
- **window (post-seal, all 28 arms):** buffer_alloc 0, release 0, mmap 0,
  munmap 0, pool_miss 0.
- **pool_stats:** n_acquire 450, n_recycle 450, n_miss 0, n_checked_out 0
  (450 = 2 KV once + 11 resident_io × 28 + 10 scratch × 14). Fully recycled
  including the 2 KV slabs.
- **golden:** all_bitexact True; distinct_out_shas ==
  `{e2de63181fe2bd4ec94e7d03f51167c040912d32a703d8f54e27125c73064f6e}`
  == frozen F-B6 golden.
- live_after_close 0; pool_enabled True.
- fail-loud: post-seal acquire of an unreserved role raises `ResidentPoolError`
  with zero buffer_alloc.

## Discrepancy for B's F-B6.6 adjudication (raw-first)

**MEASURED high_water = 7**, versus the F-A5.4a.1 correction doc §3
linear-chain ESTIMATE of 5. Cause: the baseline arm's `qkv` fans out
(K2→K3+K4) and `v_read` is bounced before its K6 consumption, pushing the
baseline free-list peak to 5; plus the 2 pinned KV slabs (high_water is the
GLOBAL concurrent-checkout counter and counts pinned slabs) → 5 + 2 = 7. I did
NOT alter any frozen ledger or the numeric recipe to fit the estimate. The soak
test asserts n_acquire==n_recycle==450, n_miss==0, n_checked_out==0 but does
**NOT** pin high_water; the measured 7 and this discrepancy are recorded in the
test docstring and reported here for B's F-B6.6 adjudication against the frozen
contract.

## Regression (board-free gate)

- command: `~/miniconda3/envs/main/bin/python -m pytest test/ -k qualcomm -q -p no:cacheprovider`
- terminal: **EXIT_CODE=1**, **19 failed, 1832 passed, 10 skipped**,
  2832 deselected, in 814.59s (0:13:34).
- **Regression delta = 0 vs parent.** The 19 failures are exactly the
  pre-existing baseline (Q4/Q8/phase-D build-identity + manifest + t1_transport
  tests requiring the DSP6 cross toolchain). **Zero F-A5 tests among the
  failures.** The 15 new F-A5.4 soak tests are collected by `pytest test/` and
  all pass (inside the 1832).

## Status / next

- All three baton segments committed on `phase-f-device-tensor`. NOT pushed.
- **FROZEN.** Await B's F-B6.6 lifecycle adjudication. B outputs only
  `LIFECYCLE_SEGMENT_PASS` or the first clear diff; no board/perf adjudication
  now. Phase F NOT concluded.
