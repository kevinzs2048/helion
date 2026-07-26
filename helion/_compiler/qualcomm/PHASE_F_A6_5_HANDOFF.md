# Phase F-A6.5 HANDOFF — single-session two-token full-block decode loop (GREEN)

**Author:** Worker-A · **Role:** compiler emitter / runtime track
**Code-only anchor:** (see final report) · **This docs-only HANDOFF:** (see final report)
**Parent of code-only:** `c0ff03c2abe8fd8da2c207f88ba4df52bde65990`
(F-A6.5a two-token loop READ-ONLY design, docs-only)
**Binds:** Worker-B F-B7.6 FINAL FREEZE `a1e8bec9900bbd4c427fab7deb95f65bbda2559f`
· contract_sha256 `c82334277b4ac120b320a64dabf058e3374dfd047654f0e11a0188e2b21e41b6`
**Status:** board-free GREEN. NO board, NO perf, NO PROMOTE. Phase F not concluded.

---

## 1. What this slice is

GREEN of the F-A6.5a design: run **two consecutive GPT-2 layer-0 full-block
decodes inside ONE resident session** — a 42-invoke handler chain (21×2) over a
**single persistent, growing KV cache** and a **single sealed 44-role host pool**,
board-free, layer-0 only. This is the token-loop analogue of the accepted F-A6.4
full-block two-arm soak: same 21-invoke block, same lifecycle machinery, now
iterated across two tokens with the KV slabs carried forward in place.

- **RUNNER/HANDLERS ARE POSITION-AGNOSTIC.** Advancing token0→token1 needs ONLY
  new driver args (`append_pos` 6→7, `logical_len` 7→8). No runner change, no
  handler change, no new native kernel. Mode 521 reads `append_pos` from M; modes
  522/524 read `logical_len` from N.
- `run_full_block_residency_chain` and `run_full_block_two_arm_soak` are
  **unchanged**; the frozen F-A6.4 `reserve_full_block_two_arm_pool` /
  `POOL_ROLES_FULL_BLOCK_TWO_ARM` are **NOT mutated**. All new code is appended to
  `resident_full_block_driver.py`.

## 2. New public surface (resident_full_block_driver.py)

- `reserve_full_block_two_token_pool(pool)` — calls the frozen F-A6.4
  `reserve_full_block_two_arm_pool(pool)` (44 buckets), then physically reserves
  the **two extra token1 buckets** `scores`/`probs` at fp32 (12,1,8). Token1's
  scores/probs shape is a DIFFERENT `(dtype, shape)` bucket key than token0's
  (12,1,7), so without these two extra buckets a sealed pool would MISS. Role
  **names** still collapse to 44 distinct (`len(set(pool_roles)) == 44`).
- `_run_full_block_token_arm(module, pool, fixture, x0_bytes, s_k_slab, s_v_slab,
  w, k_slab_dt, v_slab_dt, append_pos, logical_len)` — the parameterized per-token
  21-invoke chain (1 H2D at open, 1 D2H at close, per-token b74 order/transfer/
  lifecycle ledger). Does **not** re-acquire the KV slabs; they are threaded in.
- `run_full_block_two_token_loop(session, fixture, pool=None)` — orchestration
  (§6). Returns EXACTLY the 7 observation sub-dicts
  `trace, kv, pool, transfer, runtime, lifecycle, numeric` (+ `device`).
- `_two_token_boundary_oracle(fixture)` — board-free numeric oracle: builds numpy
  arrays from fixture bytes ONLY, calls `resident_full_block_ref._run_block_chain`
  for t0 (append_pos 6) and t1 (x0=x0_t1, past = t0's kv_k_read/kv_v_read,
  append_pos 7). No `transformers` import.

## 3. Frozen order and the 42-invoke trace

Per-token 21-invoke order (`BLOCK_INVOKE_ORDER`, 518 absent):

```
528,527, 520,514,521,522,523,524,526,525,514,519, 528,527,513,514,515,516,517,514,519
```

Loop trace = order × 2 (length 42); each 21-slice equals `BLOCK_INVOKE_ORDER`
byte-for-byte. `order_source == "handler_trace"`; `driver_prefilled_order ==
False` (the order falls out of `module.ledger.dispatch_trace`, not a driver
pre-fill).

## 4. The single growing KV cache — invariants

Two 49152B fp32 (16,12,64) slabs (`k_slab`, `v_slab`) acquired ONCE, checked out
for the whole session, mutated in place by mode 521 across BOTH tokens:

- **Same fd / allocation / generation across tokens** (k_slab fd 500 alloc blk0;
  v_slab fd 501 alloc blk1).
- `append_pos == [6, 7]`; the logical read VIEW grows `[21504, 24576]` bytes
  (`(append_pos+1) * 3072`); token1's new row is written at byte offset 21504
  (`_TOKEN1_NEW_ROW_BYTE_OFFSET`), 3072B wide.
- **`token1_prefix_unchanged == True`** — after token1's row-7 append, the first
  21504 bytes (rows 0..6, i.e. everything token0 wrote) are byte-identical to the
  slab state after token0.
- **`init_prefix_preserved == True`** — the ORIGINAL past rows 0..5 (18432B =
  `_APPEND_POS * _ROW_BYTES`) survive token0's row-6 append. NOTE: this is a
  DIFFERENT byte span than `token1_prefix_unchanged` (18432 vs 21504); conflating
  the two is a trap. The host reads these prefixes via the runner's in-place
  bytearray (`session._by_id[alloc]["mem"]`), NOT via a counted D2H.
- `inter_token_bulk_d2h == 0`, `kv_d2h == 0` — the slabs NEVER leave the device
  between tokens; `terminal_cursor == 8`; `scores_T == [7, 8]`.

## 5. Per-token transfer discipline

- Per token: **1 H2D** (x0, 3072B) at window open, **1 D2H** (block_out, 3072B)
  at close. `host_intermediate == 0`, `kv_d2h == 0`.
- Loop totals: `loop_h2d == 2`, `loop_d2h == 2`.
- b74 per-token transfer sub-ledger: `{timed_h2d 1, timed_h2d_nbytes 3072,
  final_d2h 1, final_d2h_nbytes 3072, host_intermediate 0, kv_d2h_count 0,
  cold_loaded_out_of_window [k_slab, v_slab, weights, bias, gamma, beta],
  host_roundtrip_boundaries []}`.

## 6. run_full_block_two_token_loop orchestration

reserve (frozen 44 + 2 token1 scores/probs buckets) + seal (only physical alloc)
→ cold-load weights/biases + 2 LN γ/β out of window → acquire the 2 KV slabs ONCE
+ H2D initial slab out of window → `persistent_high_water = stats()["high_water"]`
→ read `init_prefix` (18432B) → **token0 arm** (append_pos 6, logical_len 7) →
read `prefix_after_t0` (21504B) → **token1 arm** (append_pos 7, logical_len 8) →
read `prefix_after_t1` (21504B) → capture manifest / per_role BEFORE close →
recycle KV slabs + release weights → `if owns_pool: pool.close()` (OUT of window)
→ `_two_token_boundary_oracle(fixture)` → assemble 7 sub-dicts. Pool is a seam:
caller may pass one in (`owns_pool == False`) or the loop owns and closes it.

## 7. Raw ledgers (board-free, live run — byte-exact vs frozen F-B7.6 contract)

```
trace     : loop 42 modes = order×2; each 21-slice == BLOCK_INVOKE_ORDER
            order_source handler_trace · driver_prefilled_order False
kv        : k_slab fd 500 blk0 · v_slab fd 501 blk1 (same across both tokens)
            append_pos [6,7] · read_view [21504,24576] · new_row_offset 21504
            new_row_nbytes 3072 · token1_prefix_unchanged True · prefix_nbytes 21504
            inter_token_bulk_d2h 0 · terminal_cursor 8 · scores_T [7,8]
            init_prefix_preserved True (past 18432B rows 0..5)
pool      : role_names 44 · distinct_pools 1 · total_roles 44
            n_acquire 44 · n_recycle 44 · n_miss 0
            checked_out_after_close 0 · live_after_close 0 · baseline_scratch_used False
transfer  : loop_h2d 2 · loop_d2h 2
            per-token h2d 1 · d2h 1 · h2d_nbytes 3072 · d2h_nbytes 3072
            host_intermediate 0 · kv_d2h 0
lifecycle : high_water 5 · persistent_high_water 2
numeric   : token0 block_out 14dd915f… · attn_out e2de6318…
            token1 block_out 6f0ea2b6… · attn_out 1f358dea…
            x0_t0 428e5a20… · x0_t1 44b55a6e…
            oracle_token0_block_out 14dd915f… · oracle_token1_block_out 6f0ea2b6…
```

## 8. Numeric anchors (full)

| Anchor | sha256 |
|---|---|
| token0 block_out | `14dd915f826b8281d7031dc9f8afcac0a614a018fd74c58654a4f48a9e13affe` |
| token0 attn_out  | `e2de63181fe2bd4ec94e7d03f51167c040912d32a703d8f54e27125c73064f6e` |
| token1 block_out | `6f0ea2b6f7d6954e567c450691057431ac57a098f3bd334072d70231ff8b0807` |
| token1 attn_out  | `1f358dead0c48a031bd9826b1a6c317af97dd67cf1066d2cb1628e27cb61741b` |
| x0_t0 (block input, pos 6) | `428e5a205c715c08ccf8579d2b43ee471c9e45325304b6e78b98387c2bb21039` |
| x0_t1 (block input, pos 7) | `44b55a6e09de6dc5228571db8c79a9e650f619140d1064035f04687b4345d1cd` |
| k_slab_init | `da47c6675dd3bd1c225732eaf2f3dbb87bd459ef7a13057899199ececcd64c5f` |
| v_slab_init | `8fd367b36710785f11cc6df8ad9817ae0b5dc49d130591d2e4633ef941ee9047` |

t0 reproduces the frozen single-token anchors (block_out 14dd915f, attn_out
e2de6318). t1 is the INDEPENDENT position-7 decode — x0_t1 (44b55a6e) is NOT
`block_out_t0`; it is a distinct fixture byte-blob. Greedy 8th-token id = 198;
scores t0 [12,1,7], t1 [12,1,8]; terminal_cursor 8.

## 9. Verification — honest disclosure

- Directed suite `test/test_qualcomm_hexagon_f_a6_5_two_token_loop.py`: **28/28**
  (8 contract + 20 boundary/exception) — measured GREEN this session.
- Adjacent regression F-A6.3 driver + F-A6.4 two-arm soak: **41/41** — measured
  GREEN this session.
- Wide 7-file f_a6 gate (abi / full-block-ref / LN-ref / native-LN / F-A6.3
  driver / F-A6.4 soak / this loop): **INCONCLUSIVE — the process was stopped by
  the execution environment; both output files were 0 bytes, so there is NO exit
  code, NO pass/fail count, and NO failing node-id.** No terminal result was
  obtained. This slice does NOT claim "wide gate passed" and does NOT claim
  "delta=0".
- The candidate/parent same-selection-set regression diff is left for Worker-B to
  close independently (F-B7.6 Task #91): B builds isolated candidate + parent
  worktrees from committed objects and runs the same selection set per-file. A's
  28/28 and 41/41 and the diff-stat are cross-reference only, NOT a substitute for
  B's execution result.
- The `git diff --stat c0ff03c2` figures below are FILE-SCOPE evidence only (which
  files this commit touches) — they are NOT a test differential.
- No change to `run_full_block_residency_chain`, `run_full_block_two_arm_soak`,
  the frozen 44-role reserve, any native kernel, or any dispatcher.

File-scope diff (vs parent `c0ff03c2`, code-only selection set):

```
resident_full_block_driver.py            +613
resident_full_block_ref.py               +156 / -12  (net +144)
test/qualcomm_f_a6_fixtures/generate.py  +15
test/qualcomm_f_a6_fixtures/manifest.json +19
test/test_qualcomm_hexagon_f_a6_3_driver.py +4
=> 795 insertions / 12 deletions (tracked) + new x0_t1.bin (3072B) + new loop test
```

## 10. Constraints honored

不上板 · 不测性能 / 不宣称性能 · 不 push · 不改 B 文件 · linear append (no
amend/rebase/merge) · 不进入后续阶段 / 不跨层. Board binding stays UNSET.
Awaits Worker-B F-B7.6 review — do NOT start acceptance until BOTH the code-only
and this docs-only baton have landed.
