# Phase F-A6.6 HANDOFF — two-layer cross-layer full-block resident chain

**Author:** Worker-A (compiler emitter/runtime track)
**Kind:** docs-only HANDOFF (binds the code-only commit that precedes it)
**Code commit bound:** `327f9253` `[qualcomm] Phase F-A6.6: two-layer cross-layer full-block resident chain (code-only)`
**Parent (A implementation base):** `c3291113` `[qualcomm] Phase F-A6.6a: two-layer cross-layer full-block READ-ONLY design (docs-only)`

## Bound Worker-B freeze

| item | value |
|------|-------|
| F-B7.7 CROSS_LAYER_FREEZE commit | `6e4bb88ebe0fdb477685442d498eef58e955359a` |
| F-B7.7.1 KV_PERSISTENCE corrected contract | `41632526253a9afe36e98d45aca8870790846798017a6ab41236475b2e24fe07` |

The contract fields are encoded as LOCAL constants in the RED test file
(`test/test_qualcomm_hexagon_f_a6_6_cross_layer.py`) — the A-side convention never
imports from the B worktree.

## What this segment delivers

A board-free single-token TWO-LAYER cross-layer full GPT-2 block decode runtime:
run the frozen 21-invoke full-block chain for layer-0, then thread layer-0's
device-resident `block_out` DIRECTLY into layer-1 as its `x0` (the SAME
fd/allocation/generation descriptor — no copy, no re-acquire, no host round-trip),
then run the frozen 21-invoke chain again for layer-1. **`n_layers=2` ONLY** (this
segment verifies exactly two layers; no 12-layer / no two-layer×two-token
extension — frozen after delivery).

Entrypoint: `run_full_block_cross_layer_chain(session, fixture, n_layers=2, pool=None)`
in `helion/_compiler/qualcomm/device/resident_full_block_driver.py`.

### Append-only guarantee (candidate/parent same-method diff)

The driver diff vs parent `c3291113` is a **single append-only hunk** — 685
insertions at line 1849 (EOF), **zero deletions**. The frozen `_run_full_block_
token_arm` and `run_full_block_two_token_loop` are byte-identical to parent.
Therefore the adjacent F-A6.3 / F-A6.4 / F-A6.5 code paths route through unchanged
code; their non-regression (below) is by construction, not coincidence.

## Frozen 42-invoke handler trace (21 × 2)

Per-layer slice (both layers IDENTICAL mode identity; only weights / LN gamma-beta
/ KV descriptors differ):

```
528 527 520 514 521 522 523 524 526 525 514 519  528 527 513 514 515 516 517 514 519
```

* `segment_dispatch_modes` length 42 == the 21-invoke order applied twice.
* mode 518 ABSENT in both layers.
* `per_layer_order_records`: both `order_source="handler_trace"`,
  `driver_prefilled_order=False` (order is handler-derived, not driver-prefilled).

## Cross-layer seam (measured, live)

| field | value |
|-------|-------|
| `alias.l0_block_out.fd` / `alias.l1_x0.fd` | 522 / 522 (equal) |
| `alias.l0_block_out.allocation_id` / `alias.l1_x0.allocation_id` | equal (storage integer object identity) |
| `alias.l0_block_out.generation` / `alias.l1_x0.generation` | 1 / 1 (equal) |
| `alias.byte_sha_equal` | True |
| `alias.l1_x0_sha` | `14dd915f...` (== L0 block_out SHA) |
| `l0_block_out_last_consumer` | `l1_residual_add(519)` (NOT a download) |
| `l1_x0_reacquired` | False |
| `l1_x0_h2d_issued` | False |
| `inter_layer_boundary.h2d_count` / `.d2h_count` | 0 / 0 |

**allocation_id representation note.** `HexagonStorage.allocation_id` is a
backend-assigned STRING tag (e.g. `"blk3"`). The cross-layer alias records the
storage's stable *integer* object identity (`id(carry_s_x0.storage)`) so the
alias-equality predicate reads a single int-typed field that is equal iff both
layers point at the SAME storage object. The KV slab records (below) keep the
native string `allocation_id` — those predicates only use `set()`/`len()`.

## Whole-segment transfer (event-derived from RequestEventLog)

| field | value |
|-------|-------|
| `segment_h2d_count` / `segment_h2d_nbytes` | 1 / 3072 (layer-0 input) |
| `segment_d2h_count` / `segment_d2h_nbytes` | 1 / 3072 (layer-1 final output) |
| `cross_layer_host_bytes` | 0 (L0 block_out never D2H'd) |
| `kv_d2h_count` / `kv_d2h_bytes` | 0 / 0 |
| `host_intermediate_bytes` | 0 |
| `event_derived` | True |

## Four independent KV slabs (persistent across the boundary)

Four slabs (`k_slab_L0`, `v_slab_L0`, `k_slab_L1`, `v_slab_L1`), each
fp32[16,12,64] = 49152 B, cap 16, append_pos 6 into its OWN slab. Live fds:
544 / 545 / 500 / 501 — pairwise-distinct fd AND allocation. All four acquired
BEFORE the window, NOT returned or re-acquired across the L0→L1 boundary, released
only at close.

| persistence field | value |
|-------|-------|
| `all_acquired_before_window` | True |
| `not_returned_or_reacquired_across_boundary` | True |
| `released_only_at_close` | True |
| `persistent_role_count` | 4 |
| `persistent_high_water` | 4 |

## Pool + lifecycle (single sealed pool reused across both layers)

| field | value |
|-------|-------|
| `distinct_pools_reserved` | 1 (never doubled to 88) |
| `n_acquire` / `n_recycle` | 45 / 45 |
| `n_miss` | 0 |
| `checked_out_after_close` / `live_after_close` | 0 / 0 |
| `lifecycle.high_water` (observed) | **7** |
| safe upper bound (asserted; NOT a new gate) | ≤ 47 |

`high_water` is REPORTED as an integer; the only assertion is the ≤47 safe upper
bound — no exact-peak pin (per workorder req #6).

## Numeric anchors (strict-fp32; all hit, live)

| golden | SHA | status |
|--------|-----|--------|
| L0 block_out | `14dd915f826b8281d7031dc9f8afcac0a614a018fd74c58654a4f48a9e13affe` | frozen single-token anchor |
| L0 attn_out | `e2de63181fe2bd4ec94e7d03f51167c040912d32a703d8f54e27125c73064f6e` | frozen single-token anchor |
| L1 block_out | `e0e19a596c67948ccb4f120a72bd6852d2d7b95e7135d2849ecc3053b05d790b` | B-derived F-B7.7 golden |
| L1 attn_out | `eaa9fd8cd37b93f6a75671f52b8c001561587bb9ce6fa97e967991da885ca3cf` | B-derived F-B7.7 golden |
| L1 ln1_out | `2415f2988de50df40255adfb97241d78d247f56a2a450eb4aed86f80bd16dbea` | B-derived F-B7.7 golden |
| L1 ln2_out | `f0097aa59cb7c0e8b5ddca24b866b59800332fed16af54220f9f89ec1b675b1f` | B-derived F-B7.7 golden |

Board-free host oracle cross-check (independent recompute):
`oracle_l0_block_out_sha == 14dd915f...`, `oracle_l1_block_out_sha == e0e19a59...`.

**Quantized L0 output as L1 input (negative control):** `l1_x0_sha == 14dd915f...`
(byte-aliases L0's device block_out) AND `device_layer1_input_ne_pure_hf == True`;
the pure-HF layer-1 input at this position is `x0_l1_hf_sha =
5b42da1edd727d2d16b7e45087766e370d5d190bed0fa104841e06499ddb0926` — CLOSE but NOT
byte-identical, so a future impl cannot silently substitute the HF path.

## Fixture

14 additive `l1_*` operands (layer-1 c_attn/c_proj/c_fc/c_proj blobs+biases,
ln_1/ln_2 gamma+beta, own [16,12,64] K/V past slabs). **No `l1_x0.bin`** — layer-1's
x0 is layer-0's device `block_out` threaded across the seam (no fixture byte, no
H2D). The generator drift-asserts the 15 layer-0 operands byte-match the two-token
material (same checkpoint openai-community/gpt2 rev 607a30d7 / prompt / position-6
row). The manifest carries `goldens_sha256_cross_layer` + `provenance.cross_layer`
(layer-1 weight/LN state keys, the l1_x0 seam source, the l1_x0_hf negative
control, and the l1 KV init source). All 30 fixture files match `sha256_file`;
14 `l1_*` entries present.

## Tests (terminal state)

* `test/test_qualcomm_hexagon_f_a6_6_cross_layer.py` — **34 passed** (7 classes:
  trace shape / 518-absence / handler-derived order, descriptor alias +
  whole-segment transfer, four-KV persistent state, single-pool + high-water
  bound, quantized-L0 numeric anchors + negative control, exception paths
  (n_layers 0 / 1 rejected, missing l1 material → KeyError). Each boundary rule
  is also proved DISCRIMINATING by mutating a valid observed dict.
* Adjacent no-regression (run together): F-A6.1 abi / full_block_ref /
  layernorm_ref, F-A6.2 layernorm_native, F-A6.3 driver, F-A6.4 two_arm_soak,
  F-A6.5 two_token_loop, F-A6.5.1 raw_transfer, + this suite = **185 passed**.

Command:
```
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=<repo> \
python -m pytest test/test_qualcomm_hexagon_f_a6_{1_abi,1_full_block_ref,\
1_layernorm_ref,2_layernorm_native,3_driver,4_two_arm_soak,5_1_raw_transfer,\
5_two_token_loop,6_cross_layer}.py -q
# 185 passed
```

## Constraints honored

Board-free (NO board run), NO perf test / NO perf claim, NO push, NO B-file edits,
linear-append only (no amend/rebase/merge), NO extension beyond two layers / no
two-layer×two-token. Two linear commits: code-only (`327f9253`) then this
docs-only HANDOFF. **Frozen after delivery.**

## Awaiting

Worker-B independent re-verification → `F-A6.6 CROSS_LAYER_SEGMENT_PASS`. Board
UNSET; Phase F not concluded.
