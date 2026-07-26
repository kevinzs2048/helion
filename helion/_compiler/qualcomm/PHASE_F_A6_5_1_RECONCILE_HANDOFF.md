# Phase F-A6.5.1 RECONCILE HANDOFF — delete attn_out intermediate D2H; event-derive transfer counts

**Author:** Worker-A · **Role:** compiler emitter / runtime track
**Code-only fix anchor:** `b72815ce6333f63b4297355eb082a300f8b38d6b`
**This docs-only reconcile HANDOFF:** (see final report — parent = the code-only fix)
**Parent of code-only fix:** `2130643afb3f28cb5eca639382cd1aaaaf6b818c`
(F-A6.5 two-token loop docs-only HANDOFF)
**Binds:** Worker-B F-B7.6 FINAL FREEZE `a1e8bec9900bbd4c427fab7deb95f65bbda2559f`
· contract_sha256 `c82334277b4ac120b320a64dabf058e3374dfd047654f0e11a0188e2b21e41b6`
**Status:** board-free GREEN. NO board, NO perf, NO PROMOTE. Phase F not concluded.
Does NOT rewrite `23f96e35` / `2130643a`; both are immutable ancestors of this fix.

---

## 1. Worker-B's finding (disclosed in full)

The F-A6.5 GREEN two-token full-block decode loop (code `23f96e35`, docs
`2130643a`) **FAILED** the frozen F-B7.6 per-token transfer discipline:

- The production `_run_full_block_token_arm` issued **TWO** `buffer_copy_d2h`
  per token — the sanctioned final `block_out` download **PLUS** a second
  `attn_out` download (`raw_attn = alloc.copy_to_host(s_attn_out)`) that existed
  **only** to build the attn_out numpy evidence returned by the arm.
- The frozen F-B7.6 contract permits **exactly ONE** final `block_out` D2H per
  token → two-token total **2**, not 4.
- The returned per-token ledger further **hard-coded** `d2h_count`,
  `final_d2h_count`, and `host_intermediate_bytes` as CONSTANTS (`1`, `1`, `0`),
  so the summary asserted "one D2H, zero intermediate" while the request stream
  actually carried two D2H. The number and the reality disagreed.

This HANDOFF reconciles that finding: the intermediate egress is deleted and the
ledger is re-derived from the real request-event stream.

## 2. The minimal fix (confined to `_run_full_block_token_arm`)

**(a) Delete the attn_out download.** `raw_attn = alloc.copy_to_host(s_attn_out)`
is removed. `attn_out` stays **DEVICE-RESIDENT** and is consumed twice on device
exactly as before:

- I13 `ln_2 (528)` input,
- I21 `mlp_residual_add (519)` addend.

Its byte identity — still needed for the numeric anchor — is now read board-free
from the runner's in-place host buffer via `_slab_prefix_bytes(session,
s_attn_out.storage, nbytes)`. This is a **pure host read of resident memory**
(`session._by_id[alloc]["mem"][:nbytes]`), the SAME technique the loop already
uses for the KV-slab prefixes. It is **NOT** a counted `buffer_copy_d2h`.

The distinction the fix rests on:

| operation | event? | verdict |
|---|---|---|
| `alloc.copy_to_host(...)` | counted `buffer_copy_d2h` | a download — forbidden for intermediates |
| `_slab_prefix_bytes(...)` (`_by_id[...]["mem"]`) | none | host observation of device-backing bytes — allowed |

**(b) Event-derive the transfer counts.** The per-token window is now an EVENT
index span: `session.event_log.mark()` at arm entry (before the block-input H2D)
and again after the single final `block_out` D2H; the arm reports
`_event_count(session, "buffer_copy_h2d"/"buffer_copy_d2h", arm_evt, disarm_evt)`.
The ledger's `h2d_count` / `d2h_count` / `host_intermediate_bytes` now EQUAL the
event-derived values. `final_d2h_count` is fixed at **1** (the one sanctioned
egress); `intermediate_d2h_count = window_d2h_count - 1`;
`host_intermediate_bytes = intermediate_d2h_count * d2h_nbytes`. With the
download deleted, `window_d2h_count == 1` ⇒ intermediate `== 0` — and if any
extra egress ever reappears, `window_d2h_count` rises and the derived
intermediate count/bytes go **positive** (self-falsifying, not a fixed `0`).

**What the fix explicitly does NOT do** (honoring the workorder): it does not
preserve the D2H by widening the stat window, does not rename the download to
"debug data", and does not modify the F-B7.6 rubric. Where no auditable runtime
event backs a field, the field is derived from events or omitted — never written
as a fabricated constant.

## 3. Before / after — raw transfer events

Measured off the shared `ObservableSession` `RequestEventLog` (production and
fake share the SAME event stream via `ObservableSessionMixin`):

| quantity | before (`23f96e35`) | after (`b72815ce`) | contract |
|---|---|---|---|
| per-token window `buffer_copy_d2h` | **2** | **1** | 1 |
| two-token total `buffer_copy_d2h` | **4** | **2** | 2 |
| per-token window `buffer_copy_h2d` | 1 | 1 | 1 |
| per-token `host_intermediate_bytes` | `0` (constant) | `0` (event-derived) | 0 |
| ledger `d2h_count` source | hard-coded `1` | `_event_count` slice | event-derived |
| `attn_out` egress | 1 counted D2H | 0 (resident + host read) | 0 |

The `block_out` D2H (window close, 3072B) is unchanged and remains the ONE
sanctioned per-token egress; KV slabs still never D2H (`kv_d2h == 0`).

## 4. Numeric anchors — UNCHANGED

Deleting the download costs nothing numerically. All F-A6.5 anchors are
bit-identical after the fix (attn_out now sourced from the board-free resident
read, not a download):

| Anchor | sha256 |
|---|---|
| token0 block_out | `14dd915f826b8281d7031dc9f8afcac0a614a018fd74c58654a4f48a9e13affe` |
| token0 attn_out  | `e2de63181fe2bd4ec94e7d03f51167c040912d32a703d8f54e27125c73064f6e` |
| token1 block_out | `6f0ea2b6f7d6954e567c450691057431ac57a098f3bd334072d70231ff8b0807` |
| token1 attn_out  | `1f358dead0c48a031bd9826b1a6c317af97dd67cf1066d2cb1628e27cb61741b` |

The 42-invoke trace (21×2), the single growing KV cache invariants
(`append_pos [6,7]`, read-view `[21504,24576]`, `token1_prefix_unchanged`,
`init_prefix_preserved`), the single sealed 44-role pool
(`44/44/miss0`), and the H2D ledger are all unchanged. Only the intermediate
D2H and the constant-vs-event nature of three ledger fields changed.

## 5. New test — the raw-event contract

`test/test_qualcomm_hexagon_f_a6_5_1_raw_transfer.py` (9 tests) drives the ACTUAL
`run_full_block_two_token_loop` over the F-A6.3 runner model + fixture and reads
`buffer_copy_d2h` straight off the session `RequestEventLog`. Window boundaries
are event indices (`event_log.mark()`); an in-window count is a slice count of
real events, never an attribute-scraped number:

1. `test_two_token_total_raw_d2h_is_two` — `log.count(D2H) == 2`.
2. `test_each_token_window_has_exactly_one_raw_d2h` — each `[arm,disarm)` == 1.
3. `test_each_token_window_has_exactly_one_raw_h2d` — ingress unperturbed.
4. `test_the_single_per_token_d2h_is_block_out_not_attn_out` — the drained fd
   (snapshotted LIVE at egress, before the pooled buffer is recycled) is
   `block_out`'s, never `attn_out`'s.
5. `test_summary_per_token_d2h_equals_event_derived` — summary `d2h_count`/
   `h2d_count` EQUAL the event-derived window counts (mutating the log would move
   both together; a hard-coded field would not).
6. `test_summary_loop_d2h_equals_total_event_d2h` — loop totals reconcile with
   the raw event totals.
7. `test_per_token_host_intermediate_is_zero` — both `host_intermediate_bytes`
   fields (`transfer` and `b74_transfer`) are 0.
8. `test_attn_out_still_has_two_device_consumers` — `first_consumer ln_2(528)`,
   `last_consumer mlp_residual_add(519)`, not recycled before last consumer.
9. `test_block_out_numeric_evidence_survives_without_attn_download` — all four
   block_out/attn_out SHAs still reported (64-char), sourced without a download.

## 6. Verification — honest disclosure (real terminal results, this session)

| selection | result |
|---|---|
| raw-transfer (9) + frozen loop suite (28) | **37 passed** |
| A6.3 driver (20) + A6.4 two-arm soak (21) | **41 passed** |
| abi + full-block-ref + LN-ref + native-LN | **73 passed** |
| **combined** | **151 passed, 0 failed** |

The four numeric-reference suites (73) were run to a **terminal exit-0 result**
this session (293.62s), closing the F-A6.5 "wide gate INCONCLUSIVE" gap for the
files this fix could touch. No drift in golden, 42-event trace, KV invariants,
44-role/44-44 lifecycle, or H2D ledger.

Note on scope of A's evidence: the per-file candidate/parent same-selection-set
regression diff remains Worker-B's to run from committed objects (F-B7.6 review).
A's 151-passed tally is cross-reference, NOT a substitute for B's execution.

## 7. What Worker-B should verify

1. Only the intermediate `attn_out` D2H was deleted — `block_out`'s final D2H is
   intact; the arm still issues exactly one H2D + one D2H per token.
2. The ledger is now event-derived (`event_log.mark()` + `_event_count`), not
   constant — mutate the event stream and the summary numbers move with it.
3. The 9 raw-transfer tests are present and pass, and the frozen 28-test loop
   suite + A6.3/A6.4 adjacent suites do not drift.
4. Numeric anchors (e2de6318 / 14dd915f / 1f358dea / 6f0ea2b6) unchanged.
5. Re-run the bounded candidate-vs-parent diff on `b72815ce` vs `2130643a`.

Only then append `F-A6.5 TOKEN_LOOP_SEGMENT_PASS`. Board binding stays **UNSET**;
Phase F is **NOT** concluded.

## 8. Constraints honored

不上板 · 不测性能 / 不宣称性能 · 不 push · 不改 B 文件 · linear append (no
amend/rebase/merge; both new commits single-parent from `2130643a` /
`b72815ce`) · 不进入后续阶段 / 不跨层. `23f96e35` and `2130643a` are NOT
rewritten. Staged only the driver + the new test for the code-only commit,
excluding `.baton_f_a4_4/` and `PHASE_F_A3_9_DESIGN_REVIEW.md`.
