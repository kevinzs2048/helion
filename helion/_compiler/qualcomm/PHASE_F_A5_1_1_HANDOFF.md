# Phase F-A5.1.1 Handoff — attention+KV host-reference contract补齐

**Track:** Worker-A (compiler emitter / runtime).
**Kind:** Production code + board-free tests; host-reference contract + freeze re-anchor only.
**Status:** Delivered (code-only commit + this independent handoff).

## 0. What shipped (2026-07-25)

**Anchor commit:** `658c2a4d` (parent `5733ff75`, the docs-only F-A4.5.1 handoff).

F-A5.1.1 closes the two F-B6.2 segment-review gaps that did NOT concern numeric
faithfulness (that was already independently reproduced at F-A5.1 seg1):

1. **Re-anchor** every authoritative F-B6 freeze citation from the abbreviated
   `8cb53c7e` to the complete `72a8edb78dd0023310fbc1b64e7c62b6648a1229`.
2. **Carry + test** the F-B6.1 baton contract fields the seg1 evidence had left
   uncovered — `kv_slab_descriptor`, `head_layout`, `attention_range`,
   `mode_operator_map` — as a structured host-reference contract, with
   `transfer_ledger` explicitly DEFERRED to F-A5.2.

This is still **identity + host ground truth ONLY**. No native kernel, no
`__torch_dispatch__` op/handler, no dispatcher wiring, no KV pool-role, no
real-board path. The fields are **contracts the future device path must
satisfy**, NOT claims of observing a real fd or a real board lifecycle.

## 1. Re-anchor (abbreviated → complete F-B6 commit)

`8cb53c7e` → `72a8edb78dd0023310fbc1b64e7c62b6648a1229` in every authoritative
reference:

* `resident_attention_ref.py`: module docstring; new `FB6_FREEZE_COMMIT`
  constant (full 40-hex); the `generate_attn_material_and_goldens` docstring;
  the `_B_FREEZE_SHA` provenance comment; the `_verify_b_freeze` mismatch
  message.
* `test_qualcomm_hexagon_f_a5_1_abi.py`: module docstring + mode-contract
  comment.
* `test_qualcomm_hexagon_f_a5_1_attention_ref.py`: module docstring (both spots)
  + the two SHA-block comments + the slow-class docstring.

The only surviving `8cb53c7e` strings are the ones that *document the
re-anchoring itself* (explaining the old abbreviated form was replaced).

## 2. Structured contract (`attention_kv_host_contract()`)

New public function on `resident_attention_ref`, every field DERIVED from the
frozen scenario constants (no fresh magic numbers introduced):

* **`freeze_authority`** — the full `72a8edb7…` commit.
* **`kv_slab_descriptor`** — K/V are **two independent storages**
  (`separate_storage=True`, `storages=("k","v")`); `offset=0`; `shape
  [16,12,64]` fp32; C-contiguous `byte_strides [3072,256,4]`; `bytes_per_slab
  49152` (= 16·12·64·4); `capacity 16`; `append_pos 6`; `append_byte_offset
  18432` (= 6·3072). Bytes/strides/offset are cross-checked for internal
  consistency by a test, so they cannot drift independently.
* **`head_layout`** — `heads 12`, `head_dim 64`, and frozen shape+dtype for
  `qkv [1,2304]`, `q/k/v [12,64]`, `scores/probs [12,1,7]`, `ctx [1,768]`, all
  float32.
* **`attention_range`** — `query_position 6`, valid keys half-open `[0,7)`,
  `logical_len_before 6` → `logical_len_after 7`, `causal_mask_noop True`.
* **`mode_operator_map`** — the ten frozen invokes keyed by `invoke_index`
  (0–9), each `{mode, operator, input, output, golden_key}`. The map is keyed by
  **invoke, not mode**: the two `514` bias-adds are distinct entries (indices 1
  and 8) with distinct outputs/golden-keys. Every `golden_key` is asserted to be
  a real key in the frozen `_B_FREEZE_SHA` target set.
* **`transfer_ledger`** — `status="deferred_to_f_a5_2"`,
  `faked_as_device_evidence=False`, `observed_on_board=False`. Explicitly a
  future F-A5.2 runtime/pool segment verification item; never faked as device
  evidence here.

## 3. Tests

`test/test_qualcomm_hexagon_f_a5_1_1_contract.py` (NEW, 22 tests):

* `TestFreezeAuthorityReAnchored` (3): module exposes the complete commit; it is
  full 40-hex; the contract reports the same authority.
* `TestKvSlabDescriptor` (5): two independent storages; offset/shape/strides/
  dtype; 49152 B/slab; append offset 18432; bytes⇄strides⇄offset internally
  consistent.
* `TestHeadLayout` (3): QKV + Q/K/V shapes; heads/head_dim; scores/probs/ctx.
* `TestAttentionRange` (4): query pos; half-open valid keys; logical 6→7; causal
  no-op.
* `TestModeOperatorMap` (5): ten invokes in frozen order; indices 0–9; each
  carries operator/input/output/golden; two 514 bias-adds share mode but differ
  in invoke/io/golden; golden keys reference real produced goldens.
* `TestTransferLedgerDeferred` (2): status deferred_to_f_a5_2; not faked as
  device evidence / not observed on board.

Field values are single-sourced as local constants citing the complete commit;
results equal the F-B6.1 baton field-by-field.

## 4. Test summary

* **F-A5.1 suite (abi + ref + new contract):** 60 passed — 16 abi + 22 ref
  (incl. the skip-guarded slow 26-SHA full-checkpoint reproduction) + 22 new
  contract. The slow reproduction passing proves the re-anchor is **purely
  citational, zero numeric drift**.
* **Full qualcomm regression:** 1743 passed, 19 failed, 10 skipped.
  Delta = **0 new failures**. 1743 = 1721 baseline (tip `5733ff75`) + 22 new
  F-A5.1.1 contract tests. The 19 failures are the pre-existing q4/q8-partial
  stress audit/handoff + t1_transport validator baseline; none touch
  `resident_attention_ref`, the abi mode table, or the attention tests.

## 5. SHAs and evidence

**Code-only commit:** `658c2a4d` (parent `5733ff75`).

**Files modified:**
* `helion/_compiler/qualcomm/device/resident_attention_ref.py` (+`FB6_FREEZE_
  COMMIT`, `_MODE_OPERATOR_MAP`, `attention_kv_host_contract()`; citation
  re-anchors)
* `test/test_qualcomm_hexagon_f_a5_1_abi.py` (citation re-anchors)
* `test/test_qualcomm_hexagon_f_a5_1_attention_ref.py` (citation re-anchors)
* `test/test_qualcomm_hexagon_f_a5_1_1_contract.py` (NEW, +22 tests)

**Standing constraints honored:** 不上板 / 不 push / 不改 B 文件 / linear append.

**Next:** F-A5.1.1 complete. Continue HOLD; do NOT start F-A5.2 native
attention/KV until F-B5.10 PORTABLE_TELEMETRY_PASS **and** F-B6.2 SEGMENT_PASS
both hold and the Tech Lead releases. Phase F NOT concluded.
