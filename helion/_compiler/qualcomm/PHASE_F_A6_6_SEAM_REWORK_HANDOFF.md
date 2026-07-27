# Phase F-A6.6 — cross-layer seam judgement rework (docs-only reconciliation)

Reconciliation HANDOFF for Worker-B, linear from the F-A6.6 baton
(`327f9253` code / `2398fe65` docs). The code-only fix is the immediately
preceding commit `a3ca8538`. This document adds NO code; it records the
contract, the verification ledger, and the acceptance surface.

## Chain (four commits, 40-hex)

| role | commit |
|------|--------|
| code baton | `327f92534275e9afb507484125f75fb100f65195` |
| docs baton (HANDOFF) | `2398fe65e19dd9078ccad582498361a37599234c` |
| code-only fix | `a3ca853863e9120964ff5592d63f772ac881c4fb` |
| docs-only reconciliation | *this commit* |

Parent of the fix is `2398fe65`; the chain is strictly linear.

## What changed (two files only)

- `helion/_compiler/qualcomm/device/resident_full_block_driver.py`
- `test/test_qualcomm_hexagon_f_a6_6_cross_layer.py`

No fixtures, no ref, no B-side files, no frozen `_b74_descriptor`.

## The two independent seam verdicts

The single mixed `cross_layer["alias"]` boolean is REMOVED. In its place,
`cross_layer` now carries two orthogonal records over the SAME threaded
storage:

### (1) storage-identity continuity — `cross_layer["identity"]`

Backend-allocation triple `{fd, allocation_id, generation}` for
`l0_block_out`, `l1_x0`, and `witness_same_allocation`.

- `allocation_id` is the REAL opaque `HexagonStorage.allocation_id` tag,
  read verbatim. **No** `id(storage)`, hash, arithmetic renumber, or
  `blk<N>` textual-form parsing. `import re` removed from the driver.
- Compared for raw equality only. L0 == L1 iff no copy / re-acquire /
  H2D happened at the seam.

### (2) full cross-layer descriptor handoff — `cross_layer["descriptor"]`

The FROZEN contract EXACTLY `{fd, offset, bytes, shape, strides}`, built
by the new `_xlayer_descriptor()` helper.

- `bytes` = `desc.logical_bytes` — **never** `span`.
- `generation` is identity-only and is **never** re-merged here.
- The frozen F-B7.4 `_b74_descriptor` (which uses `span` / `generation`)
  is left UNCHANGED; the cross-layer contract uses its own helper so the
  two record shapes never conflate.

## The witness (one storage, two descriptors)

`witness_same_allocation` is a live flattened `(M*HIDDEN,)` = `(768,)`
view of the seam storage, captured while the seam is live (between L0's
close and L1's open) and released immediately.

- seam `block_out` descriptor: shape `(1,768)`, strides `(768,1)`,
  offset 0, bytes 3072.
- witness: shape `(768,)`, strides `(1,)`, offset 0, bytes 3072.

So `fd/allocation_id/generation` are identical (same storage) → passes
verdict (1); `shape/strides` differ → fails verdict (2). This is what
forbids collapsing the two verdicts into a single boolean.

## Counterexample — `cross_layer["counterexample_other_allocation"]`

A COMPLETE real record read off a live KV slab (layer-0 K):
- `descriptor`: full `{fd, offset, bytes, shape, strides}`.
- `identity`: full `{fd, allocation_id, generation}`.

A DIFFERENT backend allocation, so both verdicts reject it. Neither
verdict is exercised with a hand-picked partial field set.

## Tightening (c) — witness leaves frozen observables intact

`cross_layer["witness_perturbation"] = {event_delta, pool_checkout_delta}`,
measured across the witness's own bracket (event marks + pool check-out
snapshot immediately before/after `view()+desc()+release()`).

- Mechanism: `view()` allocates nothing (offset-only), `desc()` only
  reads, `release()` only decrefs a Storage still referenced by
  `carry_s_x0` — so no `_request`, no `buffer_release`, no pool
  acquire/recycle fires. Both deltas are 0.
- This is a NARROW local check (only the two deltas). The full frozen
  observables — 42-event trace, last-consumer, reacquire, allocation /
  high-water, transfer counts — are attested by the cross-layer +
  A6.1/A6.3/A6.4/A6.5 regressions, not restated locally. No new
  statistics口径 was invented.

Test renamed accordingly:
`test_witness_perturbs_no_frozen_observable` →
`test_witness_event_and_pool_checkout_deltas_are_zero`.

## Test surface (renamed / new classes)

- `TestStorageIdentityContinuity` — verdict (1); incl.
  `test_identity_fields_are_raw_backend_values_not_object_id` and
  `test_different_real_allocation_breaks_continuity`.
- `TestCrossLayerDescriptorHandoff` — verdict (2); incl.
  `test_descriptor_fields_are_the_frozen_contract` (asserts key set ==
  `{fd,offset,bytes,shape,strides}`, `generation`/`span` absent) and
  `test_different_real_allocation_is_rejected`.
- `TestSameAllocationDifferentDescriptorWitness` — witness passes (1) /
  fails (2), verdicts disagree, and
  `test_witness_event_and_pool_checkout_deltas_are_zero`.

## Raw verification ledger

Interpreter: `/home/kevin/miniconda3/envs/main/bin/python`
(torch 2.12.0+cpu, pytest 8.4.2). Run at fix commit content.

| target | rc | time | result |
|--------|----|------|--------|
| `test_qualcomm_hexagon_f_a6_6_cross_layer` | 0 | 9.83s | 43 passed |
| `a6_1_abi` | 0 | 3.14s | 16 passed |
| `a6_1_full_block_ref` | 0 | 286.92s | 12 passed, 2 warnings |
| `a6_1_layernorm_ref` | 0 | 3.10s | 12 passed |
| `a6_3_driver` | 0 | 4.80s | 25 passed |
| `a6_4_two_arm_soak` | 0 | 12.38s | 16 passed |
| `a6_5_1_raw_transfer` | 0 | 4.38s | 9 passed |
| `a6_5_two_token_loop` | 0 | 7.15s | 28 passed |

Total: 43 directed + 118 regression = **161 passed, 0 failed, 0 error**.
`git diff --check` → exit 0.

## Constraints held

No board, no perf, no push. Worker-B freeze (`6e4bb88e`) / corrected
contract (`41632526`) / parent-gate files untouched. Numeric anchors
unchanged (L0 `block_out` 14dd915f / `attn_out` e2de6318; L1 goldens
e0e19a59 / eaa9fd8c / 2415f298 / f0097aa5). `n_layers=2` only.

Awaits Worker-B `F-A6.6 CROSS_LAYER_SEGMENT_PASS` independent
segment verification from committed objects.

