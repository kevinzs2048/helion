# Phase F-A6.6a — TWO-LAYER CROSS-LAYER FULL-BLOCK DESIGN (read-only, docs-only)

**Track:** Worker-A (compiler emitter / runtime). **This document is DESIGN
ONLY.** It adds NO production code, NO cross-layer driver, NO fixture, NO test, NO
perf entrypoint, NO GREEN. It is the read-only cross-layer residency manifest the
Tech-Lead released A to supply so Worker-B can independently draft and freeze the
F-B7.7 two-layer ground-truth/judge contract. Nothing here is implemented until
B's F-B7.7 contract freezes AND the Tech-Lead again releases A to build F-A6.6
GREEN.

**Standing constraints honored:** 不上板 (NO board) · 不测性能 / 不宣称性能
(NO perf) · 不 push · 不改 B 文件 · NO amend/rebase/merge (linear append from
`637a0646557cd681bfdfbe4133050bc1157e04fd`) · docs-only (every prior F-A6
production/test/HANDOFF artifact untouched).

**ANCHORS.**
- Token-loop / KV-residency / D2H-discipline ground truth = the accepted
  F-A6.5 chain `2130643a → b72815ce → 637a0646`, awarded **F-A6.5
  `TOKEN_LOOP_SEGMENT_PASS`** by Worker-B. This design REUSES that frozen 21-invoke
  block and its board-free transfer discipline (1 H2D in / 1 D2H out per block,
  attn_out resident, KV D2H = 0) verbatim; it introduces NO new mode, NO new
  kernel, and mutates no accepted F-A6.5 code.
- Lifecycle / two-arm / pool ground truth = frozen **F-B7.5**
  `7b88b0dc7aa68a399a02828f30b316ce253c24b1`, which via B's **F-A6.4
  `LIFECYCLE_SEGMENT_PASS`** `472c77e8d875ca8145a854ff32a8da05272a423a` froze the
  single-token 44-role fixed pool + board-free lifecycle segment.
- Runtime composition ground truth = frozen **F-B7.4** `61992815...`
  (`runtime_contract_sha256 = f5319ade...`); numeric/mode verdicts delegate to the
  frozen F-B5 / F-B6 / F-B6.5 / F-B7 / F-B7.2 / F-B7.3 rulers — this design changes
  none of them.
- Live full-block lifecycle source = F-A6.3 `run_full_block_residency_chain`
  (code `c133e0c7`) + F-A6.5 `run_full_block_two_token_loop` /
  `_run_full_block_token_arm` (code `23f96e35`, fixed `b72815ce`). The cross-layer
  runner is a NEW orchestration that calls the SAME per-block arm twice — once per
  layer — with layer-specific weights + KV descriptors, NOT a new kernel path.

---

## 0. SCOPE AND WHAT THIS IS NOT

**Scope.** A single GPT-2 **layer-0 → layer-1** full-block chain, **single token**,
at the **existing fixed decode position** that already backs the frozen F-A6
fixtures. Two blocks run consecutively inside ONE resident session: block L0 over
layer-0 weights/LN-params/KV, then block L1 over layer-1 weights/LN-params/KV,
with **layer-0's `block_out` flowing directly into layer-1 as the same device
storage**. This is the cross-layer analogue of the accepted F-A6.5 token loop:
there, one block ran twice over two decode positions sharing one KV cache; here,
one block runs twice over two **layers**, each with its own KV, the hidden state
carried forward device-resident.

**This is NOT:**
- **NOT 12 layers, NOT the full model.** The runner design is *parameterized on
  layer count* (§7), but the ONLY verdict anchor this segment defines covers
  **exactly two layers**. This document makes NO claim of 12-layer or
  full-model support, correctness, or residency; extending past two layers is a
  future segment requiring its own release and its own B contract.
- **NOT a token loop.** Single token, single fixed decode position. No
  `append_pos` advance across the run beyond each layer's own single append; no
  `x0_t1`; no growing-across-tokens cursor.
- **NOT a numeric re-derivation.** The per-layer numeric verdicts remain B's
  under F-B7.7. This document specifies dataflow, descriptor identity, KV
  layout, pool manifest, and transfer discipline — NOT golden values.
- **NOT GREEN.** No `run_full_block_two_layer_chain`, no layer-1 fixture, no
  test. Design only.

---

## 1. THE CROSS-LAYER DATAFLOW (the one structural gap this closes)

The single gap between F-A6.5 and a two-layer chain is the **inter-layer hidden
handoff**. In the accepted per-block arm (`_run_full_block_token_arm`), the block
input `x0` is acquired from the pool (role `"x0"`) and filled by one H2D
(`ctx.buffer_copy_h2d(s_x0.storage, x0_bytes, ...)`), and the block output
`block_out` is produced at I21 (mode 519 #2) and downloaded by the single final
D2H (`alloc.copy_to_host(s_block_out)`).

For layer-0 → layer-1, the handoff must be **device-resident, zero-copy**:

- **Layer-0** runs exactly as the accepted arm: 1 H2D fills its `x0`
  (the block input at the fixed decode position); the block produces
  `block_out_L0` at I21 as a resident fp32 (1, 768) storage.
- **Layer-1** must NOT acquire a fresh `x0` and must NOT H2D. Its block input is
  **`block_out_L0`'s SAME resident storage / device descriptor** — the identical
  `(fd, byte_offset, nbytes, allocation_id, generation)` — threaded straight in as
  layer-1's `x0`. No `buffer_copy_h2d`, no `buffer_copy_d2h`, no host intermediate
  between the layers.
- **Layer-1** produces `block_out_L1` at its own I21; ONLY this final output is
  downloaded by the single whole-run D2H.

Consequently the block arm needs a small parameterization (design intent, not yet
implemented): the input may be **either** a freshly-acquired+H2D'd `x0` (layer-0)
**or** a caller-supplied resident storage consumed in place (layer-1). The 21-kernel
body, the frozen mode order, `set_next_output_role`, and the x0/attn_out
dual-consumer descriptor discipline are **unchanged** — only the *provenance of the
block input* and *whether the arm issues the opening H2D* differ between the two
layers. The D2H at close is issued **only by the final layer**.

### 1.1 Descriptor alias — inter-layer

Let `d_block_out_L0` be `block_out_L0.resident.desc()` at layer-0's I21, and
`d_x0_L1_ln1` / `d_x0_L1_attn_res` be the descriptors layer-1 reads at its I1
(ln_1 input) and I12 (residual addend). The cross-layer alias predicate the
design targets:

```
d_block_out_L0.fd            == d_x0_L1_ln1.fd            (same storage in)
d_block_out_L0.allocation_id == d_x0_L1_ln1.allocation_id
d_block_out_L0.generation    == d_x0_L1_ln1.generation
d_x0_L1_ln1.fd               == d_x0_L1_attn_res.fd       (dual-consumer inside L1)
```

i.e. layer-0's block_out storage IS layer-1's block input, and inside layer-1 it
is held live across BOTH of layer-1's x0-consumers (I1 ln_1, I12 residual) exactly
as any single-block x0 is. **Last consumer of `block_out_L0`** is therefore layer-1's
I12 residual-add (mode 519 #1 of L1), NOT a host download — the storage is
recycled only after L1's I12, never D2H'd.

### 1.2 attn_out per layer

Each layer has its OWN `attn_out` (the intra-block residual x1), resident, with
two device consumers (that layer's ln_2 at I13 and that layer's final residual at
I21), never D2H — identical to the F-A6.5.1 discipline. There is NO cross-layer
attn_out reuse; layer-0's attn_out is recycled at layer-0's close, layer-1's at
layer-1's close.

---

## 2. THE 42-INVOKE TRACE (two frozen 21-invoke segments, mode identity unchanged)

The whole-run handler trace is the frozen 21-invoke `BLOCK_INVOKE_ORDER`
(518 absent) emitted **twice**, once per layer, length 42:

```
L0: 528,527, 520,514,521,522,523,524,526,525,514,519, 528,527,513,514,515,516,517,514,519
L1: 528,527, 520,514,521,522,523,524,526,525,514,519, 528,527,513,514,515,516,517,514,519
```

- Each 21-slice equals `BLOCK_INVOKE_ORDER` byte-for-byte; `order_source ==
  "handler_trace"`; `driver_prefilled_order == False` (the order falls out of
  `module.ledger.dispatch_trace`, not a driver pre-fill), exactly as F-A6.5.
- **Mode identity is IDENTICAL across the two layers.** What differs between L0 and
  L1 is ONLY: the layer-specific weight blobs + biases, the two LN γ/β pairs, and
  the KV slab descriptors (§3). No layer-1-specific mode, kernel, or ABI change.
  This mirrors the token loop, where mode identity was identical across tokens and
  only the KV cursor + block input differed.

This shape is superficially the same 42 as the F-A6.5 loop but is a DIFFERENT
composition: F-A6.5 = 21×2 over ONE growing KV + one block input at token open;
F-A6.6 = 21×2 over TWO independent KV pairs (§3) with the hidden state carried
device-resident between the two segments and only ONE H2D + ONE D2H for the whole
run (§5). B's F-B7.7 must freeze the cross-layer distinction, not conflate it with
the token loop.

---

## 3. FOUR INDEPENDENT KV SLABS — one K/V pair per layer

Unlike the token loop (ONE growing K/V pair shared across two tokens), the
cross-layer run has **two independent K/V pairs — four slabs total** (`k_slab_L0`,
`v_slab_L0`, `k_slab_L1`, `v_slab_L1`), because a decode position's layer-0 and
layer-1 attention keep separate caches:

For EACH layer's K and V slab (design intent; exact bytes are B's to freeze under
F-B7.7 from the fixed-position material):

- **fd / allocation_id / generation:** each of the four slabs is a distinct
  physical storage acquired ONCE, checked out for its layer's block, with its own
  fd. The four fds are pairwise distinct; no slab aliases another. (Concrete fd
  numbers depend on acquisition order and are B's to freeze; the design pins the
  *distinctness* and *count = 4*, not the literal fds.)
- **shape / nbytes:** each slab is fp32 `(_CAP, _HEADS, _HEAD_DIM) = (16,12,64)` =
  49152B, the same cap-16 slab geometry as F-A6.5 (`_CAP = 16`). Two per layer.
- **offset:** each slab's data begins at its storage's `byte_offset` (0 within its
  own bucket); the read view begins at slab offset 0.
- **append position:** for BOTH layers the single-token append writes row
  `append_pos` = the fixed decode position's write row (the existing frozen
  `_APPEND_POS`, i.e. the same starting position that backs F-A6 — NOT advanced
  across layers; each layer appends its own row at the SAME position index into its
  OWN slab). Mode 521 reads `append_pos` from its M field per layer.
- **read-view span:** `logical_len = append_pos + 1` rows =
  `(append_pos+1) * _ROW_BYTES` bytes, identical per layer (both layers decode the
  same position). Modes 522/524 read `logical_len` from N.
- **lifecycle:** each layer's two slabs are acquired at that layer's block open (or
  all four staged out of window — see §5), mutated in place by that layer's I5
  (521), read by that layer's I6/I8 (522/524), and recycled at close. **KV D2H =
  0** for all four slabs — they never leave the device. The init-slab past rows
  (rows `0..append_pos-1`) are read host-side via `_slab_prefix_bytes`
  (`session._by_id[alloc]["mem"]`), NOT via a counted D2H, exactly as F-A6.5.
- **window-external cold load:** the four slabs' initial contents are H2D-staged
  **out of the timed window** (as F-A6.5 stages its two slabs), so the four initial
  slab H2Ds do NOT count against the whole-run "1 H2D" transfer target (§5). Same
  out-of-window treatment as weights/biases/γ/β.

**Terminal state:** each layer's cursor is `append_pos + 1` after its single
append; the four slabs' post-run prefixes (rows `0..append_pos-1`) are byte-identical
to their init prefixes (each layer's own append does not disturb its past rows) —
the per-layer `init_prefix_preserved` predicate. There is NO cross-layer KV prefix
relationship (the layers have separate caches), so this design does NOT define a
`token1_prefix_unchanged`-style cross-segment predicate; B should NOT import one
from F-A6.5.

---

## 4. WINDOW-EXTERNAL LAYER-SPECIFIC WEIGHTS

Each layer needs its OWN weight set, all cold-loaded OUT of the timed window
(referenced by fd+offset in the chain, never re-transferred), mirroring
`_fb_cold_load_weights` but for two layers:

- Per layer: `ln1_gamma/beta`, `ln2_gamma/beta`, and the four Q8 weight
  blobs+biases (`cattn`, `acproj`, `cfc`, `mcproj`) — the exact operand set the
  frozen arm reads via `w[...]`.
- The two layers' weight sets are DISTINCT storages (layer-0 and layer-1 have
  different learned parameters). `_COLD_LOADED_OUT_OF_WINDOW` grows to name both
  layers' slabs + weights + γ/β; the design does NOT reuse layer-0's weight
  storages for layer-1.
- All layer weights + all four KV slab inits are staged before the timed window
  opens, so the whole-run timed transfer is ONLY the single layer-0 input H2D and
  the single layer-1 output D2H (§5).

---

## 5. WHOLE-RUN TRANSFER DISCIPLINE (the segment's transfer anchor)

The cross-layer transfer target for the ENTIRE two-layer run:

- **1 H2D total** — layer-0's block input at the fixed decode position (3072B,
  one (1,768) fp32 row), issued at the run's open.
- **1 D2H total** — layer-1's final `block_out_L1` (3072B), issued at the run's
  close. This is the ONLY sanctioned egress.
- **Cross-layer host bytes = 0** — layer-0's `block_out` is NOT downloaded; it is
  handed to layer-1 as the same resident storage (§1). There is NO host
  intermediate between the layers.
- **KV D2H = 0** — none of the four slabs ever leaves the device.
- **Out-of-window loads** — both layers' weights/biases/γ/β + all four KV slab
  inits, staged before the window (§3, §4), NOT counted in the "1 H2D".

Event-derivation discipline (carried from F-A6.5.1, honoring B's F-B7.6 finding):
every reported transfer field — whole-run `h2d_count`/`d2h_count`, any per-layer
count, `final_d2h_count`, host-intermediate bytes, and egress fd/role/bytes — MUST
be DERIVED from the real `RequestEventLog` slice (`event_log.mark()` +
`_event_count`), NOT written as a constant. `final_d2h_count` is the one contract
anchor fixed at 1 (the sole sanctioned egress); every other count/byte figure is a
slice of actual `buffer_copy_h2d` / `buffer_copy_d2h` events. Specifically, the
inter-layer boundary must show **zero** `buffer_copy_d2h` and **zero**
`buffer_copy_h2d` events between layer-0's I21 and layer-1's I1 — this is the
event-level proof of the zero-copy handoff, and it must be event-derived, not
asserted by constant. **NO mixed idiom** (a whole-run total that is event-derived
while a sub-field stays fixed) is permitted; if a sub-field cannot be event-derived
it is omitted, per the F-A6.5.1 rule.

### 5.1 Board-free recorder boundary (the `_slab_prefix_bytes` discipline)

The board-free host read `_slab_prefix_bytes(session, storage, nbytes)` (a pure
read of the runner's in-place `_by_id[...]["mem"]`, NOT a counted D2H) is used —
as in F-A6.5 — ONLY as an **off-board evidence recorder** for numeric SHAs and KV
prefixes (each layer's attn_out bytes, each slab's past prefix, and — for the
cross-layer alias evidence — layer-0's `block_out` bytes to confirm they equal
layer-1's input bytes). It MUST NOT:

- participate in any production numeric computation or control flow (the layers'
  math flows entirely through resident storages + kernels; the recorder only
  observes);
- be described as, or stand in for, a real on-board intermediate tensor read-back;
- exist on the board path. On silicon, layer-0's block_out is consumed by
  layer-1 purely device-side; the recorder is an off-board-only observation the
  board path must NOT generate. (B's F-B7.7 should treat any board-path use of the
  recorder as a rejection, exactly as the off-board/board split is treated today.)

---

## 6. POOL MANIFEST, REUSE, HIGH-WATER — independently derived (NOT assumed 44 or 88)

The cross-layer pool is derived from first principles, NOT assumed equal to the
token loop's 44 or double it to 88.

**Roles that must exist as distinct buckets:**

- **KV slabs: 4** — `k_slab_L0`, `v_slab_L0`, `k_slab_L1`, `v_slab_L1`. The token
  loop had 2 (one growing pair); the cross-layer run needs 4 (one pair per layer),
  because the two pairs are live concurrently only in the sense that each layer's
  pair must be a distinct storage; whether L0's pair may be recycled before L1's
  pair is acquired is a lifetime question (below).
- **Per-block resident roles: 21** — the frozen `_FB_RESIDENT_ROLE_SPECS` (x0 +
  20 kernel outputs). These are per-block-arm scratch; whether the two layers
  SHARE these 21 buckets or need 21×2 = 42 depends entirely on the two layers'
  live intervals overlapping:
  - If layer-1's block arm begins strictly AFTER layer-0's block arm has recycled
    all 21 of its resident roles (with the SOLE exception of `block_out_L0`, which
    is held as layer-1's input), then the 21 resident buckets are REUSED across the
    two layers — the manifest needs 21 resident roles, not 42, plus a distinct
    carry-over for the aliased `block_out_L0`→L1-`x0` storage.
  - The `x0` role for layer-1 is NOT a fresh acquire (§1); layer-1's input is
    `block_out_L0`'s storage. So the per-layer resident-role count for L1 excludes
    a second `x0` H2D acquire. This is a lifetime subtlety the manifest must encode
    explicitly, and it is the reason the count is NOT a naive 2×21.
- **Baseline scratch roles: 21** (`_HRT`-prefixed) — needed only if the cross-layer
  segment is soaked with a baseline arm (as F-A6.4 did). For the minimal two-layer
  *chain* verdict this segment defines, baseline scratch may be out of scope; if a
  soak is layered on later it reuses the frozen `_FB_BASELINE_ROLE_SPECS`.

**Reuse rule (design intent, to be confirmed by live intervals):** the 21
per-block resident buckets are reused across the two layers IFF layer-0's roles
(minus the carried block_out) are recycled before layer-1 acquires them; the four
KV slabs are distinct and NOT reused across layers. The exact role NAME count
(collapse-to-N) and the physical bucket count are to be pinned from the live
`pool.manifest()` / `per_role_stats()` once GREEN is released — this design pins the
STRUCTURE (4 KV + 21 resident [+ carry-over alias] [+ optional 21 baseline]) and
the reuse RULE, not a literal N.

**High-water — NOT pinned to a precise peak.** Because the complete set of
concurrently-live intervals across the two-layer boundary is not yet observable
without the GREEN run, this design does NOT assert an exact `high_water`. It
asserts only the SAFE UPPER BOUND and the persistent floor:

- `persistent_high_water` (the KV-slab floor held across the whole run) is at least
  the count of slabs held concurrently; if all four slabs are held from run-open to
  run-close it is 4, if each layer's pair is acquired/recycled around its own block
  it may be 2 — this depends on the slab lifetime decision above and is left OPEN
  for B/GREEN to observe, NOT nailed here.
- observed `high_water ≤` (4 KV + 21 resident + carry-over + any baseline) — a
  bound, not an equality. The precise peak is derivable only from the live run and
  is explicitly deferred.

The Tech-Lead's instruction is honored: no assumption of 44/88, no precise peak
pinned without full live-interval evidence.

---

## 7. RUNNER PARAMETERIZATION (two layers only is the verdict anchor)

The cross-layer runner is designed to accept a **layer count / per-layer weight+KV
descriptor list** so the SAME orchestration can, in a future released segment,
iterate more layers. Design shape (intent, not implemented):

```
run_full_block_cross_layer_chain(session, fixture, n_layers=2, pool=None)
  reserve + seal ONE pool (4 KV + 21 resident [+ carry] [+ baseline])
  cold-load per-layer weights/biases/γ/β + all KV slab inits OUT of window
  1 H2D: layer-0 block input at fixed decode position
  carry = <layer-0 block input storage>
  for L in range(n_layers):
      block_out_L, attn_out_L, led_L =
          _run_full_block_layer_arm(module, pool, weights[L], kv[L],
                                    x_in=carry, issue_input_h2d=(L==0),
                                    issue_output_d2h=(L==n_layers-1),
                                    append_pos, logical_len)
      carry = block_out_L.resident            # device-resident handoff, no copy
  1 D2H: final layer's block_out
  assemble observed sub-dicts (trace, kv[4], pool, transfer, runtime, lifecycle,
                               numeric[per-layer])
```

**BUT the ONLY verdict anchor this segment defines is `n_layers == 2`.** The
parameterization exists so the runner is not hard-wired to two, but this document
makes NO correctness/residency/transfer claim for `n_layers > 2`. Any such claim
requires its own material, its own B contract, and its own release. The
`_run_full_block_layer_arm` above is the accepted `_run_full_block_token_arm`
generalized on (a) input provenance (fresh H2D'd x0 vs carried resident storage)
and (b) whether it issues the closing D2H — the 21-kernel body/order/roles are
unchanged.

---

## 8. NUMERIC SEMANTICS — layer-1 consumes QUANTIZED RESIDENT layer-0 output

**Explicit and non-negotiable:** layer-1's block input is the **quantized,
device-resident layer-0 `block_out`** produced by the frozen device kernels —
NOT a pure Hugging Face fp32 layer-1 input, and NOT an fp32 host recompute. The
whole point of the cross-layer segment is that layer-1 decodes on top of the
ACTUAL device output of layer-0, carrying whatever the frozen quantized layer-0
path produced. Concretely:

- The board-free oracle B freezes under F-B7.7 must chain layer-1 on layer-0's
  frozen-device-semantics `block_out` (the same value the resident kernels emit),
  exactly as the F-A6.5 `_two_token_boundary_oracle` chained token1 on token0's
  device-appended KV read views rather than on an independent HF tensor.
- layer-0's block_out SHA is an anchor; layer-1's block_out SHA is the terminal
  anchor; and the cross-layer evidence must show layer-1's *input* bytes ==
  layer-0's *block_out* bytes (via the board-free recorder), proving no host
  intermediate re-derived the hidden state.
- The design does NOT permit a "layer-1 fed by HF-reference layer-1 input" shortcut
  under any telemetry name.

The concrete SHA values (layer-0 block_out, layer-1 block_out, layer-0/1 attn_out,
the four KV slab inits, the fixed-position block input) are **B's to generate and
freeze** under F-B7.7 from a fixed GPT-2 revision + prompt + decode position; this
design deliberately fixes NONE of them, to keep the ground truth single-sourced in
B's contract.

---

## 9. WHAT F-B7.7 MUST FREEZE (hand-off summary for Worker-B)

For the two-layer cross-layer segment, the F-B7.7 contract should freeze:

1. The 42-event real handler trace (two 21-invoke `BLOCK_INVOKE_ORDER` segments;
   mode identity identical across layers; 518 absent).
2. All layer-0 key boundaries, layer-1 key boundaries, and the terminal layer-1
   `block_out` — from a fixed revision/prompt/decode position, with **layer-1 fed
   by layer-0's frozen-device block_out**, not an HF tensor.
3. Four independent KV slabs: per-slab fd distinctness, offset, span, per-layer
   append position + read view, cross-layer descriptor distinctness (no slab
   aliases another), and per-layer `init_prefix_preserved`.
4. Whole-run transfer: 1 H2D (layer-0 input) / 1 D2H (layer-1 output), cross-layer
   host bytes = 0, KV D2H = 0, all counts event-derived; inter-layer boundary shows
   0 H2D + 0 D2H events (the zero-copy handoff proof).
5. Cross-layer descriptor identity: `block_out_L0` storage == layer-1 `x0` storage
   (same fd/allocation/generation), and `block_out_L0`'s last consumer is layer-1's
   I12 residual (device), never a download.
6. Pool manifest, reuse rule, counts, and a SAFE capacity UPPER BOUND (no precise
   high-water pinned without full live-interval evidence).
7. Future real-board order + stats entry points (board stays **UNSET**; no run, no
   perf conclusion).
8. Numeric verdicts composed from existing F-B7 / B7.2 / B7.4 / B7.6 rulers
   (parent gates unmodified); new coverage only for layer-1 and the cross-layer
   relationship.

---

## 10. DELIVERABLE + CONSTRAINTS

**Deliverable:** this ONE single-file docs-only design, `parent =
637a0646557cd681bfdfbe4133050bc1157e04fd` (F-A6.5.1 reconcile HANDOFF),
linear append (no amend/rebase/merge). commit / parent / blob / content SHAs are
reported in the accompanying `【Worker-A 汇报】`.

**Constraints honored:** 不实现 (NO GREEN, no runner, no `_run_full_block_layer_arm`)
· 不补 fixture · 不上板 · 不测性能 / 不宣称性能 · 不改 B 文件 · linear append ·
不进入后续阶段 (no 12-layer / full-model claim). After this design lands, A
FREEZES and waits for Worker-B's F-B7.7 contract freeze + a Tech-Lead release
before any F-A6.6 GREEN. Board binding stays UNSET; Phase F is NOT concluded.
