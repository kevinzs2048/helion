# Phase F-A6.5a — TWO-TOKEN DECODE TOKEN-LOOP DESIGN (read-only, docs-only)

**Track:** Worker-A (compiler emitter / runtime). **This document is DESIGN
ONLY.** It adds NO production code, NO token-loop driver, NO fixture, NO test, NO
perf entrypoint, NO GREEN. It is the read-only token-loop residency manifest the
Tech-Lead released A to supply so Worker-B can independently draft and freeze the
single F-B7.6 two-token ground-truth/judge contract. Nothing here is implemented
until B's F-B7.6 single-value contract freezes AND the Tech-Lead again releases A
to build F-A6.5 GREEN.

**Standing constraints honored:** 不上板 (NO board) · 不测性能 / 不宣称性能
(NO perf) · 不 push · 不改 B 文件 · NO amend/rebase/merge (linear append from
`d86ca04b`) · docs-only (F-A6.4 production/test/HANDOFF and every prior artifact
untouched).

**ANCHORS.**
- Lifecycle / two-arm / pool ground truth = frozen **F-B7.5**
  `7b88b0dc7aa68a399a02828f30b316ce253c24b1` (companion `4da60ad3...`), which
  RELEASED and, via B's **F-A6.4 `LIFECYCLE_SEGMENT_PASS`**
  `472c77e8d875ca8145a854ff32a8da05272a423a`, formally FROZE the single-token
  44-role fixed pool + 28-arm two-arm + board-free lifecycle segment.
- Runtime composition ground truth = frozen **F-B7.4** `61992815...`
  (`runtime_contract_sha256 = f5319ade...`); numeric/mode verdicts are delegated
  by F-B7.4 to the frozen F-B5 / F-B6 / F-B6.5 / F-B7 / F-B7.2 / F-B7.3 rulers —
  this design changes none of them.
- Single-token live lifecycle source = F-A6.3 `run_full_block_residency_chain`
  (code `c133e0c7`, RUNTIME_SEGMENT_PASS anchor F-B7.4) and the accepted F-A6.4
  soak driver additions (code `5a197b57`, HANDOFF `d86ca04b`). This design
  extends that ONE frozen block over **two consecutive decode positions** sharing
  one KV cache; it introduces NO new mode, NO new kernel, NO new pool role.

---

## 0. SCOPE AND WHAT THIS IS NOT

**Scope.** A single GPT-2 **layer-0** full block, run for **two consecutive
decode tokens** over the SAME resident session: token *t0* at the existing
starting decode position, token *t1* strictly at the next position. Both tokens
reuse the existing checkpoint / prompt / starting decode position that already
back the frozen F-A6 fixtures; *t1* is `start_pos + 1` and nothing else.

**This is still a single-layer thin-slice, NOT a full-model token/s.** A real
GPT-2 forward runs 12 layers per token; this design exercises layer 0 only. No
end-to-end latency, throughput, or token/s claim is made or implied here. The
two-token loop's sole purpose is to prove **KV-cache residency across a decode
step** — the append/read cache mechanics and the pool/transfer discipline holding
across a token boundary — board-free.

**Not a chained residual.** In GPT-2 decode the layer-0 block output of position
*p* is NOT the layer-0 input of position *p+1*. Each position independently
enters layer 0 with its own hidden vector; the ONLY state carried across the two
tokens is the KV cache (the two persistent slabs). Therefore `x0_t1` is an
independent block input, **not** `block_out_t0`. Any design that feeds
`block_out_t0` into token *t1* is explicitly rejected here.

---

## 1. THE 42-EVENT TRACE (two frozen 21-invoke passes)

Each token runs the **frozen F-B7.4 21-invoke order**, byte-for-byte the same as
F-A6.3 / F-A6.4:

```
per-token order (frozen):
  528,527, 520,514,521,522,523,524,526,525,514,519,   # ln_1 -> attention 10
  528,527, 513,514,515,516,517,514,519                # ln_2 -> MLP 7
```

- `n_kernel_invokes_per_token = 21`; **`total_trace = 42`** for the two-token
  loop. `518` is absent in BOTH tokens.
- Sub-orders per token unchanged: `o[0:2]=(528,527)` ln_1+env; `o[2:12]`
  attention-10 (with 521 at position I5); `o[12:14]=(528,527)` ln_2+env;
  `o[14:21]` MLP-7. Every mode via `abi.resident_mode_for(kernel_id)` — no
  numeric copy.
- The two per-token sub-traces are IDENTICAL in mode sequence; they differ ONLY
  in operand material (`x0_t0` vs `x0_t1`) and in the KV `append_pos` /
  read-view span the 521/522/524 invokes see (§3). The judge must confirm the
  42-event trace is exactly `frozen_21 ++ frozen_21`, not a re-ordered or fused
  variant.

**Dual-consumer structure holds within each token** (unchanged from F-A6.3/6.4):

```
x1_t = x0_t + attn(ln_1(x0_t))     # attn_out_t; x0_t backs BOTH I1 ln_1 input AND I12 519#1 addend
x2_t = x1_t + mlp(ln_2(x1_t))      # block_out_t; attn_out_t backs BOTH I13 ln_2 input AND I21 519#2 addend
```

Each token's `x0_t` is held to its own I12; each token's `attn_out_t` is held to
its own I21. Neither dual-consumer descriptor survives past its token's I21.

---

## 2. KV SLAB IDENTITY ACROSS THE TOKEN BOUNDARY

The two persistent KV slabs are the ONLY device state that crosses the token
boundary. Frozen invariants for the loop:

- **Two independent slabs**, `k_slab` and `v_slab`, each `fp32 (16,12,64)` =
  `_SLAB_BYTES = 49152` bytes, `cap = _CAP = 16` rows, `row = _ROW_ELEMS = 768`
  elems = `_ROW_BYTES = 3072` bytes. K and V are SEPARATE storages (separate fd,
  separate allocation) and never alias.
- **Cross-token identity.** Across *t0* and *t1* each slab keeps the **same fd,
  the same allocation_id, and the same mapping_generation.** The loop performs no
  re-alloc, no re-map, no copy-to-a-second-slab, and no re-load between tokens.
  The judge must compare the slab descriptors captured after *t0*'s 521 against
  those captured after *t1*'s 521 and require fd / allocation_id /
  mapping_generation all equal.
- **The pool holds exactly two KV buckets for the whole loop, not four.** The KV
  slabs are acquired ONCE, out of window, before *t0*, and recycled ONCE at
  close, after *t1*. There is no per-token KV acquire/recycle.

---

## 3. APPEND / READ-VIEW GROWTH (single-step per token)

Mode 521 (`kv_append_read`, I5 of each token) appends the token's decode row into
each slab in place and returns offset-0 read VIEWS whose span equals the effective
prefix length. The starting decode position is `_APPEND_POS = 6`
(`_LOGICAL_LEN = _APPEND_POS + 1 = 7`), matching the frozen F-A6.4 fixture.

| | token *t0* | token *t1* |
|---|---|---|
| `append_pos` | 6 | **7** (single +1 step) |
| new-row byte range, per slab | `[18432, 21504)` (= `6*3072` .. `7*3072`) | `[21504, 24576)` (= `7*3072` .. `8*3072`) |
| effective length after append | 7 rows | 8 rows |
| read-view span, per slab | `21504` (= `7*3072`) | `24576` (= `8*3072`) |
| read-view byte range, per slab | `[0, 21504)` | `[0, 24576)` |

- `append_pos` advances **exactly once per token** (6 → 7). No token appends more
  than one row; no token skips a position. Both positions (6, 7) are `< cap = 16`,
  so the loop never touches the cap boundary and never wraps.
- The read-view span **grows with the effective length** (21504 → 24576). The
  read view is a VIEW of the live slab (offset 0, growing span), sharing the
  slab's fd + generation — never a fresh D2H, never a copy.
- The scores/probs shapes track the growing key length: `scores`/`probs` are
  `fp32[12, 1, T]` with `T = effective_length` = 7 for *t0*, **8 for *t1***.
  (This is the ONE per-token shape that changes; §5 records its bytes.)

---

## 4. KV UPDATE CRITERIA (the token-boundary judge A proposes to B)

A proposes the following relational KV-update predicates for F-B7.6 to freeze
(B derives the byte-level truth independently; A only defines the shape):

1. **Old prefix unchanged.** After *t1*'s 521, slab bytes `[0, 21504)` (rows
   0..6, i.e. the init prefix rows 0..5 PLUS *t0*'s appended row 6) are
   byte-identical to their value after *t0*'s 521. The append of row 7 mutates
   ONLY bytes `[21504, 24576)` in each slab.
2. **New-row position + byte range explicit.** *t0* writes row 6 → per-slab
   `[18432, 21504)`; *t1* writes row 7 → per-slab `[21504, 24576)`. The written
   range is exactly one `_ROW_BYTES = 3072`-byte row, at
   `append_pos * _ROW_BYTES`, in each slab.
3. **K / V separation.** The K new-row write lands in `k_slab` only and the V
   new-row write in `v_slab` only; neither write crosses into the other slab, and
   the two writes are to distinct fds.
4. **No whole-slab return to host between tokens.** Across the entire loop
   `kv_d2h_count == 0`: the slabs are never D2H'd, not at the token boundary and
   not at *t1*'s read. The growing read-view is a device-side view; the host sees
   the KV contents at no point. (The board-free oracle may compute the expected
   slab bytes for the judge, but a host oracle recompute is NOT device read-back
   evidence — B's contract must keep those roles distinct.)

---

## 5. POOL REUSE ACROSS TOKENS (44 roles, not 88)

The loop reuses the **single frozen F-A6.4 44-role pool** (2 session-persistent
KV + 21 per-arm resident + 21 baseline-scratch) — it is NOT duplicated into 88
roles for two tokens. The resident token-loop (single resident arm per token)
exercises the `2 KV + 21 resident` roles; the 21 baseline-scratch roles remain
part of the same sealed pool for the F-A6.4 two-arm harness and are simply unused
by the pure resident loop.

- **Per-token ordinary roles recycled after last consumer.** Within each token,
  each of the 21 resident roles (x0 + the 20 physical kernel outputs; 521 emits
  no slot) is acquired when its producer runs and recycled after its last
  consumer, exactly as in F-A6.4's resident arm. At each token's I21 the token's
  `x0` and `attn_out` have been recycled; `block_out` is recycled after its D2H.
- **KV + cold-loaded params resident across the loop.** The two KV slabs and the
  cold-loaded weights/biases + LN γ/β are acquired/loaded ONCE before *t0* and
  held across both tokens; they are recycled/released ONCE at close, after *t1*.
- **Reuse, not growth.** Because token *t1* re-acquires the SAME 21 resident
  buckets that *t0* released, the sealed pool sees no new physical buckets at the
  token boundary — `pool_miss == 0` and `buffer_alloc == 0` inside the two-token
  window, exactly as within a single F-A6.4 arm.

Expected pool counters over the loop (resident-only, single arm per token):
`n_acquire = n_recycle = 2 (KV, once) + 21 (resident) * 2 (tokens) = 44`;
`n_miss = 0`; `n_checked_out = 0` after close; `live_after_close = 0`. These
follow structurally from role reuse; the **exact high-water is left UNPINNED**
(see §7).

---

## 6. TRANSFER BUDGET (per token: 1 H2D in, 1 D2H out; intermediate 0)

Per token the ONLY host transfers are one block-input H2D and one block-output
D2H; everything between is device-resident:

| per token | H2D | D2H |
|---|---|---|
| *t0* | `x0_t0` — `_BLOCK_IN_BYTES = 3072` | `block_out_t0` — 3072 |
| *t1* | `x0_t1` — 3072 | `block_out_t1` — 3072 |

- **`host_intermediate_bytes == 0`** for the whole loop: across all 21 kernels of
  each token AND across the two KV updates, no inter-kernel boundary and no KV
  row is bounced through host. Each 527/516 activation envelope is PRODUCED on
  device (as in F-A6.3/6.4); the full block has exactly one in-window H2D per
  token (x0), never a committed-envelope upload.
- **`kv_d2h_count == 0`** for the whole loop (§4.4).
- Total over two tokens: `2` H2D (2 × 3072), `2` D2H (2 × 3072),
  `host_intermediate_bytes 0`, `kv_d2h 0`.
- Weights / biases / LN γ/β and the two initial KV slabs are cold-loaded ONCE,
  OUT of window, before *t0*; they are referenced by fd+offset thereafter and
  never re-transferred.

---

## 7. EXPECTED RAW LEDGER (live-intervals, descriptors, transfers)

The following is the SHAPE of the raw ledger a GREEN F-A6.5 would emit; concrete
SHAs are B's to freeze in F-B7.6, and the exact high-water is left to execution.

**Live intervals (persistent across the loop):**

| descriptor | acquired | released | crosses token boundary |
|---|---|---|---|
| `k_slab` | before *t0* (out of window) | at close (after *t1*) | YES — same fd/alloc/gen |
| `v_slab` | before *t0* (out of window) | at close (after *t1*) | YES — same fd/alloc/gen |
| cold params (weights/biases/γ/β) | before *t0* (out of window) | at close | YES — resident |

**Live intervals (per token, recycled within the token):** each of the 21
resident roles acquired at its producer, recycled after last consumer; `x0_t`
held to I12; `attn_out_t` held to I21; `block_out_t` recycled after its D2H. No
resident (non-KV, non-param) descriptor survives its token's I21.

**Per-token transfer ledger (both tokens identical in bytes except scores/probs
key length):**

```
h2d_nbytes            : [3072]          # x0_t
d2h_nbytes            : [3072]          # block_out_t
host_intermediate_bytes : 0
kv_d2h_count          : 0
invoke_count          : 21
invoke_order          : [528,527,520,514,521,522,523,524,526,525,514,519,528,527,513,514,515,516,517,514,519]
```

**Loop-level ledger:**

```
n_tokens              : 2
total_trace           : 42   (== frozen_21 ++ frozen_21)
append_pos_sequence   : [6, 7]                 # single +1 step
kv_read_span_bytes    : [21504, 24576]         # per slab, grows with prefix
kv_new_row_bytes      : [ [18432,21504), [21504,24576) ]   # per slab, per token
scores_probs_T        : [7, 8]                 # fp32[12,1,T] per token
h2d_total             : [3072, 3072]
d2h_total             : [3072, 3072]
host_intermediate_bytes : 0
kv_d2h_count          : 0
kv_slab_identity      : fd/allocation_id/mapping_generation EQUAL across t0,t1 (both slabs)
pool                  : n_acquire == n_recycle == 44 ; n_miss 0 ; checked_out 0 after close ; live_after_close 0 ; window buffer_alloc/release/mmap/munmap/pool_miss all 0
persistent_high_water : 2   (the two KV slabs; the only high-water value A proposes to freeze)
observed_high_water   : <= 44 (physical buckets) — EXACT VALUE UNPINNED, deferred to execution evidence
```

**High-water discipline (carried from F-A6.4a §5.4 / F-B6.5).** A pins ONLY
`persistent_high_water == 2` and observed `high_water <= 44` (physical bucket
count). The precise per-loop peak is a MEASURED fact to be recorded from the raw
ledger at GREEN time and reviewed by B; it is deliberately NOT pinned to a tighter
number in this design, so the ruler cannot bake in an unproven constant.

---

## 8. GOLDEN OUTPUTS (delegated, not asserted here)

Each token has its own strict-fp32 `block_out_t` (and `attn_out_t`, `ln1_out_t`,
`ln2_out_t`) computed by the SAME frozen strict-fp32 LayerNorm + relational
envelope + attention rulers (F-B7 / F-B7.2 / F-B7.3 / F-B7.4). *t0*'s boundaries
reuse the existing frozen single-token goldens where the material is identical
(`attn_out e2de6318`, `block_out 14dd915f` hold for the F-A6.4 fixture's position
6). *t1*'s boundaries are NEW single-values that **B derives independently** in
F-B7.6 from the checkpoint at position 7 with the grown KV prefix — A does NOT
assert them here. The judge for both tokens is byte-exact on int/u8 boundaries and
strict-fp32 tolerance on fp32 boundaries, unchanged from the frozen rulers.

---

## 9. CONVERGENCE / HANDOFF

Fixed order (Tech-Lead): **A delivers this design → B freezes the two-token ruler
(F-B7.6 single-value contract) → A implements F-A6.5 GREEN → B independently
verifies bit-exact / lifecycle → real-board correctness+perf only after board is
bound.** Phase F is NOT concluded. F-A6.5 GREEN is NOT released by this document;
A implements nothing until B's F-B7.6 freezes and the Tech-Lead re-releases.

**Deliverable of THIS step:** one single-file docs-only design commit, linearly
appended from `d86ca04b`, modifying no F-A6.4 code / test / HANDOFF and no prior
artifact. board binding stays `UNSET`; no board, no token-loop implementation, no
perf.
