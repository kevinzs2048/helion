# Phase F-A5.4a — fixed-pool / lifecycle DESIGN (read-only, docs-only)

**Track:** Worker-A (compiler emitter / runtime). **This document is design
only.** It adds NO production code, no pool, no two-arm driver, no perf
entrypoint. It is the read-only pool/lifecycle manifest the Tech-Lead asked A to
supply so that Worker-B can freeze the single F-B6.5 lifecycle/board-driver/perf
contract FIRST. Nothing here is implemented until B's F-B6.5 explicitly releases
A to build F-A5.4.

**Standing constraints honored:** 不上板 (no board) · 不 push · 不改 B 文件 ·
no amend/rebase/merge (linear append) · code/docs separation restored at F-A5.4
(this is a plain docs-only artifact, unlike the F-A5.3 code+HANDOFF co-commit).

**Anchors.** Numeric/mode ground truth = F-B6 freeze
`72a8edb78dd0023310fbc1b64e7c62b6648a1229`. Lifecycle machinery derived from the
accepted two-arm pool designs F-A3.11 (`94dfbd0f`, four-role two-arm soak) and
F-A4.4 (`835ae585`, 10-role/12-bucket MLP two-arm soak). Live lifecycle source =
F-A5.3 `run_attention_residency_chain` (code `281e162a`, SEGMENT_PASS at F-B6.4
`9a8feb84`).

---

## 0. The ten-invoke chain (frozen F-B6 order) and its data flow

```
K1  520 c_attn Q8 proj    cattn_act_u8 + cattn_blob + cattn_qparam -> cattn_pre_bias fp32[1,2304]
K2  514 c_attn bias-add   cattn_pre_bias + cattn_bias              -> qkv           fp32[1,2304]
K3  521 KV append+read    qkv(k,v split) -> append row @18432 into K slab & V slab IN PLACE;
                          k_read / v_read are slab VIEWS (offset 0, span 21504) -- no fresh alloc
K4  522 QK^T * scale      qkv(q heads) + k_read                    -> scores        fp32[12,1,7]
K5  523 causal softmax    scores                                   -> probs         fp32[12,1,7]
K6  524 V-aggregate       probs + v_read                           -> ctx           fp32[1,768]
K7  526 ctx requant       ctx                                      -> ctx_envelope  u8[776] (act++azp++ascale)
K8  525 attn c_proj proj  ctx_act_u8 + cproj_blob + ctx_qparam     -> cproj_pre_bias fp32[1,768]
K9  514 c_proj bias-add   cproj_pre_bias + cproj_bias              -> attn_pre_res   fp32[1,768]
K10 519 residual-add      residual_in + attn_pre_res               -> attn_out       fp32[1,768]  (sole final D2H)
```

Ten inter-kernel boundaries flow to a downstream kernel (these are exactly the
ten F-B6-frozen intermediate boundaries, and exactly the ten baseline round-trip
points in §3):

```
1 cattn_pre_bias (K1->K2)     6 probs           (K5->K6)
2 qkv            (K2->K3,K4)  7 ctx             (K6->K7)
3 kv_k_read      (K3->K4)     8 ctx_envelope    (K7->K8)
4 kv_v_read      (K3->K6)     9 cproj_pre_bias  (K8->K9)
5 scores         (K4->K5)    10 attn_pre_res    (K9->K10)
```

`attn_out` (K10) is the final output D2H, not an "intermediate"; it round-trips
in both arms. Mode 521 produces NO fresh output slot — it appends in place and
hands back slab views — so there are nine resident output roles, not ten.

---

## 1. Structured pool manifest — per role

Pool key = `(role, dtype, shape, strides, generation)` (the F-A3.11/F-A4.4
frozen key). Distinct semantics never share a role even at equal byte count.
`slab-mode` is one of: **session-persistent** (reserve/load once, live the whole
28-arm session, never on a per-arm free-list, released only at close) or
**per-arm free-list** (reserve/seal before warmup, acquire/recycle inside each
arm, physical storage never churns in the window).

### 1.1 Session-persistent roles (reserve+load ONCE, live all 28 arms)

| role | dtype | shape | bytes | cap | slab-mode | resident uses | baseline uses | acquire | recycle |
|---|---|---|---|---|---|---|---|---|---|
| `kv_k_slab` | fp32 | (16,12,64) | 49152 | 1 | session-persistent | 14 | 14 | at session reserve | at session close |
| `kv_v_slab` | fp32 | (16,12,64) | 49152 | 1 | session-persistent | 14 | 14 | at session reserve | at session close |
| `cattn_blob` | int8 | (1824896,) | 1824896 | 1 | session-persistent (weight) | 14 | 14 | at session reserve | at session close |
| `cattn_bias` | fp32 | (2304,) | 9216 | 1 | session-persistent (weight) | 14 | 14 | at session reserve | at session close |
| `cproj_blob` | int8 | (608384,) | 608384 | 1 | session-persistent (weight) | 14 | 14 | at session reserve | at session close |
| `cproj_bias` | fp32 | (768,) | 3072 | 1 | session-persistent (weight) | 14 | 14 | at session reserve | at session close |

The two KV slabs are the novel piece: unlike the MLP weights they are **mutated
in place** (mode 521 appends the decode row @ byte 18432 each arm) yet stay
session-resident and are **never D2H** (§5). They are two SEPARATE storages
(distinct fds/allocations), exactly as F-A5.3 proved (fds 504/505, distinct
allocation ids, 49152B each).

### 1.2 Per-arm free-list roles — resident outputs (K1,K2,K4..K10)

Nine kernels emit a fresh resident output; mode 521 (K3) emits none. Plus the
per-arm activation-envelope H2D input. All reserved+sealed before warmup;
acquire/recycle inside each arm; zero physical churn in the window.

| role | dtype | shape | bytes | cap | produced by | consumed by | acquire | recycle |
|---|---|---|---|---|---|---|---|---|
| `cattn_activation_envelope` | uint8 | (776,) | 776 | 1 | H2D input (both arms) | K1 | arm start | after K1 reads |
| `cattn_pre_bias` | fp32 | (1,2304) | 9216 | 1 | K1 (520) | K2 | before K1 | after K2 |
| `qkv` | fp32 | (1,2304) | 9216 | 1 | K2 (514) | K3,K4 | before K2 | after K4 (last qkv reader) |
| `scores` | fp32 | (12,1,7) | 336 | 1 | K4 (522) | K5 | before K4 | after K5 |
| `probs` | fp32 | (12,1,7) | 336 | 1 | K5 (523) | K6 | before K5 | after K6 |
| `ctx` | fp32 | (1,768) | 3072 | 1 | K6 (524) | K7 | before K6 | after K7 |
| `ctx_requant_envelope` | uint8 | (776,) | 776 | 1 | K7 (526) | K8 | before K7 | after K8 |
| `cproj_pre_bias` | fp32 | (1,768) | 3072 | 1 | K8 (525) | K9 | before K8 | after K9 |
| `attn_pre_res` | fp32 | (1,768) | 3072 | 1 | K9 (514) | K10 | before K9 | after K10 |
| `attn_out` | fp32 | (1,768) | 3072 | 1 | K10 (519) | final D2H | before K10 | after D2H |

Notes on aliases that are NOT roles: `kv_k_read`/`kv_v_read` are VIEWS of the two
session-persistent slabs (offset 0, span 21504), not pooled slots — no acquire.
`ctx_act`/`ctx_qparam` are two VIEWS of the one `ctx_requant_envelope` slot
(offsets 0 / 768). `cattn_act`/`cattn_qparam` are two VIEWS of the one
`cattn_activation_envelope` slot. Views never acquire a slot.

### 1.3 Per-arm free-list roles — baseline scratch (semantic isolation)

The baseline arm bounces each of the ten inter-kernel boundaries D2H → pooled
host scratch → H2D. Per the frozen "different semantics never cross-reuse even
at equal bytes" rule, each of the ten boundaries gets its OWN scratch role, even
where byte counts collide (e.g. `qkv`/`cattn_pre_bias` both 9216B; the four
768-wide fp32 boundaries all 3072B). Ten scratch roles:

| scratch role | dtype | shape | bytes | mirrors boundary |
|---|---|---|---|---|
| `hrt_cattn_pre_bias` | fp32 | (1,2304) | 9216 | 1 cattn_pre_bias |
| `hrt_qkv` | fp32 | (1,2304) | 9216 | 2 qkv |
| `hrt_kv_k_read` | fp32 | (7,12,64) | 21504 | 3 kv_k_read |
| `hrt_kv_v_read` | fp32 | (7,12,64) | 21504 | 4 kv_v_read |
| `hrt_scores` | fp32 | (12,1,7) | 336 | 5 scores |
| `hrt_probs` | fp32 | (12,1,7) | 336 | 6 probs |
| `hrt_ctx` | fp32 | (1,768) | 3072 | 7 ctx |
| `hrt_ctx_envelope` | uint8 | (776,) | 776 | 8 ctx_envelope |
| `hrt_cproj_pre_bias` | fp32 | (1,768) | 3072 | 9 cproj_pre_bias |
| `hrt_attn_pre_res` | fp32 | (1,768) | 3072 | 10 attn_pre_res |

### 1.4 Role / bucket totals and max concurrent checkout

| category | roles | buckets |
|---|---|---|
| session-persistent (KV slabs + weights/biases) | 6 | 6 |
| per-arm resident (envelope in + 9 kernel outputs) | 10 | 10 |
| per-arm baseline scratch (10 isolated boundaries) | 10 | 10 |
| **total** | **26** | **26** |

Because every role is shape/semantics-distinct, role count == bucket count == 26
(no `host_roundtrip_temp` shape-multiplexing as in F-A4.4 — here each bounce is
its own named role, which is stronger isolation).

**Max concurrent checked-out (per-arm free-list only; session-persistent slots
are held for the whole session and counted separately):** the peak live
resident free-list slots occurs when a producer's output and its consumer's
output are simultaneously checked out plus the still-live upstream input. Walking
the resident arm, the deepest overlap is at K4 (522): `qkv` (still needed by K4)
+ `scores` (K4 output) are both out, with `cattn_pre_bias` already recycled after
K2. Peak resident-arm concurrent free-list checkout = **2**. The baseline arm
adds one live `hrt_*` scratch slot during each bounce (acquired, filled, read,
recycled within the boundary), so baseline peak = **3** (upstream output +
its hrt bounce + downstream output mid-handoff). Session-persistent slots (6) are
not "checked out" in the free-list sense — they are pinned. So:

* resident-arm high-water (free-list) = **2**
* baseline-arm high-water (free-list) = **3**
* session-persistent pinned (not churning) = **6** (2 KV slabs + 4 weight/bias)

---

## 2. K/V slabs as two independent session-persistent roles

Mandated shape (matches F-A5.3 proof + F-B6 `kv_slab_descriptor`
49152/18432/separate_storage):

1. **reserve/load before warmup.** `kv_k_slab` and `kv_v_slab` are reserved as
   two SEPARATE 49152B fp32[16,12,64] storages and loaded from
   `k_slab_init`/`v_slab_init` ONCE, out of the timed window, before the first
   warmup arm. This is a physical `buffer_alloc` (allowed — pre-window).
2. **live the whole 28-arm session.** Every arm's mode-521 invoke appends the
   decode row @ byte 18432 into each slab IN PLACE; the slabs are never freed or
   re-reserved between arms. `k_read`/`v_read` are offset-0 span-21504 VIEWS that
   share each slab's fd + `mapping_generation`.
3. **never enter per-arm recycle.** The two slab roles are NOT on any free-list;
   acquire/recycle counters for them stay 0 across all 28 arms. They cannot be
   handed to another role.
4. **released only at close.** `pool.close()` releases both slabs (and the four
   weight/bias roles); `live_after_close` for slab storage + mapping == 0.

Per-arm append semantics note for B's gate: because each arm appends at the same
fixed `_APPEND_POS=6`, the slab CONTENT after each arm is identical to arm 1
(idempotent overwrite of row 6), so bit-exactness across all 28 arms holds
without a per-arm slab reset. The slab is persistent storage, not per-arm state.

---

## 3. Resident output roles vs baseline scratch roles

**Resident arm output roles (9):** `cattn_pre_bias`, `qkv`, `scores`, `probs`,
`ctx`, `ctx_requant_envelope`, `cproj_pre_bias`, `attn_pre_res`, `attn_out`.
(K3/521 emits no fresh output — it appends into the two persistent slabs and
returns slab views.) Inter-kernel results move ONLY as resident descriptors
(fd + byte_offset) — zero host bytes between kernels.

**Baseline arm scratch roles (10):** the ten `hrt_*` roles of §1.3, one per
frozen F-B6 intermediate boundary. The baseline runs the SAME ten kernels with
the SAME numeric recipe; it only inserts a D2H→pooled-host-scratch→H2D bounce at
each of the ten boundaries. It does NOT weaken the computation (no reduced
precision, no skipped kernel, no substituted oracle) — it is byte-exact to the
resident arm because the round-trip is an exact byte copy.

**Semantic isolation rule (explicit):** a boundary's bounce scratch is bound to
that boundary's role only. Even though `hrt_ctx`, `hrt_cproj_pre_bias`,
`hrt_attn_pre_res` are all fp32[1,768]/3072B, and `hrt_cattn_pre_bias`/`hrt_qkv`
are both fp32[1,2304]/9216B, they are DISTINCT roles and must never cross-reuse a
free-list slot. This is the F-B4.8 lesson (incomplete role coverage) carried
forward with maximum granularity.

---

## 4. Precise counts under the frozen 28-arm schedule (4 warmup + 24 measured)

Schedule = the frozen F-B5.3/F-B6 shape: **28 arms = 4 warmup + 24 measured**,
AB/BA counterbalanced, **14 resident (A) + 14 baseline (B)**, same seed/stats,
20% median bar, CI95 LB ≥ 1.0. (Warmup arms also split A/B under the same
counterbalance so neither arm type is systematically first; 14/14 counts the
full 28.)

### 4.1 Per-role acquire / recycle over 28 arms

Session-persistent (acquire once at reserve, recycle once at close):

| role | acquire | recycle |
|---|---|---|
| `kv_k_slab`, `kv_v_slab`, `cattn_blob`, `cattn_bias`, `cproj_blob`, `cproj_bias` | 1 each | 1 each (at close) |

Per-arm resident free-list roles — acquired every arm (both A and B run all ten
kernels), so 28 each:

| role | acquire | recycle |
|---|---|---|
| `cattn_activation_envelope` | 28 | 28 |
| `cattn_pre_bias` | 28 | 28 |
| `qkv` | 28 | 28 |
| `scores` | 28 | 28 |
| `probs` | 28 | 28 |
| `ctx` | 28 | 28 |
| `ctx_requant_envelope` | 28 | 28 |
| `cproj_pre_bias` | 28 | 28 |
| `attn_pre_res` | 28 | 28 |
| `attn_out` | 28 | 28 |

Baseline scratch roles — acquired only on the 14 baseline arms, 14 each:

| role | acquire | recycle |
|---|---|---|
| each `hrt_*` (10 roles) | 14 | 14 |

**Totals:** resident free-list acquire = 10 roles × 28 = **280**; baseline
scratch acquire = 10 roles × 14 = **140**; session-persistent = **6**. Grand
`n_acquire` = **426**, `n_recycle` = **426** (everything acquired is recycled;
session-persistent recycled at close). `n_miss` = **0** (post-seal unreserved
role fails loud). `n_checked_out` post-soak = **0**.

### 4.2 Physical allocation upper bound, buckets, high-water

* **physical allocation upper bound = 26** — the 26 reserved buckets (6
  session-persistent + 10 resident free-list + 10 baseline scratch). This is the
  ONLY physical `buffer_alloc`, all BEFORE warmup.
* **bucket count = 26** (§1.4).
* **pool high-water = the peak concurrent checkout across the whole session.**
  Combining §1.4: baseline free-list peak 3 + the concurrently-pinned nature of
  session-persistent slots means the reported `high_water` (free-list peak
  checkout, the F-A3.11 definition) = **3**. (Session-persistent slots are pinned
  for the session; they are not counted in the free-list high-water, matching the
  F-A3.11/F-A4.4 convention where weights/slabs are held resident, not
  free-listed.)

### 4.3 Timed-window physical events — ALL zero

Inside the armed window (after seal, before close), for every one of the 28 arms:

```
window_buffer_alloc:   0
window_buffer_release: 0
window_mmap:           0
window_munmap:         0
window_pool_miss:      0
```

All 26 physical allocations + all mmaps happen at reserve (pre-warmup); all
releases + munmaps happen at close (post-window). `live_after_close == 0` for
storage and mapping (KV slabs, weights, and all free-list buckets zeroed).

---

## 5. Transfer ledger — resident vs baseline (H2D / D2H)

### 5.1 Out of window (single-column, NOT timed)

Cold-loaded ONCE at reserve, out of the window, counted separately:

| item | dtype/shape | bytes | direction |
|---|---|---|---|
| `kv_k_slab` cold-load | fp32[16,12,64] | 49152 | H2D (once) |
| `kv_v_slab` cold-load | fp32[16,12,64] | 49152 | H2D (once) |
| `cattn_blob` / `cattn_bias` | int8 / fp32 | 1824896 / 9216 | H2D (once) |
| `cproj_blob` / `cproj_bias` | int8 / fp32 | 608384 / 3072 | H2D (once) |

The **two 49152B K/V cold-loads are listed OUT of the window** and are never
re-transferred. They are session setup, not per-arm traffic.

### 5.2 Resident arm — timed window (per arm, ×14)

| direction | count | bytes | note |
|---|---|---|---|
| H2D | 2 | `[776, 3072]` | c_attn activation envelope + residual_in |
| D2H | 1 | `[3072]` | attn_out only |
| intermediate host bytes | **0** | — | inter-kernel results move as resident descriptors |
| **KV D2H** | **0** | — | K/V never leave the device, ever |

This exactly matches F-B6.1 (`2 H2D [776,3072] / 1 D2H [3072] / 0 intermediate /
0 KV-D2H`) and the F-A5.3 measured ledger.

### 5.3 Baseline arm — timed window (per arm, ×14)

The baseline bounces exactly the ten frozen F-B6 intermediate boundaries D2H →
pooled host scratch → H2D, PLUS the same 2 input H2D / 1 output D2H:

| direction | count | detail |
|---|---|---|
| H2D | 2 inputs + 10 bounce re-uploads = **12** | inputs `[776,3072]` + ten `hrt_*` re-uploads |
| D2H | 10 bounce pulls + 1 final = **11** | ten boundary pulls + attn_out |
| bounce byte counts (D2H==H2D) | `[9216, 9216, 21504, 21504, 336, 336, 3072, 776, 3072, 3072]` | the ten boundaries in order |
| **KV D2H** | **0** | KV slabs are NEVER bounced — mode 521 residency holds in BOTH arms |

Critical: the baseline does NOT bounce the K/V slabs. The `kv_k_read`/`kv_v_read`
boundaries it round-trips are the 21504B logical read VIEWS (what a kernel
consumes), not the 49152B persistent slabs — the slabs themselves stay resident
and never D2H in either arm. The baseline runs the identical ten kernels with the
identical numeric recipe; the only difference from resident is the host bounce at
the ten boundaries, so it is bit-exact to the resident arm and to the frozen
golden. It does NOT weaken computation.

---

## 6. What B needs from this manifest for F-B6.5 (hand-off summary)

1. **REQUIRED_POOL_ROLES = the 26 roles of §1** (6 session-persistent incl. the
   two independent KV slabs + 10 resident free-list + 10 semantically-isolated
   baseline scratch), each with dtype/shape/capacity/generation and the max
   concurrent (free-list high-water 3; session-persistent pinned 6).
2. **28-arm schedule** = 4 warmup + 24 measured, 14 A / 14 B, AB/BA, frozen
   seed/stats, 20% median, CI95 LB ≥ 1.0.
3. **Lifecycle predicates:** reserve+map+seal all 26 buckets before warmup; KV
   slabs reserved/loaded before warmup and released only at close; seal-then-miss
   fails loud; timed window has zero alloc/release/map/unmap/miss; per-arm logical
   live-count returns to baseline; `live_after_close == 0` for KV slabs + all
   storage + all mappings.
4. **Transfer predicates:** resident window `2 H2D [776,3072] / 1 D2H [3072] / 0
   intermediate / 0 KV-D2H` (== F-B6.1); the two 49152B KV cold-loads listed out
   of window; baseline covers exactly the ten frozen boundaries
   `[9216,9216,21504,21504,336,336,3072,776,3072,3072]` bounce with KV D2H still
   0 and the same ten kernels/numeric recipe.
5. **Counts:** `n_acquire == n_recycle == 426`, `n_miss == 0`, physical alloc
   upper bound == bucket count == 26, high-water == 3.

## 7. NOT in scope (frozen until B's F-B6.5 releases A)

No pool implementation, no `POOL_ROLES_ATTN_TWO_ARM` constant, no
`reserve_attn_two_arm_pool`, no resident/baseline arm functions, no
`run_attention_two_arm_soak`, no perf entrypoint, no board, no push. The F-A5.3
`pool=` seam in `run_attention_residency_chain` stays the untouched injection
point A will wire against ONLY after B freezes the single F-B6.5 contract.




