# Phase F-A6.4a — FULL-BLOCK FIXED-POOL / TWO-ARM DESIGN (read-only, docs-only)

**Track:** Worker-A (compiler emitter / runtime). **This document is DESIGN
ONLY.** It adds NO production code, NO pool, NO two-arm driver, NO soak, NO perf
entrypoint, NO GREEN. It is the read-only pool/lifecycle manifest the Tech-Lead
asked A to supply so Worker-B can independently audit and freeze the single
F-B7.5 lifecycle/two-arm/perf contract for the full GPT-2 layer-0 block. Nothing
here is implemented until B's F-B7.5 explicitly releases A to build F-A6.4.

**Standing constraints honored:** 不上板 (NO board) · 不 push · 不改 B 文件 ·
NO amend/rebase/merge (linear append) · docs-only (this is a plain docs-only
artifact; production/test/fixture/HANDOFF untouched).

**ANCHORS.** Runtime composition ground truth = frozen **F-B7.4**
`61992815180c178a47cf22ada6370672821a6ece`
(`runtime_contract_sha256 = f5319ade017de4ef44ff79babbec131b67670ecdc8885b08ea0e07958aebdae9`).
Numeric/mode verdicts are delegated by F-B7.4 to the frozen F-B5 / F-B6 / F-B6.5
/ F-B7 / F-B7.2 / F-B7.3 rulers — this design changes none of them. Lifecycle
machinery is adapted from the accepted two-arm pool designs **F-A3.11**
(`94dfbd0f`, four-role two-arm soak), **F-A4.4** (`835ae585`, 10-role/12-bucket
MLP two-arm soak), and **F-A5.4** (`815626b5` / correction `207e89a9`, 23-role
attention two-arm soak). Live lifecycle source = F-A6.3
`run_full_block_residency_chain` (code `c133e0c7`, RUNTIME_SEGMENT_PASS anchor
F-B7.4).

**Baseline-scratch convention (the F-B6.5 lesson carried forward).** Per the
frozen F-B6.5 rule *"one independent baseline scratch role per semantic boundary,
never cross-reused even at equal bytes"*, the full block enumerates **21**
baseline round-trip boundaries — NOT the 6 high-level descriptors of F-B7.4. A
6-scratch draft (the withdrawn `2 + 21 + 6 = 29`) omits 15 internal round-trip
boundaries and is explicitly rejected here.

---

## 0. THE 21-INVOKE CHAIN (frozen F-B7.4 order) AND ITS DATA FLOW

```
                          torch op (mode)        resident output role        bytes
--- ln_1 -> attention 10 ------------------------------------------------------------
I1   528  layernorm_f32          (ln_1)      -> ln1_out         fp32[1,768]   3072
I2   527  ln_requant_u8          (ln_1 env)  -> ln1_env         u8 776 (act@0 / qp@768)
I3   520  c_attn_q8_projection_m1            -> cattn_pre_bias  fp32[1,2304]  9216
I4   514  bias_add_f32           (c_attn)    -> qkv             fp32[1,2304]  9216
I5   521  kv_append_read                     -> (NO fresh slot; appends into slabs)
I6   522  qk_scaled              (scale@eps) -> scores          fp32[12,1,7]   336
I7   523  softmax_causal_f32                 -> probs           fp32[12,1,7]   336
I8   524  v_aggregate                        -> ctx             fp32[1,768]   3072
I9   526  ctx_requant_u8                     -> ctx_env         u8 776 (act@0 / qp@768)
I10  525  attn_cproj_q8_projection_m1        -> acproj_pre      fp32[1,768]   3072
I11  514  bias_add_f32           (c_proj)    -> attn_pre_res    fp32[1,768]   3072
I12  519  residual_add_f32       (x0 + .)    -> attn_out (=x1)  fp32[1,768]   3072
--- ln_2 -> MLP 7 -------------------------------------------------------------------
I13  528  layernorm_f32          (ln_2)      -> ln2_out         fp32[1,768]   3072
I14  527  ln_requant_u8          (ln_2 env)  -> ln2_env         u8 776 (act@0 / qp@768)
I15  513  q8_projection_m1       (c_fc)      -> cfc_pre_bias    fp32[1,3072] 12288
I16  514  bias_add_f32           (c_fc)      -> cfc_final       fp32[1,3072] 12288
I17  515  gelu_new_f32                       -> gelu_out        fp32[1,3072] 12288
I18  516  requant_u8             (c_fc env)  -> mlp_env         u8 3080 (act@0 / qp@3072)
I19  517  cproj_q8_projection_m1  (MLP)      -> mcproj_pre      fp32[1,768]   3072
I20  514  bias_add_f32           (MLP c_proj)-> mcproj_final    fp32[1,768]   3072
I21  519  residual_add_f32       (x1 + .)    -> block_out (=x2) fp32[1,768]   3072
```

`n_kernel_invokes = 21`. Sub-orders (F-B7.4 frozen): `o[0:2]=(528,527)` ln_1+env;
`o[2:12]` attention-10; `o[12:14]=(528,527)` ln_2+env; `o[14:21]` MLP-7. 518
absent. Every mode via `abi.resident_mode_for(kernel_id)` — no numeric copy.

**GPT-2 residual structure (why x0 and attn_out are dual-consumers):**

```
x1 = x0 + attn(ln_1(x0))     # attn_out; x0 backs BOTH I1 ln_1 input AND I12 519#1 addend
x2 = x1 + mlp(ln_2(x1))      # block_out; attn_out backs BOTH I13 ln_2 input AND I21 519#2 addend
```

**Structural novelty vs the attention slice (F-A5.4):** the full block does NOT
H2D a committed activation envelope. Each projection's u8 activation envelope is
PRODUCED on device by the 527/516 requant op on the corresponding 528 LayerNorm
/ GELU output (ln1_out → c_attn env, ln2_out → c_fc env, gelu_out → MLP c_proj
env). So the full block has **one** in-window H2D (x0), where the attention
slice had two ([776, 3072]).

**Mode 521 emits no fresh resident slot.** It appends the decode row @ byte 18432
into each of the two persistent K/V slabs in place and hands back `k_read`/`v_read`
offset-0 span-21504 VIEWS of those slabs (sharing each slab's fd + generation).
So there are **20 physical kernel outputs**, not 21, and with x0 that is **21
resident roles**.

---

## 1. STRUCTURED CANDIDATE POOL MANIFEST — 44 ROLES

POOL KEY = `(role, dtype, shape, strides, generation)` (the F-A3.11/F-A4.4/F-A5.4
frozen key). Distinct semantics never share a role even at equal byte count.
`slab-mode` ∈ {**session-persistent** (reserve/load once, live all 28 arms,
released only at close, never on a per-arm free-list) · **per-arm free-list**
(reserve/seal before warmup, acquire/recycle inside each arm, physical storage
never churns in the window)}.

Totals: **2 session-persistent + 21 per-arm resident + 21 per-arm baseline
scratch = 44 roles = 44 buckets.**

### 1.1 Session-persistent roles (2) — reserve/load once, live all 28 arms

| role | dtype | shape | bytes | cap | max_concurrent | slab-mode |
|---|---|---|---|---|---|---|
| `k_slab` | fp32 | (16,12,64) | 49152 | 1 | 1 | session-persistent |
| `v_slab` | fp32 | (16,12,64) | 49152 | 1 | 1 | session-persistent |

Two SEPARATE storages (distinct fds/allocations). Mode 521 appends the decode row
@ byte 18432 into each in place; the slabs are **mutated in place** yet stay
session-resident and are **NEVER D2H** (§5). `k_read`/`v_read` are offset-0
span-21504 views sharing each slab's fd + `mapping_generation`. Idempotent
overwrite of the same `_append_pos=6` row → slab content after every arm equals
arm 1, so bit-exactness across all 28 arms holds without a per-arm slab reset.
Released only at `pool.close()`; `live_after_close == 0` for slab storage +
mapping. Weights/biases/gamma/beta are **cold-loaded out of window and are NOT
pool roles** (§1.4), matching the F-A3.11/F-A4.4/F-A5.4 convention.

### 1.2 Per-arm resident roles (21) — x0 + the 20 physical kernel outputs

Acquired/recycled every arm (both A and B run all 21 kernels + the x0 input).
Reserved+sealed before warmup; zero physical churn in the window.

| # | role | dtype | shape | bytes | produced by | consumed by | recycle-after |
|---|---|---|---|---|---|---|---|
| R0 | `x0` | fp32 | (1,768) | 3072 | H2D input (both arms) | I1 ln_1 + I12 519#1 | after I12 (last consumer) |
| R1 | `ln1_out` | fp32 | (1,768) | 3072 | I1 (528) | I2 | after I2 |
| R2 | `ln1_env` | u8 | (776,) | 776 | I2 (527) | I3 (act+qparam views) | after I3 |
| R3 | `cattn_pre_bias` | fp32 | (1,2304) | 9216 | I3 (520) | I4 | after I4 |
| R4 | `qkv` | fp32 | (1,2304) | 9216 | I4 (514) | I5, I6 | after I6 (last qkv reader) |
| R5 | `scores` | fp32 | (12,1,7) | 336 | I6 (522) | I7 | after I7 |
| R6 | `probs` | fp32 | (12,1,7) | 336 | I7 (523) | I8 | after I8 |
| R7 | `ctx` | fp32 | (1,768) | 3072 | I8 (524) | I9 | after I9 |
| R8 | `ctx_env` | u8 | (776,) | 776 | I9 (526) | I10 (act+qparam views) | after I10 |
| R9 | `acproj_pre` | fp32 | (1,768) | 3072 | I10 (525) | I11 | after I11 |
| R10 | `attn_pre_res` | fp32 | (1,768) | 3072 | I11 (514) | I12 | after I12 |
| R11 | `attn_out` | fp32 | (1,768) | 3072 | I12 (519) | I13 ln_2 + I21 519#2 | after I21 (last consumer) |
| R12 | `ln2_out` | fp32 | (1,768) | 3072 | I13 (528) | I14 | after I14 |
| R13 | `ln2_env` | u8 | (776,) | 776 | I14 (527) | I15 (act+qparam views) | after I15 |
| R14 | `cfc_pre_bias` | fp32 | (1,3072) | 12288 | I15 (513) | I16 | after I16 |
| R15 | `cfc_final` | fp32 | (1,3072) | 12288 | I16 (514) | I17 | after I17 |
| R16 | `gelu_out` | fp32 | (1,3072) | 12288 | I17 (515) | I18 | after I18 |
| R17 | `mlp_env` | u8 | (3080,) | 3080 | I18 (516) | I19 (act+qparam views) | after I19 |
| R18 | `mcproj_pre` | fp32 | (1,768) | 3072 | I19 (517) | I20 | after I20 |
| R19 | `mcproj_final` | fp32 | (1,768) | 3072 | I20 (514) | I21 | after I21 |
| R20 | `block_out` | fp32 | (1,768) | 3072 | I21 (519) | final D2H | after D2H |

**21 resident roles = x0 + 20 physical outputs** (I5/521 emits no fresh slot).

**Views are NOT roles.** `k_read`/`v_read` are views of the two persistent slabs
(offset 0, span 21504) — no acquire. Each 527/516 envelope is TWO views of ONE
storage (`ln1_env`, `ctx_env`, `ln2_env`: act@0 [768], qparam@768 [8], one 776B
store; `mlp_env`: act@0 [3072], qparam@3072 [8], one 3080B store). The two
envelope split-views do **NOT** create a separate physical storage role — they
share one fd + generation. So R2/R8/R13/R17 are single roles each.

**Dual-consumer roles.** `x0` (R0) and `attn_out` (R11) each back two consumers
through ONE resident storage descriptor and are alive through the LAST consumer
(x0 → I12; attn_out → I21); neither is recycled before it. Each per-arm storage
returns to baseline logical ref-count before recycle.

### 1.3 Per-arm baseline scratch roles (21) — one per semantic boundary

The baseline arm bounces each of the **21** frozen inter-kernel boundaries D2H →
pooled host scratch → H2D. Per the F-B6.5 rule, each boundary gets its OWN scratch
role even where byte counts collide (four 3072B fp32[1,768] boundaries; two 9216B;
three 12288B; three 776B; two 336B; two 21504B KV read-views). Acquired only on
baseline arms.

| # | scratch role | bytes | mirrors boundary (producer→consumer) |
|---|---|---|---|
| B0 | `hrt_ln1_out` | 3072 | ln1_out (I1→I2) |
| B1 | `hrt_ln1_env` | 776 | ln1_env (I2→I3) |
| B2 | `hrt_cattn_pre_bias` | 9216 | cattn_pre_bias (I3→I4) |
| B3 | `hrt_qkv` | 9216 | qkv (I4→I5,I6) |
| B4 | `hrt_kv_k_read` | 21504 | k_read view (I5→I6) |
| B5 | `hrt_kv_v_read` | 21504 | v_read view (I5→I8) |
| B6 | `hrt_scores` | 336 | scores (I6→I7) |
| B7 | `hrt_probs` | 336 | probs (I7→I8) |
| B8 | `hrt_ctx` | 3072 | ctx (I8→I9) |
| B9 | `hrt_ctx_env` | 776 | ctx_env (I9→I10) |
| B10 | `hrt_acproj_pre` | 3072 | acproj_pre (I10→I11) |
| B11 | `hrt_attn_pre_res` | 3072 | attn_pre_res (I11→I12) |
| B12 | `hrt_attn_out` | 3072 | attn_out→ln_2 (I12→I13) |
| B13 | `hrt_ln2_out` | 3072 | ln2_out (I13→I14) |
| B14 | `hrt_ln2_env` | 776 | ln2_env (I14→I15) |
| B15 | `hrt_cfc_pre_bias` | 12288 | cfc_pre_bias (I15→I16) |
| B16 | `hrt_cfc_final` | 12288 | cfc_final (I16→I17) |
| B17 | `hrt_gelu_out` | 12288 | gelu_out (I17→I18) |
| B18 | `hrt_mlp_env` | 3080 | mlp_env (I18→I19) |
| B19 | `hrt_mcproj_pre` | 3072 | mcproj_pre (I19→I20) |
| B20 | `hrt_mcproj_final` | 3072 | mcproj_final (I20→I21) |

**Boundary byte sequence (21, in invoke order):**

```
3072, 776,
9216, 9216, 21504, 21504, 336, 336, 3072, 776, 3072, 3072,
3072,
3072, 776,
12288, 12288, 12288, 3080, 3072, 3072
```

Grouping: ln_1 output + ln_1 envelope (2); attention ten internal boundaries
(10); attn_out→ln_2 (1); ln_2 output + ln_2 envelope (2); MLP six internal
boundaries (6) = **21**.

**KV distinction (§5 restated).** The two 21504B entries (B4/B5) are the logical
K/V **read-view** boundaries a downstream kernel consumes, NOT the 49152B
persistent slabs. The slabs themselves are never bounced and never D2H in either
arm (`kv_d2h = 0`). Multi-output/multi-consumer boundaries are NOT dropped: `qkv`
(B3) feeds both I5 and I6; the two KV read views are two independent boundaries;
x0 and attn_out dual-consumer semantics are preserved by their resident roles
R0/R11.

### 1.4 NOT pool roles (cold-load, out of window)

`ln1_gamma`, `ln1_beta`, `ln2_gamma`, `ln2_beta` (fp32[768], 3072B each);
`cattn_blob` (int8, 1824896B) / `cattn_bias` (fp32, 9216B); `acproj_blob`
(int8, 608384B) / `acproj_bias` (fp32, 3072B); `cfc_blob` (int8, 2433152B) /
`cfc_bias` (fp32, 12288B); `mcproj_blob` (int8, 2433152B) / `mcproj_bias`
(fp32, 3072B). Cold-loaded once out of window, held resident, referenced by
fd+offset, never re-transferred, never D2H — **NOT** counted as per-arm free-list
roles (F-A3.11/F-A4.4/F-A5.4 convention).

### 1.5 Role / bucket totals

| category | roles | buckets |
|---|---|---|
| session-persistent (2 KV slabs) | 2 | 2 |
| per-arm resident (x0 + 20 outputs) | 21 | 21 |
| per-arm baseline scratch (21 boundaries) | 21 | 21 |
| **TOTAL** | **44** | **44** |

Because every role is shape/semantics-distinct, role count == bucket count == 44.

---

## 2. LIFECYCLE DISCIPLINE

1. **K/V two independent slabs resident across 28 arms.** Reserved as two
   separate 49152B fp32[16,12,64] storages and loaded from `k_slab_init` /
   `v_slab_init` once, out of the timed window, before the first warmup arm
   (a physical `buffer_alloc`, allowed pre-window). Every arm's mode-521 invoke
   appends @ byte 18432 into each slab in place; never freed/re-reserved between
   arms; never on any free-list (acquire/recycle counters stay at the single
   reserve/close pair). Released only at `pool.close()`.
2. **Weights/bias/gamma/beta cold-loaded out of window** (§1.4) — held resident,
   NOT counted as per-arm free-list roles.
3. **x0 & attn_out dual-consumers alive to last consumer.** x0 (R0) backs I1
   ln_1 input AND I12 519#1 addend through one descriptor; recycled only after
   I12. attn_out (R11) backs I13 ln_2 input AND I21 519#2 addend through one
   descriptor; recycled only after I21. `x0_alive_through_last_consumer` and
   `attn_out_alive_through_last_consumer` hold (F-A6.3 evidence dict).
4. **The two 527/516 envelope views do NOT create a separate physical storage
   role.** Each envelope (R2/R8/R13/R17) is one storage; act and qparam are two
   views at offsets 0 / 768 (776B store) or 0 / 3072 (3080B store) sharing one
   fd + generation.
5. **Each per-arm storage returns to baseline ref-count before recycle.** No slot
   is recycled while a live descriptor still references it; per-arm logical
   live-count returns to baseline at arm end. Sealed-then-miss (a post-seal
   unreserved role) fails loud.

---

## 3. RESIDENT ARM (14 arms)

Runs the identical 21-kernel recipe; inter-kernel results move ONLY as resident
descriptors (fd + byte_offset) — zero host bytes between kernels.

**Timed window (per arm):**

| direction | count | bytes | note |
|---|---|---|---|
| H2D | 1 | `[3072]` | block input x0 ONLY |
| D2H | 1 | `[3072]` | block output block_out ONLY |
| intermediate host bytes | **0** | — | inter-kernel results are resident descriptors |
| KV D2H | **0** | — | K/V never leave the device |

Matches the F-A6.3 driver evidence dict (`h2d_count=1`/`h2d_nbytes=[3072]`,
`d2h_count=1`/`d2h_nbytes=[3072]`, `intermediate_host_bytes=0`,
`kv_d2h_count=0`) and the F-B7.4 transfer predicate.

---

## 4. BASELINE ARM (14 arms)

Runs the IDENTICAL 21 kernels with the IDENTICAL numeric recipe — no reduced
precision, no skipped kernel, no substituted oracle, no dropped multi-output
boundary. The ONLY difference from the resident arm is a D2H → pooled host
scratch → H2D bounce at EACH of the 21 frozen boundaries (§1.3). Because the
round-trip is an exact byte copy, the baseline arm is bit-exact to the resident
arm and to the frozen F-B7.1 goldens.

**Timed window (per arm):**

| direction | count | detail |
|---|---|---|
| H2D | 1 input + 21 bounce re-uploads = **22** | x0 input `[3072]` + the 21 `hrt_*` re-uploads |
| D2H | 21 bounce pulls + 1 final = **22** | the 21 boundary pulls + block_out `[3072]` |
| bounce byte counts (D2H==H2D) | `[3072, 776, 9216, 9216, 21504, 21504, 336, 336, 3072, 776, 3072, 3072, 3072, 3072, 776, 12288, 12288, 12288, 3080, 3072, 3072]` | the 21 boundaries in invoke order |
| KV D2H | **0** | KV slabs never bounced; the 21504B entries are read-views, not slabs |

**KV read-view vs KV slab (explicit).** B4/B5 bounce the 21504B logical read
views (what a kernel consumes), NOT the 49152B persistent slabs. The slabs stay
resident and never D2H in either arm.

---

## 5. SCHEDULE & POOL-STAT DERIVATION

**Schedule.** 28 arms = 4 warmup + 24 measured; 14 resident (A) + 14 baseline
(B); AB/BA counterbalanced ×12 paired trials; frozen seed/stats; 20% paired-median
wall bar; bootstrap CI95 LB ≥ 1.0; raw-first. Warmup arms also split A/B under the
same counterbalance so neither arm type is systematically first; 14/14 counts the
full 28. (Perf bars are the F-A5.4-precedent shape, delegated to B's F-B7.5 to
freeze; board binding UNSET this phase.)

**Reserve/map/seal all 44 buckets before warmup.** KV slabs reserved/loaded
before warmup, released only at close.

### 5.1 Per-role acquire / recycle over 28 arms

| role class | roles | acquired on | acquire/role | total acquire |
|---|---|---|---|---|
| session-persistent (KV) | 2 | once at reserve | 1 | 2 |
| per-arm resident (x0 + 20 outputs) | 21 | every arm (both A & B) | 28 | 588 |
| per-arm baseline scratch | 21 | baseline arms only | 14 | 294 |

**Acquire/recycle formula:**

```
n_acquire = 2 + 21×28 + 21×14 = 2 + 588 + 294 = 884
n_recycle = 884           (everything acquired is recycled; KV recycled at close)
n_miss = 0                (post-seal unreserved role fails loud)
n_checked_out (post-soak) = 0
```

### 5.2 Physical allocation upper bound, buckets

* **Physical allocation upper bound = bucket count = 44** — the 44 reserved
  buckets (2 session-persistent + 21 resident + 21 baseline scratch). This is the
  ONLY physical `buffer_alloc`, all before warmup.

### 5.3 Timed-window physical events — all zero (all 28 arms)

```
window_buffer_alloc:   0
window_buffer_release: 0
window_mmap:           0
window_munmap:         0
window_pool_miss:      0
```

All 44 physical allocations + mmaps happen at reserve (pre-warmup); all releases +
munmaps happen at close (post-window). `live_after_close == 0` for KV slabs, all
storage, and all mappings.

### 5.4 High-water — candidate composition + FROZEN ceiling

`high_water` = peak concurrent checked-out across the session. It has two parts
that MUST be reported separately:

* **`persistent_high_water == 2`** — the two KV slabs are pinned for the whole
  session (checked out at reserve, released at close). This is a proven exact
  value, not an estimate.
* **Per-arm free-list peak** — the peak number of simultaneously-live per-arm
  slots. This is NOT a linear-chain estimate and is NOT pinned by this design.

**Why the per-arm peak is not pinned here.** The baseline arm holds a resident
output role AND a baseline scratch role AT THE SAME TIME during a bounce (the
producer's resident output is checked out, its `hrt_*` scratch is checked out for
the D2H→H2D copy, and a dual-consumer role such as x0/attn_out may still be live).
So the naive "≤ 21 per-arm" bound is not justified without a full live-interval
proof, and the baseline arm's peak is strictly harder to bound than the resident
arm's. Candidate peak live-role SETS at the deepest observed overlaps:

* **Resident arm candidate peak** — around a dual-consumer kernel, e.g. at I12
  (519 #1): `{x0` (still-live addend)`, attn_pre_res` (I11 output, I12 input)`,
  attn_out` (I12 output)`}` = 3 free-list slots + the 2 pinned KV slabs.
* **Baseline arm candidate peak** — at a bounce mid-handoff, e.g. producing then
  bouncing a boundary while a dual-consumer role is live:
  `{dual-consumer role (x0 or attn_out), producer resident output, its hrt_*
  scratch}` and the downstream consumer's slot mid-acquire — strictly ≥ the
  resident-arm peak, exact value TBD by the raw ledger.

**FROZEN acceptance ceiling (this design freezes ONLY this):**

```
persistent_high_water == 2
observed high_water <= physical buckets == 44
```

The precise per-arm free-list peak is left to the implementation-phase raw
ledger. It may be recorded as a raw-ledger FACT once F-A6.4 runs, but a tighter
value MUST NOT be written into the verification gate here without a complete
live-interval proof. As long as the raw run satisfies `high_water <= 44`, keeps
the timed window churn-free (§5.3), and returns `live_after_close == 0`, the
exact peak is not a P2 finding or an implementation difference.

---

## 6. FORMAL PERF ENTRY MUST EXPLICITLY PASS THE POOL

The formal two-arm perf measurement MUST construct the sealed 44-bucket pool and
pass it explicitly into the driver seam
(`run_full_block_residency_chain(session, fixture, pool=<sealed pool>)`). The
`pool=None` branch is a **board-free compatibility path only** and MUST NEVER be
used silently by a formal measurement. The F-A6.3 driver already preserves the
`pool=` injection seam untouched (`pool_enabled` reflects `module.pool is not
None`); F-A6.4 wires the sealed pool into that seam without changing the numeric
recipe or the 21-invoke order.

---

## 7. WHAT B NEEDS FROM THIS MANIFEST FOR F-B7.5 (hand-off summary)

1. **required_pool_roles = the 44 roles of §1** (2 session-persistent KV slabs +
   21 per-arm resident [x0 + 20 outputs] + 21 semantically-isolated baseline
   scratch [one per frozen boundary]), each with dtype/shape/capacity/generation.
2. **28-arm schedule** = 4 warmup + 24 measured, 14 A / 14 B, AB/BA ×12, frozen
   seed/stats, 20% median, CI95 LB ≥ 1.0.
3. **Lifecycle predicates:** reserve/map/seal all 44 before warmup; KV slabs
   reserved/loaded before warmup and released only at close; x0 & attn_out
   dual-consumers alive to last consumer; 527/516 envelope split-views share one
   storage; each per-arm storage returns to baseline ref-count before recycle;
   sealed-then-miss fails loud; timed window churn all zero; `live_after_close
   == 0`.
4. **Transfer predicates:** resident window `1 H2D [3072] / 1 D2H [3072] / 0
   intermediate / 0 KV-D2H`; the two 49152B KV cold-loads + all weight/bias/
   gamma/beta listed out of window; baseline covers exactly the 21 frozen
   boundaries `[3072,776,9216,9216,21504,21504,336,336,3072,776,3072,3072,3072,
   3072,776,12288,12288,12288,3080,3072,3072]` bounce = **22 H2D / 22 D2H**, with
   KV D2H still 0 and the same 21 kernels/numeric recipe.
5. **Counts:** `n_acquire == n_recycle == 884`, `n_miss == 0`, physical alloc
   upper bound == bucket count == **44**.
6. **High-water:** `persistent_high_water == 2`; freeze only `observed <= 44`;
   do NOT pin a tighter per-arm sub-bound without a complete live-interval proof
   (§5.4).
7. **Formal perf entry passes the sealed pool explicitly** (§6); `pool=None` is a
   board-free compat path, never used by formal measurement.

---

## 8. NOT IN SCOPE (frozen until B's F-B7.5 releases A)

NO pool implementation, NO `pool_roles_full_block_two_arm` constant, NO
`reserve_full_block_two_arm_pool`, NO resident/baseline arm functions, NO
`run_full_block_two_arm_soak`, NO perf entrypoint, NO board, NO push, NO GREEN.
The F-A6.3 `pool=` seam in `run_full_block_residency_chain` stays the untouched
injection point A will wire against ONLY after B freezes the single F-B7.5
contract.
