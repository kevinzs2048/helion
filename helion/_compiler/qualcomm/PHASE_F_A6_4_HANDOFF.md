# Phase F-A6.4 HANDOFF — full-block fixed-pool + 28-arm two-arm soak (GREEN)

**Author:** Worker-A · **Role:** compiler emitter / runtime track
**Code-only anchor:** `5a197b57` · **This docs-only HANDOFF:** (see final report)
**Parent of code-only:** `75e3c6b1` (F-A6.4a READ-ONLY design, docs-only)
**Binds:** Worker-B F-B7.5 freeze `7b88b0dc7aa68a399a02828f30b316ce253c24b1`
(+ companion `4da60ad3...`) and the frozen F-A6.4a manifest (`75e3c6b1`).
**Status:** board-free GREEN. NO board, NO perf, NO PROMOTE. Phase F not concluded.

---

## 1. What this slice is

GREEN of the F-A6.4a design: run the **real 21-kernel GPT-2 layer-0 block** as the
two-arm perf schedule over **ONE sealed 44-role host-side pool**, board-free. This
is the full-block analogue of the accepted F-A5.4 attention-slice two-arm soak
(10-invoke, 23-role) — same lifecycle machinery, scaled to the full block
(21-invoke, 44-role). **No new native kernel**; this is a runtime/lifecycle layer
on top of the F-A6.3 dispatcher + F-A6.2 native LN + F-A5.x attention/MLP kernels.

The existing `run_full_block_residency_chain` is **unchanged**; all new code is
appended to `resident_full_block_driver.py`.

## 2. New public surface (resident_full_block_driver.py)

- `POOL_ROLES_FULL_BLOCK_TWO_ARM` — the 44 frozen roles, each bucket keyed
  `(role, dtype, shape)` at the EXACT `(dtype, shape)` its handler passes to
  `_acquire_output`. Split: **2** session-persistent KV slabs + **21** per-arm
  resident (x0 + the 20 physical kernel outputs; 521 emits no slot) + **21**
  per-arm baseline scratch (`hrt_` prefix; one per frozen boundary, no cross-role
  reuse even at equal bytes, per F-B6.5).
- `reserve_full_block_two_arm_pool(pool, count=1)` — the ONLY physical
  `buffer_alloc`, pre-seal.
- `_full_block_two_arm_schedule(n_arms)` — counterbalanced AB/BA (identical
  construction to F-B5.3 / F-A4.4 / F-A5.4).
- `_run_full_block_resident_arm(...)` — resident arm A (see §4).
- `_run_full_block_baseline_arm(...)` — baseline arm B (see §5).
- `run_full_block_two_arm_soak(session, fixture, n_arms=28)` — orchestration (§6).

## 3. The 44 frozen roles

| Group | Count | Roles |
|---|---|---|
| session-persistent KV | 2 | `k_slab`, `v_slab` — fp32 (16,12,64) = 49152B each |
| per-arm resident | 21 | `x0`, `ln1_out`, `ln1_env`, `cattn_pre_bias`, `qkv`, `scores`, `probs`, `ctx`, `ctx_env`, `acproj_pre`, `attn_pre_res`, `attn_out`, `ln2_out`, `ln2_env`, `cfc_pre_bias`, `cfc_final`, `gelu_out`, `mlp_env`, `mcproj_pre`, `mcproj_final`, `block_out` |
| per-arm baseline scratch | 21 | `hrt_` + {ln1_out, ln1_env, cattn_pre_bias, qkv, kv_k_read, kv_v_read, scores, probs, ctx, ctx_env, acproj_pre, attn_pre_res, attn_out, ln2_out, ln2_env, cfc_pre_bias, cfc_final, gelu_out, mlp_env, mcproj_pre, mcproj_final} |

Resident dtype/shape per role (== handler default): fp32 (1,768) for
x0/ln1_out/ctx/acproj_pre/attn_pre_res/attn_out/ln2_out/mcproj_pre/mcproj_final/
block_out; fp32 (1,2304) for cattn_pre_bias/qkv; fp32 (12,1,7) for scores/probs;
fp32 (1,3072) for cfc_pre_bias/cfc_final/gelu_out; uint8 (776,) for
ln1_env/ctx_env/ln2_env; uint8 (3080,) for mlp_env. Baseline `hrt_kv_k_read` /
`hrt_kv_v_read` are fp32 (7,12,64) = 21504B (the logical read VIEW, NOT the slab).

**Why the semantic role matters:** handler defaults COLLIDE (FINAL is used by
514×4 / 515 / 519×2; PRE_BIAS by 513 / 517; LN_OUT by 528×2; LN_REQUANT_ENVELOPE
by 527×2). The per-invoke one-shot `module.set_next_output_role(ROLE)` redirects
each output into its frozen bucket while the op still enters `__torch_dispatch__`;
without it the sealed pool would miss.

## 4. Resident arm (A) — the residency claim

Frozen 21-invoke order (528,527, 520,514,521,522,523,524,526,525,514,519,
528,527, 513,514,515,516,517,514,519); 518 absent.

- **1 H2D** (x0, 3072B) at window open; **1 D2H** (block_out, 3072B) at close.
- `host_intermediate_bytes == 0`; every inter-kernel boundary moves by fd+offset
  reference; each 527/516 activation envelope is PRODUCED on device.
- `kv_d2h_count == 0`; the two KV slabs stay resident, mutated in place by 521.
- **521 (I5) acquires no output slot** — it appends into the two independent
  49152B slabs and returns the K slab; k_read/v_read are offset-0 span-21504 slab
  VIEWS built after the invoke, sharing each slab's fd + generation.
- **Dual-consumer x0**: backs both the 528 #1 ln_1 input (I1) AND the 519 #1
  attention residual addend (I12); recycled only after I12.
- **Dual-consumer attn_out**: backs both the 528 #2 ln_2 input (I13) AND the
  519 #2 MLP residual addend (I21); recycled only after I21.

## 5. Baseline arm (B) — the honest A/B counterfactual

Same 21 kernels, same numeric recipe, but each of the 21 frozen boundaries is
bounced **D2H → its own `hrt_` scratch → H2D** (semantically isolated, no
cross-role reuse) → **22 H2D / 22 D2H**. The 21504B logical k_read/v_read VIEWS
round-trip (`bounce_read`) but the 49152B slabs themselves NEVER do
(`kv_d2h_count == 0`). x0 held to I12; the bounced attn_out scratch is
dual-consumer, held I12→I21. The byte round-trip is exact, so the baseline arm is
bit-exact vs the same golden.

## 6. run_full_block_two_arm_soak orchestration

reserve+seal (only physical alloc) → cold-load weights/biases + 2 LN γ/β out of
window → acquire the 2 KV slabs ONCE (49152B each, two SEPARATE buckets), stage
initial slab out of window, keep checked out the whole session →
`persistent_high_water = pool.stats()["high_water"]` → `arm_index = mark()` →
28-arm AB/BA loop → `disarm_index = mark()` → window dict via `_event_count(...)`
over the half-open `[arm_index, disarm_index)` slice + `pool_miss` → capture
manifest / per_role BEFORE close → recycle KV slabs + release weights + close
(OUT of window) → `live_after_close`.

## 7. Raw lifecycle ledger (board-free, n_arms=28)

```
n_roles                 : 44
n_arms / res / base     : 28 / 14 / 14
all_bitexact            : True
distinct_out_shas       : {14dd915f826b8281d7031dc9f8afcac0a614a018fd74c58654a4f48a9e13affe}
golden_block_out_sha256 : 14dd915f826b8281d7031dc9f8afcac0a614a018fd74c58654a4f48a9e13affe
golden_attn_out_sha256  : e2de63181fe2bd4ec94e7d03f51167c040912d32a703d8f54e27125c73064f6e
pool_stats              : n_acquire 884 · n_recycle 884 · n_miss 0 · n_checked_out 0 · high_water 7
persistent_high_water   : 2
window                  : buffer_alloc 0 · release 0 · mmap 0 · munmap 0 · pool_miss 0
live_after_close        : 0
resident  h2d / d2h     : [3072] / [3072]  · intermediate 0 · kv_d2h 0 · invk 21
resident  invoke_order  : [528,527,520,514,521,522,523,524,526,525,514,519,528,527,513,514,515,516,517,514,519]
baseline  h2d (22)      : [3072,3072,776,9216,9216,21504,21504,336,336,3072,776,3072,3072,3072,3072,776,12288,12288,12288,3080,3072,3072]
baseline  d2h (22)      : [3072,776,9216,9216,21504,21504,336,336,3072,776,3072,3072,3072,3072,776,12288,12288,12288,3080,3072,3072,3072]
baseline  roundtrip     : [3072,776,9216,9216,21504,21504,336,336,3072,776,3072,3072,3072,3072,776,12288,12288,12288,3080,3072,3072]
baseline  intermediate  : 128960 · kv_d2h 0 · invk 21
baseline  invoke_order  : [528,527,520,514,521,522,523,524,526,525,514,519,528,527,513,514,515,516,517,514,519]
```

Acquire accounting: `2 (KV persistent) + 21×28 (resident-role acquires every arm)
+ 21×14 (scratch acquires on baseline arms only) == 884`.

## 8. high-water note

Per F-A6.4a §5.4, the baseline arm bounces each boundary as an ATOMIC roundtrip in
boundary order, and two boundaries span kernels (`qkv` feeds I5 append + I6 q
heads; `kv_v_read` bounced before scores yet consumed at I8), so the global
high_water MEASURES higher than a linear-chain estimate. This driver preserves the
FROZEN ledgers exactly and lets high_water fall out as MEASURED. **Only two
high-water facts are frozen: `persistent_high_water == 2` and observed
`high_water <= 44` (physical buckets).** The observed value here is 7; no tighter
number is pinned. The precise per-arm peak is left to the raw ledger.

## 9. Verification

- Directed suite `test/test_qualcomm_hexagon_f_a6_4_two_arm_soak.py`: **16/16**.
- Adjacent regression (F-A6.3 driver, F-A6.2 native LN, F-A6.1 abi/LN-ref/
  full-block-ref, F-A5.4 soak, F-A4.4 soak): **126/126**, delta = 0.
- No change to `run_full_block_residency_chain` or any native kernel / dispatcher.

## 10. Constraints honored

不上板 · 不测性能 / 不宣称性能 · 不 push · 不改 B 文件 · linear append (no
amend/rebase/merge) · 不进入后续阶段. Board binding stays UNSET. Awaits Worker-B
F-B7.5 review.
