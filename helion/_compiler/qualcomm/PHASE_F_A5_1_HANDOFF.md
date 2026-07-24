# Phase F-A5.1 HANDOFF — attention+KV identity & board-free ground truth (seg 1)

**Track:** Worker-A (compiler emitter / runtime).
**Kind:** production code + board-free tests; identity binding + host oracle only.
**Status:** DELIVERED (code-only commit + this independent HANDOFF).

## 0. What shipped (2026-07-25)

**Anchor commit:** `5fccdabb` (parent `3011c49b`, the docs-only F-A4.5 HANDOFF).

F-A5.1 segment 1 opens the GPT-2 layer-0 M=1 **attention + KV-residency**
thin-slice. It binds the SEVEN new resident modes (520-526) to the frozen F-B6
single-value contract (`8cb53c7e`) and reproduces all 26 F-B6 material/golden
SHAs from the A-owned checkpoint — with NO Worker-B branch dependency. This
segment is IDENTITY + HOST GROUND TRUTH only: no native DSP kernel, no
`__torch_dispatch__` op/handler, no session pool, no real-board path (those are
later F-A5 segments, gated on both A and B passing).

The frozen ten-invoke order is:

    520 c_attn Q8 proj -> 514 c_attn bias -> 521 KV append+read -> 522 QK^T*scale
      -> 523 causal fp32 softmax -> 524 V-aggregate -> 526 ctx->u8 requant
      -> 525 attn c_proj Q8 proj -> 514 c_proj bias (REUSE) -> 519 residual-add

### Files added

* **helion/_compiler/qualcomm/device/resident_attention_ref.py** (492 lines, production)
  The board-free host source of truth. Seven new oracles (520-526), the fixed-
  capacity KV slab (`make_kv_slab` + `resident_kv_append_read`), the
  full-checkpoint material generator (`generate_attn_material_and_goldens`), the
  ten-invoke chain driver (`_run_attn_chain`), the 25-entry F-B6 SHA target table
  + two requant qparam targets, and `_verify_b_freeze`.

* **test/test_qualcomm_hexagon_f_a5_1_abi.py** (16 tests)
  Mode 1:1 binding, 512-519 zero drift, 518 absence, 514/519 reuse (no new id),
  c_attn/attn-c_proj own identities, header renders new defines + drift-pinned.

* **test/test_qualcomm_hexagon_f_a5_1_attention_ref.py** (22 tests)
  Fast board-free contracts (KV lifecycle, QK^T, softmax, V-agg, projection
  delegation, ctx-requant reuse, board-path refusal) + a skip-guarded slow
  full-checkpoint 26-SHA reproduction.

### Files modified

* **helion/_compiler/qualcomm/device/abi.py** (+15 lines)
  Seven kernel-ids appended to `RESIDENT_KERNEL_MODES` (520-526), after the
  frozen `f_a4_residual_add_f32: 519`. No legacy binding touched.

* **helion/_compiler/qualcomm/device/helion_hexagon_abi.h** (+7 lines)
  Re-rendered from `abi.render_c_header()`; carries the seven new
  `HELION_RESIDENT_MODE_F_A5_*` defines. 512-519 defines byte-identical.

### Test summary

* **F-A5.1 ABI:** 16 passed.
* **F-A5.1 attention-ref:** 22 passed (incl. slow 26-SHA reproduction in `main` env).
* **Full qualcomm regression:** 1715 passed, 19 failed, 10 skipped.
  Delta = **0 new failures**. 1715 = 1677 baseline + 38 new F-A5.1 tests. The 19
  failures are the pre-existing q8-partial stress audit/handoff + t1_transport
  validator baseline (identical to the F-A4.5 tip `3011c49b`); none touch
  `abi`, `resident_attention_ref`, or the F-A5.1 tests.

## 1. Identity binding (modes 520-526)

Each new kernel-id binds 1:1 to its frozen F-B6 mode; `RESIDENT_KERNEL_MODES`
stays a one-to-one table (unique values):

| mode | kernel-id | operator |
|------|-----------|----------|
| 520 | `f_a5_c_attn_q8_projection_m1` | c_attn Q8 fused projection (K768/N2304/D3) |
| 521 | `f_a5_kv_append_read` | append decode k/v into fixed slab, read [T+1,H,d] |
| 522 | `f_a5_qk_scaled` | per-head QK^T * scale -> scores [H,1,T+1] |
| 523 | `f_a5_softmax_causal_f32` | causal fp32 softmax over keys -> probs |
| 524 | `f_a5_v_aggregate` | probs @ V per head -> context [1,H*d] |
| 525 | `f_a5_attn_cproj_q8_projection_m1` | attn c_proj Q8 projection (K768/N768/D3) |
| 526 | `f_a5_ctx_requant_u8` | context fp32[1,768] -> u8 + (azp i32, ascale f32) |

**Reuse, not new ids:** 514 (bias-add) and 519 (residual-add) are shape-generic
and REUSED for the c_attn/c_proj bias and the attention residual — there is
exactly one bias id (`f_a3_bias_add_f32`) and one residual id
(`f_a4_residual_add_f32`). **518 stays DELETED** and is never bound anywhere.
`min_new_mode = 520`. **RESIDENT_ABI_VERSION = 3** (unchanged).

**Own identities:** 520 and 525 reuse the Q8 numeric core (the frozen 513
projection) but carry modes distinct from the c_fc (513) and mlp-c_proj (517)
projections — projection identity is blob-pinned per (K,N), so each of the four
Q8 projections is a separate resident kernel.

**Zero drift:** 1/2/513/514/515/516/517/519 are byte-identical after the header
re-render; the F-A4.1 / F-A2.6 / F-A3.1 drift suites are all still green.

## 2. Host ground truth & the 26 SHAs

`generate_attn_material_and_goldens` loads the A-owned cached checkpoint
(`openai-community/gpt2` rev `607a30d7`, torchao 0.17) and drives the whole
ten-invoke chain through pure host oracles, asserting all 26 F-B6
material/goldens + both requant qparams BIT-EXACT vs `8cb53c7e`.

* **Past K/V** come from the REAL c_attn forward output `[:6]`; only the decode
  token's k/v come from the quantized qkv — matching B's frozen recipe.
* **KV slab** is a fixed-capacity fp32 `[16,12,64]` option-(a) slab: append is a
  single-row overwrite at `append_pos=6`, logical length grows to `7`, the read
  is the leading `[7,12,64]` prefix, and `append_pos < capacity` is enforced.
  The slab is a fixed-role buffer, NOT a growing one; KV is never D2H'd.
* **Softmax precision (the one subtle numeric handoff):** B's oracle softmaxes
  the RAW fp64 QK^T accumulator (`_softmax_ref(sc)`), while the `scores` (522)
  golden is the fp32 cast of that same accumulator. The A oracle therefore feeds
  softmax (523) the fp64 accumulator (`resident_qk_scaled(..., return_fp64=True)`)
  and pins `scores` as the fp32 cast — so BOTH `scores` and `probs` reproduce
  bit-exact. (Softmaxing the fp32-truncated scores diverges `probs` at the fp32
  bit level; a discriminability test guards this.)
* **Qparams:** c_attn `azp_u8=110`, `ascale=0.0046742158010602`;
  ctx `azp_u8=80`, `ascale=0.007384728640317917`. The projection core expects the
  U8-domain zp (`azp_s8 + 128`), matching the frozen F-A3/F-A4.1 convention.

The SHA target table holds 25 distinct content SHAs covering the 26 F-B6 items
(the c_attn envelope activation and `cattn_act_u8` share one content SHA).

## 3. Segment boundary (what is deliberately NOT here)

Per the workorder, segment 1 is identity + host oracle + board-free tests only.
NOT in this delivery, and NOT to be started until both A and B pass this segment:
native DSP attention/KV kernels, the `__torch_dispatch__` ops/handlers, the
resident dispatcher wiring, session-pool roles for the KV slab, and any
real-board path. **不上板 / 不 push / 不改 B 文件 / linear append** all honored.

## 4. SHAs and evidence

**Code-only commit:** `5fccdabb` (parent `3011c49b`).

**Test evidence (board-free):**
* F-A5.1 ABI: 16/16 passed.
* F-A5.1 attention-ref: 22/22 passed (fast contracts + slow 26-SHA reproduction).
* Full qualcomm regression: 1715 passed, 19 failed (delta=0 vs `3011c49b`
  baseline), 10 skipped.

**Files:**
* `helion/_compiler/qualcomm/device/resident_attention_ref.py` (new, 492 lines)
* `helion/_compiler/qualcomm/device/abi.py` (modified, +15 lines)
* `helion/_compiler/qualcomm/device/helion_hexagon_abi.h` (modified, +7 lines)
* `test/test_qualcomm_hexagon_f_a5_1_abi.py` (new, 16 tests)
* `test/test_qualcomm_hexagon_f_a5_1_attention_ref.py` (new, 22 tests)

**Next phase:** F-A5.1 segment 1 COMPLETE. HOLD on native attention/KV
(kernel/dispatcher/op/handler/pool-role/board path) until Worker-B audits this
segment and both sides pass. If B's F-B5.9 returns a clear runtime diff on
F-A4.5, PAUSE subsequent F-A5 segments and handle that first. Phase F NOT
concluded.

