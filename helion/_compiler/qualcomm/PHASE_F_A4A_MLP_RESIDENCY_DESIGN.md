<!-- Worker-A F-A4a DESIGN SURVEY — read-only. No new mode/kernel/dispatcher is
     implemented here; this is a design report only. Gated on Worker-B freezing
     the F-B5 ground-truth / residency-ledger / perf protocol before any
     implementation is green-lit. Changes no compiler code and no B file. -->

# PHASE F-A4a — MLP Multi-Kernel Residency Chain (READ-ONLY DESIGN SURVEY)

**From:** Worker-A (Helion compiler emitter/runtime track)
**Type:** design survey only — NO implementation. No new mode, kernel, or
dispatcher handler is added. Green-light awaits Worker-B freezing the **F-B5**
ground-truth, residency ledger, and performance protocol.

**Motivation (from F-B4.9):** the fused single-layer `c_fc + bias` chain cleared
correctness/residency/lifecycle on silicon but the resident advantage was
**17.76%** median wall-gain — under the 20% bar — because the chain is one
projection wide and the baseline arm's host round-trip is cheap relative to it.
The way to grow the resident advantage is a **longer contiguous resident chain
that removes several intermediate host round-trips**, not a change to the
baseline. The GPT-2 MLP subsegment `c_fc+bias → GELU → c_proj+bias → residual`
is the next model-real candidate.

---

## 1. What exists today (verified, file:line)

- **No vendored GPT-2.** Every "real model" path loads HuggingFace
  `GPT2LMHeadModel` (`openai-community/gpt2`, rev `607a30d7…`, checkpoint sha256
  `248dfc39…`) and reaches into `model.transformer.h[…]`
  (`test/qualcomm_f_a3_fixtures/generate.py:69,76-88`).
- **GPT-2 small dims** (`GPT2_SUPPORT_MATRIX.md:6`, `phase_e_model.py:28`):
  `n_embd=768`, `n_inner=3072` (4×768), `n_head=12`, `n_layer=12`,
  `vocab=50257`.
- **Only four projection *shapes* are compiler-supported**
  (`GPT2_SUPPORT_MATRIX.md:8-14`): `c_attn` K768×N2304, `attn.c_proj` 768×768,
  `mlp.c_fc` 768×3072, `mlp.c_proj` 3072×768. `lm_head` unsupported (N-tail 17).
- **The only implemented resident chain** is `gpt2.layer0.mlp.c_fc`
  (`resident_q8_driver.py:43` `_MODEL_CASE`): K1 **mode 513**
  `f_a3_q8_projection_m1` (u8[1,768]×blob → pre_bias fp32[1,3072]) then K2
  **mode 514** `f_a3_bias_add_f32` (+bias[3072] → final fp32[1,3072]). Modes are
  single-sourced in `RESIDENT_KERNEL_MODES` (`device/abi.py:134-140`); C
  dispatch `device/helion_resident_kernels.c:50-79`; native impl
  `device/helion_resident_q8_native.c`. Resident ABI v3
  (`RESIDENT_ENTRY_ABI_VERSION = 3`, `abi.py:81`).
- **Envelope** = one 776 B H2D (`_ENVELOPE_NBYTES`, `resident_q8_driver.py:46`):
  768 B act u8 + 8 B qparam (azp int32 + ascale fp32); two views
  (`:202-204`). Window closes with one 12288 B D2H. `K_BLOCK=256`
  (`pack_format.py:75`) → c_fc has D=768/256=3 weight groups.
- **Dispatcher handlers** (`device/hexagon_torch.py`): `_handle_q8_projection`
  (`:427-454`, acquires `POOL_ROLE_PRE_BIAS`), `_handle_bias_add` (`:457-485`,
  acquires `POOL_ROLE_FINAL`). Pool roles also include `activation_envelope`
  and `host_roundtrip_temp` (`:77-78`).
- **Lifecycle primitives all present** (host `hexagon_device_tensor.py`):
  `buffer_alloc :368`, `buffer_copy_h2d :399`, `buffer_copy_d2h :431`,
  `buffer_release :466`, `invoke_resident :519`, `HexagonSessionPool :996`.
  DSP-side: map registry (`helion_resident_map_registry.h`), coherency
  (`helion_resident_coherency.h`), K3 cache maint
  (`helion_resident_cache_maint.h`).

**Not implemented anywhere (no kernel, mode, handler, header, or stub):** GELU,
c_proj-specific kernel (only the shared projection mode), residual-add,
LayerNorm, attention/softmax, KV-cache. All are explicit **host boundaries**
today (`phase_d_model.py:14-15,95,154-157`; `phase_e_model.py:200-204`;
`phase_d_projection.py:17` "bias/GELU are NEVER moved into a compiler kernel").
The `c_fc` fixture is the ONLY real-material fixture; there is no committed
real-material blob for `c_proj`.

## 2. Candidate residency chains (per-candidate breakdown, M=1 decode)

For each candidate: shapes/dtypes, real checkpoint material, existing vs
missing kernels, dispatcher handler, resident storage lifecycle, weight
residency, expected invoke + H2D/D2H ledger. All are **proposals** pending F-B5.

### Candidate 1 (RECOMMENDED thin-slice) — full MLP subsegment `c_fc+bias → GELU → c_proj+bias → residual`

The complete GPT-2 MLP block for one decode token, resident end-to-end so only
the block input (x, [1,768]) crosses H2D and only the block output
(`h = x + c_proj(GELU(c_fc(x)))`, [1,768]) crosses D2H.

| stage | op | in → out (M=1) | dtype | status |
|---|---|---|---|---|
| stage | op | in → out (M=1) | dtype | status |
| S1 | `c_fc` proj + bias | u8[1,768] × blob(logical int8[768,3072]) → [1,3072] | act u8, out fp32 | **exists** (513→514, see §2.1 identity note) |
| S2 | GELU | [1,3072] → [1,3072] | fp32 elementwise | **missing** — NEW kernel-id/mode |
| S3a | GELU→c_proj requant | fp32[1,3072] → u8 + qparam | fp32→u8 | **missing** — NEW kernel-id/mode |
| S3b | `c_proj` proj + bias | u8[1,3072] × blob(logical int8[3072,768]) → [1,768] | act u8, out fp32 | shape supported; **NEW kernel-id/mode + no fixture** |
| S4 | residual add | x_res[1,768] + proj[1,768] → [1,768] | fp32 elementwise | **missing** — NEW kernel-id/mode |

- **Real checkpoint material:** `c_fc` weight/bias reuse the frozen layer-0
  fixture. NEW material needed: layer-0 `c_proj` int8 blob (K3072/N768,
  PerGroup(256) → D=12) + fp32 bias[768], generated by the same
  `generate.py` recipe (torchao `Int8DynamicActivationIntxWeightConfig`), plus
  golden SHAs for GELU-out, c_proj-pre_bias, c_proj-final, and residual-out.
  **GELU variant is NOT self-selected here** — the exact GPT-2 GELU form (tanh
  approximation vs erf-exact) must be determined by the checkpoint/config and
  the Worker-B HostRef and frozen in F-B5 (it changes the golden). See §2.1.
- **Existing kernels:** S1 c_fc projection+bias (513/514) only. **Missing
  kernels (each a NEW independent identity — see §2.1):** GELU elementwise fp32;
  the GELU→c_proj activation requant (fp32[1,3072] → u8 + qparam); the c_proj
  projection; residual-add fp32.
- **Dispatcher handlers:** S1 reuses `_handle_q8_projection`/`_handle_bias_add`.
  S2/S3-requant/S4 would each need a new resident mode + handler (out of scope
  for F-A4a; enumerated here as the implementation surface F-B5 must bound).
- **Resident storage lifecycle:** x resident (H2D once); c_fc pre_bias/final,
  GELU-out, c_proj activation-envelope (requant target), c_proj pre_bias/final,
  residual-out — all pooled roles reserved before warmup, sealed, recycled to
  baseline each chain (extends the F-A3.11 four-role pool discipline).
- **Weight residency:** both c_fc blob+bias AND c_proj blob+bias held
  session-resident (cold-loaded once, never per-chain). Two weight blobs
  (~2.43 MB c_fc + ~0.61 MB c_proj) — confirm against the F-B4.7 pool budget
  that produced `resident_pool_exhausted`; the F-A3.11 pool now bounds this.
- **Expected ledger (resident arm):** the MLP subsegment has **TWO logical
  inputs** (see §2.2), so the H2D count is NOT pre-fixed — two accounting
  options are enumerated in §2.2 for F-B5 to freeze. D2H=1 (residual-out,
  3072 B). invoke ≈ 6 (c_fc proj, c_fc bias, GELU, c_proj requant+proj, c_proj
  bias, residual). **Intermediate host round-trips eliminated: 3** (GELU-out,
  c_proj-in, c_proj-out no longer bounce to host) — the whole point.

#### 2.1 Kernel-identity correction (mode reuse boundary)

An earlier draft of this survey over-stated mode reuse. The precise rule for
F-B5 to freeze:

- **Mode 513 `f_a3_q8_projection_m1` is NOT shape-generic.** It is the c_fc
  path at **K=768 / N=3072** with its own build identity. `c_proj` is
  **K=3072 / N=768** and MUST get an **independent kernel-id / mode / build
  identity**. At most it reuses the Q8 *implementation framework* (the packed
  Q8 blob format, the accumulation recipe) — it MUST NOT reuse the 513 identity.
- **Mode 514 `f_a3_bias_add_f32` IS shape-generic** (verified: the native impl
  `helion_resident_bias_add`, `helion_resident_q8_native.c:200-219`, takes
  `M, N` as runtime parameters and loops `out[m*N+n] = pre[m*N+n] + bias[n]`
  with runtime length checks — no dimension is hardcoded; the host handler
  `_handle_bias_add` `hexagon_torch.py:457-485` derives M,N from the operand
  shape). So a c_proj bias-add at N=768 *could* reuse mode 514's identity on
  ABI grounds. **Whether it should is an F-B5 ground-truth decision** — if B
  wants each MLP boundary to carry a distinct build identity for audit, the
  c_proj bias-add gets its own kernel-id even though 514 is dimension-agnostic.
- **GELU, GELU→c_proj requant, c_proj projection, residual-add, and any
  non-generic bias each need their own kernel-id / mode / build identity.** No
  new op inherits a c_fc identity. Mode numbers are pinned once in the F-B5
  freeze — no post-implementation renumbering.
- **Zero drift** for legacy mode 512 and the existing F-A3 (513/514) identities.

#### 2.2 MLP input boundary — TWO logical inputs (do not pre-fix H2D=1)

The MLP subsegment consumes **two logical inputs**, not one: the **`ln_2`
output** (the normalized activation fed into `c_fc`) and the **residual stream
`x`** (added back at S4). An earlier draft wrote "1 H2D", which is only correct
if a single shared envelope is deliberately designed. Both accounting options
are enumerated for F-B5 to freeze the exact byte counts:

- **Option A — one combined envelope, H2D=1:** pack `ln_2`-out (quantized
  activation envelope for c_fc) and the fp32 residual `x[1,768]` into one
  H2D transfer, viewed as two slices. Requires a designed shared-envelope
  layout and its exact byte count frozen.
- **Option B — two H2D:** `ln_2`-out activation envelope (776 B, as today) +
  a separate residual `x` H2D (fp32[1,768] = 3072 B). H2D=2.

Neither is assumed here; F-B5 picks one and freezes the byte counts. (In both,
`ln_2` and the residual are two distinct logical inputs — the residual is NOT
derivable on-device from the c_fc activation.)

### Candidate 2 (internal checkpoint of Candidate 1, NOT a standalone perf goal) — `c_fc+bias → GELU`

**Tech Lead ruling: this is an internal implementation / on-board checkpoint of
Candidate 1, NOT a separate performance-promotion target.** Landing GELU alone
(chain 513→514→GELU, D2H the GELU output; real material = existing c_fc fixture
+ a GELU-out golden) is a way to de-risk GELU numerics and prove the new-kernel
residency wiring on silicon before the full segment. It eliminates 1 host
round-trip and would very likely still be under 20% by itself — so it is never
proposed as the perf goal; the perf goal is the full Candidate 1 MLP subsegment.

### Candidate 3 (adjacent, NOT recommended first) — attention / KV path

`c_attn` (K768→N2304 qkv) → split → attention (softmax) → `attn.c_proj`
(768→768) → residual. **Gaps:** softmax, the attention matmul, and KV-cache are
ALL unimplemented (no kernel/mode/handler/stub anywhere); KV-cache residency is
a large new lifecycle surface (persistent per-layer K/V storage across decode
steps). c_attn/c_proj *shapes* are supported but softmax + KV are a much bigger
ground-truth and residency-ledger lift than the MLP. Defer until the MLP
segment proves the multi-kernel residency pattern.

## 3. Recommendation (Tech Lead ruling)

**Candidate 1 — the full GPT-2 MLP subsegment — is the F-A4 target.** It is
contiguous, model-real, reuses the proven 513/514 c_fc chain (S1 only), and
eliminates **three** intermediate host round-trips (GELU-out, c_proj-in,
c_proj-out) — growing the resident advantage the RIGHT way rather than by
cheapening the baseline (which F-B4.9 explicitly forbids, as it would change the
frozen comparison object and shrink relative gain). **Candidate 2 (GELU alone)
is only an internal implementation / on-board checkpoint inside Candidate 1, not
a standalone perf-promotion goal.** Candidate 3 (attention / KV) is **deferred**.

## 4. Open items for Worker-B / F-B5 freeze — B DECIDES, A does NOT self-select

The following numeric / identity options are left **open for B to freeze in
F-B5**; A does not choose them:

1. **GELU numerics:** the exact GPT-2 GELU variant (tanh-approx vs erf-exact)
   must be decided from the checkpoint/config + Worker-B HostRef, NOT guessed
   from the name — it changes the golden. Integer/Q8 stages require bit-exact;
   whether the fp32/transcendental (GELU) stage is bit-exact or carries a fixed
   ULP/tolerance predicate is a B decision, with the machine predicate given
   before A implements.
2. **GELU→c_proj requant:** the requant algorithm, scale/zero-point, rounding,
   and range rules (fp32[1,3072] → u8 + qparam) are frozen by B. This is a NEW
   kernel identity regardless (see §2.1).
3. **New real-material fixtures:** layer-0 `c_proj` Q8 packed blob + scale +
   sumw + bias (byte-exactly recomputable) and independent golden SHAs for each
   boundary (c_fc / GELU / requant / c_proj / bias / residual).
4. **Kernel identities:** c_proj projection, GELU, requant, residual-add, and
   any non-generic bias each get their own kernel-id/mode, pinned once in the
   freeze (see §2.1); 512 and F-A3 identities zero-drift.
5. **Residency ledger:** per-role reserve/acquire/recycle, pool capacity,
   invoke order, cache-maintenance, close-to-zero predicate; and the H2D
   accounting — **Option A (one combined envelope, H2D=1) vs Option B (two H2D)**
   from §2.2 — with exact byte counts (extends F-B4.7).
6. **Perf protocol:** baseline runs the SAME ops/quant/numerics with host
   round-trips only at the frozen intermediate boundaries; warmup, AB/BA,
   sample count, timing window, and the (unchanged) 20% median + CI95 bars all
   frozen before results. No gain manufactured by cheapening baseline or
   editing existing F-A3 results.

## 5. Constraints honored

Read-only survey. NO new mode/kernel/dispatcher implemented. No compiler code,
driver, protocol, golden, or Worker-B file touched. 不上板 · 不 push · 不改 B
文件. F-A3.11 candidate (`94dfbd0f` / `4f1eca7c`) unchanged. Implementation is
gated on Worker-B freezing F-B5 ground-truth + residency ledger + perf protocol.

**Phase F is NOT concluded** — full decode, KV/activation residency, and
end-to-end token/s remain.

