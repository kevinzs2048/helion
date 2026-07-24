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
| S1 | `c_fc` proj + bias | u8[1,768] × blob(logical int8[768,3072]) → [1,3072] | act u8, out fp32 | **exists** (513→514) |
| S2 | GELU | [1,3072] → [1,3072] | fp32 elementwise | **missing** (host-only today) |
| S3 | `c_proj` proj + bias | [1,3072] × blob(logical int8[3072,768]) → [1,768] | needs act requant u8, out fp32 | shape supported; **no fixture / no requant kernel** |
| S4 | residual add | x[1,768] + proj[1,768] → [1,768] | fp32 elementwise | **missing** (host-only today) |

- **Real checkpoint material:** `c_fc` weight/bias reuse the frozen layer-0
  fixture. NEW material needed: layer-0 `c_proj` int8 blob (K3072/N768,
  PerGroup(256) → D=12) + fp32 bias[768], generated by the same
  `generate.py` recipe (torchao `Int8DynamicActivationIntxWeightConfig`), plus
  golden SHAs for GELU-out, c_proj-pre_bias, c_proj-final, and residual-out.
  GELU must match the checkpoint's exact GPT-2 GELU (tanh approximation:
  `0.5x(1+tanh(√(2/π)(x+0.044715x³)))`) to stay bit-comparable — the erf-exact
  form would diverge. This is a ground-truth decision for F-B5.
- **Existing kernels:** S1 fully (513/514). **Missing kernels:** GELU
  elementwise fp32; a c_proj-side activation requantization (fp32[1,3072] →
  u8 + qparam) so S3 can reuse the Q8 projection mode; residual-add fp32.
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
- **Expected ledger (resident arm):** H2D=1 (x, 768 B — or the u8 envelope if
  x arrives pre-quantized), D2H=1 (residual-out, 3072 B). invoke ≈ 6
  (c_fc proj, c_fc bias, GELU, c_proj-requant+proj, c_proj bias, residual).
  **Intermediate host round-trips eliminated: 3** (GELU-out, c_proj-in,
  c_proj-out no longer bounce to host) — the whole point.

### Candidate 2 (fallback) — `c_fc+bias → GELU` only (two-thin-slice split)

If F-B5 wants to bound risk: land GELU as the one new resident kernel first,
chain 513→514→GELU, D2H the GELU output. Real material = existing c_fc fixture +
a GELU-out golden. Eliminates 1 host round-trip (GELU-out). Smaller surface (one
new mode/handler), but a smaller perf delta — likely still under 20% alone;
value is de-risking GELU numerics before the full segment.

### Candidate 3 (adjacent, NOT recommended first) — attention / KV path

`c_attn` (K768→N2304 qkv) → split → attention (softmax) → `attn.c_proj`
(768→768) → residual. **Gaps:** softmax, the attention matmul, and KV-cache are
ALL unimplemented (no kernel/mode/handler/stub anywhere); KV-cache residency is
a large new lifecycle surface (persistent per-layer K/V storage across decode
steps). c_attn/c_proj *shapes* are supported but softmax + KV are a much bigger
ground-truth and residency-ledger lift than the MLP. Defer until the MLP
segment proves the multi-kernel residency pattern.

## 3. Recommendation

**Candidate 1 (full MLP subsegment)** is the recommended next thin-slice: it is
contiguous, model-real, reuses the proven 513/514 chain for one of its two
projections, and eliminates **three** intermediate host round-trips
(GELU-out, c_proj-in, c_proj-out) — growing the resident advantage the RIGHT
way rather than by cheapening the baseline (which F-B4.9 explicitly forbids, as
it would change the frozen comparison object and shrink relative gain). If F-B5
prefers to bound numeric risk, land **Candidate 2 (GELU)** first as a stepping
stone, then extend to the full segment.

## 4. Open questions for Worker-B / F-B5 freeze (before ANY implementation)

1. **GELU numerics:** tanh-approx (GPT-2 default) vs erf-exact — must be frozen
   as ground truth; it changes the golden.
2. **c_proj activation requant:** does the fp32[1,3072] GELU output get
   requantized to u8 on-DSP (new kernel) so S3 reuses mode 513, or does c_proj
   run in fp32 (new fp32 matmul mode)? Two different implementation surfaces.
3. **New real-material fixtures:** layer-0 `c_proj` int8 blob + bias, plus
   golden SHAs for GELU-out / c_proj-pre_bias / c_proj-final / residual-out.
4. **Residency ledger:** the expected per-role reserve/acquire/recycle counts
   and the H2D/D2H/invoke window budget for the longer chain (extends F-B4.7).
5. **Perf protocol:** the AB/BA schedule, warmups, and 20%/CI95 bars for a
   multi-kernel chain — unchanged bars, but the arm definition grows.

## 5. Constraints honored

Read-only survey. NO new mode/kernel/dispatcher implemented. No compiler code,
driver, protocol, golden, or Worker-B file touched. 不上板 · 不 push · 不改 B
文件. F-A3.11 candidate (`94dfbd0f` / `4f1eca7c`) unchanged. Implementation is
gated on Worker-B freezing F-B5 ground-truth + residency ledger + perf protocol.

**Phase F is NOT concluded** — full decode, KV/activation residency, and
end-to-end token/s remain.

