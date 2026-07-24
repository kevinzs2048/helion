<!-- Worker-A docs-only READ-ONLY design survey. Board-free; changes NO compiler
     code, driver, protocol, golden, or Worker-B judge material. This file
     SURVEYS the next thin-slice (GPT-2 layer-0 single-token attention + KV
     residency). It implements NO new mode, kernel, dispatcher, op, or handler.
     It does not modify any Worker-B-bound A candidate (F-A4: 835ae585 /
     cdcbd3f7). Committed as an independent docs-only commit. -->

# Phase F-A5a — Attention + KV residency, read-only design survey

**Track:** Worker-A (compiler emitter / runtime).
**Kind:** read-only design survey. **No implementation.** No new mode, kernel,
dispatcher branch, torch op, handler, pool role, fixture, or golden is created
here. This document only inventories what exists, what is missing, and the
shape/dtype/residency/ledger shape of the next thin-slice so Worker-B can freeze
an F-B ground-truth + judge before any code is written.

## 0. Status and framing (2026-07-25)

The F-A4 seven-kernel GPT-2 layer-0 **MLP** thin-slice is real-board PROMOTE
(Worker-B `f36c18e8`; 29.81% paired median gain, CI95 lower bound 1.3755, M=1
single-layer MLP vs host-roundtrip baseline). Phase F is **not** concluded — the
MLP PROMOTE certifies that micro-pipeline only. The natural next target is the
sibling subsegment on the same layer: **GPT-2 layer-0 single-token (M=1)
attention with KV-cache residency**.

This survey binds to the same standing constraints as the whole F-A chain:
board-free, no push, no Worker-B files touched, linear append. It surveys; it
does not build.

## 1. Headline finding

The backend has a fully-built resident **MLP** thin-slice (7 kernels, modes
`513 → 514 → 515 → 516 → 517 → 514 → 519`) but **no attention compute path at
all**. Every `attn.c_attn` / `attn.c_proj` mention under
`helion/_compiler/qualcomm/` is a Phase-D/E projection-shape *table entry*
(manifest bookkeeping), not a kernel. There is no QKV split, no KV cache, no
QK^T, no softmax, and no V-aggregation anywhere in the device tree. The only
real attention code in the repo is the generic GPU/Helion example
`examples/attention.py` (+ `examples/xsa.py`) — usable as a numeric oracle but
not wired to Hexagon.

**Genuinely novel piece:** KV-cache residency. The resident pool model today is
fixed-role, capacity-1 per role (reserve → seal → acquire → recycle). A KV cache
is a *growing* per-token-appended resident buffer — no precedent in the current
pool. This is the one stage whose residency semantics must be designed, not
reused.

## 2. Shape reference — GPT-2 layer-0, M=1 decode token

| symbol | value | note |
|---|---|---|
| hidden `K` | 768 | model dim |
| heads `H` | 12 | GPT-2 base |
| head dim `d` | 64 | `K / H` |
| QKV fan-out `N_qkv` | 2304 | `3 × 768` (c_attn) |
| attn c_proj | 768 → 768 | `K=768, N=768` |
| decode M | 1 | single new token |
| past length | `T` | KV entries already cached (grows each step) |

Note the attention `c_proj` is **K=768 / N=768** — distinct from the MLP mode
517 `c_proj` which is **K=3072 / N=768**. They cannot share an identity.

## 3. Per-stage inventory (existing / missing / shape / dtype)

Seven attention stages, mirroring the seven-kernel MLP decomposition.

### 3.1 QKV projection — c_attn `[1,768] → [1,2304]`
**Status: projection core EXISTS, c_attn identity MISSING.** The Q8 projection
core is generic on `(M,N,K)`: `resident_q8_projection`
(`device/resident_q8_ref.py:124`) + native `helion_resident_q8_projection`
(`device/helion_resident_q8_native.c`). The c_attn shape `(K=768, N=2304, D=12)`
is registered in `phase_d_projection.py:41` and `phase_e_model.py:34`, but is a
shape-table entry, not a kernel. Mode 513 is identity-bound to c_fc `N=3072`, so
c_attn needs its **own kernel-id + mode** (following the `517→513` core-reuse
pattern in `resident_mlp_native.py:135`).
- in: act `uint8[1,768]` + qparam (`azp int32[1]` U8-domain, `ascale fp32[1]`)
- weight: packed `int8` blob (c_attn), bias `fp32[2304]`
- out: `fp32[1,2304]` (pre-bias), then bias-add (mode 514 reuse) → `fp32[1,2304]`

### 3.2 Head reshape / split — `[1,2304] → q,k,v each [1,12,64]`
**Status: MISSING.** No reshape/split/head op, handler, or mode exists; no
`n_head`/`head_dim` constants in the device tree. For M=1 this is a pure view
reslice of the 2304-wide row into `q[768] | k[768] | v[768]`, each reshaped to
`[H=12, d=64]`. Candidate to implement as resident *views* (fd + byte_offset), no
compute kernel — but the split boundary must be a defined residency point so QK
and V-agg can address q/k/v independently.

### 3.3 KV append + read — KV-cache residency **(NOVEL)**
**Status: MISSING entirely.** No `kv_cache`/`kv_append`/`past_k`/`past_v` in the
device backend. The only `use_cache=True` is a host CPU HF generate loop
(`phase_d_q4_shape_search/search.py:200,219`), not a DSP kernel. This is the new
residency primitive:
- append this token's `k[1,12,64]` / `v[1,12,64]` to a resident K/V buffer at
  slot `T`, then read back the full `[T+1,12,64]` for QK/V-agg.
- The resident pool is fixed-role capacity-1; a KV cache is a **growing**
  buffer. Design options for F-B to adjudicate: (a) pre-reserved max-length KV
  slabs (`K_cache fp32[T_max,12,64]`, `V_cache` likewise) with an append offset,
  keeping the pool fixed-role; (b) a new growing-buffer residency role. Option
  (a) preserves the current pool invariants (no in-window alloc) and is the
  recommended survey default; the append is an in-place `buffer_copy` into a
  reserved slab, not an allocation.
- dtype open question for F-B: KV stored `fp32` vs requantized `uint8`. fp32 is
  simplest and matches the MLP boundaries; a Q8 KV cache is a later optimization.

### 3.4 QK^T scores — `q[1,12,64] · kᵀ[12,64,T+1] → [1,12,T+1]`
**Status: MISSING.** No `qk`/`scores`/`scaled_dot` kernel. Only an error-budget
prose note exists (`tolerance.py:210-231,390-423`, tag `HEXKL_ATTN` at `:396`) —
not an implementation. Per-head M=1 dot of the query row against each of the
`T+1` cached keys, scaled by `1/sqrt(64)`. out: `fp32[1,12,T+1]` (scores).

### 3.5 softmax — `[1,12,T+1] → [1,12,T+1]`
**Status: MISSING as a resident kernel.** Two adjacent-but-unusable things: the
generic C-codegen reduction walker (`c_ast_walker.py:945,1024,1713` — matmul/
elementwise codegen, not a resident attention kernel), and numeric oracles
(§4). Row softmax over the `T+1` key axis per head; standard max-subtract →
exp → sum-normalize. Needs its own mode.

### 3.6 V aggregation — `softmax[1,12,T+1] · V[T+1,12,64] → [1,12,64]`
**Status: MISSING.** No weighted-sum / PV kernel (only prose at
`tolerance.py:224,401`). Per-head weighted sum of the `T+1` cached value rows by
the softmax weights → `[1,12,64]`, then reshape/concat heads back to
`fp32[1,768]`. Needs its own mode.

### 3.7 output projection + residual — c_proj `[1,768]→[1,768]`, then `+residual`
**Status: residual-add FULLY reusable; attn c_proj identity MISSING.**
Residual-add is done: mode 519 `f_a4_residual_add_f32`, oracle
`resident_residual_add` (`resident_mlp_ref.py:103`), native
(`resident_mlp_native.py:149`), handler `_handle_residual_add`
(`hexagon_torch.py:662`) — reusable as-is. The Q8 projection **core** is
reusable, but the attention c_proj is `K=768/N=768` (registered at
`phase_e_model.py:35`) whereas MLP mode 517 is `K=3072/N=768` — so attn output
projection needs its **own identity** (like 517 forwards to the 513 core).

## 4. Numeric oracle candidates (non-qualcomm today)

No qualcomm softmax/attention oracle exists. Generic references, all needing M=1
decode adaptation:
- `examples/attention.py` — full scaled-dot-product attention with
  `_attention_reference_lse` (`:44`) and online softmax.
- `examples/xsa.py` — `y = softmax(Q@Kᵀ/sqrt(d))@V` (`:10`), manual reference
  (`:131`), `F.scaled_dot_product_attention` baseline (`:150`), `torch.softmax`
  (`:134`).
- Simplest thin-slice oracle: `torch.nn.functional.scaled_dot_product_attention`
  or `torch.softmax` directly, as `xsa.py` does.
- The error-budget model already anticipates attention: `tolerance.py`
  `HEXKL_ATTN` (`:396`), decode QK→softmax→weighted-V notes (`:390-423`).

Per the frozen discipline (F-A3.2 / F-A4.1), the eventual F-A5 golden must be
bit-exactly reproduced from the A-owned cached HF `openai-community/gpt2` rev
`607a30d7` checkpoint, not from a Worker-B branch — mirroring
`generate_cproj_material_and_goldens` (`resident_mlp_ref.py:114`).

## 5. Resident mode registry and the wiring template (for reference only)

Single source of truth: `RESIDENT_KERNEL_MODES` at `device/abi.py:134`.
- 513 c_fc Q8 proj, 514 bias-add (shape-generic, reused), 515 GELU-new,
  516 requant-u8, 517 MLP c_proj Q8 proj, 519 residual-add.
- Mode 0 reserved ("unset"); mode 512 = legacy Phase-E fused (not resident);
  **mode 518 DELETED, must never be bound** (`abi.py:143-144,148`).
- **Next free modes: 520, 521, 522, …** Helper `resident_mode_for()`
  (`abi.py:155`); `RESIDENT_VALID_MODES` frozenset (`abi.py:152`).

The five-edit wiring pattern (recorded so F-B can size the eventual freeze; **not
executed here**): (1) ABI mode binding in `abi.py:134` (C header
`helion_hexagon_abi.h` is generated via `render_c_header()` `:366`, drift-pinned);
(2) native C kernel in `resident_mlp_native.py` renderer (`:33`); (3) C
dispatcher branch in `helion_resident_kernels.c:75` + extern decl; (4) Python
handler + torch custom op with `register_fake`, kernel-id constant
(`hexagon_torch.py:64-68`), `POOL_ROLE_*` constant (`:74-104`), routed in
`HexagonDeviceTensor.__torch_dispatch__` (`:323`); (5) host numpy oracle in
`resident_mlp_ref.py` guarded by `_refuse_on_board`. Handler template:
`_handle_gelu_new` (`hexagon_torch.py:545`), `_handle_residual_add` (`:662`).

## 6. Residency boundaries and expected ledger (thin-slice shape)

Proposed invoke chain (mode numbers indicative, to be frozen by F-B):

| # | stage | mode | in → out (M=1) |
|---|---|---|---|
| 1 | c_attn Q8 proj | new (~520) | act u8[1,768] → fp32[1,2304] |
| 2 | c_attn bias-add | 514 reuse | fp32[1,2304] → fp32[1,2304] |
| 3 | head split q/k/v | views | fp32[1,2304] → q,k,v fp32[1,12,64] |
| 4 | KV append+read | new (~521) | k,v[1,12,64] → K,V[T+1,12,64] resident |
| 5 | QK^T scaled | new (~522) | q,Kᵀ → scores fp32[1,12,T+1] |
| 6 | softmax | new (~523) | scores → probs fp32[1,12,T+1] |
| 7 | V aggregation | new (~524) | probs,V → ctx fp32[1,768] |
| 8 | attn c_proj Q8 proj | new (~525) | ctx → fp32[1,768] |
| 9 | c_proj bias-add | 514 reuse | fp32[1,768] → fp32[1,768] |
| 10 | residual add | 519 reuse | +residual → fp32[1,768] |

**Resident-arm expected ledger (target):** H2D = activation envelope + residual
input (+ initial KV slabs loaded once, out of window); D2H = 1 (final
`attn_out fp32[1,768]`); **0 intermediate host bytes** — every inter-stage
boundary (incl. the KV append/read) stays resident as fd+offset descriptors.
The KV slabs are reserved+sealed out of window (option (a) §3.3), so the append
is an in-window `buffer_copy` into reserved storage, **not** an allocation —
preserving the F-A4 window-clean invariant (`buffer_alloc/release/mmap/munmap/
pool_miss` all 0).

**Baseline-arm ledger (for the AB/BA perf comparison):** bounce each inter-stage
boundary D2H → host scratch → H2D, analogous to the MLP baseline's six
boundaries; the attention chain has more boundaries (QKV, split, KV, QK,
softmax, V-agg, c_proj), so the resident advantage is expected to be *larger*
than the MLP's 29.81% — but this is a hypothesis for F-B's board trial, not a
claim.

## 7. Missing fixtures

**No attention fixtures exist.** `test/qualcomm_f_a3_fixtures/` (c_fc) and
`test/qualcomm_f_a4_fixtures/` (full MLP, incl. frozen requant qparams
`azp_s8=-116, azp_u8=12, ascale=0.01462831161916256`) cover MLP only. A new
`test/qualcomm_f_a5_fixtures/` would be needed: c_attn blob + bias, attn c_proj
blob + bias, an initial KV-cache state (K/V for `T` past tokens), and per-stage
goldens — all regenerated bit-exact from the A-owned gpt2 `607a30d7` checkpoint,
following the `generate.py` + `manifest.json` discipline of the existing dirs.

## 8. Bottom line

**Reusable as-is:** Q8 projection numeric core (any M/N/K), bias-add (514,
shape-generic), residual-add (519), the full mode-registry / dispatcher /
handler / pool / oracle wiring pattern, and the fixture-generation discipline.

**Net-new work (for a future F-A5, gated on an F-B freeze):** c_attn projection
identity (~mode 520), head-split views, **KV-cache residency** (the one novel
residency primitive — fixed-role slab vs growing buffer to be adjudicated),
QK^T, softmax, V-aggregation, attn c_proj identity, a new fixture set, and
adapting `examples/attention.py` / `torch.softmax` as the oracle.

## 9. What this file does NOT do

- No new mode, kernel, dispatcher branch, torch op, handler, pool role,
  fixture, or golden. Read-only survey.
- Does not modify pool, dispatcher, driver, protocol, golden, statistics, or
  any Worker-B-bound A candidate (`835ae585` / `cdcbd3f7`).
- Does not begin attention/KV implementation. Any F-A5 code is gated on a
  Worker-B ground-truth + judge freeze, exactly as F-A4 was gated on F-B5.
- Committed as an independent docs-only commit. Board-free; not pushed.

