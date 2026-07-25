# Phase F-A6.3a — Full-Block Runtime / Dispatcher Design (read-only)

**Worker-A. Read-only design + RED tests only.** No GREEN dispatcher/driver, no
commit, no board, no push, no Worker-B files. GREEN is gated on Worker-B's
F-B7.4 runtime freeze, which explicitly releases F-A6.3 GREEN.

Parent (accepted): F-A6.2 `NATIVE_SEGMENT_PASS`
`dadd7c4570949585b780f5fc93ad192dfe52247e`.

This segment adds the **runtime layer** for the full GPT-2 layer-0 block decode:
two new public torch custom ops (modes 528/527) plus a
`resident_full_block_driver` freezing the 21-invoke public-op order. It adds NO
new native kernels — F-A6.2 already landed the native 528/527 C. The numeric
source of truth is the board-free host oracle chain in
`resident_full_block_ref.py` (F-A6.1.1 strict-fp32, F-B7.1 SEGMENT_PASS).

---

## 0. Scope boundary

**In scope (design + RED):**
- Public op schema + fake/meta + `_DISPATCH` handlers for 528 (LayerNorm) and 527
  (LN requant), reusing the F-A5.3 conventions exactly.
- A `resident_full_block_driver.run_full_block_residency_chain(session, fixture,
  pool=None)` design that issues 21 public torch-op invokes in the frozen order,
  the order being **derived from the real `module.ledger.dispatch_trace`**, never
  driver-prefilled.
- The descriptor/lifecycle/transfer contract: one block-input H2D, one
  block-output D2H, host-intermediate=0, KV-D2H=0; x0 and attn_out as
  dual-consumer live-through-last-consumer aliases.

**Out of scope (this segment):**
- No fixed pool, no two-arm soak, no perf entry. Only the OPTIONAL `pool=None`
  injection seam is preserved (identical to F-A5.3 / F-A4.4).
- No new native TU, no renderer change, no ABI mode change (528/527 already
  bound in `abi.py:176-177`).

---

## 1. Two new public ops (modes 528, 527)

Both live in `hexagon_torch.py` alongside the F-A5 ops. Mode is obtained ONLY
via `abi.resident_mode_for(<kernel_id>)`; the handler copies NO native numeric
logic — it validates operands, acquires the resident output, and calls
`module.context.invoke_resident(...)` with the ABI-bound mode. Off-board the
`_AttnResidentRunnerModel`-style runner applies the host oracle by mode.

### 1.1 Kernel-id constants (new, mirror F-A5 block)

```python
F_A6_LAYERNORM_KERNEL_ID = "f_a6_layernorm_f32"      # mode 528 (abi.py:176)
F_A6_LN_REQUANT_KERNEL_ID = "f_a6_ln_requant_u8"     # mode 527 (abi.py:177)
```

`abi.resident_mode_for("f_a6_layernorm_f32") == 528` and
`... ("f_a6_ln_requant_u8") == 527` (already bound; no abi.py edit needed).

### 1.2 Mode 528 — `layernorm_f32` (NEW 3-input handler)

Shape-generic strict-fp32 LayerNorm over the last dim; ONE kernel reused for
ln_1 and ln_2. gamma/beta are ordinary `[N]` fp32 operands (no ln_1/ln_2
constant bound). eps rides the ABI `eps`/scalar field exactly as `qk_scaled`'s
`scale` does (`hexagon_torch.py:1062-1074`).

- **Op schema:** `helion_hexagon::layernorm_f32(Tensor x, Tensor gamma,
  Tensor beta, int M, int N, float eps) -> Tensor`
- **Op body:** raises `DeviceDispatchError("unsupported-op", 0, "...resident
  hexagon kernel ... no CPU/host implementation")` (reached only for non-subclass
  inputs).
- **Fake/meta:** `x.new_empty((M, N), dtype=torch.float32)`.
- **Handler `_handle_layernorm`:**
  - `x, gamma, beta = args[0:3]`; `M, N = int(args[3]), int(args[4])`;
    `eps = float(args[5])`.
  - `module = _require_same_module([(x,"x"),(gamma,"gamma"),(beta,"beta")], ...)`.
  - `_require_dtype(x,"fp32",...)`, same for gamma, beta.
  - Shape guard: `tuple(x._resident.shape) == (M, N)`; `gamma`/`beta` length `N`
    (raise `DeviceDispatchError("shape", 0, ...)` on mismatch — mirrors
    `_handle_ctx_requant`).
  - `out = _acquire_output(module, POOL_ROLE_LN_OUT, (M, N), "fp32")`.
  - `mode = abi.resident_mode_for(F_A6_LAYERNORM_KERNEL_ID)`.
  - `module.context.invoke_resident(F_A6_LAYERNORM_KERNEL_ID,
    [x._resident.desc(), gamma._resident.desc(), beta._resident.desc()],
    out.desc(), mode=mode, M=M, N=N, K=0, eps=eps)`  ← eps carried in ABI scalar
    field (same call shape the attention `qk_scaled` handler already uses).
  - `_record_dispatch(module, func, kernel_id=F_A6_LAYERNORM_KERNEL_ID,
    mode=mode, handler="layernorm_f32")`; `return _wrap(out, module)`.
- **Off-board runner branch (RED model):**
  `mode == 528` → resolve x `(M,N)`, gamma/beta `(N,)` fp32 by fd+offset →
  `lnref.resident_layernorm(x, gamma, beta, eps=eps)` → write fp32 bytes to out.

> **eps plumbing note (open design point, resolved):** the existing handlers
> pass `M/N/K` positionally to `invoke_resident`; `qk_scaled` shows a float
> scalar is already carried through the ABI `eps` slot (kwarg `scale` mapped into
> the payload). The 528 handler carries eps identically. The RED runner reads
> `payload.get("eps", 0.0)` exactly like the mode-522 branch. No new ABI field.

### 1.3 Mode 527 — `ln_requant_u8` (mirrors `ctx_requant_u8`)

Requant fp32 LN output `[M,N]` → 776B u8 envelope (u8[M,N] ++ azp_u8 int32[M] ++
ascale fp32[M]); forwards to the frozen 516 requant core, own kernel-id/mode
(neither 526 nor 516).

- **Op schema:** `helion_hexagon::ln_requant_u8(Tensor x, int M, int N) -> Tensor`
- **Op body:** `DeviceDispatchError` (as the ctx-requant body).
- **Fake/meta:** `envelope_nbytes = M*N + M*8; x.new_empty((envelope_nbytes,),
  dtype=torch.uint8)` — identical to `_requant_u8_fake` / `_ctx_requant_u8_fake`.
- **Handler `_handle_ln_requant`:** byte-for-byte the `_handle_ctx_requant` shape,
  differing ONLY in kernel-id/role/handler-label:
  - `_require_dtype(x,"fp32",...)`; shape guard `(M,N)`;
    `envelope_nbytes = M*N + M*8`.
  - `out = _acquire_output(module, POOL_ROLE_LN_REQUANT_ENVELOPE,
    (envelope_nbytes,), "uint8")`.
  - `mode = abi.resident_mode_for(F_A6_LN_REQUANT_KERNEL_ID)`.
  - `invoke_resident(F_A6_LN_REQUANT_KERNEL_ID, [xr.desc()], out.desc(),
    mode=mode, M=M, N=N, K=0)`.
  - `_record_dispatch(..., handler="ln_requant_u8")`; `return _wrap(out, module)`.
- **Off-board runner branch:** `mode == 527` → `u8, azp_s8, ascale =
  lnref.resident_ln_requant_u8(x, M=M, N=N)` → pack `u8.tobytes() +
  int32([azp_s8+128]) + float32([ascale])` (the `ln_requant_envelope` layout,
  776B for M=1,N=768).

### 1.4 `_DISPATCH` entries (two each, `.default` + packet)

```python
torch.ops.helion_hexagon.layernorm_f32.default: _handle_layernorm,
torch.ops.helion_hexagon.layernorm_f32:         _handle_layernorm,
torch.ops.helion_hexagon.ln_requant_u8.default: _handle_ln_requant,
torch.ops.helion_hexagon.ln_requant_u8:         _handle_ln_requant,
```

### 1.5 New pool roles (seam only — no fixed pool this segment)

```python
POOL_ROLE_LN_OUT = "ln_out"                       # 528 fp32[M,N] output
POOL_ROLE_LN_REQUANT_ENVELOPE = "ln_requant_envelope"   # 527 776B u8 envelope
```

Both are DEFAULT roles used only by the no-pool branch of `_acquire_output`
(`module.allocator.empty`). ln_1 and ln_2 both dispatch 528 → default role
`ln_out`; the future two-arm/pooled segment will arm per-invoke overrides via
`set_next_output_role` to split ln1_out vs ln2_out into distinct frozen slots
(NOT this segment).

---

## 2. `resident_full_block_driver` — the 21-invoke chain

New module `resident_full_block_driver.py`, one public entrypoint:

```python
def run_full_block_residency_chain(session, fixture, pool=None) -> dict
```

Structure mirrors `resident_attention_driver.run_attention_residency_chain` and
`resident_mlp_driver.run_mlp_residency_chain`. The driver calls ONLY public
`torch.ops.helion_hexagon.*` ops on `HexagonDeviceTensor`s — NEVER
`invoke_resident`, NEVER `context`/`session`/runner directly, NEVER a host
oracle for a boundary value on any path.

### 2.1 Frozen 21-invoke public-op order

```text
528, 527,
520, 514, 521, 522, 523, 524, 526, 525, 514, 519,
528, 527,
513, 514, 515, 516, 517, 514, 519
```

Single-sourced from `resident_full_block_ref.BLOCK_INVOKE_ORDER`
(`resident_full_block_ref.py:50-53`) and the abi.py:168-170 comment. The driver
does NOT hold this tuple to drive control flow beyond issuing the ops in program
order; the ORDER EVIDENCE returned in the driver's evidence dict is
`[e["mode"] for e in module.ledger.dispatch_trace]` — derived from what actually
dispatched (as the F-A5.3 driver does, `resident_attention_driver.py:315-317`).

### 2.2 Residual / dual-consumer structure

```text
x1 = x0 + attn(ln_1(x0))    # attn_out = x1  (519 #1, addend = x0)
x2 = x1 + mlp(ln_2(x1))     # block_out = x2 (519 #2, addend = attn_out = x1)
```

- **x0** is consumed by (a) invoke #1 `layernorm_f32` (ln_1 input) AND (b) the
  attention `residual_add_f32` (519 #1 addend). x0's storage must stay live and
  un-recycled until the attention residual-add completes.
- **attn_out (=x1)** is consumed by (a) invoke #13 `layernorm_f32` (ln_2 input)
  AND (b) the MLP `residual_add_f32` (519 #2 addend). It must stay live until the
  MLP residual-add completes.

Both dual-consumer lifetimes are captured in the evidence dict (`.desc()` fd /
mapping_generation / byte_offset / logical_bytes / storage_bytes /
allocation_id + a `*_alive_through_last_consumer` bool), exactly as the F-A5.3
`kv_residency` dict captures the KV slab/read lifetime.

### 2.3 Sub-graph reuse

- Invokes 3..12 (attention 10) reuse the F-A5 ops verbatim
  (520,514,521,522,523,524,526,525,514,519), fed by the 527 requant of ln_1_out
  (NOT the standalone attention slice's torchao envelope).
- Invokes 15..21 (MLP 7) reuse the F-A4 ops verbatim
  (513,514,515,516,517,514,519), fed by the 527 requant of ln_2_out (NOT the
  standalone MLP slice's frozen C_FC fixture envelope).
- 514 (bias-add) appears 5× total, 519 (residual-add) 2×, 528 2×, 527 2× — same
  op, distinct invokes/shapes (the trace records each separately, as the F-A5.3
  `test_two_514_bias_adds_reuse_op_distinct_shapes` pins).

### 2.4 Envelope handoff at each LN→consumer boundary

The 528 fp32 output is requanted by 527 into a 776B u8 envelope whose
activation `[M,N]` and qparam (azp int32 + ascale fp32) are TWO VIEWS of the one
resident 776B output (`storage.view(shape, byte_offset=...)`), exactly as the
attention ctx envelope is split in `resident_attention_driver.py:289-293`. The
consumer projection (520 for ln_1, 513 for ln_2) reads act+qparam by those two
views — no host round-trip, no re-transfer.

---

## 3. Transfer window / lifecycle contract

Cold-loaded OUT of window (via `alloc.copy_from_host`, never counted, never
D2H):
- ln_1 gamma/beta, ln_2 gamma/beta (four fp32[768] operands)
- c_attn/c_proj weight blobs + biases; c_fc/c_proj (MLP) weight blobs + biases
- the two independent KV slabs (fp32[16,12,64] each, 49152B, distinct fds)

**Window opens** at the single block-input H2D: x0 fp32[1,768] / 3072B
(`window_open_event = "block_input_h2d"`).
**Window closes** at the single block-output D2H: block_out fp32[1,768] / 3072B
(`window_close_event = "block_out_d2h"`).

Ledger invariants (evidence dict, verified by RED tests):
- `h2d_count == 1`, `h2d_nbytes == (3072,)` (block input only; cold-loads
  excluded).
- `d2h_count == 1`, `d2h_nbytes == (3072,)` (block output only).
- `intermediate_host_bytes == 0` — ln_1_out, ln_1_env, all attention
  intermediates, attn_out, ln_2_out, ln_2_env, all MLP intermediates stay device
  resident; none touch the host.
- `kv_d2h_count == 0`; `weight_bias_gamma_beta_cold_load_out_of_window == True`;
  `kv_init_out_of_window == True`.
- `main_chain_entrypoint == "hexagon_device_tensor"`;
  `direct_invoke_resident_used == False`.

> **Contrast with the two standalone slices:** the attention driver counted 2
> H2D (776B cattn envelope + 3072B residual) and the MLP driver 2 H2D (776B cfc
> envelope + 3072B residual). In the full block those envelopes/residuals are
> produced ON DEVICE (527 requant of ln_1/ln_2; x0/attn_out resident), so the
> ONLY timed H2D is x0 and the ONLY D2H is block_out. This is the whole point of
> the slice — it removes the host round-trips at both LN boundaries.

---

## 4. Board-path guard

`chain_guard = rq8.board_path_guard() if ctx.is_board else
contextlib.nullcontext()` around the whole chain (as both existing drivers do).
On a board session the DSP authors every boundary and any host-oracle call fails
loud. The board path therefore has NO host reference for any of the 23 boundary
SHAs; off-board the oracle chain (`resident_full_block_ref._run_block_chain`
via a board-free `_recompute_boundaries`) IS the boundary value.

---

## 5. Fixture / material decision

**Decision: commit a new `test/qualcomm_f_a6_fixtures/` fixture directory** (bytes
+ `manifest.json` + `generate.py`), mirroring `qualcomm_f_a5_fixtures/`.

Rationale: the host-only reference test
(`test_qualcomm_hexagon_f_a6_1_full_block_ref.py`) drives
`generate_full_block_material_and_goldens(...)`, which does a live HF download of
`openai-community/gpt2` — the environmental off-board hang B and A both observe
(waits on an RPC/inet listener). A driver RED test that reruns that path would
hang identically. A committed fixture directory makes the driver test
self-contained and board-free, matching how F-A4.3/F-A5.3 tests load bytes.

Fixture contents (all fp32/int8/uint8 raw bytes, from A's own checkpoint via the
F-A6.1 material generator, NOT copied from B's freeze dir):
- `x0.bin` fp32[1,768] (block input, the single H2D)
- `ln1_gamma.bin`, `ln1_beta.bin`, `ln2_gamma.bin`, `ln2_beta.bin` fp32[768]
- `cattn_blob.bin`, `cattn_bias.bin`, `acproj_blob.bin`, `acproj_bias.bin`
  (attention weights/biases)
- `cfc_blob.bin`, `cfc_bias.bin`, `mcproj_blob.bin`, `mcproj_bias.bin`
  (MLP weights/biases)
- `k_slab_init.bin`, `v_slab_init.bin` fp32[16,12,64]
- `manifest.json` (sha256 per file)

> Until the fixture is committed (which is CODE, deferred to GREEN per the gate),
> the RED tests reference the fixture loader + the frozen boundary SHAs from
> `resident_full_block_ref` / the F-B7.1 goldens; they FAIL because
> `run_full_block_residency_chain` and the 528/527 ops do not yet exist. That is
> the intended RED state. **No fixture bytes are committed in F-A6.3a** — the RED
> file may construct minimal material inline or xfail on the missing loader; the
> committed fixture lands with GREEN.

Frozen boundary goldens the chain must reproduce (F-B7.1 SEGMENT_PASS):
`attn_out = e2de6318…` (UNCHANGED), `ln1_out = afac98b9…`, `ln2_out =
ccaaa5e0…`, `ln2_env = 86a8f8ec…`, `ln1_env = 564ae172…` (UNCHANGED),
`block_out = 14dd915f…`.

---

## 6. RED test plan (`test_qualcomm_hexagon_f_a6_3_driver.py`)

A `_FullBlockResidentRunnerModel(ObservableSessionMixin)` extends the F-A5.3
`_AttnResidentRunnerModel` with two new mode branches:
- `mode == 528` → `lnref.resident_layernorm(x, gamma, beta, eps=eps)`
- `mode == 527` → `lnref.resident_ln_requant_u8(x, M=M, N=N)` → pack 776B

and REUSES the existing 513/514/515/516/517/519/520-526 branches unchanged.

RED assertions (all FAIL today — no driver, no ops):

1. **21-invoke order (derived):** `tuple(ev["kernel_invoke_order"]) ==
   (528,527,520,514,521,522,523,524,526,525,514,519,528,527,513,514,515,516,517,
   514,519)`; `len(ev["dispatch_trace"]) == 21`; `[e["mode"] for e in trace]`
   equals the same tuple; and the split o[0:2]/o[2:12]/o[12:14]/o[14:21] matches
   the ref test's sub-order split.
2. **Order is derived not asserted:** the tuple comes from
   `module.ledger.dispatch_trace`, and a control test scrambling program order (if
   feasible) changes the trace — i.e. the driver does not hold a prefilled order.
3. **Mode 518 never appears** in modes or trace.
4. **Single H2D / single D2H:** `h2d_count==1`, `h2d_nbytes==(3072,)`,
   `d2h_count==1`, `d2h_nbytes==(3072,)`, `intermediate_host_bytes==0`,
   `kv_d2h_count==0`.
5. **Cold-load out of window:** `weight_bias_gamma_beta_cold_load_out_of_window`
   and `kv_init_out_of_window` both True; `window_open_event=="block_input_h2d"`,
   `window_close_event=="block_out_d2h"`.
6. **Dual-consumer alias/lifetime:** x0 alive through the attention 519;
   attn_out alive through the MLP 519 (fd/generation/offset/span stable across
   both consumers; `x0_alive_through_last_consumer` and
   `attn_out_alive_through_last_consumer` True).
7. **attn_out is BOTH ln_2 input and MLP residual addend:** the ln_2 528 input
   desc and the MLP 519 addend desc share attn_out's fd + allocation_id +
   generation.
8. **Envelope handoff:** each LN 527 envelope's act view + qparam view share the
   one 776B resident output's fd/generation (offset 0 and offset M*N).
9. **Entry / no host substitute:** `main_chain_entrypoint ==
   "hexagon_device_tensor"`, `direct_invoke_resident_used == False`.
10. **Per-boundary numerics:** u8 boundaries byte-exact vs the frozen SHAs
    (ln1_act_u8, ln2_act_u8, ctx_act_u8, mlp_act_u8, + intermediate int
    boundaries); fp32 boundaries (ln1_out, ln2_out, attn_out, block_out, …) under
    the frozen judge (F-B7 fp32 tol for LN outputs, envelope-relational for LN
    envelopes, F-B6/F-B5 judges for attention/MLP boundaries); final
    `block_out_sha256 == 14dd915f…`, `attn_out_sha256 == e2de6318…`.
11. **Pool seam optional:** `run_full_block_residency_chain(..., pool=None)`
    runs over a fresh context/allocator; `ev["pool_enabled"] is False`;
    `block_out_sha256` matches. No fixed pool implemented.
12. **Zero drift:** importing/using the new ops leaves the F-A5 attention driver
    test, the F-A4 MLP driver test, the ABI mode map, and
    `RESIDENT_VALID_MODES` unchanged (a drift-pin test asserting the existing
    dispatch/ABI/mode tables still resolve identically).

---

## 7. Convergence order (per Tech-Lead)

A finishes RED (this segment) → B freezes F-B7.4 runtime ruler (releases A's
F-A6.3 GREEN) → A implements the 528/527 ops + `resident_full_block_driver` GREEN
→ B independently verifies the 21-invoke trace, alias/lifetime, transfer ledger,
and per-boundary numerics. No fixed-pool / two-arm / board perf before F-A6.3
passes. Phase F not concluded.
