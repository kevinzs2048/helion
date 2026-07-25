<!--
  READ-ONLY DESIGN SURVEY. No mode/kernel/dispatcher implementation. Docs-only.
  SURVEYS the next thin-slice: a single GPT-2 transformer block full decode
  chain (attention -> residual -> ln_2 -> MLP -> residual), M=1, board-free scope.
-->

# Phase F-A6a — Full GPT-2 block decode chain, read-only design survey

**Track:** Worker-A (compiler emitter / runtime). Docs-only, read-only survey.
NO implementation of any mode / kernel / dispatcher / handler. This survey only
inventories what exists, what is missing, and how the pieces would compose. It
does not bind a single ABI mode number, register an op, or touch a golden.

## 0. Where we are (cited, not claimed)

- MLP thin-slice (modes `513→514→515→516→517→514→519`): real-board PROMOTE at
  F-B5.7 (`f36c18e8`).
- Attention/KV thin-slice (modes `520→514→521→522→523→524→526→525→514→519`):
  board-free implementation + lifecycle accepted by F-B6.6 `794fec7d`
  (LIFECYCLE_SEGMENT_PASS). **No** real-board correctness or attention perf yet.

Both are *sibling subsegments of the same GPT-2 layer 0*. F-A6 is the first slice
that **joins** them into one decode of a full transformer block, exposing three
things neither sibling needed: LayerNorm on device, cross-subgraph activation
handoff, and cross-token KV state across a token loop.

## 1. Target chain — one block, one decode token (M=1)

GPT-2 block forward (pre-LN architecture):

```
x0  = residual (block input)             fp32[1,768]
a   = attention(ln_1(x0), past_kv)       -> attn_out fp32[1,768]   [F-A5.4 slice]
x1  = x0 + a                             residual #1  fp32[1,768]
m   = mlp(ln_2(x1))                      -> mlp_out fp32[1,768]     [F-A4 slice]
x2  = x1 + m                             residual #2  fp32[1,768]   block output
```

The two existing slices already cover `attention(...)` and `mlp(...)` plus both
residual adds (mode 519 is shape-generic `[1,768]`). What is NOT yet on device is
the glue: **`ln_1`, `ln_2`**, and the **activation handoff** between the four
subgraphs, and the **KV state advance** that makes a *second* token possible.

## 2. Gap inventory

### 2.1 LayerNorm — MISSING on device (the primary gap)

- Today `resident_attention_ref.py` obtains `ln_1 out` from a **host** PyTorch
  forward hook on `blk.ln_1` (`resident_attention_ref.py:376-380`); the resident
  chain is fed `ln1_out` as an already-normalized host input
  (`_run_attn_chain(..., ln1_out=...)`, `:425`). So **LayerNorm has never run as a
  device kernel** — it is currently a host precompute that the thin-slice imports.
- A full block needs TWO LayerNorms on device: `ln_1` before attention and `ln_2`
  before MLP. Both are `[1,768]` fp32 → fp32, elementwise:
  `y = (x - mean) / sqrt(var + eps) * gamma + beta`, reduction over the 768 hidden
  dim, `eps = 1e-5` (GPT-2), per-row mean/var (M=1 ⇒ one row).
- Design questions to resolve in F-A6.1 (NOT here): fp32 accumulation for
  mean/var (match the fp64-vs-fp32 faithfulness discipline used for softmax in
  F-A5.3); whether `ln_1`/`ln_2` are one shape-generic kernel invoked twice (like
  514/519 reuse) or two identity-distinct modes; gamma/beta as
  session-persistent weight roles (like cattn_blob/bias).

### 2.2 Cross-subgraph activation / envelope handoff

- Attention emits `attn_out` fp32[1,768]; MLP's first kernel (mode 513) consumes a
  **u8 activation envelope** (776 B: u8[1,768] ++ azp int32 ++ ascale fp32), same
  as attention's mode-520 input. So joining attention→MLP requires a
  **requantize-to-envelope** step on the residual-#1 output before `ln_2`/MLP —
  OR `ln_2` outputs the envelope directly.
- Precedent exists: mode 526 (`ctx_requant_u8`) already produces exactly this
  776 B envelope inside the attention slice. The open design choice is whether the
  block reuses a requant kernel at the ln_2 boundary or folds requant into ln_2.
- The two slices currently each OWN their envelope role
  (`cattn_act_envelope`, and MLP's `cfc_activation_envelope`). In a joined block
  these become *interior* activations that must move resident (descriptor-only),
  not H2D — the whole point of residency. The transfer ledger for a full block
  should show H2D only for the block input envelope + weights, D2H only for the
  block output; every inter-subgraph activation stays resident.

### 2.3 KV cross-token state + token-loop interface

- F-A5.4 KV slabs are session-persistent fp32[16,12,64] (capacity 16), appended
  in place at `append_byte_offset=18432` (position for a single decode step). The
  slab lifecycle is **within one decode**; there is no token loop yet.
- A real decode advances `append_pos` each token and reads the growing prefix
  (`read = leading logical prefix; append_pos < C`, `resident_attention_ref.py:206`).
  F-A6 must define the **token-loop interface**: who owns `append_pos`, how the
  read-view span grows per token (span = `append_pos × 3072`), and how the pool
  keeps the two slabs pinned across the whole loop (not per-arm).
- Capacity-16 means at most 16 decode tokens before a slab-growth / eviction
  policy is needed — explicitly OUT of scope for the first full-block slice
  (single-token join first, multi-token loop second).

## 3. Composition sketch (design only)

A joined single-token block decode, resident:

```
in: block_input_envelope (u8 776B, H2D)   + persistent weights/KV (cold, out-of-window)
  ln_1     [1,768] fp32   (NEW device kernel; today host precompute)
  520..525 attention/KV   (F-A5.4, unchanged) -> attn_out fp32[1,768]
  519      x1 = x0 + attn_out                 (reuse, shape-generic)
  ln_2     [1,768] fp32   (NEW device kernel)
  requant  x1 -> u8 envelope 776B (reuse 526-style OR fold into ln_2)
  513..517 MLP            (F-A4, unchanged)    -> mlp_out fp32[1,768]
  519      x2 = x1 + mlp_out                   (reuse) -> block output
out: x2 fp32[1,768] (D2H, sole final transfer)
```

New kernels needed: **ln_1, ln_2** (and possibly one requant reuse at the ln_2→MLP
boundary). Everything else is reuse of the two accepted slices. Mode numbers,
kernel-ids, identity SHAs, dispatcher ops, and handlers are all deferred to the
implementation phases — this survey binds none of them.

## 4. Proposed slice ordering (for Tech-Lead / B scheduling, not executed here)

1. **F-A6.1** — LayerNorm host reference + identity: numeric oracle for `ln_1`/
   `ln_2` fp32, board-free goldens, faithfulness discipline (fp32 accum).
2. **F-A6.2** — native LayerNorm kernel(s) + DSP routing.
3. **F-A6.3** — dispatcher op(s) + `__torch_dispatch__` handler(s) for LN.
4. **F-A6.4** — joined single-token block driver (attention→519→ln_2→MLP→519),
   resident activation handoff, one block-input envelope H2D / one block-output
   D2H; two-arm soak over a joined pool.
5. **F-A6.5** — token-loop interface: `append_pos` advance, growing KV read-view,
   slabs pinned across the loop (multi-token decode).

## 5. Scope guardrails (this document)

- Read-only. No mode/kernel/dispatcher/handler/golden touched or proposed as
  binding. No board, no push, no B-file edits.
- Cites F-B6.6 `794fec7d` lifecycle PASS and MLP PROMOTE `f36c18e8`; claims NO new
  correctness or performance result.
- Phase F NOT concluded: full decode, cross-layer/cross-token residency, and
  end-to-end token/s all remain open.
