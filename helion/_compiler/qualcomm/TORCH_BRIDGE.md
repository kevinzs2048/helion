# S0/S0a: the PyTorch bridge to the Hexagon Q8/Q4 kernels

Host only. No board, no SDK, no adb, no resident runner — everything here runs
through `execution="host"`, which is the same documented semantics the device
implements. Target of the eventual device path: **QCS8550, Hexagon v73 DSP/HVX**.

## The frozen math contract

The kernels take **uint8 activations with no zero point** (M5-B chose that);
torch produces **int8**, per token, symmetric or asymmetric. That gap is this
module and nothing else — no kernel, ABI, blob-format or numerics-status change.

```
u8[m,k] = q_s8[m,k] + 128            exact: [-128,127] -> [0,255]
z_u8[m] = z_s8[m]  + 128

desired[m,n] = ascale[m] * Σ_d (partial_u8[m,d,n] - z_u8[m]*sumw[d,n]) * wscale[d,n]

corr[n] = Σ_d sumw[d,n] * wscale[d,n]        ← per column, per weight, at load
out    -= (ascale[m] * z_u8[m]) ⊗ corr[n]
```

`sumw` has been in every blob since M5 (`HPK_W_SUMW_*`), validated and never
consumed; this is what it was for. The correction is **rank one**, and stays rank
one for a per-token `z_s8[m]` because `z` is indexed only by `m` — so asymmetric
activations cost exactly what symmetric ones do.

`corr` accumulates over `d` **ascending, in fp32**, deliberately: that is the
order `f32_epilogue.reference_fp32_ops` uses, and the correction is subtracted
from that epilogue's result. Summing in fp64 would be more accurate in isolation
and less faithful in context.

Fail-loud, not repaired: uint8 input (already offset — offsetting twice is a
silent 128-count bias), a zero point outside `[-128, 127]`, shape disagreement
between `q`, `scale` and `zero_point`, a non-finite scale, and a correction whose
length is `D` or `K` rather than `N`.

## What this is not

**Not bit-exact.** The device collapses the `d` axis before the per-`d` term can
be subtracted, so the correction is applied afterwards in a different association
order. The M5 staged bit-exact judge does not apply here and is not reused.

## The acceptance gate: a bound derived from the arithmetic

The full-scale criterion below is kept as a **diagnostic**. The gate is an
independent bound that no corpus voted on:

```
B = safety · γ(D+3) · |ascale| · (S_partial + S_corr) + safety · ulp32(reference)
S_partial[m,n] = Σ_d |partial_u8[m,d,n] · wscale[d,n]|
S_corr[m,n]    = |z_u8[m]| · Σ_d |sumw[d,n] · wscale[d,n]|
γ(k) = k·u / (1 − k·u),   u = 2⁻²⁴
```

`k = D + 3` counts the roundings on each ascending fp32 chain: `D` products,
`D−1` additions, the multiply by `ascale`/`z_u8`, and the final subtraction. The
`ulp32` term covers the representation of the result itself, which no relative
bound can absorb.

**`safety = 2.0` was fixed on the development corpus and then frozen.** On the
S0 cases the worst `|err|/B` at `safety=1` was 0.3717 — the bound already held
with 2.7× margin before any factor was applied. Only afterwards was it evaluated
on a **held-out corpus that took no part in choosing it**: different weight
patterns (uniform, bimodal, sparse, cancelling, alternating), extreme zero points
(−128, +127, per-token random), and `D` = 1, 2, 3, 8, 12.

| case | p50 | p90 | p99 | max |
|---|---|---|---|---|
| D1 N64 uniform sym Q8 | 0.0369 | 0.0893 | 0.1361 | 0.1690 |
| D2 N128 bimodal extreme_lo Q8 | 0.0330 | 0.0811 | 0.1197 | 0.1511 |
| D3 N3072 sparse extreme_hi Q8 | 0.0242 | 0.0663 | 0.1115 | 0.1849 |
| D8 N192 cancelling asym Q8 | 0.0131 | 0.0366 | 0.0641 | 0.1198 |
| D12 N64 alternating sym Q8 | 0.0166 | 0.0434 | 0.0699 | 0.0843 |
| D1 N64 uniform extreme_hi Q4 | 0.0332 | 0.0796 | 0.1177 | 0.1219 |
| D2 N128 cancelling asym Q4 | 0.0357 | 0.0836 | 0.1290 | 0.1595 |
| D3 N192 alternating extreme_lo Q4 | 0.0370 | 0.0832 | 0.1269 | 0.1553 |
| D8 N128 sparse sym Q4 | 0.0116 | 0.0322 | 0.0509 | 0.0613 |
| D12 N64 bimodal asym Q4 | 0.0064 | 0.0202 | 0.0354 | 0.0624 |

Held-out worst **0.1849 ≤ 1**. The bound is also asserted not to be vacuous
(something must approach it), and an injected correction error must break it.

That control needed fixing too: the first version injected into the
**cancelling** corpus, where `sumw ≈ 0` and therefore `corr ≈ 0` — a *relative*
perturbation of a near-zero vector is a near-zero perturbation, so the control
passed while testing nothing. It now selects the case with the largest
correction and **asserts that premise** before relying on it.

## The full-scale criterion (diagnostic only now)

```
max_abs_err  <=  atol + rtol_fs * max|reference|         atol=1e-6, rtol_fs=1e-5
```

Judged against the **full scale of the output**, not element by element. The
first version of this file did the obvious thing — `abs_err <= atol + rtol*|ref|`
per element — and it was wrong in a way worth recording: outputs contain
near-zero elements produced by cancellation, where a tiny absolute error is an
enormous *relative* one. Measured, Q4/K768/N3072/asymmetric: per-element
`max_rel` = **4.675e-01** while `max_abs` = **8.6e-07** against a full scale of
0.78. The per-element criterion passed it — and would have passed nearly
anything, since `atol` dominated by ~2700×.

Constants are derived from measurement, not tuned until green. Worst
`max_abs / max|ref|` over the whole S0 matrix:

| | worst max_abs | full scale | ratio |
|---|---|---|---|
| Q8 | 6.197e-06 | 12.7 | 4.9e-07 |
| Q4 | 8.592e-07 | 0.784 | **1.1e-06** |

`rtol_fs = 1e-5` sits **9.1×** above the worst measured value. `max_rel` and
`rel_rms` are still computed and reported — they are diagnostics, not the gate.

The gate is guarded by its own test: a correction wrong by **one part in
100,000** must be caught (it is — `max_abs` 4.4e-04 against a bound of 1.3e-04),
and the headroom is asserted to stay between 2× and 100× so the gate can be
neither flaky-tight nor decorative.

## The dispatcher boundary

```
helion_hexagon::quantized_linear(
    Tensor x_q,            # contiguous int8    [M, K], per token
    Tensor x_scale,        # contiguous fp32    [M]
    Tensor x_zero_point,   # contiguous int32   [M], SIGNED domain [-128, 127]
    str    handle_id,      # content cache id
    int    n,
    str    execution,      # "host" | "device"
    str    path            # "slow" | "fast_fake" | "fast" | "auto"
) -> Tensor                # contiguous fp32 [M, N]
```

Operand types are **frozen and checked**: no implicit cast, no broadcast, no
silent copy of a non-contiguous view, no non-CPU tensor. A quiet `.to()` would
hide exactly the failures this contract exists to catch.

**Neither a `PackedWeightHandle` nor the correction crosses the boundary.** The
correction used to be an argument, and that was a hole: a caller could pass
weight A's handle id with weight B's correction and every check would pass — the
registry would find a valid handle and the blob validator would approve valid
bytes. The correction is a property of the weight, so it is derived once at
registration from that weight's own validated blob and stored beside it; the
entry's identity is `handle.cache_id + sha256(correction)[:16]`, and a
correction mutated after registration is caught by re-hashing on every call.

`path` is an explicit argument so S1's Judge-3 can select slow / fast_fake / fast
without a hidden global. The handle lives in a
process-local registry keyed by its **content** cache id, so it survives
`state_dict`/`load_state_dict`, `deepcopy` and re-materialisation — none of which
preserve Python object identity. Registering the same content twice is idempotent
by construction; registering different bytes under the same id raises.

The **fake/meta implementation touches neither the registry nor a device** — it
returns a shape and a dtype. A fake kernel that consulted the registry would fail
on any traced module whose weights had not been registered yet, and would do it
as a confusing tracing error.

Scope: **eager inference only.** No autograd, and no `torch.compile` support is
claimed; the fake impl is registered because it is cheap and correct, not because
a compiled path has been verified.

## GPT-2, by shape

The orientation trap, handled in exactly one function (`torch_module.weight_kn`):

| module | `weight.shape` | forward | transpose |
|---|---|---|---|
| `transformers.Conv1D` | `[K, N]` (in, out) | `addmm(bias, x, W)` = `x @ W` | **no** |
| `torch.nn.Linear` | `[N, K]` (out, in) | `x @ W.T + b` | **yes** |

Getting this backwards does not crash — at `c_proj` (768×768) it is even
shape-valid — it silently computes a different matmul. A coordinate-anchor test
packs a weight whose every element encodes its own `(k, n)` and asserts it
survives Conv1D and Linear, pack and unpack, unswapped.

| layer (×12 blocks) | type | weight | K | N | K%256 | N%64 | verdict |
|---|---|---|---|---|---|---|---|
| `attn.c_attn` | Conv1D | (768, 2304) | 768 | 2304 | 0 | 0 | **accept** |
| `attn.c_proj` | Conv1D | (768, 768) | 768 | 768 | 0 | 0 | **accept** |
| `mlp.c_fc` | Conv1D | (768, 3072) | 768 | 3072 | 0 | 0 | **accept** |
| `mlp.c_proj` | Conv1D | (3072, 768) | 3072 | 768 | 0 | 0 | **accept** |
| `lm_head` | Linear | (50257, 768) | 768 | 50257 | 0 | **17** | **refuse** |

48 projections accepted; `lm_head` refused because `50257 % 64 = 17`. This is
**mixed execution** and must be described as such: embeddings, LayerNorm,
softmax, GELU, the attention product, sampling **and `lm_head`** stay on the
PyTorch path. Qwen2.5-0.5B is excluded entirely (hidden 896, `896 % 256 = 128`)
and must not be admitted by padding or a silent reshape.

`swap_layers(..., strict=False)` (AUTO) leaves an unrepresentable layer as the
original module and reports nothing for it; `strict=True` (FORCE) raises. It
never substitutes a different computation silently.

## Files

| file | role |
|---|---|
| `activation_bridge.py` | the frozen contract, the correction, the criterion |
| `torch_op.py` | the custom op, the fake impl, the content-keyed registry |
| `torch_module.py` | audit, the single orientation point, weight quantization, `HexagonQuantizedLinear`, swap policy |
| `test/test_qualcomm_torch_bridge.py` | S0, 29 host-only tests — the **development** corpus |
| `test/test_qualcomm_torch_contract.py` | S0a, 23 tests — held-out bound, identity, recovery, frozen types, route evidence |

## Route evidence

`HexagonQuantizedLinear.last_route_evidence` reports, taken **from the run** and
never inferred from timing or output: `execution`, `requested_path`,
`selected_path`, `mode`, `executed_mode`, `handle_id`, `correction_sha256`,
`registry_identity`, `session_id`, `request_id`, `rpc_count`, `fallback_lanes`,
`partial_ddr_bytes`, `canary_ok`, `invoke_us`, `device_weight_resident_hit`,
`device_weight_upload_bytes`. It is recorded as a side effect on the registry
entry — correct in eager, wrong under tracing, which is one more reason no
`torch.compile` support is claimed.

Next: **S1** — one real GPT-2 `mlp.c_fc` through this op on the board.
