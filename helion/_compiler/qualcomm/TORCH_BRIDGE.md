# S0: the PyTorch bridge to the Hexagon Q8/Q4 kernels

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

## The acceptance criterion, and why it is shaped this way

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
    Tensor x_q,            # int8 [M, K], per token
    Tensor x_scale,        # fp32 [M]
    Tensor x_zero_point,   # int   [M], SIGNED domain
    Tensor correction,     # fp32 [N]
    str    handle_id,      # content cache id
    int    n,
    str    execution       # "host" | "device"
) -> Tensor                # fp32 [M, N]
```

**A `PackedWeightHandle` never crosses the boundary.** The handle lives in a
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
| `test/test_qualcomm_torch_bridge.py` | 29 host-only tests |

Next: **S1** — one real GPT-2 `mlp.c_fc` through this op on the board.
