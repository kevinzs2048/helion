# Plan: running a real PyTorch model layer on the Hexagon int8/int4 kernels

Target: **QCS8550, Hexagon v73 DSP/HVX**. Branch `qualcomm-torch-integration`,
cut from `a8e0dd4f` (M5 + M6). Nothing here is implemented yet — this is the
proposal, and it is written so the parts that are *measured* can be told from the
parts that are *proposed*.

## 0. One framing correction, before anything else

The phrase "接 Helion codegen 的 int8/int4 核" can mean two different things, and
this repo currently supports only one of them. Both are real goals; they are not
the same amount of work, and conflating them would make the first milestone look
like it proved something it did not.

There are **two disjoint stacks** in `helion/_compiler/qualcomm/`:

| | Path A — the `@helion.kernel` compiler | Path B — the quantized API |
|---|---|---|
| entry | `@helion.kernel(backend="qualcomm")` | `quantized_api.hexagon_quantized_matmul(...)`, called by hand |
| what it emits | Triton-shaped Python → C++ | hand-written C source strings (`fused.py`, `f32_epilogue.py`, `q8_partial.py`) |
| what compiles it | **host `g++`, x86** (`hexagon_jit.py:115`) | Hexagon cross toolchain (`device/hexagon_cross.py`) |
| where it runs | **the development machine's CPU**, via ctypes | **the DSP**, via FastRPC + resident runner |
| path taken | `PATH_SLOW`, hard-coded (`hexagon_jit.py:80`) | fused HVX modes 16/17 |
| HVX intrinsics | emitted as text, unreachable, would not compile under host g++ | real, bit-verified on silicon (M5) |

So: **what has been verified on v73 silicon is Path B's hand-written C, not code
emitted by Helion's kernel compiler.** Path A has never cross-compiled, never
touched the board, and its FAST branch assumes a packed weight layout that no
launcher produces. Neither path is connected to PyTorch dispatch — the only
`torch.library` use in the repo is the Pallas/TPU capture
(`helion/runtime/_tpu_compile_capture.py:35`), gated on `backend == "pallas"`.

That gives two gaps:

* **Gap A — dispatch.** The verified kernels are reachable only by importing a
  module and calling a function. No torch op, no module, no model can route to
  them. *This is what stands between us and "a real model layer runs on the DSP".*
* **Gap B — Helion's compiler → silicon.** The `@helion.kernel` path does not
  target Hexagon at all. Closing it means a Hexagon cross-compiling launcher,
  making `PATH_FAST` reachable, and having some launcher actually produce packed
  weights.

**Recommendation: do Gap A first (stages S1–S3 below), and treat Gap B as a
separate, later project with its own plan.** Gap A delivers a real PyTorch model
doing real inference on the DSP with numerics we already trust. Gap B is the
deeper "Helion compiles it" claim, and doing it first would mean re-deriving on
the compiler path everything M5 already proved on the hand-written path.

I want Tech Lead to rule on this explicitly, because it determines what we may
claim when S3 is green.

## 1. The enabling result: torch's int8 activations fit the uint8 kernel unchanged

This was the thing most likely to force a kernel change, so it was measured
first, on the host, before any plan was written.

The kernel's contract is `uint8` activations with **no zero point** (M5-B chose
this deliberately), while every torch quantization flow produces **int8**
activations, symmetric or asymmetric, quantized per token. The device computes:

```
out[m,n] = ascale[m] * Σ_d ( partial[m,d,n] * wscale[d,n] )
partial[m,d,n] = Σ_{k ∈ block d} a_u8[m,k] * w_i8[k,n]
```

Carry the int8 activation as `a_u8 = x_i8 + 128` — exact, since `[-128,127] →
[0,255]` — and the identity the packer already documents
(`pack_format.py:322`, "`sum_k (a_k - z) * w_k == vrmpy_result - z * sumw`")
gives:

```
y[m,n] = ascale[m] * Σ_d wscale[d,n] * (partial[m,d,n] - z[m]*sumw[d,n])
       = device_out[m,n]  -  (ascale[m] * z[m]) * C0[n]
C0[n]  = Σ_d wscale[d,n] * sumw[d,n]          ← per COLUMN, from the blob
```

Two things follow, and they are why this is cheap:

1. `sumw` is **already in every blob** (`HPK_W_SUMW_*`), validated but until now
   unused. `C0` is computed once per handle at load time.
2. The correction is **rank one** — an outer product of a per-row vector and a
   per-column vector — and it stays rank one whether the activation zero point is
   the constant 128 (symmetric) or a per-token `zp[m]` (asymmetric), because `z`
   is indexed only by `m`. **So both torchao activation mapping types work with
   no kernel change, no protocol change, and no new device code.**

Measured on the host (`execution="host"`, which is the frozen documented
semantics), against a torch-style dequantised group-wise reference:

| case | shape | max rel err, corrected | uncorrected |
|---|---|---|---|
| Q8 | M6 K512 N128 | 1.904e-05 | 1.311 |
| Q8 | M4 K768 N3072 (GPT-2 `mlp.c_fc`) | 2.973e-04 | 1.65 |
| Q4 | M4 K768 N3072 | 1.161e-03 | 2.91 |

The corrected error is fp32 rounding of the correction term, not a semantic
error; uncorrected the answer is wrong by more than 100 %, which is the point of
showing that column.

**It is not bit-exact, and the plan must not pretend otherwise.** The device
collapses the `d` axis before we can subtract a per-`d` term, so the correction
is applied after the fact, in a different association order than the reference.
See §5 for how that gets judged instead of hand-waved.

## 2. Carrier check: which real model can actually enter this regime

Before choosing a model, check the shape contract can be met — `K % 256 == 0`
(the K-block) and `N % 64 == 0` (the N-tile). Locally available models:

| model | hidden (=K) | K % 256 | FFN (=N) | N % 64 | usable |
|---|---|---|---|---|---|
| **gpt2** (local HF cache) | 768 | **0** | 3072 | 0 | **yes — every Linear fits** |
| Qwen2.5-0.5B-Instruct (local) | 896 | **128** | 4864 | 0 | **no** — K not a multiple of 256 |

GPT-2's `c_attn` (768→2304), `c_proj` (768→768) and `mlp.c_fc` / `mlp.c_proj`
(768→3072, 3072→768) all satisfy both constraints. Qwen2.5-0.5B cannot run any
hidden-dim Linear on this kernel without K padding or a K_BLOCK change; that is a
separate piece of work and is explicitly **out of scope** here.

`M` (tokens) is unconstrained by routing — `routing.decide()` keys on
`k`, `n`, `layout_id`, `arch`, `act_dtype` only, never `M`. M6-T2 measured a
`M=512, K=256, N=512` call on silicon returning a 1,398,104-byte reply
bit-exact, so a 512-token sequence is already demonstrated on the board.

## 3. Where to attach to PyTorch

**Proposal: a `torch.library.custom_op`, plus a `nn.Module` that owns the packed
handle. Not the aten `mm` matcher.**

The matcher route is already known to be a dead end and it is worth stating why
rather than rediscovering it: the M5-F1.0 audit found the matched `mm(uint8,
int8)` subgraph **carries no scale of either kind** — no activation scale, no
weight scale, no packer call anywhere in the production chain
(`quantized_api.py:1-8`, `device/README.md`). A pattern match on `mm` therefore
cannot express what the kernel needs, and supplying a scale would mean inventing
a number the caller never gave. `routing.decide()` returns `Path.LEGACY` by
default for exactly this reason.

A custom op does not have that problem: the scales are explicit arguments.

```
helion_hexagon::quantized_linear(
    Tensor x_q,          # int8 [M, K], per-token
    Tensor x_scale,      # fp32 [M]
    Tensor x_zero_point, # int32 [M]  (all-128 for the symmetric case)
    Tensor packed,       # opaque uint8 blob (the PackedWeightHandle bytes)
    Tensor correction,   # fp32 [N]   -- C0, derived from the blob at load time
    int    K, int N, int layout_id
) -> Tensor              # fp32 [M, N]
```

with `torch.library.register_fake` for shape/meta propagation (needed for
`torch.compile` and for `meta` tracing), and a `HexagonQuantizedLinear(nn.Module)`
holding the handle, the correction vector and the session. `torch 2.12.0+cpu` and
`torchao 0.17.0` are installed, and `torch.library.custom_op` / `register_fake`
are both available (checked).

Quantization is expressed with **`torchao.quantization.Int8DynamicActivationIntxWeightConfig`**,
which is exactly this shape: per-token int8 dynamic activation, group-wise
symmetric weights along K. `weight_granularity=PerGroup(256)` matches K_BLOCK;
`weight_mapping_type=SYMMETRIC` matches the blob's no-weight-zero-point contract;
`weight_dtype=torch.int8 | torch.int4` covers both of Kevin's targets. We consume
torchao's chosen qparams rather than inventing our own, so the comparison against
a torch reference is meaningful.

Open question for Tech Lead: whether to also register a `torch.compile` backend
or an FX pass that swaps `nn.Linear` → `HexagonQuantizedLinear`. My proposal is
**no, not yet** — a plain module swap (`torchao.quantize_` style) is enough for
S1–S3 and keeps the failure surface small.

## 4. Stages

Each stage is a commit with its own evidence, on the board, and nothing later
starts before the earlier one is green.

**S0 — bridge, host only, no board.** Land `activation_bridge.py`: derive `C0`
from a handle, apply the rank-1 correction, and refuse mismatched shapes/dtypes
loudly. Judge against a dequantised torch reference at Q8 and Q4 on GPT-2 shapes.
No device involved, so this can be a normal pytest file. *This stage is what makes
the §1 result a committed, tested property rather than a probe I ran once.*

**S1 — the custom op and one quantized Linear, on silicon.** Register
`helion_hexagon::quantized_linear` + `register_fake`; add
`HexagonQuantizedLinear` with `from_float()`/`from_torchao()`. Take **one real
GPT-2 Linear's actual weights** (`h.0.mlp.c_fc`, 768→3072), quantize with
torchao, run it on the DSP through the op. Accept on: output matches the torchao
reference module within the stated criterion (§5), the op is reachable via
`torch.ops.helion_hexagon.quantized_linear`, and `register_fake` gives the right
meta shape.

**S2 — one whole GPT-2 block.** Swap every Linear in `transformer.h[0]` (4 of
them) and run the block against the unmodified fp32 block on the same input.
Accept on the block output criterion, plus: every one of the four routed to the
device (evidence-counted, not assumed), and the residual/LayerNorm path untouched.

**S3 — the whole model, real inference.** Swap all 48 Linears, run a real forward
over a real tokenized prompt, and compare **logits** and **greedy token ids**
against the fp32 model and against the torchao-quantized-on-CPU model. Accept on:
identical greedy token ids vs the torchao CPU model over a fixed prompt set, and
logit agreement within criterion. This is the first point at which "真推理" is
true, and the report should say so plainly rather than earlier.

## 5. How correctness is judged

Compute only. **No transport, no adb, no wall clock in any acceptance number** —
per Kevin's framing, the adb path is development scaffolding and is not being
optimised or measured here.

The M5 judges do not transfer unchanged, and pretending they do would be the
mistake this project keeps catching. Three references, kept distinct:

1. **Integer core — still bit-exact.** `x_u8 · w_i8 → int32` is unchanged by any
   of this. Any drift here is a real regression, judged bit-for-bit.
2. **The uint8 API contract — still the M5 judge.** `execution="host"` vs device
   scalar bit-exact; HVX inside `V73_QF32_EPILOGUE`. Unchanged, re-run as a
   regression.
3. **The int8-activation bridge — new, and NOT bit-exact.** Judged against the
   torch/torchao reference with a scale-aware criterion rather than a bare
   relative bound, in the style already adopted for this project:
   `abs_err <= atol + rtol * abs(reference)`, with `atol`/`rtol` **derived** from
   the envelope plus the correction's fp32 rounding and stated in the code, not
   tuned until the test passes. S0 fixes those constants with the measurement
   that justifies them.

At the model level (S3) the meaningful judge is **greedy token identity against
the torchao CPU model**, because that is the claim a user cares about, and it is
falsifiable in a way "logits look close" is not.

Two negative controls, so the tests can fail: run S1 with the correction disabled
(must fail — §1 shows the error is >100 %), and with the activation zero point
set to 0 instead of 128 (must fail).

## 6. What I want ruled on

1. **Gap A first, Gap B as a separate project?** (§0) — and what we may claim at
   S3. My proposal: at S3 we may say "a real PyTorch model runs real inference on
   QCS8550 Hexagon v73 DSP/HVX through the verified int8/int4 kernels", and we may
   **not** say "Helion compiled it for Hexagon" until Gap B is done.
2. **GPT-2 as the first real model** (§2), with Qwen2.5-0.5B explicitly excluded
   until K-padding exists. GPT-2 is locally available and every Linear fits.
3. **Custom op + module swap, no torch.compile backend and no aten matcher yet**
   (§3).
4. **The bridge is host-side.** The correction could instead be pushed into the
   device epilogue (consume `sumw` on-DSP). That would be bit-exact-friendly and
   saves a host pass, but it changes the kernel, the ABI and the numerics status,
   and M5 deliberately deferred the zero-point extension. My proposal is to keep
   it host-side for S1–S3 and revisit only if a measurement says the host pass
   matters.
5. **Branch/worktree**: `/home/kevin/helion-torch`, branch
   `qualcomm-torch-integration`, cut from `a8e0dd4f`. `helion-perf` stays clean at
   `a8e0dd4f` for Kevin's merge; `helion-int` stays clean at `93d8e792`.
