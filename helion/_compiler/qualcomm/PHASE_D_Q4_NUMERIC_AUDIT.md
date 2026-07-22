# Phase-D Q4 Numeric Contract Audit (D-A3.3)

**Verdict: infeasible — no portable arithmetic contract reproduces torchao's Q4
tokens across the gate. Q4_long stays `blocked`.**

Host replay only. No board. No existing artifact modified. No constant
hand-tuned, no prompt overfit. Machine-readable findings:
`phase_d_q4_numeric_audit.json`.

## Charter

Consume `q4_long_divergence_packet.json`; locate torchao's *actual* arithmetic;
compare ≥6 arithmetic variants; hard gate = reproduce the first-divergence
projection **and** all 3 prompts × 16 tokens matching torchao **without breaking
B's host bridge**. If a stable portable contract is found → a new Phase-D Q4
target/build id. If not → stop and submit this audit.

## 1. Probe reproduced (we are auditing B's exact divergence)

Layer-0 `attn.c_attn`, Q4, long prompt (len 67). The static weight hashes are
**bit-identical to the packet**: `w_logical 98ec0e41…`, `wscale 5120ae6e…`,
`bias ef36c6f4…`; activation qparams reproduced (`azp_u8=109`, `ascale=0.005302`).
Same quantized projection, independently rebuilt.

## 2. torchao's actual arithmetic (traced from installed source)

Weight subclass `IntxUnpackedToInt8Tensor`. `F.linear` path:

```
x_deq[m,k] = (quant_int8(x)[m,k] - a_zp[m]) * a_scale[m]        # fake-quant act -> fp32
w_deq[k,n] = w_logical[k,n] * wscale[k//256, n]                 # scale folded into weight
out[m,n]   = bias[n] + Σ_{k=0..767} x_deq[m,k] * w_deq[k,n]     # ONE full-K fp32 BLAS sgemm
```

Single full-K (768) fp32 reduction, per-group scale folded into the weight
before the matmul, bias inside `addmm`, fp32 accumulate. Citations in the JSON
(`intx_unpacked_to_int8_tensor.py:315-338`, `quant_primitives.py:859-862`,
`:485-486`).

**Crucially this is algebraically identical to the device epilogue.** Expanding:

```
Σ_k (q-zp)·ascale · w_logical·wscale[k//256]
  = ascale · Σ_d wscale[d] · Σ_{k∈d} (q-zp)·w_logical
  = ascale · Σ_d wscale[d] · corr[m,d]         ← the device's exact-int epilogue
```

The two differ **only** in fp32 rounding: torchao rounds all 768 products and
sums them in x86 BLAS order; the device forms the exact int32 partial `corr[m,d]`
and does 3 fp32 adds. The device path carries *less* rounding — it is the more
accurate of the two, not the wrong one.

## 3. Variant sweep — 10 arithmetics, 0 bit-exact (layer-0 `c_attn`)

| variant | structure | max_abs_err vs torchao | bit-exact |
|---|---|---|---|
| ascending (B/device) | blocked int + ascending fp32 | 2.38e-06 | no |
| descending | blocked, reverse d | 2.38e-06 | no |
| pairwise (numpy) | blocked, pairwise sum | 2.38e-06 | no |
| fp64 accum | blocked, fp64→fp32 | 1.91e-06 | no |
| ascale-per-term | blocked, ascale folded | 1.91e-06 | no |
| weight-dequant matmul | full-K numpy fp32 matmul | 2.38e-06 | no |
| weight-dequant matmul fp64 | full-K numpy fp64→fp32 | 1.91e-06 | no |
| bf16 terms | blocked, bf16 rounding | 1.64e-02 | no |
| **torch F.linear faithful** | torchao's exact math, transposed weight buffer | **9.54e-07** | **no** |
| portable full-K ascending | full-K explicit ascending-k fp32 | 5.72e-06 | no |

The only op sequence that reproduces torchao **bit-exactly (diff 0.0)** is calling
torch's own `F.linear` on torchao's *native* fp32 operand tensors. The same math
in torch with a **transposed weight buffer** is already 9.5e-7 off — so
bit-exactness depends not merely on "use fp32 BLAS" but on torchao's exact operand
**memory layout** feeding x86 sgemm. Nothing portable achieves it; the best
portable form is ~1e-6/element.

## 4. Full-model token gate — every portable candidate fails, on different prompts

Real GPT-2, all 48 projections replaced, 16 greedy tokens per prompt, vs
torchao's own quantized model:

| arithmetic | short | mid | long | passes gate |
|---|---|---|---|---|
| **device-exact-int** (A's compiler/device) | ✅ | ✅ | ❌ flip @ step 5 | **no** |
| **portable full-K dequant** | ❌ flip @ step 6 | ✅ | ✅ | **no** |
| torchao native x86 BLAS | ✅ | ✅ | ✅ | (the reference itself) |

The long flip reproduces the packet exactly: step 5, device→287, torchao→318,
with the device separating the pair by **0.0143 logits** (−92.5103 vs −92.5246) —
a genuine fp32 near-tie the two valid arithmetics resolve oppositely.

The two natural portable structures each match **2 of 3** prompts but fail a
**different** one. There is no portable deterministic arithmetic that matches all
three; torchao's tokens are a product of its specific x86 BLAS fp32 reduction on
its native layout.

## 5. Decision

- **No portable contract found.** No new Phase-D Q4 target/build id is created.
- **Q4_long remains `blocked`** (as frozen in the D-A3.2 manifest). This is
  correct and principled, not a limitation of A's kernel: the device epilogue is
  algebraically exact and more precise; the divergence is a 0.0142-logit near-tie
  fixed by torchao's host BLAS order.
- Reproducing torchao would require replacing the device integer kernel with an
  emulation of x86 fp32 BLAS sgemm on torchao's exact operand layout — non-portable,
  defeats quantization, and would break B's corrected-integer-partial host bridge
  (the acceptance ruler). Out of contract.
- No constants were hand-tuned; no single prompt was overfit; no existing artifact
  was modified. Q8 and Q4_short/Q4_mid are unaffected and remain passing.
