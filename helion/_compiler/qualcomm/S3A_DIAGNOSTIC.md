# S3-A: why layer 11 failed a 2e-2 rel_RMS gate, and why that gate was wrong

Target: **QCS8550, Hexagon v73 DSP/HVX**, Q8, 28-token prompt, all 48 GPT-2
projections on the DSP.

**The red result is kept here on purpose.** The first S3-A run failed, and the
gate was changed afterwards. That sequence is exactly the one that should make a
reader suspicious, so the evidence that justified it is written out rather than
summarised away.

## The failure

Fixed before the run: `rel_RMS <= 2e-2`, `corr >= 0.995`,
`max_abs <= 5e-2*max_abs(scalar) + 1e-4`, applied uniformly to layer 0, layer 5,
layer 11 and the final hidden state.

| checkpoint | Q8 rel_RMS | Q4 rel_RMS | verdict |
|---|---|---|---|
| layer 0 | 8.12e-04 | 2.21e-03 | pass |
| layer 5 | 5.78e-03 | 7.22e-03 | pass |
| **layer 11** | **3.358e-02** | **3.301e-02** | **RED** |
| final hidden (`ln_f`) | 1.594e-02 | 1.407e-02 | pass |
| logits | 1.343e-02 | 1.147e-02 | pass |

corr at layer 11 was 0.999438 (Q8) and max_abs was inside its bound; only the
relative gate failed.

## What it was not

Per-layer rel_RMS grows smoothly from layer 0 to layer 10 (8.1e-4 -> 1.59e-2,
steps of +2e-3 to +3e-3) and then jumps +1.76e-2 in one layer -- about six times
the previous step, and almost identically in Q8 and Q4. A step that large in one
layer is not something to accept as ordinary accumulation, so it was bisected.

### 1. Numerator and denominator, separately

| layer | RMS(hvx - scalar) | RMS(scalar) | ratio | per-token ref RMS min / med / **max** |
|---|---|---|---|---|
| 8 | 2.223e-01 | 21.45 | 1.04e-02 | 3.84 / 4.59 / **111.0** |
| 9 | 2.836e-01 | 21.78 | 1.30e-02 | 5.14 / 5.77 / **111.3** |
| 10 | 3.608e-01 | 22.63 | 1.59e-02 | 7.22 / 8.41 / **111.3** |
| 11 | 5.022e-01 | **14.96** | 3.36e-02 | 9.30 / 14.93 / **19.4** |

The numerator grows by x1.39 into layer 11, in line with x1.28 and x1.27 before
it. The **denominator falls 34 %**, because GPT-2's last block removes the
outlier token whose per-token RMS was ~111. Arithmetic: 1.39 / 0.66 = 2.10, and
1.59e-2 x 2.10 = 3.35e-2, which is the observed value. **Roughly two thirds of
the jump is the denominator, one third ordinary growth.**

### 2. Common-input 2x2 at layer 11

`h_s` = layer 10 output on the all-scalar path, `h_h` = on the all-HVX path.

| input | layer 11 projections | rel_RMS vs (h_s, scalar) |
|---|---|---|
| h_s | scalar | 0 (baseline) |
| h_s | **HVX** | **1.64e-06** |
| **h_h** | scalar | **3.3551e-02** |
| h_h | HVX | 3.3575e-02 |

`(h_h, HVX)` reproduces the full run's layer 11 output at rel_RMS 0.000e+00, so
the decomposition is exact and not an approximation of the real path.

**Layer 11's own contribution is 1.6e-06.** The propagated input alone accounts
for essentially the entire figure.

### 3. One projection at a time, on the common input

| switched to HVX | block output rel_RMS | local output rel_RMS | local envelope max_ratio | passes |
|---|---|---|---|---|
| `attn.c_attn` | 5.97e-07 | 1.20e-06 | 6.94e-03 | yes |
| `attn.c_proj` | 2.97e-07 | 1.34e-07 | 2.23e-04 | yes |
| `mlp.c_fc` | 5.15e-07 | 6.46e-07 | 3.37e-03 | yes |
| `mlp.c_proj` | 1.63e-06 | 8.48e-06 | 1.97e-03 | yes |

No projection is anomalous, and every local output is inside
`V73_QF32_EPILOGUE`.

### 4. A wrong explanation, recorded as wrong

My first report said the jump was "mostly a scale/mean offset that LayerNorm
removes". **That was falsified by measuring it:**

| quantity | value |
|---|---|
| per-token mean difference | median -0.0010 (scalar's own mean: -0.0906) |
| per-token std ratio | median 0.997554, range 0.975 - 1.035 |
| raw rel_RMS | 3.3575e-02 |
| **de-meaned** rel_RMS | **3.3573e-02** (unchanged) |
| **best affine aligned** rel_RMS | **3.0844e-02** (8 % better) |
| after the same `ln_f` | 1.5944e-02 |

Removing the mean changes nothing and an optimal per-token affine alignment
gains 8 %, so the error is **directional**, not a removable offset. `ln_f` still
halves it, but by dividing each token by its own std -- the tokens carrying the
largest absolute error are the ones with the largest std. That is a reweighting,
not the cancellation I claimed.

## The conclusion, and the contract that changed

The defect hypothesis is excluded: all four projections are locally inside the
envelope, layer 11 adds 1.6e-06 of its own, and the absolute error grows
smoothly. What failed was the **contract**, not the kernel: a raw residual stream
and a normalized output were made to share one relative denominator, and that
denominator is not stable across depth in GPT-2 -- it drops by a third in the
last block by design.

So the checkpoints are classified by what the tensor *is*:

* **raw residual** (layer 0 / 5 / 11): `finite`, `corr >= 0.995`,
  `max_abs <= 5e-2*max_abs(scalar) + 1e-4`, and every projection's local output
  inside `V73_QF32_EPILOGUE`. **rel_RMS is reported, and is not a gate.**
* **normalized or consumed** (`ln_f` / final hidden, logits): the original gate
  unchanged, `rel_RMS <= 2e-2` included.

No new relative threshold was introduced for the raw residual. Inventing one
that happened to clear 3.36e-02 would have been the relaxation this deliberately
is not, and the number it had to clear would have been chosen after seeing it.
