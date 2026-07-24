<!-- Worker-A docs-only. Board-free, no compiler/driver/B-file changes. This
     file records HOW to reproduce the frozen Phase F-A3 residency evidence; it
     does NOT alter any B-bound A candidate (code 94dfbd0f / final 4f1eca7c). -->

# Phase F-A3 Q8 Residency — Reproduction Guide

> A Chinese companion translation is available at `REPRODUCE.zh.md`. This English
> file is canonical; the Chinese file tracks it for reference.

This document is the single reproduction entry point for the frozen Phase F-A3
Q8-residency evidence chain on the Qualcomm Hexagon (DSP6 v73) backend. It is
**documentation only** — it changes no compiler code, driver, protocol, golden,
or Worker-B judge material.

## 0. Status at time of writing (2026-07-25)

| item | state | anchor |
|---|---|---|
| F-A3.9 DSP-side K3 dcache maintenance | **5/5 silicon bit-exact — STABLE POINT** | code `dc5cac7c` / HANDOFF `05b07e34` |
| F-A3.11 four-role two-arm production pool | real-board **lifecycle soak PASS** | code `94dfbd0f` / final `4f1eca7c` |
| F-A3 performance (12-pair AB/BA, fused single-layer Q8) | **NO_PROMOTE — FORMALLY ARCHIVED** | Worker-B commit `fc657a1d` |
| **F-A4 seven-kernel MLP thin-slice** | real-board **correctness + lifecycle + performance PASS → PROMOTE** | code `835ae585` / HANDOFF `cdcbd3f7`; B evidence `f36c18e8` |

The seven-kernel GPT-2 layer-0 MLP thin-slice (F-A4:
`c_fc+bias → GELU → requant → c_proj+bias → residual`, M=1) has now **cleared
the frozen performance bar on silicon (QCS8550 / Hexagon v73)** — see §7. This
is the first Phase-F PROMOTE. It supersedes the F-A3 NO_PROMOTE result for the
fused single-layer Q8 chain (§5): the longer resident MLP chain removes the six
intermediate host round-trips that capped the fused chain at 17.76%.

**Scope of the PROMOTE:** it certifies the **M=1 single-layer MLP thin-slice**
relative to a host-roundtrip baseline. It does **not** certify attention, KV /
activation residency, full decode, or end-to-end token/s. Phase F is **not**
concluded.

Worker-B has closed the F-B4.9 measurement-provenance audit and formally
archived the result at commit `fc657a1d`. The 12-pair AB/BA trial over the
formal pooled entry (`b_board_perf_pooled.py`, B-maintained) is the **one and
only valid performance result**:

- correctness / residency / lifecycle: **PASS**
- performance: **NO_PROMOTE**
- reason: `paired_median_gain_below_20_percent`
- median wall gain **17.76%** (< 20% median bar → FAIL); speedup CI95 lower
  bound **1.146** (≥ 1.0 → PASS)

Not re-run; the 20% bar is unchanged.

## 1. Environment

- Repo: `/home/kevin/helion-torch`, branch `phase-f-device-tensor`.
- Conda env `main` (PyTorch 2.12 nightly). Activate:
  `source ~/miniconda3/etc/profile.d/conda.sh; conda activate main`.
- Board-free reproduction needs **no silicon** — the `_Q8ResidentRunnerModel`
  faithful op-recording model stands in for the runner.
- Silicon reproduction (§4) needs the Hexagon v73 board; see Worker-B's board
  access notes. Worker-A does **not** run the board (standing constraint).

## 2. Golden material — one-time bit-exact regeneration

The residency executor consumes only the *quantized* material (776 B activation
envelope + int8 weight blob + fp32 bias), so the golden fixture is generated
**once** from an A-owned GPT-2 checkpoint and committed; unit tests load the
fixture rather than re-running the model.

**Source checkpoint (A-owned, no Worker-B branch dependency):** cached
HuggingFace `openai-community/gpt2`
(`~/.cache/huggingface/hub/models--openai-community--gpt2/…/607a30d7…`,
blob `248dfc39…`) + torchao 0.17 + transformers 5.0.

**Quantization recipe (reproduces B's frozen F-B3.1 golden):** torchao
`Int8DynamicActivationIntxWeightConfig` — weight int8, `PerGroup(256)`,
SYMMETRIC; activation ASYMMETRIC int8 `[-128,127]`. `a_u8 = q_s8 + 128`,
`zp_u8 = zp_s8 + 128` (cast q to int64 **before** `+128` — `int8+128`
overflows). Activation = layer-0 `mlp.c_fc` forward-pre-hook input, last token
of prompt `"The DSP runs the projections."`.

**Numeric definition:**
`pre_bias = ascale · Σ_d wscale·fp32(corrected)`, D ascending, separate mul/add,
`ascale` applied once at the end; `corrected = raw_u8_dot − zp_u8·sumw`.
`final = pre_bias + bias`, op-by-op fp32.
Content SHA = `sha256(np.ascontiguousarray(x).tobytes(order="C"))` (NOT `.npy`
bytes).

**Frozen golden content-byte SHAs (all 10, bit-exact):**

| tensor | sha256 (prefix) |
|---|---|
| act_u8 | `e621e220…` |
| act_qs8 | `664b3735…` |
| ascale | `3e713bff…` |
| azp_s8 | `cf27bd0d…` |
| azp_u8 | `cfc66af7…` |
| wscale | `76d94346…` |
| w_logical | `ec6e4c78…` |
| bias | `d71a74a2…` |
| **pre_bias** (K1 output) | `fa009507…` |
| **final** (K2 output, golden Z) | `6c26bf5a9db3bfcdf380d4aec901242301acc86f287779135db1164765cfc00c` |

The golden Z SHA `6c26bf5a…cfc00c` is the invariant every board-free and
silicon reproduction below asserts against.

## 3. Board-free reproduction

Slice dimensions: `_M=1` (single decode token), `_K=768` (GPT-2 hidden),
`_N=3072` (MLP inner, 4×768). Activation envelope = 776 B (768 B act uint8 +
8 B qparam). K1 = mode 513 `q8_projection_m1`; K2 = mode 514 `bias_add_f32`.

### 3.1 F-A3.9 correctness (stable point)

```bash
source ~/miniconda3/etc/profile.d/conda.sh; conda activate main
cd /home/kevin/helion-torch
python -m pytest test/test_qualcomm_hexagon_f_a3_3_driver.py -q
```
Reproduces the K1→K2 chain through `__torch_dispatch__` (dispatch trace
513→514) and asserts final == golden Z `6c26bf5a…cfc00c`.

### 3.2 F-A3.11 four-role two-arm pool soak (board-free)

```bash
python -m pytest test/test_qualcomm_hexagon_f_a3_11_two_arm_pool.py -q
```
Drives `run_q8_two_arm_soak(_Q8ResidentRunnerModel(), _load_fixture(), n_arms=28)`
— 14 resident + 14 baseline arms, AB/BA counterbalanced, one sealed session.
Expected ledger:

| quantity | value |
|---|---|
| window buffer_alloc / release / mmap / munmap | 0 / 0 / 0 / 0 |
| per-role acquire (env / pre_bias / final / host_roundtrip_temp) | 28 / 28 / 28 / 14 |
| per-role recycle | == acquire |
| n_miss | 0 |
| high_water | 3 (reported actual) |
| all_bitexact vs golden Z | True |
| live_after_close | 0 |

## 4. Silicon reproduction (Worker-B track — recorded for provenance)

Worker-A does not run the board. These are the frozen Worker-B silicon results
that anchor the two claims in §0; recorded here so the reproduction chain is
complete end to end.

- **F-A3.9 correctness (5/5 stable):** live Hexagon v73 (`192.168.31.249:5555`),
  5/5 bit-exact board smoke — pre_bias `fa009507…`, final `6c26bf5a…`. K3 DSP
  cache PASS; `qurt_mem_cache_clean` resolved on-DSP (undefined-external `U`,
  not a host stub). Archived `FA39_CORRECTNESS_PASS.json` (F-B4.7 `3e6619e9`).
- **F-A3.11 lifecycle soak (PASS):** 28-arm board soak on Hexagon v73, silicon
  op ledger **identical** to the board-free ledger in §3.2 (window 0 churn,
  per-role 28/28/28/14, n_miss=0, high_water=3, both arms bit-exact vs golden Z,
  live_after_close=0). Pool exhaustion (the F-B4.7
  `PERF_INFRA_ERROR / resident_pool_exhausted`) is **gone** on silicon.

## 5. Performance — FORMALLY ARCHIVED (Worker-B `fc657a1d`)

Worker-B closed the F-B4.9 measurement-provenance audit (tested-driver identity
matches the saved formal pooled entry `b_board_perf_pooled.py`, measurement
semantics unchanged, median/CI95/verdict independently re-derived from the
12-pair raw) and formally archived the verdict at commit `fc657a1d`:

- correctness / residency / lifecycle: **PASS**
- performance: **NO_PROMOTE**, reason `paired_median_gain_below_20_percent`
- one-and-only valid result: median wall gain **17.76%** (< 20% median bar);
  speedup CI95 lower bound **1.146** (≥ 1.0).

Not re-run; the 20% bar is unchanged. The resident path does not clear the 20%
median wall-gain bar on this fused single-layer chain — motivating the longer
multi-kernel MLP chain surveyed in `PHASE_F_A4A_MLP_RESIDENCY_DESIGN.md`.

## 7. F-A4 seven-kernel MLP thin-slice — real-board PROMOTE (Worker-B `f36c18e8`)

The F-A4 chain extends the fused single-layer Q8 slice of §2–§5 to the full
GPT-2 layer-0 MLP subsegment, run as a seven-kernel resident chain through
`__torch_dispatch__` (frozen F-B5.2 invoke order
`513 → 514 → 515 → 516 → 517 → 514 → 519`; mode 514 reused for both bias-adds).
Worker-A's board-free candidate is `835ae585` (code) + `cdcbd3f7` (HANDOFF);
its 28-arm two-arm soak over one sealed 10-role / 12-bucket pool is reproduced
board-free by `test/test_qualcomm_hexagon_f_a4_4_two_arm_soak.py`.

Worker-B bound that candidate object, re-derived the ledgers with its own
driver, ran the board trial on QCS8550 / Hexagon v73, and archived the verdict
at commit **`f36c18e8`** (Worker-A records it here for provenance; Worker-A does
not run the board):

- deterministic smoke: dispatcher order + final residual_out byte-exact
  (`fed2f5f4…575ecc`), transfer ledger 2 H2D / 1 D2H / 0 intermediate — **PASS**
- single-session 28-arm lifecycle soak: window zero physical churn, pool no
  capacity growth, acquire == recycle, close-to-zero — **PASS**
- frozen performance trial (2 warmup/arm + 12 AB/BA pairs, 20% median bar,
  CI95 speedup lower-bound ≥ 1.0): **PROMOTE**
  - paired **median wall gain 29.81%** (≥ 20% median bar → PASS)
  - **speedup CI95 lower bound 1.3755** (≥ 1.0 → PASS)

**Interpretation.** This is the M=1 single-layer MLP thin-slice measured against
a host-roundtrip baseline (the baseline arm bounces each of the six inter-kernel
boundaries D2H → pooled host scratch → H2D). The 29.81% gain is the resident
chain's advantage from keeping those six boundaries on-device. It certifies the
MLP micro-pipeline only — not attention, KV residency, or end-to-end decode.

## 8. What this file does NOT do

- It does not modify pool, dispatcher, driver, protocol, golden, or statistics.
- It does not change any Worker-B-bound A candidate (`94dfbd0f` / `4f1eca7c`
  for F-A3; `835ae585` / `cdcbd3f7` for F-A4).
- It is committed as an independent **docs-only** commit.

**Phase F is not concluded.** The F-A4 PROMOTE certifies only the M=1
single-layer MLP thin-slice. Attention, KV / activation residency, full decode,
and end-to-end token/s remain unimplemented.

