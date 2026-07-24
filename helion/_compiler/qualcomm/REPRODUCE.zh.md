<!-- Worker-A docs-only 中文译本。本文件是 REPRODUCE.md 的中文对照版，
     board-free、不改任何 compiler/driver/B 文件，不改动任何 B-bound A 候选
     (code 94dfbd0f / final 4f1eca7c)。技术内容以英文版 REPRODUCE.md 为准。 -->

# Phase F-A3 Q8 驻留 —— 复现指南（中文对照版）

本文件是 Qualcomm Hexagon（DSP6 v73）后端上，已冻结的 Phase F-A3
Q8-驻留证据链的唯一复现入口。它**仅为文档** —— 不改动任何 compiler 代码、
driver、protocol、golden 或 Worker-B 判据物料。

## 0. 撰写时状态（2026-07-24）

| 项目 | 状态 | 锚点 |
|---|---|---|
| F-A3.9 DSP 侧 K3 dcache 维护 | **5/5 硅片 bit-exact —— 稳定点** | code `dc5cac7c` / HANDOFF `05b07e34` |
| F-A3.11 四角色双臂生产池 | 真板 **生命周期 soak PASS** | code `94dfbd0f` / final `4f1eca7c` |
| 性能（12 对 AB/BA） | **NO_PROMOTE —— 已正式归档** | Worker-B commit `fc657a1d` |

Worker-B 已关闭 F-B4.9 测量溯源审计，并在 commit `fc657a1d` 正式归档结果。
基于正式池化入口（`b_board_perf_pooled.py`，B 维护）的 12 对 AB/BA 试验是
**唯一有效的性能结果**：

- 正确性 / 驻留 / 生命周期：**PASS**
- 性能：**NO_PROMOTE**
- 原因：`paired_median_gain_below_20_percent`
- 中位墙钟增益 **17.76%**（< 20% 中位门 → FAIL）；加速比 CI95 下界
  **1.146**（≥ 1.0 → PASS）

未重跑；20% 门不变。

## 1. 环境

- 仓库：`/home/kevin/helion-torch`，分支 `phase-f-device-tensor`。
- Conda 环境 `main`（PyTorch 2.12 nightly）。激活：
  `source ~/miniconda3/etc/profile.d/conda.sh; conda activate main`。
- 无板复现**不需要硅片** —— `_Q8ResidentRunnerModel` 忠实记录算子的模型
  代替 runner。
- 硅片复现（§4）需要 Hexagon v73 板；见 Worker-B 的板卡访问说明。Worker-A
  **不跑板**（长期约束）。

## 2. Golden 物料 —— 一次性 bit-exact 重生成

驻留执行器只消费*量化后*物料（776 B 激活 envelope + int8 权重 blob + fp32
bias），因此 golden fixture 由 A 拥有的 GPT-2 checkpoint **一次性**生成并提交；
单测加载该 fixture 而非重跑模型。

**源 checkpoint（A 拥有，不依赖 Worker-B 分支）：** 缓存的 HuggingFace
`openai-community/gpt2`
（`~/.cache/huggingface/hub/models--openai-community--gpt2/…/607a30d7…`，
blob `248dfc39…`）+ torchao 0.17 + transformers 5.0。

**量化配方（复现 B 冻结的 F-B3.1 golden）：** torchao
`Int8DynamicActivationIntxWeightConfig` —— 权重 int8、`PerGroup(256)`、
SYMMETRIC；激活 ASYMMETRIC int8 `[-128,127]`。`a_u8 = q_s8 + 128`，
`zp_u8 = zp_s8 + 128`（`+128` 前先把 q 转 int64 —— `int8+128` 溢出）。
激活 = layer-0 `mlp.c_fc` forward-pre-hook 输入，prompt
`"The DSP runs the projections."` 的最后一个 token。

**数值定义：**
`pre_bias = ascale · Σ_d wscale·fp32(corrected)`，D 升序、乘加分离、
`ascale` 末尾统一乘一次；`corrected = raw_u8_dot − zp_u8·sumw`。
`final = pre_bias + bias`，逐算子 fp32。
内容 SHA = `sha256(np.ascontiguousarray(x).tobytes(order="C"))`（**非** `.npy`
字节）。

**冻结的 golden 内容字节 SHA（全部 10 个，bit-exact）：**

| tensor | sha256（前缀） |
|---|---|
| act_u8 | `e621e220…` |
| act_qs8 | `664b3735…` |
| ascale | `3e713bff…` |
| azp_s8 | `cf27bd0d…` |
| azp_u8 | `cfc66af7…` |
| wscale | `76d94346…` |
| w_logical | `ec6e4c78…` |
| bias | `d71a74a2…` |
| **pre_bias**（K1 输出） | `fa009507…` |
| **final**（K2 输出，golden Z） | `6c26bf5a9db3bfcdf380d4aec901242301acc86f287779135db1164765cfc00c` |

golden Z SHA `6c26bf5a…cfc00c` 是下面所有无板与硅片复现都要断言的不变量。

## 3. 无板复现

切片维度：`_M=1`（单 decode token）、`_K=768`（GPT-2 hidden）、
`_N=3072`（MLP 内层，4×768）。激活 envelope = 776 B（768 B act uint8 +
8 B qparam）。K1 = mode 513 `q8_projection_m1`；K2 = mode 514 `bias_add_f32`。

### 3.1 F-A3.9 正确性（稳定点）

```bash
source ~/miniconda3/etc/profile.d/conda.sh; conda activate main
cd /home/kevin/helion-torch
python -m pytest test/test_qualcomm_hexagon_f_a3_3_driver.py -q
```
复现经 `__torch_dispatch__` 的 K1→K2 链（dispatch trace 513→514），并断言
final == golden Z `6c26bf5a…cfc00c`。

### 3.2 F-A3.11 四角色双臂池 soak（无板）

```bash
python -m pytest test/test_qualcomm_hexagon_f_a3_11_two_arm_pool.py -q
```
驱动 `run_q8_two_arm_soak(_Q8ResidentRunnerModel(), _load_fixture(), n_arms=28)`
—— 14 驻留 + 14 baseline 臂，AB/BA 对消，单一密封 session。期望账本：

| 量 | 值 |
|---|---|
| window buffer_alloc / release / mmap / munmap | 0 / 0 / 0 / 0 |
| 每角色 acquire（env / pre_bias / final / host_roundtrip_temp） | 28 / 28 / 28 / 14 |
| 每角色 recycle | == acquire |
| n_miss | 0 |
| high_water | 3（实测上报） |
| all_bitexact vs golden Z | True |
| live_after_close | 0 |

## 4. 硅片复现（Worker-B track —— 记录以备溯源）

Worker-A 不跑板。以下是锚定 §0 两项声明的、已冻结的 Worker-B 硅片结果；
记录于此使复现链端到端完整。

- **F-A3.9 正确性（5/5 稳定）：** 实时 Hexagon v73（`192.168.31.249:5555`），
  5/5 bit-exact 板上 smoke —— pre_bias `fa009507…`，final `6c26bf5a…`。K3 DSP
  cache PASS；`qurt_mem_cache_clean` 在 DSP 侧解析（undefined-external `U`，
  非 host stub）。归档 `FA39_CORRECTNESS_PASS.json`（F-B4.7 `3e6619e9`）。
- **F-A3.11 生命周期 soak（PASS）：** Hexagon v73 上 28 臂板 soak，硅片算子
  账本与 §3.2 无板账本**完全一致**（window 0 churn、每角色 28/28/28/14、
  n_miss=0、high_water=3、两臂均 bit-exact vs golden Z、live_after_close=0）。
  池耗尽（F-B4.7 的 `PERF_INFRA_ERROR / resident_pool_exhausted`）在硅片上
  **已消失**。

## 5. 性能 —— 已正式归档（Worker-B `fc657a1d`）

Worker-B 关闭了 F-B4.9 测量溯源审计（被测 driver 身份与保存的正式池化入口
`b_board_perf_pooled.py` 一致，测量语义不变，median/CI95/裁决从 12 对原始数据
独立重导），并在 commit `fc657a1d` 正式归档裁决：

- 正确性 / 驻留 / 生命周期：**PASS**
- 性能：**NO_PROMOTE**，原因 `paired_median_gain_below_20_percent`
- 唯一有效结果：中位墙钟增益 **17.76%**（< 20% 中位门）；加速比 CI95 下界
  **1.146**（≥ 1.0）。

未重跑；20% 门不变。驻留路径在这条融合的单层链上没有越过 20% 中位墙钟增益门
—— 这正是 `PHASE_F_A4A_MLP_RESIDENCY_DESIGN.md` 中所勘察的更长多内核 MLP 链的
动机。

## 6. 本文件不做什么

- 不改动 pool、dispatcher、driver、protocol、golden 或 statistics。
- 不改动任何 Worker-B-bound A 候选（`94dfbd0f` / `4f1eca7c`）。
- 作为独立的 **docs-only** 提交提交。

**Phase F 未结题** —— 完整 decode、KV/激活驻留、端到端 token/s 仍未完成，
且这条融合单层链上 20% 中位性能门未达成。

