<!-- Worker-A docs-only 中文译本。本文件是 REPRODUCE.md 的中文对照版，
     board-free、不改任何 compiler/driver/B 文件，不改动任何 B-bound A 候选
     (code 94dfbd0f / final 4f1eca7c)。技术内容以英文版 REPRODUCE.md 为准。 -->

# Phase F-A3 Q8 驻留 —— 复现指南（中文对照版）

本文件是 Qualcomm Hexagon（DSP6 v73）后端上，已冻结的 Phase F-A3
Q8-驻留证据链的唯一复现入口。它**仅为文档** —— 不改动任何 compiler 代码、
driver、protocol、golden 或 Worker-B 判据物料。

## 0. 撰写时状态（2026-07-25）

| 项目 | 状态 | 锚点 |
|---|---|---|
| F-A3.9 DSP 侧 K3 dcache 维护 | **5/5 硅片 bit-exact —— 稳定点** | code `dc5cac7c` / HANDOFF `05b07e34` |
| F-A3.11 四角色双臂生产池 | 真板 **生命周期 soak PASS** | code `94dfbd0f` / final `4f1eca7c` |
| F-A3 性能（12 对 AB/BA，融合单层 Q8） | **NO_PROMOTE —— 已正式归档** | Worker-B commit `fc657a1d` |
| **F-A4 七核 MLP thin-slice** | 真板 **正确性 + 生命周期 + 性能 PASS → PROMOTE** | code `835ae585` / HANDOFF `cdcbd3f7`；B 证据 `f36c18e8` |

七核 GPT-2 layer-0 MLP thin-slice（F-A4：
`c_fc+bias → GELU → requant → c_proj+bias → residual`，M=1）现已在硅片
（QCS8550 / Hexagon v73）上**越过冻结的性能门** —— 见 §7。这是 Phase F 首个
PROMOTE。它取代了 §5 中融合单层 Q8 链的 F-A3 NO_PROMOTE 结果：更长的驻留 MLP 链
消除了把融合链封顶在 17.76% 的六次中间态 host 往返。

**PROMOTE 的范围：** 它认证的是**相对 host-roundtrip baseline 的 M=1 单层 MLP
thin-slice**。它**不**认证 attention、KV / 激活驻留、完整 decode 或端到端
token/s。Phase F **未**结题。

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

## 7. F-A4 七核 MLP thin-slice —— 真板 PROMOTE（Worker-B `f36c18e8`）

F-A4 链把 §2–§5 的融合单层 Q8 切片扩展为完整的 GPT-2 layer-0 MLP 子段，作为
经 `__torch_dispatch__` 的七核驻留链运行（冻结 F-B5.2 invoke 顺序
`513 → 514 → 515 → 516 → 517 → 514 → 519`；mode 514 被两次 bias-add 复用）。
Worker-A 的无板候选为 `835ae585`（code）+ `cdcbd3f7`（HANDOFF）；其在单一密封
10 角色 / 12 bucket 池上的 28 臂双臂 soak 由
`test/test_qualcomm_hexagon_f_a4_4_two_arm_soak.py` 无板复现。

Worker-B 绑定该候选对象、用自有 driver 独立重导账本、在 QCS8550 / Hexagon v73
上跑板试验，并在 commit **`f36c18e8`** 归档裁决（Worker-A 记录于此以备溯源；
Worker-A 不跑板）：

- 确定性 smoke：dispatcher 顺序 + 最终 residual_out 字节精确
  （`fed2f5f4…575ecc`），传输账本 2 H2D / 1 D2H / 0 中间态 —— **PASS**
- 单 session 28 臂生命周期 soak：window 零物理变化、池无容量增长、
  acquire == recycle、close 后归零 —— **PASS**
- 冻结性能试验（2 warmup/arm + 12 对 AB/BA，20% 中位门，加速比 CI95
  下界 ≥ 1.0）：**PROMOTE**
  - 配对**中位墙钟增益 29.81%**（≥ 20% 中位门 → PASS）
  - **加速比 CI95 下界 1.3755**（≥ 1.0 → PASS）

**解读。** 这是相对 host-roundtrip baseline 测得的 M=1 单层 MLP thin-slice
（baseline 臂把六个中间态边界逐个 D2H → 池化 host scratch → H2D）。29.81% 增益
是驻留链把这六个边界留在设备上的优势。它只认证 MLP 微流水 —— 不认证 attention、
KV 驻留或端到端 decode。

## 8. 本文件不做什么

- 不改动 pool、dispatcher、driver、protocol、golden 或 statistics。
- 不改动任何 Worker-B-bound A 候选（F-A3 的 `94dfbd0f` / `4f1eca7c`；
  F-A4 的 `835ae585` / `cdcbd3f7`）。
- 作为独立的 **docs-only** 提交提交。

**Phase F 未结题。** F-A4 PROMOTE 只认证 M=1 单层 MLP thin-slice。attention、
KV / 激活驻留、完整 decode 与端到端 token/s 仍未实现。

