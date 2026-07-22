# Helion Hexagon 后端 · 代码历史索引

> **最终目标**:Helion 的 Hexagon 后端 codegen 出的代码,能**端到端正常推理模型(生产级)**——不是算子级疯狂 RPC 的验证跑法。
>
> 本文档索引所有阶段成果所在的分支与关键 commit,确保代码历史可管理、成果永不丢失。所有分支均已 commit(零未提交改动)。**main 未合入任何 Hexagon 工作(改历史合并由 Kevin 决定)。**

## 阶段总览

| 阶段 | 目标 | 状态 | 核心成果 commit |
|---|---|---|---|
| **Gap B** | 编译器把 int8/int4 量化 matmul codegen 到 v73 硅、逐位对齐 | ✅ 收口 | `21c204b2`(int4 整链最终 silicon) |
| **Phase D** | 用编译器核跑真 GPT-2 端到端(正确性验证) | ✅ Q8 收口 / Q4 归档 | `b80e2c10`(Q8 全模型端到端 3/3) |
| **Phase E** | 生产化:算子融合降 RPC、测真实推理性能,保 bit-exact | 🔜 起步 | (未开始) |

## 分支地图

### 编译器主线(Worker-A)
- **`gap-b-compiler-final`** (tag @ `4b7b5161`) — Gap B 编译器**干净收口点**(int8/int4 量化 matmul 编到 v73 硅,**不含 Q5**)。Gap B 编译器主线的权威锚。
- `qualcomm-compiler-device-bridge` @ `6471c806` — = `gap-b-compiler-final` + **6 个 A-Q5.0 fused-dequant 探索**(空转期产物,已 **parked**;Phase E 融合方向可只读参考,不属 Gap B 主线)。
- `phase-d-gpt2-projection` @ `3ccda8a1` — Phase D 编译器侧(GPT-2 projection 接入 + 48-projection backend + Q4 infeasibility 搜索)。**Phase E 从此分支起步**。

### 独立判据/证据线(Worker-B,红队独立验证)
Gap B silicon evidence(每阶段一分支,独立 fresh-build + 逐位对拍):
- `qualcomm-gapb-int8-integration` `71371a05` — Q8 partial slow 首硅 6/6
- `qualcomm-gapb-int8-fast-integration` `62e2bee5` — Q8 fast vrmpy 6/6
- `qualcomm-gapb-int8-stress-integration` `4b995865` — Q8 S3 压力 4/4
- `qualcomm-gapb-int8-epilogue-integration` `44afb2a9` — Q8 整链 staged 16/16
- `qualcomm-gapb-int4-slow-integration` `4a1eb73d` — Q4 partial slow 6/6
- `qualcomm-gapb-int4-fast-integration` `48b60433` — Q4 fast 6/6
- `qualcomm-gapb-int4-stress-integration` `d651a099` — Q4 S3 压力 4/4
- `qualcomm-gapb-q4-epilogue-integration` `21c204b2` — **Q4 整链最终(Gap B 北极星)**

Phase D silicon evidence:
- `qualcomm-phase-d-q8-integration` `dc86f20c` — Q8 c_fc projection 首验
- `qualcomm-phase-d-q4-integration` `30a43b1a` — Q4 c_fc projection
- `qualcomm-phase-d-verify` `506a2660` — **Q8 全模型端到端 evidence `b80e2c10`(3/3,2304 proj/4608 RPC 逐位对齐)** + Q4 infeasibility 独立审计

### Phase E(生产化,起步)
- `phase-e-q8-fused-projection` — A 的融合核(partial+epilogue 单核单 RPC)
- `qualcomm-phase-e-verify` — B 的融合正确性尺子 + 性能实验协议

### 早期/parked(其他 worktree,历史遗留)
- `qualcomm-hexagon-backend`(worktree `/home/kevin/helion`)、`qualcomm-int-kernels`(`/home/kevin/helion-int`)、`qualcomm-perf-transport`(`/home/kevin/helion-perf`)、`qualcomm-torch-integration`、`qualcomm-q4-modes-parked` — 更早探索,已被后续阶段 supersede。

## 整理记录(方案① 已执行,2026-07-23,均不改历史)
1. ✅ **游离 worktree 已清** — `helion-torch-gapb-verify-intg`(detached)已 `worktree remove`,commit 未删。
2. ✅ **Q5 探索已甄别 park** — `gap-b-compiler-final` tag 钉住干净收口点(`4b7b5161`);6 个 A-Q5.0 fused 探索 parked 在 `qualcomm-compiler-device-bridge`(Phase E 可参考)。

## 待整理项(改历史,留给 Kevin,建议 Phase E 生产化跑出正常推理后一次性做)
- **合并正式主线** — 建干净的 Hexagon 后端主分支,合编译器主线 + 关键 evidence,合入/接近 main。**merge/rebase/push 由 Kevin 执行。** 现阶段维持分支现状 + 本索引 + tag 即可追溯。
