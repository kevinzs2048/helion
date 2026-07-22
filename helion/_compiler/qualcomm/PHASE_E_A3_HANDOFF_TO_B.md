# Phase E-A3a 完成 — B=3 多会话 Decode RPC Aggregation (Code-Only)

**Status**: E-A3a code-only 交付。Backend + tests + HANDOFF。**未含 manifest、未上板、冻结文件零 diff。**

**Branch**: `phase-e-q8-fused-projection`
**父提交 (E-A2f)**: `f2d220716f3ccb1f0d2dc7789ad1a0c57df91b29`
**E-A3a commit**: (待创建 — 报告时 `git rev-parse` + `git cat-file -t` 自验)
**Date**: 2026-07-23

---

## 工单范围 (E-A3)

将三个**独立 GPT-2 decode 会话**在相同 `(decode_step, layer, module, K, N)` 上合并为**一次真实 M=3 融合 RPC**(mode 512),把 E-A2 未 batch 的 decode 2448 RPC 降到 batch 后 1008。

**关键不变项(冻结)**:
- 融合核算法、mode 512、fused source、build ID `15483e9e6ba495ded1125eb5f95721fb` 全部不变。
- E-A2d/E-A2f 数值路径、E-A2 `M>1→staged` 路由文件零 diff。
- 每 lane 仍是逻辑 M=1 decode,输出**逐 lane 等于**三个独立 E-A2 M=1 调用。

---

## 架构根因(为何 build ID 不变)

融合核 build key **不含具体 M**:
- `Q8FusedProjectionLaunchSpec.build_canonical()` 只序列化 source_language/symbol/mode/layout/k_block/n_tile/**shape_binding="runtime"**/correction/arithmetic_order/buffers。
- `buffers` 用模板串(`"M*K"`、`"M*8"`、`"M*N*4"`),非具体 M。
- build key = `spec.build_sha256() + kernel_src + adapter_src + toolchain + deps`,同样与具体 M 无关。

→ **M=1 与 M=3 编译产出同一 build ID `15483e9e...`**。Stacking 三 lane 为 M=3 走一次现有 M-generic runner (`device_jit.run_q8_fused_projection`),即一个真实 transport envelope + 一个 device kernel invoke,**不修改 device_jit.py**。

逐 lane 等价性:host-ref 与 device 融合核对每行 `mi` 独立累加(各自 act/azp/ascale,`for mi in range(m)` 无跨行耦合)→ M=3 第 i 行逐位等于 lane i 独立 M=1。

---

## 交付内容

### 1. Backend(新增,不改冻结文件)

**`phase_e_batch_projection.py`** — B=3 decode 聚合核心:
- `DecodeLane(session_id, act_u8[1,K], azp[1], ascale[1])`:一个会话在共享 `(layer,module)` 的贡献。
- `run_batch_decode_projection(name, quant, lanes, weight_blob, bias, n, *, fused_source, runner, decode_step, layer, module)`:
  - 校验 lane 数 == 3、session_id 唯一(bijection)、每 lane act 为 `[1,K]`、共享 (K,N)、shape supportability、bias 形状。
  - `np.concatenate` 三 lane → `act[3,K]`/`azp[3]`/`ascale[3]`,**一次** `runner.run_q8_fused_projection(m=3)`。
  - 拆回三 lane 行,各加**共享** bias。
  - `rpc_count != 1` → fail-loud(禁止 host-loop 伪 batch)。
  - **无 fallback**:任何不支持/不齐 → `PhaseEBatchUnsupported`,绝不退回逐 lane RPC。

**`phase_e_batch_model.py`** — `GPT2BatchDecodeBackend`:
- 缓存四 shape fused source。
- `run_batch_decode_projection(decode_step, layer, module, lanes, weight_blob, bias, n)`:module/layer/N 校验后委派上面的核心。
- **不经过** E-A2 `M>1→staged` 路由。Prefill 不在此 backend(保持逐会话 staged,冻结)。
- `BatchForwardEvidence.summary()`:聚合 `decode_host_rpc_envelopes`/`decode_device_kernel_invokes`/`physical_m`/`fused_build_ids`。

### 2. Evidence Schema(每 batched projection)

```python
{
  "policy": "decode_fused_prefill_staged",
  "selected_path": "fused_batch",              # 区别于 E-A2 "fused"/"staged_policy"
  "selection_condition": "decode_batch_b3",
  "batch_axis": "session",
  "logical_m_per_lane": 1,
  "batch_lanes": 3,
  "physical_m": 3,
  "kernel_physical_m": 3,
  "host_rpc_envelopes": 1,                     # 严格 1,非 3
  "device_kernel_invokes": 1,                  # 严格 1 个 M=3 kernel,非 3 个 M=1
  "rpc_total": 1,
  "fallback_attempted": False, "fallback_used": False,
  "decode_step": <int>, "layer": <int>, "module": <full>,
  "build_id": "<frozen 15483e9e... on device; PLACEHOLDER on host-ref>",
  "symbol": "_hexkl_q8_fused_projection_slow", "mode": 512,
  "shared_blob_sha256": <sha>,                 # 三 lane 共享静态参数身份
  "shared_bias_sha256": <sha>,
  "physical_act_sha256": <sha>,                # stacked [3,K]
  "physical_pre_bias_sha256": <sha>,           # stacked [3,N]
  "session_ids": [s0, s1, s2],                 # 稳定 lane->session 映射
  "lanes": [ {lane_index, session_id, logical_m, input_act/azp/ascale_sha256,
              pre_bias_sha256, output_sha256}, ... ],   # 逐 lane 回配
  "session_pool", "session_cache_hit", "canary_ok"      # runner 透传
}
```

### 3. 测试 (18 tests, 全过, 10s)

`test/test_qualcomm_phase_e_batch_backend.py`:
- **TestBatchBitExactVsSequential** (5):四 shape 逐 lane pre/post-bias 逐位等于 3× E-A2 M=1;相同 activation + 不同 session id 合法正例。
- **TestBatchInvokeAccounting** (2):`host_rpc_envelopes==device_kernel_invokes==1`、physical_m=3;batch build_id == E-A2 M=1 build_id(M 不入 build key)。
- **TestBatchNegativeControls** (7):lane 数≠3、session id 重复、K 不齐、lane 携带 M>1、空 source、Q4、bias 形状错 → 全部 fail-loud。
- **TestBatchModelLedger** (4):720 batched decode 逐个 1-RPC(counting runner 实测 invokes==720);1008 = 288 prefill + 720 decode 账本算术,-58.824% vs 2448、-78.125% vs 4608;backend module/layer 负控。

> 注:720-projection 账本测试用轻量 `_CountingRunner`(honors fused ABI, rpc_count=1, 零 numerics)以避免 host-ref 三重循环 ×720 的巨额耗时。**数值正确性由四 shape bit-exact 测试对真实 `HostRefRunner` 独立证明**;counting runner 仅证 one-RPC-per-projection 与 720 计数。

### 4. RPC 硬账本

| 段 | 计算 | RPC |
|---|---|---|
| prefill (逐会话 staged, 未 batch) | 3 × 96 | 288 |
| decode (B=3 batched) | 15 × 48 × 1 | 720 |
| **合计** | | **1008** |

- vs E-A2 未 batch **2448** → 降 **58.824%**
- vs Phase-D **4608** → 降 **78.125%**

### 5. 冻结文件零 diff(已验证)

```
git diff --stat phase_e_projection.py phase_e_model.py \
  phase_d_projection.py phase_d_model.py \
  q8_fused_projection_emit.py q8_fused_projection_device.py device_jit.py
# (空)
```

新增仅 3 个未跟踪文件:
- `helion/_compiler/qualcomm/phase_e_batch_projection.py`
- `helion/_compiler/qualcomm/phase_e_batch_model.py`
- `test/test_qualcomm_phase_e_batch_backend.py`

### 6. 回归

- E-A3 batch: 18 passed
- Phase-E model backend: 19 passed
- Phase-D projection + model: 28 passed

**测试环境**: `/home/kevin/miniconda3/envs/main/bin/python`, Python 3.11.15, torch 2.12.0+cpu, pytest 8.4.2

---

## 交付给 Worker-B (E-B3 尺子对接)

**真实入口**(B 的 executor 应接这里,不要猜):

```python
from helion._compiler.qualcomm import phase_e_batch_model as pebm
from helion._compiler.qualcomm import phase_e_batch_projection as pebp

backend = pebm.GPT2BatchDecodeBackend(runner)   # runner = device jit runner on silicon
lanes = [pebp.DecodeLane(session_id, act_u8[1,K], azp[1], ascale[1]) for 3 sessions]
res = backend.run_batch_decode_projection(decode_step, layer, module,
                                          lanes, weight_blob, bias, n)
# res.lane_outputs[i] : lane i 的 [1,N] after-bias
# res.evidence        : 上面的 schema(逐 lane 回配 + 严格 1/1 账本)
```

**B 静态门应断言**(A 已在 evidence 提供锚点):
- `host_rpc_envelopes == 1` 且 `device_kernel_invokes == 1`(严格相等,不接受 `invokes >= transport`);全 decode 两者 == 720,加 prefill == 1008。
- `physical_m == 3`、`logical_m_per_lane == 1`、`batch_axis == "session"`、`selected_path == "fused_batch"`(避免误判为 E-A2 M>1 prefill)。
- `session_ids` 三个唯一;lane→session 稳定回配(`lanes[i].session_id`);重复 session id / 丢 lane / 错回配拒绝;**相同 activation 但不同 session id 是合法正例**。
- `build_id == 15483e9e6ba495ded1125eb5f95721fb`、`symbol == _hexkl_q8_fused_projection_slow`、`mode == 512`。
- `fallback_used == False`;拒绝 host-loop 假 batch(A 侧已 fail-loud `rpc_count!=1`,B 侧再独立核 device invoke 计数)。

**B 真板逐 lane bit-exact**:同三会话 sequential E-A2 (3× M=1) 与 B=3 batch,逐 lane 每步 logits/hidden/KV/全 projection 输出逐位等。

**B 性能**:cold/warm 分离、配对交错、raw-first;warm aggregate e2e ≥20% / decode ≥25%、e2e speedup CI95 下界 ≥1.0、单会话 p95 回退 ≤10%。

---

## E-A3b 待办(等 B 冻结 schema 后)

A 只读消费 B 的 E-B3 最终 schema/validator → 生成 batch decode manifest(manifest-only commit),绑定 E-A3a compiler_commit(真实 SHA,`git cat-file -t` 自验)、1008 RPC 账本、四 shape、48 模块、frozen fused build id。**A 不上板。**

---

## 禁止项(按工单,继续生效)

- ❌ 不修改融合核算法 / mode 512 / fused source / build ID
- ❌ 不修改 E-A2 `M>1→staged` 冻结路由,不经该路由做 batch
- ❌ batch 失败不退回逐 lane RPC(fail-loud)
- ❌ 本 commit 不含 manifest / 板上证据 / 冻结文件修改
- ❌ A 不上板
