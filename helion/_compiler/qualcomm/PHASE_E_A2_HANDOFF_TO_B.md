# Phase E-A2 完成 — 48-Projection Decode-Only 融合推广

**Status**: E-A2d runtime 修复完成。Cold-pool prefill→decode 场景已修复，显式传递 fused source。

**Branch**: `phase-e-q8-fused-projection`  
**E-A2a commit**: `c436e097559857f18660c4a4c4725bf023117370` (backend + tests + HANDOFF)  
**E-A2b commit**: `b39430767d391de8c67b8f9c837d74ee8520b9f3` (manifest, missing provenance)  
**E-A2c commit**: `d4656ec8d39227fec257ebe8c7a73922583cea33` (manifest + provenance fields)  
**E-A2d commit**: (this commit — runtime fix + expanded tests)  
**Date**: 2026-07-23

---

## E-A2d Runtime 修复 (Cold-Pool Source Plumbing)

**问题**: Worker-B E-B2 真板测试首错 — cold pool + prefill→decode 顺序下，首次 M=1 fused 调用传递 `None` compute source 给 runner，导致 build 失败。

**根因**: 
- `phase_e_projection.py:_run_fused_projection()` 错误假设 "runner has cached build"
- 传递 `None` 给 `runner.run_q8_fused_projection(compute_source, ...)`
- Cold pool 下无预存 fused build，staged prefill 不构建 fused kernel
- 首次 M=1 decode 收到 `None` source 无法 build

**修复方案** (显式 source 传递，不依赖隐式猜测):

1. **Backend 持有 fused source** (`phase_e_model.py`):
   - `GPT2CompilerBackendPhaseE.__init__()` 生成并缓存 fused source
   - 按四类 `(K, N)` shape 缓存 (shape-independent emitter 仅生成一次)
   - 使用 E-A0 冻结 `q8_fused_projection_emit.emit_q8_fused_projection_slow_c()`

2. **显式传递 source** (`phase_e_projection.py`):
   - `run_projection_helion_codegen_phase_e()` 新增 `fused_source` 必选参数
   - `_run_fused_projection()` 新增 `fused_source` 参数，fail-loud on `None`/空
   - 传递非空 source 给 `runner.run_q8_fused_projection(fused_source, ...)`

3. **Backend 路由** (`phase_e_model.py`):
   - `run_projection()` 从 `self._fused_sources[(k, n)]` 获取 cached source
   - 显式传递给 `pep.run_projection_helion_codegen_phase_e(..., fused_source=source, ...)`

**验证**:
- 新增 `TestPhaseEColdPoolPrefillDecode.test_cold_pool_prefill_then_decode` 复现首错场景:
  - Empty pool
  - Forward 1: M=28 prefill (builds staged partial+epilogue, 2 builds)
  - Forward 2: M=1 decode (builds fused with explicit source, 1 new build)
  - Forward 3: M=1 decode (reuses cached fused, no new builds)
  - 验证 fused source 非空传递、RPC 计数正确、无 fallback
- 新增 `test_none_source_rejected`, `test_empty_source_rejected` 封杀 `None`/空 source
- 原 16 tests + 3 new tests = 19 tests 全过

**不变项**:
- Fused emitter/generated source (E-A0 冻结)
- Fused build ID `15483e9e6ba495ded1125eb5f95721fb`
- Mode 512, symbol `_hexkl_q8_fused_projection_slow`
- Phase-D staged partial/epilogue IDs
- 数值顺序、ABI、bias 位置
- 48-module bindings、RPC 账本

---

## E-A2 工作范围

**目标**: 将 Phase-E Q8 fused projection (mode 512, 1-RPC) 推广到 GPT-2 全部 48 个 projection，但仅对 M=1 decode 启用融合；M>1 prefill 明确走 Phase-D staged 2-RPC policy。

**关键约束**:
- **隔离 Phase-D**: 新增 `phase_e_projection.py` / `phase_e_model.py`，不修改 `phase_d_projection.py` / `phase_d_model.py`
- **固定路由**: M=1 → fused mode 512 (1 RPC), M>1 → Phase-D staged (2 RPC), fail-loud on unsupported
- **Evidence 精确条件**: `policy="decode_fused_prefill_staged"`, `selection_condition="m_eq_1"|"m_gt_1"`, `selected_path="fused"|"staged_policy"`, `fallback_attempted=false`, `fallback_used=false`
- **Board-free 验证**: 48 个 M=1 fused 逐位等于 Phase-D staged，四类 shape 全覆盖
- **构件身份不变**: fused build ID `15483e9e6ba495ded1125eb5f95721fb`, Phase-D staged 构件及 build ID 不变

---

## 交付内容

### 1. Backend 实现

**phase_e_projection.py**: M-aware 路由

```python
def run_projection_helion_codegen_phase_e(
    name: str, quant: str, act_u8, weight_blob, 
    ascale, azp, bias, n: int, *, runner
) -> ProjectionResult:
    """Phase-E decode-fused policy: M=1 → fused (1 RPC), M>1 → staged (2 RPC)."""
    m, k = act_u8.shape
    
    # Input validation
    if quant != "q8":
        raise ValueError(f"Phase-E only supports Q8, got {quant}")
    if m <= 0:
        raise ValueError(f"M must be > 0, got {m}")
    if (k, n) not in SUPPORTED_SHAPES:
        raise ValueError(f"Shape (K={k}, N={n}) not supported")
    
    # Fixed routing: M=1 → fused, M>1 → staged policy
    if m == 1:
        # Fused path: mode 512, 1 RPC
        return _run_fused_projection(name, quant, act_u8, weight_blob, 
                                      ascale, azp, bias, n, runner)
    else:
        # Staged policy path: Phase-D 2-RPC chain
        return _run_staged_projection_policy(name, quant, act_u8, weight_blob,
                                              ascale, azp, bias, n, runner)
```

**Evidence 结构**:

```python
# Fused path (M=1)
{
  "policy": "decode_fused_prefill_staged",
  "selection_condition": "m_eq_1",
  "selected_path": "fused",
  "fallback_attempted": false,
  "fallback_used": false,
  "rpc_total": 1,
  "execution": "device" | "host-ref",
  "symbol": "_hexkl_q8_fused_projection_slow",
  "build_id": "15483e9e6ba495ded1125eb5f95721fb",
  "mode": 512,
  "correction_owner": "fused_kernel",
  "bias_location": "host_post_rpc",
  # ... input/output hashes, pool/cache/canary
}

# Staged policy path (M>1)
{
  "policy": "decode_fused_prefill_staged",
  "selection_condition": "m_gt_1",
  "selected_path": "staged_policy",
  "fallback_attempted": false,
  "fallback_used": false,
  "rpc_total": 2,
  "partial_evidence": { /* Phase-D corrected partial evidence */ },
  "epilogue_evidence": { /* Phase-D epilogue evidence */ },
  # ... merged hashes, pool/cache/canary
}
```

**phase_e_model.py**: GPT2CompilerBackendPhaseE

```python
class GPT2CompilerBackendPhaseE:
    """GPT-2 model backend with Phase-E decode-fused policy."""
    
    def __init__(self, runner):
        self.runner = runner
        self.ev = EvidenceLedger()
    
    def run_projection(self, layer: int, module: str, 
                       act_u8, weight_blob, ascale, azp, bias, n):
        """Run one projection with layer/module enrichment."""
        # Validate layer/module
        if layer < 0 or layer >= 12:
            raise ValueError(f"Layer {layer} out of range [0, 12)")
        if module not in PROJECTIONS_PER_LAYER:
            raise ValueError(f"Module {module} not in {PROJECTIONS_PER_LAYER}")
        
        # Call Phase-E projection
        name = f"transformer.h.{layer}.{module}"
        res = pep.run_projection_helion_codegen_phase_e(
            name, "q8", act_u8, weight_blob, ascale, azp, bias, n,
            runner=self.runner)
        
        # Enrich evidence with layer/module
        enriched = {**res.evidence, "layer": layer, "module": name}
        self.ev.record(enriched)
        
        return res
```

**Forward summary**:

```python
{
  "policy": "decode_fused_prefill_staged",
  "n_compiler_projections": <count>,
  "n_fused_projections": <count M=1>,
  "n_staged_projections": <count M>1>,
  "total_rpc": <sum>,
  "distinct_modules": ["attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj"],
  "distinct_shapes": [(768,2304), (768,768), (768,3072), (3072,768)],
  "all_execution_device": true,
  "any_fallback": false,
  # ... pool/cache/canary aggregates
}
```

### 2. 测试覆盖 (16 tests, all pass)

**test_qualcomm_phase_e_model_backend.py**:

- **TestPhaseEProjectionRouting** (7 tests):
  - M=1 routes to fused ✅
  - M=7/28/67 routes to staged policy ✅
  - Q4 rejected ✅
  - M≤0 rejected ✅
  - Unsupported K/N rejected ✅

- **TestPhaseEFusedVsStagedBitExact** (4 tests):
  - M=1 fused pre/post-bias bit-exact vs Phase-D staged ✅
  - 四类 shape: attn.c_attn (768,2304), attn.c_proj (768,768), mlp.c_fc (768,3072), mlp.c_proj (3072,768) ✅

- **TestPhaseEModel48Projections** (4 tests):
  - 48-projection identities (12 layers × 4 modules) ✅
  - Mixed M=1/M=28 forward (RPC 计数正确) ✅
  - Wrong module/layer rejected ✅

- **TestPhaseECrossLayerWeightSwap** (1 test):
  - Cross-layer weight swap detected ✅

### 3. 验证门

**Phase-D 零 diff** ✅:
```bash
git diff phase_d_projection.py phase_d_model.py
# (无输出)
```

**Phase-E 回归** ✅:
- 59 tests (emitter, host ref, device runtime, ABI, SDK build, adapter, model backend)
- 全部通过

**Phase-D 回归** ✅:
- 28 tests (projection, model)
- 全部通过

**测试环境**:
- Python: 3.11.15
- Executable: `/home/kevin/miniconda3/envs/main/bin/python`
- torch: 2.12.0+cpu
- numpy: 2.4.4
- pytest: 8.4.2

### 4. 构件身份 (不变)

**Fused projection**:
- Mode: `512` (Q8 fused projection, slow path)
- Symbol: `_hexkl_q8_fused_projection_slow`
- Build ID: `15483e9e6ba495ded1125eb5f95721fb` (32-hex, reproducible)
- Runtime commit: `1cad42a1021835516d9429c0a630ba79e5d5b4ee`

**Phase-D staged** (构件不变):
- Partial build ID: `e654b0ccb69d8b9e303d31b69e49404c`
- Epilogue build ID: `1bad9fa393cb3975518b883bdeae6a6e`

### 5. 支持的 shape 和模块

**四类 shape**:
- attn.c_attn: K=768, N=2304
- attn.c_proj: K=768, N=768
- mlp.c_fc: K=768, N=3072
- mlp.c_proj: K=3072, N=768

**48 个 projection**:
- 12 layers × 4 modules/layer
- Modules: `attn.c_attn`, `attn.c_proj`, `mlp.c_fc`, `mlp.c_proj`

---

## E-A2b 待完成 (等待 Worker-B schema)

**下一步**: 生成 Phase-E decode-policy model manifest

1. 消费 Worker-B E-B2 schema (`c381737d` 或后续版本)
2. 生成完整模型 manifest (48 projections, decode-fused policy)
3. 通过 Worker-B validator board-free 预检
4. 创建 E-A2b manifest-only commit

**Manifest 必须包含**:
- `policy="decode_fused_prefill_staged"`
- `n_compiler_projections=48`
- `distinct_modules=["attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj"]`
- `distinct_shapes=[(768,2304), (768,768), (768,3072), (3072,768)]`
- `fused_build_id="15483e9e6ba495ded1125eb5f95721fb"`
- `fused_runtime_commit="1cad42a1021835516d9429c0a630ba79e5d5b4ee"`
- `staged_partial_build_id="e654b0ccb69d8b9e303d31b69e49404c"`
- `staged_epilogue_build_id="1bad9fa393cb3975518b883bdeae6a6e"`
- `compiler_commit=<E-A2a commit SHA>`
- Per-projection `(layer, module, K, N, blob_sha256, bias_sha256)` bindings

---

## 交付给 Worker-B

**E-A2a 交付**:
- Backend: `phase_e_projection.py`, `phase_e_model.py`
- Tests: `test_qualcomm_phase_e_model_backend.py` (16 tests, all pass)
- HANDOFF: `PHASE_E_A2_HANDOFF_TO_B.md` (this file)
- Phase-D 零 diff 验证通过
- Phase-E 回归通过 (59 tests)
- Phase-D 回归通过 (28 tests)

**E-A2b 交付 (待 B schema)**:
- Model manifest (JSON)
- 通过 B validator
- Manifest-only commit

**Worker-B E-B2 验证清单**:

1. **静态身份门**:
   - E-A2b 是 E-A2a 的直接后代
   - E-A2a 之前的 Phase-D 文件零 diff
   - Manifest `compiler_commit` 精确绑定 E-A2a
   - Fused build ID、Phase-D staged IDs、48 module hashes 全部匹配
   - 运行冻结 validator

2. **Fresh-build** (若 fused source 不变，可复用 E-B1):
   - 从 `1cad42a1` 独立 build
   - 验证 build ID: `15483e9e6ba495ded1125eb5f95721fb`
   - Objdump 审计 (DSP6/v73, 无 qf32/FMA, 无旧 symbols, adapter marshalling-only)

3. **真板正确性**:
   - 四类 shape 的 M=1 fused 逐 projection bit-exact
   - Prefill 的 staged-policy 保持 Phase-D bit-exact
   - 三 prompt×16 token 全模型逐位
   - RPC 实测每 prompt 816、合计 2448
   - Execution、fallback、pool/cache/canary、48 blob identity 全部闭合

4. **性能协议** (正确性全绿后):
   - Baseline (Phase-D staged 4608 RPC) vs policy (decode-fused 2448 RPC)
   - 同板交错，至少两轮完整三-prompt 配对
   - `.npz` 保存每 forward/token/session 原始时延
   - 报告端到端 token/s、decode-only token/s、prefill latency
   - Baseline/policy RPC、p50/p95/mean/std、配对 CI
   - Raw artifact 与 summary JSON 的完整 SHA256

---

## 禁止项 (按工单)

- ❌ 不修改 Phase-D 冻结文件 (`phase_d_projection.py`, `phase_d_model.py`)
- ❌ 不上板 (Worker-A 是 board-free track)
- ❌ 不启动 HVX 优化
- ❌ 不启动 M28 算量优化
- ❌ 不启动跨 projection batch
- ❌ 不启动 KV pipeline
- ❌ 本轮维持"一次一项、每项一测"

---

## E-A2 完成总结

**Worker-A 交付**:
- ✅ Phase-E backend (projection + model)
- ✅ 16 tests 全过 (routing, bit-exact, 48-projection, cross-layer swap)
- ✅ Phase-D 零 diff
- ✅ Phase-E 回归 (59 tests)
- ✅ Phase-D 回归 (28 tests)
- ✅ E-A2a commit (backend + tests + HANDOFF)

**等待 Worker-B**:
- Schema 冻结后，Worker-A 生成 E-A2b manifest
- B 静态验证、真板正确性、性能协议
- 只有正确性 (bit-exact) + RPC 2448 + 端到端 token/s 全部通过，才扩到后续单变量优化

**下一步**: Worker-A 待命，等待 Worker-B E-B2 schema 发布后生成 manifest。
