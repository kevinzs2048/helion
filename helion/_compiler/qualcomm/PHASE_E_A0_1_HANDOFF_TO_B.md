# Phase E-A0.1 完成 — Worker-A → Worker-B Handoff

**Status**: E-A0.1 全部六项任务完成。源码、构件身份、API、测试套件已交付。等待 Worker-B schema 后生成 manifest 并上板。

**Branch**: `phase-e-q8-fused-projection`  
**E-A0 source commit**: `d7f052f1acae0be31fa29c72f1feb04b5cd80f4e`  
**E-A0.1 runtime closeout**: `1cad42a1021835516d9429c0a630ba79e5d5b4ee`  
**E-A1 manifest commit**: `015f2de522aaf2895076abf098400c4113d2e903`  
**Date**: 2026-07-23

## 构件身份

**Mode**: `512` (Q8 fused projection, slow path)  
**Symbol**: `_hexkl_q8_fused_projection_slow`  
**Build ID**: `15483e9e6ba495ded1125eb5f95721fb` (32-hex, reproducible)  
**SDK**: Hexagon SDK 6.5.0.0 / Tools 19.0.07  
**Compiler**: QuIC LLVM Hexagon Clang version 19.0.07  
**DSP arch**: v73 (scalar + HVX, this phase scalar only)  
**Codegen flags**: `-mhvx -mhvx-length=128B -O2 -ffp-contract=off`

**两次 fresh-build 验证**:
- Build 1 ID: `15483e9e6ba495ded1125eb5f95721fb`
- Build 2 ID: `15483e9e6ba495ded1125eb5f95721fb`
- Reproducible: ✅ (same source → same build ID)

**Phase D identity (for comparison)**:
- Partial build ID: `e654b0ccb69d8b9e303d31b69e49404c`
- Epilogue build ID: `1bad9fa393cb3975518b883bdeae6a6e`
- Fused build ID: `15483e9e6ba495ded1125eb5f95721fb` (distinct ✅)

---

## E-A0.1 交付清单（六项任务全部完成）

### Task #1: Host bit-exact self-check ✅
**Included in E-A0.1 runtime closeout commit**: `1cad42a1021835516d9429c0a630ba79e5d5b4ee`

**交付**:
- `test/test_qualcomm_phase_e_fused_host_bitexact.py` (6 tests, all pass)
  - `TestFusedHostBitExact`: fused pre-bias == Phase D staged pre-bias (M1/M28, bit-exact)
  - `TestErrorInjection`: wrong zp/sumw/wscale → output diverges (falsifiability)
- `HostRefRunner.run_q8_fused_projection()` in `phase_d_projection.py`

**验证门**:
- M=1 decode + M=28 prefill: fused pre-bias == Phase D staged (corrected_partial → epilogue) bit-exact
- Host bias后: fused+bias == post-bias golden bit-exact
- 非零 per-token zp 承重 (asymmetric quantization must work)
- 错误可证伪: 错 zp/sumw/wscale → outputs diverge

**结论**: Host reference 与 Phase D canonical 逐位一致。可证伪性通过（错误输入必须 diverge）。

---

### Task #2: Real device runtime entry ✅
**Included in E-A0.1 runtime closeout commit**: `1cad42a1021835516d9429c0a630ba79e5d5b4ee`

**交付**:
- `HelionDeviceJitRunner.run_q8_fused_projection(...)` in `device_jit.py`
- `test/test_qualcomm_phase_e_fused_device_runtime.py` (4 tests, all pass)

**API signature**:
```python
def run_q8_fused_projection(
    compute_source: str, act: np.ndarray, blob: bytes,
    azp: np.ndarray, wscale: np.ndarray, ascale: np.ndarray,
    m: int, n: int, k: int, lowering_path: str = "slow"
) -> tuple[np.ndarray, dict]:
```

**Evidence keys** (从 device 返回):
- `execution="device"`, `rpc_count=1`, `symbol="_hexkl_q8_fused_projection_slow"`
- `build_id` (32-hex, 独立于 Phase D partial/epilogue)
- `input_act_sha256`, `input_blob_sha256`, `input_in2_packed_sha256`
- `output_sha256` (float32[M,N] pre-bias)
- `session_pool="b2.3-bounded"`, `session_pool_id`, `live_sessions`, `canary_ok`
- `correction="minus_zp_u8_times_sumw_per_m_d_n_in_kernel"`
- `correction_owner="fused_kernel"`, `bias_location="host_post_rpc"`

**特性**:
- 严格 1-RPC (no fallback, no transparent retry)
- B2.3 bounded session pool (capacity-aware, LRU eviction)
- NO host fallback (device 失败 → exception, 不会 silent downgrade)

**验证门**:
- Build succeeds: DSP6 ELF, 32-hex build ID
- Build ID distinct from Phase D: `!= e654b0cc...` (partial), `!= 1bad9fa3...` (epilogue)
- Packed in2 accepted: M*8 bytes (zp[M] int32 + ascale[M] fp32)
- Evidence complete: execution, rpc, symbol, build_id, hashes, pool

**结论**: Device runtime entry 完整。Board-free 测试全过。实际 invoke 需 QCS8550 board + adb (Worker-B 上板后执行)。

---

### Task #3: Frozen packed in2 ABI ✅
**Included in E-A0.1 runtime closeout commit**: `1cad42a1021835516d9429c0a630ba79e5d5b4ee`

**交付**:
- `test/test_qualcomm_phase_e_packed_in2_abi.py` (8 tests, all pass)

**Frozen contract** (mode 512, ABI v2):
- Bytes `[0, 4M)`: zp[M] as int32, u8-domain activation zero point
- Bytes `[4M, 8M)`: ascale[M] as float32, activation scale
- Total: `M*8` bytes exactly
- Packing: copy/marshal ONLY (no arithmetic, no quantization, no reordering)
- Adapter validation: `if (in2Len != M * 8) return HEX_KSTAT_ZP_ASCALE_LEN;`

**验证门**:
- Layout frozen: bit-exact roundtrip (pack → unpack → identical)
- Packing copy only: no arithmetic, no value modification
- Wrong length detected: adapter checks `in2Len == M*8`
- Swapped order diverges: ascale first → outputs diverge (proves order matters)
- Dtype preservation: zp=int32 (not uint32/int8), ascale=float32 (not float64)
- M=1 and M=28 both work

**ABI version policy**:
- Any layout change (swap order, change dtype, add padding, change length formula) requires mode bump (513+) + ABI v3+
- This contract is FROZEN for mode 512

**结论**: Packed in2 ABI 冻结。任何修改需 mode/ABI version bump。Worker-B 必须在 schema 中验证此 contract。

---

### Task #4: SDK 6.5 fresh-build verification (≥2x) ✅
**Included in E-A0.1 runtime closeout commit**: `1cad42a1021835516d9429c0a630ba79e5d5b4ee`

**交付**:
- `test/test_qualcomm_phase_e_sdk_build.py` (9 tests, all pass)

**验证门**:
- Fresh build produces 32-hex build ID (lowercase hex)
- Independent builds same source → same build ID (reproducible)
- Different shapes (M=1, M=28) → same build ID (shape NOT in key)
- Build produces DSP6 ELF (EM_HEXAGON=164, hexagon-v73)
- Build ID distinct from Phase D: `!= e654b0cc...`, `!= 1bad9fa3...`
- Adapter marshalling only (text inspection: no K-loop, no dot_product, no dequantize)
- Kernel source contains Phase D frozen patterns (0.0f init, D ascending, separate mul/add)
- Build fingerprint includes deps (dsp_arch=v73)

**Disassembly structure gates** (Worker-B 将在 board 上验证):
- DSP6 (Hexagon v73 scalar + HVX, 本阶段 scalar only)
- int32→sf conversion exists (Q6_P_convert_w2sf or equivalent)
- Scalar sfmpy (fp32 multiply) and sfadd (fp32 add) present
- qf32 instructions = 0 (no Q6_Vqf32_vadd / Q6_Vqf32_vmpy)
- FMA instructions = 0 (no Q6_Vqf32_vmpyacc or sfmpyacc; `-ffp-contract=off` enforced)
- Does NOT call `_hexkl_q8_corrected_partial_*` or `_hexkl_q8_epilogue_*` symbols

**结论**: SDK 6.5 fresh-build 正常。Build ID 可复现。Worker-B 将在 board 上跑 objdump 结构审计。

---

### Task #5: Adapter marshalling-only proved by test ✅
**Included in E-A0.1 runtime closeout commit**: `1cad42a1021835516d9429c0a630ba79e5d5b4ee`

**交付**:
- `test/test_qualcomm_phase_e_adapter_marshalling.py` (8 tests, all pass)

**Marshalling-only contract** (PROVED by test, not just declared):
- NO matmul: no K-loop, no dot product, no int8 weight indexing
- NO dequant: no scale multiply in data paths, no zp subtract in data paths
- NO epilogue: no fp32 accumulation, no D-loop over blocks, no output indexing
- ONLY validation: `hpk_check`, `_helion_check_scales`, buffer length checks
- ONLY slicing: `in2 → zp/ascale`, `blob → body/scale/sumw`
- ONLY type casting: `void* → typed pointers` for kernel call
- ONLY kernel call: `return kernel_symbol(...)` with marshalled args

**验证门**:
- No matmul arithmetic (text inspection: no K-loop, no dot_product, no weight[k])
- No dequant arithmetic (text inspection: no `x * wscale`, no `x * ascale`, no `result =`)
- No epilogue arithmetic (text inspection: no D-loop, no fp32 accumulation, no `out[m]`)
- Only validation/slice/call (text inspection: has hpk_check, buffer slicing, kernel call)
- All arithmetic in kernel, NOT in adapter (kernel has loops/accumulation, adapter doesn't)
- Adapter calls kernel, does not duplicate (no M/N/D loops, no `partial_i64`, no `acc`)

**结论**: Adapter = marshalling only, 已由测试证明（不是只有 HANDOFF.md 声明）。

---

### Task #6: Handoff to Worker-B ✅
**This document** — Final handoff with commit/tip/build-ID/API

**交付给 Worker-B**:
1. **Source commit**: `d7f052f1acae0be31fa29c72f1feb04b5cd80f4e` (branch `phase-e-q8-fused-projection`)
2. **Runtime/effective tip**: (this commit — E-A0.1 closeout)
3. **API**:
   - Emitter: `helion/_compiler/qualcomm/q8_fused_projection_emit.py`
   - Device ABI: `helion/_compiler/qualcomm/q8_fused_projection_device.py`
   - Runtime entry: `HelionDeviceJitRunner.run_q8_fused_projection(...)`
   - Host reference: `HostRefRunner.run_q8_fused_projection(...)`
4. **Build identity**:
   - Mode: `512` (new, independent from Phase D)
   - Symbol: `_hexkl_q8_fused_projection_slow`
   - Build ID: `15483e9e6ba495ded1125eb5f95721fb` (32-hex, reproducible)
   - SDK: Hexagon SDK 6.5.0.0 / Tools 19.0.07
   - Compiler: QuIC LLVM Hexagon Clang version 19.0.07
   - DSP arch: v73
5. **Test suites** (43 tests total, all pass):
   - `test/test_qualcomm_phase_e_fused_emit.py` (8 tests): emit + descriptor smoke
   - `test/test_qualcomm_phase_e_fused_host_bitexact.py` (6 tests): host bit-exact + error injection
   - `test/test_qualcomm_phase_e_fused_device_runtime.py` (4 tests): device runtime entry smoke
   - `test/test_qualcomm_phase_e_packed_in2_abi.py` (8 tests): frozen packed in2 ABI
   - `test/test_qualcomm_phase_e_sdk_build.py` (9 tests): SDK fresh-build verification
   - `test/test_qualcomm_phase_e_adapter_marshalling.py` (8 tests): adapter marshalling-only proof
6. **Handoff doc**: `PHASE_E_A0_1_HANDOFF_TO_B.md` (this file)
7. **Original handoff**: `PHASE_E_A0_FUSED_HANDOFF.md` (from E-A0 commit `d7f052f1`)

---

## Worker-B 必须完成的工作 (E-B0 工单)

### B0.1: Schema 冻结
**要求**: 创建 `phase_e.q8_fused_projection.v1` schema，冻结以下硬门:
- `backend="helion_codegen"`
- `rpc_count=1` (硬门，不得 2)
- `build_id != "e654b0ccb69d8b9e303d31b69e49404c"` (不得冒充 Phase D partial)
- `build_id != "1bad9fa393cb3975518b883bdeae6a6e"` (不得冒充 Phase D epilogue)
- `correction_owner="fused_kernel"` (不得 "host", 不得 "adapter")
- `bias_location="host_post_rpc"` (bias 仍在 host, 未融合)
- `packed_in2_abi="zp_int32_M_ascale_float32_M_total_M8"` (冻结 layout)
- Forbid: 内部调用 `_hexkl_q8_corrected_partial_*` / `_hexkl_q8_epilogue_*` symbols
- Forbid: host fallback (execution 必须 "device")
- Forbid: 外面仍跑 2-RPC (staged chain 伪装成 fused)

### B0.2: Judge 三重比较
**要求**: 同时比较三个 golden，全部 bit-exact:
1. Fused device pre-bias vs B 独立 pre-bias golden: bit-exact
2. Fused device pre-bias vs Phase D 已签收 staged device 输出: bit-exact
3. Host bias后 (fused device pre-bias + bias) vs post-bias golden: bit-exact

**Test matrix**:
- Shape: K=768, N=3072 (mlp.c_fc)
- M=1 (decode): fused pre-bias == Phase D staged pre-bias (bit-exact)
- M=28 (prefill): fused pre-bias == Phase D staged pre-bias (bit-exact)
- Host bias后: fused+bias == post-bias golden (bit-exact)
- 非零 zp 承重: per-token asymmetric activation quantization (torchao MappingType.ASYMMETRIC)
- 错误可证伪: 错 zp、错 sumw、错 wscale、FMA/qf32、输出翻 1 ULP → 必须 diverge

### B0.3: 负控覆盖
**要求**: 证明以下错误会被检测到（输出 diverge 或 fail loud）:
- RPC=2 冒充: 外面跑 staged 2-RPC 但 evidence 报 rpc_count=1 → judge 拒绝
- 旧 build ID: `build_id == "e654b0cc..."` or `== "1bad9fa3..."` → schema 拒绝
- 错 zp: flip one zp element → fused output != golden
- 错 sumw: corrupt sumw section in blob → fused output != golden
- 错 wscale: modify one wscale element → fused output != golden
- FMA/qf32: 如果 kernel 用了 FMA 或 qf32 → 输出翻 1 ULP → judge 检测到
- 输出翻 1 ULP: inject output bit flip → judge 检测到 (bit-exact gate)
- Bias 提前: bias 在 RPC 内部融合 → 输出 != pre-bias golden → judge 检测到
- Bias 重复: bias 在 host 加两次 → 输出 != post-bias golden → judge 检测到

### B0.4: 性能协议
**要求**: M=1/28, staged 2-RPC vs fused 1-RPC 同板同批，cold/warm 分开
- Cold: 每次 fresh session open (session 不复用)
- Warm: session 复用 (resident weight hit)
- 统计: p50/p95/均值/标准差
- 硬门: fused 1-RPC warm p50 延迟 < staged 2-RPC warm p50 延迟 (性能正向改善)

### B0.5: V73 结构审计
**要求**: objdump 反汇编 + 结构计数，验证以下硬门:
- DSP6 (Hexagon v73 scalar + HVX, 本阶段 scalar only)
- `int32 → sf` conversion exists (Q6_P_convert_w2sf or equivalent)
- Scalar `sfmpy` (fp32 multiply) and `sfadd` (fp32 add) present
- `qf32` instructions = 0 (no Q6_Vqf32_vadd / Q6_Vqf32_vmpy)
- FMA instructions = 0 (no Q6_Vqf32_vmpyacc or sfmpyacc; `-ffp-contract=off` enforced)
- Does NOT call `_hexkl_q8_corrected_partial_*` or `_hexkl_q8_epilogue_*` symbols (no staged symbol reuse)
- Adapter only: buffer validation + slicing + `_helion_check_scales` + call; no matmul/dequant arithmetic in adapter

### B0.6: Fresh-build + manifest generation
**要求**:
- Worker-B fresh-build (独立于 Worker-A build): 同样的 source → 同样的 build ID (可复现性)
- 生成两份 manifest:
  - M=1 decode: `phase_e_q8_fused_m1_decode.json`
  - M=28 prefill: `phase_e_q8_fused_m28_prefill.json`
- Manifest 必须包含: build_id, symbol, mode, rpc_count, correction_owner, bias_location, packed_in2_abi
- 上板验证: 两份 manifest 都能正确 invoke，输出 bit-exact

---

## Phase E-A0.1 完成总结

**Worker-A 交付**:
- ✅ 6 项任务全部完成
- ✅ 43 tests 全过 (6个测试文件)
- ✅ E-A0 source commit `d7f052f1`
- ✅ E-A0.1 runtime/effective tip (this commit)
- ✅ Build ID `15483e9e6ba495ded1125eb5f95721fb` (32-hex, reproducible)
- ✅ Host bit-exact 与 Phase D canonical 逐位一致
- ✅ Device runtime entry 完整 (board-free 验证)
- ✅ Packed in2 ABI 冻结 (mode 512, ABI v2)
- ✅ SDK 6.5 fresh-build 可复现
- ✅ Adapter marshalling-only 已由测试证明

**Worker-A 不上板**: Phase E-A0.1 所有工作是 board-free (emitter, device ABI, host reference, build verification)。Worker-B 将在 QCS8550 board 上执行 fresh-build, objdump 审计, judge 三重比较, 性能协议, manifest 生成, 上板验证。

**等待 Worker-B**: Schema 冻结后，Worker-A 可按 schema 生成 M1/M28 两份 manifest，再交 B 上板。只有正确性 (bit-exact) + 单 RPC + warm 延迟正向改善全部通过，才扩到 48 projections。

**下一步**: Worker-B 启动 E-B0 (schema + judge + 负控 + 性能 + 审计 + 上板)。
