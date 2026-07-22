# Phase E Identity Closeout — Final Immutable Reference

**Status**: E-A1.1 identity closeout. 所有提交已固定，祖先链已验证，不再 amend/rebase。

**Branch**: `phase-e-q8-fused-projection`  
**Effective tip**: (this commit — E-A1.1 identity closeout)

---

## 提交链 (线性，不可重写)

```
d7f052f1000a9dc54819a13501310f8d0090b960  (E-A0 source)
  ↓
1cad42a1021835516d9429c0a630ba79e5d5b4ee  (E-A0.1 runtime closeout)
  ↓
015f2de522aaf2895076abf098400c4113d2e903  (E-A1 manifests)
  ↓
(this commit)                              (E-A1.1 identity closeout)
```

**Ancestor verification**:
- `1cad42a1^` == `d7f052f1` ✅
- `015f2de5^` == `1cad42a1` ✅
- No rebases, no amends after this point

---

## E-A0: Source commit (Fused projection kernel + emitter)

**Commit**: `d7f052f1000a9dc54819a13501310f8d0090b960`  
**Date**: 2026-07-22  
**Content**:
- Fused Q8 projection kernel (corrected partial + scalar epilogue in ONE kernel)
- Mode 512, symbol `_hexkl_q8_fused_projection_slow`
- Emitter: `helion/_compiler/qualcomm/q8_fused_projection_emit.py`
- Device ABI: `helion/_compiler/qualcomm/q8_fused_projection_device.py`
- Tests: `test/test_qualcomm_phase_e_fused_emit.py` (8 tests)

---

## E-A0.1: Runtime closeout (Host reference + device runtime + tests + handoff)

**Commit**: `1cad42a1021835516d9429c0a630ba79e5d5b4ee`  
**Date**: 2026-07-23  
**Content** (9 files changed, 1342 insertions):
- Host reference: `HostRefRunner.run_q8_fused_projection()` in `phase_d_projection.py`
- Device runtime: `HelionDeviceJitRunner.run_q8_fused_projection()` in `device_jit.py`
- Packed in2 helpers: `pack_q8_fused_in2()`, `unpack_q8_fused_in2()` in `q8_fused_projection_device.py`
- Tests (35 new tests, 43 total):
  - `test/test_qualcomm_phase_e_fused_host_bitexact.py` (6 tests)
  - `test/test_qualcomm_phase_e_fused_device_runtime.py` (4 tests)
  - `test/test_qualcomm_phase_e_packed_in2_abi.py` (8 tests)
  - `test/test_qualcomm_phase_e_sdk_build.py` (9 tests)
  - `test/test_qualcomm_phase_e_adapter_marshalling.py` (8 tests)
- Handoff doc: `helion/_compiler/qualcomm/PHASE_E_A0_1_HANDOFF_TO_B.md`

---

## E-A1: Manifest content (M1 decode + M28 prefill)

**Commit**: `015f2de522aaf2895076abf098400c4113d2e903`  
**Date**: 2026-07-23  
**Content** (2 files changed, 126 insertions):
- `test/qualcomm_phase_e_manifests/Q8_M1_fused.json`
- `test/qualcomm_phase_e_manifests/Q8_M28_fused.json`

**Manifest SHA256**:
- M1: `d487c1dc45c2c6357179bea24fc8928b071a43aa7063185cb9ea8c2ba4b8ccea`
- M28: `871bf00b5756a25da7f49dab7b351a7bd220845766362ea67bf0936095f6f23b`

**Schema**: `phase_e.q8_fused_projection.v1` (Worker-B `bccc3bc3`)

---

## 构件身份 (Immutable build identity)

**Mode**: `512` (Q8 fused projection, slow path)  
**Symbol**: `_hexkl_q8_fused_projection_slow`  
**Build ID**: `15483e9e6ba495ded1125eb5f95721fb` (32-hex, reproducible)

**SDK/Toolchain**:
- SDK: Hexagon SDK 6.5.0.0
- Tools: Hexagon Tools 19.0.07
- Compiler: QuIC LLVM Hexagon Clang version 19.0.07
- Target: hexagon-unknown-linux-musl
- DSP arch: v73 (Hexagon v73 scalar + HVX)
- Codegen flags: `-mhvx -mhvx-length=128B -O2 -ffp-contract=off`

**Fresh-build reproducibility** (verified in `test/test_qualcomm_phase_e_sdk_build.py`):
- Independent build 1: `15483e9e6ba495ded1125eb5f95721fb`
- Independent build 2: `15483e9e6ba495ded1125eb5f95721fb`
- Same source → same build ID ✅
- Different shapes (M=1, M=28) → same build ID ✅

**Phase D identity (for comparison)**:
- Partial build ID: `e654b0ccb69d8b9e303d31b69e49404c`
- Epilogue build ID: `1bad9fa393cb3975518b883bdeae6a6e`
- Fused build ID distinct: `15483e9e6ba495ded1125eb5f95721fb` ✅

---

## Source tree hashes (for identity verification)

**E-A0 source tree**: `git rev-parse d7f052f1^{tree}`  
→ `4cea146d2e7e7dccd76e28db0d8a32498bba8d40`

**E-A0.1 runtime tree**: `git rev-parse 1cad42a1^{tree}`  
→ `f8ed74ac5e0723d176c45e803e1be1ffcafe8c65`

**E-A1 manifest tree**: `git rev-parse 015f2de5^{tree}`  
→ `df4b64b93790475e9444e3ea2441c76ad8b0c324`

---

## Packed in2 ABI (frozen for mode 512)

**Layout** (ABI v2):
- Bytes `[0, 4M)`: zp_u8[M] as int32 (u8-domain activation zero point)
- Bytes `[4M, 8M)`: ascale[M] as float32 (activation scale)
- Total: `M*8` bytes exactly

**Contract**:
- Packing is copy/marshal ONLY (no arithmetic, no quantization, no reordering)
- Adapter validation: `if (in2Len != M * 8) return HEX_KSTAT_ZP_ASCALE_LEN;`
- Any layout change requires mode bump (513+) + ABI v3+

---

## Canonical bindings (Worker-B bccc3bc3 golden hashes)

**M=1 decode**:
- act_u8: `e621e220a6b4869ebe9f78601761d011592d5e68c7c166152552d725c3f197d7`
- blob: `3dd6ca66ad7da9cca1d0247093f1ca29bcbbb582affdb8ee6f6e187f867e209f`
- body: `52228a0829e25594a86f606a25aaa2a49d2f599c43977c18dbe074223fa93e23`
- scale: `76d943464da52750420eeb164ce8b25281caf76e18b41bba20b2e23537bb1102`
- sumw: `ba42da1846e28fc3b4194414e09140aa00fc46dc0d8711952361e1ac4288d619`
- ascale: `3e713bffc132da28031bac7ae16903b0aeb822b7a956b66f33478ab0350e9bf5`
- zp_u8: `cfc66af7710b364a82e05ad7018cbd4ae460e47b9cc7ffc047e56476a149bd50`
- bias: `d71a74a230d32edd0a3e2562ba65a4cbc8ca1d1ff918a5f53468b0d096ad0086`
- prebias: `fa00950724fb110b0701f2ad7aa1ece51ef2c464abef1d2f0b21c015e26353fe`
- postbias: `6c26bf5a9db3bfcdf380d4aec901242301acc86f287779135db1164765cfc00c`
- staged_prebias: `fa00950724fb110b0701f2ad7aa1ece51ef2c464abef1d2f0b21c015e26353fe`
- packed_metadata: `f627ae1b5498ef954802ff0f6ab15e7818a749773b8fe5056752d3e614572873`

**M=28 prefill**:
- act_u8: `c95b0ab97a07243605001549f9dc7af504e8beca1f12916b13c3801d3ee3fb14`
- blob: `3dd6ca66ad7da9cca1d0247093f1ca29bcbbb582affdb8ee6f6e187f867e209f` (same as M1)
- body: `52228a0829e25594a86f606a25aaa2a49d2f599c43977c18dbe074223fa93e23` (same as M1)
- scale: `76d943464da52750420eeb164ce8b25281caf76e18b41bba20b2e23537bb1102` (same as M1)
- sumw: `ba42da1846e28fc3b4194414e09140aa00fc46dc0d8711952361e1ac4288d619` (same as M1)
- ascale: `e7f7481a33bc991254bbadcae635e459fd37b2778e441d1bef63954bff1068f7`
- zp_u8: `8bb58885af35f4469cd5980a1465ba465d929ec5adb078188b936375e0d1ef8c`
- bias: `d71a74a230d32edd0a3e2562ba65a4cbc8ca1d1ff918a5f53468b0d096ad0086` (same as M1)
- prebias: `4957b2aa403f2dc2cbcdcc041df9f031c70cc77d3b17845a2579fbc7e059d77e`
- postbias: `742794efcfc2be24e401e72d45aa65098cfc20e3bc06876753507da6ae7d3fdf`
- staged_prebias: `4957b2aa403f2dc2cbcdcc041df9f031c70cc77d3b17845a2579fbc7e059d77e`
- packed_metadata: `f5a6da729dfd5d715a091538a24367455dbabca1ed8fc54c5356a22f8bcb9401`

---

## 历史记录 (解释 9089a7eb)

**问题**: Worker-B 报告只看到 `9089a7eb`，无 manifests。  
**根因**: Worker-A 在 E-A0.1 提交时多次 amend 自引用 tip SHA，产生了中间对象 `9089a7eb`。

**身份竞态时间线**:
1. 第一次提交: `9089a7eb` (runtime closeout, 引用 `3a560e20` — 但 `3a560e20` 不存在)
2. 第一次 amend: 更新 tip 引用为 `9089a7eb` → 产生新 SHA `3a560e20` (未记录)
3. 第二次 amend: 更新 tip 引用为 `3a560e20` → 产生最终 SHA `1cad42a1`
4. Manifest 提交: `015f2de5` (父为 `1cad42a1`)

**Tree 比较**:
- `9089a7eb` vs `1cad42a1`: 只有 `PHASE_E_A0_1_HANDOFF_TO_B.md` 中的自引用 SHA 不同
- 其他所有文件完全相同 (runtime methods, tests, packed in2 ABI 全部一致)
- Build ID 未因 amend 变化: `15483e9e6ba495ded1125eb5f95721fb`

**决定**: 使用 `1cad42a1` 作为 E-A0.1 runtime closeout，因为:
1. 它是 `d7f052f1` 的直接后代
2. 它是 `015f2de5` 的父提交
3. `9089a7eb` 是被 amend 覆盖的中间状态
4. Tree 相同 → 数值正确性未受影响

---

## 交付给 Worker-B

**最终身份 (唯一、不可重写)**:
- E-A0 source: `d7f052f1000a9dc54819a13501310f8d0090b960`
- E-A0.1 runtime: `1cad42a1021835516d9429c0a630ba79e5d5b4ee`
- E-A1 manifests: `015f2de522aaf2895076abf098400c4113d2e903`
- E-A1.1 identity: (this commit)
- Build ID: `15483e9e6ba495ded1125eb5f95721fb`

**Manifest 路径**:
- M1: `test/qualcomm_phase_e_manifests/Q8_M1_fused.json`
- M28: `test/qualcomm_phase_e_manifests/Q8_M28_fused.json`

**API**:
- Emitter: `helion/_compiler/qualcomm/q8_fused_projection_emit.py`
- Device ABI: `helion/_compiler/qualcomm/q8_fused_projection_device.py`
- Runtime entry: `HelionDeviceJitRunner.run_q8_fused_projection(...)`
- Host reference: `HostRefRunner.run_q8_fused_projection(...)`

**Test coverage**: 43 tests (6 test files, all pass)

---

## Worker-B 验证清单

1. **身份审计**:
   - ✅ 确认 `d7f052f1`, `1cad42a1`, `015f2de5` 四个对象可读
   - ✅ 验证祖先链: `1cad42a1^` == `d7f052f1`, `015f2de5^` == `1cad42a1`
   - ✅ 确认 `9089a7eb` vs `1cad42a1` tree 相同 (除 HANDOFF doc 自引用)
   - ✅ 确认 runtime methods 真实位于 `HelionDeviceJitRunner` / `HostRefRunner`

2. **Fresh-build**:
   - 从 `1cad42a1` 独立 build
   - 验证 build ID: `15483e9e6ba495ded1125eb5f95721fb`
   - 独立 objdump 反汇编审计 (v73 结构门)

3. **Manifest 验证**:
   - 读取 `015f2de5:test/qualcomm_phase_e_manifests/Q8_M1_fused.json`
   - 读取 `015f2de5:test/qualcomm_phase_e_manifests/Q8_M28_fused.json`
   - 通过 `bccc3bc3` schema validator
   - 验证 canonical hashes 绑定正确

4. **上板验证** (身份全绿后):
   - Actual staged 2-RPC (Phase D baseline)
   - Fused 1-RPC (Phase E candidate)
   - M1/M28 三重 bit-exact 门
   - 性能协议 (warm p50/p95, ≥50 samples)

---

## 不再 amend/rebase 承诺

从此 commit 起:
- ❌ NO amend (不再修改已提交的 commits)
- ❌ NO rebase (不再重写历史)
- ❌ NO force-push (如果 push)
- ✅ 只允许 fast-forward 新提交
- ✅ 所有后续提交必须线性追加

**Identity locked**: 本文档中的所有 SHA 已冻结。后续工作只能在此 tip 之上追加新 commits。
