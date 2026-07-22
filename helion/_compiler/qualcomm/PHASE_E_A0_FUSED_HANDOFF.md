# Phase E-A0 — Q8 Fused Projection (1-RPC, scalar epilogue)

**Status**: Source + build identity + API delivered to Worker-B. Awaiting B's schema (`phase_e.q8_fused_projection.v1`) before generating manifests. Not on-board yet.

## What was built

A **single-RPC fused projection kernel** combining the Phase-D corrected integer partial (D-A1 `807eb63c…`) and the Gap-B scalar epilogue (`1bad9fa3…`) semantics, WITHOUT materializing the `[M,D,N]` int32 intermediate buffer. Each D-block's corrected integer partial is computed in a register/stack accumulator, immediately converted to fp32, scaled by `wscale[d,n]`, and accumulated into the running fp32 sum for `(m,n)`. The int32 value never reaches memory.

**Phase D frozen semantics preserved**:
```
partial[m,d,n] = Σ_k act_u8[m,k] * weight_i8[k,n]  -  zp_u8[m] * sumw[d,n]
out[m,n] = ascale[m] * Σ_{d↑} (fp32(partial[m,d,n]) * wscale[d,n])
```
- `+0.0f` accumulator init (positive zero)
- D strictly ascending (no reordering)
- Separate fp32 multiply and separate fp32 add (no FMA)
- `ascale[m]` applied once at the end
- Build uses `-ffp-contract=off`

**New boundary**: host bias still applied AFTER this RPC returns (bias not fused yet, per work order #5).

## Independent artifact identity

- **Mode**: `512` (new, distinct from Phase D partial mode 256 and epilogue mode 256)
- **Symbol**: `_hexkl_q8_fused_projection_slow`
- **Build ID**: computed via `q8_fused_projection_device.build_descriptor(m, n, k)`  
  (distinct from Phase D partial `e654b0cc631baf2ca3ab32ebc3daa2e4` and epilogue `1bad9fa393cb3975518b883bdeae6a6e`)
- **Path**: `slow` only (scalar C++, no HVX; HVX fused kernel deferred pending v73 structure audit)

Does NOT call Phase D partial or epilogue device symbols internally. Does NOT modify Phase D frozen commits `360379f2` / `54a057a3` / `3ccda8a1` or their build identities.

## Device ABI (mode 512, ONE RPC)

### Buffers

| slot  | role                | dtype      | shape         | bytes         | layout                                 |
|-------|---------------------|------------|---------------|---------------|----------------------------------------|
| in0   | activation          | uint8      | `[M, K]`      | `M*K`         | row-major; `u8 = q_s8 + 128` (host)    |
| in1   | weight blob         | hpk1_blob  | —             | `hpk1_total`  | `HELION_Q8X4X2_KBLOCK_V1` (body+scale+sumw) |
| in2   | zp + ascale (packed)| packed     | `[M+M]`       | `M*8`         | first `M*4` bytes = int32 `zp_u8[M]` (z_s8+128); next `M*4` bytes = float32 `ascale[M]` |
| out0  | output (pre-bias)   | float32    | `[M, N]`      | `M*N*4`       | row-major; **PRE-BIAS** (host adds bias after RPC) |

**in2 packing detail**: The adapter slices `in2` as:
```c
const int* zp = (const int*)(const void*)in2;
const float* ascale = (const float*)(const void*)(in2 + M * 4);
```
This uses the existing 3-in/1-out ABI's "in2 → future metadata headroom" without requiring ABI version bump or qaic re-run.

### Blob consumption

Kernel consumes **all three** blob sections:
- `body` at `mp.packed_off`: int8 weights in `HELION_Q8X4X2_KBLOCK_V1` layout
- `scale` at `mp.scale_off`: float32 `wscale[D,N]` per-block weight scale
- `sumw` at `mp.sumw_off`: int32 `sumw[D,N]` per-block logical weight sum

### Scale contract

Same frozen contract as Phase D epilogue (from `f32_epilogue` / B's `SCALE_CONTRACT.md`):
- Each scale (wscale, ascale) must be **finite** and **non-negative**
- `+0.0` is the only legal zero (sign bit check: `-0.0` and negatives refused)
- Validated by bit inspection in adapter (no libm dependency on DSP)

### Shape constraints

- `K % 256 == 0` (K-block alignment)
- `N % 64 == 0` (N-tile alignment)
- `M, N, K > 0`

### Return codes

- `HEX_OK` (0): success
- `HEX_KSTAT_PARTIAL_RANGE`: integer partial overflow before fp32 conversion (same gate as D-A1 corrected partial)
- `HEX_KSTAT_SCALE_NOT_FINITE` / `HEX_KSTAT_SCALE_NEGATIVE`: scale contract violation
- `HEX_KSTAT_ZP_ASCALE_LEN` (249): `in2Len != M*8`
- ABI errors (≥1000): bad mode, null buffer, length mismatch, etc.

## Adapter contract (marshalling only, NO arithmetic)

The generated adapter (`adapter_cpp` in `q8_fused_projection_device.py`):
1. Validates `mode == 512`
2. Calls `hpk_check` on in1 (blob integrity + shape match)
3. Validates buffer lengths: `in0Len == M*K`, `in2Len == M*8`, `out0Len == M*N*4`
4. Slices in2 into zp and ascale
5. Validates scale contract on wscale `[D,N]` and ascale `[M]` via `_helion_check_scales`
6. Calls compute kernel with 6 pointers (act, wp, sumw, zp, wscale, ascale, out) + 3 ints (M, K, N)

Adapter contains **NO** matmul, dot product, dequantization, or epilogue arithmetic. All compute is in the kernel.

## Compute kernel signature

```c
extern "C" int _hexkl_q8_fused_projection_slow(
    const unsigned char* act,     // [M, K] row-major uint8
    const signed char* wp,         // blob body at mp.packed_off
    const int* sumw,               // [D, N] row-major int32 at mp.sumw_off
    const int* zp,                 // [M] int32 u8-domain zero point (from in2 slice)
    const float* wscale,           // [D, N] row-major fp32 at mp.scale_off
    const float* ascale,           // [M] fp32 (from in2 slice)
    float* out,                    // [M, N] row-major fp32 PRE-BIAS
    int M, int K, int N);
```

## Source locations

- **Emitter**: `helion/_compiler/qualcomm/q8_fused_projection_emit.py`  
  `emit_q8_fused_projection_slow_c(symbol: str) -> str`
- **Device ABI**: `helion/_compiler/qualcomm/q8_fused_projection_device.py`  
  `build_descriptor(m: int, n: int, k: int, path: str = "slow") -> dict`
- **Smoke tests**: `test/test_qualcomm_phase_e_fused_emit.py` (8 tests, all pass, torch-free)

## Build identity computation

Same fingerprinting as Phase D artifacts:
```python
build_id = compute_build_id(
    abi_version=2,
    mode=512,
    arch="v73",
    kernel_sha=sha256(kernel_cpp),
    adapter_sha=sha256(adapter_cpp),
    spec_build_sha=spec.build_sha256(),
    tool_sha=sha256(tc.version | dsp_arch | codegen_flags),
    deps_sha=sha256("helion_hexagon_abi.h | helion_pack_format.h | helion_q8_partial.h | helion_f32_epilogue.h"),
)
```

Spec canonical includes:
- `source_language="c++"`
- `lowering_path="slow"`
- `mode=512`
- `correction="minus_zp_u8_times_sumw_per_m_d_n_in_kernel"`
- `arithmetic_order="ascale_m * sum_d_ascending(fp32(corrected_partial)*wscale)_sep_mul_add"`
- `ffp_contract="off"`
- `shape_binding="runtime"`

## Handoff to Worker-B (E-B0)

A交付清单（不上板，等B schema）:
1. **Source**: `q8_fused_projection_emit.py` + `q8_fused_projection_device.py`
2. **Build identity**: `build_descriptor(m, n, k)` returns `{"build_id": ..., "symbol": ..., "spec": ..., "hashes": {...}}`
3. **ABI spec**: mode 512, in2 packing = `zp[M] int32 + ascale[M] fp32`, out0 = pre-bias fp32 `[M,N]`
4. **Smoke tests**: 8 torch-free tests pass

B需冻结（E-B0工单）:
- Schema `phase_e.q8_fused_projection.v1`:
  - `backend="helion_codegen"`
  - `rpc_count=1` (硬门)
  - `build_id != "e654b0cc…"` and `!= "1bad9fa3…"` (不得冒充Phase D)
  - `correction_owner="fused_kernel"`
  - `bias_location="host_post_rpc"`
  - Forbid: 内部调用旧symbols、host fallback、"外面仍跑两RPC"
- Judge同时比较3个golden:
  1. fused device pre-bias vs B独立pre-bias golden: bit-exact
  2. fused vs Phase D已签收staged device输出: bit-exact
  3. host bias后 vs post-bias golden: bit-exact
- 负控覆盖: RPC=2冒充、旧build ID、错zp/sumw/wscale、FMA/qf32、输出翻1 ULP、bias提前/重复
- 性能协议: M=1/28, staged 2-RPC vs fused 1-RPC同板同批, cold/warm分开, p50/p95/均值/标准差

A的下一步（等B schema后）:
- 按B schema生成 M=1 decode + M=28 prefill 两份manifest
- 交manifest给B做fresh-build + 独立反汇编 + 上板

## V73 structure gates (B审计，A不上板)

E-A0工单#7要求的结构硬门（B在反汇编时验证）:
- DSP6 (Hexagon v73 scalar + HVX，本阶段scalar only)
- `int32 → sf` conversion exists (Q6_P_convert_w2sf or equivalent)
- Scalar `sfmpy` (fp32 multiply) and `sfadd` (fp32 add) present
- `qf32` instructions = 0 (no Q6_Vqf32_vadd / Q6_Vqf32_vmpy)
- FMA instructions = 0 (no Q6_Vqf32_vmpyacc or sfmpyacc; `-ffp-contract=off` enforced)
- Does NOT call `_hexkl_q8_corrected_partial_*` or `_hexkl_q8_epilogue_*` symbols (no staged symbol reuse)
- Adapter only: buffer validation + slicing + `_helion_check_scales` + call; no matmul/dequant arithmetic in adapter

## Boundaries honored

- Phase D commits `360379f2` / `54a057a3` / `3ccda8a1` untouched
- Phase D build IDs `e654b0cc…` (corrected partial) and `1bad9fa3…` (epilogue) untouched
- No HVX in E-A0 (deferred to later; scalar-only per work order #5)
- No projection batch (deferred)
- No bias fusion (bias stays on host, applied post-RPC)
- No board run yet (A不上板，B fresh-build后上)
- No manifest generation yet (等B schema)

## Test matrix (GPT-2 layer-0 mlp.c_fc, per work order #6)

B必须验证的硬门（A提供构件，B执行）:
- **Shape**: K=768, N=3072 (mlp.c_fc)
- **M=1** (decode): fused pre-bias == Phase D staged pre-bias (bit-exact)
- **M=28** (prefill): fused pre-bias == Phase D staged pre-bias (bit-exact)
- **Host bias后**: fused+bias == post-bias golden (bit-exact)
- **非零zp承重**: per-token asymmetric activation quantization (torchao MappingType.ASYMMETRIC) must work; zp=0 shortcut forbidden
- **错误可证伪**: 错zp、错sumw、错wscale索引、FMA/qf32、输出翻1 ULP → 必须diverge

## Next step

A进入待命：等B冻结schema `phase_e.q8_fused_projection.v1` + judge + 负控 + 性能协议（E-B0工单）。B交付后，A按schema生成M1/M28两份manifest，再交B上板。只有正确性(bit-exact) + 单RPC + warm延迟正向改善全部通过，才扩到48 projections。
