"""Phase E-A0: Device-JIT ABI for Q8 fused projection (1-RPC, scalar epilogue).

New Phase-E artifact. Does NOT modify Phase D partial `e654b0cc…` or epilogue
`1bad9fa3…` build IDs. Independent mode, independent symbol, independent build ID.

ABI (mode 512, ONE RPC):
    in0 uint8   act      [M,K]       (M*K B)          -- u8 = q_s8 + 128 (host)
    in1 hpk1    full Q8 blob         (body + scale + sumw; kernel reads all three)
    in2 packed  zp+ascale [M+M]      (M*4 + M*4 = M*8 B)
                                     -- first M int32s = zp_u8 (z_s8+128)
                                     -- next M float32s = ascale
    out0 float32 out     [M,N]       (M*N*4 B)        -- PRE-BIAS fp32 output

Host adds bias AFTER this RPC returns (bias not fused yet). The adapter validates
the four logical buffers (act, blob, zp+ascale packed, out), slices blob at
packed_off/scale_off/sumw_off, slices in2 into zp and ascale, validates the scale
contract (finite, non-negative, +0.0 only legal zero via sign bit), then calls the
compute kernel. Adapter contains NO matmul or dequant arithmetic.

The integer partial [M,D,N] is NEVER allocated or written to memory; each D-block's
corrected int32 partial is computed in a register/stack accumulator, immediately
converted to fp32, scaled, and accumulated. Only the final [M,N] fp32 output exists
in memory.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

from . import pack_format as pf

MODE_Q8_FUSED_PROJECTION_SLOW = 512
K_BLOCK = pf.K_BLOCK
N_TILE = pf.N_TILE
LAYOUT_ID = pf.LAYOUT_HELION_Q8X4X2_KBLOCK_V1
LAYOUT_VERSION = 1
HEX_KSTAT_ZP_ASCALE_LEN = 249  # next free in the 240-249 band


@dataclass(frozen=True)
class BufferSpec:
    name: str
    role: str
    dtype: str
    elem_bytes: int
    length_expr: str
    physical_layout: str


@dataclass(frozen=True)
class Q8FusedProjectionLaunchSpec:
    source_language: str
    lowering_path: str
    symbol: str
    mode: int
    layout_id: int
    layout_version: int
    k_block: int
    n_tile: int
    shape_binding: str
    correction: str
    arithmetic_order: str
    ffp_contract: str
    grid_rank: int
    buffers: tuple[BufferSpec, ...]
    m: int
    n: int
    k: int
    d: int

    def build_canonical(self) -> str:
        return json.dumps({
            "source_language": self.source_language,
            "lowering_path": self.lowering_path,
            "symbol": self.symbol,
            "mode": self.mode,
            "layout_id": self.layout_id,
            "layout_version": self.layout_version,
            "k_block": self.k_block,
            "n_tile": self.n_tile,
            "shape_binding": self.shape_binding,
            "correction": self.correction,
            "arithmetic_order": self.arithmetic_order,
            "ffp_contract": self.ffp_contract,
            "grid_rank": self.grid_rank,
            "buffers": [asdict(b) for b in self.buffers],
        }, sort_keys=True)

    def build_sha256(self) -> str:
        return hashlib.sha256(self.build_canonical().encode()).hexdigest()


CORRECTION = "minus_zp_u8_times_sumw_per_m_d_n_in_kernel"
ARITHMETIC_ORDER = "ascale_m * sum_d_ascending(fp32(corrected_partial)*wscale)_sep_mul_add"


def q8_fused_projection_spec(symbol: str, m: int, n: int, k: int,
                             lowering_path: str = "slow"
                             ) -> Q8FusedProjectionLaunchSpec:
    if m <= 0 or n <= 0 or k <= 0:
        raise ValueError(f"M/N/K must be positive, got M={m} N={n} K={k}")
    if k % K_BLOCK != 0:
        raise ValueError(f"K={k} not a multiple of {K_BLOCK}")
    if n % N_TILE != 0:
        raise ValueError(f"N={n} not a multiple of {N_TILE}")
    d = k // K_BLOCK
    buffers = (
        BufferSpec("in0", "activation", "uint8", 1, "M*K", "row_major[M,K]"),
        BufferSpec("in1", "weight_blob", "hpk1_blob", 1, "hpk1_total",
                   "HELION_Q8X4X2_KBLOCK_V1(body+scale+sumw)"),
        BufferSpec("in2", "zp_and_ascale_packed", "packed", 1, "M*8",
                   "int32_zp[M] + float32_ascale[M]"),
        BufferSpec("out0", "output_pre_bias", "float32", 4, "M*N*4",
                   "row_major[M,N]"),
    )
    return Q8FusedProjectionLaunchSpec(
        source_language="c++",
        lowering_path=lowering_path,
        symbol=symbol,
        mode=MODE_Q8_FUSED_PROJECTION_SLOW,
        layout_id=LAYOUT_ID,
        layout_version=LAYOUT_VERSION,
        k_block=K_BLOCK,
        n_tile=N_TILE,
        shape_binding="runtime",
        correction=CORRECTION,
        arithmetic_order=ARITHMETIC_ORDER,
        ffp_contract="off",
        grid_rank=1,
        buffers=buffers,
        m=m,
        n=n,
        k=k,
        d=d,
    )


def _sha(s: str | bytes) -> str:
    return hashlib.sha256(s.encode() if isinstance(s, str) else s).hexdigest()


def _split_includes(source: str) -> tuple[str, str]:
    inc, rest = [], []
    for line in source.splitlines(keepends=True):
        (inc if line.lstrip().startswith("#include") else rest).append(line)
    return "".join(inc), "".join(rest)


def kernel_cpp(compute_source: str) -> str:
    includes, body = _split_includes(compute_source)
    return (pf.BLOB_CHECK_C
            + '#include "helion_q8_partial.h"\n'
            + '#include "helion_f32_epilogue.h"\n'
            + includes
            + 'extern "C" {\n' + body + '\n}\n')


def adapter_cpp(spec: Q8FusedProjectionLaunchSpec) -> str:
    return f"""/* GENERATED device-JIT adapter for {spec.symbol} -- marshalling only.
 *
 * Phase E-A0 Q8 fused projection, mode {spec.mode}. in1 is the FULL Q8 HPK1 blob;
 * hpk_check validates it, body at mp.packed_off, scale at mp.scale_off, sumw at
 * mp.sumw_off. in2 is PACKED: first M int32s = u8-domain activation zero point
 * zp_u8, next M float32s = activation scale ascale. The adapter slices them,
 * validates the scale contract (wscale + ascale: finite, non-negative, +0.0 only
 * legal zero via sign bit), and calls the compute kernel. NO matmul or dequant
 * arithmetic here.
 */
#include "helion_hexagon_abi.h"
#include "helion_pack_format.h"
#include "helion_q8_partial.h"
#include "helion_f32_epilogue.h"

#define HEX_KSTAT_ZP_ASCALE_LEN {HEX_KSTAT_ZP_ASCALE_LEN}

extern "C" int {spec.symbol}(const unsigned char*, const signed char*,
                             const int*, const int*, const float*, const float*,
                             float*, int, int, int);

/* finite + sign-bit legality by bit inspection (no libm on DSP). */
static int _helion_check_scales(const float* s, int count) {{
    for (int i = 0; i < count; ++i) {{
        unsigned u = *(const unsigned*)(&s[i]);
        if ((u & 0x7F800000u) == 0x7F800000u) return HEX_KSTAT_SCALE_NOT_FINITE;
        if (u & 0x80000000u) return HEX_KSTAT_SCALE_NEGATIVE; /* neg or -0.0 */
    }}
    return HEX_OK;
}}

extern "C" int helion_kernel_entry(int mode, int M, int N, int K, float eps,
    const unsigned char* in0, int in0Len, const unsigned char* in1, int in1Len,
    const unsigned char* in2, int in2Len, unsigned char* out0, int out0Len) {{
    (void)eps;
    if (mode != {spec.mode}) return HEX_ERR_BAD_MODE;
    if (M <= 0) return HEX_KSTAT_BAD_M;
    {{
        hpk_map mp;
        int rc = hpk_check(in1, in1Len, K, N,
                           HPK_LAYOUT_HELION_Q8X4X2_KBLOCK_V1, &mp);
        if (rc != HEX_OK) return rc;
        const int D = K / {K_BLOCK};
        if (in0Len != M * K)      return HEX_KSTAT_ACT_LEN;
        if (in2Len != M * 8)      return HEX_KSTAT_ZP_ASCALE_LEN;
        if (out0Len != M * N * 4) return HEX_KSTAT_EPILOGUE_OUT_LEN;
        if (!in0 || !in1 || !in2 || !out0) return HEX_ERR_NULL_USED_BUF;
        /* slice in2: first M int32s = zp_u8, next M float32s = ascale */
        const int* zp = (const int*)(const void*)in2;
        const float* ascale = (const float*)(const void*)(in2 + M * 4);
        /* validate scale contract: wscale [D,N] and ascale [M] */
        rc = _helion_check_scales((const float*)(const void*)(in1 + mp.scale_off),
                                  D * N);
        if (rc != HEX_OK) return rc;
        rc = _helion_check_scales(ascale, M);
        if (rc != HEX_OK) return rc;
        return {spec.symbol}(in0,
                             (const signed char*)(in1 + mp.packed_off),
                             (const int*)(const void*)(in1 + mp.sumw_off),
                             zp,
                             (const float*)(const void*)(in1 + mp.scale_off),
                             ascale,
                             (float*)(void*)out0,
                             M, K, N);
    }}
}}
"""


def build_descriptor(m: int, n: int, k: int, path: str = "slow") -> dict:
    """Reproducible fused projection artifact identity. Distinct from Phase D
    partial `e654b0cc…` and epilogue `1bad9fa3…` build IDs."""
    from . import q8_fused_projection_emit as fe
    from .device import abi
    from .device import hexagon_cross as hx
    from .q8_partial_jit import compute_build_id

    if path != "slow":
        raise ValueError(
            f"E-A0 ships the SLOW fused projection only; path={path!r} (HVX fused "
            "kernel deferred pending v73 structure audit + on-silicon numerics)")
    emit = fe.emit_q8_fused_projection_slow_c
    symbol = f"_hexkl_q8_fused_projection_{path}"
    compute = emit(symbol)
    spec = q8_fused_projection_spec(symbol, m, n, k, path)
    kcpp = kernel_cpp(compute)
    adapter = adapter_cpp(spec)
    ir = json.dumps({
        "target": "q8_fused_projection_f32_pre_bias",
        "symbol": symbol,
        "out_gate": "float32[M,N]_pre_bias",
        "correction": CORRECTION,
        "correction_owner": "fused_kernel",
        "arithmetic_order": ARITHMETIC_ORDER,
        "path": path,
        "consumes_body": True,
        "consumes_scale": True,
        "consumes_sumw": True,
        "bias_location": "host_post_rpc",
    }, sort_keys=True)
    tc = hx.CrossToolchain.from_env()
    dev = hx.device_dir()
    deps = [
        dev / "helion_hexagon_abi.h",
        dev / "helion_pack_format.h",
        dev / "helion_q8_partial.h",
        dev / "helion_f32_epilogue.h",
    ]
    deps_sha = _sha("|".join(f"{p.name}:{_sha(p.read_bytes())}" for p in deps))
    tool_sha = _sha("|".join([
        tc.version,
        tc.dsp_arch,
        spec.source_language,
        str(hx.CODEGEN_FLAGS),
    ]))
    build_id = compute_build_id(
        abi_version=abi.ABI_VERSION,
        mode=MODE_Q8_FUSED_PROJECTION_SLOW,
        arch=tc.dsp_arch,
        kernel_sha=_sha(kcpp),
        adapter_sha=_sha(adapter),
        spec_build_sha=spec.build_sha256(),
        tool_sha=tool_sha,
        deps_sha=deps_sha,
    )
    hashes = {
        "generated_source": _sha(compute),
        "kernel": _sha(kcpp),
        "adapter": _sha(adapter),
        "spec": spec.build_sha256(),
        "ir": _sha(ir),
        "artifact": _sha(kcpp + "\x00" + adapter + "\x00" + spec.build_canonical()),
    }
    return {
        "compute_source": compute,
        "symbol": symbol,
        "spec": spec,
        "kernel_cpp": kcpp,
        "adapter": adapter,
        "hashes": hashes,
        "build_id": build_id,
        "M": m,
        "N": n,
        "K": k,
        "D": k // K_BLOCK,
        "path": path,
    }


def body_offset_length(k: int, n: int) -> tuple[int, int]:
    """Return (packed_off, packed_bytes) for the body section."""
    geo = pf.blob_geometry(LAYOUT_ID, k, n)
    return geo.packed_off, geo.packed_bytes

