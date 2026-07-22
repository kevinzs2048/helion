"""Device-JIT ABI for the D-A2 Q4 double-corrected partial (Phase-D).

New Phase-D artifact -- the Gap B q4_partial source / build id are NOT touched.

ABI (mode 256, ONE RPC):
    in0 uint8   act    [M,K]        (M*K B)      -- u8 = q_s8 + 128 (host)
    in1 q4 hpk1 full blob (layout 2, body K*N/2 + scale + logical SUMW; kernel
                            reads body + sumw)
    in2 int32   azp    [M]          (M*4 B)      -- u8-domain zero point z_s8+128
    out0 int32  out    [M,D,N]      (M*D*N*4 B)  -- doubly-corrected integer partial
The adapter validates with ``hpk_check`` (int4 layout 2 -> int4 dtype + K*N/2
body), slices the packed nibble body at ``mp.packed_off`` and the logical-sumw
section at ``mp.sumw_off``, and calls the kernel with an UNSIGNED weight pointer.
Both corrections (`-8*Sum_act`, `-zp_u8*logical_sumw`) live INSIDE the kernel; the
adapter contains no nibble decode / sum_act / zero-point arithmetic.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from dataclasses import dataclass

from . import pack_format as pf

MODE_Q4_CORRECTED_PARTIAL_DEVICE = 256
K_BLOCK = pf.K_BLOCK
N_TILE = pf.N_TILE
LAYOUT_ID = pf.LAYOUT_HELION_Q4X4X2_KBLOCK_V1     # 2 (int4)
LAYOUT_VERSION = 1
HEX_KSTAT_AZP_LEN = 248


@dataclass(frozen=True)
class BufferSpec:
    name: str
    role: str
    dtype: str
    elem_bytes: int
    length_expr: str
    physical_layout: str


@dataclass(frozen=True)
class Q4CorrectedPartialLaunchSpec:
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
            "symbol": self.symbol, "mode": self.mode, "layout_id": self.layout_id,
            "layout_version": self.layout_version, "k_block": self.k_block,
            "n_tile": self.n_tile, "shape_binding": self.shape_binding,
            "correction": self.correction, "grid_rank": self.grid_rank,
            "buffers": [asdict(b) for b in self.buffers],
        }, sort_keys=True)

    def build_sha256(self) -> str:
        return hashlib.sha256(self.build_canonical().encode()).hexdigest()


CORRECTION = ("minus_8_sum_act_and_minus_azp_u8_times_logical_sumw"
              "_per_m_d_n_in_kernel")


def q4_corrected_partial_spec(symbol: str, m: int, n: int, k: int,
                              lowering_path: str = "slow"
                              ) -> Q4CorrectedPartialLaunchSpec:
    if m <= 0 or n <= 0 or k <= 0:
        raise ValueError(f"M/N/K must be positive, got M={m} N={n} K={k}")
    if k % K_BLOCK != 0:
        raise ValueError(f"K={k} not a multiple of {K_BLOCK}")
    if n % N_TILE != 0:
        raise ValueError(f"N={n} not a multiple of {N_TILE}")
    d = k // K_BLOCK
    buffers = (
        BufferSpec("in0", "activation", "uint8", 1, "M*K", "row_major[M,K]"),
        BufferSpec("in1", "weight_blob", "q4_hpk1_blob", 1, "q4_hpk1_total",
                   "HELION_Q4X4X2_KBLOCK_V1(body+logical_sumw)"),
        BufferSpec("in2", "act_zero_point", "int32", 4, "M*4", "row_major[M]"),
        BufferSpec("out0", "corrected_partial", "int32", 4, "M*D*N*4",
                   "row_major[M,D,N]"),
    )
    return Q4CorrectedPartialLaunchSpec(
        source_language="c++", lowering_path=lowering_path, symbol=symbol,
        mode=MODE_Q4_CORRECTED_PARTIAL_DEVICE, layout_id=LAYOUT_ID,
        layout_version=LAYOUT_VERSION, k_block=K_BLOCK, n_tile=N_TILE,
        shape_binding="runtime", correction=CORRECTION, grid_rank=1,
        buffers=buffers, m=m, n=n, k=k, d=d)


def _sha(s: str | bytes) -> str:
    return hashlib.sha256(s.encode() if isinstance(s, str) else s).hexdigest()


def kernel_cpp(compute_source: str) -> str:
    return (pf.BLOB_CHECK_C
            + '#include "helion_q4_partial.h"\n'
            + "/* helion q4 double-corrected partial -- device translation unit */\n"
            + compute_source)


def adapter_cpp(spec: Q4CorrectedPartialLaunchSpec) -> str:
    return f"""/* GENERATED device-JIT adapter for {spec.symbol} -- marshalling only.
 *
 * D-A2 Q4 double-corrected partial, mode {spec.mode}. in1 is the FULL Q4 HPK1
 * blob (layout {spec.layout_id}); hpk_check validates int4 dtype + K*N/2 body.
 * body at mp.packed_off (UNSIGNED nibbles), logical sumw at mp.sumw_off, azp in2.
 * Both corrections are IN the kernel; no arithmetic here.
 */
#include "helion_hexagon_abi.h"
#include "helion_pack_format.h"
#include "helion_q4_partial.h"

#define HEX_KSTAT_AZP_LEN {HEX_KSTAT_AZP_LEN}

extern "C" int {spec.symbol}(const unsigned char*, const unsigned char*,
                             const int*, const int*, int*, int, int, int);

extern "C" int helion_kernel_entry(int mode, int M, int N, int K, float eps,
    const unsigned char* in0, int in0Len, const unsigned char* in1, int in1Len,
    const unsigned char* in2, int in2Len, unsigned char* out0, int out0Len) {{
    (void)eps;
    if (mode != {spec.mode}) return HEX_ERR_BAD_MODE;
    if (M <= 0) return HEX_KSTAT_BAD_M;
    {{
        hpk_map mp;
        int rc = hpk_check(in1, in1Len, K, N,
                           HPK_LAYOUT_HELION_Q4X4X2_KBLOCK_V1, &mp);
        if (rc != HEX_OK) return rc;
        if (in0Len != M * K)          return HEX_KSTAT_ACT_LEN;
        if (in2Len != M * 4)          return HEX_KSTAT_AZP_LEN;
        if (out0Len != M * mp.d * N * 4) return HEX_KSTAT_OUT_LEN;
        if (!in0 || !in1 || !in2 || !out0) return HEX_ERR_NULL_USED_BUF;
        return {spec.symbol}(in0, (const unsigned char*)(in1 + mp.packed_off),
                             (const int*)(const void*)(in1 + mp.sumw_off),
                             (const int*)(const void*)in2,
                             (int*)(void*)out0, M, K, N);
    }}
}}
"""


def build_descriptor(m: int, n: int, k: int, path: str = "slow") -> dict:
    """Reproducible Q4 double-corrected partial identity. Distinct from the Gap B
    q4 partial ids, the Phase-D Q8 corrected id, and the epilogue id."""
    from . import q4_corrected_partial_emit as ce
    from .device import abi
    from .device import hexagon_cross as hx
    from .q8_partial_jit import compute_build_id

    if path != "slow":
        raise ValueError(
            f"D-A2 ships the SLOW corrected partial only; path={path!r} (FAST HVX "
            "deferred pending on-silicon numerics)")
    symbol = f"_hexkl_q4_corrected_partial_{path}"
    compute = ce.emit_q4_corrected_partial_slow_c(symbol)
    spec = q4_corrected_partial_spec(symbol, m, n, k, path)
    kcpp = kernel_cpp(compute)
    adapter = adapter_cpp(spec)
    ir = json.dumps({"target": "q4_corrected_partial_i32", "symbol": symbol,
                     "out_gate": "int32[M,D,N]_double_corrected",
                     "correction": CORRECTION, "correction_owner": "partial_kernel",
                     "sumw_semantics": "logical_int4", "path": path,
                     "consumes_sumw": True}, sort_keys=True)
    tc = hx.CrossToolchain.from_env()
    dev = hx.device_dir()
    deps = [dev / "helion_hexagon_abi.h", dev / "helion_pack_format.h",
            dev / "helion_q4_partial.h"]
    deps_sha = _sha("|".join(f"{p.name}:{_sha(p.read_bytes())}" for p in deps))
    tool_sha = _sha("|".join([tc.version, tc.dsp_arch, spec.source_language,
                              str(hx.CODEGEN_FLAGS)]))
    build_id = compute_build_id(
        abi_version=abi.ABI_VERSION, mode=MODE_Q4_CORRECTED_PARTIAL_DEVICE,
        arch=tc.dsp_arch, kernel_sha=_sha(kcpp), adapter_sha=_sha(adapter),
        spec_build_sha=spec.build_sha256(), tool_sha=tool_sha, deps_sha=deps_sha)
    hashes = {
        "generated_source": _sha(compute), "kernel": _sha(kcpp),
        "adapter": _sha(adapter), "spec": spec.build_sha256(), "ir": _sha(ir),
        "artifact": _sha(kcpp + "\x00" + adapter + "\x00" + spec.build_canonical()),
    }
    return {"compute_source": compute, "symbol": symbol, "spec": spec,
            "kernel_cpp": kcpp, "adapter": adapter, "hashes": hashes,
            "build_id": build_id, "M": m, "N": n, "K": k, "D": k // K_BLOCK,
            "path": path}
