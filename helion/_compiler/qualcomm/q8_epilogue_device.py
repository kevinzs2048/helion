"""Device-JIT plumbing for the int8 scalar fp32 epilogue (mode 256).

Structured ABI for the epilogue artifact, a sibling of the q8_partial bridge. The
compute kernel arrives from the dedicated whole-region emitter
(``q8_epilogue_emit.emit_q8_scalar_epilogue_c``); this wraps it with a mode-256
adapter that validates the four buffers and the scale contract, then calls it.
The adapter contains NO epilogue arithmetic -- validate, cast, call only.

ABI:  in0 int32 partial [M,D,N] | in1 float32 wscale [D,N] |
      in2 float32 ascale [M]    | out0 float32 out [M,N] ; D = K/256, mode 256.

Scale contract (frozen, from f32_epilogue / B's SCALE_CONTRACT.md): each scale is
finite and non-negative, with ``+0.0`` the only legal zero; ``-0.0`` and negatives
are refused by the SIGN BIT (``-0.0 < 0`` is false). Checked by bit inspection so
the freestanding DSP build needs no libm.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from dataclasses import dataclass

MODE_Q8_EPILOGUE_DEVICE = 256
K_BLOCK = 256
# wscale (in1) length status -- the generated helion_f32_epilogue.h numbers the
# partial/ascale/out/scale statuses (240-245) but not wscale, so its distinct
# code is defined at the adapter (246, the next free value in that band).
HEX_KSTAT_WSCALE_LEN = 246


@dataclass(frozen=True)
class EpilogueBufferSpec:
    name: str              # in0 / in1 / in2 / out0
    role: str              # partial / wscale / ascale / output
    dtype: str             # int32 / float32
    elem_bytes: int
    length_expr: str       # "M*D*N*4" / "D*N*4" / "M*4" / "M*N*4"
    physical_layout: str   # "row_major[M,D,N]" / ...


@dataclass(frozen=True)
class EpilogueLaunchSpec:
    source_language: str            # "c++"
    lowering_path: str              # "slow" (scalar IEEE; there is no fast path)
    symbol: str
    mode: int
    k_block: int
    shape_binding: str              # "runtime"
    arithmetic_order: str
    ffp_contract: str               # "off"
    grid_rank: int
    buffers: tuple[EpilogueBufferSpec, ...]
    m: int
    n: int
    k: int
    d: int

    def build_canonical(self) -> str:
        d = {
            "source_language": self.source_language,
            "lowering_path": self.lowering_path,
            "symbol": self.symbol,
            "mode": self.mode,
            "k_block": self.k_block,
            "shape_binding": self.shape_binding,
            "arithmetic_order": self.arithmetic_order,
            "ffp_contract": self.ffp_contract,
            "grid_rank": self.grid_rank,
            "buffers": [asdict(b) for b in self.buffers],
        }
        return json.dumps(d, sort_keys=True)

    def build_sha256(self) -> str:
        return hashlib.sha256(self.build_canonical().encode()).hexdigest()


ARITHMETIC_ORDER = "ascale_m * sum_d_ascending(fp32(partial)*wscale)_sep_mul_add"


def epilogue_spec(symbol: str, m: int, n: int, k: int) -> EpilogueLaunchSpec:
    if m <= 0 or n <= 0 or k <= 0:
        raise ValueError(f"M/N/K must be positive, got M={m} N={n} K={k}")
    if k % K_BLOCK != 0:
        raise ValueError(f"K={k} not a multiple of {K_BLOCK}")
    d = k // K_BLOCK
    buffers = (
        EpilogueBufferSpec("in0", "partial", "int32", 4, "M*D*N*4",
                           "row_major[M,D,N]"),
        EpilogueBufferSpec("in1", "wscale", "float32", 4, "D*N*4",
                           "row_major[D,N]"),
        EpilogueBufferSpec("in2", "ascale", "float32", 4, "M*4", "row_major[M]"),
        EpilogueBufferSpec("out0", "output", "float32", 4, "M*N*4",
                           "row_major[M,N]"),
    )
    return EpilogueLaunchSpec(
        source_language="c++", lowering_path="slow", symbol=symbol,
        mode=MODE_Q8_EPILOGUE_DEVICE, k_block=K_BLOCK, shape_binding="runtime",
        arithmetic_order=ARITHMETIC_ORDER, ffp_contract="off", grid_rank=1,
        buffers=buffers, m=m, n=n, k=k, d=d)


def kernel_cpp(compute_source: str) -> str:
    """The kernel translation unit: the region-lowered epilogue compute kernel.
    It is already ``extern "C"`` and carries no includes, so no wrapping is
    needed (unlike the HVX partial); a build-layer marker distinguishes the TU
    hash from the raw generated-source hash."""
    return "/* helion q8 scalar fp32 epilogue -- device translation unit */\n" \
           + compute_source


def adapter_cpp(spec: EpilogueLaunchSpec) -> str:
    """Mode-256 marshalling adapter. Validate lengths + the scale contract, cast,
    call -- no epilogue arithmetic (a test parses it)."""
    return f"""/* GENERATED device-JIT adapter for {spec.symbol} -- marshalling only.
 *
 * int8 scalar fp32 epilogue, mode {spec.mode}. Validates the four buffers and the
 * frozen scale contract (finite, non-negative, +0.0 the only legal zero via the
 * sign bit), then calls the whole-region compute kernel. No reduction math here.
 */
#include "helion_hexagon_abi.h"
#include "helion_f32_epilogue.h"

#define HEX_KSTAT_WSCALE_LEN {HEX_KSTAT_WSCALE_LEN}

extern "C" void {spec.symbol}(const int*, const float*, const float*, float*,
                              int, int, int);

/* finite + sign-bit legality by bit inspection (no libm on the DSP). */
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
    if (M <= 0 || N <= 0 || K <= 0 || (K % {spec.k_block}) != 0)
        return HEX_ERR_IN_TOO_SHORT;
    {{
        const int D = K / {spec.k_block};
        if (in0Len != M * D * N * 4) return HEX_KSTAT_PARTIAL_LEN;
        if (in1Len != D * N * 4)     return HEX_KSTAT_WSCALE_LEN;
        if (in2Len != M * 4)         return HEX_KSTAT_ACT_SCALE_LEN;
        if (out0Len != M * N * 4)    return HEX_KSTAT_EPILOGUE_OUT_LEN;
        if (!in0 || !in1 || !in2 || !out0) return HEX_ERR_NULL_USED_BUF;
        int rc = _helion_check_scales((const float*)in1, D * N);
        if (rc != HEX_OK) return rc;
        rc = _helion_check_scales((const float*)in2, M);
        if (rc != HEX_OK) return rc;
        {spec.symbol}((const int*)(const void*)in0, (const float*)(const void*)in1,
                      (const float*)(const void*)in2, (float*)(void*)out0,
                      M, N, D);
        return HEX_OK;
    }}
}}
"""
