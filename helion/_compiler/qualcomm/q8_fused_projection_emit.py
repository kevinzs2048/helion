"""Phase E-A0: Q8 fused projection emitter (corrected partial + scalar epilogue, 1 RPC).

Combines the D-A1 corrected integer dot (uint8 dot + zp correction per (m,d,n))
with the Gap-B scalar fp32 epilogue (ascending D, separate mul/add, ascale once),
WITHOUT materializing the [M,D,N] int32 partial in memory. Each D-block's integer
partial is computed, immediately converted to fp32, scaled by wscale[d,n], and
accumulated into a running fp32 sum — the int32 value never leaves the register or
stack frame.

Phase D frozen semantics:
    partial[m,d,n] = Σk act_u8[m,k]*weight_i8[k,n] - zp_u8[m]*sumw[d,n]
    out[m,n] = ascale[m] * Σ_{d ascending} (fp32(partial[m,d,n]) * wscale[d,n])

Preserved from Phase D:
    - +0.0f accumulator init
    - D strictly ascending
    - separate fp32 multiply and separate fp32 add (no FMA)
    - ascale applied once at the end
    - -ffp-contract=off at build time

New boundary: bias stays on host (applied AFTER this RPC returns), not fused yet.
"""

from __future__ import annotations


def emit_q8_fused_projection_slow_c(symbol: str) -> str:
    """Scalar fused projection: Gap-B q8_partial dot + D-A1 zp correction + Gap-B
    epilogue fp32 reduction, with the [M,D,N] int32 partial never allocated.

    Each (m,d,n) integer partial is computed in a ``long long`` accumulator, zp-corrected,
    then immediately cast to float and accumulated into the running fp32 sum for (m,n).
    The D loop is strictly ascending; multiply and add are separate (no FMA). ascale[m]
    is applied once after the D reduction completes.

    Inputs (from adapter):
        act:   uint8 [M,K] row-major activation (u8 = q_s8 + 128)
        wp:    signed char* to blob body (HELION_Q8X4X2_KBLOCK_V1 layout)
        sumw:  int32 [D,N] row-major per-block weight sum (from blob sumw section)
        zp:    int32 [M] u8-domain activation zero point (zp_u8 = zp_s8 + 128)
        wscale: float32 [D,N] row-major per-block weight scale (from blob scale section)
        ascale: float32 [M] per-row activation scale
        out:   float32 [M,N] row-major output (PRE-BIAS; host adds bias after RPC)

    Returns HEX_OK on success, HEX_KSTAT_PARTIAL_RANGE if any D-block's integer
    partial overflows int32 range before fp32 conversion (same gate as D-A1 partial).
    """
    if not symbol.isidentifier():
        raise ValueError(f"fused projection symbol {symbol!r} is not a C identifier")
    return f"""extern "C" int {symbol}(
    const unsigned char* act, const signed char* wp, const int* sumw,
    const int* zp, const float* wscale, const float* ascale,
    float* out, int M, int K, int N) {{
    const int D = K / 256;
    for (int m = 0; m < M; ++m) {{
        const long long z = (long long)zp[m];
        for (int n = 0; n < N; ++n) {{
            float acc = 0.0f;                           /* +0.0f, positive zero */
            for (int d = 0; d < D; ++d) {{               /* D strictly ascending */
                /* ---- integer dot + zp correction (D-A1 corrected partial) ---- */
                const int nt = n / 64, nb = (n % 64) / 32, lane = n % 32;
                long long partial_i64 = 0;
                for (int kk = 0; kk < 256; ++kk) {{
                    const int kc = kk / 4, j = kk % 4;
                    const long v = (long)(((nt * D + d) * 2 + nb) * 64 + kc);
                    const long flat = (v * 32 + lane) * 4 + j;
                    partial_i64 += (long long)act[m * K + d * 256 + kk]
                                 * (long long)wp[flat];
                }}
                partial_i64 -= z * (long long)sumw[d * N + n];
                /* range-check before narrowing to int32 (same gate as D-A1) */
                if (partial_i64 > 2147483647LL || partial_i64 < -2147483648LL)
                    return HEX_KSTAT_PARTIAL_RANGE;
                /* ---- fp32 epilogue (Gap-B scalar order) ---- */
                float partial_f32 = (float)((int)partial_i64);
                float term = partial_f32 * wscale[d * N + n];  /* separate mul */
                acc = acc + term;                              /* separate add */
            }}
            out[m * N + n] = acc * ascale[m];           /* ascale applied once */
        }}
    }}
    return HEX_OK;
}}
"""
