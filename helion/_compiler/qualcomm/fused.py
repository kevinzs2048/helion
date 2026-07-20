"""``{Q8,Q4}_FUSED_U8_F32_V1``: integer dot and float epilogue in one pass.

Same arithmetic as running the partial kernel and then the epilogue, with the
``[M, D, N]`` int32 partial buffer never existing::

    for each (m, n_tile):
        acc_f32 = 0
        for d ascending:
            partial_i32 = dot_block_256(...)          # vrmpy, int32, exact
            (q4 only) partial_i32 -= 8 * actsum[m,d]  # midpoint, integer domain
            term_f32 = qf32_mul(float32(partial_i32), wscale[d, n])
            acc_f32  = qf32_add(acc_f32, term_f32)
        out[m, n] = qf32_mul(acc_f32, ascale[m])

The only state that lives across ``d`` is the fp32 accumulator pair for the
current 64-column tile -- two vectors, 256 bytes. Nothing proportional to
``M*D*N`` is ever allocated, written or read back, which is the point: the staged
form spent a full ``M*D*N*4`` DDR round trip and a second RPC on values no caller
ever wanted.

What is NOT changed, and is inherited rather than re-derived:

* the integer dot is the M5-B / M5-C kernel, including the q4 nibble split and
  the per-``(m,d)`` ``-8*actsum`` correction;
* the float order is the M5-D1 frozen order -- ascending d, no FMA, activation
  scale applied once at the end;
* the envelope is ``V73_QF32_EPILOGUE`` and the subnormal/non-finite domain is
  the M5-D2 one, with fallback lanes recomputed by the FUSED SCALAR routine so
  they are bit-identical to it by construction;
* the blob validator and the scale contract are the shared ones.

Integer accumulation still never crosses a K-block: each ``d`` produces its own
int32 partial, is converted, scaled and added in float. Fusing changes where the
partial lives, not what it means.
"""

from __future__ import annotations

from . import f32_epilogue as ep
from . import pack_format as pf

MODE_Q8_FUSED_U8_F32_V1 = 16
MODE_Q4_FUSED_U8_F32_V1 = 17

MODE_LAYOUT = {
    MODE_Q8_FUSED_U8_F32_V1: pf.LAYOUT_HELION_Q8X4X2_KBLOCK_V1,
    MODE_Q4_FUSED_U8_F32_V1: pf.LAYOUT_HELION_Q4X4X2_KBLOCK_V1,
}

# counter slots for the fixture-only diagnostic build
CN_TOTAL, CN_QF32, CN_FB, CN_DOTBLK, CN_TERMS, CN_PARTIAL_BYTES = range(6)
CN_SLOTS = 6
CN_NAMES = ("output_elements", "qf32_lanes", "fallback_lanes",
            "integer_dot_blocks", "qf32_terms", "partial_ddr_bytes")


def out_bytes(m: int, n: int) -> int:
    return m * n * 4


def act_bytes(m: int, k: int) -> int:
    return m * k


KERNEL_C = """
#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <string.h>

/* ---- fused SCALAR: the gold, and the fallback the HVX path calls -----------
 * Written as the two validated pieces back to back, in their frozen orders, so
 * that "fused == staged" is a property of the code rather than a hope. */
static int hfu_dot_block(const unsigned char* act, const void* wp, int K, int N,
                         int m, int d, int n, int is_q4, int actsum) {
    const int D = K / 256;
    const int nt = n / 64, nb = (n % 64) / 32, lane = n % 32;
    long long acc = 0;
    for (int kk = 0; kk < 256; ++kk) {
        const int kc = kk / 4, j = kk % 4;
        const long v = (long)(((nt * D + d) * 2 + nb) * 64 + kc);
        int w;
        if (is_q4) {
            const unsigned char* wu = (const unsigned char*)wp;
            const long byte = (v >> 1) * 128 + lane * 4 + j;
            w = (v & 1) ? (int)(wu[byte] >> 4) : (int)(wu[byte] & 0x0F);
        } else {
            const signed char* ws = (const signed char*)wp;
            w = (int)ws[(v * 32 + lane) * 4 + j];
        }
        acc += (long long)act[m * K + d * 256 + kk] * (long long)w;
    }
    if (is_q4) acc -= 8LL * (long long)actsum;
    return (int)acc;
}

int fused_scalar(const unsigned char* act, const void* wp, const float* wscale,
                 const float* ascale, float* out, int M, int K, int N, int is_q4,
                 int* counters) {
    const int D = K / 256;
    for (int i = 0; i < D * N; ++i) {
        int rc = hepi_scale_ok(wscale[i]);
        if (rc != HEX_OK) return rc;
    }
    for (int m = 0; m < M; ++m) {
        int rc = hepi_scale_ok(ascale[m]);
        if (rc != HEX_OK) return rc;
    }
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int d = 0; d < D; ++d) {          /* strictly ascending */
                int asum = 0;
                if (is_q4) {
                    for (int kk = 0; kk < 256; ++kk) asum += act[m * K + d * 256 + kk];
                }
                int p = hfu_dot_block(act, wp, K, N, m, d, n, is_q4, asum);
                float pf_ = (float)p;
                float term = pf_ * wscale[d * N + n];
                acc = acc + term;                  /* separate add: no FMA */
                if (counters) { counters[3]++; counters[4]++; }
            }
            float o = acc * ascale[m];             /* per-row, applied ONCE */
            if (!hepi_finite(o)) return HEX_KSTAT_NUMERIC_OVERFLOW;
            out[m * N + n] = o;
            if (counters) counters[0]++;
        }
    }
    return HEX_OK;
}

/* ---- fused FAST_FAKE -------------------------------------------------------
 * The HVX loop NEST (m, n_tile, d, lane) with a scalar body. It settles the
 * tile / K-block / accumulator-reset structure at bitwise-zero residual before
 * any vector instruction exists, so a later divergence is attributable to an
 * instruction rather than to the iteration order. Per lane the operation
 * sequence is identical to fused_scalar, so the two must agree bit-for-bit. */
int fused_fast_fake(const unsigned char* act, const void* wp, const float* wscale,
                    const float* ascale, float* out, int M, int K, int N,
                    int is_q4, int* counters) {
    const int D = K / 256;
    const int n_tiles = N / 64;
    for (int i = 0; i < D * N; ++i) {
        int rc = hepi_scale_ok(wscale[i]);
        if (rc != HEX_OK) return rc;
    }
    for (int m = 0; m < M; ++m) {
        int rc = hepi_scale_ok(ascale[m]);
        if (rc != HEX_OK) return rc;
    }
    if (counters) for (int i = 0; i < 6; ++i) counters[i] = 0;
    for (int m = 0; m < M; ++m) {
        for (int nt = 0; nt < n_tiles; ++nt) {
            float acc[64];
            for (int j = 0; j < 64; ++j) acc[j] = 0.0f;
            for (int d = 0; d < D; ++d) {          /* strictly ascending */
                int asum = 0;
                if (is_q4) {
                    for (int kk = 0; kk < 256; ++kk) asum += act[m * K + d * 256 + kk];
                }
                for (int j = 0; j < 64; ++j) {
                    const int n = nt * 64 + j;
                    int p = hfu_dot_block(act, wp, K, N, m, d, n, is_q4, asum);
                    float pf_ = (float)p;
                    float term = pf_ * wscale[d * N + n];
                    acc[j] = acc[j] + term;
                }
                if (counters) { counters[3] += 64; counters[4] += 64; }
            }
            for (int j = 0; j < 64; ++j) {
                float o = acc[j] * ascale[m];      /* per-row, applied ONCE */
                if (!hepi_finite(o)) return HEX_KSTAT_NUMERIC_OVERFLOW;
                out[m * N + nt * 64 + j] = o;
                if (counters) counters[0]++;
            }
        }
    }
    return HEX_OK;
}

/* ---- fused HVX -------------------------------------------------------------
 * State across d is TWO fp32 accumulator vectors for the current 64-column
 * tile. No [M,D,N] array is declared, allocated or written; the only scratch is
 * the 32-float accumulator snapshot the subnormal check needs. */
#define HFU_MAX_N 8192
static unsigned char hfu_colsafe[HFU_MAX_N];

int fused_hvx(const unsigned char* act, const void* wp, const float* wscale,
              const float* ascale, float* out, int M, int K, int N, int is_q4,
              int* counters) {
    const int D = K / 256;
    const int n_tiles = N / 64;
    if (N > HFU_MAX_N)
        return fused_scalar(act, wp, wscale, ascale, out, M, K, N, is_q4, counters);
    for (int i = 0; i < D * N; ++i) {
        int rc = hepi_scale_ok(wscale[i]);
        if (rc != HEX_OK) return rc;
    }
    for (int m = 0; m < M; ++m) {
        int rc = hepi_scale_ok(ascale[m]);
        if (rc != HEX_OK) return rc;
    }
    if (counters) for (int i = 0; i < 6; ++i) counters[i] = 0;
    for (int n = 0; n < N; ++n) {
        int safe = 1;
        for (int d = 0; d < D; ++d)
            if (!hepi_normal_or_zero(wscale[d * N + n])) { safe = 0; break; }
        hfu_colsafe[n] = (unsigned char)safe;
    }

    const HVX_Vector m0f = Q6_V_vsplat_R(0x0F0F0F0F);
    float accbuf[32];
    for (int m = 0; m < M; ++m) {
        HVX_Vector va_s = Q6_V_vsplat_R(*(const int*)(const void*)&ascale[m]);
        for (int nt = 0; nt < n_tiles; ++nt) {
            HVX_Vector of[2];
            of[0] = Q6_V_vzero(); of[1] = Q6_V_vzero();
            for (int d = 0; d < D; ++d) {              /* strictly ascending */
                const unsigned char* ar = act + m * K + d * 256;
                int asum = 0;
                if (is_q4) { for (int kk = 0; kk < 256; ++kk) asum += ar[kk]; }
                HVX_Vector a0 = Q6_V_vzero(), a1 = Q6_V_vzero();
                if (is_q4) {
                    const unsigned char* wb =
                        (const unsigned char*)wp + (long)((nt * D + d) * 2) * 32 * 128;
                    for (int pv = 0; pv < 32; ++pv) {
                        int alo, ahi;
                        memcpy(&alo, ar + (2 * pv) * 4, 4);
                        memcpy(&ahi, ar + (2 * pv + 1) * 4, 4);
                        HVX_Vector vlo = Q6_V_vsplat_R(alo), vhi = Q6_V_vsplat_R(ahi);
                        HVX_Vector p0 = *(const HVX_UVector*)(wb + (long)(0 * 32 + pv) * 128);
                        HVX_Vector p1 = *(const HVX_UVector*)(wb + (long)(1 * 32 + pv) * 128);
                        a0 = Q6_Vw_vrmpyacc_VwVubVb(a0, vlo, Q6_V_vand_VV(p0, m0f));
                        a0 = Q6_Vw_vrmpyacc_VwVubVb(a0, vhi, Q6_Vub_vlsr_VubR(p0, 4));
                        a1 = Q6_Vw_vrmpyacc_VwVubVb(a1, vlo, Q6_V_vand_VV(p1, m0f));
                        a1 = Q6_Vw_vrmpyacc_VwVubVb(a1, vhi, Q6_Vub_vlsr_VubR(p1, 4));
                    }
                    HVX_Vector corr = Q6_V_vsplat_R(8 * asum);
                    a0 = Q6_Vw_vsub_VwVw(a0, corr);
                    a1 = Q6_Vw_vsub_VwVw(a1, corr);
                } else {
                    const signed char* wb =
                        (const signed char*)wp + (long)((nt * D + d) * 2) * 64 * 128;
                    for (int kc = 0; kc < 64; ++kc) {
                        int a4;
                        memcpy(&a4, ar + kc * 4, 4);
                        HVX_Vector vv = Q6_V_vsplat_R(a4);
                        a0 = Q6_Vw_vrmpyacc_VwVubVb(
                            a0, vv, *(const HVX_UVector*)(wb + (long)(0 * 64 + kc) * 128));
                        a1 = Q6_Vw_vrmpyacc_VwVubVb(
                            a1, vv, *(const HVX_UVector*)(wb + (long)(1 * 64 + kc) * 128));
                    }
                }
                /* convert + scale + accumulate IN PLACE -- the int32 partial is
                 * consumed here and never leaves the register file */
                for (int i = 0; i < 2; ++i) {
                    HVX_Vector vp = Q6_Vsf_equals_Vw(i ? a1 : a0);
                    HVX_Vector vw = *(const HVX_UVector*)(
                        wscale + (long)d * N + nt * 64 + i * 32);
                    HVX_Vector term =
                        Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vp, vw));
                    of[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(of[i], term));
                }
                if (counters) { counters[3] += 64; counters[4] += 64; }
            }
            for (int i = 0; i < 2; ++i) {
                *(HVX_UVector*)accbuf = of[i];
                HVX_Vector vo = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(of[i], va_s));
                *(HVX_UVector*)(out + m * N + nt * 64 + i * 32) = vo;
                for (int j = 0; j < 32; ++j) {
                    const int n = nt * 64 + i * 32 + j;
                    int need = 0;
                    if (!hepi_normal_or_zero(ascale[m])) need = 1;
                    else if (!hfu_colsafe[n]) need = 1;
                    else if (hepi_is_tiny_nonzero(accbuf[j])) need = 1;
                    else if (!hepi_finite(out[m * N + n])) need = 1;
                    else if (hepi_is_tiny_nonzero(out[m * N + n])) need = 1;
                    if (counters) counters[0]++;
                    if (need) {
                        /* recomputed by the FUSED SCALAR routine -- the same
                         * statements, so bit-identity is structural */
                        float acc_s = 0.0f;
                        for (int d = 0; d < D; ++d) {
                            int asum = 0;
                            if (is_q4) {
                                for (int kk = 0; kk < 256; ++kk)
                                    asum += act[m * K + d * 256 + kk];
                            }
                            int p = hfu_dot_block(act, wp, K, N, m, d, n, is_q4, asum);
                            float pf_ = (float)p;
                            float term = pf_ * wscale[d * N + n];
                            acc_s = acc_s + term;
                        }
                        float o = acc_s * ascale[m];
                        if (!hepi_finite(o)) return HEX_KSTAT_NUMERIC_OVERFLOW;
                        out[m * N + n] = o;
                        if (counters) counters[2]++;
                    } else {
                        if (!hepi_finite(out[m * N + n]))
                            return HEX_KSTAT_NUMERIC_OVERFLOW;
                        if (counters) counters[1]++;
                    }
                }
            }
        }
    }
    return HEX_OK;
}
"""


def adapter_c(mode: int, hvx: bool = True, with_counters: bool = False,
              fast_fake: bool = False) -> str:
    if mode not in MODE_LAYOUT:
        raise KeyError(f"unknown fused mode {mode}")
    is_q4 = 1 if mode == MODE_Q4_FUSED_U8_F32_V1 else 0
    layout = ("HPK_LAYOUT_HELION_Q4X4X2_KBLOCK_V1" if is_q4
              else "HPK_LAYOUT_HELION_Q8X4X2_KBLOCK_V1")
    fn = ("fused_fast_fake" if fast_fake
          else "fused_hvx" if hvx else "fused_scalar")
    extra = CN_SLOTS * 4 if with_counters else 0
    cptr = f"(int*)(void*)(out0 + M * N * 4)" if with_counters else "0"
    return f"""#include "helion_hexagon_abi.h"
#include "helion_pack_format.h"
#include "helion_f32_epilogue.h"

int {fn}(const unsigned char*, const void*, const float*, const float*, float*,
         int, int, int, int, int*);

int helion_kernel_entry(int mode, int M, int N, int K, float eps,
    const unsigned char* in0, int in0Len, const unsigned char* in1, int in1Len,
    const unsigned char* in2, int in2Len, unsigned char* out0, int out0Len) {{
    (void)eps;
    if (mode != {mode}) return HEX_ERR_BAD_MODE;
    if (M <= 0) return HEX_KSTAT_BAD_M;
    {{
        hpk_map mp;
        int rc = hpk_check(in1, in1Len, K, N, {layout}, &mp);
        if (rc != HEX_OK) return rc;
        if (in0Len != M * K) return HEX_KSTAT_ACT_LEN;
        if (in2Len != M * 4) return HEX_KSTAT_ACT_SCALE_LEN;
        if (out0Len != M * N * 4 + {extra}) return HEX_KSTAT_EPILOGUE_OUT_LEN;
        if (!in0 || !in1 || !in2 || !out0) return HEX_ERR_NULL_USED_BUF;
        return {fn}(in0, (const void*)(in1 + mp.packed_off),
                    (const float*)(const void*)(in1 + mp.scale_off),
                    (const float*)(const void*)in2,
                    (float*)(void*)out0, M, K, N, {is_q4}, {cptr});
    }}
}}
"""


def kernel_c() -> str:
    """Blob validator + the epilogue helpers + the fused kernels.

    ``ep.KERNEL_SCALAR_C`` is included for ``hepi_scale_ok`` / ``hepi_finite`` /
    ``hepi_normal_or_zero`` -- the scale contract is shared, not restated.
    """
    return (pf.BLOB_CHECK_C + '#include "helion_f32_epilogue.h"\n'
            + ep.KERNEL_SCALAR_C + ep.KERNEL_HVX_C + KERNEL_C)
