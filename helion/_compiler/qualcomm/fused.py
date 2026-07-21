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

# The Q4 FIDELITY mode: the same integer dot, the int32 partial in a per-RPC VTCM
# lease, and a scalar IEEE epilogue. It exists because Q4 greedy generation needs
# bit equality with the host order rather than closeness to it. It is a separate
# mode number, not a variant of 17, because 17 carries M5/M6/S3 acceptance
# evidence that must not move. There is no Q8 counterpart: Q8 already passes.
MODE_Q4_FUSED_U8_F32_SCALAR_EPILOGUE_V1 = 18

SCALAR_EPI_MODES = frozenset({MODE_Q4_FUSED_U8_F32_SCALAR_EPILOGUE_V1})

# The VTCM scratch is D x 64 int32. A larger D is REFUSED with a declared status
# rather than truncated; K = 256*D, so this is K <= 4096.
SCALAR_EPI_MAX_D = 16
# N is bounded by the per-column safety array the kernel already carries.
SCALAR_EPI_MAX_N = 8192
CANARY_BYTES = 128
CANARY_WORD = 0xC0DECAFE

MODE_LAYOUT = {
    MODE_Q8_FUSED_U8_F32_V1: pf.LAYOUT_HELION_Q8X4X2_KBLOCK_V1,
    MODE_Q4_FUSED_U8_F32_V1: pf.LAYOUT_HELION_Q4X4X2_KBLOCK_V1,
    MODE_Q4_FUSED_U8_F32_SCALAR_EPILOGUE_V1: pf.LAYOUT_HELION_Q4X4X2_KBLOCK_V1,
}

# counter slots for the fixture-only diagnostic build
CN_TOTAL, CN_QF32, CN_FB, CN_DOTBLK, CN_TERMS, CN_PARTIAL_BYTES = range(6)
CN_SLOTS = 6
CN_NAMES = ("output_elements", "qf32_lanes", "fallback_lanes",
            "integer_dot_blocks", "qf32_terms", "partial_ddr_bytes")

# The scalar-epilogue mode carries eight more: the three sizes that must never be
# conflated, the lease accounting, and the two addresses that let a host CHECK
# where the partial physically lives instead of believing a comment.
(CN_VTCM_REQUESTED, CN_VTCM_GRANTED, CN_VTCM_PEAK_USED, CN_ACQUIRE,
 CN_RELEASE, CN_CANARY_CHECKS, CN_VTCM_BASE_ADDR, CN_SCRATCH_ADDR) = range(6, 14)
CN_SLOTS_SCALAR_EPI = 14
CN_NAMES_SCALAR_EPI = CN_NAMES + (
    "vtcm_requested_bytes", "vtcm_granted_bytes", "partial_vtcm_peak_bytes",
    "vtcm_acquires", "vtcm_releases", "canary_checks", "vtcm_base_addr",
    "scratch_addr")


def counter_slots(mode: int) -> int:
    return (CN_SLOTS_SCALAR_EPI if mode in SCALAR_EPI_MODES else CN_SLOTS)


def counter_names(mode: int) -> tuple[str, ...]:
    return (CN_NAMES_SCALAR_EPI if mode in SCALAR_EPI_MODES else CN_NAMES)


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


# --- the Q4 fidelity kernel (mode 18), and the D1a diagnostic it came from ----
#
# ONE generator. The D1a-2 diagnostic build and production mode 18 both call
# ``scalar_epi_kernel_fn``; the only difference is the symbol name and, for the
# diagnostic, an extra fault-injection parameter that production never emits.
# Two copies of an algorithm are two things that drift, and the one that drifts
# is the one nobody re-measured.
#
# The body is ``fused_hvx`` with exactly ONE region rewritten, so the integer dot
# is the shipped text rather than a retyped copy of it.

_SCALAR_EPI_PRELUDE = f"""
#define HFU_MAX_D {SCALAR_EPI_MAX_D}
#define HFU_CANARY_BYTES {CANARY_BYTES}
#define HFU_CANARY_WORD 0x{CANARY_WORD:08X}u

/* A canary is a full 128-byte block on each side of the scratch: what it guards
 * against is a vector store, and a single guard word could be stepped over. */
static void hfu_canary_fill(unsigned int* p) {{
    for (unsigned int i = 0; i < HFU_CANARY_BYTES / 4u; ++i) p[i] = HFU_CANARY_WORD;
}}
static int hfu_canary_ok(const unsigned int* p) {{
    for (unsigned int i = 0; i < HFU_CANARY_BYTES / 4u; ++i)
        if (p[i] != HFU_CANARY_WORD) return 0;
    return 1;
}}
"""

_SCALAR_EPI_DECLS_OLD = (
    "    const HVX_Vector m0f = Q6_V_vsplat_R(0x0F0F0F0F);\n"
    "    float accbuf[32];")

_SCALAR_EPI_DECLS_NEW = """    const HVX_Vector m0f = Q6_V_vsplat_R(0x0F0F0F0F);
    /* ---- ONE VTCM lease for this RPC, shared by every (m, tile) ----------
     * Taken after the scale validation, so an invalid blob never acquires one;
     * released on every path out of this function, exactly once. The lease is a
     * local -- there is nowhere for it to survive the call, which is the whole
     * defence against dereferencing another RPC's mapping. */
    helion_vtcm_lease lease;
    const unsigned int partial_bytes = (unsigned int)D * 64u * 4u;
    const unsigned int scratch_bytes = (partial_bytes + 127u) & ~127u;
    /* +128 lets the base be rounded UP to a 128-byte boundary without running
     * past the grant; the two canary blocks bracket the scratch. */
    const unsigned int request_bytes =
        scratch_bytes + 2u * HFU_CANARY_BYTES + 128u;
    int* scr;
    unsigned int* canary_lo;
    unsigned int* canary_hi;
    int vrc;
    if (D > HFU_MAX_D) return HEX_KSTAT_PARTIAL_LEN;
    vrc = helion_vtcm_acquire(&lease, request_bytes, 1000000u);
    if (vrc != HEX_OK) return vrc;   /* NO fallback: not qf32, not stack, not DDR */
    {
        unsigned char* a128 = (unsigned char*)
            (((unsigned long)lease.base + 127ul) & ~127ul);
        canary_lo = (unsigned int*)a128;
        scr = (int*)(a128 + HFU_CANARY_BYTES);
        canary_hi = (unsigned int*)((unsigned char*)scr + scratch_bytes);
        hfu_canary_fill(canary_lo);
        hfu_canary_fill(canary_hi);
    }
    if (counters) {
        for (int i = 6; i < 14; ++i) counters[i] = 0;
        counters[6] = (int)request_bytes;          /* vtcm_requested_bytes */
        counters[7] = (int)lease.granted_bytes;    /* vtcm_granted_bytes */
        counters[8] = (int)partial_bytes;          /* partial_vtcm_peak_bytes */
        counters[9] = 1;                           /* vtcm_acquires */
        /* the addresses themselves: where the partial lives is a question about
         * pointers, and a host can only answer it if the device reports them */
        counters[12] = (int)((unsigned long)lease.base & 0xFFFFFFFFul);
        counters[13] = (int)((unsigned long)scr & 0xFFFFFFFFul);
    }"""

_SCALAR_EPI_BODY = """                /* the int32 partial for this (tile, d) goes to the VTCM
                 * scratch of THIS RPC's lease, reused by the next d and the
                 * next tile. No [M, D, N] array exists and no partial byte
                 * reaches DDR -- the address chain starts at the lease pointer,
                 * which the disassembly gate and the reported addresses check. */
                *(HVX_UVector*)(scr + (long)d * 64 +  0) = a0;
                *(HVX_UVector*)(scr + (long)d * 64 + 32) = a1;
                if (counters) { counters[3] += 64; counters[4] += 64; }
            }
            /* scalar IEEE epilogue: per lane, d ASCENDING, read from VTCM.
             * The frozen statement order -- separate multiply and add, no FMA,
             * no qf32 -- so this is bit-identical to the scalar path. */
            for (int j = 0; j < 64; ++j) {
                const int n = nt * 64 + j;
                float acc = 0.0f;
                for (int d = 0; d < D; ++d) {
                    float p = (float)scr[(long)d * 64 + j];
                    float term = p * wscale[(long)d * N + n];
                    acc = acc + term;
                }
                float o = acc * ascale[m];
                if (!hepi_finite(o)) {
                    helion_vtcm_release(&lease);
                    if (counters) counters[10] = 1;
                    return HEX_KSTAT_NUMERIC_OVERFLOW;
                }
                out[m * N + n] = o;
                if (counters) counters[0]++;
            }
            /* every tile, immediately: a stray store is attributed to the tile
             * that made it instead of being found at the end of the call */
            if (!hfu_canary_ok(canary_lo) || !hfu_canary_ok(canary_hi)) {
                helion_vtcm_release(&lease);
                if (counters) counters[10] = 1;
                return HEX_KSTAT_VTCM_CANARY_FAILED;
            }
            if (counters) counters[11]++;
"""

# The diagnostic build's only addition: deliberate faults, so the failure gates
# can be shown to fire. ``fault`` is an extra parameter that production does not
# have, and the injected statements sit OUTSIDE the dot, the scratch derivation
# and the epilogue -- a test asserts those three regions are identical in both.
_FAULT_INJECT = """
    /* DIAGNOSTIC ONLY: fault injection, absent from the production kernel. */
    if (fault == 1) { helion_vtcm_release(&lease); return HEX_KSTAT_VTCM_ACQUIRE_FAILED; }
    if (fault == 2) canary_lo[0] = ~HFU_CANARY_WORD;
    if (fault == 3) canary_hi[0] = ~HFU_CANARY_WORD;"""


def scalar_epi_kernel_fn(name: str = "fused_q4_scalar_epi_vtcm",
                         fault_inject: bool = False) -> str:
    """``fused_hvx`` with the qf32 epilogue replaced by VTCM + scalar IEEE.

    ``fault_inject`` adds a diagnostic-only parameter and three injection sites.
    Production never passes it, so the production kernel contains no branch that
    exists only to break itself.
    """
    k = KERNEL_C
    a = k.index("                /* convert + scale")
    b = k.index("            }\n        }\n    }\n    return HEX_OK;", a)
    # The replacement closes the 64-lane loop itself (the canary check runs after
    # that loop and before the tile ends), so the original's matching brace is
    # dropped rather than left to close a loop twice.
    rest = k[b:]
    assert rest.startswith("            }\n")
    out = k[:a] + _SCALAR_EPI_BODY + rest[len("            }\n"):]
    out = out.replace(_SCALAR_EPI_DECLS_OLD, _SCALAR_EPI_DECLS_NEW, 1)

    tail = "        }\n    }\n    return HEX_OK;\n}\n"
    assert out.endswith(tail)
    out = out[: out.rfind(tail)] + (
        "        }\n    }\n"
        "    helion_vtcm_release(&lease);\n"
        "    if (counters) counters[10] = 1;\n"
        "    return HEX_OK;\n}\n")

    # keep ONLY the function: HFU_MAX_N and hfu_colsafe come from KERNEL_C, which
    # is in the same translation unit
    fn = out[out.index("int fused_hvx("):]
    # no silent fallback for this mode: the N bound is a refusal, not a detour
    fn = fn.replace(
        "    if (N > HFU_MAX_N)\n"
        "        return fused_scalar(act, wp, wscale, ascale, out, M, K, N, is_q4, counters);",
        "    if (N > HFU_MAX_N) return HEX_KSTAT_BLOB_SHAPE_MISMATCH;", 1)
    if fault_inject:
        fn = fn.replace("int fused_hvx(", f"int {name}(", 1)
        fn = fn.replace("              int* counters) {",
                        "              int* counters, int fault) {", 1)
        fn = fn.replace("        counters[13] = (int)((unsigned long)scr & 0xFFFFFFFFul);\n    }",
                        "        counters[13] = (int)((unsigned long)scr & 0xFFFFFFFFul);\n    }"
                        + _FAULT_INJECT, 1)
    else:
        fn = fn.replace("int fused_hvx(", f"int {name}(", 1)
    return _SCALAR_EPI_PRELUDE + fn


def adapter_c(mode: int, hvx: bool = True, with_counters: bool = False,
              fast_fake: bool = False) -> str:
    if mode not in MODE_LAYOUT:
        raise KeyError(f"unknown fused mode {mode}")
    is_q4 = 1 if MODE_LAYOUT[mode] == pf.LAYOUT_HELION_Q4X4X2_KBLOCK_V1 else 0
    layout = ("HPK_LAYOUT_HELION_Q4X4X2_KBLOCK_V1" if is_q4
              else "HPK_LAYOUT_HELION_Q8X4X2_KBLOCK_V1")
    # SLOW and FAST_FAKE are the same two routines for every mode: they already
    # run the scalar IEEE order. The scalar-epilogue mode differs from 16/17 in
    # the FAST path only, which is exactly the thing under test.
    hvx_fn = ("fused_q4_scalar_epi_vtcm" if mode in SCALAR_EPI_MODES
              else "fused_hvx")
    fn = ("fused_fast_fake" if fast_fake
          else hvx_fn if hvx else "fused_scalar")
    extra = counter_slots(mode) * 4 if with_counters else 0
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


def kernel_c(mode: int | None = None) -> str:
    """Blob validator + the epilogue helpers + the fused kernels.

    ``ep.KERNEL_SCALAR_C`` is included for ``hepi_scale_ok`` / ``hepi_finite`` /
    ``hepi_normal_or_zero`` -- the scale contract is shared, not restated.

    The VTCM scalar-epilogue kernel is appended for mode 18 ONLY, so the text
    compiled for the accepted modes 16/17 is byte-identical to what it was
    before mode 18 existed: their build ids, and the evidence pinned to them, do
    not move because a new kernel was added beside them.
    """
    src = (pf.BLOB_CHECK_C + '#include "helion_f32_epilogue.h"\n'
           + ep.KERNEL_SCALAR_C + ep.KERNEL_HVX_C + KERNEL_C)
    if mode in SCALAR_EPI_MODES:
        src = (pf.BLOB_CHECK_C + '#include "helion_f32_epilogue.h"\n'
               + '#include "helion_vtcm.h"\n'
               + ep.KERNEL_SCALAR_C + ep.KERNEL_HVX_C + KERNEL_C
               + scalar_epi_kernel_fn())
    return src


def support_sources(mode: int) -> list[str]:
    """Extra ``.c`` files this mode's build must compile (and fingerprint)."""
    return ["helion_vtcm.c"] if mode in SCALAR_EPI_MODES else []


def dependency_headers(mode: int) -> list[str]:
    """Headers this mode's build reads and must therefore be invalidated by."""
    heads = ["helion_f32_epilogue.h"]
    if mode in SCALAR_EPI_MODES:
        heads.append("helion_vtcm.h")
    return heads
