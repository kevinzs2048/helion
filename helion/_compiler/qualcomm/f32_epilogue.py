"""``{Q8,Q4}_PARTIAL_EPILOGUE_F32_V1``: the scalar float epilogue.

Turns the integer partials into the final fp32 result, in ONE frozen order::

    acc = 0.0f
    for d = 0 .. D-1:                        # strictly ascending
        p    = float32(partial[m, d, n])     # int32 -> fp32
        term = p * weight_scale[d, n]        # per (K-block, column)
        acc  = acc + term                    # separate add, no FMA
    out[m, n] = acc * activation_scale[m]    # per ROW, applied ONCE

The activation scale is a per-row constant, so it factors out of the D sum
entirely; applying it once at the end is both what the committed per-row contract
means and one rounding instead of D of them. The weight scale cannot be moved out
-- it varies per K-block, which is the whole reason the partials are kept
separate rather than summed in the integer domain.

``-ffp-contract=off`` and separate multiply/add statements: an FMA would fuse the
multiply and add into a single rounding and this would stop being the operation
sequence the reference models.

This path is SCALAR, which matters: v73 has no IEEE fp32 vector multiply or add,
so a vector version must go through qf32 and carries a different error model
(see ``numerics_status`` and ``NUMERICS.md``). Scalar DSP ops are true IEEE, so
this path is judged by BIT EQUALITY against a per-operation fp32 reference -- not
by an envelope.

Scale contract (both kinds): finite, non-negative, and ``+0.0`` is the only
legal zero. ``-0.0`` is refused along with negatives, because a signed zero here
is almost always a sign error upstream that would otherwise flip the sign of an
entire column silently.
"""

from __future__ import annotations

import numpy as np

from . import pack_format as pf

MODE_Q8_PARTIAL_EPILOGUE_F32_V1 = 12
MODE_Q4_PARTIAL_EPILOGUE_F32_V1 = 13
MODE_Q8_PARTIAL_EPILOGUE_F32_HVX_V1 = 14
MODE_Q4_PARTIAL_EPILOGUE_F32_HVX_V1 = 15

# fallback reason slots in the counter block (fixture-only diagnostic output)
FB_TOTAL, FB_QF32, FB_WSCALE, FB_ASCALE, FB_ACCPROD, FB_NONFINITE = range(6)
FB_SLOTS = 6
FB_NAMES = ("total_lanes", "qf32_lanes", "fb_weight_scale", "fb_activation_scale",
            "fb_acc_or_product", "fb_nonfinite")

MODE_LAYOUT = {
    MODE_Q8_PARTIAL_EPILOGUE_F32_V1: pf.LAYOUT_HELION_Q8X4X2_KBLOCK_V1,
    MODE_Q4_PARTIAL_EPILOGUE_F32_V1: pf.LAYOUT_HELION_Q4X4X2_KBLOCK_V1,
    MODE_Q8_PARTIAL_EPILOGUE_F32_HVX_V1: pf.LAYOUT_HELION_Q8X4X2_KBLOCK_V1,
    MODE_Q4_PARTIAL_EPILOGUE_F32_HVX_V1: pf.LAYOUT_HELION_Q4X4X2_KBLOCK_V1,
}
HVX_MODES = frozenset({MODE_Q8_PARTIAL_EPILOGUE_F32_HVX_V1,
                       MODE_Q4_PARTIAL_EPILOGUE_F32_HVX_V1})

# --- statuses (kernel band 1..999) -------------------------------------------
HEX_KSTAT_SCALE_NOT_FINITE = 240  # a scale is NaN or +-Inf
HEX_KSTAT_SCALE_NEGATIVE = 241  # a scale is negative, or -0.0
HEX_KSTAT_NUMERIC_OVERFLOW = 242  # finite inputs produced a non-finite output
HEX_KSTAT_ACT_SCALE_LEN = 243  # in2Len != M*4
HEX_KSTAT_PARTIAL_LEN = 244  # in0Len != M*D*N*4
HEX_KSTAT_EPILOGUE_OUT_LEN = 245  # out0Len != M*N*4

EPILOGUE_STATUS_NAMES = {
    HEX_KSTAT_SCALE_NOT_FINITE: "a scale is NaN or infinite",
    HEX_KSTAT_SCALE_NEGATIVE: "a scale is negative or -0.0 (+0.0 is legal)",
    HEX_KSTAT_NUMERIC_OVERFLOW: "finite inputs produced a non-finite output",
    HEX_KSTAT_ACT_SCALE_LEN: "in2Len != M*4 (activation scale is fp32 [M])",
    HEX_KSTAT_PARTIAL_LEN: "in0Len != M*D*N*4 (partial is int32 [M, D, N])",
    HEX_KSTAT_EPILOGUE_OUT_LEN: "out0Len != M*N*4 (output is fp32 [M, N])",
}


def partial_bytes(m: int, k: int, n: int) -> int:
    return m * (k // pf.K_BLOCK) * n * 4


def act_scale_bytes(m: int) -> int:
    return m * 4


def out_bytes(m: int, n: int) -> int:
    return m * n * 4


# --- host references ----------------------------------------------------------
def scale_violation(scales: np.ndarray) -> int | None:
    """Host mirror of the device scale check. Returns a status or None.

    ``-0.0`` is caught by the SIGN BIT, not by ``< 0`` -- ``-0.0 < 0`` is false,
    so a comparison would let it through and it would silently negate a column.
    """
    a = np.asarray(scales, dtype=np.float32)
    if not np.isfinite(a).all():
        return HEX_KSTAT_SCALE_NOT_FINITE
    bits = a.view(np.uint32)
    if bool((bits & np.uint32(0x80000000)).any()):
        return HEX_KSTAT_SCALE_NEGATIVE
    return None


def reference_fp64(
    partial: np.ndarray, wscale: np.ndarray, ascale: np.ndarray
) -> np.ndarray:
    """Ideal value in float64 -- the accuracy yardstick, not a bit reference."""
    p = partial.astype(np.float64)
    acc = np.einsum("mdn,dn->mn", p, wscale.astype(np.float64))
    return acc * ascale.astype(np.float64)[:, None]


def reference_fp32_ops(
    partial: np.ndarray, wscale: np.ndarray, ascale: np.ndarray
) -> np.ndarray:
    """Per-OPERATION IEEE fp32, in the frozen order. The BIT reference.

    Vectorised over (m, n) but strictly sequential in ``d``, because ``d`` is the
    axis whose order changes the result; m and n are independent, so batching
    them cannot alter any rounding.
    """
    m, d, n = partial.shape
    acc = np.zeros((m, n), dtype=np.float32)
    for dd in range(d):  # ASCENDING, and that is part of the contract
        p = partial[:, dd, :].astype(np.float32)
        term = p * wscale[dd].astype(np.float32)
        acc = acc + term
    return (acc * ascale.astype(np.float32)[:, None]).astype(np.float32)


def ulp_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """ULP distance between two fp32 arrays, via the monotone integer map."""
    ai = a.astype(np.float32).view(np.int32).astype(np.int64)
    bi = b.astype(np.float32).view(np.int32).astype(np.int64)
    # The classic monotone map is `i = INT32_MIN - i` for negatives, and it
    # depends on INT32_MIN being NEGATIVE. Writing 0x80000000 as a positive
    # int64 breaks it: -0.0 then lands 2**32 away from +0.0 instead of 0 away.
    int32_min = np.int64(-0x80000000)
    ai = np.where(ai < 0, int32_min - ai, ai)
    bi = np.where(bi < 0, int32_min - bi, bi)
    return np.abs(ai - bi)


def accuracy_table(got: np.ndarray, ideal: np.ndarray) -> dict[str, float]:
    g = got.astype(np.float64)
    i = ideal.astype(np.float64)
    err = np.abs(g - i)
    denom = np.maximum(np.abs(i), np.finfo(np.float64).tiny)
    rel = err / denom
    return {
        "max_abs": float(err.max()),
        "max_rel": float(rel.max()),
        "max_ulp": int(ulp_diff(got, ideal.astype(np.float32)).max()),
        "rel_rms": float(np.sqrt(np.mean((err / denom) ** 2))),
        "nan": int(np.isnan(g).sum()),
        "inf": int(np.isinf(g).sum()),
    }


# --- C sources ----------------------------------------------------------------
BLOB_CHECK_C = pf.BLOB_CHECK_C

KERNEL_SCALAR_C = """
#include <string.h>
/* PATH_SLOW / production scalar epilogue.
 *
 * The operation sequence below IS the contract; it is written one operation per
 * statement so that -ffp-contract=off has something unambiguous to preserve. Any
 * fusion or reassociation makes this a different function from the reference.
 *
 * Scale rules are checked BEFORE any arithmetic, so a bad scale is reported as a
 * bad scale rather than as an overflow three statements later. -0.0 is rejected
 * via the SIGN BIT: `f < 0.0f` is FALSE for -0.0, so a comparison would admit it
 * and it would negate a whole column without any other symptom. */
static int hepi_scale_ok(float f) {
    unsigned int u;
    memcpy(&u, &f, 4);
    if ((u & 0x7F800000u) == 0x7F800000u) return HEX_KSTAT_SCALE_NOT_FINITE;
    if (u & 0x80000000u) return HEX_KSTAT_SCALE_NEGATIVE;  /* negatives AND -0.0 */
    return HEX_OK;
}

static int hepi_finite(float f) {
    unsigned int u;
    memcpy(&u, &f, 4);
    return (u & 0x7F800000u) != 0x7F800000u;
}

int f32_epilogue_scalar(const int* partial, const float* wscale,
                        const float* ascale, float* out, int M, int D, int N) {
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
                float p = (float)partial[(m * D + d) * N + n];
                float term = p * wscale[d * N + n];
                acc = acc + term;                  /* separate add: no FMA */
            }
            float o = acc * ascale[m];             /* per-row, applied ONCE */
            if (!hepi_finite(o)) return HEX_KSTAT_NUMERIC_OVERFLOW;
            out[m * N + n] = o;
        }
    }
    return HEX_OK;
}
"""


KERNEL_HVX_C = """
#include <hexagon_types.h>
#include <hexagon_protos.h>
/* PATH_FAST: the same frozen order, executed with qf32 intermediates.
 *
 *   for d ascending:  term = qf32_mul(float32(partial), wscale)
 *                     acc  = qf32_add(acc, term)
 *   out = qf32_mul(acc, ascale)
 *
 * v73 has no IEEE fp32 vector multiply or add, so qf32 is not a choice; it is
 * the only vector arithmetic available, and its error model is what M5-D2.0
 * measured and V73_QF32_EPILOGUE bounds.
 *
 * SUBNORMAL FALLBACK. M5-D2.0 found the qf32 MULTIPLY wrong by rel 2^-2 on
 * subnormal operands (the add is fine). So any lane whose scales are not
 * {+0, finite normal positive}, or whose accumulator or final product lands in
 * the subnormal range, or which produced a non-finite value, is RECOMPUTED by
 * the scalar routine -- literally the D1 statement sequence, not a second
 * approximation of it. That is what makes the fallback bit-identical to D1 by
 * construction rather than by hope.
 *
 * `counters` is optional diagnostics (NULL in production): a kernel that simply
 * never fell back would otherwise report zero and look compliant, so the host
 * predicts the same lanes independently and the two must agree. */

static int hepi_normal_or_zero(float f) {
    unsigned int u;
    memcpy(&u, &f, 4);
    if (u & 0x80000000u) return 0;                       /* negative or -0.0 */
    if ((u & 0x7F800000u) == 0x7F800000u) return 0;      /* NaN or Inf */
    if ((u & 0x7F800000u) == 0u && (u & 0x007FFFFFu)) return 0;  /* subnormal */
    return 1;
}

static int hepi_is_tiny_nonzero(float f) {
    unsigned int u;
    memcpy(&u, &f, 4);
    u &= 0x7FFFFFFFu;
    return u != 0u && u < 0x00800000u;                   /* nonzero subnormal */
}

/* Scratch for the per-column safety mask. N is bounded by the blob contract
 * (multiple of 64), and 8192 covers every production shape; a larger N falls
 * back to the scalar path wholesale rather than overflowing. */
#define HEPI_MAX_N 8192
static unsigned char colsafe[HEPI_MAX_N];

int f32_epilogue_hvx(const int* partial, const float* wscale, const float* ascale,
                     float* out, int M, int D, int N, int* counters) {
    if (N > HEPI_MAX_N) return f32_epilogue_scalar(partial, wscale, ascale,
                                                   out, M, D, N);
    for (int i = 0; i < D * N; ++i) {
        int rc = hepi_scale_ok(wscale[i]);
        if (rc != HEX_OK) return rc;
    }
    for (int m = 0; m < M; ++m) {
        int rc = hepi_scale_ok(ascale[m]);
        if (rc != HEX_OK) return rc;
    }
    if (counters) for (int i = 0; i < 6; ++i) counters[i] = 0;

    /* Whether a COLUMN is qf32-safe depends only on its D weight scales, not on
     * the row -- so it is computed once here instead of being rescanned for
     * every (m, n). Leaving it in the per-lane loop made the fixup O(M*N*D) of
     * scalar work and swamped the entire vector gain (measured: 1.01x). */
    for (int n = 0; n < N; ++n) {
        int safe = 1;
        for (int d = 0; d < D; ++d) {
            if (!hepi_normal_or_zero(wscale[d * N + n])) { safe = 0; break; }
        }
        colsafe[n] = (unsigned char)safe;
    }

    float accbuf[32];
    for (int m = 0; m < M; ++m) {
        HVX_Vector va = Q6_V_vsplat_R(*(const int*)(const void*)&ascale[m]);
        for (int n0 = 0; n0 + 32 <= N; n0 += 32) {
            HVX_Vector acc = Q6_V_vzero();
            for (int d = 0; d < D; ++d) {              /* strictly ascending */
                HVX_Vector vp = Q6_Vsf_equals_Vw(
                    *(const HVX_UVector*)(partial + (long)(m * D + d) * N + n0));
                HVX_Vector vw = *(const HVX_UVector*)(wscale + (long)d * N + n0);
                HVX_Vector term = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vp, vw));
                acc = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(acc, term));
            }
            *(HVX_UVector*)accbuf = acc;
            HVX_Vector vo = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(acc, va));
            *(HVX_UVector*)(out + m * N + n0) = vo;

            for (int j = 0; j < 32; ++j) {
                const int n = n0 + j;
                int reason = 0;
                if (!hepi_normal_or_zero(ascale[m])) reason = 4;   /* ascale */
                else if (!colsafe[n]) reason = 3;                  /* wscale */
                if (!reason) {
                    if (hepi_is_tiny_nonzero(accbuf[j])) reason = 5;
                    else if (!hepi_finite(out[m * N + n])) reason = 6;
                    else if (hepi_is_tiny_nonzero(out[m * N + n])) reason = 5;
                }
                if (counters) counters[0]++;
                if (reason) {
                    /* EXACTLY the D1 sequence, reused rather than re-derived */
                    float acc_s = 0.0f;
                    for (int d = 0; d < D; ++d) {
                        float p = (float)partial[(m * D + d) * N + n];
                        float term = p * wscale[d * N + n];
                        acc_s = acc_s + term;
                    }
                    float o = acc_s * ascale[m];
                    if (!hepi_finite(o)) return HEX_KSTAT_NUMERIC_OVERFLOW;
                    out[m * N + n] = o;
                    if (counters) {
                        if (reason == 3) counters[2]++;
                        else if (reason == 4) counters[3]++;
                        else if (reason == 5) counters[4]++;
                        else counters[5]++;
                    }
                } else {
                    if (!hepi_finite(out[m * N + n])) return HEX_KSTAT_NUMERIC_OVERFLOW;
                    if (counters) counters[1]++;
                }
            }
        }
    }
    return HEX_OK;
}
"""


def adapter_c(mode: int, with_counters: bool = False) -> str:
    """Entry point for ONE mode, bound to ONE layout. No format guessing.

    ``with_counters`` is a FIXTURE-ONLY diagnostic build: it widens out0 by a
    6-word counter block so the fallback tally can be read back. The production
    build passes NULL, so the HVX mode's buffer contract stays byte-identical to
    the scalar mode's.
    """
    if mode not in MODE_LAYOUT:
        raise KeyError(f"unknown epilogue mode {mode}")
    layout_macro = (
        "HPK_LAYOUT_HELION_Q8X4X2_KBLOCK_V1"
        if MODE_LAYOUT[mode] == pf.LAYOUT_HELION_Q8X4X2_KBLOCK_V1
        else "HPK_LAYOUT_HELION_Q4X4X2_KBLOCK_V1"
    )
    is_hvx = mode in HVX_MODES
    fn = "f32_epilogue_hvx" if is_hvx else "f32_epilogue_scalar"
    decl = ("int f32_epilogue_hvx(const int*, const float*, const float*, float*,\n"
            "                     int, int, int, int*);"
            if is_hvx else
            "int f32_epilogue_scalar(const int*, const float*, const float*, float*,\n"
            "                        int, int, int);")
    extra = FB_SLOTS * 4 if with_counters else 0
    call = (f"{fn}((const int*)(const void*)in0,\n"
            f"            (const float*)(const void*)(in1 + mp.scale_off),\n"
            f"            (const float*)(const void*)in2,\n"
            f"            (float*)(void*)out0, M, mp.d, N"
            + (", (int*)(void*)(out0 + M * N * 4))" if (is_hvx and with_counters)
               else (", 0)" if is_hvx else ")")))
    return f"""#include "helion_hexagon_abi.h"
#include "helion_pack_format.h"
#include "helion_f32_epilogue.h"

{decl}

int helion_kernel_entry(int mode, int M, int N, int K, float eps,
    const unsigned char* in0, int in0Len, const unsigned char* in1, int in1Len,
    const unsigned char* in2, int in2Len, unsigned char* out0, int out0Len) {{
    (void)eps;
    if (mode != {mode}) return HEX_ERR_BAD_MODE;
    if (M <= 0) return HEX_KSTAT_BAD_M;
    {{
        hpk_map mp;
        int rc = hpk_check(in1, in1Len, K, N, {layout_macro}, &mp);
        if (rc != HEX_OK) return rc;
        if (in0Len != M * mp.d * N * 4) return HEX_KSTAT_PARTIAL_LEN;
        if (in2Len != M * 4) return HEX_KSTAT_ACT_SCALE_LEN;
        if (out0Len != M * N * 4 + {extra}) return HEX_KSTAT_EPILOGUE_OUT_LEN;
        if (!in0 || !in1 || !in2 || !out0) return HEX_ERR_NULL_USED_BUF;
        return {call};
    }}
}}
"""


def kernel_c(hvx: bool = False) -> str:
    """Scalar always present: the HVX path CALLS it for fallback lanes."""
    body = KERNEL_SCALAR_C + (KERNEL_HVX_C if hvx else "")
    return BLOB_CHECK_C + '#include "helion_f32_epilogue.h"\n' + body


def render_c_header() -> str:
    stats = "\n".join(
        f"#define {name:<30} {value:<5} /* {EPILOGUE_STATUS_NAMES[value]} */"
        for name, value in (
            ("HEX_KSTAT_SCALE_NOT_FINITE", HEX_KSTAT_SCALE_NOT_FINITE),
            ("HEX_KSTAT_SCALE_NEGATIVE", HEX_KSTAT_SCALE_NEGATIVE),
            ("HEX_KSTAT_NUMERIC_OVERFLOW", HEX_KSTAT_NUMERIC_OVERFLOW),
            ("HEX_KSTAT_ACT_SCALE_LEN", HEX_KSTAT_ACT_SCALE_LEN),
            ("HEX_KSTAT_PARTIAL_LEN", HEX_KSTAT_PARTIAL_LEN),
            ("HEX_KSTAT_EPILOGUE_OUT_LEN", HEX_KSTAT_EPILOGUE_OUT_LEN),
        )
    )
    return f"""/* GENERATED from helion/_compiler/qualcomm/f32_epilogue.py -- DO NOT EDIT. */
#ifndef HELION_F32_EPILOGUE_H
#define HELION_F32_EPILOGUE_H

#include "helion_pack_format.h"

#define HELION_MODE_Q8_PARTIAL_EPILOGUE_F32_V1 {MODE_Q8_PARTIAL_EPILOGUE_F32_V1}
#define HELION_MODE_Q4_PARTIAL_EPILOGUE_F32_V1 {MODE_Q4_PARTIAL_EPILOGUE_F32_V1}
#define HELION_MODE_Q8_PARTIAL_EPILOGUE_F32_HVX_V1 {MODE_Q8_PARTIAL_EPILOGUE_F32_HVX_V1}
#define HELION_MODE_Q4_PARTIAL_EPILOGUE_F32_HVX_V1 {MODE_Q4_PARTIAL_EPILOGUE_F32_HVX_V1}

{stats}

#endif /* HELION_F32_EPILOGUE_H */
"""
