"""F-A7.3 single-source native symmetric resident requant renderer.

Mode 529 is additive: asymmetric mode 516 and every earlier native translation
unit remain untouched.  This file emits the standalone C implementation linked
into the resident skel and pinned byte-for-byte by its board-free test.
"""

from __future__ import annotations


def render_resident_symmetric_requant_native_c() -> str:
    """Render the standalone mode-529 native C source."""
    return r"""/* GENERATED from resident_symmetric_requant_native.py -- DO NOT EDIT.
 *
 * F-A7.3 mode 529: production-compatible symmetric per-token requant.
 * This is a new translation unit; frozen asymmetric mode 516 is unchanged.
 */
#include <math.h>

#include "helion_hexagon_abi.h"
#include "helion_pack_format.h"

/* fp32[M,N] -> resident envelope:
 *   u8[M,N] ++ zp_u8 int32[M] ++ scale fp32[M]
 *
 * Production symmetric math:
 *   amax = max(max_n(abs(x[m,n])), 1e-12f)
 *   scale = amax / 127.0f
 *   zp_s8 = 0, therefore the uint8-carrier zp_u8 is always 128
 *   q_s8 = clamp(rintf(x / scale), -128, 127)
 *   q_u8 = q_s8 + 128
 *
 * rintf under the resident build's default FE_TONEAREST mode is explicitly the
 * round-half-to-even operation used by production torch.round and by mode 516.
 */
int helion_resident_symmetric_requant_u8(
        int M, int N,
        const unsigned char *in0, int in0_elements,
        unsigned char *out0, int out0_elements) {
    if (M <= 0 || N <= 0) return HEX_KSTAT_BAD_M;
    if (in0_elements != M * N) return HEX_KSTAT_ACT_LEN;
    if (out0_elements != M * N + M * 8) return HEX_KSTAT_OUT_LEN;
    if (!in0 || !out0) return HEX_ERR_NULL_USED_BUF;
    const float *x = (const float *)(const void *)in0;
    unsigned char *q = out0;
    int *zp_u8 = (int *)(void *)(out0 + M * N);
    float *scale_out = (float *)(void *)(out0 + M * N + M * 4);
    for (int m = 0; m < M; ++m) {
        const float *row = x + m * N;
        float amax = fabsf(row[0]);
        for (int n = 1; n < N; ++n) {
            const float av = fabsf(row[n]);
            if (av > amax) amax = av;
        }
        if (amax < 1e-12f) amax = 1e-12f;
        const float scale = amax / 127.0f;
        zp_u8[m] = 128;
        scale_out[m] = scale;
        for (int n = 0; n < N; ++n) {
            int qi = (int)rintf(row[n] / scale);
            if (qi < -128) qi = -128;
            if (qi > 127) qi = 127;
            q[m * N + n] = (unsigned char)(qi + 128);
        }
    }
    return HEX_OK;
}
"""
