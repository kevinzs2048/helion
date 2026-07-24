"""Phase F-A4.2: single-source renderer for the four NATIVE resident MLP kernels
(modes 515 GELU-new / 516 requant / 517 c_proj Q8 projection / 519 residual-add).

F-A4.1 bound these modes in the ABI and shipped a board-free host oracle
(``resident_mlp_ref``) with no native DSP kernel behind them. This module renders
the real native C -- the file the resident-only skel actually compiles -- so the
board path runs the same numerics the oracle defines, and a drift test binds the
checked-in ``helion_resident_mlp_native.c`` to this renderer byte-for-byte, the
same discipline as the frozen 513/514 native source (``resident_q8_native``).

The four kernels live in their OWN translation unit; the FROZEN
``helion_resident_q8_native.c`` (513/514 identity) is never edited. Mode 517
carries its OWN symbol (``helion_resident_cproj_q8_projection``) but forwards to
the frozen ``helion_resident_q8_projection`` core, so it is bit-exact to the 513
numeric core at K=3072/N=768 while keeping a distinct call-graph node.

Numeric contracts (mirrors of ``resident_mlp_ref``):

* 515 GELU-new: ``0.5*x*(1+tanh(sqrt(2/pi)*(x+0.044715*x^3)))``, fp32 elementwise
  with ``tanhf`` -- judged by the FROZEN joint abs/rel/ULP predicate vs the fp64
  golden, NOT elevated to a host-bit-exact requirement;
* 516 requant: per-token(1,N) asymmetric int8[-128,127] -> u8(+128); the envelope
  carries the U8-DOMAIN zp (``zp_s8 + 128``) so 517 consumes it with NO host-side
  qparam conversion. ``rintf`` under the default rounding mode reproduces numpy's
  round-half-to-even byte-for-byte;
* 517 c_proj: forwards to the frozen Q8 projection core (own identity);
* 519 residual: ``out[m,n] = x[m,n] + proj[m,n]``, op-by-op fp32.
"""

from __future__ import annotations


def render_resident_mlp_native_c() -> str:
    """Render the native resident MLP source. Deterministic: the drift-pin test
    asserts the checked-in .c equals this output byte-for-byte."""
    return r"""/* GENERATED from helion/_compiler/qualcomm/device/resident_mlp_native.py
 *   -- DO NOT EDIT. Regenerate:
 *   python -c "from helion._compiler.qualcomm.device import resident_mlp_native \
 *     as r; print(r.render_resident_mlp_native_c(), end='')" \
 *     > helion_resident_mlp_native.c
 * A test (test_qualcomm_hexagon_f_a4_2_native_kernels.py) asserts this file
 * still matches the renderer, exactly as the ABI/pack-format headers are pinned.
 *
 * F-A4.2: the four native resident MLP kernels behind modes 515/516/517/519.
 * helion_resident_kernels.c routes those modes here. Mode 517 forwards to the
 * frozen helion_resident_q8_projection core (defined in the FROZEN
 * helion_resident_q8_native.c) so it is bit-exact to the 513 numeric core while
 * carrying its own symbol/call-graph node. -ffp-contract=off at build.
 */
#include <math.h>

#include "helion_hexagon_abi.h"
#include "helion_pack_format.h"

/* ---- mode 515: GELU-new (tanh approx) fp32 elementwise --------------------
 * in0 = x fp32 [M,N] (in0_elements = M*N), out0 = y fp32 [M,N].
 * y = 0.5*x*(1 + tanh(sqrt(2/pi)*(x + 0.044715*x^3))). Computed in fp64 then
 * cast to fp32, matching the frozen oracle and the joint abs/rel/ULP predicate
 * (max_abs<=2e-3 AND max_rel<=2e-3 AND max_ulp<=4 vs fp64 golden). */
int helion_resident_gelu_new_f32(
        int M, int N,
        const unsigned char *in0, int in0_elements,
        unsigned char *out0, int out0_elements) {
    if (M <= 0 || N <= 0) return HEX_KSTAT_BAD_M;
    if (in0_elements != M * N) return HEX_KSTAT_ACT_LEN;
    if (out0_elements != M * N) return HEX_KSTAT_OUT_LEN;
    if (!in0 || !out0) return HEX_ERR_NULL_USED_BUF;
    const double s = 0.7978845608028654;  /* sqrt(2/pi) */
    const double c = 0.044715;
    const float *x = (const float *)(const void *)in0;
    float *y = (float *)(void *)out0;
    for (int i = 0; i < M * N; ++i) {
        double v = (double)x[i];
        double inner = s * (v + c * v * v * v);
        y[i] = (float)(0.5 * v * (1.0 + tanh(inner)));
    }
    return HEX_OK;
}

/* ---- mode 516: requant fp32 -> u8 envelope --------------------------------
 * in0 = x fp32 [M,N] (in0_elements = M*N). out0 is the FULL resident envelope,
 * out0_elements = M*N + M*8 BYTES: u8[M,N] then azp int32[M] then ascale
 * fp32[M]. Per-token(1,N) asymmetric: scale = (max-min)/255, zp_s8 =
 * round(-128 - min/scale), q_s8 = clamp(round(x/scale)+zp_s8, -128, 127),
 * q_u8 = q_s8 + 128. The envelope stores the U8-DOMAIN zp (zp_s8 + 128) so mode
 * 517 consumes it with no host-side conversion. rintf under the default
 * rounding mode reproduces numpy round-half-to-even. */
int helion_resident_requant_u8(
        int M, int N,
        const unsigned char *in0, int in0_elements,
        unsigned char *out0, int out0_elements) {
    if (M <= 0 || N <= 0) return HEX_KSTAT_BAD_M;
    if (in0_elements != M * N) return HEX_KSTAT_ACT_LEN;
    if (out0_elements != M * N + M * 8) return HEX_KSTAT_OUT_LEN;
    if (!in0 || !out0) return HEX_ERR_NULL_USED_BUF;
    const float *x = (const float *)(const void *)in0;
    unsigned char *q = out0;
    int *azp = (int *)(void *)(out0 + M * N);
    float *ascale = (float *)(void *)(out0 + M * N + M * 4);
    for (int m = 0; m < M; ++m) {
        const float *row = x + m * N;
        float mn = row[0], mx = row[0];
        for (int n = 1; n < N; ++n) {
            if (row[n] < mn) mn = row[n];
            if (row[n] > mx) mx = row[n];
        }
        float scale = (mx - mn) / 255.0f;
        int zp_s8 = (int)rintf(-128.0f - mn / scale);
        azp[m] = zp_s8 + 128;   /* u8-domain zp */
        ascale[m] = scale;
        for (int n = 0; n < N; ++n) {
            float t = rintf(row[n] / scale) + (float)zp_s8;
            if (t < -128.0f) t = -128.0f;
            if (t > 127.0f) t = 127.0f;
            q[m * N + n] = (unsigned char)((int)t + 128);
        }
    }
    return HEX_OK;
}

/* ---- mode 517: c_proj resident Q8 projection (own identity) ----------------
 * Forwards to the frozen helion_resident_q8_projection core (defined in the
 * FROZEN helion_resident_q8_native.c), so 517 is bit-exact to the 513 numeric
 * core at K=3072/N=768 while carrying this distinct symbol/call-graph node.
 * Operand contract is identical to 513: in0 = activation u8 [M,K], in1 = full
 * HPK1 Q8 blob, in2 = qparam record (azp int32[M] u8-domain + ascale fp32[M]),
 * out0 = pre-bias fp32 [M,N]. */
int helion_resident_q8_projection(
        int M, int N, int K,
        const unsigned char *in0, int in0_elements,
        const unsigned char *in1, int in1_elements,
        const unsigned char *in2, int in2_elements,
        unsigned char *out0, int out0_elements);

int helion_resident_cproj_q8_projection(
        int M, int N, int K,
        const unsigned char *in0, int in0_elements,
        const unsigned char *in1, int in1_elements,
        const unsigned char *in2, int in2_elements,
        unsigned char *out0, int out0_elements) {
    return helion_resident_q8_projection(
        M, N, K, in0, in0_elements, in1, in1_elements,
        in2, in2_elements, out0, out0_elements);
}

/* ---- mode 519: residual add fp32 tensor-tensor ----------------------------
 * in0 = x fp32 [M,N], in1 = proj fp32 [M,N], out0 = fp32 [M,N].
 * out[m,n] = x[m,n] + proj[m,n], op-by-op fp32. */
int helion_resident_residual_add_f32(
        int M, int N,
        const unsigned char *in0, int in0_elements,
        const unsigned char *in1, int in1_elements,
        unsigned char *out0, int out0_elements) {
    if (M <= 0 || N <= 0) return HEX_KSTAT_BAD_M;
    if (in0_elements != M * N) return HEX_KSTAT_ACT_LEN;
    if (in1_elements != M * N) return HEX_KSTAT_ACT_LEN;
    if (out0_elements != M * N) return HEX_KSTAT_OUT_LEN;
    if (!in0 || !in1 || !out0) return HEX_ERR_NULL_USED_BUF;
    const float *x = (const float *)(const void *)in0;
    const float *proj = (const float *)(const void *)in1;
    float *out = (float *)(void *)out0;
    for (int i = 0; i < M * N; ++i) out[i] = x[i] + proj[i];
    return HEX_OK;
}
"""
