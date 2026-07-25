/* GENERATED from helion/_compiler/qualcomm/device/resident_layernorm_native.py
 *   -- DO NOT EDIT. Regenerate:
 *   python -c "from helion._compiler.qualcomm.device import \
 *     resident_layernorm_native as r; \
 *     print(r.render_resident_layernorm_native_c(), end='')" \
 *     > helion_resident_layernorm_native.c
 * A test (test_qualcomm_hexagon_f_a6_2_layernorm_native.py) asserts this file
 * still matches the renderer, exactly as the ABI/pack-format headers are pinned.
 *
 * F-A6.2: the two native resident LayerNorm glue kernels behind modes 528/527.
 * helion_resident_kernels.c routes those modes here. 527 forwards to the frozen
 * helion_resident_requant_u8 core (defined in the FROZEN
 * helion_resident_mlp_native.c) so it is byte-exact to the 516 numeric core
 * while carrying its own symbol/call-graph node. 528 is ONE shape-generic
 * strict-fp32 LayerNorm reused for ln_1 and ln_2 with gamma/beta as ordinary
 * operands. Bound to B's F-B7.3 native freeze. -ffp-contract=off at build.
 *
 * layernorm_cache_range_ledger() -- the SINGLE source of these spans:
 *
 *   mode operand   role         dir    offset    span  pre/post
 *    528 x         x            read        0    3072  invalidate/none
 *    528 gamma     gamma        read        0    3072  invalidate/none
 *    528 beta      beta         read        0    3072  invalidate/none
 *    528 y         ln_out       write       0    3072  none/flush
 *    527 ln_out    ln_out       read        0    3072  invalidate/none
 *    527 envelope  ln_envelope  write       0     776  none/flush
 *
 * The row/envelope byte spans below are the ledger-derived frozen numbers; 528
 * reads x/gamma/beta and writes the normalized row (HELION_LN_ROW_BYTES), 527
 * reads that row and writes the u8 envelope (HELION_LN_ENVELOPE_BYTES).
 * _Static_assert binds the envelope layout (u8[N] + azp int32 + ascale fp32) to
 * these byte spans so the kernels and the ledger can never silently diverge.
 */
#include <math.h>

#include "helion_hexagon_abi.h"
#include "helion_pack_format.h"

/* ---- ledger-derived frozen LayerNorm geometry (F-B7 470fc8c9) -------------
 * DERIVED by resident_layernorm_native.layernorm_cache_range_ledger(); the
 * numbers are emitted from the ledger, never hand-typed here. */
#define HELION_LN_ROW_BYTES        3072  /* HIDDEN*4 */
#define HELION_LN_ENVELOPE_BYTES   776  /* HIDDEN + azp i32 + ascale f32 */
#define HELION_LN_ROW_ELEMS        (HELION_LN_ROW_BYTES / 4)
_Static_assert(HELION_LN_ENVELOPE_BYTES == HELION_LN_ROW_ELEMS + 8,
               "LN envelope = u8[N] + azp int32 + ascale fp32");

/* Frozen 516 requant core (defined in the FROZEN helion_resident_mlp_native.c).
 * 527 forwards to it, keeping its OWN symbol/call-graph node below while reusing
 * the proven numerics -- NO second copy of the requant arithmetic. */
int helion_resident_requant_u8(
        int M, int N,
        const unsigned char *in0, int in0_elements,
        unsigned char *out0, int out0_elements);

/* ---- mode 528: shape-generic strict-fp32 LayerNorm ------------------------
 * in0 = x fp32 [M,N] (in0_elements = M*N), in1 = gamma fp32 [N], in2 = beta
 * fp32 [N], out0 = y fp32 [M,N]. eps rides the dispatcher signature (1e-5).
 * Per row: fp32 mean; BIASED variance (÷N); inv = 1/sqrtf(var+eps);
 * y = (x-mean)*inv*gamma + beta. Every intermediate stays fp32 -- no fp64
 * upcast (F-B7 froze the fp32 compute order; the F-A5 softmax fp64 discipline
 * does NOT extrapolate to LayerNorm). ONE kernel serves ln_1 and ln_2: gamma
 * and beta are ordinary operands, no ln_1/ln_2 constant is bound. */
int helion_resident_layernorm_f32(
        int M, int N, float eps,
        const unsigned char *in0, int in0_elements,
        const unsigned char *in1, int in1_elements,
        const unsigned char *in2, int in2_elements,
        unsigned char *out0, int out0_elements) {
    if (M <= 0 || N <= 0) return HEX_KSTAT_BAD_M;
    if (in0_elements != M * N) return HEX_KSTAT_ACT_LEN;
    if (in1_elements != N) return HEX_KSTAT_ACT_LEN;
    if (in2_elements != N) return HEX_KSTAT_ACT_LEN;
    if (out0_elements != M * N) return HEX_KSTAT_OUT_LEN;
    if (!in0 || !in1 || !in2 || !out0) return HEX_ERR_NULL_USED_BUF;
    const float *x = (const float *)(const void *)in0;
    const float *gamma = (const float *)(const void *)in1;
    const float *beta = (const float *)(const void *)in2;
    float *y = (float *)(void *)out0;
    const float inv_n = 1.0f / (float)N;
    for (int m = 0; m < M; ++m) {
        const float *row = x + m * N;
        float *orow = y + m * N;
        float sum = 0.0f;
        for (int n = 0; n < N; ++n) sum += row[n];
        float mean = sum * inv_n;
        float vsum = 0.0f;
        for (int n = 0; n < N; ++n) {
            float d = row[n] - mean;
            vsum += d * d;
        }
        float var = vsum * inv_n;          /* biased (÷N) */
        float inv = 1.0f / sqrtf(var + eps);
        for (int n = 0; n < N; ++n)
            orow[n] = (row[n] - mean) * inv * gamma[n] + beta[n];
    }
    return HEX_OK;
}

/* ---- mode 527: LN out -> u8 envelope (own identity) -----------------------
 * Forwards to the frozen 516 requant core: in0 = LN out fp32 [M,N], out0 = the
 * full resident envelope (M*N + M*8 bytes: u8[M,N], azp int32[M] u8-domain,
 * ascale fp32[M]) so the consumer reads the qparam with no host-side
 * conversion. Byte-identical to what 516/526 produce on the same input while
 * carrying this distinct symbol/call-graph node. */
int helion_resident_ln_requant_u8(
        int M, int N,
        const unsigned char *in0, int in0_elements,
        unsigned char *out0, int out0_elements) {
    return helion_resident_requant_u8(M, N, in0, in0_elements, out0,
                                      out0_elements);
}
