/* GENERATED from helion/_compiler/qualcomm/device/resident_attention_native.py
 *   -- DO NOT EDIT. Regenerate:
 *   python -c "from helion._compiler.qualcomm.device import \
 *     resident_attention_native as r; \
 *     print(r.render_resident_attention_native_c(), end='')" \
 *     > helion_resident_attention_native.c
 * A test (test_qualcomm_hexagon_f_a5_2_attention_native.py) asserts this file
 * still matches the renderer, exactly as the ABI/pack-format headers are pinned.
 *
 * F-A5.2: the seven native resident attention/KV kernels behind modes
 * 520/521/522/523/524/525/526. helion_resident_kernels.c routes those modes
 * here. 520/525 forward to the frozen helion_resident_q8_projection core and
 * 526 to the frozen helion_resident_requant_u8 core (both in the FROZEN Q8/MLP
 * sources) so they are bit-exact to those numeric cores while carrying their own
 * symbol/call-graph nodes. -ffp-contract=off at build.
 *
 * attention_cache_range_ledger() -- the SINGLE source of these spans:
 *
 *   mode operand      role                dir    offset    span  pre/post
 *    520 act_u8       cattn_activation   read        0     768  invalidate/none
 *    520 blob         cattn_weight_blob  read        0       0  invalidate/none
 *    520 qparam       cattn_qparam       read        0       8  invalidate/none
 *    520 pre_bias     cattn_projection_out write       0       0  none/flush
 *    521 k_new        k_slab             write   18432    3072  none/flush
 *    521 v_new        v_slab             write   18432    3072  none/flush
 *    522 q_heads      query              read        0     768  invalidate/none
 *    522 k_read       k_slab             read        0   21504  invalidate/none
 *    522 scores       scores             write       0       0  none/flush
 *    523 scores       scores             read        0       0  invalidate/none
 *    523 probs        probs              write       0       0  none/flush
 *    524 probs        probs              read        0       0  invalidate/none
 *    524 v_read       v_slab             read        0   21504  invalidate/none
 *    524 ctx          context            write       0       0  none/flush
 *    525 ctx_act_u8   cproj_activation   read        0       0  invalidate/none
 *    525 blob         cproj_weight_blob  read        0       0  invalidate/none
 *    525 qparam       cproj_qparam       read        0       8  invalidate/none
 *    525 pre_bias     cproj_projection_out write       0       0  none/flush
 *    526 ctx          context            read        0       0  invalidate/none
 *    526 envelope     cproj_activation   write       0       0  none/flush
 *
 * The KV cache geometry #defines below are the ledger-derived frozen spans; the
 * 521 append kernel writes ONE row (HELION_KV_ROW_BYTES) at
 * HELION_KV_APPEND_OFFSET into EACH of the two independent K/V slabs, and 522/524
 * read only the logical prefix (HELION_KV_READ_BYTES). _Static_assert binds the
 * element-count contract to these byte spans so the kernels and the ledger can
 * never silently diverge.
 */
#include <math.h>

#include "helion_hexagon_abi.h"
#include "helion_pack_format.h"

/* ---- ledger-derived frozen KV geometry (F-B6.1 72a8edb7) ------------------
 * DERIVED by resident_attention_native.attention_cache_range_ledger(); the
 * numbers are emitted from the ledger, never hand-typed here. */
#define HELION_KV_ROW_BYTES       3072  /* HEADS*HEAD_DIM*4 */
#define HELION_KV_APPEND_OFFSET   18432  /* APPEND_POS*row */
#define HELION_KV_READ_BYTES      21504  /* logical_len*row */
#define HELION_KV_SLAB_BYTES      49152  /* capacity*row */
#define HELION_KV_CAPACITY        16
#define HELION_KV_LOGICAL_LEN     7
#define HELION_KV_ROW_ELEMS       (HELION_KV_ROW_BYTES / 4)
_Static_assert(HELION_KV_READ_BYTES == HELION_KV_LOGICAL_LEN * HELION_KV_ROW_BYTES,
               "KV read span must be logical_len rows");
_Static_assert(HELION_KV_APPEND_OFFSET < HELION_KV_SLAB_BYTES,
               "KV append row must land inside the fixed slab");

/* Frozen Q8 projection + requant cores (defined in the FROZEN Q8/MLP sources).
 * 520/525 forward to the projection core; 526 to the requant core -- each keeps
 * its OWN symbol/call-graph node below while reusing the proven numerics. */
int helion_resident_q8_projection(
        int M, int N, int K,
        const unsigned char *in0, int in0_elements,
        const unsigned char *in1, int in1_elements,
        const unsigned char *in2, int in2_elements,
        unsigned char *out0, int out0_elements);
int helion_resident_requant_u8(
        int M, int N,
        const unsigned char *in0, int in0_elements,
        unsigned char *out0, int out0_elements);

/* ---- mode 520: c_attn resident Q8 projection (own identity) ----------------
 * Forwards to the frozen Q8 core (K=768 / N=2304 / D=3). Operand contract is
 * identical to 513: in0 = activation u8 [M,K], in1 = full HPK1 Q8 blob, in2 =
 * qparam (azp int32[M] u8-domain + ascale fp32[M]), out0 = pre-bias fp32 [M,N].
 * Bit-exact to the 513 numeric core while carrying this distinct symbol. */
int helion_resident_c_attn_q8_projection(
        int M, int N, int K,
        const unsigned char *in0, int in0_elements,
        const unsigned char *in1, int in1_elements,
        const unsigned char *in2, int in2_elements,
        unsigned char *out0, int out0_elements) {
    return helion_resident_q8_projection(
        M, N, K, in0, in0_elements, in1, in1_elements,
        in2, in2_elements, out0, out0_elements);
}

/* ---- mode 525: attn c_proj resident Q8 projection (own identity) -----------
 * Forwards to the frozen Q8 core (K=768 / N=768 / D=3); own symbol, distinct
 * from 513/517/520. */
int helion_resident_attn_cproj_q8_projection(
        int M, int N, int K,
        const unsigned char *in0, int in0_elements,
        const unsigned char *in1, int in1_elements,
        const unsigned char *in2, int in2_elements,
        unsigned char *out0, int out0_elements) {
    return helion_resident_q8_projection(
        M, N, K, in0, in0_elements, in1, in1_elements,
        in2, in2_elements, out0, out0_elements);
}

/* ---- mode 526: ctx requant fp32 -> u8 envelope (own identity) --------------
 * Forwards to the frozen 516 requant core: in0 = ctx fp32 [M,N], out0 = the
 * full resident envelope (M*N + M*8 bytes: u8[M,N], azp int32[M] u8-domain,
 * ascale fp32[M]) so 525 consumes the qparam with no host-side conversion. */
int helion_resident_ctx_requant_u8(
        int M, int N,
        const unsigned char *in0, int in0_elements,
        unsigned char *out0, int out0_elements) {
    return helion_resident_requant_u8(M, N, in0, in0_elements, out0,
                                      out0_elements);
}

/* ---- mode 521: KV append + read (fixed-capacity fp32 slab) -----------------
 * in0 = the FULL fixed slab [C,H,d] (in0_elements = K*N = capacity*row_elems),
 * in1 = the decode row [H,d] (in1_elements = N = row_elems), out0 = the updated
 * slab [C,H,d]. M = append_pos, N = row_elems, K = capacity. The kernel copies
 * the fixed slab and overwrites ONLY the append row in place at element offset
 * M*N (byte offset M*N*4 == HELION_KV_APPEND_OFFSET at the frozen shape) -- a
 * single-row overwrite, NOT a growing buffer. K and V are two INDEPENDENT
 * storages, so this kernel is invoked once per slab and flushes only that
 * append row (see the ledger). append_pos >= capacity is out of bounds. */
int helion_resident_kv_append_read(
        int M, int N, int K,
        const unsigned char *in0, int in0_elements,
        const unsigned char *in1, int in1_elements,
        unsigned char *out0, int out0_elements) {
    if (N <= 0 || K <= 0) return HEX_KSTAT_BAD_M;
    if (M < 0 || M >= K) return HEX_ERR_RES_OOB;   /* append_pos < capacity */
    if (in0_elements != K * N) return HEX_KSTAT_ACT_LEN;
    if (in1_elements != N) return HEX_KSTAT_ACT_LEN;
    if (out0_elements != K * N) return HEX_KSTAT_OUT_LEN;
    if (!in0 || !in1 || !out0) return HEX_ERR_NULL_USED_BUF;
    const float *slab = (const float *)(const void *)in0;
    const float *row = (const float *)(const void *)in1;
    float *out = (float *)(void *)out0;
    for (int i = 0; i < K * N; ++i) out[i] = slab[i];
    for (int j = 0; j < N; ++j) out[M * N + j] = row[j];  /* append row in place */
    return HEX_OK;
}

/* ---- mode 522: per-head QK^T * scale --------------------------------------
 * in0 = q [H,d] (M*K), in1 = k_read [T+1,H,d] (N*M*K), out0 = scores [H,1,T+1]
 * (M*N). M = H, N = T+1 (logical key count), K = head_dim, scale rides in eps.
 * The caller passes only the logical 7-row K prefix (HELION_KV_READ_BYTES);
 * accumulate in double, cast fp32 at the ABI boundary (frozen F-B6 envelope). */
int helion_resident_qk_scaled(
        int M, int N, int K, float scale,
        const unsigned char *in0, int in0_elements,
        const unsigned char *in1, int in1_elements,
        unsigned char *out0, int out0_elements) {
    if (M <= 0 || N <= 0 || K <= 0) return HEX_KSTAT_BAD_M;
    if (in0_elements != M * K) return HEX_KSTAT_ACT_LEN;
    if (in1_elements != N * M * K) return HEX_KSTAT_ACT_LEN;
    if (out0_elements != M * N) return HEX_KSTAT_OUT_LEN;
    if (!in0 || !in1 || !out0) return HEX_ERR_NULL_USED_BUF;
    const float *q = (const float *)(const void *)in0;
    const float *k = (const float *)(const void *)in1;
    float *scores = (float *)(void *)out0;
    for (int hi = 0; hi < M; ++hi) {
        const float *qh = q + hi * K;
        for (int t = 0; t < N; ++t) {
            const float *kh = k + (t * M + hi) * K;
            double acc = 0.0;
            for (int j = 0; j < K; ++j) acc += (double)qh[j] * (double)kh[j];
            scores[hi * N + t] = (float)(acc * (double)scale);
        }
    }
    return HEX_OK;
}

/* ---- mode 523: causal fp32 softmax over the key axis ----------------------
 * in0 = scores [H,1,T+1] (M*N), out0 = probs [H,1,T+1] (M*N). M = H, N = T+1.
 * Per head: max-subtract -> exp -> sum-normalise in double, cast fp32. The
 * causal mask is a no-op for the M=1 decode token (attends to all logical keys).
 * exp is evaluated twice rather than buffered -- bit-identical in double, no VLA. */
int helion_resident_softmax_causal_f32(
        int M, int N,
        const unsigned char *in0, int in0_elements,
        unsigned char *out0, int out0_elements) {
    if (M <= 0 || N <= 0) return HEX_KSTAT_BAD_M;
    if (in0_elements != M * N) return HEX_KSTAT_ACT_LEN;
    if (out0_elements != M * N) return HEX_KSTAT_OUT_LEN;
    if (!in0 || !out0) return HEX_ERR_NULL_USED_BUF;
    const float *scores = (const float *)(const void *)in0;
    float *probs = (float *)(void *)out0;
    for (int hi = 0; hi < M; ++hi) {
        const float *s = scores + hi * N;
        float *p = probs + hi * N;
        double mx = (double)s[0];
        for (int t = 1; t < N; ++t)
            if ((double)s[t] > mx) mx = (double)s[t];
        double sum = 0.0;
        for (int t = 0; t < N; ++t) sum += exp((double)s[t] - mx);
        for (int t = 0; t < N; ++t)
            p[t] = (float)(exp((double)s[t] - mx) / sum);
    }
    return HEX_OK;
}

/* ---- mode 524: per-head probs @ V -> context row --------------------------
 * in0 = probs [H,1,T+1] (M*N), in1 = v_read [T+1,H,d] (N*M*K), out0 = ctx
 * [1,H*d] (M*K). M = H, N = T+1, K = head_dim. The caller passes only the
 * logical 7-row V prefix (HELION_KV_READ_BYTES); heads merge in order into the
 * context row. Accumulate in double, cast fp32 at the ABI boundary. */
int helion_resident_v_aggregate(
        int M, int N, int K,
        const unsigned char *in0, int in0_elements,
        const unsigned char *in1, int in1_elements,
        unsigned char *out0, int out0_elements) {
    if (M <= 0 || N <= 0 || K <= 0) return HEX_KSTAT_BAD_M;
    if (in0_elements != M * N) return HEX_KSTAT_ACT_LEN;
    if (in1_elements != N * M * K) return HEX_KSTAT_ACT_LEN;
    if (out0_elements != M * K) return HEX_KSTAT_OUT_LEN;
    if (!in0 || !in1 || !out0) return HEX_ERR_NULL_USED_BUF;
    const float *probs = (const float *)(const void *)in0;
    const float *v = (const float *)(const void *)in1;
    float *ctx = (float *)(void *)out0;
    for (int hi = 0; hi < M; ++hi) {
        const float *pr = probs + hi * N;
        for (int j = 0; j < K; ++j) {
            double acc = 0.0;
            for (int t = 0; t < N; ++t)
                acc += (double)pr[t] * (double)v[(t * M + hi) * K + j];
            ctx[hi * K + j] = (float)acc;
        }
    }
    return HEX_OK;
}
