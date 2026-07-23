/* GENERATED from helion/_compiler/qualcomm/device/resident_q8_native.py
 *   -- DO NOT EDIT. Regenerate:
 *   python -c "from helion._compiler.qualcomm.device import resident_q8_native \
 *     as r; print(r.render_resident_q8_native_c(), end='')" \
 *     > helion_resident_q8_native.c
 * A test (test_qualcomm_hexagon_f_a3_4_native_kernels.py) asserts this file
 * still matches the renderer, exactly as the ABI/pack-format headers are pinned.
 *
 * F-A3.4b: the real native resident Q8 projection (mode 513) and fp32 bias-add
 * (mode 514). helion_resident_kernels.c routes those modes here. The blob
 * validator is pack_format.BLOB_CHECK_C, RENAMED to helion_resident_hpk_check so
 * it does not collide with the legacy JIT hpk_check; the projection core is the
 * frozen q8_fused_projection_emit core verbatim (D ascending, int64 partial + zp
 * correction, separate fp32 mul/add, ascale once). -ffp-contract=off at build.
 */
#include "helion_hexagon_abi.h"
#include "helion_pack_format.h"

#define HEX_KSTAT_ZP_ASCALE_LEN 249

/* ---- renamed resident blob validator (single-sourced, see renderer) ------ */
int helion_resident_hpk_check(const unsigned char* b, int blen, int K, int N,
              unsigned int expect_layout, hpk_map* mp) {
    /* int4 packs two logical elements per byte; every other expectation is
     * identical, so the modes share ONE validator rather than a copy each. */
    const int is_q4 = (expect_layout == HPK_LAYOUT_HELION_Q4X4X2_KBLOCK_V1);
    const unsigned int want_dtype = is_q4 ? HPK_DT_INT4 : HPK_DT_INT8;
    if (blen < HPK_HEADER_BYTES) return HEX_KSTAT_BLOB_TRUNCATED;
    const unsigned int* h = (const unsigned int*)(const void*)b;
    /* identity first: a foreign blob must be reported as foreign, not as bad
     * offsets. */
    if (h[HPK_W_MAGIC] != HPK_MAGIC) return HEX_KSTAT_BLOB_BAD_MAGIC;
    if (h[HPK_W_ENDIAN_PROBE] != HPK_ENDIAN_PROBE) return HEX_KSTAT_BLOB_BAD_MAGIC;
    if (!(h[HPK_W_FLAGS] & HPK_FLAG_LE)) return HEX_KSTAT_BLOB_BAD_MAGIC;
    if (h[HPK_W_FORMAT_VERSION] != HPK_FORMAT_VERSION) return HEX_KSTAT_BLOB_BAD_VERSION;
    {
        unsigned int lid = h[HPK_W_LAYOUT_ID];
        if (lid != expect_layout) {
            /* A layout this build KNOWS but this mode does not want is reported
             * differently from junk: handing a Q8 blob to the Q4 mode is a
             * caller mistake, not a corrupt file. */
            if (lid == HPK_LAYOUT_HELION_Q8X4X2_KBLOCK_V1 ||
                lid == HPK_LAYOUT_HELION_Q4X4X2_KBLOCK_V1 ||
                lid == HPK_LAYOUT_PROTO_Q8X4X2_NBLOCK_V1)
                return HEX_KSTAT_BLOB_LAYOUT_UNSUPPORTED;
            return HEX_KSTAT_BLOB_LAYOUT_UNKNOWN;
        }
    }
    if (h[HPK_W_DTYPE_ID] != want_dtype) return HEX_KSTAT_BLOB_BAD_DTYPE;
    /* agreement with the call */
    if ((int)h[HPK_W_K] != K || (int)h[HPK_W_N] != N) return HEX_KSTAT_BLOB_SHAPE_MISMATCH;
    if (K <= 0 || N <= 0) return HEX_KSTAT_BLOB_SHAPE_MISMATCH;
    if ((K % HPK_K_BLOCK) != 0 || (N % HPK_N_TILE) != 0) return HEX_KSTAT_BLOB_SHAPE_MISMATCH;
    if (h[HPK_W_K_BLOCK] != HPK_K_BLOCK || h[HPK_W_N_TILE] != HPK_N_TILE ||
        h[HPK_W_LANES] != HPK_LANES || h[HPK_W_KJ] != HPK_KJ ||
        h[HPK_W_NBLK_TILE] != HPK_NBLK_TILE ||
        h[HPK_W_HEADER_BYTES] != HPK_HEADER_BYTES) return HEX_KSTAT_BLOB_BAD_GEOMETRY;
    if (h[HPK_W_ALIGN] != HPK_SECTION_ALIGN) return HEX_KSTAT_BLOB_BAD_ALIGN;
    /* section map */
    {
        int D = K / HPK_K_BLOCK;
        int elems = D * N;
        unsigned int po = h[HPK_W_PACKED_OFF], pb = h[HPK_W_PACKED_BYTES];
        unsigned int so = h[HPK_W_SCALE_OFF], sb = h[HPK_W_SCALE_BYTES];
        unsigned int uo = h[HPK_W_SUMW_OFF], ub = h[HPK_W_SUMW_BYTES];
        unsigned int tb = h[HPK_W_TOTAL_BYTES];
        if ((int)h[HPK_W_SCALE_ELEMS] != elems || (int)h[HPK_W_SUMW_ELEMS] != elems)
            return HEX_KSTAT_BLOB_BAD_ELEMS;
        if (h[HPK_W_SCALE_DTYPE_ID] != HPK_DT_FP32 ||
            h[HPK_W_SUMW_DTYPE_ID] != HPK_DT_INT32) return HEX_KSTAT_BLOB_BAD_DTYPE;
        unsigned int want_pb = is_q4 ? ((unsigned int)K * (unsigned int)N) / 2u
                                     : ((unsigned int)K * (unsigned int)N);
        if (pb != want_pb ||
            sb != (unsigned int)elems * 4u ||
            ub != (unsigned int)elems * 4u) return HEX_KSTAT_BLOB_BAD_SECTION;
        if ((po % HPK_SECTION_ALIGN) || (so % HPK_SECTION_ALIGN) ||
            (uo % HPK_SECTION_ALIGN)) return HEX_KSTAT_BLOB_BAD_ALIGN;
        if (po < HPK_HEADER_BYTES || so < HPK_HEADER_BYTES || uo < HPK_HEADER_BYTES)
            return HEX_KSTAT_BLOB_BAD_SECTION;
        if (po + pb > tb || so + sb > tb || uo + ub > tb) return HEX_KSTAT_BLOB_BAD_SECTION;
        /* pairwise disjoint (three sections: check the three pairs directly) */
        if (!(po + pb <= so || so + sb <= po)) return HEX_KSTAT_BLOB_BAD_SECTION;
        if (!(po + pb <= uo || uo + ub <= po)) return HEX_KSTAT_BLOB_BAD_SECTION;
        if (!(so + sb <= uo || uo + ub <= so)) return HEX_KSTAT_BLOB_BAD_SECTION;
        {   /* CANONICAL offsets, not merely self-consistent ones -- see the
             * matching rule in pack_format.validate_blob. */
            unsigned int cpo = HPK_HEADER_BYTES;
            unsigned int cso = (cpo + pb + HPK_SECTION_ALIGN - 1u) /
                               HPK_SECTION_ALIGN * HPK_SECTION_ALIGN;
            unsigned int cuo = (cso + sb + HPK_SECTION_ALIGN - 1u) /
                               HPK_SECTION_ALIGN * HPK_SECTION_ALIGN;
            if (po != cpo || so != cso || uo != cuo) return HEX_KSTAT_BLOB_BAD_SECTION;
            if (tb != cuo + ub) return HEX_KSTAT_BLOB_BAD_TOTAL;
        }
        if ((int)tb != (int)(uo + ub) && (int)tb != (int)(so + sb) &&
            (int)tb != (int)(po + pb)) return HEX_KSTAT_BLOB_BAD_TOTAL;
        if (blen < (int)tb) return HEX_KSTAT_BLOB_TRUNCATED;
        {   /* Reserved words are reserved: a future field may claim one, and a
             * blob already carrying data there would be silently reinterpreted
             * at that point rather than rejected now. */
            int w;
            for (w = HPK_RESERVED_FROM; w < HPK_HEADER_WORDS; ++w)
                if (h[w] != 0u) return HEX_KSTAT_BLOB_RESERVED_NONZERO;
        }
        {   /* Alignment gaps must be zero. At every accepted shape the gaps are
             * EMPTY (K*N and (K/256)*N*4 are both multiples of 128), so these
             * loops normally run zero times -- they guard a geometry change.
             * Non-zero gap bytes are unaccounted data inside a length-checked
             * blob, so they are refused rather than ignored. */
            unsigned int g;
            for (g = HPK_HEADER_BYTES; g < po; ++g)
                if (b[g]) return HEX_KSTAT_BLOB_PAD_NONZERO;
            for (g = po + pb; g < so; ++g)
                if (b[g]) return HEX_KSTAT_BLOB_PAD_NONZERO;
            for (g = so + sb; g < uo; ++g)
                if (b[g]) return HEX_KSTAT_BLOB_PAD_NONZERO;
        }
        mp->packed_off = (int)po; mp->scale_off = (int)so;
        mp->sumw_off = (int)uo;   mp->d = D;
    }
    return HEX_OK;
}

/* ---- frozen Q8 fused projection numeric core (single-sourced) ------------ */
int helion_resident_q8_core(
    const unsigned char* act, const signed char* wp, const int* sumw,
    const int* zp, const float* wscale, const float* ascale,
    float* out, int M, int K, int N) {
    const int D = K / 256;
    for (int m = 0; m < M; ++m) {
        const long long z = (long long)zp[m];
        for (int n = 0; n < N; ++n) {
            float acc = 0.0f;                           /* +0.0f, positive zero */
            for (int d = 0; d < D; ++d) {               /* D strictly ascending */
                /* ---- integer dot + zp correction (D-A1 corrected partial) ---- */
                const int nt = n / 64, nb = (n % 64) / 32, lane = n % 32;
                long long partial_i64 = 0;
                for (int kk = 0; kk < 256; ++kk) {
                    const int kc = kk / 4, j = kk % 4;
                    const long v = (long)(((nt * D + d) * 2 + nb) * 64 + kc);
                    const long flat = (v * 32 + lane) * 4 + j;
                    partial_i64 += (long long)act[m * K + d * 256 + kk]
                                 * (long long)wp[flat];
                }
                partial_i64 -= z * (long long)sumw[d * N + n];
                /* range-check before narrowing to int32 (same gate as D-A1) */
                if (partial_i64 > 2147483647LL || partial_i64 < -2147483648LL)
                    return HEX_KSTAT_PARTIAL_RANGE;
                /* ---- fp32 epilogue (Gap-B scalar order) ---- */
                float partial_f32 = (float)((int)partial_i64);
                float term = partial_f32 * wscale[d * N + n];  /* separate mul */
                acc = acc + term;                              /* separate add */
            }
            out[m * N + n] = acc * ascale[m];           /* ascale applied once */
        }
    }
    return HEX_OK;
}

/* ---- mode 513: resident Q8 fused projection ------------------------------
 * in0 = activation uint8 [M,K] (in0_elements = M*K)
 * in1 = full HPK1 Q8 blob (in1_elements = blob bytes)
 * in2 = qparam record: azp int32[M] then ascale fp32[M] (in2_elements = M*8)
 * out0 = pre-bias fp32 [M,N] (out0_elements = M*N)
 * The blob is validated by helion_resident_hpk_check; body/scale/sumw are read
 * at the validated mp offsets. Operand slicing is the legacy Q8 adapter's,
 * verbatim. */
int helion_resident_q8_projection(
        int M, int N, int K,
        const unsigned char *in0, int in0_elements,
        const unsigned char *in1, int in1_elements,
        const unsigned char *in2, int in2_elements,
        unsigned char *out0, int out0_elements) {
    if (M <= 0) return HEX_KSTAT_BAD_M;
    hpk_map mp;
    int rc = helion_resident_hpk_check(
        in1, in1_elements, K, N, HPK_LAYOUT_HELION_Q8X4X2_KBLOCK_V1, &mp);
    if (rc != HEX_OK) return rc;
    if (in0_elements != M * K) return HEX_KSTAT_ACT_LEN;
    if (in2_elements != M * 8) return HEX_KSTAT_ZP_ASCALE_LEN;
    if (out0_elements != M * N) return HEX_KSTAT_OUT_LEN;
    if (!in0 || !in1 || !in2 || !out0) return HEX_ERR_NULL_USED_BUF;
    /* slice in2: first M int32s = azp (u8-domain zp), next M float32s = ascale */
    const int *zp = (const int *)(const void *)in2;
    const float *ascale = (const float *)(const void *)(in2 + M * 4);
    return helion_resident_q8_core(
        in0,
        (const signed char *)(in1 + mp.packed_off),
        (const int *)(const void *)(in1 + mp.sumw_off),
        zp,
        (const float *)(const void *)(in1 + mp.scale_off),
        ascale,
        (float *)(void *)out0,
        M, K, N);
}

/* ---- mode 514: resident fp32 per-column bias-add -------------------------
 * in0 = pre-bias fp32 [M,N] (K1's resident output), in1 = bias fp32 [N],
 * out0 = final fp32 [M,N]. final[m,n] = pre[m,n] + bias[n], op-by-op fp32. */
int helion_resident_bias_add(
        int M, int N,
        const unsigned char *in0, int in0_elements,
        const unsigned char *in1, int in1_elements,
        unsigned char *out0, int out0_elements) {
    if (M <= 0 || N <= 0) return HEX_KSTAT_BAD_M;
    if (in0_elements != M * N) return HEX_KSTAT_ACT_LEN;
    if (in1_elements != N) return HEX_KSTAT_OUT_LEN;
    if (out0_elements != M * N) return HEX_KSTAT_OUT_LEN;
    if (!in0 || !in1 || !out0) return HEX_ERR_NULL_USED_BUF;
    const float *pre = (const float *)(const void *)in0;
    const float *bias = (const float *)(const void *)in1;
    float *out = (float *)(void *)out0;
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            out[m * N + n] = pre[m * N + n] + bias[n];
        }
    }
    return HEX_OK;
}
