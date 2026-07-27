/* Resident kernel dispatcher (F-A2.2 scalar K1/K2, widened for F-A3.4 to the
 * real Q8 projection + bias-add). ONE dispatcher keyed by mode over
 * already-resolved DSP pointers (dsp_base + byte_offset) with logical element
 * counts -- the fd mapping and offset arithmetic happened in the skel wrapper.
 *
 * Modes 1/2 (F-A1): scalar y = x + c / z = x * c, c riding in eps, ONE input.
 * Modes 513/514 (F-A3): the native resident Q8 projection and fp32 bias-add,
 * implemented in helion_resident_q8_native.c (rendered from the proven cores)
 * and linked into every resident skel beside this dispatcher. K1 (513) carries
 * THREE inputs (activation, packed blob, qparam); K2 (514) carries TWO
 * (resident pre-bias, resident bias). The wrapper passes each operand's numel
 * parsed from its descriptor -- never re-derived from byte lengths. */
#include "helion_hexagon_abi.h"

int f_a1_k1_add_scalar(const float *x, float *out, int n, float c) {
    for (int i = 0; i < n; ++i) out[i] = x[i] + c;
    return HEX_OK;
}

int f_a1_k2_mul_scalar(const float *x, float *out, int n, float c) {
    for (int i = 0; i < n; ++i) out[i] = x[i] * c;
    return HEX_OK;
}

/* Provided by helion_resident_q8_native.c (single-sourced, F-A3.4b). Declared
 * here so the dispatcher can route modes 513/514 to the native kernels; the
 * definitions live in the rendered native source compiled into the same skel. */
int helion_resident_q8_projection(
        int M, int N, int K,
        const unsigned char *in0, int in0_elements,
        const unsigned char *in1, int in1_elements,
        const unsigned char *in2, int in2_elements,
        unsigned char *out0, int out0_elements);
int helion_resident_bias_add(
        int M, int N,
        const unsigned char *in0, int in0_elements,
        const unsigned char *in1, int in1_elements,
        unsigned char *out0, int out0_elements);

/* Provided by helion_resident_mlp_native.c (single-sourced, F-A4.2). The four
 * native MLP kernels live in their OWN translation unit; the frozen 513/514
 * source is untouched. 517 forwards to helion_resident_q8_projection above but
 * carries its own symbol/call-graph node. 515/519 are fp32 elementwise; 516
 * writes the full u8+qparam resident envelope with the u8-domain zp. */
int helion_resident_gelu_new_f32(
        int M, int N,
        const unsigned char *in0, int in0_elements,
        unsigned char *out0, int out0_elements);
int helion_resident_requant_u8(
        int M, int N,
        const unsigned char *in0, int in0_elements,
        unsigned char *out0, int out0_elements);
int helion_resident_cproj_q8_projection(
        int M, int N, int K,
        const unsigned char *in0, int in0_elements,
        const unsigned char *in1, int in1_elements,
        const unsigned char *in2, int in2_elements,
        unsigned char *out0, int out0_elements);
int helion_resident_residual_add_f32(
        int M, int N,
        const unsigned char *in0, int in0_elements,
        const unsigned char *in1, int in1_elements,
        unsigned char *out0, int out0_elements);

/* Provided by helion_resident_attention_native.c (single-sourced, F-A5.2). The
 * seven native attention/KV kernels live in their OWN translation unit; the
 * frozen 513/514 + 515/516/517/519 sources are untouched. 520/525 forward to
 * helion_resident_q8_projection and 526 to helion_resident_requant_u8 above, but
 * each carries its own symbol/call-graph node. 521 appends the decode row into a
 * fixed fp32 slab; 522/523/524 are the QK/softmax/V-aggregate fp32 stages. */
int helion_resident_c_attn_q8_projection(
        int M, int N, int K,
        const unsigned char *in0, int in0_elements,
        const unsigned char *in1, int in1_elements,
        const unsigned char *in2, int in2_elements,
        unsigned char *out0, int out0_elements);
int helion_resident_kv_append_read(
        int M, int N, int K,
        const unsigned char *in0, int in0_elements,
        const unsigned char *in1, int in1_elements,
        unsigned char *out0, int out0_elements);
int helion_resident_qk_scaled(
        int M, int N, int K, float scale,
        const unsigned char *in0, int in0_elements,
        const unsigned char *in1, int in1_elements,
        unsigned char *out0, int out0_elements);
int helion_resident_softmax_causal_f32(
        int M, int N,
        const unsigned char *in0, int in0_elements,
        unsigned char *out0, int out0_elements);
int helion_resident_v_aggregate(
        int M, int N, int K,
        const unsigned char *in0, int in0_elements,
        const unsigned char *in1, int in1_elements,
        unsigned char *out0, int out0_elements);
int helion_resident_attn_cproj_q8_projection(
        int M, int N, int K,
        const unsigned char *in0, int in0_elements,
        const unsigned char *in1, int in1_elements,
        const unsigned char *in2, int in2_elements,
        unsigned char *out0, int out0_elements);
int helion_resident_ctx_requant_u8(
        int M, int N,
        const unsigned char *in0, int in0_elements,
        unsigned char *out0, int out0_elements);

/* Provided by helion_resident_layernorm_native.c (single-sourced, F-A6.2). The
 * two native LayerNorm kernels live in their own translation unit; the frozen
 * 513/514 + 515/516/517/519 + 520-526 sources are untouched. 528 is one
 * shape-generic strict-fp32 LayerNorm serving ln_1 and ln_2 (gamma/beta ordinary
 * operands, eps rides the signature). 527 forwards to helion_resident_requant_u8
 * above (own identity) so it is byte-exact to the 516 core -- the 526->516
 * template. */
int helion_resident_layernorm_f32(
        int M, int N, float eps,
        const unsigned char *in0, int in0_elements,
        const unsigned char *in1, int in1_elements,
        const unsigned char *in2, int in2_elements,
        unsigned char *out0, int out0_elements);
int helion_resident_ln_requant_u8(
        int M, int N,
        const unsigned char *in0, int in0_elements,
        unsigned char *out0, int out0_elements);

/* F-A7.3: additive production-compatible symmetric requant. This is a separate
 * translation unit and symbol; frozen asymmetric mode 516 is not repurposed. */
int helion_resident_symmetric_requant_u8(
        int M, int N,
        const unsigned char *in0, int in0_elements,
        unsigned char *out0, int out0_elements);

/* F-A2.3/F-A3.4: element counts are the numel PARSED FROM THE DESCRIPTOR
 * (product of shape[0..rank-1]) passed in by the skel wrapper -- NOT re-derived
 * as in_bytes/sizeof(T). The wrapper has already run helion_resident_validate_
 * layout on every operand, so by the time we are here each *_elements is
 * consistent with the operand's logical_bytes and its dtype is in scope.
 *
 * The widened signature carries up to THREE inputs and the shape triple (M,N,K):
 * modes 1/2 read only in0/out0 and n0 (their scalar count); modes 513/514 read
 * all three inputs and the shape. in1/in2 arrive with a 0 count and a possibly
 * null pointer on the scalar modes -- they are simply not dereferenced there. */
int helion_resident_kernel_entry(int mode, int M, int N, int K, float eps,
                                 const unsigned char *in0, int in0_elements,
                                 const unsigned char *in1, int in1_elements,
                                 const unsigned char *in2, int in2_elements,
                                 unsigned char *out0, int out0_elements) {
    /* mode selectors come from the shared ABI header (rendered from abi.py's
     * RESIDENT_KERNEL_MODES) so this switch cannot drift from the host binding.
     * HELION_RESIDENT_MODE_UNSET (0) is not a branch: an unset mode falls
     * through to HEX_ERR_BAD_MODE exactly like any unknown selector. */
    if (mode == HELION_RESIDENT_MODE_F_A1_K1_ADD_SCALAR) {
        if (out0_elements < in0_elements) return HEX_ERR_OUT_TOO_SHORT;
        return f_a1_k1_add_scalar((const float *)in0, (float *)out0,
                                  in0_elements, eps);
    }
    if (mode == HELION_RESIDENT_MODE_F_A1_K2_MUL_SCALAR) {
        if (out0_elements < in0_elements) return HEX_ERR_OUT_TOO_SHORT;
        return f_a1_k2_mul_scalar((const float *)in0, (float *)out0,
                                  in0_elements, eps);
    }
    if (mode == HELION_RESIDENT_MODE_F_A3_Q8_PROJECTION_M1) {
        return helion_resident_q8_projection(
            M, N, K, in0, in0_elements, in1, in1_elements,
            in2, in2_elements, out0, out0_elements);
    }
    if (mode == HELION_RESIDENT_MODE_F_A3_BIAS_ADD_F32) {
        return helion_resident_bias_add(
            M, N, in0, in0_elements, in1, in1_elements, out0, out0_elements);
    }
    if (mode == HELION_RESIDENT_MODE_F_A4_GELU_NEW_F32) {
        return helion_resident_gelu_new_f32(
            M, N, in0, in0_elements, out0, out0_elements);
    }
    if (mode == HELION_RESIDENT_MODE_F_A4_REQUANT_U8) {
        return helion_resident_requant_u8(
            M, N, in0, in0_elements, out0, out0_elements);
    }
    if (mode == HELION_RESIDENT_MODE_F_A4_CPROJ_Q8_PROJECTION_M1) {
        return helion_resident_cproj_q8_projection(
            M, N, K, in0, in0_elements, in1, in1_elements,
            in2, in2_elements, out0, out0_elements);
    }
    if (mode == HELION_RESIDENT_MODE_F_A4_RESIDUAL_ADD_F32) {
        return helion_resident_residual_add_f32(
            M, N, in0, in0_elements, in1, in1_elements, out0, out0_elements);
    }
    /* F-A5.2 attention/KV. 520/525 forward to the Q8 core, 526 to the requant
     * core (own identity); 521 KV append+read carries the shape triple (M =
     * append_pos, N = row_elems, K = capacity); 522/524 carry the head-dim K and
     * the scale rides in eps for 522; 523 softmax reads in0 only. 518 is not a
     * branch -- it stays a bad mode. */
    if (mode == HELION_RESIDENT_MODE_F_A5_C_ATTN_Q8_PROJECTION_M1) {
        return helion_resident_c_attn_q8_projection(
            M, N, K, in0, in0_elements, in1, in1_elements,
            in2, in2_elements, out0, out0_elements);
    }
    if (mode == HELION_RESIDENT_MODE_F_A5_KV_APPEND_READ) {
        return helion_resident_kv_append_read(
            M, N, K, in0, in0_elements, in1, in1_elements, out0, out0_elements);
    }
    if (mode == HELION_RESIDENT_MODE_F_A5_QK_SCALED) {
        return helion_resident_qk_scaled(
            M, N, K, eps, in0, in0_elements, in1, in1_elements,
            out0, out0_elements);
    }
    if (mode == HELION_RESIDENT_MODE_F_A5_SOFTMAX_CAUSAL_F32) {
        return helion_resident_softmax_causal_f32(
            M, N, in0, in0_elements, out0, out0_elements);
    }
    if (mode == HELION_RESIDENT_MODE_F_A5_V_AGGREGATE) {
        return helion_resident_v_aggregate(
            M, N, K, in0, in0_elements, in1, in1_elements, out0, out0_elements);
    }
    if (mode == HELION_RESIDENT_MODE_F_A5_ATTN_CPROJ_Q8_PROJECTION_M1) {
        return helion_resident_attn_cproj_q8_projection(
            M, N, K, in0, in0_elements, in1, in1_elements,
            in2, in2_elements, out0, out0_elements);
    }
    if (mode == HELION_RESIDENT_MODE_F_A5_CTX_REQUANT_U8) {
        return helion_resident_ctx_requant_u8(
            M, N, in0, in0_elements, out0, out0_elements);
    }
    /* F-A6.2 LayerNorm. 528 is the shape-generic strict-fp32 LayerNorm serving
     * ln_1 and ln_2: eps rides the signature, in1 = gamma, in2 = beta. 527
     * forwards to the frozen 516 requant core (own identity), reading M,N,in0
     * and writing the u8 envelope. 518 is not a branch -- it stays a bad mode. */
    if (mode == HELION_RESIDENT_MODE_F_A6_LAYERNORM_F32) {
        return helion_resident_layernorm_f32(
            M, N, eps, in0, in0_elements, in1, in1_elements,
            in2, in2_elements, out0, out0_elements);
    }
    if (mode == HELION_RESIDENT_MODE_F_A6_LN_REQUANT_U8) {
        return helion_resident_ln_requant_u8(
            M, N, in0, in0_elements, out0, out0_elements);
    }
    if (mode == HELION_RESIDENT_MODE_F_A7_SYMMETRIC_REQUANT_U8) {
        return helion_resident_symmetric_requant_u8(
            M, N, in0, in0_elements, out0, out0_elements);
    }
    return HEX_ERR_BAD_MODE;
}
