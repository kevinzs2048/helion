/* Resident K1/K2 adapter (F-A2.2). Two distinct symbols, one dispatcher keyed
 * by mode. Operands are already-resolved DSP pointers (dsp_base + byte_offset)
 * with logical byte lengths -- the fd mapping and offset arithmetic happened in
 * the skel wrapper. K1: y = x + c ; K2: z = x * c ; c rides in eps. */
#include "helion_hexagon_abi.h"

int f_a1_k1_add_scalar(const float *x, float *out, int n, float c) {
    for (int i = 0; i < n; ++i) out[i] = x[i] + c;
    return HEX_OK;
}

int f_a1_k2_mul_scalar(const float *x, float *out, int n, float c) {
    for (int i = 0; i < n; ++i) out[i] = x[i] * c;
    return HEX_OK;
}

/* F-A2.3: the element count is the numel PARSED FROM THE DESCRIPTOR (product of
 * shape[0..rank-1]), passed in by the skel wrapper -- NOT re-derived as
 * in0_bytes/sizeof(float). The wrapper has already run helion_resident_validate_
 * layout, so by the time we are here n is consistent with logical_bytes and the
 * dtype is in scope; the out_elements >= in_elements check stays as a
 * belt-and-suspenders guard against a mismatched output view. */
int helion_resident_kernel_entry(int mode, const unsigned char *in0,
                                 int in0_elements, unsigned char *out0,
                                 int out0_elements, float eps) {
    if (out0_elements < in0_elements) return HEX_ERR_OUT_TOO_SHORT;
    /* mode selectors come from the shared ABI header (rendered from abi.py's
     * RESIDENT_KERNEL_MODES) so this switch cannot drift from the host binding.
     * HELION_RESIDENT_MODE_UNSET (0) is not a branch here: an unset mode falls
     * through to HEX_ERR_BAD_MODE exactly like any unknown selector. */
    if (mode == HELION_RESIDENT_MODE_F_A1_K1_ADD_SCALAR) {
        return f_a1_k1_add_scalar((const float *)in0, (float *)out0,
                                  in0_elements, eps);
    }
    if (mode == HELION_RESIDENT_MODE_F_A1_K2_MUL_SCALAR) {
        return f_a1_k2_mul_scalar((const float *)in0, (float *)out0,
                                  in0_elements, eps);
    }
    return HEX_ERR_BAD_MODE;
}
