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

int helion_resident_kernel_entry(int mode, const unsigned char *in0,
                                 int in0_bytes, unsigned char *out0,
                                 int out0_bytes, float eps) {
    int n = in0_bytes / (int)sizeof(float);
    if (out0_bytes < in0_bytes) return HEX_ERR_OUT_TOO_SHORT;
    if (mode == 1) {
        return f_a1_k1_add_scalar((const float *)in0, (float *)out0, n, eps);
    }
    if (mode == 2) {
        return f_a1_k2_mul_scalar((const float *)in0, (float *)out0, n, eps);
    }
    return HEX_ERR_BAD_MODE;
}
