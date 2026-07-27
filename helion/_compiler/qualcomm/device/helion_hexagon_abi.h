/* GENERATED from helion/_compiler/qualcomm/device/abi.py -- DO NOT EDIT.
 * Regenerate: python -c "from helion._compiler.qualcomm.device import abi; \
 *   print(abi.render_c_header(), end='')" > helion_hexagon_abi.h
 * A test asserts this file still matches the Python source, so host/skel
 * constants cannot drift apart silently.
 */
#ifndef HELION_HEXAGON_ABI_H
#define HELION_HEXAGON_ABI_H

#define HELION_HEXAGON_ABI_VERSION 2
#define HELION_HEXAGON_NUM_INPUTS  3
#define HELION_HEXAGON_NUM_OUTPUTS 1

#define HEX_OK                   0
#define HEX_ERR_ABI_VERSION      1001    /* ABI version mismatch (host vs skel) */
#define HEX_ERR_OUT_TOO_SHORT    1002    /* output buffer shorter than the kernel writes */
#define HEX_ERR_BAD_MODE         1003    /* unknown mode selector */
#define HEX_ERR_IN_TOO_SHORT     1004    /* input buffer shorter than the declared shape */
#define HEX_ERR_NULL_USED_BUF    1005    /* buffer with logical length > 0 arrived NULL */
#define HEX_ERR_LEGACY_UNSUPPORTED 1006    /* legacy pointer path invoked in a resident-only skel */

/* resident FD+offset entrypoint (F-A2.2) */
#define HELION_RESIDENT_ENTRY_ABI_VERSION 3
#define HELION_RESIDENT_OPERAND_DESC_BYTES 112
#define HELION_RESIDENT_MAX_RANK 4
#define HEX_ERR_RES_UNKNOWN_FD     1101    /* resident operand fd not registered */
#define HEX_ERR_RES_STALE_GEN      1102    /* resident descriptor generation is stale */
#define HEX_ERR_RES_OOB            1103    /* resident operand range exceeds storage */
#define HEX_ERR_RES_STORAGE_SKEW   1104    /* resident storage size disagrees with registry */
#define HEX_ERR_RES_MAP_FAILED     1105    /* resident fd could not be mapped on the DSP */
#define HEX_ERR_RES_BAD_STRIDES    1106    /* resident operand strides are not contiguous */
#define HEX_ERR_RES_BAD_DTYPE      1107    /* resident operand dtype unknown or unsupported */
#define HEX_ERR_RES_BAD_RANK       1108    /* resident operand rank outside supported range */
#define HEX_ERR_RES_BAD_SHAPE      1109    /* resident operand shape disagrees with byte length */
#define HEX_ERR_RES_MISALIGNED     1110    /* resident byte fields not aligned to element size */
#define HEX_ERR_RES_CACHE_MAINT    1111    /* resident DSP dcache maintenance op failed */

/* resident kernel-id -> DSP mode selector (F-A2.6). The resident dispatcher
 * selects a kernel by mode, not by the kernel-id string; mode 0 is "unset" and
 * is never a valid selector. These defines are the single source both the host
 * binding and the DSP dispatcher read. */
#define HELION_RESIDENT_MODE_UNSET 0
#define HELION_RESIDENT_MODE_F_A1_K1_ADD_SCALAR   1
#define HELION_RESIDENT_MODE_F_A1_K2_MUL_SCALAR   2
#define HELION_RESIDENT_MODE_F_A3_Q8_PROJECTION_M1 513
#define HELION_RESIDENT_MODE_F_A3_BIAS_ADD_F32    514
#define HELION_RESIDENT_MODE_F_A4_GELU_NEW_F32    515
#define HELION_RESIDENT_MODE_F_A4_REQUANT_U8      516
#define HELION_RESIDENT_MODE_F_A4_CPROJ_Q8_PROJECTION_M1 517
#define HELION_RESIDENT_MODE_F_A4_RESIDUAL_ADD_F32 519
#define HELION_RESIDENT_MODE_F_A5_C_ATTN_Q8_PROJECTION_M1 520
#define HELION_RESIDENT_MODE_F_A5_KV_APPEND_READ  521
#define HELION_RESIDENT_MODE_F_A5_QK_SCALED       522
#define HELION_RESIDENT_MODE_F_A5_SOFTMAX_CAUSAL_F32 523
#define HELION_RESIDENT_MODE_F_A5_V_AGGREGATE     524
#define HELION_RESIDENT_MODE_F_A5_ATTN_CPROJ_Q8_PROJECTION_M1 525
#define HELION_RESIDENT_MODE_F_A5_CTX_REQUANT_U8  526
#define HELION_RESIDENT_MODE_F_A6_LAYERNORM_F32   528
#define HELION_RESIDENT_MODE_F_A6_LN_REQUANT_U8   527
#define HELION_RESIDENT_MODE_F_A7_SYMMETRIC_REQUANT_U8 529

/* resident descriptor: dtype codes (runner writes, DSP validates) */
#define HELION_RESIDENT_DTYPE_FP32   0
#define HELION_RESIDENT_DTYPE_FP16   1
#define HELION_RESIDENT_DTYPE_INT32  2
#define HELION_RESIDENT_DTYPE_INT8   3
#define HELION_RESIDENT_DTYPE_UINT8  4
#define HELION_RESIDENT_DTYPE_INT4   5

/* resident descriptor: itemsize by dtype_code (0 = unsupported dtype). Indexed
 * by the dtype_code read off the descriptor. */
#define HELION_RESIDENT_DTYPE_ITEMSIZE_TABLE { \
    4, /* code 0 = fp32 */ \
    2, /* code 1 = fp16 */ \
    4, /* code 2 = int32 */ \
    1, /* code 3 = int8 */ \
    1, /* code 4 = uint8 */ \
    0, /* code 5 = int4 */ \
}

/* resident descriptor: field byte offsets (little-endian, 112-byte struct) */
#define HELION_RESIDENT_DESC_OFF_FD        0
#define HELION_RESIDENT_DESC_OFF_GENERATION 8
#define HELION_RESIDENT_DESC_OFF_STORAGE_BYTES 16
#define HELION_RESIDENT_DESC_OFF_BYTE_OFFSET 24
#define HELION_RESIDENT_DESC_OFF_LOGICAL_BYTES 32
#define HELION_RESIDENT_DESC_OFF_DTYPE_CODE 40
#define HELION_RESIDENT_DESC_OFF_RANK      44
#define HELION_RESIDENT_DESC_OFF_SHAPE     48
#define HELION_RESIDENT_DESC_OFF_STRIDES   80

/* resident residency evidence (F-A2.3 item 2, widened F-A3.4): the DSP fills
 * this record after mapping+resolving each operand; the runner only transcribes
 * it. magic proves DSP authorship; the indexed operand array (n_operands entries,
 * the first n_inputs are inputs, the last is the output) carries the resolved
 * fd/generation/byte_offset/span that make a producer/consumer pair provable. */
#define HELION_RESIDENT_EVIDENCE_ABI_TAG   1213351254
#define HELION_RESIDENT_EVIDENCE_BYTES     192
#define HELION_RESIDENT_EVIDENCE_MAX_OPERANDS 4
#define HELION_RESIDENT_EVIDENCE_OPERAND_BYTES 40
#define HELION_RESIDENT_EVI_OFF_MAGIC           0
#define HELION_RESIDENT_EVI_OFF_ABI_VERSION     4
#define HELION_RESIDENT_EVI_OFF_RC              8
#define HELION_RESIDENT_EVI_OFF_MAPPING_STATUS  12
#define HELION_RESIDENT_EVI_OFF_MODE            16
#define HELION_RESIDENT_EVI_OFF_N_OPERANDS      24
#define HELION_RESIDENT_EVI_OFF_N_INPUTS        28
#define HELION_RESIDENT_EVI_OFF_OPERANDS        32
#define HELION_RESIDENT_EVI_OP_OFF_FD           0
#define HELION_RESIDENT_EVI_OP_OFF_GENERATION   8
#define HELION_RESIDENT_EVI_OP_OFF_BYTE_OFFSET  16
#define HELION_RESIDENT_EVI_OP_OFF_SPAN         24
#define HELION_RESIDENT_EVI_OP_OFF_DSP_ADDR     32

#endif /* HELION_HEXAGON_ABI_H */
