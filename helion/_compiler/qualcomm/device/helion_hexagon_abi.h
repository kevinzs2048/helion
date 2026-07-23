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

/* resident FD+offset entrypoint (F-A2.2) */
#define HELION_RESIDENT_ENTRY_ABI_VERSION 2
#define HELION_RESIDENT_OPERAND_DESC_BYTES 112
#define HELION_RESIDENT_MAX_RANK 4
#define HEX_ERR_RES_UNKNOWN_FD   1101    /* resident operand fd not registered */
#define HEX_ERR_RES_STALE_GEN    1102    /* resident descriptor generation is stale */
#define HEX_ERR_RES_OOB          1103    /* resident operand range exceeds storage */
#define HEX_ERR_RES_STORAGE_SKEW 1104    /* resident storage size disagrees with registry */
#define HEX_ERR_RES_MAP_FAILED   1105    /* resident fd could not be mapped on the DSP */
#define HEX_ERR_RES_BAD_STRIDES  1106    /* resident operand strides are not contiguous */

#endif /* HELION_HEXAGON_ABI_H */
