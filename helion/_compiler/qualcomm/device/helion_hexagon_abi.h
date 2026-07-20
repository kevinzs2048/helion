/* GENERATED from helion/_compiler/qualcomm/device/abi.py -- DO NOT EDIT.
 * Regenerate: python -c "from helion._compiler.qualcomm.device import abi; \
 *   print(abi.render_c_header(), end='')" > helion_hexagon_abi.h
 * A test asserts this file still matches the Python source, so host/skel
 * constants cannot drift apart silently.
 */
#ifndef HELION_HEXAGON_ABI_H
#define HELION_HEXAGON_ABI_H

#define HELION_HEXAGON_ABI_VERSION 1
#define HELION_HEXAGON_NUM_INPUTS  3
#define HELION_HEXAGON_NUM_OUTPUTS 1

#define HEX_OK                   0
#define HEX_ERR_ABI_VERSION      -1001   /* ABI version mismatch (host vs skel) */
#define HEX_ERR_OUT_TOO_SHORT    -1002   /* output buffer shorter than the kernel writes */
#define HEX_ERR_BAD_MODE         -1003   /* unknown mode selector */
#define HEX_ERR_IN_TOO_SHORT     -1004   /* input buffer shorter than the declared shape */
#define HEX_ERR_NULL_USED_BUF    -1005   /* buffer with logical length > 0 arrived NULL */

#endif /* HELION_HEXAGON_ABI_H */
