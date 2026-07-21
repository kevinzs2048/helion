/* Status codes for the compiler-JIT adapter (mode 256).
 *
 * A band of its own. The 200-223 range belongs to the packed-blob validator,
 * 201-207 to the VTCM helper and 240-245 to the f32 epilogue; reusing any of
 * them would make "which layer refused" unanswerable from the return code,
 * which is the whole reason these bands exist. Everything stays below 1000, the
 * ABI/marshalling band.
 */
#ifndef HELION_JIT_ABI_H
#define HELION_JIT_ABI_H

#include "helion_hexagon_abi.h"

/* The mode a skel carrying ONE compiler-generated kernel answers to. The
 * quantized production kernels are 16/17/18 and are not related to this. */
#define HELION_JIT_SINGLE_KERNEL_V1 256

#define HEX_KSTAT_JIT_BAD_M           260  /* M <= 0 */
#define HEX_KSTAT_JIT_IN0_LEN         261  /* in0Len != M * elem_bytes */
#define HEX_KSTAT_JIT_IN1_LEN         262  /* in1Len != M * elem_bytes */
#define HEX_KSTAT_JIT_IN2_NOT_EMPTY   263  /* this kernel has no third input */
#define HEX_KSTAT_JIT_OUT_LEN         264  /* out0Len != M * elem_bytes */
#define HEX_KSTAT_JIT_SHAPE_POLICY    265  /* M violates the LaunchSpec's shape rule */
#define HEX_KSTAT_JIT_NULL_BUF        266  /* a buffer with length > 0 arrived NULL */

#endif /* HELION_JIT_ABI_H */
