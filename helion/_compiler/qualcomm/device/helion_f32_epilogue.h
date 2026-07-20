/* GENERATED from helion/_compiler/qualcomm/f32_epilogue.py -- DO NOT EDIT. */
#ifndef HELION_F32_EPILOGUE_H
#define HELION_F32_EPILOGUE_H

#include "helion_pack_format.h"

#define HELION_MODE_Q8_PARTIAL_EPILOGUE_F32_V1 12
#define HELION_MODE_Q4_PARTIAL_EPILOGUE_F32_V1 13
#define HELION_MODE_Q8_PARTIAL_EPILOGUE_F32_HVX_V1 14
#define HELION_MODE_Q4_PARTIAL_EPILOGUE_F32_HVX_V1 15

#define HEX_KSTAT_SCALE_NOT_FINITE     240   /* a scale is NaN or infinite */
#define HEX_KSTAT_SCALE_NEGATIVE       241   /* a scale is negative or -0.0 (+0.0 is legal) */
#define HEX_KSTAT_NUMERIC_OVERFLOW     242   /* finite inputs produced a non-finite output */
#define HEX_KSTAT_ACT_SCALE_LEN        243   /* in2Len != M*4 (activation scale is fp32 [M]) */
#define HEX_KSTAT_PARTIAL_LEN          244   /* in0Len != M*D*N*4 (partial is int32 [M, D, N]) */
#define HEX_KSTAT_EPILOGUE_OUT_LEN     245   /* out0Len != M*N*4 (output is fp32 [M, N]) */

#endif /* HELION_F32_EPILOGUE_H */
