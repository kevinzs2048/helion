/* GENERATED from helion/_compiler/qualcomm/q8_partial.py -- DO NOT EDIT.
 * Regenerate: python -c "from helion._compiler.qualcomm import q8_partial; \
 *   print(q8_partial.render_c_header(), end='')" > helion_q8_partial.h
 */
#ifndef HELION_Q8_PARTIAL_H
#define HELION_Q8_PARTIAL_H

#define HELION_MODE_Q8_PARTIAL_U8_V1 10

#define HEX_KSTAT_IN2_NOT_EMPTY      230   /* in2 must be empty in Q8_PARTIAL_U8_V1 */
#define HEX_KSTAT_ACT_LEN            231   /* in0Len != M*K (activation is uint8 [M, K]) */
#define HEX_KSTAT_OUT_LEN            232   /* out0Len != M*(K/256)*N*4 (partial is int32 [M, D, N]) */
#define HEX_KSTAT_BAD_M              233   /* M must be >= 1 */
#define HEX_KSTAT_PARTIAL_RANGE      234   /* partial outside int32 range */

/* Section map resolved from a validated blob header. The kernel and the adapter
 * are separate translation units, so this and hpk_check are declared here rather
 * than being static in one of them. */
typedef struct { int packed_off, scale_off, sumw_off, d; } hpk_map;

int hpk_check(const unsigned char* blob, int blen, int K, int N, hpk_map* mp);

#endif /* HELION_Q8_PARTIAL_H */
