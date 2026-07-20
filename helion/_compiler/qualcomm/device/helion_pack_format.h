/* GENERATED from helion/_compiler/qualcomm/pack_format.py -- DO NOT EDIT.
 * Regenerate: python -c "from helion._compiler.qualcomm import pack_format; \
 *   print(pack_format.render_c_header(), end='')" > helion_pack_format.h
 * A test asserts this file still matches the Python source.
 */
#ifndef HELION_PACK_FORMAT_H
#define HELION_PACK_FORMAT_H

#define HPK_MAGIC          0x314B5048u  /* 'HPK1' little-endian */
#define HPK_FORMAT_VERSION 1
#define HPK_HEADER_BYTES   128
#define HPK_HEADER_WORDS   32
#define HPK_RESERVED_FROM  26
#define HPK_SECTION_ALIGN  128
#define HPK_ENDIAN_PROBE   0x01020304u
#define HPK_FLAG_LE        1

/* geometry this build implements */
#define HPK_K_BLOCK   256
#define HPK_N_TILE    64
#define HPK_LANES     32
#define HPK_KJ        4
#define HPK_NBLK_TILE 2

/* dtype ids */
#define HPK_DT_INT8  1
#define HPK_DT_INT4  2
#define HPK_DT_FP32  3
#define HPK_DT_INT32 4

/* layout ids -- the DSP reads this, it NEVER infers layout from the bytes */
#define HPK_LAYOUT_HELION_Q8X4X2_KBLOCK_V1  1
#define HPK_LAYOUT_HELION_Q4X4X2_KBLOCK_V1  2
#define HPK_LAYOUT_PROTO_Q8X4X2_NBLOCK_V1   101

/* Section map resolved from a validated header. The kernel and the adapter are
 * separate translation units, so these are declared here rather than being
 * static in one of them. */
typedef struct { int packed_off, scale_off, sumw_off, d; } hpk_map;

int hpk_check(const unsigned char* blob, int blen, int K, int N,
              unsigned int expect_layout, hpk_map* mp);

/* header word indices (u32, little-endian) */
#define HPK_W_MAGIC              0    /* 0x314B5048 == 'HPK1' little-endian */
#define HPK_W_FORMAT_VERSION     1    /* blob format version (this file) */
#define HPK_W_LAYOUT_ID          2    /* which permutation the body is in */
#define HPK_W_DTYPE_ID           3    /* element dtype of the packed body */
#define HPK_W_K                  4    /* logical K (reduction extent) */
#define HPK_W_N                  5    /* logical N (output columns) */
#define HPK_W_K_BLOCK            6    /* K-block length (256) */
#define HPK_W_N_TILE             7    /* N-tile width (64) */
#define HPK_W_LANES              8    /* output columns per N-block (32) */
#define HPK_W_KJ                 9    /* K-values per vrmpy chunk (4) */
#define HPK_W_NBLK_TILE          10   /* N-blocks per N-tile (2) */
#define HPK_W_HEADER_BYTES       11   /* size of this header (128) */
#define HPK_W_PACKED_OFF         12   /* byte offset of the packed weight section */
#define HPK_W_PACKED_BYTES       13   /* byte length of the packed weight section */
#define HPK_W_SCALE_OFF          14   /* byte offset of the scale section */
#define HPK_W_SCALE_BYTES        15   /* byte length of the scale section */
#define HPK_W_SCALE_ELEMS        16   /* (K/k_block)*N -- one fp32 per (K-block, column) */
#define HPK_W_SCALE_DTYPE_ID     17   /* DT_FP32 */
#define HPK_W_SUMW_OFF           18   /* byte offset of the sumw section */
#define HPK_W_SUMW_BYTES         19   /* byte length of the sumw section */
#define HPK_W_SUMW_ELEMS         20   /* (K/k_block)*N -- one int32 per (K-block, column) */
#define HPK_W_SUMW_DTYPE_ID      21   /* DT_INT32 */
#define HPK_W_TOTAL_BYTES        22   /* total blob length including header */
#define HPK_W_ALIGN              23   /* section alignment (128) */
#define HPK_W_FLAGS              24   /* bit0 = little-endian */
#define HPK_W_ENDIAN_PROBE       25   /* 0x01020304 -- byte order canary */

/* blob rejection statuses (kernel-status band 1..999) */
#define HEX_KSTAT_BLOB_BAD_MAGIC             210   /* blob magic is not HPK1 */
#define HEX_KSTAT_BLOB_BAD_VERSION           211   /* blob format version unsupported */
#define HEX_KSTAT_BLOB_LAYOUT_UNSUPPORTED    212   /* layout known but not supported by this DSP */
#define HEX_KSTAT_BLOB_LAYOUT_UNKNOWN        213   /* layout id not in the registry */
#define HEX_KSTAT_BLOB_SHAPE_MISMATCH        214   /* blob K/N disagrees with the dispatch shape */
#define HEX_KSTAT_BLOB_BAD_GEOMETRY          215   /* blob tile geometry does not match this build */
#define HEX_KSTAT_BLOB_BAD_SECTION           216   /* blob section out of range or overlapping */
#define HEX_KSTAT_BLOB_TRUNCATED             217   /* blob shorter than its declared total_bytes */
#define HEX_KSTAT_BLOB_BAD_ALIGN             218   /* blob section start is not 128-byte aligned */
#define HEX_KSTAT_BLOB_BAD_ELEMS             219   /* blob scale/sumw element count is wrong */
#define HEX_KSTAT_BLOB_BAD_TOTAL             220   /* blob total_bytes inconsistent with its sections */
#define HEX_KSTAT_BLOB_BAD_DTYPE             221   /* blob dtype does not match its layout */
#define HEX_KSTAT_BLOB_RESERVED_NONZERO      222   /* a reserved header word is not zero */
#define HEX_KSTAT_BLOB_PAD_NONZERO           223   /* an inter-section alignment gap is not zero */

/* mode-contract statuses, shared by every partial mode */
#define HEX_KSTAT_IN2_NOT_EMPTY      230   /* in2 must be logically empty in a v1 partial mode */
#define HEX_KSTAT_ACT_LEN            231   /* in0Len != M*K (activation is uint8 [M, K]) */
#define HEX_KSTAT_OUT_LEN            232   /* out0Len != M*(K/256)*N*4 (partial is int32 [M, D, N]) */
#define HEX_KSTAT_BAD_M              233   /* M must be >= 1 */
#define HEX_KSTAT_PARTIAL_RANGE      234   /* partial outside int32 range */

#endif /* HELION_PACK_FORMAT_H */
