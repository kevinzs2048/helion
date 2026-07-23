#include "helion_resident.h"

#include "helion_hexagon_abi.h"

/* itemsize by dtype_code, single-sourced from the ABI header. A 0 entry means
 * "no whole-byte itemsize" -> the dtype is outside the PoC scope and any
 * descriptor carrying it is rejected as HEX_ERR_RES_BAD_DTYPE rather than
 * silently mis-sized. */
static const int k_res_itemsize[] = HELION_RESIDENT_DTYPE_ITEMSIZE_TABLE;

static int helion_resident_itemsize(int dtype_code) {
    const int n = (int)(sizeof(k_res_itemsize) / sizeof(k_res_itemsize[0]));
    if (dtype_code < 0 || dtype_code >= n) {
        return 0;
    }
    return k_res_itemsize[dtype_code];
}

int helion_resident_validate_layout(int dtype_code, int rank,
                                    const long long *shape,
                                    const long long *strides,
                                    long long byte_offset,
                                    long long logical_bytes) {
    /* dtype must be in scope (itemsize > 0). */
    const int esize = helion_resident_itemsize(dtype_code);
    if (esize <= 0) {
        return HEX_ERR_RES_BAD_DTYPE;
    }
    /* rank in [1, MAX_RANK]. */
    if (rank < 1 || rank > HELION_RESIDENT_MAX_RANK) {
        return HEX_ERR_RES_BAD_RANK;
    }
    /* every dim >= 0, and numel accumulated for the byte-count check. Guard the
     * product against overflow: a dim that pushes numel past what logical_bytes
     * can represent is a shape/byte disagreement, reported as BAD_SHAPE. */
    long long numel = 1;
    for (int i = 0; i < rank; ++i) {
        const long long d = shape[i];
        if (d < 0) {
            return HEX_ERR_RES_BAD_SHAPE;
        }
        if (d != 0 && numel > (long long)0x7fffffffffffffffLL / d) {
            return HEX_ERR_RES_BAD_SHAPE;
        }
        numel *= d;
    }
    /* strides == row-major contiguous strides for shape (PyTorch default). Built
     * back-to-front: last dim stride 1, each earlier stride *= next dim. This is
     * the exact _contiguous_strides the host computes; a mismatch is the
     * non-contiguous layout residency refuses to materialize. */
    long long acc = 1;
    for (int i = rank - 1; i >= 0; --i) {
        if (strides[i] != acc) {
            return HEX_ERR_RES_BAD_STRIDES;
        }
        acc *= shape[i];
    }
    /* logical_bytes == numel * itemsize. */
    if (logical_bytes != numel * (long long)esize) {
        return HEX_ERR_RES_BAD_SHAPE;
    }
    /* byte_offset and logical_bytes both multiples of itemsize, and neither
     * negative (a negative here is a corrupt descriptor, not a valid view). */
    if (byte_offset < 0 || logical_bytes < 0) {
        return HEX_ERR_RES_MISALIGNED;
    }
    if ((byte_offset % esize) != 0 || (logical_bytes % esize) != 0) {
        return HEX_ERR_RES_MISALIGNED;
    }
    return HEX_OK;
}

int helion_resident_resolve(long long reg_base, long long reg_size,
                            long long reg_gen, long long byte_offset,
                            long long logical_bytes, long long desc_gen,
                            long long desc_storage, long long *out_addr) {
    if (desc_gen != reg_gen) {
        return HEX_ERR_RES_STALE_GEN;
    }
    if (desc_storage != reg_size) {
        return HEX_ERR_RES_STORAGE_SKEW;
    }
    if (byte_offset < 0 || logical_bytes < 0 ||
        byte_offset + logical_bytes > reg_size) {
        return HEX_ERR_RES_OOB;
    }
    *out_addr = reg_base + byte_offset;
    return HEX_OK;
}

/* little-endian byte writers: the wire encoding is fixed LE so the native test
 * host and the DSP agree regardless of either one's native endianness. */
static void put_i64_le(unsigned char *p, long long v) {
    unsigned long long u = (unsigned long long)v;
    for (int i = 0; i < 8; ++i) {
        p[i] = (unsigned char)(u & 0xff);
        u >>= 8;
    }
}

static void put_i32_le(unsigned char *p, int v) {
    unsigned int u = (unsigned int)v;
    for (int i = 0; i < 4; ++i) {
        p[i] = (unsigned char)(u & 0xff);
        u >>= 8;
    }
}

void helion_resident_pack_desc(unsigned char *buf, long long fd,
                               long long generation, long long storage_bytes,
                               long long byte_offset, long long logical_bytes,
                               int dtype_code, int rank,
                               const long long *shape, const long long *strides) {
    /* zero the whole struct first so the up-to-MAX_RANK slots the operand does
     * not use are a defined 0, not stack garbage. */
    for (int i = 0; i < HELION_RESIDENT_OPERAND_DESC_BYTES; ++i) {
        buf[i] = 0;
    }
    put_i64_le(buf + HELION_RESIDENT_DESC_OFF_FD, fd);
    put_i64_le(buf + HELION_RESIDENT_DESC_OFF_GENERATION, generation);
    put_i64_le(buf + HELION_RESIDENT_DESC_OFF_STORAGE_BYTES, storage_bytes);
    put_i64_le(buf + HELION_RESIDENT_DESC_OFF_BYTE_OFFSET, byte_offset);
    put_i64_le(buf + HELION_RESIDENT_DESC_OFF_LOGICAL_BYTES, logical_bytes);
    put_i32_le(buf + HELION_RESIDENT_DESC_OFF_DTYPE_CODE, dtype_code);
    put_i32_le(buf + HELION_RESIDENT_DESC_OFF_RANK, rank);
    /* write real shape/strides for `rank` entries; the rest stay 0. A rank
     * outside [0, MAX_RANK] is clamped for the WRITE only (validate_layout is
     * what rejects a bad rank) so pack never runs off the struct. */
    int wr = rank;
    if (wr < 0) wr = 0;
    if (wr > HELION_RESIDENT_MAX_RANK) wr = HELION_RESIDENT_MAX_RANK;
    for (int i = 0; i < wr; ++i) {
        put_i64_le(buf + HELION_RESIDENT_DESC_OFF_SHAPE + (long long)i * 8, shape[i]);
        put_i64_le(buf + HELION_RESIDENT_DESC_OFF_STRIDES + (long long)i * 8, strides[i]);
    }
}

/* write one operand sub-record at `base` within the evidence buffer. */
static void put_evi_operand(unsigned char *buf, int base, long long fd,
                            long long generation, long long byte_offset,
                            long long span, long long dsp_addr) {
    put_i64_le(buf + base + HELION_RESIDENT_EVI_OP_OFF_FD, fd);
    put_i64_le(buf + base + HELION_RESIDENT_EVI_OP_OFF_GENERATION, generation);
    put_i64_le(buf + base + HELION_RESIDENT_EVI_OP_OFF_BYTE_OFFSET, byte_offset);
    put_i64_le(buf + base + HELION_RESIDENT_EVI_OP_OFF_SPAN, span);
    put_i64_le(buf + base + HELION_RESIDENT_EVI_OP_OFF_DSP_ADDR, dsp_addr);
}

void helion_resident_pack_evidence(
    unsigned char *buf, int abi_version, int rc, int mapping_status,
    long long mode, int n_inputs, int n_operands, const long long *fds,
    const long long *generations, const long long *byte_offsets,
    const long long *spans, const long long *dsp_addrs) {
    for (int i = 0; i < HELION_RESIDENT_EVIDENCE_BYTES; ++i) {
        buf[i] = 0;
    }
    /* magic proves DSP authorship: a reply that never reached this packer
     * carries a zero tag, which the host refuses as non-DSP-sourced. */
    put_i32_le(buf + HELION_RESIDENT_EVI_OFF_MAGIC,
               HELION_RESIDENT_EVIDENCE_ABI_TAG);
    put_i32_le(buf + HELION_RESIDENT_EVI_OFF_ABI_VERSION, abi_version);
    put_i32_le(buf + HELION_RESIDENT_EVI_OFF_RC, rc);
    put_i32_le(buf + HELION_RESIDENT_EVI_OFF_MAPPING_STATUS, mapping_status);
    put_i64_le(buf + HELION_RESIDENT_EVI_OFF_MODE, mode);
    put_i32_le(buf + HELION_RESIDENT_EVI_OFF_N_OPERANDS, n_operands);
    put_i32_le(buf + HELION_RESIDENT_EVI_OFF_N_INPUTS, n_inputs);
    /* clamp the WRITE count so a caller that miscounts can never run the packer
     * off the end of the fixed record; the host decoder re-checks the range. */
    int wr = n_operands;
    if (wr < 0) wr = 0;
    if (wr > HELION_RESIDENT_EVIDENCE_MAX_OPERANDS) {
        wr = HELION_RESIDENT_EVIDENCE_MAX_OPERANDS;
    }
    for (int i = 0; i < wr; ++i) {
        const int base = HELION_RESIDENT_EVI_OFF_OPERANDS
            + i * HELION_RESIDENT_EVIDENCE_OPERAND_BYTES;
        put_evi_operand(buf, base, fds[i], generations[i], byte_offsets[i],
                        spans[i], dsp_addrs[i]);
    }
}
