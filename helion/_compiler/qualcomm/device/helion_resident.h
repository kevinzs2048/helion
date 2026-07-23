/* Pure-C resident operand resolver (F-A2.2). No DSP dependency: the caller
 * supplies the fd's mapped base/size/generation (from HAP_mmap on the DSP, or
 * from a test on the host). Address is strictly reg_base + byte_offset; every
 * range/capacity/generation check the host also makes is re-made here so a
 * corrupt descriptor fails at its own layer. Returns HEX_OK or a resident
 * abi-error code (see helion_hexagon_abi.h). */
#ifndef HELION_RESIDENT_H
#define HELION_RESIDENT_H

int helion_resident_resolve(long long reg_base, long long reg_size,
                            long long reg_gen, long long byte_offset,
                            long long logical_bytes, long long desc_gen,
                            long long desc_storage, long long *out_addr);

/* Validate an operand's declared layout against the resident PoC scope, using
 * ONLY the descriptor's own fields (no mapping, no fd) so a corrupt layout is
 * rejected before any address is formed. Scope: dtype in {fp32,fp16,int32,int8,
 * uint8}; rank in [1, HELION_RESIDENT_MAX_RANK]; every dim >= 0; strides ==
 * row-major contiguous strides for shape; logical_bytes == numel * itemsize;
 * byte_offset and logical_bytes both multiples of itemsize. `shape`/`strides`
 * are read for `rank` entries. Returns HEX_OK or a resident abi-error code
 * (HEX_ERR_RES_BAD_DTYPE / _BAD_RANK / _BAD_SHAPE / _BAD_STRIDES / _MISALIGNED).
 * This is the same arithmetic the host HexagonTensor makes; re-made here so the
 * far side never trusts the near side. */
int helion_resident_validate_layout(int dtype_code, int rank,
                                     const long long *shape,
                                     const long long *strides,
                                     long long byte_offset,
                                     long long logical_bytes);

/* Pack the 112-byte little-endian operand descriptor into `buf` (must be >=
 * HELION_RESIDENT_OPERAND_DESC_BYTES). Writes EVERY field from real values --
 * no zero-fill of dtype_code/rank/shape/strides (the F-A2.2 gap). `shape` and
 * `strides` supply `rank` entries; the remaining slots up to
 * HELION_RESIDENT_MAX_RANK are set to 0. Byte-wise little-endian so the encoding
 * is identical on any host the native test runs on and on the DSP. */
void helion_resident_pack_desc(unsigned char *buf, long long fd,
                               long long generation, long long storage_bytes,
                               long long byte_offset, long long logical_bytes,
                               int dtype_code, int rank,
                               const long long *shape, const long long *strides);

/* Pack the DSP-authored residency EVIDENCE record (F-A2.3 item 2, widened
 * F-A3.4) into `buf` (>= HELION_RESIDENT_EVIDENCE_BYTES). The DSP calls this
 * AFTER it maps every fd and resolves every operand, so the
 * fd/generation/byte_offset/span written here are the values the DSP actually
 * addressed -- not values the ARM runner made up. The runner only transcribes
 * these bytes into its JSON reply. `magic` is stamped to
 * HELION_RESIDENT_EVIDENCE_ABI_TAG so a reply that never rode the DSP carries a
 * zero tag and is rejected. The operand array carries `n_operands` records
 * (indexed by the fd/gen/off/span/dsp_addr arrays, each of length n_operands);
 * the first `n_inputs` are inputs, and the last (n_operands - 1) is the output.
 * Two records are a producer/consumer pair iff their
 * (fd, generation, byte_offset, span) match. n_operands is clamped to
 * HELION_RESIDENT_EVIDENCE_MAX_OPERANDS for the WRITE so pack never overruns.
 * Byte-wise little-endian, identical on host test and DSP. */
void helion_resident_pack_evidence(
    unsigned char *buf, int abi_version, int rc, int mapping_status,
    long long mode, int n_inputs, int n_operands, const long long *fds,
    const long long *generations, const long long *byte_offsets,
    const long long *spans, const long long *dsp_addrs);

#endif /* HELION_RESIDENT_H */
