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

#endif /* HELION_RESIDENT_H */
