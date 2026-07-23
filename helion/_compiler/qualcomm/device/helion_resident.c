#include "helion_resident.h"

#include "helion_hexagon_abi.h"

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
