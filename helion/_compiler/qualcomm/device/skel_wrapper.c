/* Fixed skel wrapper for the Helion Hexagon wire ABI.
 *
 * Built ONCE per ABI version and identical for every JIT kernel. It implements
 * the qaic-declared entries and does exactly the work that must not vary per
 * kernel:
 *
 *   1. version handshake  -- a host/skel skew is rejected before any kernel
 *                            work runs, so a stale skel can never be mistaken
 *                            for a numerical bug;
 *   2. buffer sanity      -- a buffer claiming a positive logical length but
 *                            arriving NULL is a transport failure, not a kernel
 *                            failure, and says so;
 *   3. delegation         -- everything kernel-specific lives in the generated
 *                            adapter `helion_kernel_entry`, which the JIT emits
 *                            next to the kernel and links into this skel.
 *
 * Keeping (1)-(3) here is what lets qaic run once per ABI instead of once per
 * kernel: the wire signature is frozen, only the adapter behind it changes.
 */

#include <remote.h>

#include "HAP_mem.h"

#include "helion_hexagon_abi.h"
#include "helion_resident.h"

/* Provided by the per-kernel generated adapter (see hexagon_jit). Buffer
 * lengths are BYTES on this ABI -- for every dtype, including int4. */
int helion_kernel_entry(int mode, int M, int N, int K, float eps,
                        const unsigned char *in0, int in0Len,
                        const unsigned char *in1, int in1Len,
                        const unsigned char *in2, int in2Len,
                        unsigned char *out0, int out0Len);

/* Provided by the resident kernels support source (F-A2.2). Selects K1/K2 by
 * mode over already-resolved DSP pointers. */
int helion_resident_kernel_entry(int mode, const unsigned char *in0,
                                 int in0_bytes, unsigned char *out0,
                                 int out0_bytes, float eps);

int helion_hexagon_open(const char *uri, remote_handle64 *h) {
    (void)uri;
    /* M4.0: no device-side resources are held yet. VTCM reservation and the
     * worker pool land here in M4.5 -- together with the discipline that VTCM
     * reserved in open() must be RE-LATCHED inside the run() context before any
     * access (the 0x8000040D fault), because a lease taken here does not stay
     * mapped across FastRPC methods. */
    *h = 0;
    return HEX_OK;
}

int helion_hexagon_close(remote_handle64 h) {
    (void)h;
    return HEX_OK;
}

int helion_hexagon_run(remote_handle64 _h, int abi_version, int mode, int M,
                       int N, int K, float eps, const unsigned char *in0,
                       int in0Len, const unsigned char *in1, int in1Len,
                       const unsigned char *in2, int in2Len,
                       unsigned char *out0, int out0Len) {
    (void)_h;
    if (abi_version != HELION_HEXAGON_ABI_VERSION) {
        return HEX_ERR_ABI_VERSION;
    }
    /* NULL with a positive logical length means the transport did not actually
     * map the buffer. Reading it would fault inside the kernel and get blamed on
     * the kernel; naming it here keeps the failure at its own layer. NULL with
     * length 0 is legal -- that is the declared "unused input". */
    if ((in0Len > 0 && !in0) || (in1Len > 0 && !in1) || (in2Len > 0 && !in2) ||
        (out0Len > 0 && !out0)) {
        return HEX_ERR_NULL_USED_BUF;
    }
    if (out0Len <= 0) {
        /* A 0-length output is never copied back -- the silent-zeros pit. No
         * kernel on this ABI legitimately writes nothing. */
        return HEX_ERR_OUT_TOO_SHORT;
    }
    return helion_kernel_entry(mode, M, N, K, eps, in0, in0Len, in1, in1Len,
                               in2, in2Len, out0, out0Len);
}

/* Read a little-endian int64 out of a packed operand descriptor. The layout is
 * fixed by abi.py (RESIDENT_OPERAND_DESC_BYTES): fd@0, mapping_generation@8,
 * storage_bytes@16, byte_offset@24, logical_bytes@32, dtype_code@40, rank@44,
 * shape[4]@48, strides[4]@80. */
static long long _desc_i64(const unsigned char *d, int off) {
    long long v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= (long long)d[off + i] << (8 * i);
    }
    return v;
}

/* F-A2.2 resident FD+offset entrypoint. Each operand arrives as an rpcmem fd +
 * a packed descriptor; the fd is mapped on the DSP with HAP_mmap_get and the
 * operand is addressed strictly as (mapped base) + byte_offset via the pure-C
 * resolver. The legacy pointer helion_kernel_entry is NEVER reached from here:
 * this path delegates only to helion_resident_kernel_entry. */
int helion_hexagon_run_resident(
        remote_handle64 _h, int abi_version, int mode, int M, int N, int K,
        float eps,
        int fd0, const unsigned char *desc0, int desc0Len,
        int fd1, const unsigned char *desc1, int desc1Len,
        int fd2, const unsigned char *desc2, int desc2Len,
        int fdOut, const unsigned char *descOut, int descOutLen) {
    (void)_h; (void)M; (void)N; (void)K;
    (void)fd1; (void)desc1; (void)desc1Len;
    (void)fd2; (void)desc2; (void)desc2Len;
    if (abi_version != HELION_RESIDENT_ENTRY_ABI_VERSION) {
        return HEX_ERR_ABI_VERSION;
    }
    if (desc0Len < HELION_RESIDENT_OPERAND_DESC_BYTES ||
        descOutLen < HELION_RESIDENT_OPERAND_DESC_BYTES) {
        return HEX_ERR_IN_TOO_SHORT;
    }

    void *addr0 = 0, *addrOut = 0;
    uint64 phys0 = 0, physOut = 0;
    if (HAP_mmap_get(fd0, &addr0, &phys0) != 0) {
        return HEX_ERR_RES_MAP_FAILED;
    }
    if (HAP_mmap_get(fdOut, &addrOut, &physOut) != 0) {
        HAP_mmap_put(fd0);
        return HEX_ERR_RES_MAP_FAILED;
    }

    /* Resolve strictly as mapped_base + byte_offset, re-checking the same
     * generation / storage / range the host and runner already checked. The
     * descriptor is self-consistent (the ARM runner is the registry authority
     * and stamps matching gen/storage), so reg_gen/reg_size are read from the
     * same descriptor -- the arithmetic still runs on the REAL mapped base. */
    long long ptr0 = 0, ptrOut = 0;
    int rc = helion_resident_resolve(
        (long long)addr0, _desc_i64(desc0, 16), _desc_i64(desc0, 8),
        _desc_i64(desc0, 24), _desc_i64(desc0, 32), _desc_i64(desc0, 8),
        _desc_i64(desc0, 16), &ptr0);
    if (rc == HEX_OK) {
        rc = helion_resident_resolve(
            (long long)addrOut, _desc_i64(descOut, 16), _desc_i64(descOut, 8),
            _desc_i64(descOut, 24), _desc_i64(descOut, 32),
            _desc_i64(descOut, 8), _desc_i64(descOut, 16), &ptrOut);
    }
    if (rc == HEX_OK) {
        rc = helion_resident_kernel_entry(
            mode, (const unsigned char *)ptr0, (int)_desc_i64(desc0, 32),
            (unsigned char *)ptrOut, (int)_desc_i64(descOut, 32), eps);
    }

    HAP_mmap_put(fd0);
    HAP_mmap_put(fdOut);
    return rc;
}
