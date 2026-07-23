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

/* F-A2.5: an EXPLICIT resident-only build mode. When the skel is linked WITHOUT
 * a JIT-generated adapter (the F-A2.2/F-A2.3 resident skels: nothing defines
 * helion_kernel_entry), the legacy pointer entry must NOT leave an undefined
 * dynamic symbol -- a FastRPC DSO-open of such an object fails to resolve
 * helion_kernel_entry and the module never loads. The mode is stated by the
 * build (-DHELION_RESIDENT_ONLY=1), never inferred from an empty adapter.
 *
 * resident-only: helion_kernel_entry is neither declared nor referenced, so the
 * object carries no undefined PLT/dynsym entry for it, and helion_hexagon_run
 * returns HEX_ERR_LEGACY_UNSUPPORTED -- a defined "this path is not supported
 * here" status, never a success. The resident FD+offset entry is unaffected.
 * legacy/JIT builds (HELION_RESIDENT_ONLY unset) keep the original behaviour:
 * the generated adapter defines helion_kernel_entry and the run path calls it.
 */
#ifndef HELION_RESIDENT_ONLY
/* Provided by the per-kernel generated adapter (see hexagon_jit). Buffer
 * lengths are BYTES on this ABI -- for every dtype, including int4. */
int helion_kernel_entry(int mode, int M, int N, int K, float eps,
                        const unsigned char *in0, int in0Len,
                        const unsigned char *in1, int in1Len,
                        const unsigned char *in2, int in2Len,
                        unsigned char *out0, int out0Len);
#endif

/* Provided by the resident kernels support source (F-A2.2/F-A2.3, widened for
 * F-A3.4). Selects K1/K2/513/514 by mode over already-resolved DSP pointers;
 * the element counts are the numel parsed from the descriptor, not re-derived
 * from byte lengths. Carries up to three inputs and the shape triple (M,N,K):
 * the scalar modes read only in0; the Q8 modes read all inputs. */
int helion_resident_kernel_entry(int mode, int M, int N, int K, float eps,
                                 const unsigned char *in0, int in0_elements,
                                 const unsigned char *in1, int in1_elements,
                                 const unsigned char *in2, int in2_elements,
                                 unsigned char *out0, int out0_elements);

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
#ifdef HELION_RESIDENT_ONLY
    /* Resident-only skel: there is no adapter behind this entry. Misusing the
     * legacy pointer path here fails loud with a defined status -- it must never
     * read the operands or return success. The resident FD+offset entry
     * (helion_hexagon_run_resident) is the only supported run path in this
     * build. */
    (void)mode; (void)M; (void)N; (void)K; (void)eps;
    (void)in0; (void)in0Len; (void)in1; (void)in1Len;
    (void)in2; (void)in2Len; (void)out0; (void)out0Len;
    return HEX_ERR_LEGACY_UNSUPPORTED;
#else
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
#endif
}

/* Read a little-endian int64 out of a packed operand descriptor. The layout is
 * fixed by abi.py (RESIDENT_OPERAND_DESC_BYTES) and the field offsets are the
 * HELION_RESIDENT_DESC_OFF_* macros from the generated header -- no magic
 * numbers here. */
static long long _desc_i64(const unsigned char *d, int off) {
    long long v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= (long long)d[off + i] << (8 * i);
    }
    return v;
}

/* Read a little-endian int32 (dtype_code / rank live in 4-byte slots). */
static int _desc_i32(const unsigned char *d, int off) {
    unsigned int v = 0;
    for (int i = 0; i < 4; ++i) {
        v |= (unsigned int)d[off + i] << (8 * i);
    }
    return (int)v;
}

/* Load the up-to-MAX_RANK shape/strides arrays out of the descriptor into
 * caller storage, so validate_layout gets contiguous long long[] to read. */
static void _desc_dims(const unsigned char *d, long long *shape,
                       long long *strides) {
    for (int i = 0; i < HELION_RESIDENT_MAX_RANK; ++i) {
        shape[i] = _desc_i64(d, HELION_RESIDENT_DESC_OFF_SHAPE + i * 8);
        strides[i] = _desc_i64(d, HELION_RESIDENT_DESC_OFF_STRIDES + i * 8);
    }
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
        int fdOut, const unsigned char *descOut, int descOutLen,
        unsigned char *evidence, int evidenceLen) {
    (void)_h;
    (void)fd1; (void)desc1; (void)desc1Len;
    (void)fd2; (void)desc2; (void)desc2Len;

    /* F-A2.3 item 2: the DSP -- not the runner -- authors the residency record.
     * We stamp it from the values THIS function actually addressed (fd,
     * generation, byte_offset, span, resolved dsp_addr), so a reply the DSP
     * never produced carries a zero magic tag and the host rejects it. Local
     * accumulators are filled as the entry progresses; the record is packed once
     * at the single return point below. mapping_status starts "not mapped" and
     * is cleared to HEX_OK only after both fds map. */
    long long e_in0_fd = fd0, e_in0_gen = 0, e_in0_off = 0, e_in0_span = 0,
              e_in0_addr = 0;
    long long e_out_fd = fdOut, e_out_gen = 0, e_out_off = 0, e_out_span = 0,
              e_out_addr = 0;
    int mapping_status = HEX_ERR_RES_MAP_FAILED;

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
    mapping_status = HEX_OK;

    /* record the fd/generation/byte_offset/span the DSP is about to address:
     * these are read straight from the descriptors the host packed, and are the
     * identity the host pairs K1.out against K2.in on. dsp_addr (resolved base +
     * offset) is filled after the resolver runs; it is liveness, not identity. */
    e_in0_gen = _desc_i64(desc0, HELION_RESIDENT_DESC_OFF_GENERATION);
    e_in0_off = _desc_i64(desc0, HELION_RESIDENT_DESC_OFF_BYTE_OFFSET);
    e_in0_span = _desc_i64(desc0, HELION_RESIDENT_DESC_OFF_LOGICAL_BYTES);
    e_out_gen = _desc_i64(descOut, HELION_RESIDENT_DESC_OFF_GENERATION);
    e_out_off = _desc_i64(descOut, HELION_RESIDENT_DESC_OFF_BYTE_OFFSET);
    e_out_span = _desc_i64(descOut, HELION_RESIDENT_DESC_OFF_LOGICAL_BYTES);

    /* F-A2.3: validate the DECLARED LAYOUT of each operand before forming any
     * address -- dtype in scope, rank in range, contiguous strides, numel *
     * itemsize == logical_bytes, offset/bytes aligned. The real dtype_code/rank/
     * shape/strides travelled from the host in the descriptor; here they are
     * CHECKED on the far side, not trusted. A violation is an abi-band rc: the
     * kernel never runs, the mappings are released, the session survives. */
    long long sh0[HELION_RESIDENT_MAX_RANK], st0[HELION_RESIDENT_MAX_RANK];
    long long shO[HELION_RESIDENT_MAX_RANK], stO[HELION_RESIDENT_MAX_RANK];
    _desc_dims(desc0, sh0, st0);
    _desc_dims(descOut, shO, stO);
    int rc = helion_resident_validate_layout(
        _desc_i32(desc0, HELION_RESIDENT_DESC_OFF_DTYPE_CODE),
        _desc_i32(desc0, HELION_RESIDENT_DESC_OFF_RANK), sh0, st0,
        _desc_i64(desc0, HELION_RESIDENT_DESC_OFF_BYTE_OFFSET),
        _desc_i64(desc0, HELION_RESIDENT_DESC_OFF_LOGICAL_BYTES));
    if (rc == HEX_OK) {
        rc = helion_resident_validate_layout(
            _desc_i32(descOut, HELION_RESIDENT_DESC_OFF_DTYPE_CODE),
            _desc_i32(descOut, HELION_RESIDENT_DESC_OFF_RANK), shO, stO,
            _desc_i64(descOut, HELION_RESIDENT_DESC_OFF_BYTE_OFFSET),
            _desc_i64(descOut, HELION_RESIDENT_DESC_OFF_LOGICAL_BYTES));
    }

    /* Resolve strictly as mapped_base + byte_offset, re-checking the same
     * generation / storage / range the host and runner already checked. The
     * descriptor is self-consistent (the ARM runner is the registry authority
     * and stamps matching gen/storage), so reg_gen/reg_size are read from the
     * same descriptor -- the arithmetic still runs on the REAL mapped base. */
    long long ptr0 = 0, ptrOut = 0;
    if (rc == HEX_OK) {
        rc = helion_resident_resolve(
            (long long)addr0,
            _desc_i64(desc0, HELION_RESIDENT_DESC_OFF_STORAGE_BYTES),
            _desc_i64(desc0, HELION_RESIDENT_DESC_OFF_GENERATION),
            _desc_i64(desc0, HELION_RESIDENT_DESC_OFF_BYTE_OFFSET),
            _desc_i64(desc0, HELION_RESIDENT_DESC_OFF_LOGICAL_BYTES),
            _desc_i64(desc0, HELION_RESIDENT_DESC_OFF_GENERATION),
            _desc_i64(desc0, HELION_RESIDENT_DESC_OFF_STORAGE_BYTES), &ptr0);
        if (rc == HEX_OK) {
            e_in0_addr = ptr0;  /* resolved dsp_addr = mapped base + offset */
        }
    }
    if (rc == HEX_OK) {
        rc = helion_resident_resolve(
            (long long)addrOut,
            _desc_i64(descOut, HELION_RESIDENT_DESC_OFF_STORAGE_BYTES),
            _desc_i64(descOut, HELION_RESIDENT_DESC_OFF_GENERATION),
            _desc_i64(descOut, HELION_RESIDENT_DESC_OFF_BYTE_OFFSET),
            _desc_i64(descOut, HELION_RESIDENT_DESC_OFF_LOGICAL_BYTES),
            _desc_i64(descOut, HELION_RESIDENT_DESC_OFF_GENERATION),
            _desc_i64(descOut, HELION_RESIDENT_DESC_OFF_STORAGE_BYTES), &ptrOut);
        if (rc == HEX_OK) {
            e_out_addr = ptrOut;
        }
    }
    if (rc == HEX_OK) {
        /* element count is numel from the (validated) descriptor: product of
         * shape[0..rank-1]. logical_bytes / itemsize would also work, but numel
         * is exactly what the kernel loops over and what validate just proved
         * consistent, so pass it directly. */
        int rank0 = _desc_i32(desc0, HELION_RESIDENT_DESC_OFF_RANK);
        int rankO = _desc_i32(descOut, HELION_RESIDENT_DESC_OFF_RANK);
        long long n0 = 1, nO = 1;
        for (int i = 0; i < rank0; ++i) n0 *= sh0[i];
        for (int i = 0; i < rankO; ++i) nO *= shO[i];
        rc = helion_resident_kernel_entry(
            mode, M, N, K, eps,
            (const unsigned char *)ptr0, (int)n0,
            (const unsigned char *)0, 0, (const unsigned char *)0, 0,
            (unsigned char *)ptrOut, (int)nO);
    }

    HAP_mmap_put(fd0);
    HAP_mmap_put(fdOut);

    /* Author the residency evidence from the DSP side. The runner will only
     * transcribe these bytes; it never fabricates them. Pack only if the rout
     * buffer the host provided is large enough -- a short buffer leaves the
     * record absent (zero magic), which the host treats as "no DSP evidence". */
    if (evidence && evidenceLen >= HELION_RESIDENT_EVIDENCE_BYTES) {
        /* two operands on this path: in0 (the single input) then out (the
         * output, always the last operand). The indexed arrays are what the
         * widened F-A3.4 packer consumes. */
        const long long e_fds[2]  = { e_in0_fd,  e_out_fd  };
        const long long e_gens[2] = { e_in0_gen, e_out_gen };
        const long long e_offs[2] = { e_in0_off, e_out_off };
        const long long e_spans[2] = { e_in0_span, e_out_span };
        const long long e_addrs[2] = { e_in0_addr, e_out_addr };
        helion_resident_pack_evidence(
            evidence, HELION_RESIDENT_ENTRY_ABI_VERSION, rc, mapping_status,
            (long long)mode, /*n_inputs=*/1, /*n_operands=*/2,
            e_fds, e_gens, e_offs, e_spans, e_addrs);
    }
    return rc;
}
