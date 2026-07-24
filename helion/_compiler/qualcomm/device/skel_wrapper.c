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

/* F-A3.9: DSP-side cache maintenance (K3). B's C1-C6 silicon matrix proved that
 * neither the map ORDER (F-A3.7) nor the uncached alloc FLAG (F-A3.8) is a
 * sufficient condition for K1 bit-exactness; the only fully-passing mechanism is
 * to invalidate the DCache over each input range before the kernel reads it and
 * flush the DCache over the output range after it writes. The maintenance LAYER
 * (range merge by fd + 64B cache-line alignment + strict input-invalidate ->
 * output-flush ordering) is pure C and compiled everywhere; only the op HOOK
 * that reaches the DSP primitive is board-only. */
#define HELION_RESIDENT_CACHE_MAINT_IMPL
#include "helion_resident_cache_maint.h"

/* DCache maintenance alignment on this v73 target: QURT_SYSENV_L2_CACHE_LINE_SIZE
 * is 64 bytes (queried at runtime on the board; pinned here per the work order). */
#define HELION_RESIDENT_CACHE_LINE 64

#ifdef __hexagon__
/* On the DSP the op hook is the SDK-official primitive qurt_mem_cache_clean over
 * QURT_MEM_DCACHE (Hexagon SDK 6.5.0.0, rtos/qurt/compute<arch>/include/qurt).
 * We include qurt_memory.h directly rather than the umbrella qurt.h: it is the
 * one header that declares qurt_mem_cache_clean + the qurt_mem_cache_op_t/type
 * enums, and it pulls only qurt_error.h/qurt_types.h/stddef.h (all resolved by
 * the single QURT -I), so the resident skel does not drag in the 40+ unrelated
 * qurt_* headers the umbrella carries. There is NO host per-range cache-sync
 * API in this SDK, so the maintenance runs here on the DSP; the F-A3.8 uncached
 * flag is not relied on as a correctness proof. */
#include <qurt_memory.h>
static int helion_resident_dcache_op(void *ctx, long long addr, long long size,
                                     int op) {
    (void)ctx;
    qurt_mem_cache_op_t qop =
        (op == HELION_RESIDENT_CACHE_OP_INVALIDATE) ? QURT_MEM_CACHE_INVALIDATE
      : (op == HELION_RESIDENT_CACHE_OP_FLUSH)      ? QURT_MEM_CACHE_FLUSH
                                                    : QURT_MEM_CACHE_FLUSH_INVALIDATE;
    return qurt_mem_cache_clean((qurt_addr_t)addr, (qurt_size_t)size, qop,
                                QURT_MEM_DCACHE);
}
#else
/* Off-board (host unit builds): there is no DSP cache to maintain, so the op is
 * a success no-op. This exercises the pure-C ordering/merge/alignment logic
 * without a QURT dependency and leaves numeric results unperturbed. */
static int helion_resident_dcache_op(void *ctx, long long addr, long long size,
                                     int op) {
    (void)ctx; (void)addr; (void)size; (void)op;
    return 0;
}
#endif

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

    /* F-A3.4c: the resident entry now threads EVERY present input, not just
     * in0. K1 (mode 513) arrives with three inputs (activation, packed blob,
     * qparam); K2 (mode 514) with two (resident pre-bias, resident bias); the
     * F-A1 scalar modes with one. Inputs are dense from index 0 -- an absent
     * slot arrives as fd = -1 with a null descriptor (the runner no longer
     * fills placeholders past the real operand count). */
    const int in_fds[3] = { fd0, fd1, fd2 };
    const unsigned char *const in_descs[3] = { desc0, desc1, desc2 };
    const int in_desc_lens[3] = { desc0Len, desc1Len, desc2Len };

    /* F-A2.3 item 2: the DSP -- not the runner -- authors the residency record.
     * We stamp it from the values THIS function actually addressed (fd,
     * generation, byte_offset, span, resolved dsp_addr), so a reply the DSP
     * never produced carries a zero magic tag and the host rejects it. The
     * indexed accumulators hold [inputs..., out]; the record is packed once at
     * the single return point below. mapping_status starts "not mapped" and is
     * cleared to HEX_OK only after every present fd maps. */
    long long e_fds[HELION_RESIDENT_EVIDENCE_MAX_OPERANDS];
    long long e_gens[HELION_RESIDENT_EVIDENCE_MAX_OPERANDS];
    long long e_offs[HELION_RESIDENT_EVIDENCE_MAX_OPERANDS];
    long long e_spans[HELION_RESIDENT_EVIDENCE_MAX_OPERANDS];
    long long e_addrs[HELION_RESIDENT_EVIDENCE_MAX_OPERANDS];
    for (int i = 0; i < HELION_RESIDENT_EVIDENCE_MAX_OPERANDS; ++i) {
        e_fds[i] = -1; e_gens[i] = 0; e_offs[i] = 0; e_spans[i] = 0;
        e_addrs[i] = 0;
    }
    int mapping_status = HEX_ERR_RES_MAP_FAILED;

    if (abi_version != HELION_RESIDENT_ENTRY_ABI_VERSION) {
        return HEX_ERR_ABI_VERSION;
    }

    /* Count the dense input operands. An input is present when its fd is valid
     * and its descriptor is long enough to parse; the first absent slot ends
     * the list (in1/in2 are never sparse on this ABI). */
    int n_inputs = 0;
    for (int i = 0; i < 3; ++i) {
        if (in_fds[i] >= 0 && in_descs[i] &&
            in_desc_lens[i] >= HELION_RESIDENT_OPERAND_DESC_BYTES) {
            n_inputs = i + 1;
        } else {
            break;
        }
    }
    if (n_inputs < 1 || descOutLen < HELION_RESIDENT_OPERAND_DESC_BYTES) {
        return HEX_ERR_IN_TOO_SHORT;
    }
    int n_operands = n_inputs + 1;  /* inputs..., then out (the last operand) */

    /* Map every present input fd (+ the output) on the DSP. On any failure we
     * release the mappings taken so far and fail loud -- a partially mapped
     * operand set must never reach the kernel. */
    void *in_addr[3] = { 0, 0, 0 };
    for (int i = 0; i < n_inputs; ++i) {
        uint64 phys = 0;
        if (HAP_mmap_get(in_fds[i], &in_addr[i], &phys) != 0) {
            for (int j = 0; j < i; ++j) HAP_mmap_put(in_fds[j]);
            return HEX_ERR_RES_MAP_FAILED;
        }
    }
    void *addrOut = 0;
    uint64 physOut = 0;
    if (HAP_mmap_get(fdOut, &addrOut, &physOut) != 0) {
        for (int j = 0; j < n_inputs; ++j) HAP_mmap_put(in_fds[j]);
        return HEX_ERR_RES_MAP_FAILED;
    }
    mapping_status = HEX_OK;

    /* Record identity (fd/generation/byte_offset/span) for each input and the
     * output straight from the descriptors the host packed; these are the
     * identity the host pairs K1.out against K2.in on. dsp_addr (resolved base
     * + offset) is filled after the resolver runs -- it is liveness, not
     * identity. Output identity lands in the LAST operand slot. */
    for (int i = 0; i < n_inputs; ++i) {
        e_fds[i]  = in_fds[i];
        e_gens[i] = _desc_i64(in_descs[i], HELION_RESIDENT_DESC_OFF_GENERATION);
        e_offs[i] = _desc_i64(in_descs[i], HELION_RESIDENT_DESC_OFF_BYTE_OFFSET);
        e_spans[i] =
            _desc_i64(in_descs[i], HELION_RESIDENT_DESC_OFF_LOGICAL_BYTES);
    }
    e_fds[n_inputs]  = fdOut;
    e_gens[n_inputs] = _desc_i64(descOut, HELION_RESIDENT_DESC_OFF_GENERATION);
    e_offs[n_inputs] = _desc_i64(descOut, HELION_RESIDENT_DESC_OFF_BYTE_OFFSET);
    e_spans[n_inputs] =
        _desc_i64(descOut, HELION_RESIDENT_DESC_OFF_LOGICAL_BYTES);

    /* F-A2.3: validate the DECLARED LAYOUT of each operand before forming any
     * address -- dtype in scope, rank in range, contiguous strides, numel *
     * itemsize == logical_bytes, offset/bytes aligned. The real dtype_code/rank/
     * shape/strides travelled from the host in the descriptor; here they are
     * CHECKED on the far side, not trusted. A violation is an abi-band rc: the
     * kernel never runs, the mappings are released, the session survives. Each
     * input is resolved strictly as mapped_base + byte_offset and its numel is
     * the product of shape[0..rank-1] -- exactly what the kernel loops over. */
    int rc = HEX_OK;
    long long in_ptr[3] = { 0, 0, 0 };
    long long in_numel[3] = { 0, 0, 0 };
    for (int i = 0; i < n_inputs && rc == HEX_OK; ++i) {
        long long sh[HELION_RESIDENT_MAX_RANK], st[HELION_RESIDENT_MAX_RANK];
        _desc_dims(in_descs[i], sh, st);
        rc = helion_resident_validate_layout(
            _desc_i32(in_descs[i], HELION_RESIDENT_DESC_OFF_DTYPE_CODE),
            _desc_i32(in_descs[i], HELION_RESIDENT_DESC_OFF_RANK), sh, st,
            _desc_i64(in_descs[i], HELION_RESIDENT_DESC_OFF_BYTE_OFFSET),
            _desc_i64(in_descs[i], HELION_RESIDENT_DESC_OFF_LOGICAL_BYTES));
        if (rc == HEX_OK) {
            rc = helion_resident_resolve(
                (long long)in_addr[i],
                _desc_i64(in_descs[i], HELION_RESIDENT_DESC_OFF_STORAGE_BYTES),
                _desc_i64(in_descs[i], HELION_RESIDENT_DESC_OFF_GENERATION),
                _desc_i64(in_descs[i], HELION_RESIDENT_DESC_OFF_BYTE_OFFSET),
                _desc_i64(in_descs[i], HELION_RESIDENT_DESC_OFF_LOGICAL_BYTES),
                _desc_i64(in_descs[i], HELION_RESIDENT_DESC_OFF_GENERATION),
                _desc_i64(in_descs[i], HELION_RESIDENT_DESC_OFF_STORAGE_BYTES),
                &in_ptr[i]);
        }
        if (rc == HEX_OK) {
            int rank = _desc_i32(in_descs[i], HELION_RESIDENT_DESC_OFF_RANK);
            long long numel = 1;
            for (int d = 0; d < rank; ++d) numel *= sh[d];
            in_numel[i] = numel;
            e_addrs[i] = in_ptr[i];  /* resolved dsp_addr = base + offset */
        }
    }

    long long ptrOut = 0, nO = 1;
    if (rc == HEX_OK) {
        long long shO[HELION_RESIDENT_MAX_RANK], stO[HELION_RESIDENT_MAX_RANK];
        _desc_dims(descOut, shO, stO);
        rc = helion_resident_validate_layout(
            _desc_i32(descOut, HELION_RESIDENT_DESC_OFF_DTYPE_CODE),
            _desc_i32(descOut, HELION_RESIDENT_DESC_OFF_RANK), shO, stO,
            _desc_i64(descOut, HELION_RESIDENT_DESC_OFF_BYTE_OFFSET),
            _desc_i64(descOut, HELION_RESIDENT_DESC_OFF_LOGICAL_BYTES));
        if (rc == HEX_OK) {
            rc = helion_resident_resolve(
                (long long)addrOut,
                _desc_i64(descOut, HELION_RESIDENT_DESC_OFF_STORAGE_BYTES),
                _desc_i64(descOut, HELION_RESIDENT_DESC_OFF_GENERATION),
                _desc_i64(descOut, HELION_RESIDENT_DESC_OFF_BYTE_OFFSET),
                _desc_i64(descOut, HELION_RESIDENT_DESC_OFF_LOGICAL_BYTES),
                _desc_i64(descOut, HELION_RESIDENT_DESC_OFF_GENERATION),
                _desc_i64(descOut, HELION_RESIDENT_DESC_OFF_STORAGE_BYTES),
                &ptrOut);
        }
        if (rc == HEX_OK) {
            int rankO = _desc_i32(descOut, HELION_RESIDENT_DESC_OFF_RANK);
            for (int d = 0; d < rankO; ++d) nO *= shO[d];
            e_addrs[n_inputs] = ptrOut;
        }
    }

    if (rc == HEX_OK) {
        /* F-A3.9 INPUT seam: before the kernel reads, invalidate the DCache
         * over every input range so the DSP core observes the freshly-copied
         * host bytes rather than a stale cached line. Ranges sharing an fd (the
         * act + qparam sub-ranges of the 776B envelope) merge into a single
         * 64B-aligned invalidate; distinct fds stay separate. A maintenance
         * failure is HEX_ERR_RES_CACHE_MAINT -- the kernel does NOT run. */
        helion_resident_cache_ledger cache_ledger;
        helion_resident_cache_ledger_init(&cache_ledger);
        helion_resident_cache_range in_ranges[3];
        for (int i = 0; i < n_inputs; ++i) {
            in_ranges[i].fd = in_fds[i];
            in_ranges[i].addr = in_ptr[i];
            in_ranges[i].byte_offset =
                _desc_i64(in_descs[i], HELION_RESIDENT_DESC_OFF_BYTE_OFFSET);
            in_ranges[i].span =
                _desc_i64(in_descs[i], HELION_RESIDENT_DESC_OFF_LOGICAL_BYTES);
            in_ranges[i].storage_bytes =
                _desc_i64(in_descs[i], HELION_RESIDENT_DESC_OFF_STORAGE_BYTES);
        }
        rc = helion_resident_cache_invalidate_inputs(
            in_ranges, n_inputs, HELION_RESIDENT_CACHE_LINE,
            helion_resident_dcache_op, 0, &cache_ledger);

        if (rc == HEX_OK) {
            /* Pass every resolved input pointer + its descriptor numel into the
             * dispatcher. Absent inputs stay null/0 -- the scalar modes read
             * only in0, the Q8 modes read all three. */
            rc = helion_resident_kernel_entry(
                mode, M, N, K, eps,
                (const unsigned char *)in_ptr[0], (int)in_numel[0],
                (const unsigned char *)in_ptr[1], (int)in_numel[1],
                (const unsigned char *)in_ptr[2], (int)in_numel[2],
                (unsigned char *)ptrOut, (int)nO);
        }

        if (rc == HEX_OK) {
            /* F-A3.9 OUTPUT seam: after the kernel wrote the output, flush the
             * DCache over its range so the host readback (and a K1->K2 hand-off
             * that consumes the output by reference) sees the DSP's writes. */
            rc = helion_resident_cache_flush_output(
                fdOut, ptrOut,
                _desc_i64(descOut, HELION_RESIDENT_DESC_OFF_BYTE_OFFSET),
                _desc_i64(descOut, HELION_RESIDENT_DESC_OFF_LOGICAL_BYTES),
                _desc_i64(descOut, HELION_RESIDENT_DESC_OFF_STORAGE_BYTES),
                HELION_RESIDENT_CACHE_LINE, helion_resident_dcache_op, 0,
                &cache_ledger);
        }
    }

    for (int i = 0; i < n_inputs; ++i) HAP_mmap_put(in_fds[i]);
    HAP_mmap_put(fdOut);

    /* Author the residency evidence from the DSP side. The runner will only
     * transcribe these bytes; it never fabricates them. Pack only if the
     * evidence buffer the host provided is large enough -- a short buffer
     * leaves the record absent (zero magic), read by the host as "no DSP
     * evidence". The output is always the last operand. */
    if (evidence && evidenceLen >= HELION_RESIDENT_EVIDENCE_BYTES) {
        helion_resident_pack_evidence(
            evidence, HELION_RESIDENT_ENTRY_ABI_VERSION, rc, mapping_status,
            (long long)mode, n_inputs, n_operands,
            e_fds, e_gens, e_offs, e_spans, e_addrs);
    }
    return rc;
}
