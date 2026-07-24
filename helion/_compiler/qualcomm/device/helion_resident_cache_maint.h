/* Resident DSP-side cache maintenance (Phase F-A3.9, mechanism "K3").
 *
 * B's real-board C1-C6 silicon matrix is the deciding evidence: neither the map
 * ORDER (F-A3.7: map at buffer_alloc vs at invoke) nor the allocation cache
 * FLAG (F-A3.8: RPCMEM_FLAG_UNCACHED) is a SUFFICIENT condition for K1
 * bit-exactness -- the uncached alloc was live on silicon yet K1 pre_bias was
 * still non-deterministic. The only fully-passing mechanism is DSP-side cache
 * maintenance in the resident invoke path:
 *
 *   before the kernel READS an input : invalidate DCache over its range
 *   after  the kernel WRITES output  : flush/writeback DCache over its range
 *
 * so the DSP core observes the freshly-copied host bytes (invalidate drops any
 * stale cached lines before the read) and the host observes the freshly-written
 * DSP bytes (flush writes the DSP's dirty lines back before readback / before a
 * K1->K2 hand-off consumes the output by reference).
 *
 * SDK BASIS (auditable, verified against the installed Hexagon SDK 6.5.0.0, v73
 * target). The DSP-side primitive is
 *
 *     int qurt_mem_cache_clean(qurt_addr_t addr, qurt_size_t size,
 *                              qurt_mem_cache_op_t op, qurt_mem_cache_type_t type)
 *
 * (rtos/qurt/computev73/include/qurt/qurt_memory.h). The ops (qurt_types.h) are
 * QURT_MEM_CACHE_INVALIDATE (before read), QURT_MEM_CACHE_FLUSH (after write),
 * QURT_MEM_CACHE_FLUSH_INVALIDATE; the type is QURT_MEM_DCACHE. There is NO
 * host-side per-range cache-sync API in this SDK (rpcmem.h / remote.h expose
 * none), so the maintenance MUST run on the DSP -- and the F-A3.8 uncached flag
 * is NOT relied on as a correctness proof here.
 *
 * This header is a PURE translation unit -- no fastrpc / rpcmem / qurt / DSP
 * dependency -- so the range aggregation, cache-line alignment and strict
 * op-ordering are unit-testable off-board. The skel wrapper binds ONE op hook
 *
 *     int op_fn(void *ctx, long long addr, long long size, int op)
 *
 * to qurt_mem_cache_clean(addr, size, <op>, QURT_MEM_DCACHE) at the board seam,
 * and calls this layer at two seams around the dispatch: invalidate the inputs
 * just before helion_resident_kernel_entry, flush the output just after it
 * returns HEX_OK (before the mapping is torn down / the next kernel runs). The
 * op codes below are header-local and stable; the DSP seam translates them to
 * the QURT_MEM_CACHE_* enum. The cache-line size is a runtime parameter (queried
 * on the board via QURT_SYSENV_L2_CACHE_LINE_SIZE; pinned at 64 for this v73
 * target) so the alignment is not baked in.
 *
 * A maintenance-op failure is a distinct outcome from a mapping failure: it
 * returns HEX_ERR_RES_CACHE_MAINT (1111, resident-only 1100 band, so legacy
 * identity is untouched) and NEVER HEX_OK -- the caller must abort the invoke
 * rather than report a kernel result that was computed against, or left in, an
 * incoherent cache. The wire layout (112B descriptor / 192B evidence) is
 * unchanged: resident ABI stays v3.
 *
 * The ledger counts DSP cache ops (n_invalidate / n_flush). These are DSP-side
 * maintenance, deliberately a SEPARATE ledger from the F-A3.8 host<->device sync
 * ledger -- a DSP invalidate/flush is NOT a host sync and must not be conflated
 * with one.
 *
 * Define HELION_RESIDENT_CACHE_MAINT_IMPL in exactly one translation unit to
 * emit the function bodies; elsewhere the header is declarations only.
 */
#ifndef HELION_RESIDENT_CACHE_MAINT_H
#define HELION_RESIDENT_CACHE_MAINT_H

#include "helion_hexagon_abi.h"  /* HEX_OK / HEX_ERR_RES_OOB / HEX_ERR_RES_CACHE_MAINT */

#ifdef __cplusplus
extern "C" {
#endif

/* Header-local cache-op codes. The DSP seam maps these to the QURT_MEM_CACHE_*
 * enum; off-board tests read them directly. */
#define HELION_RESIDENT_CACHE_OP_INVALIDATE       1
#define HELION_RESIDENT_CACHE_OP_FLUSH            2
#define HELION_RESIDENT_CACHE_OP_FLUSH_INVALIDATE 3

/* Distinct cache-maint ops recorded per invoke: a handful of input windows plus
 * one output window fit comfortably. */
#define HELION_RESIDENT_CACHE_LEDGER_MAX 16

/* One operand range to maintain. `addr` is the resolved DSP address (mapped
 * base + byte_offset) the op runs over; `byte_offset` + `span` + `storage_bytes`
 * are the logical placement used for the OOB check and range merge. Two ranges
 * with the same `fd` are aliasing views of ONE storage and merge into a single
 * maintained window; distinct fds never cross-merge. */
typedef struct {
    long long fd;
    long long addr;
    long long byte_offset;
    long long span;
    long long storage_bytes;
} helion_resident_cache_range;

/* One issued op, as actually maintained after cache-line alignment. */
typedef struct {
    int op;
    long long addr;
    long long size;
} helion_resident_cache_ledger_entry;

/* The DSP cache-maint ledger B's gate reads: every issued op in order plus the
 * invalidate / flush counts. Separate from the F-A3.8 host<->device ledger. */
typedef struct {
    helion_resident_cache_ledger_entry entries[HELION_RESIDENT_CACHE_LEDGER_MAX];
    int n;
    long long n_invalidate;
    long long n_flush;
} helion_resident_cache_ledger;

/* The single op hook the skel binds to qurt_mem_cache_clean(addr, size, <op>,
 * QURT_MEM_DCACHE). Returns 0 on success, non-zero on a failed maintenance op. */
typedef int (*helion_resident_cache_op_fn)(void *ctx, long long addr,
                                           long long size, int op);

/* Zero the ledger. */
void helion_resident_cache_ledger_init(helion_resident_cache_ledger *l);

/* INPUT seam: invalidate the DCache over every input range BEFORE the kernel
 * reads it. Ranges sharing an `fd` merge into one 64B-aligned (`line`-aligned)
 * INVALIDATE window; distinct fds stay separate. `line` is the cache-line size
 * (>0). Every range's [byte_offset, byte_offset+span) must lie within [0,
 * storage_bytes); any OOB or negative span returns HEX_ERR_RES_OOB with NO op
 * issued. Issues ops in first-seen fd order; a hook failure stops immediately
 * and returns HEX_ERR_RES_CACHE_MAINT. On full success returns HEX_OK and every
 * issued op is an INVALIDATE (never a flush). */
int helion_resident_cache_invalidate_inputs(
    const helion_resident_cache_range *ranges, int n, long long line,
    helion_resident_cache_op_fn op_fn, void *ctx,
    helion_resident_cache_ledger *l);

/* OUTPUT seam: flush/writeback the DCache over the output range AFTER the kernel
 * wrote it and returned HEX_OK. One `fd`; [byte_offset, byte_offset+span) must
 * lie within [0, storage_bytes) (else HEX_ERR_RES_OOB, no op). The maintained
 * window is `line`-aligned. A hook failure returns HEX_ERR_RES_CACHE_MAINT; on
 * success returns HEX_OK and the issued op is a FLUSH (never an invalidate). */
int helion_resident_cache_flush_output(
    long long fd, long long addr, long long byte_offset, long long span,
    long long storage_bytes, long long line, helion_resident_cache_op_fn op_fn,
    void *ctx, helion_resident_cache_ledger *l);

#ifdef HELION_RESIDENT_CACHE_MAINT_IMPL

void helion_resident_cache_ledger_init(helion_resident_cache_ledger *l) {
    int i;
    for (i = 0; i < HELION_RESIDENT_CACHE_LEDGER_MAX; ++i) {
        l->entries[i].op = 0;
        l->entries[i].addr = 0;
        l->entries[i].size = 0;
    }
    l->n = 0;
    l->n_invalidate = 0;
    l->n_flush = 0;
}

/* [byte_offset, byte_offset+span) within [0, storage_bytes), span >= 0. */
static int helion_resident_cache_range_ok(long long byte_offset, long long span,
                                          long long storage_bytes) {
    if (byte_offset < 0 || span < 0) return 0;
    if (byte_offset + span > storage_bytes) return 0;
    return 1;
}

/* Round [addr, addr+span) OUT to `line` multiples: start floored, end ceiled. */
static void helion_resident_cache_align(long long addr, long long span,
                                        long long line, long long *out_addr,
                                        long long *out_size) {
    long long start = (addr / line) * line;
    long long end = ((addr + span + line - 1) / line) * line;
    *out_addr = start;
    *out_size = end - start;
}

/* Issue one op through the hook and, on success, record it in the ledger.
 * Returns the hook's status (0 == success). */
static int helion_resident_cache_issue(helion_resident_cache_ledger *l, int op,
                                       long long addr, long long size,
                                       helion_resident_cache_op_fn op_fn,
                                       void *ctx) {
    int rc = op_fn(ctx, addr, size, op);
    if (rc != 0) return rc;
    if (l->n < HELION_RESIDENT_CACHE_LEDGER_MAX) {
        l->entries[l->n].op = op;
        l->entries[l->n].addr = addr;
        l->entries[l->n].size = size;
        ++l->n;
    }
    if (op == HELION_RESIDENT_CACHE_OP_INVALIDATE) ++l->n_invalidate;
    else if (op == HELION_RESIDENT_CACHE_OP_FLUSH) ++l->n_flush;
    return 0;
}

int helion_resident_cache_invalidate_inputs(
    const helion_resident_cache_range *ranges, int n, long long line,
    helion_resident_cache_op_fn op_fn, void *ctx,
    helion_resident_cache_ledger *l) {
    if (line <= 0) return HEX_ERR_RES_CACHE_MAINT;
    /* Pass 1: validate every range before issuing ANY op, so an OOB input
     * leaves the cache untouched rather than half-maintained. */
    {
        int i;
        for (i = 0; i < n; ++i) {
            if (!helion_resident_cache_range_ok(ranges[i].byte_offset,
                                                ranges[i].span,
                                                ranges[i].storage_bytes))
                return HEX_ERR_RES_OOB;
        }
    }
    /* Pass 2: merge by fd (first-seen order preserved) into [min_addr, max_end)
     * windows -- aliasing views of one storage become a single invalidate. */
    {
        long long fds[HELION_RESIDENT_CACHE_LEDGER_MAX];
        long long lo[HELION_RESIDENT_CACHE_LEDGER_MAX];
        long long hi[HELION_RESIDENT_CACHE_LEDGER_MAX];
        int n_groups = 0;
        int i, g;
        for (i = 0; i < n; ++i) {
            long long a = ranges[i].addr;
            long long e = ranges[i].addr + ranges[i].span;
            int found = -1;
            for (g = 0; g < n_groups; ++g) {
                if (fds[g] == ranges[i].fd) { found = g; break; }
            }
            if (found < 0) {
                if (n_groups >= HELION_RESIDENT_CACHE_LEDGER_MAX)
                    return HEX_ERR_RES_CACHE_MAINT;
                fds[n_groups] = ranges[i].fd;
                lo[n_groups] = a;
                hi[n_groups] = e;
                ++n_groups;
            } else {
                if (a < lo[found]) lo[found] = a;
                if (e > hi[found]) hi[found] = e;
            }
        }
        /* Pass 3: one aligned INVALIDATE per merged group, in order. */
        for (g = 0; g < n_groups; ++g) {
            long long aaddr, asize;
            helion_resident_cache_align(lo[g], hi[g] - lo[g], line, &aaddr,
                                        &asize);
            if (helion_resident_cache_issue(
                    l, HELION_RESIDENT_CACHE_OP_INVALIDATE, aaddr, asize, op_fn,
                    ctx) != 0)
                return HEX_ERR_RES_CACHE_MAINT;
        }
    }
    return HEX_OK;
}

int helion_resident_cache_flush_output(
    long long fd, long long addr, long long byte_offset, long long span,
    long long storage_bytes, long long line, helion_resident_cache_op_fn op_fn,
    void *ctx, helion_resident_cache_ledger *l) {
    (void)fd;  /* one storage: fd names it for the caller, not used here */
    if (line <= 0) return HEX_ERR_RES_CACHE_MAINT;
    if (!helion_resident_cache_range_ok(byte_offset, span, storage_bytes))
        return HEX_ERR_RES_OOB;
    {
        long long aaddr, asize;
        helion_resident_cache_align(addr, span, line, &aaddr, &asize);
        if (helion_resident_cache_issue(l, HELION_RESIDENT_CACHE_OP_FLUSH,
                                        aaddr, asize, op_fn, ctx) != 0)
            return HEX_ERR_RES_CACHE_MAINT;
    }
    return HEX_OK;
}

#endif /* HELION_RESIDENT_CACHE_MAINT_IMPL */

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif /* HELION_RESIDENT_CACHE_MAINT_H */
