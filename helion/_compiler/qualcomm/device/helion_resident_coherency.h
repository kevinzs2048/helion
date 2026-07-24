/* Resident storage copy-coherency state machine (Phase F-A3.8).
 *
 * B's real-board F-B4.3 finding `persistent_mapping_copy_coherence_missing`
 * (SMOKE_FAIL, A-side): F-A3.7 fastrpc_mmap's a storage fd at buffer_alloc --
 * BEFORE buffer_copy_h2d writes the real bytes -- and both copy ops are a plain
 * host memcpy (b64_decode into rb.mem on H2D, b64_encode out of rb.mem on D2H)
 * with NO DSP cache maintenance. Under alloc-time mapping the DSP then reads a
 * stale/incoherent backing (F-A3.6 mapped at invoke, AFTER H2D, so it never hit
 * this). K1 pre_bias diverged; the final output was not bit-exact.
 *
 * The fix is an explicit per-storage consistency state machine that enforces
 * coherency at the copy boundaries -- NOT a per-invoke re-mmap (that would
 * regress the F-A3.7 perf win). The boundaries this machine enforces:
 *
 *   after H2D memcpy : host write visible to the device (host -> device)
 *   after DSP write  : mark device-side content updated (NO sync)
 *   before D2H read  : host sees latest DSP content (device -> host)
 *   K1 -> K2         : device-only; a device write only MARKS, never syncs
 *   alias view       : shares one storage state (keyed by fd)
 *
 * SDK BASIS (auditable, verified against the installed Hexagon SDK 6.5.0.0 --
 * NOT a bare msync/fence). There is NO host-side per-range cache-sync function
 * in this SDK: `rpcmem.h` exports only rpcmem_init/deinit/alloc/alloc2/
 * alloc_def/free/to_fd, and the ARM host RPC library libcdsprpc.so exports only
 * rpcmem_alloc/alloc2/free/to_fd + fastrpc_mmap -- no per-range host cache-sync
 * entry point is provided at all. The SDK further documents that a
 * persistent FASTRPC_MAP_FD mapping (what F-A3.7 holds across invokes) leaves
 * the "user responsible for maintenance of CPU and DSP caches for the buffer"
 * (remote.h, enum fastrpc_map_flags::FASTRPC_MAP_FD).
 *
 * The SDK-supported host mechanism to obtain coherency WITHOUT a per-call sync
 * is the allocation cache flag. The resident buffers held mapped across invokes
 * are therefore allocated
 *
 *     rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_FLAG_UNCACHED, size)
 *
 * (RPCMEM_FLAG_UNCACHED == 0, rpcmem.h). Uncached mapping means a host memcpy at
 * the H2D boundary bypasses the CPU cache and is immediately DSP-visible, and a
 * host read at the D2H boundary sees the latest DSP content -- coherency by
 * construction, which is exactly why the SDK offers no host per-range sync API
 * for such a buffer. (This is the "coherent/uncached rpcmem alloc mode" route:
 * the real alloc flag is recorded and the coherency semantics rest on the
 * documented uncached-mapping guarantee, not on any msync/fence.)
 *
 * This header is a PURE translation unit -- no fastrpc / rpcmem / DSP
 * dependency -- so the state machine is unit-testable off-board. runner.cpp
 * supplies two boundary hooks (one per direction); under the uncached alloc
 * each hook only VERIFIES that fd names a live backing (a missing backing is a
 * real fault) and is otherwise satisfied-by-construction -- there is no
 * per-range CPU-cache call to make. Each hook still receives the fd + the
 * ACTUAL [offset, span) of the copy so the machine records exactly the touched
 * range for the coherency ledger.
 *
 * Define HELION_RESIDENT_COHERENCY_IMPL in exactly one translation unit to emit
 * the function bodies; elsewhere the header is declarations only. The reject
 * band reuses the frozen HEX_ERR_RES_* codes (identity / unknown-fd / range) --
 * this header introduces NO new ABI error code.
 */
#ifndef HELION_RESIDENT_COHERENCY_H
#define HELION_RESIDENT_COHERENCY_H

#include "helion_hexagon_abi.h"  /* HEX_OK / HEX_ERR_RES_* */

#ifdef __cplusplus
extern "C" {
#endif

/* Distinct resident storages a session tracks for coherency at once -- matches
 * the mapping registry's capacity (weights + biases + a handful of activation /
 * output envelopes). */
#define HELION_RESIDENT_COHERENCY_MAX 64

/* Per-storage consistency state. `host_dirty` is set when the host has written
 * bytes not yet flushed to the device; `device_dirty` is set when the DSP has
 * written content not yet pulled back to the host. A storage that is neither
 * host_dirty nor device_dirty is coherent in both directions. */
typedef struct {
    long long fd;
    long long generation;
    long long storage_bytes;
    int host_dirty;
    int device_dirty;
} helion_resident_coherency_entry;

/* The per-session consistency table + the machine ledger B's copy-coherence
 * gate reads: n_h2d_sync (host->device flushes), n_d2h_sync (device->host
 * invalidations), n_device_marks (device writes marked), and the last synced
 * byte range in each direction. */
typedef struct {
    helion_resident_coherency_entry entries[HELION_RESIDENT_COHERENCY_MAX];
    int n_entries;
    long long n_h2d_sync;
    long long n_d2h_sync;
    long long n_device_marks;
    long long last_h2d_offset;
    long long last_h2d_span;
    long long last_d2h_offset;
    long long last_d2h_span;
} helion_resident_coherency;

/* Verify the coherency backing over [offset, offset+span) of storage `fd`.
 * Returns 0 when the boundary is satisfied, non-zero if `fd` has no live
 * backing (a real fault). Under the uncached resident allocation there is no
 * per-range CPU-cache call to issue: the runner binds one hook to the
 * host->device boundary and one to the device->host boundary, and each only
 * confirms the fd is mapped -- coherency itself is provided by the uncached
 * mapping. */
typedef int (*helion_resident_coherency_sync_fn)(void *ctx, long long fd,
                                                 long long offset,
                                                 long long span);

/* Zero the table (no sync). */
void helion_resident_coherency_init(helion_resident_coherency *c);

/* Index of the entry naming `fd`, or -1. */
int helion_resident_coherency_find(const helion_resident_coherency *c,
                                   long long fd);

/* Track a newly allocated resident storage. The entry starts coherent (neither
 * dirty). Re-registering the SAME (fd, generation, storage_bytes) is an
 * idempotent HIT (aliasing views of one allocation share the single entry). A
 * conflicting generation is HEX_ERR_RES_STALE_GEN, a conflicting storage size
 * HEX_ERR_RES_STORAGE_SKEW -- nothing is added. */
int helion_resident_coherency_register(helion_resident_coherency *c,
                                       long long fd, long long generation,
                                       long long storage_bytes);

/* Boundary: AFTER the host memcpy of an H2D copy. Confirm the host write over
 * [offset, span) is coherent toward the device via `flush_fn` (under the
 * uncached resident alloc this only verifies a live backing), then (on success)
 * clear host_dirty so the write is visible to the DSP. Returns
 * HEX_ERR_RES_UNKNOWN_FD if `fd` is untracked, HEX_ERR_RES_OOB if [offset,
 * offset+span) exceeds storage. A failed hook returns HEX_ERR_RES_MAP_FAILED
 * and leaves host_dirty set. Records the range + increments n_h2d_sync on
 * success. */
int helion_resident_coherency_note_h2d_write(
    helion_resident_coherency *c, long long fd, long long offset,
    long long span, helion_resident_coherency_sync_fn flush_fn, void *ctx);

/* Boundary: AFTER a successful DSP invoke that wrote `fd` (the output / an
 * in-place operand). Marks the storage device_dirty. Does NO sync -- the
 * K1->K2 hand-off keeps the buffer device-resident; only a later D2H read pulls
 * it back. Returns HEX_ERR_RES_UNKNOWN_FD if untracked. */
int helion_resident_coherency_note_device_write(helion_resident_coherency *c,
                                                long long fd);

/* Boundary: BEFORE the host memcpy of a D2H copy. If the storage is
 * device_dirty, confirm the device->host boundary over the read [offset, span)
 * via `invalidate_fn` (under the uncached resident alloc this only verifies a
 * live backing; the host already sees the latest DSP content) and (on success)
 * clear device_dirty; if it is NOT device_dirty there is nothing to pull back
 * and the hook does not fire. Returns HEX_ERR_RES_UNKNOWN_FD if untracked,
 * HEX_ERR_RES_OOB if the range exceeds storage, HEX_ERR_RES_MAP_FAILED
 * (device_dirty left set) on a failed hook. Records the range + increments
 * n_d2h_sync when it fires. */
int helion_resident_coherency_note_d2h_read(
    helion_resident_coherency *c, long long fd, long long offset,
    long long span, helion_resident_coherency_sync_fn invalidate_fn,
    void *ctx);

/* Drop the entry for `fd` (buffer_release). Returns HEX_ERR_RES_UNKNOWN_FD if
 * `fd` was never tracked (never a silent no-op). */
int helion_resident_coherency_release(helion_resident_coherency *c,
                                      long long fd);

/* Clear the whole table (context_reset / close). */
void helion_resident_coherency_reset(helion_resident_coherency *c);

#ifdef HELION_RESIDENT_COHERENCY_IMPL

void helion_resident_coherency_init(helion_resident_coherency *c) {
    int i;
    for (i = 0; i < HELION_RESIDENT_COHERENCY_MAX; ++i) {
        c->entries[i].fd = 0;
        c->entries[i].generation = 0;
        c->entries[i].storage_bytes = 0;
        c->entries[i].host_dirty = 0;
        c->entries[i].device_dirty = 0;
    }
    c->n_entries = 0;
    c->n_h2d_sync = 0;
    c->n_d2h_sync = 0;
    c->n_device_marks = 0;
    c->last_h2d_offset = 0;
    c->last_h2d_span = 0;
    c->last_d2h_offset = 0;
    c->last_d2h_span = 0;
}

int helion_resident_coherency_find(const helion_resident_coherency *c,
                                   long long fd) {
    int i;
    for (i = 0; i < c->n_entries; ++i) {
        if (c->entries[i].fd == fd) return i;
    }
    return -1;
}

/* [offset, offset+span) must lie within [0, storage_bytes). */
static int helion_resident_coherency_range_ok(
    const helion_resident_coherency_entry *e, long long offset,
    long long span) {
    if (offset < 0 || span < 0) return 0;
    if (offset + span > e->storage_bytes) return 0;
    return 1;
}

int helion_resident_coherency_register(helion_resident_coherency *c,
                                       long long fd, long long generation,
                                       long long storage_bytes) {
    int idx = helion_resident_coherency_find(c, fd);
    if (idx >= 0) {
        /* Aliasing view of an already-tracked storage: the identity must
         * agree, and it shares the single entry (no second entry). */
        if (c->entries[idx].generation != generation)
            return HEX_ERR_RES_STALE_GEN;
        if (c->entries[idx].storage_bytes != storage_bytes)
            return HEX_ERR_RES_STORAGE_SKEW;
        return HEX_OK;
    }
    if (c->n_entries >= HELION_RESIDENT_COHERENCY_MAX) return HEX_ERR_RES_OOB;
    {
        helion_resident_coherency_entry *e = &c->entries[c->n_entries];
        e->fd = fd;
        e->generation = generation;
        e->storage_bytes = storage_bytes;
        e->host_dirty = 0;
        e->device_dirty = 0;
    }
    ++c->n_entries;
    return HEX_OK;
}

int helion_resident_coherency_note_h2d_write(
    helion_resident_coherency *c, long long fd, long long offset,
    long long span, helion_resident_coherency_sync_fn flush_fn, void *ctx) {
    int idx = helion_resident_coherency_find(c, fd);
    if (idx < 0) return HEX_ERR_RES_UNKNOWN_FD;
    if (!helion_resident_coherency_range_ok(&c->entries[idx], offset, span))
        return HEX_ERR_RES_OOB;
    /* The host just wrote [offset, span): until the flush lands it is host
     * content the DSP cannot yet see. */
    c->entries[idx].host_dirty = 1;
    if (flush_fn(ctx, fd, offset, span) != 0) {
        /* flush failed: the write is NOT visible to the DSP -- keep host_dirty
         * so the caller aborts rather than run a kernel against stale backing. */
        return HEX_ERR_RES_MAP_FAILED;
    }
    c->entries[idx].host_dirty = 0;
    ++c->n_h2d_sync;
    c->last_h2d_offset = offset;
    c->last_h2d_span = span;
    return HEX_OK;
}

int helion_resident_coherency_note_device_write(helion_resident_coherency *c,
                                                long long fd) {
    int idx = helion_resident_coherency_find(c, fd);
    if (idx < 0) return HEX_ERR_RES_UNKNOWN_FD;
    /* The DSP wrote this storage. Mark it -- do NOT sync: a K1->K2 hand-off
     * keeps the buffer device-resident; only a subsequent D2H read pulls it
     * back to the host. */
    c->entries[idx].device_dirty = 1;
    ++c->n_device_marks;
    return HEX_OK;
}

int helion_resident_coherency_note_d2h_read(
    helion_resident_coherency *c, long long fd, long long offset,
    long long span, helion_resident_coherency_sync_fn invalidate_fn,
    void *ctx) {
    int idx = helion_resident_coherency_find(c, fd);
    if (idx < 0) return HEX_ERR_RES_UNKNOWN_FD;
    if (!helion_resident_coherency_range_ok(&c->entries[idx], offset, span))
        return HEX_ERR_RES_OOB;
    if (!c->entries[idx].device_dirty) {
        /* Nothing the device wrote is pending: the host copy is already the
         * latest. A spurious invalidate would be wasted maintenance. */
        return HEX_OK;
    }
    if (invalidate_fn(ctx, fd, offset, span) != 0) {
        /* invalidate failed: the host may still see stale content -- keep
         * device_dirty so the caller aborts rather than emit stale bytes. */
        return HEX_ERR_RES_MAP_FAILED;
    }
    c->entries[idx].device_dirty = 0;
    ++c->n_d2h_sync;
    c->last_d2h_offset = offset;
    c->last_d2h_span = span;
    return HEX_OK;
}

int helion_resident_coherency_release(helion_resident_coherency *c,
                                      long long fd) {
    int idx = helion_resident_coherency_find(c, fd);
    if (idx < 0) return HEX_ERR_RES_UNKNOWN_FD;
    c->entries[idx] = c->entries[c->n_entries - 1];
    --c->n_entries;
    return HEX_OK;
}

void helion_resident_coherency_reset(helion_resident_coherency *c) {
    c->n_entries = 0;
}

#endif /* HELION_RESIDENT_COHERENCY_IMPL */

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif /* HELION_RESIDENT_COHERENCY_H */
