/* Persistent resident FD mapping registry (Phase F-A3.7).
 *
 * F-A3.6 deduped the FastRPC registrations WITHIN a single invoke_resident so
 * each unique (fd, generation) mapped once per invoke. B's real board proved FD
 * dedup + bit-exact + residency ledger correct, but the frozen perf trial was
 * NO_PROMOTE: every invoke still paid fastrpc_mmap + fastrpc_munmap on the hot
 * path.
 *
 * This registry moves the registration LIFECYCLE out of the per-invoke hot
 * path. A storage is mapped at most once, out of the measurement window (at
 * buffer_alloc / an explicit prepare), and invoke_resident does descriptor
 * validation + a map-HIT lookup only -- zero fastrpc_mmap / fastrpc_munmap in
 * the warm window. buffer_release unmaps a storage exactly once; a context
 * reset / close unmaps every storage and clears the table.
 *
 * The frozen F-A3.6 invariants are preserved and enforced here:
 *   - mapping identity is (fd, generation) unique;
 *   - all views of one allocation share the single mapping (offset/span differ
 *     downstream, not here);
 *   - a stale generation or inconsistent storage_bytes is an explicit failure,
 *     never a transparent rebuild.
 *
 * It is a PURE translation unit -- no fastrpc / DSP / rpcmem dependency -- so it
 * is unit-testable off-board. The runner supplies the actual map/unmap via the
 * two function-pointer hooks. prepare is all-or-rollback: if any single storage
 * fails to map, every storage THIS prepare call registered is released and the
 * registry is left exactly as it was before the call (prior registrations
 * untouched), so the kernel never runs against a partial mapping.
 *
 * Define HELION_RESIDENT_MAP_REGISTRY_IMPL in exactly one translation unit to
 * emit the function bodies; elsewhere the header is declarations only. The impl
 * also needs HELION_RESIDENT_MAP_PLAN_IMPL in that same TU (it reuses the plan
 * builder for per-call operand dedup + consistency).
 */
#ifndef HELION_RESIDENT_MAP_REGISTRY_H
#define HELION_RESIDENT_MAP_REGISTRY_H

#include "helion_hexagon_abi.h"        /* HEX_OK / HEX_ERR_RES_* */
#include "helion_resident_map_plan.h"  /* per-call operand dedup + consistency */

#ifdef __cplusplus
extern "C" {
#endif

/* Distinct resident storages a session can hold mapped at once. A session maps
 * weights + biases + a handful of activation/output envelopes; 64 is generous
 * headroom over the ~half-dozen a Q8 residency chain uses. */
#define HELION_RESIDENT_REGISTRY_MAX 64

/* One mapped storage. The registry owns the mapping lifetime; `mapped` is 1
 * between a successful prepare and its release/reset. */
typedef struct {
    long long fd;
    long long generation;
    long long storage_bytes;
    int mapped;
} helion_resident_registry_entry;

/* The persistent table. n_map_calls / n_unmap_calls / n_lookup_hit /
 * n_lookup_miss are the lifetime counters B's machine gate reads: out-of-window
 * n_map_calls, warm-window delta == 0, n_lookup_miss == 0, and n_entries == 0
 * after release/reset. */
typedef struct {
    helion_resident_registry_entry entries[HELION_RESIDENT_REGISTRY_MAX];
    int n_entries;
    long long n_map_calls;
    long long n_unmap_calls;
    long long n_lookup_hit;
    long long n_lookup_miss;
} helion_resident_registry;

/* Map storage `fd` (span `storage_bytes`). Return 0 on success, non-zero to
 * signal a registration failure (triggers prepare rollback). */
typedef int (*helion_resident_registry_map_fn)(void *ctx, long long fd,
                                               long long storage_bytes);
/* Release storage `fd`. Never fails. */
typedef void (*helion_resident_registry_unmap_fn)(void *ctx, long long fd);

/* Zero the registry (no unmap -- use reset() to release live mappings first). */
void helion_resident_registry_init(helion_resident_registry *reg);

/* Index of the entry naming `fd`, or -1. */
int helion_resident_registry_find(const helion_resident_registry *reg,
                                  long long fd);

/* Register every unique (fd, generation) in ops[0..n) that is not already
 * mapped, calling map_fn once per newly-registered storage, OUT of the hot
 * path. Aliasing operands (same fd) collapse to one registration. An operand
 * whose fd is already mapped must agree on (generation, storage_bytes) -- a
 * mismatch is HEX_ERR_RES_STALE_GEN / HEX_ERR_RES_STORAGE_SKEW and nothing new
 * is mapped. On the first map_fn failure, every storage THIS call registered is
 * unmapped (reverse order) and the registry is restored to its pre-call state;
 * returns HEX_ERR_RES_MAP_FAILED. On success returns HEX_OK. */
int helion_resident_registry_prepare(helion_resident_registry *reg,
                                     const helion_resident_map_operand *ops,
                                     int n,
                                     helion_resident_registry_map_fn map_fn,
                                     helion_resident_registry_unmap_fn unmap_fn,
                                     void *ctx);

/* Hot-path validation: every operand in ops[0..n) must name an already-mapped
 * storage with a matching (generation, storage_bytes). Maps NOTHING. Returns
 * HEX_OK if all hit; HEX_ERR_RES_UNKNOWN_FD if any fd is not registered (a
 * map_miss -- the prepare contract was violated); HEX_ERR_RES_STALE_GEN /
 * HEX_ERR_RES_STORAGE_SKEW on an identity mismatch. Updates n_lookup_hit /
 * n_lookup_miss. */
int helion_resident_registry_lookup(helion_resident_registry *reg,
                                    const helion_resident_map_operand *ops,
                                    int n);

/* Release storage `fd`: unmap once, drop the entry. Returns HEX_OK, or
 * HEX_ERR_RES_UNKNOWN_FD if `fd` was never registered (a double-free / wrong
 * id -- never a silent no-op). */
int helion_resident_registry_release(helion_resident_registry *reg,
                                     long long fd,
                                     helion_resident_registry_unmap_fn unmap_fn,
                                     void *ctx);

/* Unmap every live storage (reverse order) and clear the table -- the context
 * reset / close path. */
void helion_resident_registry_reset(helion_resident_registry *reg,
                                    helion_resident_registry_unmap_fn unmap_fn,
                                    void *ctx);

#ifdef HELION_RESIDENT_MAP_REGISTRY_IMPL

void helion_resident_registry_init(helion_resident_registry *reg) {
    int i;
    for (i = 0; i < HELION_RESIDENT_REGISTRY_MAX; ++i) {
        reg->entries[i].fd = 0;
        reg->entries[i].generation = 0;
        reg->entries[i].storage_bytes = 0;
        reg->entries[i].mapped = 0;
    }
    reg->n_entries = 0;
    reg->n_map_calls = 0;
    reg->n_unmap_calls = 0;
    reg->n_lookup_hit = 0;
    reg->n_lookup_miss = 0;
}

int helion_resident_registry_find(const helion_resident_registry *reg,
                                  long long fd) {
    int i;
    for (i = 0; i < reg->n_entries; ++i) {
        if (reg->entries[i].fd == fd) return i;
    }
    return -1;
}

/* Same fd must name the same buffer in the same domain. Returns HEX_OK if the
 * identity agrees, or the reject band otherwise. */
static int helion_resident_registry_check_identity(
    const helion_resident_registry_entry *e,
    const helion_resident_map_operand *op) {
    if (op->generation != e->generation) return HEX_ERR_RES_STALE_GEN;
    if (op->storage_bytes != e->storage_bytes) return HEX_ERR_RES_STORAGE_SKEW;
    return HEX_OK;
}

int helion_resident_registry_prepare(helion_resident_registry *reg,
                                     const helion_resident_map_operand *ops,
                                     int n,
                                     helion_resident_registry_map_fn map_fn,
                                     helion_resident_registry_unmap_fn unmap_fn,
                                     void *ctx) {
    helion_resident_map_plan plan;
    int rc, u, j;
    int added_fd[HELION_RESIDENT_MAP_MAX_OPERANDS];
    int n_added = 0;

    /* Dedup + consistency WITHIN this call via the frozen F-A3.6 planner. */
    rc = helion_resident_build_map_plan(ops, n, &plan);
    if (rc != HEX_OK) return rc;

    /* For each unique (fd, generation) this call names: if already mapped, the
     * identity must agree (no transparent rebuild); otherwise map it once. */
    for (u = 0; u < plan.n_unique; ++u) {
        int idx = helion_resident_registry_find(reg, plan.unique_fd[u]);
        if (idx >= 0) {
            helion_resident_map_operand op;
            int cons;
            op.fd = plan.unique_fd[u];
            op.generation = plan.unique_generation[u];
            op.storage_bytes = plan.unique_storage_bytes[u];
            cons = helion_resident_registry_check_identity(
                &reg->entries[idx], &op);
            if (cons != HEX_OK) {
                /* Roll back only what THIS call added, then fail loud. */
                for (j = n_added - 1; j >= 0; --j) {
                    int k = helion_resident_registry_find(reg, added_fd[j]);
                    if (k >= 0) {
                        unmap_fn(ctx, reg->entries[k].fd);
                        ++reg->n_unmap_calls;
                        reg->entries[k] = reg->entries[reg->n_entries - 1];
                        --reg->n_entries;
                    }
                }
                return cons;
            }
            continue;  /* already resident -- no second map */
        }
        if (reg->n_entries >= HELION_RESIDENT_REGISTRY_MAX) {
            for (j = n_added - 1; j >= 0; --j) {
                int k = helion_resident_registry_find(reg, added_fd[j]);
                if (k >= 0) {
                    unmap_fn(ctx, reg->entries[k].fd);
                    ++reg->n_unmap_calls;
                    reg->entries[k] = reg->entries[reg->n_entries - 1];
                    --reg->n_entries;
                }
            }
            return HEX_ERR_RES_OOB;
        }
        if (map_fn(ctx, plan.unique_fd[u], plan.unique_storage_bytes[u]) != 0) {
            /* Roll back every storage THIS call mapped, newest first. */
            for (j = n_added - 1; j >= 0; --j) {
                int k = helion_resident_registry_find(reg, added_fd[j]);
                if (k >= 0) {
                    unmap_fn(ctx, reg->entries[k].fd);
                    ++reg->n_unmap_calls;
                    reg->entries[k] = reg->entries[reg->n_entries - 1];
                    --reg->n_entries;
                }
            }
            return HEX_ERR_RES_MAP_FAILED;
        }
        ++reg->n_map_calls;
        {
            helion_resident_registry_entry *e = &reg->entries[reg->n_entries];
            e->fd = plan.unique_fd[u];
            e->generation = plan.unique_generation[u];
            e->storage_bytes = plan.unique_storage_bytes[u];
            e->mapped = 1;
        }
        added_fd[n_added++] = (int)plan.unique_fd[u];
        ++reg->n_entries;
    }
    return HEX_OK;
}

int helion_resident_registry_lookup(helion_resident_registry *reg,
                                    const helion_resident_map_operand *ops,
                                    int n) {
    int i;
    if (n < 1 || n > HELION_RESIDENT_MAP_MAX_OPERANDS) {
        ++reg->n_lookup_miss;
        return HEX_ERR_RES_OOB;
    }
    for (i = 0; i < n; ++i) {
        int idx = helion_resident_registry_find(reg, ops[i].fd);
        if (idx < 0) {
            /* Not registered: the prepare contract was violated. The hot path
             * NEVER maps -- this is a hard miss, not a lazy map. */
            ++reg->n_lookup_miss;
            return HEX_ERR_RES_UNKNOWN_FD;
        }
        {
            int cons = helion_resident_registry_check_identity(
                &reg->entries[idx], &ops[i]);
            if (cons != HEX_OK) {
                ++reg->n_lookup_miss;
                return cons;
            }
        }
    }
    ++reg->n_lookup_hit;
    return HEX_OK;
}

int helion_resident_registry_release(helion_resident_registry *reg,
                                     long long fd,
                                     helion_resident_registry_unmap_fn unmap_fn,
                                     void *ctx) {
    int idx = helion_resident_registry_find(reg, fd);
    if (idx < 0) return HEX_ERR_RES_UNKNOWN_FD;
    unmap_fn(ctx, reg->entries[idx].fd);
    ++reg->n_unmap_calls;
    reg->entries[idx] = reg->entries[reg->n_entries - 1];
    --reg->n_entries;
    return HEX_OK;
}

void helion_resident_registry_reset(helion_resident_registry *reg,
                                    helion_resident_registry_unmap_fn unmap_fn,
                                    void *ctx) {
    int i;
    for (i = reg->n_entries - 1; i >= 0; --i) {
        unmap_fn(ctx, reg->entries[i].fd);
        ++reg->n_unmap_calls;
        reg->entries[i].mapped = 0;
    }
    reg->n_entries = 0;
}

#endif /* HELION_RESIDENT_MAP_REGISTRY_IMPL */

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif /* HELION_RESIDENT_MAP_REGISTRY_H */
