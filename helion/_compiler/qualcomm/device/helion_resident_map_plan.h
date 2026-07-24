/* Alias-aware resident FD mapping plan (Phase F-A3.6).
 *
 * B's real-board finding: P1 failed on the first K1 invoke because two VIEWS of
 * one resident allocation carry the same rpcmem fd, and invoke_resident mapped
 * EVERY operand fd unconditionally -- fastrpc_mmap once per operand,
 * fastrpc_munmap once per operand. Two aliasing operands double-registered (and
 * double-released) the same fd, which the DSP rejects.
 *
 * This header is the GENERIC runner dedup (NOT a driver operand-merge): given
 * the input + output operands of a SINGLE invoke_resident, it builds a unique
 * mapping table keyed by (fd, mapping_generation) so each unique fd is mapped
 * exactly once and unmapped exactly once, while every operand keeps its own
 * byte_offset/span downstream (this planner only decides WHICH fds to register;
 * the caller still packs each operand's descriptor and returns per-operand
 * evidence).
 *
 * It is a pure translation unit -- no fastrpc / DSP / rpcmem dependency -- so it
 * is unit-testable off-board. The runner supplies the actual map/unmap via the
 * two function-pointer hooks; the all-or-rollback executor guarantees that if
 * any single unique-fd registration fails, every already-registered unique fd
 * is released and the kernel never runs.
 *
 * Define HELION_RESIDENT_MAP_PLAN_IMPL in exactly one translation unit to emit
 * the function bodies; elsewhere the header is declarations only.
 */
#ifndef HELION_RESIDENT_MAP_PLAN_H
#define HELION_RESIDENT_MAP_PLAN_H

#include "helion_hexagon_abi.h"  /* HEX_OK / HEX_ERR_RES_* */

#ifdef __cplusplus
extern "C" {
#endif

/* 3 inputs + 1 output is the whole invoke_resident operand set. */
#define HELION_RESIDENT_MAP_MAX_OPERANDS 4

/* One operand as it enters the planner: the registry-authoritative identity of
 * the buffer it names. Two operands are the SAME mapping iff their (fd,
 * generation) match; storage_bytes must then also agree (a disagreement means
 * two callers think one fd is two different buffers -- a hard reject). */
typedef struct {
    long long fd;
    long long generation;
    long long storage_bytes;
} helion_resident_map_operand;

/* The dedup result. unique_* are indexed by unique slot [0, n_unique);
 * operand_unique_index is indexed by operand [0, n_operands) and names the
 * unique slot each operand maps to (so aliasing operands share a slot but keep
 * their own downstream descriptor). unique_operand_index[u] is the FIRST
 * operand that introduced unique slot u -- the representative the caller uses to
 * recover the buffer (mem/nbytes) to register. On reject, rc != HEX_OK and
 * conflict_operand names the operand that broke consistency. */
typedef struct {
    int n_operands;
    int n_unique;
    long long unique_fd[HELION_RESIDENT_MAP_MAX_OPERANDS];
    long long unique_generation[HELION_RESIDENT_MAP_MAX_OPERANDS];
    long long unique_storage_bytes[HELION_RESIDENT_MAP_MAX_OPERANDS];
    int unique_operand_index[HELION_RESIDENT_MAP_MAX_OPERANDS];
    int operand_unique_index[HELION_RESIDENT_MAP_MAX_OPERANDS];
    int rc;
    int conflict_operand;
} helion_resident_map_plan;

/* Register unique slot `unique_index` (fd `fd`). Return 0 on success, non-zero
 * to signal a registration failure (triggers rollback). */
typedef int (*helion_resident_map_fn)(void *ctx, int unique_index,
                                      long long fd);
/* Release unique slot `unique_index` (fd `fd`). Never fails. */
typedef void (*helion_resident_unmap_fn)(void *ctx, int unique_index,
                                         long long fd);

/* Build the unique (fd, generation) table over `ops[0..n)`. Returns out->rc
 * (HEX_OK, or a reject band value). Idempotent: fully rewrites *out. */
int helion_resident_build_map_plan(const helion_resident_map_operand *ops,
                                   int n, helion_resident_map_plan *out);

/* Register every unique fd exactly once, in slot order, via map_fn. On the
 * FIRST failure, unmap every already-registered unique fd (reverse order) and
 * return HEX_ERR_RES_MAP_FAILED with *mapped_ok = 0 -- the kernel must not run.
 * On success returns HEX_OK with *mapped_ok = n_unique and leaves every fd
 * registered (the caller unmaps after the kernel). If the plan itself is a
 * reject (rc != HEX_OK), maps nothing and returns that rc. */
int helion_resident_map_plan_apply(const helion_resident_map_plan *plan,
                                   helion_resident_map_fn map_fn,
                                   helion_resident_unmap_fn unmap_fn,
                                   void *ctx, int *mapped_ok);

#ifdef HELION_RESIDENT_MAP_PLAN_IMPL

int helion_resident_build_map_plan(const helion_resident_map_operand *ops,
                                   int n, helion_resident_map_plan *out) {
    int i, u;
    for (i = 0; i < HELION_RESIDENT_MAP_MAX_OPERANDS; ++i) {
        out->unique_fd[i] = 0;
        out->unique_generation[i] = 0;
        out->unique_storage_bytes[i] = 0;
        out->unique_operand_index[i] = -1;
        out->operand_unique_index[i] = -1;
    }
    out->n_operands = n;
    out->n_unique = 0;
    out->rc = HEX_OK;
    out->conflict_operand = -1;

    if (n < 1 || n > HELION_RESIDENT_MAP_MAX_OPERANDS) {
        /* more operands than a single invoke can carry -- treat as an
         * out-of-range mapping request; the kernel never runs. */
        out->rc = HEX_ERR_RES_OOB;
        out->conflict_operand = n;
        return out->rc;
    }

    for (i = 0; i < n; ++i) {
        int found = -1;
        for (u = 0; u < out->n_unique; ++u) {
            if (out->unique_fd[u] == ops[i].fd) { found = u; break; }
        }
        if (found >= 0) {
            /* same fd -> must be the same buffer in the same domain. */
            if (ops[i].generation != out->unique_generation[found]) {
                out->rc = HEX_ERR_RES_STALE_GEN;
                out->conflict_operand = i;
                return out->rc;
            }
            if (ops[i].storage_bytes != out->unique_storage_bytes[found]) {
                out->rc = HEX_ERR_RES_STORAGE_SKEW;
                out->conflict_operand = i;
                return out->rc;
            }
            out->operand_unique_index[i] = found;
        } else {
            u = out->n_unique++;
            out->unique_fd[u] = ops[i].fd;
            out->unique_generation[u] = ops[i].generation;
            out->unique_storage_bytes[u] = ops[i].storage_bytes;
            out->unique_operand_index[u] = i;
            out->operand_unique_index[i] = u;
        }
    }
    return out->rc;
}

int helion_resident_map_plan_apply(const helion_resident_map_plan *plan,
                                   helion_resident_map_fn map_fn,
                                   helion_resident_unmap_fn unmap_fn,
                                   void *ctx, int *mapped_ok) {
    int u, j;
    if (mapped_ok) *mapped_ok = 0;
    if (plan->rc != HEX_OK) return plan->rc;
    for (u = 0; u < plan->n_unique; ++u) {
        if (map_fn(ctx, u, plan->unique_fd[u]) != 0) {
            /* rollback every fd registered before this one, newest first. */
            for (j = u - 1; j >= 0; --j) {
                unmap_fn(ctx, j, plan->unique_fd[j]);
            }
            if (mapped_ok) *mapped_ok = 0;
            return HEX_ERR_RES_MAP_FAILED;
        }
    }
    if (mapped_ok) *mapped_ok = plan->n_unique;
    return HEX_OK;
}

#endif /* HELION_RESIDENT_MAP_PLAN_IMPL */

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif /* HELION_RESIDENT_MAP_PLAN_H */
