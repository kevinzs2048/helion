/* The ONE per-RPC VTCM lease. Every device kernel that wants VTCM uses this.
 *
 * The discipline it encodes, learned from M4.5:
 *
 *   a VTCM lease taken in one FastRPC method is NOT mapped in another. Reserving
 *   in open() and dereferencing in run() is the classic 0x8000040D fault. So the
 *   lease is acquired and released INSIDE every single call, and there is
 *   deliberately no place to cache one -- this helper holds no static or global
 *   pointer, context or lease. The state lives in a caller-owned struct, which
 *   in practice means the caller's stack frame, which dies with the call.
 *
 * The sequence is the M4.5 one, complete and paired:
 *
 *   HAP_compute_res_acquire
 *   HAP_compute_res_attr_get_vtcm_ptr_v2
 *   HAP_compute_res_acquire_cached          <- the mapping is live only after this
 *   ... use ...
 *   HAP_compute_res_release_cached
 *   HAP_compute_res_release
 *
 * There is no cached/uncached switch. A second path would be a second thing to
 * validate, and only one of the two would have been measured on silicon.
 *
 * Every stage records whether it succeeded in the lease, and EVERY exit unwinds
 * the stages that did succeed, in reverse. A partially acquired lease released
 * in the wrong order, or not at all, is how a session that looks healthy leaks
 * until the next caller fails for an unrelated-looking reason.
 *
 * Status codes stay in 1..999 (1000+ is the ABI/marshaling band) and are
 * DISTINCT per failing stage: "VTCM failed" is not an actionable answer.
 */
#ifndef HELION_VTCM_H
#define HELION_VTCM_H

#include "helion_hexagon_abi.h"   /* HEX_OK, and the 1000+ band these stay below */

#define HEX_KSTAT_VTCM_ACQUIRE_FAILED   201  /* HAP_compute_res_acquire gave no ctx */
#define HEX_KSTAT_VTCM_VERIFY_FAILED    202  /* caller's data check failed */
#define HEX_KSTAT_VTCM_PTR_FAILED       203  /* reservation held, no usable pointer */
#define HEX_KSTAT_VTCM_CACHED_FAILED    204  /* pointer held, cached acquire refused */
#define HEX_KSTAT_VTCM_TOO_SMALL        205  /* grant smaller than the caller needs */
#define HEX_KSTAT_VTCM_BAD_REQUEST      206  /* caller asked for 0 bytes or passed NULL */
#define HEX_KSTAT_VTCM_CANARY_FAILED    207  /* guard word around the used region moved */

/* Caller-owned, one per call. Never file-scope: a lease at file scope would
 * outlive the RPC that is allowed to dereference it. */
typedef struct {
    unsigned int rctx;          /* the reservation, 0 when not held */
    void        *base;          /* the mapped VTCM pointer, NULL when not held */
    unsigned int granted_bytes; /* what the hardware actually gave */
    unsigned int requested_bytes;
    int have_rctx;              /* stage flags -- release unwinds these in reverse */
    int have_ptr;
    int have_cached;
} helion_vtcm_lease;

/* Acquire a lease of at least ``request_bytes``. HEX_OK, or a distinct status
 * naming the stage that failed -- with everything already acquired released
 * before returning, so a failed acquire leaves nothing held. */
int helion_vtcm_acquire(helion_vtcm_lease *lease, unsigned int request_bytes,
                        unsigned int timeout_us);

/* Release whatever the lease actually holds, in reverse order, and clear it.
 * Idempotent and NULL-safe: it is called on every exit path, including the ones
 * that never acquired. */
void helion_vtcm_release(helion_vtcm_lease *lease);

#endif /* HELION_VTCM_H */
