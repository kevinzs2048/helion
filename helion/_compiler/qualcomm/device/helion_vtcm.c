/* The per-RPC VTCM lease. See helion_vtcm.h for the discipline this enforces.
 *
 * Deliberately absent from this file: any object at file scope. Not a pointer,
 * not a context, not a "cached last grant size". grep for `static` here and the
 * answer must stay empty -- a test asserts exactly that, because the failure it
 * prevents (a lease dereferenced in the RPC after the one that took it) does not
 * look like a lifetime bug on the board, it looks like a random fault.
 */
#include "HAP_compute_res.h"
#include "helion_vtcm.h"

int helion_vtcm_acquire(helion_vtcm_lease *lease, unsigned int request_bytes,
                        unsigned int timeout_us) {
    compute_res_attr_t attr;
    unsigned int vsz;
    void *p;

    if (!lease || request_bytes == 0u) return HEX_KSTAT_VTCM_BAD_REQUEST;

    /* Zero FIRST: every later exit calls release, and release must be able to
     * read honest stage flags even on the earliest failure. */
    lease->rctx = 0u;
    lease->base = 0;
    lease->granted_bytes = 0u;
    lease->requested_bytes = request_bytes;
    lease->have_rctx = 0;
    lease->have_ptr = 0;
    lease->have_cached = 0;

    vsz = request_bytes;
    HAP_compute_res_attr_init(&attr);
    HAP_compute_res_attr_set_serialize(&attr, 0);
    HAP_compute_res_attr_set_cache_mode(&attr, 1);
    HAP_compute_res_attr_set_vtcm_param_v2(&attr, vsz, vsz, vsz);

    lease->rctx = HAP_compute_res_acquire(&attr, timeout_us);
    if (!lease->rctx) return HEX_KSTAT_VTCM_ACQUIRE_FAILED;
    lease->have_rctx = 1;

    p = 0;
    vsz = request_bytes;
    if (HAP_compute_res_attr_get_vtcm_ptr_v2(&attr, &p, &vsz) != 0 || !p) {
        helion_vtcm_release(lease);
        return HEX_KSTAT_VTCM_PTR_FAILED;
    }
    lease->base = p;
    /* The GRANT, not the request: VTCM is handed out at the hardware's
     * granularity (M4.5 measured 262144 B for a 4096 B ask). A caller that sizes
     * its work from the request is sizing it from a number it made up. */
    lease->granted_bytes = vsz;
    lease->have_ptr = 1;

    /* The reservation alone does not make the mapping live in THIS call. */
    if (HAP_compute_res_acquire_cached(lease->rctx, timeout_us) != 0) {
        helion_vtcm_release(lease);
        return HEX_KSTAT_VTCM_CACHED_FAILED;
    }
    lease->have_cached = 1;

    if (lease->granted_bytes < request_bytes) {
        helion_vtcm_release(lease);
        return HEX_KSTAT_VTCM_TOO_SMALL;
    }
    return HEX_OK;
}

void helion_vtcm_release(helion_vtcm_lease *lease) {
    if (!lease) return;
    /* reverse order of acquisition, and only what was actually acquired */
    if (lease->have_cached) {
        HAP_compute_res_release_cached(lease->rctx);
        lease->have_cached = 0;
    }
    lease->base = 0;
    lease->have_ptr = 0;
    if (lease->have_rctx) {
        HAP_compute_res_release(lease->rctx);
        lease->have_rctx = 0;
    }
    lease->rctx = 0u;
    lease->granted_bytes = 0u;
}
