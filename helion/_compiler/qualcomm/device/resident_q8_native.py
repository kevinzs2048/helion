"""Phase F-A3.4b: single-source renderer for the NATIVE resident Q8 kernels.

``dd94f1da`` shipped modes 513/514 as header defines plus a host oracle, with no
native DSP kernel behind them. This module renders the real native C -- the file
the resident-only skel actually compiles -- from the ALREADY-PROVEN cores, so the
board path runs the same numerics the host oracle defines, and a drift test binds
the checked-in ``helion_resident_q8_native.c`` to this renderer byte-for-byte.

Two cores are reused verbatim, never re-derived:

* the Q8 fused projection numeric core is ``q8_fused_projection_emit.
  emit_q8_fused_projection_slow_c`` with its ``extern "C"`` linkage stripped (this
  is a C file): D strictly ascending, int64 partial + zp correction, int32-range
  gate, separate fp32 multiply/add, ``ascale`` applied once, ``+0.0f`` init;
* the blob validator is ``pack_format.BLOB_CHECK_C`` with its function RENAMED to
  ``helion_resident_hpk_check``. The rename is mandatory: the legacy JIT adapter
  already defines ``hpk_check`` and links into the same skel family, so a second
  definition here would be a duplicate symbol. The validator body -- every
  magic / version / layout / geometry / section / alignment / total / truncation
  check -- is otherwise byte-identical to the host mirror.

The two marshalling wrappers (``helion_resident_q8_projection`` for mode 513 and
``helion_resident_bias_add`` for mode 514) reproduce the legacy Q8 adapter's
operand slicing exactly: in1 is the full HPK1 blob validated by
``helion_resident_hpk_check``; the body/scale/sumw sub-buffers are taken at the
validated ``mp`` offsets; in2 is the qparam record (azp int32[M] + ascale
fp32[M]). ``helion_resident_kernels.c`` routes modes 513/514 to these.
"""

from __future__ import annotations

from .. import pack_format as pf
from .. import q8_fused_projection_emit as fe

# The qparam-length status code is the legacy Q8 adapter's value (240-249 band).
# It is not in the rendered pack-format header, so it is stated once here and
# emitted as a local #define; the host oracle never rejects on it (valid inputs
# pass), it exists so a wrong-length qparam fails in-band rather than by faulting.
_HEX_KSTAT_ZP_ASCALE_LEN = 249

_Q8_CORE_SYMBOL = "helion_resident_q8_core"


def _blob_check_c() -> str:
    """``pack_format.BLOB_CHECK_C`` with its leading includes dropped (the render
    already includes both headers once) and ``hpk_check`` renamed so it cannot
    collide with the legacy JIT definition linked into the same skel."""
    body = pf.BLOB_CHECK_C
    for inc in ('#include "helion_hexagon_abi.h"\n',
                '#include "helion_pack_format.h"\n'):
        body = body.replace(inc, "")
    body = body.replace("int hpk_check(", "int helion_resident_hpk_check(")
    return body.strip("\n")


def _q8_core_c() -> str:
    """The frozen Phase-D/E projection core as C (``extern "C"`` stripped)."""
    return fe.emit_q8_fused_projection_slow_c(_Q8_CORE_SYMBOL).replace(
        'extern "C" ', "").rstrip("\n")


def render_resident_q8_native_c() -> str:
    """Render the native resident Q8 source. Deterministic: the drift-pin test
    asserts the checked-in .c equals this output byte-for-byte."""
    return f"""/* GENERATED from helion/_compiler/qualcomm/device/resident_q8_native.py
 *   -- DO NOT EDIT. Regenerate:
 *   python -c "from helion._compiler.qualcomm.device import resident_q8_native \\
 *     as r; print(r.render_resident_q8_native_c(), end='')" \\
 *     > helion_resident_q8_native.c
 * A test (test_qualcomm_hexagon_f_a3_4_native_kernels.py) asserts this file
 * still matches the renderer, exactly as the ABI/pack-format headers are pinned.
 *
 * F-A3.4b: the real native resident Q8 projection (mode 513) and fp32 bias-add
 * (mode 514). helion_resident_kernels.c routes those modes here. The blob
 * validator is pack_format.BLOB_CHECK_C, RENAMED to helion_resident_hpk_check so
 * it does not collide with the legacy JIT hpk_check; the projection core is the
 * frozen q8_fused_projection_emit core verbatim (D ascending, int64 partial + zp
 * correction, separate fp32 mul/add, ascale once). -ffp-contract=off at build.
 */
#include "helion_hexagon_abi.h"
#include "helion_pack_format.h"

#define HEX_KSTAT_ZP_ASCALE_LEN {_HEX_KSTAT_ZP_ASCALE_LEN}

/* ---- renamed resident blob validator (single-sourced, see renderer) ------ */
{_blob_check_c()}

/* ---- frozen Q8 fused projection numeric core (single-sourced) ------------ */
{_q8_core_c()}

/* ---- mode 513: resident Q8 fused projection ------------------------------
 * in0 = activation uint8 [M,K] (in0_elements = M*K)
 * in1 = full HPK1 Q8 blob (in1_elements = blob bytes)
 * in2 = qparam record: azp int32[M] then ascale fp32[M] (in2_elements = M*8)
 * out0 = pre-bias fp32 [M,N] (out0_elements = M*N)
 * The blob is validated by helion_resident_hpk_check; body/scale/sumw are read
 * at the validated mp offsets. Operand slicing is the legacy Q8 adapter's,
 * verbatim. */
int helion_resident_q8_projection(
        int M, int N, int K,
        const unsigned char *in0, int in0_elements,
        const unsigned char *in1, int in1_elements,
        const unsigned char *in2, int in2_elements,
        unsigned char *out0, int out0_elements) {{
    if (M <= 0) return HEX_KSTAT_BAD_M;
    hpk_map mp;
    int rc = helion_resident_hpk_check(
        in1, in1_elements, K, N, HPK_LAYOUT_HELION_Q8X4X2_KBLOCK_V1, &mp);
    if (rc != HEX_OK) return rc;
    if (in0_elements != M * K) return HEX_KSTAT_ACT_LEN;
    if (in2_elements != M * 8) return HEX_KSTAT_ZP_ASCALE_LEN;
    if (out0_elements != M * N) return HEX_KSTAT_OUT_LEN;
    if (!in0 || !in1 || !in2 || !out0) return HEX_ERR_NULL_USED_BUF;
    /* slice in2: first M int32s = azp (u8-domain zp), next M float32s = ascale */
    const int *zp = (const int *)(const void *)in2;
    const float *ascale = (const float *)(const void *)(in2 + M * 4);
    return {_Q8_CORE_SYMBOL}(
        in0,
        (const signed char *)(in1 + mp.packed_off),
        (const int *)(const void *)(in1 + mp.sumw_off),
        zp,
        (const float *)(const void *)(in1 + mp.scale_off),
        ascale,
        (float *)(void *)out0,
        M, K, N);
}}

/* ---- mode 514: resident fp32 per-column bias-add -------------------------
 * in0 = pre-bias fp32 [M,N] (K1's resident output), in1 = bias fp32 [N],
 * out0 = final fp32 [M,N]. final[m,n] = pre[m,n] + bias[n], op-by-op fp32. */
int helion_resident_bias_add(
        int M, int N,
        const unsigned char *in0, int in0_elements,
        const unsigned char *in1, int in1_elements,
        unsigned char *out0, int out0_elements) {{
    if (M <= 0 || N <= 0) return HEX_KSTAT_BAD_M;
    if (in0_elements != M * N) return HEX_KSTAT_ACT_LEN;
    if (in1_elements != N) return HEX_KSTAT_OUT_LEN;
    if (out0_elements != M * N) return HEX_KSTAT_OUT_LEN;
    if (!in0 || !in1 || !out0) return HEX_ERR_NULL_USED_BUF;
    const float *pre = (const float *)(const void *)in0;
    const float *bias = (const float *)(const void *)in1;
    float *out = (float *)(void *)out0;
    for (int m = 0; m < M; ++m) {{
        for (int n = 0; n < N; ++n) {{
            out[m * N + n] = pre[m * N + n] + bias[n];
        }}
    }}
    return HEX_OK;
}}
"""
