"""Phase F-A6.2: single-source renderer for the two NATIVE resident LayerNorm
glue kernels of the GPT-2 layer-0 full-block decode -- mode 528
(``f_a6_layernorm_f32``) and mode 527 (``f_a6_ln_requant_u8``).

F-A6.1 bound these modes in the ABI (``abi.py`` + ``helion_hexagon_abi.h``) and
shipped a board-free host oracle (``resident_layernorm_ref``) with no native DSP
kernel behind them. This module renders the real native C -- the file the
resident-only skel actually compiles -- so the board path runs the same numerics
the oracle defines, and a drift test binds the checked-in
``helion_resident_layernorm_native.c`` to this renderer byte-for-byte, the same
discipline as the frozen 513/514 (``helion_resident_q8_native.c``),
515/516/517/519 (``helion_resident_mlp_native.c``) and 520-526
(``helion_resident_attention_native.c``) native sources. Bound to B's F-B7.3
native-artifact freeze (native_contract_sha256
``78d8f9433258c8c4b5696ad8bf0bc118bcbac525a886ecf7927f6f62cdbf8dc5``).

The two kernels live in their OWN translation unit; the FROZEN Q8/MLP/attention
sources are never edited. Mode 527 carries its OWN symbol
(``helion_resident_ln_requant_u8``) but FORWARDS to the frozen
``helion_resident_requant_u8`` core (defined in the FROZEN
``helion_resident_mlp_native.c``) so it is byte-exact to the 516 numeric core
while keeping a distinct call-graph node -- exactly the 526->516 template.

``layernorm_cache_range_ledger()`` is the SINGLE structured source of every
per-mode operand's storage role, read/write direction, byte offset/span and
pre/post cache action. ``render_resident_layernorm_native_c()`` CONSUMES it: the
frozen row/envelope byte spans (row=3072B fp32[1,768], envelope=776B) are DERIVED
from the ledger and formatted into the generated C (both as a ledger comment
table and as ``#define``/``_Static_assert`` derivations), so the numbers are
never hand-typed and a test can detect a ledger-vs-generated-C inconsistency
rather than the ledger merely validating itself.

Numeric contracts (mirrors of ``resident_layernorm_ref``):

* 528 LayerNorm: ONE shape-generic kernel reused for BOTH ln_1 and ln_2 --
  ``y = (x-mean)*rsqrt(var+eps)*gamma + beta`` over the last dim, gamma/beta
  ORDINARY [N] operands (in1/in2), no ln_1/ln_2 constant bound. Strict fp32:
  fp32 mean, BIASED variance (÷N), fp32 ``1/sqrtf(var+eps)``, normalize, affine
  -- no fp64 intermediate. eps rides the dispatcher signature (1e-5). Judged by
  the FROZEN F-B7 fp32 tolerance vs the oracle, NOT elevated to a bit-exact
  silicon requirement (DSP fp32 reduction order legitimately differs);
* 527 LN requant: forwards to the frozen 516 requant core (own identity),
  fp32[M,N] LN output -> the M*N + M*8 byte u8 envelope with the u8-domain zp;
  byte-identical to what 516/526 produce on the same input, judged RELATIONALLY
  (recompute the frozen 516 core on the candidate's OWN LN output).
"""

from __future__ import annotations

# F-B7 single-value LayerNorm geometry (frozen contract commit
# 470fc8c95b58afc63abbc05e428ae62791627224; native freeze F-B7.3
# 609aa0cf...). Last dim HIDDEN = 768; fp32 itemsize = 4; the M=1 decode row
# spans HIDDEN*4 = 3072B for x / gamma / beta / y; the 527 envelope is
# HIDDEN + 8 = 776B (u8[1,768] ++ azp int32 ++ ascale fp32). These live here
# ONCE and flow into the ledger; the renderer derives every generated-C constant
# from the ledger, never from a second copy.
_HIDDEN = 768
_ITEMSIZE = 4  # float32
_ROW_BYTES = _HIDDEN * _ITEMSIZE           # 3072
_ENVELOPE_BYTES = _HIDDEN + 8              # 776 (u8[N] + azp i32 + ascale f32)


def layernorm_cache_range_ledger() -> tuple[dict, ...]:
    """The SINGLE structured cache-range ledger for modes 528/527.

    One record per (mode, operand): its storage role, read/write direction, byte
    offset into that storage, byte span touched, and the DSP cache action taken
    before (``invalidate`` a host-written input before the DSP reads it) and
    after (``flush`` a DSP-written output so the host / a later invoke sees it).
    ``storage_bytes`` is the full backing size of the operand's storage.

    This is the sole source both the generated C (via
    ``render_resident_layernorm_native_c``) and the tests derive the frozen
    row/envelope spans from. 528 has THREE reads (x + affine gamma/beta) and ONE
    write (the normalized row); 527 has ONE read (that LN row) and ONE write (the
    776B envelope). The only writes are the 528 ln_out and the 527 envelope --
    the LayerNorm output flows device-resident into 527 with NO host round-trip.
    """
    def rec(mode, operand, role, direction, offset, span, pre, post,
            storage_bytes):
        return {
            "mode": mode, "operand": operand, "storage_role": role,
            "direction": direction, "offset": offset, "span": span,
            "pre_action": pre, "post_action": post,
            "storage_bytes": storage_bytes,
        }

    row = _ROW_BYTES
    return (
        # 528 LayerNorm: read x + gamma + beta, write the normalized row.
        rec(528, "x", "x", "read", 0, row, "invalidate", "none", row),
        rec(528, "gamma", "gamma", "read", 0, row, "invalidate", "none", row),
        rec(528, "beta", "beta", "read", 0, row, "invalidate", "none", row),
        rec(528, "y", "ln_out", "write", 0, row, "none", "flush", row),
        # 527 LN requant: read the LN row, write the u8 envelope (no host
        # round-trip between the two).
        rec(527, "ln_out", "ln_out", "read", 0, row, "invalidate", "none", row),
        rec(527, "envelope", "ln_envelope", "write", 0, _ENVELOPE_BYTES,
            "none", "flush", _ENVELOPE_BYTES),
    )


def _geometry_from_ledger() -> dict:
    """Derive the frozen row/envelope byte spans from the ledger records ONLY --
    the single source the generated C consumes. Every 528 operand fixes the row
    byte span; the 527 envelope write fixes the envelope span. The renderer
    refuses to emit rather than silently pick one if the ledger is not
    single-valued on the row geometry."""
    ledger = layernorm_cache_range_ledger()
    row_spans = {r["span"] for r in ledger if r["mode"] == 528}
    env_spans = {r["span"] for r in ledger
                 if r["mode"] == 527 and r["direction"] == "write"}
    if len(row_spans) != 1 or len(env_spans) != 1:
        raise ValueError(f"LN ledger geometry is not single-valued: "
                         f"row={row_spans} envelope={env_spans}")
    (row,), (env,) = row_spans, env_spans
    return {"row_bytes": row, "envelope_bytes": env}


def _ledger_comment_block() -> str:
    """Render the ledger as a fixed-width C comment table -- the audit trail that
    every span/offset in the kernels below is the ledger's, not hand-typed."""
    lines = [
        " * layernorm_cache_range_ledger() -- the SINGLE source of these spans:",
        " *",
        " *   mode operand   role         dir    offset    span  pre/post",
    ]
    for r in layernorm_cache_range_ledger():
        lines.append(
            " *   %4d %-9s %-12s %-5s %7d %7d  %s/%s" % (
                r["mode"], r["operand"], r["storage_role"], r["direction"],
                r["offset"], r["span"], r["pre_action"], r["post_action"]))
    return "\n".join(lines)


def render_resident_layernorm_native_c() -> str:
    """Render the native resident LayerNorm source. Deterministic: the drift-pin
    test asserts the checked-in .c equals this output byte-for-byte, and the
    row/envelope #defines below are DERIVED from layernorm_cache_range_ledger()
    so a change to the ledger changes the generated C (and invalidates the
    object)."""
    g = _geometry_from_ledger()
    ledger_block = _ledger_comment_block()
    return r'''/* GENERATED from helion/_compiler/qualcomm/device/resident_layernorm_native.py
 *   -- DO NOT EDIT. Regenerate:
 *   python -c "from helion._compiler.qualcomm.device import \
 *     resident_layernorm_native as r; \
 *     print(r.render_resident_layernorm_native_c(), end='')" \
 *     > helion_resident_layernorm_native.c
 * A test (test_qualcomm_hexagon_f_a6_2_layernorm_native.py) asserts this file
 * still matches the renderer, exactly as the ABI/pack-format headers are pinned.
 *
 * F-A6.2: the two native resident LayerNorm glue kernels behind modes 528/527.
 * helion_resident_kernels.c routes those modes here. 527 forwards to the frozen
 * helion_resident_requant_u8 core (defined in the FROZEN
 * helion_resident_mlp_native.c) so it is byte-exact to the 516 numeric core
 * while carrying its own symbol/call-graph node. 528 is ONE shape-generic
 * strict-fp32 LayerNorm reused for ln_1 and ln_2 with gamma/beta as ordinary
 * operands. Bound to B's F-B7.3 native freeze. -ffp-contract=off at build.
 *
''' + ledger_block + r'''
 *
 * The row/envelope byte spans below are the ledger-derived frozen numbers; 528
 * reads x/gamma/beta and writes the normalized row (HELION_LN_ROW_BYTES), 527
 * reads that row and writes the u8 envelope (HELION_LN_ENVELOPE_BYTES).
 * _Static_assert binds the envelope layout (u8[N] + azp int32 + ascale fp32) to
 * these byte spans so the kernels and the ledger can never silently diverge.
 */
#include <math.h>

#include "helion_hexagon_abi.h"
#include "helion_pack_format.h"

/* ---- ledger-derived frozen LayerNorm geometry (F-B7 470fc8c9) -------------
 * DERIVED by resident_layernorm_native.layernorm_cache_range_ledger(); the
 * numbers are emitted from the ledger, never hand-typed here. */
#define HELION_LN_ROW_BYTES        ''' + str(g["row_bytes"]) + r'''  /* HIDDEN*4 */
#define HELION_LN_ENVELOPE_BYTES   ''' + str(g["envelope_bytes"]) + r'''  /* HIDDEN + azp i32 + ascale f32 */
#define HELION_LN_ROW_ELEMS        (HELION_LN_ROW_BYTES / 4)
_Static_assert(HELION_LN_ENVELOPE_BYTES == HELION_LN_ROW_ELEMS + 8,
               "LN envelope = u8[N] + azp int32 + ascale fp32");

/* Frozen 516 requant core (defined in the FROZEN helion_resident_mlp_native.c).
 * 527 forwards to it, keeping its OWN symbol/call-graph node below while reusing
 * the proven numerics -- NO second copy of the requant arithmetic. */
int helion_resident_requant_u8(
        int M, int N,
        const unsigned char *in0, int in0_elements,
        unsigned char *out0, int out0_elements);

/* ---- mode 528: shape-generic strict-fp32 LayerNorm ------------------------
 * in0 = x fp32 [M,N] (in0_elements = M*N), in1 = gamma fp32 [N], in2 = beta
 * fp32 [N], out0 = y fp32 [M,N]. eps rides the dispatcher signature (1e-5).
 * Per row: fp32 mean; BIASED variance (÷N); inv = 1/sqrtf(var+eps);
 * y = (x-mean)*inv*gamma + beta. Every intermediate stays fp32 -- no fp64
 * upcast (F-B7 froze the fp32 compute order; the F-A5 softmax fp64 discipline
 * does NOT extrapolate to LayerNorm). ONE kernel serves ln_1 and ln_2: gamma
 * and beta are ordinary operands, no ln_1/ln_2 constant is bound. */
int helion_resident_layernorm_f32(
        int M, int N, float eps,
        const unsigned char *in0, int in0_elements,
        const unsigned char *in1, int in1_elements,
        const unsigned char *in2, int in2_elements,
        unsigned char *out0, int out0_elements) {
    if (M <= 0 || N <= 0) return HEX_KSTAT_BAD_M;
    if (in0_elements != M * N) return HEX_KSTAT_ACT_LEN;
    if (in1_elements != N) return HEX_KSTAT_ACT_LEN;
    if (in2_elements != N) return HEX_KSTAT_ACT_LEN;
    if (out0_elements != M * N) return HEX_KSTAT_OUT_LEN;
    if (!in0 || !in1 || !in2 || !out0) return HEX_ERR_NULL_USED_BUF;
    const float *x = (const float *)(const void *)in0;
    const float *gamma = (const float *)(const void *)in1;
    const float *beta = (const float *)(const void *)in2;
    float *y = (float *)(void *)out0;
    const float inv_n = 1.0f / (float)N;
    for (int m = 0; m < M; ++m) {
        const float *row = x + m * N;
        float *orow = y + m * N;
        float sum = 0.0f;
        for (int n = 0; n < N; ++n) sum += row[n];
        float mean = sum * inv_n;
        float vsum = 0.0f;
        for (int n = 0; n < N; ++n) {
            float d = row[n] - mean;
            vsum += d * d;
        }
        float var = vsum * inv_n;          /* biased (÷N) */
        float inv = 1.0f / sqrtf(var + eps);
        for (int n = 0; n < N; ++n)
            orow[n] = (row[n] - mean) * inv * gamma[n] + beta[n];
    }
    return HEX_OK;
}

/* ---- mode 527: LN out -> u8 envelope (own identity) -----------------------
 * Forwards to the frozen 516 requant core: in0 = LN out fp32 [M,N], out0 = the
 * full resident envelope (M*N + M*8 bytes: u8[M,N], azp int32[M] u8-domain,
 * ascale fp32[M]) so the consumer reads the qparam with no host-side
 * conversion. Byte-identical to what 516/526 produce on the same input while
 * carrying this distinct symbol/call-graph node. */
int helion_resident_ln_requant_u8(
        int M, int N,
        const unsigned char *in0, int in0_elements,
        unsigned char *out0, int out0_elements) {
    return helion_resident_requant_u8(M, N, in0, in0_elements, out0,
                                      out0_elements);
}
'''
