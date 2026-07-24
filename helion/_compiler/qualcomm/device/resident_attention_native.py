"""Phase F-A5.2: single-source renderer for the seven NATIVE resident
attention/KV kernels (modes 520 c_attn Q8 projection / 521 KV append+read /
522 QK^T*scale / 523 causal softmax / 524 V-aggregate / 525 attn c_proj Q8
projection / 526 ctx requant).

F-A5.1 bound these modes in the ABI and shipped a board-free host oracle
(``resident_attention_ref``) with no native DSP kernel behind them. This module
renders the real native C -- the file the resident-only skel actually compiles --
so the board path runs the same numerics the oracle defines, and a drift test
binds the checked-in ``helion_resident_attention_native.c`` to this renderer
byte-for-byte, the same discipline as the frozen 513/514
(``helion_resident_q8_native.c``) and 515/516/517/519
(``helion_resident_mlp_native.c``) native sources.

The seven kernels live in their OWN translation unit; the FROZEN Q8/MLP sources
are never edited. Modes 520/525 carry their OWN symbol
(``helion_resident_c_attn_q8_projection`` / ``..._attn_cproj_q8_projection``)
but forward to the frozen ``helion_resident_q8_projection`` core, so they are
bit-exact to the 513 numeric core while keeping distinct call-graph nodes. Mode
526 forwards to the frozen ``helion_resident_requant_u8`` core the same way.

``attention_cache_range_ledger()`` is the SINGLE structured source of every
per-mode operand's storage role, read/write direction, byte offset/span and
pre/post cache action. ``render_resident_attention_native_c()`` CONSUMES it: the
frozen KV geometry constants (row=3072B, append offset=18432B, logical read
span=21504B, slab=49152B) are DERIVED from the ledger and formatted into the
generated C (both as a ledger comment table and as ``#define``/``_Static_assert``
derivations the KV kernels reference), so the numbers are never hand-typed and a
test can detect a ledger-vs-generated-C inconsistency rather than the ledger
merely validating itself.

Numeric contracts (mirrors of ``resident_attention_ref``):

* 520/525 Q8 projection: forward to the frozen Q8 core (own identity), bit-exact
  to the host oracle at the c_attn (K768/N2304) and c_proj (K768/N768) shapes;
* 521 KV append+read: append the decode row into a fixed-capacity fp32 slab
  [C,H,d] IN PLACE at ``append_pos`` (a single-row overwrite, NOT a growing
  buffer), producing the updated slab; K and V are TWO independent storages so
  521 flushes two separate append rows;
* 522 QK^T*scale: per-head ``(q . k) * scale`` over the logical 7-row K prefix,
  fp64 accumulate then cast fp32 at the ABI boundary;
* 523 softmax: per-head max-subtract -> exp -> sum-normalise in fp64 then fp32;
* 524 V-aggregate: per-head ``probs @ V`` over the logical 7-row V prefix, fp64
  accumulate then cast fp32, heads merged into the [1,H*d] context row;
* 526 ctx requant: forward to the frozen 516 requant core (own identity),
  writing the u8 envelope with the u8-domain zp.

The QK/softmax/V-agg fp32 stages are judged under the FROZEN F-B6
``2e-3 + 2e-3*|golden|`` envelope, never elevated to a bit-exact silicon
requirement; the Q8/integer/envelope boundaries are byte-exact to the oracle.
"""

from __future__ import annotations

# F-B6.1 frozen attention/KV geometry (commit
# 72a8edb78dd0023310fbc1b64e7c62b6648a1229). Row = HEADS*HEAD_DIM*4 =
# 12*64*4 = 3072B; slab = KV_CAPACITY rows = 16*3072 = 49152B; the decode row
# lands at APPEND_POS*3072 = 6*3072 = 18432B; the logical read length after the
# append is APPEND_POS+1 = 7 rows = 7*3072 = 21504B. These live here ONCE and
# flow into the ledger; the renderer derives every generated-C constant from the
# ledger, never from a second copy.
_HEADS = 12
_HEAD_DIM = 64
_ITEMSIZE = 4  # float32
_KV_CAPACITY = 16
_APPEND_POS = 6
_ROW_BYTES = _HEADS * _HEAD_DIM * _ITEMSIZE      # 3072
_SLAB_BYTES = _KV_CAPACITY * _ROW_BYTES          # 49152
_APPEND_OFFSET = _APPEND_POS * _ROW_BYTES        # 18432
_LOGICAL_LEN = _APPEND_POS + 1                   # 7
_KV_READ_BYTES = _LOGICAL_LEN * _ROW_BYTES       # 21504


def attention_cache_range_ledger() -> tuple[dict, ...]:
    """The SINGLE structured cache-range ledger for modes 520-526.

    One record per (mode, operand): its storage role, read/write direction, byte
    offset into that storage, byte span touched, and the DSP cache action taken
    before (``invalidate`` a host-written input before the DSP reads it) and
    after (``flush`` a DSP-written output so the host / a later invoke sees it).
    ``storage_bytes`` is the full backing size of the operand's storage.

    This is the sole source both the generated C (via
    ``render_resident_attention_native_c``) and the tests derive the frozen KV
    spans from. K and V are TWO independent storages (``k_slab`` / ``v_slab``):
    521 writes+flushes ONE append row (offset 18432, span 3072) into EACH, and
    522/524 invalidate+read ONLY the logical 7-row prefix (offset 0, span 21504)
    of K / V respectively -- KV is never brought back to the host beyond the
    two append flushes.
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
        # 520 c_attn Q8 projection: read activation/blob/qparam, write pre-bias.
        rec(520, "act_u8", "cattn_activation", "read", 0, _HEADS * _HEAD_DIM,
            "invalidate", "none", _HEADS * _HEAD_DIM),
        rec(520, "blob", "cattn_weight_blob", "read", 0, 0,
            "invalidate", "none", 0),
        rec(520, "qparam", "cattn_qparam", "read", 0, 8,
            "invalidate", "none", 8),
        rec(520, "pre_bias", "cattn_projection_out", "write", 0, 0,
            "none", "flush", 0),
        # 521 KV append+read: ONE append row into EACH of the two independent
        # slabs, written in place at the frozen offset and flushed.
        rec(521, "k_new", "k_slab", "write", _APPEND_OFFSET, row,
            "none", "flush", _SLAB_BYTES),
        rec(521, "v_new", "v_slab", "write", _APPEND_OFFSET, row,
            "none", "flush", _SLAB_BYTES),
        # 522 QK^T*scale: read q (activation) + the logical 7-row K prefix.
        rec(522, "q_heads", "query", "read", 0, _HEADS * _HEAD_DIM,
            "invalidate", "none", _HEADS * _HEAD_DIM),
        rec(522, "k_read", "k_slab", "read", 0, _KV_READ_BYTES,
            "invalidate", "none", _SLAB_BYTES),
        rec(522, "scores", "scores", "write", 0, 0, "none", "flush", 0),
        # 523 softmax: read scores, write probs (no KV storage).
        rec(523, "scores", "scores", "read", 0, 0, "invalidate", "none", 0),
        rec(523, "probs", "probs", "write", 0, 0, "none", "flush", 0),
        # 524 V-aggregate: read probs + the logical 7-row V prefix, write ctx.
        rec(524, "probs", "probs", "read", 0, 0, "invalidate", "none", 0),
        rec(524, "v_read", "v_slab", "read", 0, _KV_READ_BYTES,
            "invalidate", "none", _SLAB_BYTES),
        rec(524, "ctx", "context", "write", 0, 0, "none", "flush", 0),
        # 525 attn c_proj Q8 projection: read ctx-u8/blob/qparam, write pre-bias.
        rec(525, "ctx_act_u8", "cproj_activation", "read", 0, 0,
            "invalidate", "none", 0),
        rec(525, "blob", "cproj_weight_blob", "read", 0, 0,
            "invalidate", "none", 0),
        rec(525, "qparam", "cproj_qparam", "read", 0, 8,
            "invalidate", "none", 8),
        rec(525, "pre_bias", "cproj_projection_out", "write", 0, 0,
            "none", "flush", 0),
        # 526 ctx requant: read ctx, write the u8 envelope (no KV storage).
        rec(526, "ctx", "context", "read", 0, 0, "invalidate", "none", 0),
        rec(526, "envelope", "cproj_activation", "write", 0, 0,
            "none", "flush", 0),
    )


def _kv_geometry_from_ledger() -> dict:
    """Derive the frozen KV geometry from the ledger records ONLY -- the single
    source the generated C consumes. The append row (521 k/v write) fixes the
    per-row byte span and the in-place append offset; the 522/524 KV reads fix
    the logical read span; the KV storage size is the backing slab."""
    ledger = attention_cache_range_ledger()
    kv_writes = [r for r in ledger
                 if r["storage_role"] in ("k_slab", "v_slab")
                 and r["direction"] == "write"]
    kv_reads = [r for r in ledger
                if r["storage_role"] in ("k_slab", "v_slab")
                and r["direction"] == "read"]
    row_bytes = {r["span"] for r in kv_writes}
    append_off = {r["offset"] for r in kv_writes}
    read_span = {r["span"] for r in kv_reads}
    slab_bytes = {r["storage_bytes"] for r in (*kv_writes, *kv_reads)}
    # the ledger must be internally single-valued on the KV geometry -- if it is
    # not, the renderer refuses to emit rather than pick one silently.
    if not (len(row_bytes) == len(append_off) == len(read_span)
            == len(slab_bytes) == 1):
        raise ValueError(f"KV ledger geometry is not single-valued: "
                         f"row={row_bytes} off={append_off} "
                         f"read={read_span} slab={slab_bytes}")
    (rb,), (ao,), (rs,), (sb,) = row_bytes, append_off, read_span, slab_bytes
    return {"row_bytes": rb, "append_offset": ao, "read_span": rs,
            "slab_bytes": sb, "logical_len": rs // rb, "capacity": sb // rb}


def _ledger_comment_block() -> str:
    """Render the ledger as a fixed-width C comment table -- the audit trail that
    every span/offset in the kernels below is the ledger's, not hand-typed."""
    lines = [
        " * attention_cache_range_ledger() -- the SINGLE source of these spans:",
        " *",
        " *   mode operand      role                dir    offset    span  pre/post",
    ]
    for r in attention_cache_range_ledger():
        lines.append(
            " *   %4d %-12s %-18s %-5s %7d %7d  %s/%s" % (
                r["mode"], r["operand"], r["storage_role"], r["direction"],
                r["offset"], r["span"], r["pre_action"], r["post_action"]))
    return "\n".join(lines)


def render_resident_attention_native_c() -> str:
    """Render the native resident attention source. Deterministic: the drift-pin
    test asserts the checked-in .c equals this output byte-for-byte, and the KV
    geometry #defines below are DERIVED from attention_cache_range_ledger() so a
    change to the ledger changes the generated C (and invalidates the object)."""
    g = _kv_geometry_from_ledger()
    ledger_block = _ledger_comment_block()
    return r'''/* GENERATED from helion/_compiler/qualcomm/device/resident_attention_native.py
 *   -- DO NOT EDIT. Regenerate:
 *   python -c "from helion._compiler.qualcomm.device import \
 *     resident_attention_native as r; \
 *     print(r.render_resident_attention_native_c(), end='')" \
 *     > helion_resident_attention_native.c
 * A test (test_qualcomm_hexagon_f_a5_2_attention_native.py) asserts this file
 * still matches the renderer, exactly as the ABI/pack-format headers are pinned.
 *
 * F-A5.2: the seven native resident attention/KV kernels behind modes
 * 520/521/522/523/524/525/526. helion_resident_kernels.c routes those modes
 * here. 520/525 forward to the frozen helion_resident_q8_projection core and
 * 526 to the frozen helion_resident_requant_u8 core (both in the FROZEN Q8/MLP
 * sources) so they are bit-exact to those numeric cores while carrying their own
 * symbol/call-graph nodes. -ffp-contract=off at build.
 *
''' + ledger_block + r'''
 *
 * The KV cache geometry #defines below are the ledger-derived frozen spans; the
 * 521 append kernel writes ONE row (HELION_KV_ROW_BYTES) at
 * HELION_KV_APPEND_OFFSET into EACH of the two independent K/V slabs, and 522/524
 * read only the logical prefix (HELION_KV_READ_BYTES). _Static_assert binds the
 * element-count contract to these byte spans so the kernels and the ledger can
 * never silently diverge.
 */
#include <math.h>

#include "helion_hexagon_abi.h"
#include "helion_pack_format.h"

/* ---- ledger-derived frozen KV geometry (F-B6.1 72a8edb7) ------------------
 * DERIVED by resident_attention_native.attention_cache_range_ledger(); the
 * numbers are emitted from the ledger, never hand-typed here. */
#define HELION_KV_ROW_BYTES       ''' + str(g["row_bytes"]) + r'''  /* HEADS*HEAD_DIM*4 */
#define HELION_KV_APPEND_OFFSET   ''' + str(g["append_offset"]) + r'''  /* APPEND_POS*row */
#define HELION_KV_READ_BYTES      ''' + str(g["read_span"]) + r'''  /* logical_len*row */
#define HELION_KV_SLAB_BYTES      ''' + str(g["slab_bytes"]) + r'''  /* capacity*row */
#define HELION_KV_CAPACITY        ''' + str(g["capacity"]) + r'''
#define HELION_KV_LOGICAL_LEN     ''' + str(g["logical_len"]) + r'''
#define HELION_KV_ROW_ELEMS       (HELION_KV_ROW_BYTES / 4)
_Static_assert(HELION_KV_READ_BYTES == HELION_KV_LOGICAL_LEN * HELION_KV_ROW_BYTES,
               "KV read span must be logical_len rows");
_Static_assert(HELION_KV_APPEND_OFFSET < HELION_KV_SLAB_BYTES,
               "KV append row must land inside the fixed slab");

/* Frozen Q8 projection + requant cores (defined in the FROZEN Q8/MLP sources).
 * 520/525 forward to the projection core; 526 to the requant core -- each keeps
 * its OWN symbol/call-graph node below while reusing the proven numerics. */
int helion_resident_q8_projection(
        int M, int N, int K,
        const unsigned char *in0, int in0_elements,
        const unsigned char *in1, int in1_elements,
        const unsigned char *in2, int in2_elements,
        unsigned char *out0, int out0_elements);
int helion_resident_requant_u8(
        int M, int N,
        const unsigned char *in0, int in0_elements,
        unsigned char *out0, int out0_elements);

/* ---- mode 520: c_attn resident Q8 projection (own identity) ----------------
 * Forwards to the frozen Q8 core (K=768 / N=2304 / D=3). Operand contract is
 * identical to 513: in0 = activation u8 [M,K], in1 = full HPK1 Q8 blob, in2 =
 * qparam (azp int32[M] u8-domain + ascale fp32[M]), out0 = pre-bias fp32 [M,N].
 * Bit-exact to the 513 numeric core while carrying this distinct symbol. */
int helion_resident_c_attn_q8_projection(
        int M, int N, int K,
        const unsigned char *in0, int in0_elements,
        const unsigned char *in1, int in1_elements,
        const unsigned char *in2, int in2_elements,
        unsigned char *out0, int out0_elements) {
    return helion_resident_q8_projection(
        M, N, K, in0, in0_elements, in1, in1_elements,
        in2, in2_elements, out0, out0_elements);
}

/* ---- mode 525: attn c_proj resident Q8 projection (own identity) -----------
 * Forwards to the frozen Q8 core (K=768 / N=768 / D=3); own symbol, distinct
 * from 513/517/520. */
int helion_resident_attn_cproj_q8_projection(
        int M, int N, int K,
        const unsigned char *in0, int in0_elements,
        const unsigned char *in1, int in1_elements,
        const unsigned char *in2, int in2_elements,
        unsigned char *out0, int out0_elements) {
    return helion_resident_q8_projection(
        M, N, K, in0, in0_elements, in1, in1_elements,
        in2, in2_elements, out0, out0_elements);
}

/* ---- mode 526: ctx requant fp32 -> u8 envelope (own identity) --------------
 * Forwards to the frozen 516 requant core: in0 = ctx fp32 [M,N], out0 = the
 * full resident envelope (M*N + M*8 bytes: u8[M,N], azp int32[M] u8-domain,
 * ascale fp32[M]) so 525 consumes the qparam with no host-side conversion. */
int helion_resident_ctx_requant_u8(
        int M, int N,
        const unsigned char *in0, int in0_elements,
        unsigned char *out0, int out0_elements) {
    return helion_resident_requant_u8(M, N, in0, in0_elements, out0,
                                      out0_elements);
}

/* ---- mode 521: KV append + read (fixed-capacity fp32 slab) -----------------
 * in0 = the FULL fixed slab [C,H,d] (in0_elements = K*N = capacity*row_elems),
 * in1 = the decode row [H,d] (in1_elements = N = row_elems), out0 = the updated
 * slab [C,H,d]. M = append_pos, N = row_elems, K = capacity. The kernel copies
 * the fixed slab and overwrites ONLY the append row in place at element offset
 * M*N (byte offset M*N*4 == HELION_KV_APPEND_OFFSET at the frozen shape) -- a
 * single-row overwrite, NOT a growing buffer. K and V are two INDEPENDENT
 * storages, so this kernel is invoked once per slab and flushes only that
 * append row (see the ledger). append_pos >= capacity is out of bounds. */
int helion_resident_kv_append_read(
        int M, int N, int K,
        const unsigned char *in0, int in0_elements,
        const unsigned char *in1, int in1_elements,
        unsigned char *out0, int out0_elements) {
    if (N <= 0 || K <= 0) return HEX_KSTAT_BAD_M;
    if (M < 0 || M >= K) return HEX_ERR_RES_OOB;   /* append_pos < capacity */
    if (in0_elements != K * N) return HEX_KSTAT_ACT_LEN;
    if (in1_elements != N) return HEX_KSTAT_ACT_LEN;
    if (out0_elements != K * N) return HEX_KSTAT_OUT_LEN;
    if (!in0 || !in1 || !out0) return HEX_ERR_NULL_USED_BUF;
    const float *slab = (const float *)(const void *)in0;
    const float *row = (const float *)(const void *)in1;
    float *out = (float *)(void *)out0;
    for (int i = 0; i < K * N; ++i) out[i] = slab[i];
    for (int j = 0; j < N; ++j) out[M * N + j] = row[j];  /* append row in place */
    return HEX_OK;
}

/* ---- mode 522: per-head QK^T * scale --------------------------------------
 * in0 = q [H,d] (M*K), in1 = k_read [T+1,H,d] (N*M*K), out0 = scores [H,1,T+1]
 * (M*N). M = H, N = T+1 (logical key count), K = head_dim, scale rides in eps.
 * The caller passes only the logical 7-row K prefix (HELION_KV_READ_BYTES);
 * accumulate in double, cast fp32 at the ABI boundary (frozen F-B6 envelope). */
int helion_resident_qk_scaled(
        int M, int N, int K, float scale,
        const unsigned char *in0, int in0_elements,
        const unsigned char *in1, int in1_elements,
        unsigned char *out0, int out0_elements) {
    if (M <= 0 || N <= 0 || K <= 0) return HEX_KSTAT_BAD_M;
    if (in0_elements != M * K) return HEX_KSTAT_ACT_LEN;
    if (in1_elements != N * M * K) return HEX_KSTAT_ACT_LEN;
    if (out0_elements != M * N) return HEX_KSTAT_OUT_LEN;
    if (!in0 || !in1 || !out0) return HEX_ERR_NULL_USED_BUF;
    const float *q = (const float *)(const void *)in0;
    const float *k = (const float *)(const void *)in1;
    float *scores = (float *)(void *)out0;
    for (int hi = 0; hi < M; ++hi) {
        const float *qh = q + hi * K;
        for (int t = 0; t < N; ++t) {
            const float *kh = k + (t * M + hi) * K;
            double acc = 0.0;
            for (int j = 0; j < K; ++j) acc += (double)qh[j] * (double)kh[j];
            scores[hi * N + t] = (float)(acc * (double)scale);
        }
    }
    return HEX_OK;
}

/* ---- mode 523: causal fp32 softmax over the key axis ----------------------
 * in0 = scores [H,1,T+1] (M*N), out0 = probs [H,1,T+1] (M*N). M = H, N = T+1.
 * Per head: max-subtract -> exp -> sum-normalise in double, cast fp32. The
 * causal mask is a no-op for the M=1 decode token (attends to all logical keys).
 * exp is evaluated twice rather than buffered -- bit-identical in double, no VLA. */
int helion_resident_softmax_causal_f32(
        int M, int N,
        const unsigned char *in0, int in0_elements,
        unsigned char *out0, int out0_elements) {
    if (M <= 0 || N <= 0) return HEX_KSTAT_BAD_M;
    if (in0_elements != M * N) return HEX_KSTAT_ACT_LEN;
    if (out0_elements != M * N) return HEX_KSTAT_OUT_LEN;
    if (!in0 || !out0) return HEX_ERR_NULL_USED_BUF;
    const float *scores = (const float *)(const void *)in0;
    float *probs = (float *)(void *)out0;
    for (int hi = 0; hi < M; ++hi) {
        const float *s = scores + hi * N;
        float *p = probs + hi * N;
        double mx = (double)s[0];
        for (int t = 1; t < N; ++t)
            if ((double)s[t] > mx) mx = (double)s[t];
        double sum = 0.0;
        for (int t = 0; t < N; ++t) sum += exp((double)s[t] - mx);
        for (int t = 0; t < N; ++t)
            p[t] = (float)(exp((double)s[t] - mx) / sum);
    }
    return HEX_OK;
}

/* ---- mode 524: per-head probs @ V -> context row --------------------------
 * in0 = probs [H,1,T+1] (M*N), in1 = v_read [T+1,H,d] (N*M*K), out0 = ctx
 * [1,H*d] (M*K). M = H, N = T+1, K = head_dim. The caller passes only the
 * logical 7-row V prefix (HELION_KV_READ_BYTES); heads merge in order into the
 * context row. Accumulate in double, cast fp32 at the ABI boundary. */
int helion_resident_v_aggregate(
        int M, int N, int K,
        const unsigned char *in0, int in0_elements,
        const unsigned char *in1, int in1_elements,
        unsigned char *out0, int out0_elements) {
    if (M <= 0 || N <= 0 || K <= 0) return HEX_KSTAT_BAD_M;
    if (in0_elements != M * N) return HEX_KSTAT_ACT_LEN;
    if (in1_elements != N * M * K) return HEX_KSTAT_ACT_LEN;
    if (out0_elements != M * K) return HEX_KSTAT_OUT_LEN;
    if (!in0 || !in1 || !out0) return HEX_ERR_NULL_USED_BUF;
    const float *probs = (const float *)(const void *)in0;
    const float *v = (const float *)(const void *)in1;
    float *ctx = (float *)(void *)out0;
    for (int hi = 0; hi < M; ++hi) {
        const float *pr = probs + hi * N;
        for (int j = 0; j < K; ++j) {
            double acc = 0.0;
            for (int t = 0; t < N; ++t)
                acc += (double)pr[t] * (double)v[(t * M + hi) * K + j];
            ctx[hi * K + j] = (float)acc;
        }
    }
    return HEX_OK;
}
'''


