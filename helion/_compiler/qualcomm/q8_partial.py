"""``Q8_PARTIAL_U8_V1``: the int8 vrmpy integer out-gate.

One kernel mode, one exact definition, no floating point anywhere::

    partial[m, d, n] = SUM(k = d*256 .. d*256+255) act_u8[m, k] * weight_i8[k, n]

    out: int32 [M, D = K/256, N], memory order [m][d][n] with n fastest

Deliberately NOT in this mode -- each is a separate, versioned decision:

* **no zero-point correction and no sumw consumption.** The committed backend
  contract is uint8 activation x int8 weight with no offset; signed/asymmetric
  activation needs a ``-zp*sum(w_col)`` term that is a real contract EXTENSION
  (deferred "(ii)" in ``tolerance.py``). Adding it silently here would change
  what this mode means. The blob's sumw section is still validated -- it just is
  not read.
* **no activation or weight scale, and no cross-K-block integer merge.** The
  weight scale is per (K-block, column), so summing K-blocks in the integer
  domain before scaling would apply one block's scale to another's partial. The
  float epilogue is a later milestone and belongs outside this kernel::

      out[m,n] = act_scale[m] * SUM_d( partial[m,d,n] * weight_scale[d,n] )

  which keeps the committed per-ROW activation scale and still handles the
  per-K-block weight scale correctly.

Because the whole mode is integer, the judge is **bit-exact everywhere**. There
is no envelope, and the v73 qf32 caveat in ``NUMERICS.md`` does not apply: vrmpy
accumulates in int32 and never touches the float pipeline.
"""

from __future__ import annotations

import numpy as np

from . import pack_format as pf

# --- mode selector -----------------------------------------------------------
# A NEW mode. The legacy raw [M, N] path keeps its selector and its behaviour --
# this does not replace it, and nothing routes here by default.
MODE_DEFAULT = 0
MODE_Q8_PARTIAL_U8_V1 = 10

# --- kernel statuses (band 1..999; blob statuses 210-221 come from M5-A) ------
# Mode-contract violations, kept apart from the ABI's generic "too short" codes:
# these are EXACT-length requirements of this mode, not marshaling accidents, and
# a caller needs to tell "you sent the wrong size" from "the blob is corrupt".
HEX_KSTAT_IN2_NOT_EMPTY = 230  # in2 must be logically empty in v1
HEX_KSTAT_ACT_LEN = 231  # in0Len != M*K
HEX_KSTAT_OUT_LEN = 232  # out0Len != M*D*N*4
HEX_KSTAT_BAD_M = 233  # M <= 0
HEX_KSTAT_PARTIAL_RANGE = 234  # a partial escaped int32 (cannot happen; checked)

KSTAT_NAMES = {
    HEX_KSTAT_IN2_NOT_EMPTY: "in2 must be empty in Q8_PARTIAL_U8_V1",
    HEX_KSTAT_ACT_LEN: "in0Len != M*K (activation is uint8 [M, K])",
    HEX_KSTAT_OUT_LEN: "out0Len != M*(K/256)*N*4 (partial is int32 [M, D, N])",
    HEX_KSTAT_BAD_M: "M must be >= 1",
    HEX_KSTAT_PARTIAL_RANGE: "partial outside int32 range",
}


def partial_shape(m: int, k: int, n: int) -> tuple[int, int, int]:
    return (m, k // pf.K_BLOCK, n)


def partial_bytes(m: int, k: int, n: int) -> int:
    return m * (k // pf.K_BLOCK) * n * 4


def act_bytes(m: int, k: int) -> int:
    return m * k


def reference_partial(act: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Host golden: ``[M,K] uint8`` x ``[K,N] int8`` -> ``[M,D,N] int32``.

    Accumulated in **int64** and range-checked before narrowing, so the reference
    can never be the thing that overflowed. The per-block bound is
    ``256 * 255 * 127 = 8,290,560``, three orders inside int32 -- but it is
    asserted rather than trusted, because the bound depends on the K-block length
    and on the activation staying uint8, and both are contract terms that could
    move.
    """
    if act.dtype != np.uint8:
        raise ValueError(f"activation must be uint8, got {act.dtype}")
    if w.dtype != np.int8:
        raise ValueError(f"weight must be int8, got {w.dtype}")
    m, k = act.shape
    k2, n = w.shape
    if k != k2:
        raise ValueError(f"K mismatch: act {k} vs weight {k2}")
    d = k // pf.K_BLOCK
    a64 = act.astype(np.int64).reshape(m, d, pf.K_BLOCK)
    w64 = w.astype(np.int64).reshape(d, pf.K_BLOCK, n)
    # [m,d,K_BLOCK] x [d,K_BLOCK,n] -> [m,d,n]; einsum keeps the K-blocks apart,
    # which is the whole point of this mode.
    acc = np.einsum("mdk,dkn->mdn", a64, w64)
    lo, hi = np.iinfo(np.int32).min, np.iinfo(np.int32).max
    if acc.min() < lo or acc.max() > hi:
        raise OverflowError(
            f"partial outside int32: [{acc.min()}, {acc.max()}] -- the K-block "
            f"length or the activation dtype contract must have moved"
        )
    return acc.astype(np.int32)


# --- C sources ---------------------------------------------------------------
# The blob check mirrors `pack_format.validate_blob` and runs in the same order:
# identity, then agreement with the call, then the section map. Constants come
# from the generated header, so there is no second transcription to drift.
BLOB_CHECK_C = """
#include "helion_hexagon_abi.h"
#include "helion_pack_format.h"
#include "helion_q8_partial.h"

int hpk_check(const unsigned char* b, int blen, int K, int N, hpk_map* mp) {
    if (blen < HPK_HEADER_BYTES) return HEX_KSTAT_BLOB_TRUNCATED;
    const unsigned int* h = (const unsigned int*)(const void*)b;
    /* identity first: a foreign blob must be reported as foreign, not as bad
     * offsets. */
    if (h[HPK_W_MAGIC] != HPK_MAGIC) return HEX_KSTAT_BLOB_BAD_MAGIC;
    if (h[HPK_W_ENDIAN_PROBE] != HPK_ENDIAN_PROBE) return HEX_KSTAT_BLOB_BAD_MAGIC;
    if (!(h[HPK_W_FLAGS] & HPK_FLAG_LE)) return HEX_KSTAT_BLOB_BAD_MAGIC;
    if (h[HPK_W_FORMAT_VERSION] != HPK_FORMAT_VERSION) return HEX_KSTAT_BLOB_BAD_VERSION;
    {
        unsigned int lid = h[HPK_W_LAYOUT_ID];
        if (lid != HPK_LAYOUT_HELION_Q8X4X2_KBLOCK_V1) {
            if (lid == HPK_LAYOUT_HELION_Q4X4X2_KBLOCK_V1 ||
                lid == HPK_LAYOUT_PROTO_Q8X4X2_NBLOCK_V1)
                return HEX_KSTAT_BLOB_LAYOUT_UNSUPPORTED;
            return HEX_KSTAT_BLOB_LAYOUT_UNKNOWN;
        }
    }
    if (h[HPK_W_DTYPE_ID] != HPK_DT_INT8) return HEX_KSTAT_BLOB_BAD_DTYPE;
    /* agreement with the call */
    if ((int)h[HPK_W_K] != K || (int)h[HPK_W_N] != N) return HEX_KSTAT_BLOB_SHAPE_MISMATCH;
    if (K <= 0 || N <= 0) return HEX_KSTAT_BLOB_SHAPE_MISMATCH;
    if ((K % HPK_K_BLOCK) != 0 || (N % HPK_N_TILE) != 0) return HEX_KSTAT_BLOB_SHAPE_MISMATCH;
    if (h[HPK_W_K_BLOCK] != HPK_K_BLOCK || h[HPK_W_N_TILE] != HPK_N_TILE ||
        h[HPK_W_LANES] != HPK_LANES || h[HPK_W_KJ] != HPK_KJ ||
        h[HPK_W_NBLK_TILE] != HPK_NBLK_TILE ||
        h[HPK_W_HEADER_BYTES] != HPK_HEADER_BYTES) return HEX_KSTAT_BLOB_BAD_GEOMETRY;
    if (h[HPK_W_ALIGN] != HPK_SECTION_ALIGN) return HEX_KSTAT_BLOB_BAD_ALIGN;
    /* section map */
    {
        int D = K / HPK_K_BLOCK;
        int elems = D * N;
        unsigned int po = h[HPK_W_PACKED_OFF], pb = h[HPK_W_PACKED_BYTES];
        unsigned int so = h[HPK_W_SCALE_OFF], sb = h[HPK_W_SCALE_BYTES];
        unsigned int uo = h[HPK_W_SUMW_OFF], ub = h[HPK_W_SUMW_BYTES];
        unsigned int tb = h[HPK_W_TOTAL_BYTES];
        if ((int)h[HPK_W_SCALE_ELEMS] != elems || (int)h[HPK_W_SUMW_ELEMS] != elems)
            return HEX_KSTAT_BLOB_BAD_ELEMS;
        if (h[HPK_W_SCALE_DTYPE_ID] != HPK_DT_FP32 ||
            h[HPK_W_SUMW_DTYPE_ID] != HPK_DT_INT32) return HEX_KSTAT_BLOB_BAD_DTYPE;
        if (pb != (unsigned int)K * (unsigned int)N ||
            sb != (unsigned int)elems * 4u ||
            ub != (unsigned int)elems * 4u) return HEX_KSTAT_BLOB_BAD_SECTION;
        if ((po % HPK_SECTION_ALIGN) || (so % HPK_SECTION_ALIGN) ||
            (uo % HPK_SECTION_ALIGN)) return HEX_KSTAT_BLOB_BAD_ALIGN;
        if (po < HPK_HEADER_BYTES || so < HPK_HEADER_BYTES || uo < HPK_HEADER_BYTES)
            return HEX_KSTAT_BLOB_BAD_SECTION;
        if (po + pb > tb || so + sb > tb || uo + ub > tb) return HEX_KSTAT_BLOB_BAD_SECTION;
        /* pairwise disjoint (three sections: check the three pairs directly) */
        if (!(po + pb <= so || so + sb <= po)) return HEX_KSTAT_BLOB_BAD_SECTION;
        if (!(po + pb <= uo || uo + ub <= po)) return HEX_KSTAT_BLOB_BAD_SECTION;
        if (!(so + sb <= uo || uo + ub <= so)) return HEX_KSTAT_BLOB_BAD_SECTION;
        {   /* CANONICAL offsets, not merely self-consistent ones -- see the
             * matching rule in pack_format.validate_blob. */
            unsigned int cpo = HPK_HEADER_BYTES;
            unsigned int cso = (cpo + pb + HPK_SECTION_ALIGN - 1u) /
                               HPK_SECTION_ALIGN * HPK_SECTION_ALIGN;
            unsigned int cuo = (cso + sb + HPK_SECTION_ALIGN - 1u) /
                               HPK_SECTION_ALIGN * HPK_SECTION_ALIGN;
            if (po != cpo || so != cso || uo != cuo) return HEX_KSTAT_BLOB_BAD_SECTION;
            if (tb != cuo + ub) return HEX_KSTAT_BLOB_BAD_TOTAL;
        }
        if ((int)tb != (int)(uo + ub) && (int)tb != (int)(so + sb) &&
            (int)tb != (int)(po + pb)) return HEX_KSTAT_BLOB_BAD_TOTAL;
        if (blen < (int)tb) return HEX_KSTAT_BLOB_TRUNCATED;
        {   /* Reserved words are reserved: a future field may claim one, and a
             * blob already carrying data there would be silently reinterpreted
             * at that point rather than rejected now. */
            int w;
            for (w = HPK_RESERVED_FROM; w < HPK_HEADER_WORDS; ++w)
                if (h[w] != 0u) return HEX_KSTAT_BLOB_RESERVED_NONZERO;
        }
        {   /* Alignment gaps must be zero. At every accepted shape the gaps are
             * EMPTY (K*N and (K/256)*N*4 are both multiples of 128), so these
             * loops normally run zero times -- they guard a geometry change.
             * Non-zero gap bytes are unaccounted data inside a length-checked
             * blob, so they are refused rather than ignored. */
            unsigned int g;
            for (g = HPK_HEADER_BYTES; g < po; ++g)
                if (b[g]) return HEX_KSTAT_BLOB_PAD_NONZERO;
            for (g = po + pb; g < so; ++g)
                if (b[g]) return HEX_KSTAT_BLOB_PAD_NONZERO;
            for (g = so + sb; g < uo; ++g)
                if (b[g]) return HEX_KSTAT_BLOB_PAD_NONZERO;
        }
        mp->packed_off = (int)po; mp->scale_off = (int)so;
        mp->sumw_off = (int)uo;   mp->d = D;
    }
    return HEX_OK;
}
"""

# PATH_SLOW: the on-board golden. Reads the packed body through the CLOSED-FORM
# address formula -- calling a production unpack first would hide exactly the
# address bug this path exists to catch.
KERNEL_SLOW_C = """
/* PATH_SLOW: scalar, coordinate-addressed straight into the packed body.
 * Accumulates in long long and range-checks before narrowing, so the reference
 * path cannot itself rely on (or hide) a signed overflow. */
int q8_partial_slow(const unsigned char* act, const signed char* wp,
                           int* out, int M, int K, int N) {
    const int D = K / 256;
    for (int m = 0; m < M; ++m) {
        for (int d = 0; d < D; ++d) {
            for (int n = 0; n < N; ++n) {
                const int nt = n / 64, nb = (n % 64) / 32, lane = n % 32;
                long long acc = 0;
                for (int kk = 0; kk < 256; ++kk) {
                    const int kc = kk / 4, j = kk % 4;
                    const long v = (long)(((nt * D + d) * 2 + nb) * 64 + kc);
                    const long flat = (v * 32 + lane) * 4 + j;
                    acc += (long long)act[m * K + d * 256 + kk] *
                           (long long)wp[flat];
                }
                if (acc > 2147483647LL || acc < -2147483648LL)
                    return HEX_KSTAT_PARTIAL_RANGE;
                out[(m * D + d) * N + n] = (int)acc;
            }
        }
    }
    return HEX_OK;
}
"""

# PATH_FAST_FAKE: the vrmpy loop NEST with a scalar body. It validates the tile /
# K-block / lane / accumulator-reset arithmetic at bitwise-zero residual BEFORE
# any vector instruction exists, so a later divergence is attributable to an
# instruction rather than to the iteration structure.
KERNEL_FAST_FAKE_C = """
/* PATH_FAST_FAKE: identical loop nest to the HVX path, scalar body. */
int q8_partial_fast_fake(const unsigned char* act, const signed char* wp,
                                int* out, int M, int K, int N) {
    const int D = K / 256;
    const int n_tiles = N / 64;
    for (int m = 0; m < M; ++m) {
        for (int nt = 0; nt < n_tiles; ++nt) {
            for (int d = 0; d < D; ++d) {
                const signed char* wb = wp + (long)((nt * D + d) * 2) * 64 * 128;
                const unsigned char* ar = act + m * K + d * 256;
                int acc[2][32];
                for (int nb = 0; nb < 2; ++nb)
                    for (int l = 0; l < 32; ++l) acc[nb][l] = 0;
                for (int kc = 0; kc < 64; ++kc) {
                    for (int nb = 0; nb < 2; ++nb) {
                        const signed char* wv = wb + (long)(nb * 64 + kc) * 128;
                        for (int l = 0; l < 32; ++l) {
                            int s = 0;
                            for (int j = 0; j < 4; ++j)
                                s += (int)ar[kc * 4 + j] * (int)wv[l * 4 + j];
                            acc[nb][l] += s;
                        }
                    }
                }
                int* o = out + (long)(m * D + d) * N + nt * 64;
                for (int nb = 0; nb < 2; ++nb)
                    for (int l = 0; l < 32; ++l) o[nb * 32 + l] = acc[nb][l];
            }
        }
    }
    return HEX_OK;
}
"""

# PATH_FAST: the real thing. One vrmpy pair per K-chunk, two accumulators (the
# 2-N-block tile the layout was built around), int32 lanes throughout.
KERNEL_HVX_C = """
#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <string.h>
/* PATH_FAST: true HVX vrmpy.
 *
 * Q6_Vw_vrmpyacc_VwVubVb(acc, Vu, Vv): for each 32-bit lane L,
 *   acc.w[L] += SUM(j=0..3) Vu.ub[4L+j] * Vv.b[4L+j]
 *
 * which is exactly the layout's inner shape: splat 4 consecutive activation
 * bytes (k = d*256 + kc*4 + j) across all lanes, and the packed weight vector
 * holds w[k, col(L)] at byte 4L+j. So one instruction does 32 columns x 4 K.
 * uint8 x int8 is the instruction's native signedness -- no conversion, no
 * float, no qf32.
 *
 * Accumulators are reset per (m, n_tile, d) and stored at the end of that
 * K-block: this mode must NOT carry an accumulator across K-blocks, because
 * each block has its own weight scale downstream. */
int q8_partial_hvx(const unsigned char* act, const signed char* wp,
                          int* out, int M, int K, int N) {
    const int D = K / 256;
    const int n_tiles = N / 64;
    for (int m = 0; m < M; ++m) {
        for (int nt = 0; nt < n_tiles; ++nt) {
            for (int d = 0; d < D; ++d) {
                const signed char* wb = wp + (long)((nt * D + d) * 2) * 64 * 128;
                const unsigned char* ar = act + m * K + d * 256;
                HVX_Vector a0 = Q6_V_vzero(), a1 = Q6_V_vzero();
                for (int kc = 0; kc < 64; ++kc) {
                    int a4;
                    memcpy(&a4, ar + kc * 4, 4);
                    HVX_Vector va = Q6_V_vsplat_R(a4);
                    a0 = Q6_Vw_vrmpyacc_VwVubVb(
                        a0, va, *(const HVX_UVector*)(wb + (long)(0 * 64 + kc) * 128));
                    a1 = Q6_Vw_vrmpyacc_VwVubVb(
                        a1, va, *(const HVX_UVector*)(wb + (long)(1 * 64 + kc) * 128));
                }
                int* o = out + (long)(m * D + d) * N + nt * 64;
                *(HVX_UVector*)(o) = a0;
                *(HVX_UVector*)(o + 32) = a1;
            }
        }
    }
    return HEX_OK;
}
"""

KERNELS = {
    "slow": ("q8_partial_slow", KERNEL_SLOW_C),
    "fast_fake": ("q8_partial_fast_fake", KERNEL_FAST_FAKE_C),
    "hvx": ("q8_partial_hvx", KERNEL_HVX_C),
}


def adapter_c(kernel_fn: str) -> str:
    """The mode's entry point, bound to exactly ONE compute function.

    One path per build, chosen at compile time: a build that contains all three
    and picks at runtime makes the disassembly ambiguous ("is that vrmpy in the
    path I ran?"), which is the one question the disassembly exists to answer.
    """
    return f"""#include "helion_hexagon_abi.h"
#include "helion_pack_format.h"
#include "helion_q8_partial.h"

/* Defined in the kernel translation unit; forward-declared here so this build
 * binds to exactly ONE compute path. */
int {kernel_fn}(const unsigned char*, const signed char*, int*, int, int, int);

int helion_kernel_entry(int mode, int M, int N, int K, float eps,
    const unsigned char* in0, int in0Len, const unsigned char* in1, int in1Len,
    const unsigned char* in2, int in2Len, unsigned char* out0, int out0Len) {{
    (void)eps; (void)in2;
    if (mode != HELION_MODE_Q8_PARTIAL_U8_V1) return HEX_ERR_BAD_MODE;
    if (M <= 0) return HEX_KSTAT_BAD_M;
    /* in2 is EMPTY in v1. Refusing a non-empty in2 keeps the door shut on
     * undefined metadata being read as if it meant something once the
     * zero-point extension lands. */
    if (in2Len != 0) return HEX_KSTAT_IN2_NOT_EMPTY;
    {{
        hpk_map mp;
        int rc = hpk_check(in1, in1Len, K, N, &mp);
        if (rc != HEX_OK) return rc;
        /* EXACT lengths, not ">=": a caller that sends a differently-shaped
         * activation or output buffer has a different idea of the shape, and
         * that must surface here rather than as wrong numbers. */
        if (in0Len != M * K) return HEX_KSTAT_ACT_LEN;
        if (out0Len != M * mp.d * N * 4) return HEX_KSTAT_OUT_LEN;
        if (!in0 || !in1 || !out0) return HEX_ERR_NULL_USED_BUF;
        return {kernel_fn}(in0, (const signed char*)(in1 + mp.packed_off),
                           (int*)(void*)out0, M, K, N);
    }}
}}
"""


def kernel_c(variant: str) -> str:
    """Full DSP-side source for one variant (blob check + that one kernel)."""
    if variant not in KERNELS:
        raise KeyError(f"unknown variant {variant!r} (have {sorted(KERNELS)})")
    _, body = KERNELS[variant]
    return BLOB_CHECK_C + body


def render_c_header() -> str:
    """Mode + kernel statuses, for the adapter. Generated, drift-tested."""
    stats = "\n".join(
        f"#define {name:<28} {value:<5} /* {KSTAT_NAMES[value]} */"
        for name, value in (
            ("HEX_KSTAT_IN2_NOT_EMPTY", HEX_KSTAT_IN2_NOT_EMPTY),
            ("HEX_KSTAT_ACT_LEN", HEX_KSTAT_ACT_LEN),
            ("HEX_KSTAT_OUT_LEN", HEX_KSTAT_OUT_LEN),
            ("HEX_KSTAT_BAD_M", HEX_KSTAT_BAD_M),
            ("HEX_KSTAT_PARTIAL_RANGE", HEX_KSTAT_PARTIAL_RANGE),
        )
    )
    return f"""/* GENERATED from helion/_compiler/qualcomm/q8_partial.py -- DO NOT EDIT.
 * Regenerate: python -c "from helion._compiler.qualcomm import q8_partial; \\
 *   print(q8_partial.render_c_header(), end='')" > helion_q8_partial.h
 */
#ifndef HELION_Q8_PARTIAL_H
#define HELION_Q8_PARTIAL_H

#define HELION_MODE_Q8_PARTIAL_U8_V1 {MODE_Q8_PARTIAL_U8_V1}

{stats}

/* Section map resolved from a validated blob header. The kernel and the adapter
 * are separate translation units, so this and hpk_check are declared here rather
 * than being static in one of them. */
typedef struct {{ int packed_off, scale_off, sumw_off, d; }} hpk_map;

int hpk_check(const unsigned char* blob, int blen, int K, int N, hpk_map* mp);

#endif /* HELION_Q8_PARTIAL_H */
"""
