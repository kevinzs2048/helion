"""``Q4_PARTIAL_U8_V1``: the int4 sibling of the int8 integer out-gate.

Same shape of contract as ``Q8_PARTIAL_U8_V1``, same output, one extra term::

    encoded_u4 = signed_q4 + 8                    (stored nibble, 0..15)

    partial[m, d, n] = SUM(k in K-block d) act_u8[m, k] * encoded_u4[k, n]
                       - 8 * SUM(k in K-block d) act_u8[m, k]

    out: int32 [M, D = K/256, N], memory order [m][d][n] with n fastest

The correction is exact and purely integer, because the midpoint is a CONSTANT
and factors straight out of the block sum::

    SUM a*(e-8) == SUM a*e - 8*SUM a

so the whole mode stays bit-judgeable, with no envelope anywhere. Note what the
correction is made of: the sum of ACTIVATIONS, not of weights. That distinction
matters -- the weight-sum term (``sumw``) belongs to the deferred zero-point
extension and is a different mechanism entirely; this one is the WEIGHT midpoint
being folded out, and it is recomputed per ``(m, d)`` because each K-block has
its own activation window.

Unchanged from the Q8 mode, deliberately: activation stays uint8, no scale of
either kind is applied, and K-blocks are never merged in the integer domain.

Range anchors (asserted, not assumed):

    encoded product   <= 256 * 255 * 15 =  979,200
    correction        <=   8 * 256 * 255 = 522,240
    signed result     <= 256 * 255 *  8 =  522,240
"""

from __future__ import annotations

import numpy as np

from . import pack_format as pf

MODE_Q4_PARTIAL_U8_V1 = 11

# Mode-contract statuses are shared with the Q8 mode (same meanings, one source).
HEX_KSTAT_IN2_NOT_EMPTY = pf.HEX_KSTAT_IN2_NOT_EMPTY
HEX_KSTAT_ACT_LEN = pf.HEX_KSTAT_ACT_LEN
HEX_KSTAT_OUT_LEN = pf.HEX_KSTAT_OUT_LEN
HEX_KSTAT_BAD_M = pf.HEX_KSTAT_BAD_M
HEX_KSTAT_PARTIAL_RANGE = pf.HEX_KSTAT_PARTIAL_RANGE
KSTAT_NAMES = pf.MODE_STATUS_NAMES

Q4_MIDPOINT = 8
Q4_MIN, Q4_MAX = -8, 7


def partial_shape(m: int, k: int, n: int) -> tuple[int, int, int]:
    return (m, k // pf.K_BLOCK, n)


def partial_bytes(m: int, k: int, n: int) -> int:
    return m * (k // pf.K_BLOCK) * n * 4


def reference_partial(act: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Host golden from the SIGNED logical values -- ``SUM act_u8 * signed_q4``.

    Deliberately NOT the encoded-minus-correction form the kernel computes. If
    the reference were written the same way as the kernel, the two would agree
    whenever the shared reasoning was wrong, and the identity
    ``SUM a*(e-8) == SUM a*e - 8*SUM a`` would never actually be tested. Here the
    golden asks the plain question and the kernel has to reach the same number by
    its own route.
    """
    if act.dtype != np.uint8:
        raise ValueError(f"activation must be uint8, got {act.dtype}")
    if w.dtype != np.int8:
        raise ValueError(f"weight carrier must be int8, got {w.dtype}")
    if w.size and (int(w.min()) < Q4_MIN or int(w.max()) > Q4_MAX):
        raise ValueError(
            f"symmetric int4 weight must be in [{Q4_MIN}, {Q4_MAX}], "
            f"got [{int(w.min())}, {int(w.max())}]"
        )
    m, k = act.shape
    k2, n = w.shape
    if k != k2:
        raise ValueError(f"K mismatch: act {k} vs weight {k2}")
    d = k // pf.K_BLOCK
    a64 = act.astype(np.int64).reshape(m, d, pf.K_BLOCK)
    w64 = w.astype(np.int64).reshape(d, pf.K_BLOCK, n)
    acc = np.einsum("mdk,dkn->mdn", a64, w64)
    lo, hi = np.iinfo(np.int32).min, np.iinfo(np.int32).max
    if acc.min() < lo or acc.max() > hi:
        raise OverflowError(f"partial outside int32: [{acc.min()}, {acc.max()}]")
    return acc.astype(np.int32)


def reference_actsum(act: np.ndarray) -> np.ndarray:
    """``actsum[m, d]`` -- the per-(row, K-block) activation sum, int64->int32."""
    m, k = act.shape
    s = act.astype(np.int64).reshape(m, k // pf.K_BLOCK, pf.K_BLOCK).sum(axis=2)
    assert int(s.max()) <= pf.K_BLOCK * 255
    return s.astype(np.int32)


# --- C sources ---------------------------------------------------------------
BLOB_CHECK_C = pf.BLOB_CHECK_C

# PATH_SLOW: the on-board golden. Addresses the packed NIBBLE directly through
# the closed-form formula -- unpacking first would hide the very address and
# parity bugs this path exists to catch -- and computes the ENCODED form plus the
# correction, which is the thing the host golden must be reached from.
KERNEL_SLOW_C = """
/* PATH_SLOW: scalar, coordinate-addressed straight into the packed nibbles.
 *
 *   v    = ((nt*D + d)*2 + nb)*64 + kc        128-byte vector index
 *   byte = (v >> 1)*128 + lane*4 + j
 *   half = v & 1                              0 -> low nibble, 1 -> high
 *
 * KCHUNK is 64 (even), so parity(v) == parity(kc): a byte always holds two
 * consecutive K-chunks of the SAME N-block. */
int q4_partial_slow(const unsigned char* act, const unsigned char* wp,
                    int* out, int M, int K, int N) {
    const int D = K / 256;
    for (int m = 0; m < M; ++m) {
        for (int d = 0; d < D; ++d) {
            /* recomputed per (m, d): each K-block has its own window */
            long long actsum = 0;
            for (int kk = 0; kk < 256; ++kk) actsum += act[m * K + d * 256 + kk];
            for (int n = 0; n < N; ++n) {
                const int nt = n / 64, nb = (n % 64) / 32, lane = n % 32;
                long long acc = 0;
                for (int kk = 0; kk < 256; ++kk) {
                    const int kc = kk / 4, j = kk % 4;
                    const long v = (long)(((nt * D + d) * 2 + nb) * 64 + kc);
                    const long byte = (v >> 1) * 128 + lane * 4 + j;
                    const unsigned int enc =
                        (v & 1) ? (unsigned int)(wp[byte] >> 4)
                                : (unsigned int)(wp[byte] & 0x0F);
                    acc += (long long)act[m * K + d * 256 + kk] * (long long)enc;
                }
                acc -= 8LL * actsum;
                if (acc > 2147483647LL || acc < -2147483648LL)
                    return HEX_KSTAT_PARTIAL_RANGE;
                out[(m * D + d) * N + n] = (int)acc;
            }
        }
    }
    return HEX_OK;
}
"""

# PATH_FAST_FAKE: the HVX loop NEST with a scalar body -- settles the tile,
# K-block, parity and correction arithmetic at bitwise-zero residual before any
# vector instruction exists.
KERNEL_FAST_FAKE_C = """
/* PATH_FAST_FAKE: identical loop nest to the HVX path, scalar body. */
int q4_partial_fast_fake(const unsigned char* act, const unsigned char* wp,
                         int* out, int M, int K, int N) {
    const int D = K / 256;
    const int n_tiles = N / 64;
    for (int m = 0; m < M; ++m) {
        for (int nt = 0; nt < n_tiles; ++nt) {
            for (int d = 0; d < D; ++d) {
                const unsigned char* wb = wp + (long)((nt * D + d) * 2) * 32 * 128;
                const unsigned char* ar = act + m * K + d * 256;
                int actsum = 0;
                for (int kk = 0; kk < 256; ++kk) actsum += ar[kk];
                int acc[2][32];
                for (int nb = 0; nb < 2; ++nb)
                    for (int l = 0; l < 32; ++l) acc[nb][l] = 0;
                /* 32 packed vectors per N-block: each carries K-chunks 2p (low)
                 * and 2p+1 (high). */
                for (int pv = 0; pv < 32; ++pv) {
                    for (int nb = 0; nb < 2; ++nb) {
                        const unsigned char* pvec = wb + (long)(nb * 32 + pv) * 128;
                        for (int l = 0; l < 32; ++l) {
                            int s = 0;
                            for (int j = 0; j < 4; ++j) {
                                const unsigned int byte = pvec[l * 4 + j];
                                s += (int)ar[(2 * pv) * 4 + j] * (int)(byte & 0x0F);
                                s += (int)ar[(2 * pv + 1) * 4 + j] * (int)(byte >> 4);
                            }
                            acc[nb][l] += s;
                        }
                    }
                }
                int* o = out + (long)(m * D + d) * N + nt * 64;
                for (int nb = 0; nb < 2; ++nb)
                    for (int l = 0; l < 32; ++l)
                        o[nb * 32 + l] = acc[nb][l] - 8 * actsum;
            }
        }
    }
    return HEX_OK;
}
"""

# PATH_FAST: nibbles are split INSIDE the vector registers -- one masked copy and
# one shifted copy of the loaded vector, each fed straight to vrmpy. No int8
# weight image is ever materialised in DDR or VTCM, so the streamed bytes really
# are half of q8; a version that unpacked to a buffer first would be correct and
# would defeat the entire point.
KERNEL_HVX_C = """
#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <string.h>
/* PATH_FAST: true HVX, nibbles extracted in-register.
 *
 * Q6_V_vand_VV(p, 0x0F0F0F0F) -> the low nibble of every byte  (K-chunk 2p)
 * Q6_Vub_vlsr_VubR(p, 4)      -> the high nibble of every byte (K-chunk 2p+1)
 *
 * Both are values 0..15, so feeding them to vrmpy's SIGNED weight operand is
 * exact: 15 < 128, and the encoded form is unsigned by construction. The
 * midpoint never enters the data -- it is subtracted once per (m, d) as
 * 8*actsum, identically for every column of that block. */
int q4_partial_hvx(const unsigned char* act, const unsigned char* wp,
                   int* out, int M, int K, int N) {
    const int D = K / 256;
    const int n_tiles = N / 64;
    const HVX_Vector m0f = Q6_V_vsplat_R(0x0F0F0F0F);
    for (int m = 0; m < M; ++m) {
        for (int nt = 0; nt < n_tiles; ++nt) {
            for (int d = 0; d < D; ++d) {
                const unsigned char* wb = wp + (long)((nt * D + d) * 2) * 32 * 128;
                const unsigned char* ar = act + m * K + d * 256;
                int actsum = 0;
                for (int kk = 0; kk < 256; ++kk) actsum += ar[kk];
                HVX_Vector a0 = Q6_V_vzero(), a1 = Q6_V_vzero();
                for (int pv = 0; pv < 32; ++pv) {
                    int alo, ahi;
                    memcpy(&alo, ar + (2 * pv) * 4, 4);
                    memcpy(&ahi, ar + (2 * pv + 1) * 4, 4);
                    HVX_Vector vlo = Q6_V_vsplat_R(alo);
                    HVX_Vector vhi = Q6_V_vsplat_R(ahi);
                    HVX_Vector p0 = *(const HVX_UVector*)(wb + (long)(0 * 32 + pv) * 128);
                    HVX_Vector p1 = *(const HVX_UVector*)(wb + (long)(1 * 32 + pv) * 128);
                    a0 = Q6_Vw_vrmpyacc_VwVubVb(a0, vlo, Q6_V_vand_VV(p0, m0f));
                    a0 = Q6_Vw_vrmpyacc_VwVubVb(a0, vhi, Q6_Vub_vlsr_VubR(p0, 4));
                    a1 = Q6_Vw_vrmpyacc_VwVubVb(a1, vlo, Q6_V_vand_VV(p1, m0f));
                    a1 = Q6_Vw_vrmpyacc_VwVubVb(a1, vhi, Q6_Vub_vlsr_VubR(p1, 4));
                }
                HVX_Vector corr = Q6_V_vsplat_R(8 * actsum);
                a0 = Q6_Vw_vsub_VwVw(a0, corr);
                a1 = Q6_Vw_vsub_VwVw(a1, corr);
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
    "slow": ("q4_partial_slow", KERNEL_SLOW_C),
    "fast_fake": ("q4_partial_fast_fake", KERNEL_FAST_FAKE_C),
    "hvx": ("q4_partial_hvx", KERNEL_HVX_C),
}


def adapter_c(kernel_fn: str) -> str:
    """Mode entry point, bound to exactly ONE compute function."""
    return f"""#include "helion_hexagon_abi.h"
#include "helion_pack_format.h"
#include "helion_q4_partial.h"

/* Defined in the kernel translation unit; forward-declared here so this build
 * binds to exactly ONE compute path. */
int {kernel_fn}(const unsigned char*, const unsigned char*, int*, int, int, int);

int helion_kernel_entry(int mode, int M, int N, int K, float eps,
    const unsigned char* in0, int in0Len, const unsigned char* in1, int in1Len,
    const unsigned char* in2, int in2Len, unsigned char* out0, int out0Len) {{
    (void)eps; (void)in2;
    if (mode != HELION_MODE_Q4_PARTIAL_U8_V1) return HEX_ERR_BAD_MODE;
    if (M <= 0) return HEX_KSTAT_BAD_M;
    if (in2Len != 0) return HEX_KSTAT_IN2_NOT_EMPTY;
    {{
        hpk_map mp;
        /* The expected layout is passed EXPLICITLY: a Q8 blob handed to this
         * mode must be refused, not reinterpreted. */
        int rc = hpk_check(in1, in1Len, K, N,
                           HPK_LAYOUT_HELION_Q4X4X2_KBLOCK_V1, &mp);
        if (rc != HEX_OK) return rc;
        if (in0Len != M * K) return HEX_KSTAT_ACT_LEN;
        if (out0Len != M * mp.d * N * 4) return HEX_KSTAT_OUT_LEN;
        if (!in0 || !in1 || !out0) return HEX_ERR_NULL_USED_BUF;
        return {kernel_fn}(in0, in1 + mp.packed_off, (int*)(void*)out0, M, K, N);
    }}
}}
"""


def kernel_c(variant: str) -> str:
    if variant not in KERNELS:
        raise KeyError(f"unknown variant {variant!r} (have {sorted(KERNELS)})")
    _, body = KERNELS[variant]
    return BLOB_CHECK_C + '#include "helion_q4_partial.h"\n' + body


def render_c_header() -> str:
    return f"""/* GENERATED from helion/_compiler/qualcomm/q4_partial.py -- DO NOT EDIT.
 * Regenerate: python -c "from helion._compiler.qualcomm import q4_partial; \\
 *   print(q4_partial.render_c_header(), end='')" > helion_q4_partial.h
 */
#ifndef HELION_Q4_PARTIAL_H
#define HELION_Q4_PARTIAL_H

#include "helion_pack_format.h"   /* blob + shared mode-contract statuses */

#define HELION_MODE_Q4_PARTIAL_U8_V1 {MODE_Q4_PARTIAL_U8_V1}
#define HELION_Q4_MIDPOINT           {Q4_MIDPOINT}

#endif /* HELION_Q4_PARTIAL_H */
"""
