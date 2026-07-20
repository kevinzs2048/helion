"""Independent reference pack/unpack for the Hexagon packed-weight layouts.

**This file must never call the production packer's internals.** The production
implementation is a chain of ``reshape``/``permute``; this one is the CLOSED-FORM
coordinate map written straight out of ``PACK_FORMAT.md``. Two derivations of the
same permutation from two different descriptions is the only way a layout test
proves anything -- a reference that reuses the production reshape chain would
agree with it even when the chain is wrong.

A permutation bug is invisible to a multiset comparison and often invisible to a
random-value comparison too (swap two lanes carrying similar values and nothing
moves much). So:

* weights are COORDINATE-ENCODED -- ``value(k, n)`` is a hash of the coordinate,
  so an element that lands in the wrong slot lands on a different value;
* the index maps are asserted BIJECTIVE, which is what makes "no element was
  dropped or duplicated" a checked fact rather than an assumption;
* the tests carry negative controls that permute the reference on purpose and
  require the comparison to fail. A judge that has never rejected a permutation
  is not evidence that the layout is right.
"""

from __future__ import annotations

import numpy as np

# Geometry, restated here rather than imported, so a silent edit to the
# production constants does not silently edit the reference too.
REF_K_BLOCK = 256
REF_N_TILE = 64
REF_LANES = 32
REF_KJ = 4
REF_NBLK_TILE = 2
REF_KCHUNK = REF_K_BLOCK // REF_KJ  # 64


def coord_weight(k: int, n: int, lo: int = -128, hi: int = 127) -> np.ndarray:
    """``[K, N]`` int8 whose value at (k, n) is a hash of the coordinate.

    Not random: reproducible without a seed, and every position carries evidence
    of WHERE it came from, which is what turns an elementwise comparison into a
    coordinate proof.
    """
    ki = np.arange(k, dtype=np.int64)[:, None]
    ni = np.arange(n, dtype=np.int64)[None, :]
    h = (ki * np.int64(0x9E3779B1) + ni * np.int64(0x85EBCA77)) & np.int64(0xFFFFFFFF)
    h ^= h >> 15
    h = (h * np.int64(0x2545F491)) & np.int64(0xFFFFFFFF)
    h ^= h >> 13
    span = hi - lo + 1
    return (h % span + lo).astype(np.int8)


# ---------------------------------------------------------------- Helion map --
def helion_flat_index(k: int, n: int) -> np.ndarray:
    """Closed-form ``[K, N] -> flat`` index for ``HELION_*_KBLOCK_V1``.

    Nesting, outermost first::

        n_tile, d(K-block), nb(N-block in tile), kc(K-chunk), lane, j

        d    = k // 256      kc = (k % 256) // 4     j    = k % 4
        n_t  = n // 64       nb = (n % 64) // 32     lane = n % 32

        flat = ((((n_t*D + d)*2 + nb)*64 + kc)*32 + lane)*4 + j
    """
    if k % REF_K_BLOCK or n % REF_N_TILE:
        raise ValueError(f"K={k} must be %{REF_K_BLOCK}, N={n} must be %{REF_N_TILE}")
    big_d = k // REF_K_BLOCK
    ki = np.arange(k, dtype=np.int64)[:, None]
    ni = np.arange(n, dtype=np.int64)[None, :]
    d, rem = ki // REF_K_BLOCK, ki % REF_K_BLOCK
    kc, j = rem // REF_KJ, rem % REF_KJ
    n_t = ni // REF_N_TILE
    nb = (ni % REF_N_TILE) // REF_LANES
    lane = ni % REF_LANES
    v = ((n_t * big_d + d) * REF_NBLK_TILE + nb) * REF_KCHUNK + kc
    return ((v * REF_LANES + lane) * REF_KJ + j) + np.zeros((k, n), dtype=np.int64)


def reference_pack_helion_q8(w: np.ndarray) -> np.ndarray:
    """``[K, N]`` int8 -> flat int8 body, by scattering through the index map."""
    k, n = w.shape
    idx = helion_flat_index(k, n)
    out = np.zeros(k * n, dtype=np.int8)
    out[idx.reshape(-1)] = w.reshape(-1)
    return out


def reference_unpack_helion_q8(packed: np.ndarray, k: int, n: int) -> np.ndarray:
    """flat int8 body -> ``[K, N]`` int8, by gathering through the index map."""
    if packed.size != k * n:
        raise ValueError(f"packed {packed.size} != K*N {k * n}")
    return packed[helion_flat_index(k, n)].astype(np.int8)


def reference_pack_helion_q4(w: np.ndarray) -> np.ndarray:
    """``[K, N]`` int8 in [-8, 7] -> flat uint8 body, two nibbles per byte.

    Nibble pairing is over the 128-byte VECTOR index ``v``: vector ``2m`` is the
    LOW nibble, vector ``2m+1`` the HIGH nibble of packed vector ``m``. Because
    ``kchunk`` (64) is even, a pair never straddles an nb / d / n_tile boundary --
    the two halves of a byte are always consecutive K-chunks of the same block.
    """
    k, n = w.shape
    if w.min() < -8 or w.max() > 7:
        raise ValueError("symmetric int4 weight must be in [-8, 7]")
    nib = (w.astype(np.int16) + 8).astype(np.uint8)  # [-8,7] -> [0,15]
    flat_nib = np.zeros(k * n, dtype=np.uint8)
    flat_nib[helion_flat_index(k, n).reshape(-1)] = nib.reshape(-1)
    vecs = flat_nib.reshape(-1, 128)
    return (vecs[0::2] | (vecs[1::2] << 4)).reshape(-1)


def reference_unpack_helion_q4(packed: np.ndarray, k: int, n: int) -> np.ndarray:
    if packed.size != k * n // 2:
        raise ValueError(f"packed {packed.size} != K*N/2 {k * n // 2}")
    pv = packed.reshape(-1, 128)
    lo, hi = pv & 0x0F, pv >> 4
    flat_nib = np.empty((pv.shape[0] * 2, 128), dtype=np.uint8)
    flat_nib[0::2], flat_nib[1::2] = lo, hi
    nib = flat_nib.reshape(-1)[helion_flat_index(k, n)]
    return (nib.astype(np.int16) - 8).astype(np.int8)


# ------------------------------------------------------------- prototype map --
def prototype_flat_index(k: int, n: int) -> np.ndarray:
    """Closed-form index for ``PROTO_Q8X4X2_NBLOCK_V1``.

    The prototype's logical matrix is ``W[N, K]`` and its nesting is::

        nb(N-block of 32), b(K-block of 32), kc(K-chunk), lane, j

        nb = n // 32   lane = n % 32
        b  = k // 32   kc = (k % 32) // 4   j = k % 4

        flat = (((nb*nblk + b)*8 + kc)*32 + lane)*4 + j        nblk = K/32

    Expressed here over the SAME ``[K, N]`` logical coordinates as the Helion map
    so the two can be compared without an orientation confound. The difference
    from Helion is the NESTING: the prototype puts its K-block ``b`` inside ``nb``,
    Helion puts its K-block ``d`` inside ``n_tile`` but outside ``nb``. They
    coincide only when there is exactly one Helion K-block (K == 256).
    """
    if k % 32 or n % 32:
        raise ValueError(f"prototype layout needs K={k}, N={n} multiples of 32")
    nblk = k // 32
    ki = np.arange(k, dtype=np.int64)[:, None]
    ni = np.arange(n, dtype=np.int64)[None, :]
    nb, lane = ni // 32, ni % 32
    b = ki // 32
    kc = (ki % 32) // REF_KJ
    j = ki % REF_KJ
    v = (nb * nblk + b) * 8 + kc
    return ((v * 32 + lane) * REF_KJ + j) + np.zeros((k, n), dtype=np.int64)


def reference_pack_prototype_q8(w: np.ndarray) -> np.ndarray:
    k, n = w.shape
    out = np.zeros(k * n, dtype=np.int8)
    out[prototype_flat_index(k, n).reshape(-1)] = w.reshape(-1)
    return out


def reference_unpack_prototype_q8(packed: np.ndarray, k: int, n: int) -> np.ndarray:
    if packed.size != k * n:
        raise ValueError(f"packed {packed.size} != K*N {k * n}")
    return packed[prototype_flat_index(k, n)].astype(np.int8)


# ------------------------------------------------------------ scale and sumw --
def reference_scale_index(k: int, n: int) -> np.ndarray:
    """Helion scale/sumw section order: ``[K/256, N]`` row-major.

    ``sec[gb*N + col]`` -- exactly what the emitted kernel indexes as
    ``scales + gb*N + t*64 + i*32``. K-block major, then GLOBAL column: the
    section is NOT in the body's tiled order, and conflating the two is a live
    hazard, so it is stated separately here.
    """
    gb = np.arange(k // REF_K_BLOCK, dtype=np.int64)[:, None]
    col = np.arange(n, dtype=np.int64)[None, :]
    return gb * n + col


def reference_sumw(w: np.ndarray) -> np.ndarray:
    """``sumw[gb, col] = sum of the 256 int8 weights of K-block gb in column col``.

    Accumulated in int64 and narrowed, so the reference cannot itself be accused
    of an overflow. Range is bounded by 256*128 = 32768, well inside int32.
    """
    k, n = w.shape
    return w.astype(np.int64).reshape(k // REF_K_BLOCK, REF_K_BLOCK, n).sum(1)
