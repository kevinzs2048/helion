"""q8x4x2 weight pack + its companion inverse, versioned together.

The decode matmul microkernel does not read a row-major ``[K, N]`` weight; it
reads a transpose-scattered packing so a single ``vrmpy`` (uint8 activation x
int8 weight, 4-way byte dot-product) consumes one output column's 4 K-values
per lane. This module is the SINGLE SOURCE OF TRUTH for that packing on the
Helion side -- the graph layer references ``pack_q8x4x2`` at its call site; it is
never re-implemented in an integration layer (a second copy is how the v1 tag's
two-sided integer compare silently stops meaning anything).

``unpack_q8x4x2`` is the companion inverse and a first-class VERIFICATION ASSET,
not a throwaway: the pack round-trip identity (judge 1 of the three-judge
acceptance), future layout-variant regression under autotuning, and any future
v2-layout migration compare all depend on it. It lives here, with the same
version integer as ``pack``; if the two ever drift apart that IS the next
single-source-of-truth crack.

Layout (ported faithfully from the board-validated standalone kernel; the C loop
is the source of truth, the tensor reshape/permute below reproduces it exactly):

    packed[((b*nblk + nb)*kchunk + kc)*128 + lane*4 + j]
        = w_logical[b*BLK + kc*4 + j, nb*32 + lane]

with BLK=256 (K-block), nblk=N/32 (N-block count), kchunk=BLK/4=64 (K-chunks per
block), lane in 0..31 (32 output columns per N-block), j in 0..3 (the 4 K-values
one vrmpy chunk contracts).
"""

from __future__ import annotations

import torch

# Same version integer the graph entry tags and the microkernel preamble asserts.
from .matmul_graph_transform import HEXKL_Q4X4X2_V2
from .matmul_graph_transform import HEXKL_Q8X4X2_V1

__all__ = [
    "HEXKL_Q4X4X2_V2",
    "HEXKL_Q8X4X2_V1",
    "cached_pack_q8x4x2",
    "pack_q4x4x2",
    "pack_q8x4x2",
    "unpack_q4x4x2",
    "unpack_q8x4x2",
]

# Pack cache. decode calls the SAME weight once per token; re-packing each call
# turns an O(1) prelude into O(tokens). Keyed by id(w) -- a torch tensor cannot
# be a dict key directly (its __eq__ is elementwise, returning a tensor, not a
# bool). The stored value holds a weakref to the weight (so id() reuse after a
# free is detected -- ``wref() is w`` must hold for a hit) plus its storage
# version and the layout version; an in-place mutation (version bump) or a
# layout bump misses and re-packs, so a stale packing is never served silently.
# A weakref callback evicts the entry when the weight is collected.
import weakref  # noqa: E402

_PACK_CACHE: dict[int, tuple[object, int, int, torch.Tensor]] = {}


def _weight_fingerprint(w: torch.Tensor) -> int:
    return int(w.to(torch.int64).sum().item())


def cached_pack_q8x4x2(w: torch.Tensor, *, verify: bool = False) -> torch.Tensor:
    """pack_q8x4x2 with a cache keyed by the weight (version + layout checked).

    HANGING POINT (version-check bypass): the ``w._version`` guard catches a
    normal in-place mutation, but a write through ``w.data`` does NOT bump the
    version -- ``w.data[...] = new`` changes bytes while all three guards
    (identity / weakref / version) silently pass, serving a stale packing. The
    version check is therefore conditioned on "no ``.data`` mutation of the
    weight". ``verify=True`` closes the hole with an on-hit content fingerprint
    compare (a cost production does not pay); production relies on the recorded
    assumption above.
    """
    key = id(w)
    entry = _PACK_CACHE.get(key)
    if entry is not None:
        wref, ver, layout, fp, packed = entry
        if wref() is w and ver == w._version and layout == HEXKL_Q8X4X2_V1:
            if not verify or fp == _weight_fingerprint(w):
                return packed
    packed = pack_q8x4x2(w)
    _PACK_CACHE[key] = (
        weakref.ref(w, lambda _r, k=key: _PACK_CACHE.pop(k, None)),
        w._version,
        HEXKL_Q8X4X2_V1,
        _weight_fingerprint(w) if verify else 0,
        packed,
    )
    return packed

_BLK = 256  # K-block length (int32 accumulator no-overflow: 256*127^2 << 2^31)
_LANES = 32  # output columns per N-block
_KJ = 4  # K-values per vrmpy chunk
_NBLK_TILE = 2  # N-blocks per N-tile = the production 2-accumulator kernel's width
_N_TILE = _NBLK_TILE * _LANES  # 64: the N-tile the emission streams+computes at once


def _check_shape(k: int, n: int) -> tuple[int, int, int]:
    if k % _BLK != 0:
        raise ValueError(f"K={k} must be a multiple of {_BLK} (q8x4x2 K-block)")
    # N%64 (not just %32): large-N is TILED at 64 columns (2 N-blocks = the
    # production 2-accumulator kernel), so the packed layout is N-tile-major and
    # each tile is a contiguous DMA stream. All real decode matmuls satisfy this
    # (512/2048/8192/128256 all %64==0); N=64 is the single-tile case = the
    # original layout, so this is backward-compatible at 64.
    if n % _N_TILE != 0:
        raise ValueError(f"N={n} must be a multiple of {_N_TILE} (q8x4x2 N-tile)")
    return k // _BLK, n // _LANES, _BLK // _KJ  # D, nblk, kchunk


def pack_q8x4x2(w: torch.Tensor) -> torch.Tensor:
    """Pack a row-major ``[K, N]`` int8 weight into the N-TILE-MAJOR q8x4x2 flat
    layout: ``[n_tile, b, nb_in_tile, kc, lane, j]``. Each 64-column N-tile is a
    contiguous block (so the emission streams one tile at a time via DMA); within
    a tile the layout is the original board-validated q8x4x2. For N=64 there is a
    single tile and this reduces EXACTLY to the original layout.
    """
    if w.dtype != torch.int8:
        raise ValueError(f"weight must be int8, got {w.dtype}")
    if w.ndim != 2:
        raise ValueError(f"weight must be 2D [K, N], got {w.ndim}D")
    k, n = w.shape
    d, nblk, kchunk = _check_shape(k, n)
    n_tiles = nblk // _NBLK_TILE
    # [K,N] -> [d,kc,j, n_tile,nb,lane] -> [n_tile, d, nb, kc, lane, j] -> flat
    return (
        w.reshape(d, kchunk, _KJ, n_tiles, _NBLK_TILE, _LANES)
        .permute(3, 0, 4, 1, 5, 2)
        .reshape(-1)
        .contiguous()
    )


# ── q4x4x2 (v2): the int4 sibling of q8x4x2 ──────────────────────────────────
# SYMMETRIC 4-bit (Q4_0 contract): logical weight in [-8, 7], stored as a nibble
# in [0, 15] with the -8 midpoint FOLDED OUT of the per-element data and applied
# as an epilogue correction (offset * sum(act) -- the sibling of the s8->u8
# "(ii) correction term into epilogue" note). The pack stores raw nibbles 0..15;
# the microkernel keeps them unsigned through the byte dot-product and subtracts
# 8*sum(act) per block. This is the reference stack's bias-fold technique (its
# int4 decode load does &0x0F / >>4 with NO per-element subtract), ported to MY
# q8x4x2 byte layout rather than the reference's per-row scatter (which pairs
# with a different, horizontal-reduce kernel).
#
# Layout: take the q8x4x2 nibble flat order, then pack CONSECUTIVE 128-byte
# weight vectors (K-chunks kc and kc+1) into one packed vector's low/high nibbles
#   packed_v[m][t] = nibble_v[2m][t] | (nibble_v[2m+1][t] << 4)
# so the DSP unpack (&0x0F -> kc=2m, >>4 -> kc=2m+1) yields two consecutive
# K-chunk weight vectors, each consumed by one byte dot-product into the same
# N-block accumulator. Halves the streamed bytes; same MAC count as q8x4x2.
# HEXKL_Q4X4X2_V2 imported above from matmul_graph_transform (single source of tags).


def _to_nibbles(w: torch.Tensor) -> torch.Tensor:
    if w.dtype != torch.int8:
        raise ValueError(f"weight must be int8, got {w.dtype}")
    if w.ndim != 2:
        raise ValueError(f"weight must be 2D [K, N], got {w.ndim}D")
    if int(w.min()) < -8 or int(w.max()) > 7:
        raise ValueError("symmetric int4 weight must be in [-8, 7]")
    return (w.to(torch.int16) + 8).to(torch.uint8)  # [-8,7] -> nibble [0,15]


def pack_q4x4x2(w: torch.Tensor) -> torch.Tensor:
    """Pack a row-major ``[K, N]`` symmetric-int4 weight (values in [-8, 7]) into
    the q4x4x2 flat layout: a 1-D uint8 tensor of length ``K*N/2`` holding raw
    nibbles (midpoint 8 folded into the epilogue, not the data).
    """
    k, n = w.shape
    d, nblk, kchunk = _check_shape(k, n)  # K%256, N%64 (tile) -- shared with v1
    if (k * n // 128) % 2 != 0:
        raise ValueError(f"K*N/128={k * n // 128} must be even to pair K-chunks")
    nib = _to_nibbles(w)  # [K, N] nibbles 0..15
    n_tiles = nblk // _NBLK_TILE
    # N-TILE-MAJOR nibble flat order (same tiling as v1), as [num_vectors, 128]
    flat = (
        nib.reshape(d, kchunk, _KJ, n_tiles, _NBLK_TILE, _LANES)
        .permute(3, 0, 4, 1, 5, 2)
        .reshape(-1, 128)
    )
    lo = flat[0::2]  # kc = 2m  -> low nibble
    hi = flat[1::2]  # kc = 2m+1 -> high nibble
    return (lo | (hi << 4)).reshape(-1).contiguous()


def unpack_q4x4x2(packed: torch.Tensor, k: int, n: int) -> torch.Tensor:
    """Companion inverse of :func:`pack_q4x4x2`: q4x4x2 flat -> row-major [K, N]
    int8 (values in [-8, 7]). The pack round-trip identity is judge 1 of the
    three-judge acceptance for the v2 layout.
    """
    if packed.dtype != torch.uint8:
        raise ValueError(f"packed must be uint8, got {packed.dtype}")
    d, nblk, kchunk = _check_shape(k, n)
    n_tiles = nblk // _NBLK_TILE
    pv = packed.reshape(-1, 128)
    lo = (pv & 0x0F).to(torch.uint8)  # kc = 2m
    hi = (pv >> 4).to(torch.uint8)  # kc = 2m+1
    # interleave lo/hi back to the [num_vectors, 128] nibble flat order (tile-major)
    flat = torch.stack([lo, hi], dim=1).reshape(-1, 128)
    nib = (
        flat.reshape(n_tiles, d, _NBLK_TILE, kchunk, _LANES, _KJ)
        .permute(1, 3, 5, 0, 2, 4)
        .reshape(k, n)
    )
    return (nib.to(torch.int16) - 8).to(torch.int8).contiguous()  # nibble -> [-8,7]


def unpack_q8x4x2(packed: torch.Tensor, k: int, n: int) -> torch.Tensor:
    """Companion inverse of :func:`pack_q8x4x2`: q8x4x2 flat -> row-major [K, N].

    The exact reverse permutation. Used for the pack round-trip identity judge
    and as the readable inverse for layout regression / migration.
    """
    if packed.dtype != torch.int8:
        raise ValueError(f"packed must be int8, got {packed.dtype}")
    d, nblk, kchunk = _check_shape(k, n)
    n_tiles = nblk // _NBLK_TILE
    # flat [n_tile,d,nb,kc,lane,j] -> [d,kc,j,n_tile,nb,lane] -> [K,N] (inverse permute)
    return (
        packed.reshape(n_tiles, d, _NBLK_TILE, kchunk, _LANES, _KJ)
        .permute(1, 3, 5, 0, 2, 4)
        .reshape(k, n)
        .contiguous()
    )
