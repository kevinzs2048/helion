"""Helion Hexagon packed-weight BLOB format -- single source of truth.

``weight_pack.py`` produces the packed weight BODY (a permutation of the logical
matrix). This module wraps that body in the versioned, self-describing blob the
DSP actually receives: a fixed 128-byte header followed by three aligned
sections (packed weights, scales, sumw).

Why a header at all: the body alone is a bare permutation, and two different
permutations of the same bytes are indistinguishable by inspection. The prototype
repo (``hexagon-decode-prototype``) uses a DIFFERENT nesting order that coincides
byte-for-byte with Helion's only in the degenerate ``K == 256`` case -- see
``PACK_FORMAT.md``. Without a layout ID a prototype blob would be silently
consumed as a Helion blob and produce a plausible-looking wrong answer. The DSP
therefore NEVER infers layout from the bytes: it reads the ID and refuses
anything it does not implement.

Numbers are little-endian u32 throughout (the board is little-endian; the header
carries an explicit probe word so a big-endian producer fails loud rather than
scrambling silently).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

import torch

from .weight_pack import _BLK
from .weight_pack import _KJ
from .weight_pack import _LANES
from .weight_pack import _NBLK_TILE
from .weight_pack import _N_TILE
from .weight_pack import pack_q4x4x2
from .weight_pack import pack_q8x4x2

# --- version + identity ------------------------------------------------------
# "HPK1" little-endian. A magic is what turns "wrong offsets" into "not our blob".
PACK_MAGIC = 0x314B5048
PACK_FORMAT_VERSION = 1

# --- layout IDs --------------------------------------------------------------
# NAMED, never bare "q8x4x2": the bare name is what let two incompatible nesting
# orders share an identity for a whole milestone.
#
#   HELION_*  -- produced AND consumed by this backend. Production.
#   PROTO_*   -- the prototype repo's order. Reserved so that a prototype blob is
#                REJECTED WITH A DISTINCT CODE rather than landing in the
#                "unknown ID" bucket. Helion never produces it; the DSP never
#                consumes it. It exists to be recognisable.
LAYOUT_HELION_Q8X4X2_KBLOCK_V1 = 1
LAYOUT_HELION_Q4X4X2_KBLOCK_V1 = 2
LAYOUT_PROTO_Q8X4X2_NBLOCK_V1 = 101

LAYOUT_NAMES = {
    LAYOUT_HELION_Q8X4X2_KBLOCK_V1: "HELION_Q8X4X2_KBLOCK_V1",
    LAYOUT_HELION_Q4X4X2_KBLOCK_V1: "HELION_Q4X4X2_KBLOCK_V1",
    LAYOUT_PROTO_Q8X4X2_NBLOCK_V1: "PROTO_Q8X4X2_NBLOCK_V1",
}
# What a v1 DSP will actually run. Everything else is refused.
LAYOUTS_SUPPORTED_BY_DSP_V1 = frozenset({LAYOUT_HELION_Q8X4X2_KBLOCK_V1})
# Recognised-but-refused: a known foreign layout, reported distinctly from junk.
LAYOUTS_KNOWN_UNSUPPORTED = frozenset(
    {LAYOUT_HELION_Q4X4X2_KBLOCK_V1, LAYOUT_PROTO_Q8X4X2_NBLOCK_V1}
)

# --- dtype IDs ---------------------------------------------------------------
DT_INT8 = 1
DT_INT4 = 2
DT_FP32 = 3
DT_INT32 = 4
DTYPE_NAMES = {DT_INT8: "int8", DT_INT4: "int4", DT_FP32: "fp32", DT_INT32: "int32"}

# --- geometry (mirrors weight_pack; re-exported so the header is self-contained)
K_BLOCK = _BLK  # 256: the int32-accumulation K-block
N_TILE = _N_TILE  # 64: streamed/computed N-tile
LANES = _LANES  # 32: output columns per N-block
KJ = _KJ  # 4: K-values per vrmpy chunk
NBLK_TILE = _NBLK_TILE  # 2: N-blocks per N-tile (2-accumulator kernel)

# --- alignment ---------------------------------------------------------------
# 128 == the HVX vector length. Every section start is a legal aligned vector
# load. The header is exactly one vector-aligned unit so the body starts at 128.
SECTION_ALIGN = 128
HEADER_BYTES = 128
HEADER_WORDS = HEADER_BYTES // 4

ENDIAN_PROBE = 0x01020304
FLAG_LITTLE_ENDIAN = 1 << 0

# --- header layout -----------------------------------------------------------
# (word index, name, comment). Word index is FIXED FOREVER for a given
# format_version; new fields take reserved slots, never reorder existing ones.
HEADER_FIELDS: tuple[tuple[int, str, str], ...] = (
    (0, "magic", "0x314B5048 == 'HPK1' little-endian"),
    (1, "format_version", "blob format version (this file)"),
    (2, "layout_id", "which permutation the body is in"),
    (3, "dtype_id", "element dtype of the packed body"),
    (4, "k", "logical K (reduction extent)"),
    (5, "n", "logical N (output columns)"),
    (6, "k_block", "K-block length (256)"),
    (7, "n_tile", "N-tile width (64)"),
    (8, "lanes", "output columns per N-block (32)"),
    (9, "kj", "K-values per vrmpy chunk (4)"),
    (10, "nblk_tile", "N-blocks per N-tile (2)"),
    (11, "header_bytes", "size of this header (128)"),
    (12, "packed_off", "byte offset of the packed weight section"),
    (13, "packed_bytes", "byte length of the packed weight section"),
    (14, "scale_off", "byte offset of the scale section"),
    (15, "scale_bytes", "byte length of the scale section"),
    (16, "scale_elems", "(K/k_block)*N -- one fp32 per (K-block, column)"),
    (17, "scale_dtype_id", "DT_FP32"),
    (18, "sumw_off", "byte offset of the sumw section"),
    (19, "sumw_bytes", "byte length of the sumw section"),
    (20, "sumw_elems", "(K/k_block)*N -- one int32 per (K-block, column)"),
    (21, "sumw_dtype_id", "DT_INT32"),
    (22, "total_bytes", "total blob length including header"),
    (23, "align", "section alignment (128)"),
    (24, "flags", "bit0 = little-endian"),
    (25, "endian_probe", "0x01020304 -- byte order canary"),
)
_RESERVED_FROM = 26  # words 26..31 are reserved, must be zero

FIELD_INDEX = {name: idx for idx, name, _ in HEADER_FIELDS}


# --- kernel-status codes for blob rejection (ABI band 1..999) ----------------
# These are KERNEL statuses, not ABI errors: the call marshalled fine, the kernel
# ran, looked at its weight blob and refused it. Each cause is DISTINCT -- a
# single "bad blob" code would make the negative tests unable to tell a foreign
# layout from a truncation, which is exactly the confusion the header exists to
# prevent. The DSP never guesses a format; every one of these is a hard stop.
HEX_KSTAT_BLOB_BAD_MAGIC = 210
HEX_KSTAT_BLOB_BAD_VERSION = 211
HEX_KSTAT_BLOB_LAYOUT_UNSUPPORTED = 212  # known layout, this DSP won't run it
HEX_KSTAT_BLOB_LAYOUT_UNKNOWN = 213  # ID not in the registry at all
HEX_KSTAT_BLOB_SHAPE_MISMATCH = 214  # header K/N disagrees with the call
HEX_KSTAT_BLOB_BAD_GEOMETRY = 215  # tile geometry word wrong
HEX_KSTAT_BLOB_BAD_SECTION = 216  # section out of range or overlapping
HEX_KSTAT_BLOB_TRUNCATED = 217  # buffer shorter than total_bytes
HEX_KSTAT_BLOB_BAD_ALIGN = 218  # section start not 128-aligned
HEX_KSTAT_BLOB_BAD_ELEMS = 219  # scale/sumw count != (K/k_block)*N
HEX_KSTAT_BLOB_BAD_TOTAL = 220  # total_bytes inconsistent with the sections
HEX_KSTAT_BLOB_BAD_DTYPE = 221  # dtype_id wrong for the layout
HEX_KSTAT_BLOB_RESERVED_NONZERO = 222  # a reserved header word carries data
# Unreachable at v1 geometry (K*N and (K/256)*N*4 are both multiples of 128, so
# every align-up is a no-op and no gap exists) AND unreachable while offsets must
# be canonical. Kept as the guard that fires the day the geometry constants move
# and a real gap appears -- at which point unaccounted bytes inside a
# length-checked blob must be refused, not ignored.
HEX_KSTAT_BLOB_PAD_NONZERO = 223  # an inter-section alignment gap is not zero

BLOB_STATUS_NAMES = {
    HEX_KSTAT_BLOB_BAD_MAGIC: "blob magic is not HPK1",
    HEX_KSTAT_BLOB_BAD_VERSION: "blob format version unsupported",
    HEX_KSTAT_BLOB_LAYOUT_UNSUPPORTED: "layout known but not supported by this DSP",
    HEX_KSTAT_BLOB_LAYOUT_UNKNOWN: "layout id not in the registry",
    HEX_KSTAT_BLOB_SHAPE_MISMATCH: "blob K/N disagrees with the dispatch shape",
    HEX_KSTAT_BLOB_BAD_GEOMETRY: "blob tile geometry does not match this build",
    HEX_KSTAT_BLOB_BAD_SECTION: "blob section out of range or overlapping",
    HEX_KSTAT_BLOB_TRUNCATED: "blob shorter than its declared total_bytes",
    HEX_KSTAT_BLOB_BAD_ALIGN: "blob section start is not 128-byte aligned",
    HEX_KSTAT_BLOB_BAD_ELEMS: "blob scale/sumw element count is wrong",
    HEX_KSTAT_BLOB_BAD_TOTAL: "blob total_bytes inconsistent with its sections",
    HEX_KSTAT_BLOB_BAD_DTYPE: "blob dtype does not match its layout",
    HEX_KSTAT_BLOB_RESERVED_NONZERO: "a reserved header word is not zero",
    HEX_KSTAT_BLOB_PAD_NONZERO: "an inter-section alignment gap is not zero",
}


# --- mode-contract statuses (shared by every partial mode) --------------------
# These are the EXACT-length / empty-in2 requirements a partial mode imposes, as
# opposed to the blob being corrupt. Defined once: Q8 and Q4 mean exactly the
# same thing by them, and two copies would be two things to keep in step.
HEX_KSTAT_IN2_NOT_EMPTY = 230  # in2 must be logically empty in v1
HEX_KSTAT_ACT_LEN = 231  # in0Len != M*K
HEX_KSTAT_OUT_LEN = 232  # out0Len != M*D*N*4
HEX_KSTAT_BAD_M = 233  # M <= 0
HEX_KSTAT_PARTIAL_RANGE = 234  # a partial escaped int32 (checked, not assumed)

MODE_STATUS_NAMES = {
    HEX_KSTAT_IN2_NOT_EMPTY: "in2 must be logically empty in a v1 partial mode",
    HEX_KSTAT_ACT_LEN: "in0Len != M*K (activation is uint8 [M, K])",
    HEX_KSTAT_OUT_LEN: "out0Len != M*(K/256)*N*4 (partial is int32 [M, D, N])",
    HEX_KSTAT_BAD_M: "M must be >= 1",
    HEX_KSTAT_PARTIAL_RANGE: "partial outside int32 range",
}


class PackFormatError(ValueError):
    """Raised host-side for a blob the DSP would reject."""

    def __init__(self, status: int, detail: str = "") -> None:
        self.status = status
        name = BLOB_STATUS_NAMES.get(status, "unknown blob status")
        super().__init__(f"[{status}] {name}{': ' + detail if detail else ''}")


def _align_up(x: int, a: int = SECTION_ALIGN) -> int:
    return (x + a - 1) // a * a


def body_bytes_for(layout_id: int, k: int, n: int) -> int:
    """Packed-body length. int4 stores two logical elements per byte."""
    if layout_id == LAYOUT_HELION_Q4X4X2_KBLOCK_V1:
        return k * n // 2
    return k * n


@dataclass(frozen=True)
class BlobGeometry:
    """Resolved section map -- the length formula, executable."""

    layout_id: int
    dtype_id: int
    k: int
    n: int
    packed_off: int
    packed_bytes: int
    scale_off: int
    scale_bytes: int
    scale_elems: int
    sumw_off: int
    sumw_bytes: int
    sumw_elems: int
    total_bytes: int


def blob_geometry(layout_id: int, k: int, n: int) -> BlobGeometry:
    """The single length formula both the builder and the validator use.

        packed_off = 128
        packed_bytes = K*N      (int8)  |  K*N/2  (int4)
        scale_off  = align128(packed_off + packed_bytes)
        scale_bytes = (K/256)*N*4       fp32
        sumw_off   = align128(scale_off + scale_bytes)
        sumw_bytes  = (K/256)*N*4       int32
        total_bytes = sumw_off + sumw_bytes
    """
    if k <= 0 or n <= 0:
        raise PackFormatError(HEX_KSTAT_BLOB_SHAPE_MISMATCH, f"K={k} N={n} must be > 0")
    if k % K_BLOCK != 0:
        raise PackFormatError(
            HEX_KSTAT_BLOB_SHAPE_MISMATCH, f"K={k} not a multiple of {K_BLOCK}"
        )
    if n % N_TILE != 0:
        raise PackFormatError(
            HEX_KSTAT_BLOB_SHAPE_MISMATCH, f"N={n} not a multiple of {N_TILE}"
        )
    dtype_id = (
        DT_INT4 if layout_id == LAYOUT_HELION_Q4X4X2_KBLOCK_V1 else DT_INT8
    )
    nblocks = k // K_BLOCK
    elems = nblocks * n
    packed_off = HEADER_BYTES
    packed_bytes = body_bytes_for(layout_id, k, n)
    scale_off = _align_up(packed_off + packed_bytes)
    scale_bytes = elems * 4
    sumw_off = _align_up(scale_off + scale_bytes)
    sumw_bytes = elems * 4
    return BlobGeometry(
        layout_id=layout_id,
        dtype_id=dtype_id,
        k=k,
        n=n,
        packed_off=packed_off,
        packed_bytes=packed_bytes,
        scale_off=scale_off,
        scale_bytes=scale_bytes,
        scale_elems=elems,
        sumw_off=sumw_off,
        sumw_bytes=sumw_bytes,
        sumw_elems=elems,
        total_bytes=sumw_off + sumw_bytes,
    )


def build_header(geo: BlobGeometry) -> bytes:
    words = [0] * HEADER_WORDS
    v = {
        "magic": PACK_MAGIC,
        "format_version": PACK_FORMAT_VERSION,
        "layout_id": geo.layout_id,
        "dtype_id": geo.dtype_id,
        "k": geo.k,
        "n": geo.n,
        "k_block": K_BLOCK,
        "n_tile": N_TILE,
        "lanes": LANES,
        "kj": KJ,
        "nblk_tile": NBLK_TILE,
        "header_bytes": HEADER_BYTES,
        "packed_off": geo.packed_off,
        "packed_bytes": geo.packed_bytes,
        "scale_off": geo.scale_off,
        "scale_bytes": geo.scale_bytes,
        "scale_elems": geo.scale_elems,
        "scale_dtype_id": DT_FP32,
        "sumw_off": geo.sumw_off,
        "sumw_bytes": geo.sumw_bytes,
        "sumw_elems": geo.sumw_elems,
        "sumw_dtype_id": DT_INT32,
        "total_bytes": geo.total_bytes,
        "align": SECTION_ALIGN,
        "flags": FLAG_LITTLE_ENDIAN,
        "endian_probe": ENDIAN_PROBE,
    }
    for name, value in v.items():
        words[FIELD_INDEX[name]] = value
    return struct.pack(f"<{HEADER_WORDS}I", *words)


def parse_header(buf: bytes) -> dict[str, int]:
    if len(buf) < HEADER_BYTES:
        raise PackFormatError(
            HEX_KSTAT_BLOB_TRUNCATED, f"{len(buf)} bytes < {HEADER_BYTES}-byte header"
        )
    words = struct.unpack(f"<{HEADER_WORDS}I", buf[:HEADER_BYTES])
    return {name: words[idx] for idx, name, _ in HEADER_FIELDS}


def sumw_for(w: torch.Tensor) -> torch.Tensor:
    """``sumw[gb, nn] = sum over the 256 rows of K-block gb of w[k, nn]``.

    This is the zero-point correction term: with activations carried as uint8 via
    a ``+z`` offset, ``sum_k (a_k - z) * w_k == vrmpy_result - z * sumw``. It is
    per (K-block, column) rather than per column because the fp path accumulates
    per K-block, so the correction has to be applicable at that same granularity.
    Summing int8 in int64 then narrowing keeps it free of overflow questions:
    256 * 127 = 32512 fits int32 comfortably, but the intermediate is explicit.
    """
    k, n = w.shape
    return (
        w.to(torch.int64).reshape(k // K_BLOCK, K_BLOCK, n).sum(dim=1).to(torch.int32)
    )


def build_blob(
    w: torch.Tensor,
    scales: torch.Tensor,
    layout_id: int = LAYOUT_HELION_Q8X4X2_KBLOCK_V1,
) -> bytes:
    """Wrap a logical ``[K, N]`` weight into the versioned blob.

    ``scales`` is ``[K/256, N]`` fp32 -- one per (K-block, column), matching what
    the emitted kernel indexes as ``scales[gb*N + col]``.
    """
    if w.ndim != 2:
        raise ValueError(f"weight must be 2D [K, N], got {w.ndim}D")
    k, n = w.shape
    geo = blob_geometry(layout_id, k, n)
    if layout_id == LAYOUT_HELION_Q8X4X2_KBLOCK_V1:
        body = pack_q8x4x2(w).contiguous().view(torch.uint8)
    elif layout_id == LAYOUT_HELION_Q4X4X2_KBLOCK_V1:
        body = pack_q4x4x2(w).contiguous()
    else:
        raise PackFormatError(
            HEX_KSTAT_BLOB_LAYOUT_UNSUPPORTED,
            f"Helion does not produce layout {layout_id} "
            f"({LAYOUT_NAMES.get(layout_id, 'unknown')})",
        )
    if tuple(scales.shape) != (k // K_BLOCK, n):
        raise PackFormatError(
            HEX_KSTAT_BLOB_BAD_ELEMS,
            f"scales {tuple(scales.shape)} != {(k // K_BLOCK, n)}",
        )
    body_b = body.numpy().tobytes()
    if len(body_b) != geo.packed_bytes:
        raise PackFormatError(
            HEX_KSTAT_BLOB_BAD_SECTION,
            f"body {len(body_b)} != formula {geo.packed_bytes}",
        )
    scale_b = scales.to(torch.float32).contiguous().numpy().tobytes()
    sumw_b = sumw_for(w).contiguous().numpy().tobytes()
    out = bytearray(geo.total_bytes)
    out[0:HEADER_BYTES] = build_header(geo)
    out[geo.packed_off : geo.packed_off + geo.packed_bytes] = body_b
    out[geo.scale_off : geo.scale_off + geo.scale_bytes] = scale_b
    out[geo.sumw_off : geo.sumw_off + geo.sumw_bytes] = sumw_b
    return bytes(out)


def validate_blob(
    buf: bytes, k: int, n: int,
    expect_layout: int = LAYOUT_HELION_Q8X4X2_KBLOCK_V1,
) -> int:
    """Host mirror of the DSP's acceptance check. Returns 0 or a kernel status.

    Deliberately ordered the way the DSP checks: identity first (magic, version,
    layout), then agreement with the call (shape, geometry), then the section map.
    Checking the section map first would report "bad offsets" for a blob that is
    simply somebody else's format.
    """
    if len(buf) < HEADER_BYTES:
        return HEX_KSTAT_BLOB_TRUNCATED
    h = parse_header(buf)
    if h["magic"] != PACK_MAGIC:
        return HEX_KSTAT_BLOB_BAD_MAGIC
    if h["endian_probe"] != ENDIAN_PROBE or not h["flags"] & FLAG_LITTLE_ENDIAN:
        return HEX_KSTAT_BLOB_BAD_MAGIC
    if h["format_version"] != PACK_FORMAT_VERSION:
        return HEX_KSTAT_BLOB_BAD_VERSION
    lid = h["layout_id"]
    if lid != expect_layout:
        # Known-but-wrong (a Q8 blob handed to the Q4 mode) is a caller mistake;
        # an unregistered id is a corrupt or foreign file. Different answers.
        if lid in LAYOUT_NAMES:
            return HEX_KSTAT_BLOB_LAYOUT_UNSUPPORTED
        return HEX_KSTAT_BLOB_LAYOUT_UNKNOWN
    want_dtype = DT_INT4 if lid == LAYOUT_HELION_Q4X4X2_KBLOCK_V1 else DT_INT8
    if h["dtype_id"] != want_dtype:
        return HEX_KSTAT_BLOB_BAD_DTYPE
    if h["k"] != k or h["n"] != n:
        return HEX_KSTAT_BLOB_SHAPE_MISMATCH
    if (
        h["k_block"] != K_BLOCK
        or h["n_tile"] != N_TILE
        or h["lanes"] != LANES
        or h["kj"] != KJ
        or h["nblk_tile"] != NBLK_TILE
        or h["header_bytes"] != HEADER_BYTES
    ):
        return HEX_KSTAT_BLOB_BAD_GEOMETRY
    if h["align"] != SECTION_ALIGN:
        return HEX_KSTAT_BLOB_BAD_ALIGN
    if k % K_BLOCK != 0 or n % N_TILE != 0:
        return HEX_KSTAT_BLOB_SHAPE_MISMATCH

    geo = blob_geometry(lid, k, n)
    elems = geo.scale_elems
    if h["scale_elems"] != elems or h["sumw_elems"] != elems:
        return HEX_KSTAT_BLOB_BAD_ELEMS
    if h["scale_dtype_id"] != DT_FP32 or h["sumw_dtype_id"] != DT_INT32:
        return HEX_KSTAT_BLOB_BAD_DTYPE
    if (
        h["packed_bytes"] != geo.packed_bytes
        or h["scale_bytes"] != geo.scale_bytes
        or h["sumw_bytes"] != geo.sumw_bytes
    ):
        return HEX_KSTAT_BLOB_BAD_SECTION

    secs = [
        (h["packed_off"], h["packed_bytes"]),
        (h["scale_off"], h["scale_bytes"]),
        (h["sumw_off"], h["sumw_bytes"]),
    ]
    for off, nb in secs:
        if off % SECTION_ALIGN != 0:
            return HEX_KSTAT_BLOB_BAD_ALIGN
        if off < HEADER_BYTES or nb < 0 or off + nb > h["total_bytes"]:
            return HEX_KSTAT_BLOB_BAD_SECTION
    ordered = sorted(secs)
    for (o1, n1), (o2, _) in zip(ordered, ordered[1:]):
        if o1 + n1 > o2:
            return HEX_KSTAT_BLOB_BAD_SECTION
    # Offsets must be the CANONICAL ones from the length formula, not merely
    # self-consistent. A blob with an extra aligned hole can satisfy every
    # range/overlap/total rule and still not be this format; accepting it would
    # let a producer invent a layout the contract does not describe.
    if (h["packed_off"], h["scale_off"], h["sumw_off"]) != (
        geo.packed_off, geo.scale_off, geo.sumw_off
    ):
        return HEX_KSTAT_BLOB_BAD_SECTION

    if h["total_bytes"] != geo.total_bytes:
        return HEX_KSTAT_BLOB_BAD_TOTAL
    if len(buf) < h["total_bytes"]:
        return HEX_KSTAT_BLOB_TRUNCATED
    # Reserved words are reserved: a future field may take one, and a blob that
    # already carries data there would be silently reinterpreted at that point.
    words = struct.unpack(f"<{HEADER_WORDS}I", buf[:HEADER_BYTES])
    if any(words[i] for i in range(_RESERVED_FROM, HEADER_WORDS)):
        return HEX_KSTAT_BLOB_RESERVED_NONZERO
    # Alignment gaps must be zero. At every accepted shape the gaps are EMPTY
    # (K*N and (K/256)*N*4 are both multiples of 128), so this is a guard on a
    # geometry change rather than on today's data -- but a non-zero gap is
    # unaccounted bytes inside a length-checked blob, so it is refused rather
    # than ignored.
    prev_end = HEADER_BYTES
    for off, nb in ordered:
        if any(buf[prev_end:off]):
            return HEX_KSTAT_BLOB_PAD_NONZERO
        prev_end = off + nb
    return 0


# --- the DEVICE-side validator ------------------------------------------------
# ONE implementation, shared by every mode and parameterized by the layout the
# caller expects. `validate_blob` above is its host mirror and runs the same
# checks in the same order; keeping a second copy per mode is precisely how the
# host and device validators came to disagree about canonical offsets.
BLOB_CHECK_C = '''
#include "helion_hexagon_abi.h"
#include "helion_pack_format.h"

int hpk_check(const unsigned char* b, int blen, int K, int N,
              unsigned int expect_layout, hpk_map* mp) {
    /* int4 packs two logical elements per byte; every other expectation is
     * identical, so the modes share ONE validator rather than a copy each. */
    const int is_q4 = (expect_layout == HPK_LAYOUT_HELION_Q4X4X2_KBLOCK_V1);
    const unsigned int want_dtype = is_q4 ? HPK_DT_INT4 : HPK_DT_INT8;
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
        if (lid != expect_layout) {
            /* A layout this build KNOWS but this mode does not want is reported
             * differently from junk: handing a Q8 blob to the Q4 mode is a
             * caller mistake, not a corrupt file. */
            if (lid == HPK_LAYOUT_HELION_Q8X4X2_KBLOCK_V1 ||
                lid == HPK_LAYOUT_HELION_Q4X4X2_KBLOCK_V1 ||
                lid == HPK_LAYOUT_PROTO_Q8X4X2_NBLOCK_V1)
                return HEX_KSTAT_BLOB_LAYOUT_UNSUPPORTED;
            return HEX_KSTAT_BLOB_LAYOUT_UNKNOWN;
        }
    }
    if (h[HPK_W_DTYPE_ID] != want_dtype) return HEX_KSTAT_BLOB_BAD_DTYPE;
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
        unsigned int want_pb = is_q4 ? ((unsigned int)K * (unsigned int)N) / 2u
                                     : ((unsigned int)K * (unsigned int)N);
        if (pb != want_pb ||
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
'''


def render_c_header() -> str:
    """Render the C view. Generated, with a drift test -- same rule as the ABI."""
    fields = "\n".join(
        f"#define HPK_W_{name.upper():<18} {idx:<4} /* {comment} */"
        for idx, name, comment in HEADER_FIELDS
    )
    layouts = "\n".join(
        f"#define HPK_LAYOUT_{LAYOUT_NAMES[v]:<24} {v}"
        for v in sorted(LAYOUT_NAMES)
    )
    stats = "\n".join(
        f"#define {name:<36} {value:<5} /* {BLOB_STATUS_NAMES[value]} */"
        for name, value in (
            ("HEX_KSTAT_BLOB_BAD_MAGIC", HEX_KSTAT_BLOB_BAD_MAGIC),
            ("HEX_KSTAT_BLOB_BAD_VERSION", HEX_KSTAT_BLOB_BAD_VERSION),
            ("HEX_KSTAT_BLOB_LAYOUT_UNSUPPORTED", HEX_KSTAT_BLOB_LAYOUT_UNSUPPORTED),
            ("HEX_KSTAT_BLOB_LAYOUT_UNKNOWN", HEX_KSTAT_BLOB_LAYOUT_UNKNOWN),
            ("HEX_KSTAT_BLOB_SHAPE_MISMATCH", HEX_KSTAT_BLOB_SHAPE_MISMATCH),
            ("HEX_KSTAT_BLOB_BAD_GEOMETRY", HEX_KSTAT_BLOB_BAD_GEOMETRY),
            ("HEX_KSTAT_BLOB_BAD_SECTION", HEX_KSTAT_BLOB_BAD_SECTION),
            ("HEX_KSTAT_BLOB_TRUNCATED", HEX_KSTAT_BLOB_TRUNCATED),
            ("HEX_KSTAT_BLOB_BAD_ALIGN", HEX_KSTAT_BLOB_BAD_ALIGN),
            ("HEX_KSTAT_BLOB_BAD_ELEMS", HEX_KSTAT_BLOB_BAD_ELEMS),
            ("HEX_KSTAT_BLOB_BAD_TOTAL", HEX_KSTAT_BLOB_BAD_TOTAL),
            ("HEX_KSTAT_BLOB_BAD_DTYPE", HEX_KSTAT_BLOB_BAD_DTYPE),
            ("HEX_KSTAT_BLOB_RESERVED_NONZERO", HEX_KSTAT_BLOB_RESERVED_NONZERO),
            ("HEX_KSTAT_BLOB_PAD_NONZERO", HEX_KSTAT_BLOB_PAD_NONZERO),
        )
    )
    modes = "\n".join(
        f"#define {name:<28} {value:<5} /* {MODE_STATUS_NAMES[value]} */"
        for name, value in (
            ("HEX_KSTAT_IN2_NOT_EMPTY", HEX_KSTAT_IN2_NOT_EMPTY),
            ("HEX_KSTAT_ACT_LEN", HEX_KSTAT_ACT_LEN),
            ("HEX_KSTAT_OUT_LEN", HEX_KSTAT_OUT_LEN),
            ("HEX_KSTAT_BAD_M", HEX_KSTAT_BAD_M),
            ("HEX_KSTAT_PARTIAL_RANGE", HEX_KSTAT_PARTIAL_RANGE),
        )
    )
    return f"""/* GENERATED from helion/_compiler/qualcomm/pack_format.py -- DO NOT EDIT.
 * Regenerate: python -c "from helion._compiler.qualcomm import pack_format; \\
 *   print(pack_format.render_c_header(), end='')" > helion_pack_format.h
 * A test asserts this file still matches the Python source.
 */
#ifndef HELION_PACK_FORMAT_H
#define HELION_PACK_FORMAT_H

#define HPK_MAGIC          0x{PACK_MAGIC:08X}u  /* 'HPK1' little-endian */
#define HPK_FORMAT_VERSION {PACK_FORMAT_VERSION}
#define HPK_HEADER_BYTES   {HEADER_BYTES}
#define HPK_HEADER_WORDS   {HEADER_WORDS}
#define HPK_RESERVED_FROM  {_RESERVED_FROM}
#define HPK_SECTION_ALIGN  {SECTION_ALIGN}
#define HPK_ENDIAN_PROBE   0x{ENDIAN_PROBE:08X}u
#define HPK_FLAG_LE        {FLAG_LITTLE_ENDIAN}

/* geometry this build implements */
#define HPK_K_BLOCK   {K_BLOCK}
#define HPK_N_TILE    {N_TILE}
#define HPK_LANES     {LANES}
#define HPK_KJ        {KJ}
#define HPK_NBLK_TILE {NBLK_TILE}

/* dtype ids */
#define HPK_DT_INT8  {DT_INT8}
#define HPK_DT_INT4  {DT_INT4}
#define HPK_DT_FP32  {DT_FP32}
#define HPK_DT_INT32 {DT_INT32}

/* layout ids -- the DSP reads this, it NEVER infers layout from the bytes */
{layouts}

/* Section map resolved from a validated header. The kernel and the adapter are
 * separate translation units, so these are declared here rather than being
 * static in one of them. */
typedef struct {{ int packed_off, scale_off, sumw_off, d; }} hpk_map;

int hpk_check(const unsigned char* blob, int blen, int K, int N,
              unsigned int expect_layout, hpk_map* mp);

/* header word indices (u32, little-endian) */
{fields}

/* blob rejection statuses (kernel-status band 1..999) */
{stats}

/* mode-contract statuses, shared by every partial mode */
{modes}

#endif /* HELION_PACK_FORMAT_H */
"""
