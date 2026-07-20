"""Helion Hexagon wire ABI (v2) -- single source of truth for host AND skel.

The IDL (``helion_hexagon.idl``) fixes the transport signature; this module
fixes everything the signature does not express: the version handshake, the
buffer-arity contract, the dtype/length rules, and the deployment-layer error
codes. Both sides read their constants from here (the skel wrapper is generated
with these values baked in), so a host/skel skew is a build error rather than a
runtime mystery.

Wire unit is BYTES for every dtype. The prototype's "pass bytes, divide by 4"
pseudo-byte convention is deliberately not carried over -- it only works for
4-byte dtypes and has repeatedly produced silent zero-length outputs.
"""

from __future__ import annotations

from dataclasses import dataclass

# --- version handshake -------------------------------------------------------
# Bump ONLY when the wire signature or these contracts change; qaic reruns then,
# and the skel wrapper is regenerated. A host/skel mismatch fails before any
# kernel work runs (the skel wrapper checks this first).
ABI_VERSION = 2

# --- buffer arity ------------------------------------------------------------
# Fixed 3-in / 1-out (tech-lead decision):
#   add     -> in0, in1        RMSNorm -> in0 (x),  in1 (weight)
#   matmul  -> in0 (act), in1 (packed weight)
#   in2     -> bias / residual / future metadata headroom
# An UNUSED input carries logical length 0. The transport may still receive an
# aligned dummy pointer (some FastRPC builds reject NULL), but the LOGICAL byte
# count stays 0 and the kernel must not read it.
ABI_NUM_INPUTS = 3
ABI_NUM_OUTPUTS = 1

# --- return-code bands -------------------------------------------------------
# The rc a skel returns is partitioned, and the partition is part of the ABI:
#
#   0            success
#   1 .. 999     KERNEL status -- the kernel ran and reports its own outcome
#                (e.g. 201 = VTCM acquire failed). Defined per kernel.
#   1000 .. 1999 ABI / marshaling error -- the CALL was malformed and the kernel
#                never ran (version skew, buffer too short, bad mode).
#   transport / domain failures never appear here at all: they surface as host
#   exceptions, because a dead transport has no rc to report.
#
# Keeping these apart is what lets a caller answer "did my kernel run?" without
# guessing. Calling a 1004 a "kernel error" is a category mistake: nothing of
# the kernel executed -- the marshaling layer rejected the call.
KERNEL_STATUS_MIN = 1
KERNEL_STATUS_MAX = 999
ABI_ERROR_MIN = 1000
ABI_ERROR_MAX = 1999

# --- deployment-layer error codes (skel -> host) -----------------------------
# POSITIVE, and >= 1000 by convention. v1 used negative codes and they did not
# survive the wire: FastRPC remaps a negative method return value (measured on
# v73: -1 -> 78, -1001 -> 512), so every distinct ABI error arrived as the same
# opaque 512 and the host could not tell them apart. Small positive values pass
# through unchanged (measured: 7 -> 7), so the codes are positive now. A kernel's
# own status must therefore stay below 1000.
HEX_OK = 0
HEX_ERR_ABI_VERSION = 1001  # host/skel ABI skew
HEX_ERR_OUT_TOO_SHORT = 1002  # out0Len < what the kernel writes
HEX_ERR_BAD_MODE = 1003  # unknown mode selector
HEX_ERR_IN_TOO_SHORT = 1004  # an input shorter than the declared shape needs
HEX_ERR_NULL_USED_BUF = 1005  # a buffer with logical len > 0 arrived NULL

ERROR_NAMES = {
    HEX_ERR_ABI_VERSION: "ABI version mismatch (host vs skel)",
    HEX_ERR_OUT_TOO_SHORT: "output buffer shorter than the kernel writes",
    HEX_ERR_BAD_MODE: "unknown mode selector",
    HEX_ERR_IN_TOO_SHORT: "input buffer shorter than the declared shape",
    HEX_ERR_NULL_USED_BUF: "buffer with logical length > 0 arrived NULL",
}

# --- dtype rules -------------------------------------------------------------
# bits per element on the wire. int4 is sub-byte and is the reason the wire unit
# has to be bytes rather than elements: two nibbles share a byte.
DTYPE_BITS = {
    "fp32": 32,
    "fp16": 16,
    "int32": 32,
    "int8": 8,
    "uint8": 8,
    "int4": 4,
}

# byte-multiple each dtype's wire length must satisfy (fp32 -> 4, fp16 -> 2,
# int8/int4 -> 1). Catches a length that is element-counted for a multi-byte
# dtype, and keeps HVX alignment assumptions honest.
DTYPE_BYTE_MULTIPLE = {
    "fp32": 4,
    "int32": 4,
    "fp16": 2,
    "int8": 1,
    "uint8": 1,
    "int4": 1,
}


def rc_band(rc: int) -> str:
    """Name the band an rc belongs to -- so reports cannot misfile one."""
    if rc == HEX_OK:
        return "ok"
    if KERNEL_STATUS_MIN <= rc <= KERNEL_STATUS_MAX:
        return "kernel_status"
    if ABI_ERROR_MIN <= rc <= ABI_ERROR_MAX:
        return "abi_error"
    return "unknown"


def wire_bytes_for(dtype: str, numel: int) -> int:
    """Bytes this dtype/element-count occupies on the wire.

    int4 packs two elements per byte, so an odd count rounds up -- that ceil is
    exactly the ``bytes == ceil(numel/2)`` rule the ABI mandates.
    """
    if dtype not in DTYPE_BITS:
        raise KeyError(f"unknown ABI dtype: {dtype!r} (known: {sorted(DTYPE_BITS)})")
    if numel < 0:
        raise ValueError(f"numel must be >= 0, got {numel}")
    bits = DTYPE_BITS[dtype]
    if bits >= 8:
        return numel * (bits // 8)
    return (numel + 1) // 2


def render_c_header() -> str:
    """Render the C view of these constants.

    The skel wrapper must agree with the host on version and error codes, and
    the only way to guarantee that is to generate one side from the other. This
    module is the source; ``helion_hexagon_abi.h`` is the rendered artifact, and
    a test asserts the checked-in file still matches -- so drift fails at test
    time rather than as a wrong number on the board.
    """
    errs = "\n".join(
        f"#define {name:<24} {value:<7} /* {ERROR_NAMES[value]} */"
        for name, value in (
            ("HEX_ERR_ABI_VERSION", HEX_ERR_ABI_VERSION),
            ("HEX_ERR_OUT_TOO_SHORT", HEX_ERR_OUT_TOO_SHORT),
            ("HEX_ERR_BAD_MODE", HEX_ERR_BAD_MODE),
            ("HEX_ERR_IN_TOO_SHORT", HEX_ERR_IN_TOO_SHORT),
            ("HEX_ERR_NULL_USED_BUF", HEX_ERR_NULL_USED_BUF),
        )
    )
    return f"""/* GENERATED from helion/_compiler/qualcomm/device/abi.py -- DO NOT EDIT.
 * Regenerate: python -c "from helion._compiler.qualcomm.device import abi; \\
 *   print(abi.render_c_header(), end='')" > helion_hexagon_abi.h
 * A test asserts this file still matches the Python source, so host/skel
 * constants cannot drift apart silently.
 */
#ifndef HELION_HEXAGON_ABI_H
#define HELION_HEXAGON_ABI_H

#define HELION_HEXAGON_ABI_VERSION {ABI_VERSION}
#define HELION_HEXAGON_NUM_INPUTS  {ABI_NUM_INPUTS}
#define HELION_HEXAGON_NUM_OUTPUTS {ABI_NUM_OUTPUTS}

#define HEX_OK                   {HEX_OK}
{errs}

#endif /* HELION_HEXAGON_ABI_H */
"""


@dataclass(frozen=True)
class MarshalSpec:
    """One dispatch buffer's declared marshaling contract (bytes).

    ``numel`` and ``dtype`` describe the logical tensor; ``wire_bytes`` is what
    is actually handed to the transport. Declaring all three lets the assert
    check them against each other, which is what catches an element count passed
    where a byte count belongs.
    """

    name: str
    dtype: str
    numel: int
    wire_bytes: int
    writes: bool = False
