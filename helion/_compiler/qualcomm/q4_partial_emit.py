"""Shared generator for the int4 nibble-partial compute kernel.

The int4 sibling of ``q8_partial_emit``. ``q4_partial.py`` (mode 11) froze the
exact int4 partial math -- slow scalar and fast HVX -- as C literals. The
compiler's matmul-region lowering needs the SAME kernels, so instead of a hand
copy that could drift, this module reuses the mode-11 literals VERBATIM and only
renames the entry SYMBOL (the region lowering names it after the recognized
matmul so the manifest's ``generated_symbol`` traces back). The companion test
asserts byte-identity, so a mode-11 edit that this did not follow is a red test.

Nothing shape-specific is baked: M/K/N are runtime launch metadata (the ABI's
rule), so one artifact serves every accepted shape.

The int4 divergence from int8 is deliberate and lives here, not as a flag on the
int8 emitter: the weight pointer is ``const unsigned char*`` (the packed nibbles
are unsigned-by-construction, 0..15, fed exactly to vrmpy's signed weight
operand), the nibble is decoded in the kernel, and the ``-8*actsum`` midpoint
correction is folded per (m, d) -- none of which the int8 kernel has. The out-gate
is byte-for-byte the same int32 ``[M, D, N]`` order ``[m][d][n]``.
"""

from __future__ import annotations

# The int4 partial compute kernel's C signature, in order. The weight operand is
# UNSIGNED (packed nibbles), unlike the int8 partial's signed carrier. Consumed
# by the device-JIT LaunchSpec parser so the marshalling adapter is generated
# from it without re-deriving the ABI.
PARTIAL_SLOW_SIGNATURE = (
    ("const unsigned char*", "act"),
    ("const unsigned char*", "wp"),
    ("int*", "out"),
    ("int", "M"),
    ("int", "K"),
    ("int", "N"),
)

# Entry signatures of the mode-11 literals -- each must be unique in its source
# so the rename anchors exactly once. If either moves, the shared generator must
# be re-anchored (asserted below, not assumed).
_SLOW_DEF = "int q4_partial_slow("
_HVX_DEF = "int q4_partial_hvx("


def partial_slow_compute_c(symbol: str) -> str:
    """The int4 partial SLOW compute kernel, entry named ``symbol``.

    Scalar, coordinate-addressed straight into the packed nibble (no production
    unpack, so an address/parity bug cannot hide), computes the ENCODED form and
    subtracts ``8*actsum`` per (m, d), accumulates in ``long long`` and
    range-checks before the int32 narrow. Contains NO adapter, NO blob check, NO
    vrmpy -- compute body only; the device-JIT layer wraps it with the
    hpk_check-validating adapter.
    """
    from . import q4_partial

    if not symbol.isidentifier():
        raise ValueError(f"kernel symbol {symbol!r} is not a C identifier")
    src = q4_partial.KERNEL_SLOW_C
    if src.count(_SLOW_DEF) != 1:
        raise AssertionError(  # pragma: no cover
            "KERNEL_SLOW_C entry signature moved; re-anchor the shared generator")
    return src.replace(_SLOW_DEF, f"int {symbol}(")


def partial_hvx_compute_c(symbol: str) -> str:
    """The int4 partial FAST (HVX) compute kernel, entry named ``symbol``.

    Nibbles are split IN-REGISTER -- ``Q6_V_vand_VV(p, 0x0F0F0F0F)`` (low, K-chunk
    2p) and ``Q6_Vub_vlsr_VubR(p, 4)`` (high, K-chunk 2p+1) -- each fed straight
    to ``vrmpy``; no int8 weight image is ever materialised, so the streamed bytes
    are genuinely half of int8. The midpoint is subtracted once per (m, d) as
    ``8*actsum`` via ``Q6_Vw_vsub_VwVw``. No float, no qf32. Carries its own HVX
    includes at the top (the device-JIT ``kernel_cpp`` hoists them above the
    ``extern "C"`` block).
    """
    from . import q4_partial

    if not symbol.isidentifier():
        raise ValueError(f"kernel symbol {symbol!r} is not a C identifier")
    src = q4_partial.KERNEL_HVX_C
    if src.count(_HVX_DEF) != 1:
        raise AssertionError(  # pragma: no cover
            "KERNEL_HVX_C entry signature moved; re-anchor the shared generator")
    return src.replace(_HVX_DEF, f"int {symbol}(")
