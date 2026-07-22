"""Shared generator for the int8 integer-partial compute kernel.

``q8_partial.py`` (mode 10, the quantized-dispatch path) froze the exact partial
math as a C literal. The compiler's matmul-region lowering needs the SAME kernel,
so a divergence is impossible-by-construction rather than caught later: this
module is the single parametrized source, and ``q8_partial.py``'s frozen literal
is a byte-identical regression anchor (asserted in the tests, not assumed here).

The kernel is emitted verbatim except for the entry SYMBOL, which the region
lowering names after the region so the manifest's ``generated_symbol`` traces to
the recognized matmul. Nothing shape-specific is baked: M/K/N are runtime launch
metadata (the ABI's rule), so one artifact serves every accepted shape and the
build key never carries a runtime shape as if it were a compile specialization.
"""

from __future__ import annotations

# The int8 partial slow kernel, verbatim from q8_partial.KERNEL_SLOW_C with the
# entry symbol turned into a placeholder. The companion test asserts
# ``partial_slow_compute_c("q8_partial_slow") == q8_partial.KERNEL_SLOW_C`` so
# this copy can never drift from the mode-10 golden without a red test.
_SLOW_TEMPLATE = """
/* PATH_SLOW: scalar, coordinate-addressed straight into the packed body.
 * Accumulates in long long and range-checks before narrowing, so the reference
 * path cannot itself rely on (or hide) a signed overflow. */
int __SYMBOL__(const unsigned char* act, const signed char* wp,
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

# The partial compute kernel's C signature, in order. Consumed by the device-JIT
# LaunchSpec parser so the marshalling adapter can be generated from it without
# re-deriving the ABI.
PARTIAL_SLOW_SIGNATURE = (
    ("const unsigned char*", "act"),
    ("const signed char*", "wp"),
    ("int*", "out"),
    ("int", "M"),
    ("int", "K"),
    ("int", "N"),
)


def partial_slow_compute_c(symbol: str) -> str:
    """The int8 partial slow compute kernel, entry named ``symbol``.

    Reads the packed q8x4x2 body by the closed-form coordinate formula (no
    production-unpack call, so an address bug cannot be hidden), accumulates in
    ``long long`` and range-checks before the int32 narrow. Contains NO adapter,
    NO blob check, NO vrmpy -- it is the compute body only; the device-JIT layer
    wraps it with the hpk_check-validating adapter.
    """
    if not symbol.isidentifier():
        raise ValueError(f"kernel symbol {symbol!r} is not a C identifier")
    return _SLOW_TEMPLATE.replace("__SYMBOL__", symbol)


# The int8 partial FAST (HVX vrmpy) compute kernel. The single source is
# ``q8_partial.KERNEL_HVX_C`` (mode 10's frozen literal); this reuses it verbatim
# with only the entry symbol renamed, so it CANNOT drift from the mode-10 golden
# (the companion test asserts ``partial_hvx_compute_c("q8_partial_hvx")`` equals
# it). Unlike the slow body, this source LEADS WITH #include <hexagon_types.h>
# etc. -- the device-JIT ``kernel_cpp`` hoists those above the ``extern "C"``
# block; wrapping them inside it would be a defect.
_HVX_DEF = "int q8_partial_hvx("


def partial_hvx_compute_c(symbol: str) -> str:
    """The int8 partial FAST (HVX vrmpy) compute kernel, entry named ``symbol``.

    One vrmpy pair per K-chunk into two int32 accumulators (the 2-N-block tile),
    reset per (m, n_tile, d), stored per K-block -- the K-blocks stay apart, so
    the out-gate is int32 ``[M, D, N]`` and no accumulator crosses a K-block. No
    float, no qf32; ``uint8 x int8`` is vrmpy's native signedness. Carries its own
    HVX includes at the top (handled by the build layer).
    """
    from . import q8_partial

    if not symbol.isidentifier():
        raise ValueError(f"kernel symbol {symbol!r} is not a C identifier")
    src = q8_partial.KERNEL_HVX_C
    if src.count(_HVX_DEF) != 1:
        raise AssertionError(  # pragma: no cover
            "KERNEL_HVX_C entry signature moved; the shared generator must be "
            "re-anchored")
    return src.replace(_HVX_DEF, f"int {symbol}(")
