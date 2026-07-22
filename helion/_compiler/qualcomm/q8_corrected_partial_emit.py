"""D-A1: Q8 activation-zero-point-CORRECTED integer partial (Phase-D emitter).

The Gap B ``q8_partial`` returns the raw uint8 dot ``partial_u8[m,d,n] = SUM_k
u8[m,k]*w_i8[k,n]`` and leaves the per-token activation zero point to a HOST
rank-one correction applied AFTER the epilogue collapses D -- which is not
bit-exact (a different association order). torchao GPT-2 uses per-token ASYMMETRIC
activation quantization, so that term is real and must be exact.

This module folds the correction INTO the compiler-generated partial kernel, PER
(m, d, n), so the out-gate is already the corrected integer partial and the
accepted scalar epilogue consumes it unchanged (still bit-exact):

    corrected[m,d,n] = SUM_k u8[m,k]*w_i8[k,n]  -  z_u8[m] * sumw[d,n]

``z_u8[m]`` is the u8-domain activation zero point (torchao ``z_s8 + 128``, int32),
``sumw[d,n] = SUM_{k in K-block d} w_i8[k,n]`` is the blob's own (previously
unconsumed) sumw section. The correction is EXACT integer, subtracted before D is
reduced -- the epilogue's fp32 order is untouched. New Phase-D artifact; the Gap B
q8_partial source / build id are NOT modified.
"""

from __future__ import annotations

# Signature of the corrected partial compute kernel. in2 is the u8-domain
# activation zero point (int32 [M]); sumw is int32 [D,N] (the blob section).
CORRECTED_SLOW_SIGNATURE = (
    ("const unsigned char*", "act"),
    ("const signed char*", "wp"),
    ("const int*", "sumw"),
    ("const int*", "azp"),
    ("int*", "out"),
    ("int", "M"),
    ("int", "K"),
    ("int", "N"),
)


def emit_q8_corrected_partial_slow_c(symbol: str) -> str:
    """Scalar corrected partial: the Gap B q8_partial slow math + the per-(m,d,n)
    ``- z_u8[m]*sumw[d,n]`` term. ``long long`` accumulate, range-checked before
    the int32 narrow. No adapter, no blob check, no vrmpy."""
    if not symbol.isidentifier():
        raise ValueError(f"kernel symbol {symbol!r} is not a C identifier")
    return f"""extern "C" int {symbol}(const unsigned char* act,
    const signed char* wp, const int* sumw, const int* azp,
    int* out, int M, int K, int N) {{
    const int D = K / 256;
    for (int m = 0; m < M; ++m) {{
        const long long z = (long long)azp[m];        /* u8-domain zero point */
        for (int d = 0; d < D; ++d) {{
            for (int n = 0; n < N; ++n) {{
                const int nt = n / 64, nb = (n % 64) / 32, lane = n % 32;
                long long acc = 0;
                for (int kk = 0; kk < 256; ++kk) {{
                    const int kc = kk / 4, j = kk % 4;
                    const long v = (long)(((nt * D + d) * 2 + nb) * 64 + kc);
                    const long flat = (v * 32 + lane) * 4 + j;
                    acc += (long long)act[m * K + d * 256 + kk]
                         * (long long)wp[flat];
                }}
                acc -= z * (long long)sumw[d * N + n];  /* zp correction */
                if (acc > 2147483647LL || acc < -2147483648LL)
                    return HEX_KSTAT_PARTIAL_RANGE;
                out[(m * D + d) * N + n] = (int)acc;
            }}
        }}
    }}
    return HEX_OK;
}}
"""


# The FAST (HVX) corrected partial is DEFERRED: the Gap B vrmpy accumulation plus a
# vector ``- z_u8[m]*sumw`` correction is straightforward, but the correct HVX
# int32 vector-by-scalar multiply intrinsic must be pinned and its numerics
# confirmed on silicon before it ships (an HVX kernel cannot be host-verified). The
# SLOW corrected partial above is the host-bit-exact golden; D-A1 delivers it, and
# the FAST corrected kernel follows once B validates the slow numerics on board.
