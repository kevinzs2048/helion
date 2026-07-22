"""D-A2: Q4 DOUBLE-corrected integer partial (Phase-D emitter).

The Q4 sibling of ``q8_corrected_partial_emit``. The Gap B ``q4_partial`` already
folds the nibble midpoint (``-8*Sum_act``) to return the corrected LOGICAL partial
``Sum a_u8 * logical_int4``; torchao GPT-2 additionally needs the per-token
activation zero-point term. This emitter folds BOTH corrections into the compiler
partial kernel, per (m, d, n):

    corrected[m,d,n] = Sum_k a_u8[m,k]*stored_nibble[k,n]   (stored = logical+8)
                       - 8 * Sum_k a_u8[m,k]                (weight midpoint)
                       - zp_u8[m] * logical_sumw[d,n]        (activation zero point)

so the out-gate is the doubly-corrected integer partial and the accepted scalar
epilogue consumes it unchanged. ``logical_sumw[d,n] = Sum_{k in block d}
logical_int4[k,n]`` is the Q4 blob's own sumw section (LOGICAL, not stored-nibble).
Both corrections are EXACT integer, applied before D is reduced. New Phase-D
artifact; the Gap B q4_partial source / build id are NOT modified.
"""

from __future__ import annotations

CORRECTED_SLOW_SIGNATURE = (
    ("const unsigned char*", "act"),
    ("const unsigned char*", "wp"),   # packed nibbles (unsigned by construction)
    ("const int*", "sumw"),           # logical int4 sum [D,N]
    ("const int*", "azp"),            # u8-domain activation zero point [M]
    ("int*", "out"),
    ("int", "M"),
    ("int", "K"),
    ("int", "N"),
)


def emit_q4_corrected_partial_slow_c(symbol: str) -> str:
    """Scalar Q4 double-corrected partial: the Gap B q4_partial slow nibble decode
    + ``-8*actsum`` weight midpoint + the per-(m,d,n) ``- zp_u8[m]*logical_sumw``
    activation term. ``long long`` accumulate, range-checked before int32 narrow.
    No adapter, no blob check, no vrmpy."""
    if not symbol.isidentifier():
        raise ValueError(f"kernel symbol {symbol!r} is not a C identifier")
    return f"""extern "C" int {symbol}(const unsigned char* act,
    const unsigned char* wp, const int* sumw, const int* azp,
    int* out, int M, int K, int N) {{
    const int D = K / 256;
    for (int m = 0; m < M; ++m) {{
        const long long z = (long long)azp[m];        /* u8-domain zero point */
        for (int d = 0; d < D; ++d) {{
            /* recomputed per (m, d): each K-block has its own window */
            long long actsum = 0;
            for (int kk = 0; kk < 256; ++kk) actsum += act[m * K + d * 256 + kk];
            for (int n = 0; n < N; ++n) {{
                const int nt = n / 64, nb = (n % 64) / 32, lane = n % 32;
                long long acc = 0;
                for (int kk = 0; kk < 256; ++kk) {{
                    const int kc = kk / 4, j = kk % 4;
                    const long v = (long)(((nt * D + d) * 2 + nb) * 64 + kc);
                    const long byte = (v >> 1) * 128 + lane * 4 + j;
                    const unsigned int enc =
                        (v & 1) ? (unsigned int)(wp[byte] >> 4)
                                : (unsigned int)(wp[byte] & 0x0F);
                    acc += (long long)act[m * K + d * 256 + kk] * (long long)enc;
                }}
                acc -= 8LL * actsum;                    /* weight midpoint fold */
                acc -= z * (long long)sumw[d * N + n];  /* activation zp correction */
                if (acc > 2147483647LL || acc < -2147483648LL)
                    return HEX_KSTAT_PARTIAL_RANGE;
                out[(m * D + d) * N + n] = (int)acc;
            }}
        }}
    }}
    return HEX_OK;
}}
"""

# FAST (HVX) Q4 double-corrected partial is DEFERRED (same reason as Q8: the HVX
# int32 vector-by-scalar multiply for the zp*sumw term must be pinned and confirmed
# on silicon; an HVX kernel cannot be host-verified). SLOW is the host-bit-exact
# golden D-A2 ships.
