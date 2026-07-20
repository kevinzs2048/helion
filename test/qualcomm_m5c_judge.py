"""M5-C judge harness for ``Q4_PARTIAL_U8_V1``: seven negative controls.

Q4 has more ways to be subtly wrong than Q8, and most of them still produce
plausible numbers: swap the nibble halves and every partial is wrong but nothing
crashes; drop the midpoint correction and the result is off by a constant that
looks like a scale problem; leak one block's activation sum into the next and
only the later K-blocks move. So each control isolates ONE of those, and each
must be caught at a coordinate that matches what it broke.

Every mutation is asserted to have actually changed the source. A ``.replace()``
that silently missed would compile, agree with the real kernel, and be reported
as "caught nothing" -- which reads exactly like a clean run.

``NC_*`` kernels and the null probe are fixture-only and must never appear in the
production module.
"""

from __future__ import annotations

import numpy as np

from helion._compiler.qualcomm import pack_format as pf
from helion._compiler.qualcomm import q4_partial as q4

from qualcomm_m5b_judge import entry_disassembly  # noqa: F401  (re-exported)
from qualcomm_m5b_judge import first_mismatch
from qualcomm_m5b_judge import percentiles  # noqa: F401
from qualcomm_m5b_judge import vrmpy_evidence

_HVX = q4.KERNEL_HVX_C


def _mut(name: str, why: str, *pairs: tuple[str, str]) -> tuple[str, str, str]:
    src = _HVX
    for old, new in pairs:
        assert old in src, f"{name}: anchor not found, refusing a no-op control"
        src = src.replace(old, new)
    assert src != _HVX, f"{name}: mutation produced an identical kernel"
    return (name, why, src)


NC_NIBBLE_SWAP = _mut(
    "nibble_swap", "low/high nibble paired with the wrong activation K-chunk",
    ("a0 = Q6_Vw_vrmpyacc_VwVubVb(a0, vlo, Q6_V_vand_VV(p0, m0f));\n"
     "                    a0 = Q6_Vw_vrmpyacc_VwVubVb(a0, vhi, Q6_Vub_vlsr_VubR(p0, 4));",
     "a0 = Q6_Vw_vrmpyacc_VwVubVb(a0, vhi, Q6_V_vand_VV(p0, m0f));\n"
     "                    a0 = Q6_Vw_vrmpyacc_VwVubVb(a0, vlo, Q6_Vub_vlsr_VubR(p0, 4));"),
)

NC_NO_CORRECTION = _mut(
    "no_correction", "the -8*actsum midpoint correction is never applied",
    ("                a0 = Q6_Vw_vsub_VwVw(a0, corr);\n"
     "                a1 = Q6_Vw_vsub_VwVw(a1, corr);", ""),
)

NC_DOUBLE_CORRECTION = _mut(
    "double_correction", "the midpoint correction is applied twice",
    ("                a1 = Q6_Vw_vsub_VwVw(a1, corr);",
     "                a1 = Q6_Vw_vsub_VwVw(a1, corr);\n"
     "                a0 = Q6_Vw_vsub_VwVw(a0, corr);\n"
     "                a1 = Q6_Vw_vsub_VwVw(a1, corr);"),
)

NC_ACTSUM_LEAK = _mut(
    "actsum_leak", "actsum computed once and reused across K-blocks",
    ("            for (int d = 0; d < D; ++d) {\n"
     "                const unsigned char* wb",
     "            int _leak = -1;\n"
     "            for (int d = 0; d < D; ++d) {\n"
     "                const unsigned char* wb"),
    ("                int actsum = 0;\n"
     "                for (int kk = 0; kk < 256; ++kk) actsum += ar[kk];",
     "                int actsum;\n"
     "                if (_leak < 0) { _leak = 0;\n"
     "                    for (int kk = 0; kk < 256; ++kk) _leak += ar[kk]; }\n"
     "                actsum = _leak;"),
)

NC_PARITY_VECTOR = _mut(
    "parity_vector", "packed vector index parity flipped (wrong K-chunk pair)",
    ("wb + (long)(0 * 32 + pv) * 128", "wb + (long)(0 * 32 + (pv ^ 1)) * 128"),
)

NC_WRONG_STRIDE = _mut(
    "wrong_stride", "output indexed [d][m][n] instead of [m][d][n]",
    ("int* o = out + (long)(m * D + d) * N + nt * 64;",
     "int* o = out + (long)(d * M + m) * N + nt * 64;"),
)

# Six source mutations; the seventh control is data-side (one packed nibble
# changed in the blob), applied by the board driver against the REAL kernel.
NEGATIVE_CONTROLS = (
    NC_NIBBLE_SWAP, NC_NO_CORRECTION, NC_DOUBLE_CORRECTION,
    NC_ACTSUM_LEAK, NC_PARITY_VECTOR, NC_WRONG_STRIDE,
)

KERNEL_NULL_C = """
/* INSTRUMENT (fixture only): validates, computes nothing. Output is MEANINGLESS
 * and must never be compared -- it measures the transport floor. */
int q4_partial_null(const unsigned char* act, const unsigned char* wp,
                    int* out, int M, int K, int N) {
    (void)act; (void)wp; (void)out; (void)M; (void)K; (void)N;
    return HEX_OK;
}
"""


def variant_sources(variant: str) -> tuple[str, str]:
    for name, _why, src in NEGATIVE_CONTROLS:
        if variant == f"nc_{name}":
            return (q4.BLOB_CHECK_C + '#include "helion_q4_partial.h"\n' + src,
                    q4.adapter_c("q4_partial_hvx"))
    if variant == "null":
        return (q4.BLOB_CHECK_C + '#include "helion_q4_partial.h"\n' + KERNEL_NULL_C,
                q4.adapter_c("q4_partial_null"))
    fn, _src = q4.KERNELS[variant]
    return q4.kernel_c(variant), q4.adapter_c(fn)


def bound_kernel_symbol(variant: str) -> str:
    if variant == "null":
        return "q4_partial_null"
    if variant.startswith("nc_"):
        return "q4_partial_hvx"
    return q4.KERNELS[variant][0]


def mismatch_report(got: np.ndarray, want: np.ndarray) -> str:
    """First bad coordinate, both bit patterns, and how many differ."""
    at = first_mismatch(got, want)
    if at is None:
        return "bit-exact"
    m, d, n = at
    g, w = int(got[m, d, n]), int(want[m, d, n])
    return (
        f"first mismatch at (m={m}, d={d}, n={n}): "
        f"actual {g} (0x{g & 0xFFFFFFFF:08X}) vs expected {w} (0x{w & 0xFFFFFFFF:08X}); "
        f"{int((got != want).sum())}/{want.size} differ"
    )


def q4_evidence(so_path, sdk_root, symbol: str) -> dict[str, object]:
    """Q8's counters plus the two that make a nibble kernel a nibble kernel."""
    ev = dict(vrmpy_evidence(so_path, sdk_root, symbol))
    body = entry_disassembly(so_path, sdk_root, symbol).lower()
    ev["vand"] = body.count("vand(")
    ev["vlsr"] = body.count("vlsr(")
    ev["vasr"] = body.count("vasr(")  # arithmetic shift would sign-extend: wrong
    ev["vsub"] = body.count("vsub(")
    return ev


def assert_q4_evidence(variant: str, ev: dict[str, object]) -> list[str]:
    """Verdict, not commentary. Returns the violations."""
    bad: list[str] = []
    if ev["qf32"] or ev["qf16"] or ev["sfadd"]:
        bad.append(f"{variant}: float instructions in an integer kernel")
    if variant == "hvx":
        if not ev["vrmpy"]:
            bad.append(f"{variant}: no vrmpy -- fast path degenerated to scalar")
        if not ev["vand"]:
            bad.append(f"{variant}: no nibble mask (vand)")
        if not ev["vlsr"]:
            bad.append(f"{variant}: no LOGICAL shift (vlsr) for the high nibble")
        if ev["vasr"]:
            bad.append(
                f"{variant}: arithmetic shift present -- vasr would sign-extend "
                f"the high nibble, which is unsigned by construction"
            )
        if not ev["vmemu_loads"]:
            bad.append(f"{variant}: no vector loads")
        if not ev["vmemu_stores"]:
            bad.append(f"{variant}: no vector stores")
        if not ev["vsub"]:
            bad.append(f"{variant}: no vsub -- the midpoint correction is missing")
        # A version that unpacked to a full int8 image would store once per
        # weight vector inside the pv loop; the real kernel stores only its two
        # accumulators per (m, nt, d).
        if int(ev["vmemu_stores"]) > 4:
            bad.append(
                f"{variant}: {ev['vmemu_stores']} vector stores -- too many for "
                f"accumulators alone; looks like a materialised unpack buffer"
            )
    else:
        if ev["vrmpy"]:
            bad.append(f"{variant}: vrmpy in a scalar reference path")
    return bad


def expected_counts(m: int, k: int, n: int) -> dict[str, int]:
    d = k // pf.K_BLOCK
    n_tiles = n // pf.N_TILE
    return {
        "k_blocks": d,
        "n_tiles": n_tiles,
        "actsum_evaluations": m * d,
        "packed_vectors_per_block": 32,
        # 2 N-blocks x 2 nibble halves per packed vector, 32 packed vectors
        "vrmpy_calls": m * n_tiles * d * 32 * 4,
        "nibble_ops": m * n_tiles * d * 32 * 4,  # one vand + one vlsr per (nb, pv)
        "partials": m * d * n,
    }
