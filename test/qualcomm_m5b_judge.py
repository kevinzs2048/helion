"""M5-B judge harness: three board paths for ``Q8_PARTIAL_U8_V1``, bit-exact.

The mode is entirely integer, so there is no envelope here at all -- every
comparison is byte-identical or it is a failure. The v73 qf32 finding in
``NUMERICS.md`` is about the fp32 vector add and does not reach this path.

What this file adds over a plain "run it and diff":

* **a first-mismatch locator.** "arrays differ" is not a diagnosis; the exact
  ``(m, d, n)`` of the first differing partial is, because the coordinate says
  which loop is wrong (n -> lane/tile, d -> K-block, m -> row stride).
* **negative controls that are real layout bugs**, not noise: a swapped lane, a
  dropped K-chunk, an accumulator carried across a K-block boundary, a wrong
  output stride. Each must be caught, and each must be caught at a coordinate
  that matches the bug. A judge that has never rejected anything proves nothing.
* **a transport floor.** The raw invoke time includes FastRPC overhead, which is
  common to both paths and would silently compress any speedup ratio. A kernel
  that validates and returns immediately measures that floor so the compute
  ratio can be stated honestly rather than understated.

``NC_*`` kernels and the null probe are NEGATIVE CONTROLS / INSTRUMENTS and live
only in this fixture -- never in the production module.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

from helion._compiler.qualcomm import pack_format as pf
from helion._compiler.qualcomm import q8_partial as qp

# --- negative controls: mutations of the real HVX kernel ---------------------
# Each is ONE edit to the true kernel, so what the judge rejects is attributable
# to that edit and nothing else.

_HVX = qp.KERNEL_HVX_C

NC_LANE_SWAP = (
    "lane_swap",
    "two output lanes transposed on store",
    _HVX.replace(
        "                *(HVX_UVector*)(o) = a0;\n"
        "                *(HVX_UVector*)(o + 32) = a1;",
        "                *(HVX_UVector*)(o) = a0;\n"
        "                *(HVX_UVector*)(o + 32) = a1;\n"
        "                { int _t = o[3]; o[3] = o[4]; o[4] = _t; }",
    ),
)

NC_DROP_KCHUNK = (
    "drop_kchunk",
    "last K-chunk of every K-block skipped",
    _HVX.replace("for (int kc = 0; kc < 64; ++kc)", "for (int kc = 0; kc < 63; ++kc)"),
)

NC_ACC_CARRY = (
    "acc_carry",
    "accumulators not reset at the K-block boundary (carried across d)",
    _HVX.replace(
        "            for (int d = 0; d < D; ++d) {\n"
        "                const signed char* wb",
        "            HVX_Vector _c0 = Q6_V_vzero(), _c1 = Q6_V_vzero();\n"
        "            for (int d = 0; d < D; ++d) {\n"
        "                const signed char* wb",
    )
    .replace(
        "                HVX_Vector a0 = Q6_V_vzero(), a1 = Q6_V_vzero();",
        "                HVX_Vector a0 = _c0, a1 = _c1;",
    )
    .replace(
        "                *(HVX_UVector*)(o) = a0;",
        "                _c0 = a0; _c1 = a1;\n                *(HVX_UVector*)(o) = a0;",
    ),
)

NC_WRONG_STRIDE = (
    "wrong_stride",
    "output indexed [d][m][n] instead of [m][d][n]",
    _HVX.replace(
        "int* o = out + (long)(m * D + d) * N + nt * 64;",
        "int* o = out + (long)(d * M + m) * N + nt * 64;",
    ),
)

NEGATIVE_CONTROLS = (NC_LANE_SWAP, NC_DROP_KCHUNK, NC_ACC_CARRY, NC_WRONG_STRIDE)

# --- transport floor probe ---------------------------------------------------
# Validates exactly like the real kernel, then returns without computing. The
# difference between this and a real path is compute; what they share is FastRPC.
KERNEL_NULL_C = """
/* INSTRUMENT (fixture only): full validation, zero compute. Its OUTPUT IS
 * MEANINGLESS and must never be compared -- it exists to measure the transport
 * floor so a compute ratio is not quoted with FastRPC overhead baked into both
 * sides. */
int q8_partial_null(const unsigned char* act, const signed char* wp,
                           int* out, int M, int K, int N) {
    (void)act; (void)wp; (void)out; (void)M; (void)K; (void)N;
    return HEX_OK;
}
"""


def variant_sources(variant: str) -> tuple[str, str]:
    """(kernel_c, adapter_c) for a production variant, a control, or the probe."""
    for name, _why, src in NEGATIVE_CONTROLS:
        if variant == f"nc_{name}":
            return qp.BLOB_CHECK_C + src, qp.adapter_c("q8_partial_hvx")
    if variant == "null":
        return qp.BLOB_CHECK_C + KERNEL_NULL_C, qp.adapter_c("q8_partial_null")
    fn, _src = qp.KERNELS[variant]
    return qp.kernel_c(variant), qp.adapter_c(fn)


# --- comparison --------------------------------------------------------------
def first_mismatch(
    got: np.ndarray, want: np.ndarray
) -> tuple[int, int, int] | None:
    """Coordinate of the first differing partial, in ``[m][d][n]`` order.

    Returns None when the arrays are byte-identical. The coordinate is the
    diagnosis: a wrong ``n`` implicates the lane/tile addressing, a wrong ``d``
    the K-block boundary, a wrong ``m`` the row stride.
    """
    if got.shape != want.shape:
        raise AssertionError(f"shape {got.shape} != {want.shape}")
    diff = np.flatnonzero(got.reshape(-1) != want.reshape(-1))
    if diff.size == 0:
        return None
    return tuple(int(x) for x in np.unravel_index(diff[0], want.shape))  # type: ignore[return-value]


def mismatch_report(got: np.ndarray, want: np.ndarray) -> str:
    at = first_mismatch(got, want)
    if at is None:
        return "bit-exact"
    m, d, n = at
    bad = int((got != want).sum())
    return (
        f"first mismatch at (m={m}, d={d}, n={n}): got {got[m, d, n]} "
        f"want {want[m, d, n]}; {bad}/{want.size} elements differ"
    )


# --- disassembly evidence ----------------------------------------------------
def _objdump(sdk_root: Path) -> Path:
    p = next(
        (sdk_root / "tools" / "HEXAGON_Tools").glob("*/Tools/bin/hexagon-llvm-objdump"),
        None,
    )
    if p is None:
        raise FileNotFoundError("hexagon-llvm-objdump not found in the SDK")
    return p


def entry_disassembly(so_path: Path, sdk_root: Path, symbol: str) -> str:
    """The disassembled body of one symbol, up to the next symbol label."""
    text = subprocess.run(
        [str(_objdump(sdk_root)), "-d", str(so_path)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    marker = f"<{symbol}>:"
    if marker not in text:
        raise AssertionError(f"{symbol} not found in the disassembly of {so_path}")
    body = text.split(marker, 1)[1]
    lines: list[str] = []
    for ln in body.splitlines()[1:]:
        if ln.strip().endswith(">:"):  # next symbol label
            break
        lines.append(ln)
    return "\n".join(lines)


def vrmpy_evidence(so_path: Path, sdk_root: Path, symbol: str) -> dict[str, object]:
    """Instruction-level proof of what the built path actually does.

    ``symbol`` must be the COMPUTE function, not ``helion_kernel_entry``. The
    kernels have external linkage (the adapter is a separate translation unit),
    so they are not inlined into the entry point: disassembling the entry shows
    ~40 instructions of blob validation and a call, and reports ``vrmpy: 0`` for
    a build that is full of vrmpy. That misreading is caught rather than assumed
    by ``assert_evidence`` below, which requires the count to be non-zero where
    it must be non-zero.

    ``vmemu`` (unaligned) is the mnemonic, not ``vmem``; grepping for the latter
    reports zero on a body full of vector traffic.
    """
    body = entry_disassembly(so_path, sdk_root, symbol)
    low = body.lower()
    return {
        "symbol": symbol,
        "vrmpy": low.count("vrmpy"),
        "vmemu_loads": sum(
            1 for ln in low.splitlines() if "= vmemu(" in ln
        ),
        "vmemu_stores": sum(
            1 for ln in low.splitlines() if "vmemu(" in ln and ") =" in ln
        ),
        "vsplat": low.count("vsplat"),
        "qf32": low.count("qf32"),
        "qf16": low.count("qf16"),
        "sfadd": low.count("sfadd"),
        "instructions": sum(1 for ln in body.splitlines() if ln.strip()),
    }


def assert_evidence(variant: str, ev: dict[str, object]) -> list[str]:
    """Turn the disassembly into a verdict. Returns the list of violations.

    Reporting instruction counts is not evidence; requiring them to satisfy the
    claim is. Three claims are checked, one per failure mode:

    * the HVX build really vectorised (vrmpy + vector loads + vector stores) --
      a fast path that quietly degenerated to scalar would still be bit-exact;
    * the scalar builds contain NO vrmpy -- otherwise "slow" is not a golden;
    * nothing in this integer mode touches the float pipeline.
    """
    bad: list[str] = []
    if ev["qf32"] or ev["qf16"] or ev["sfadd"]:
        bad.append(f"{variant}: float instructions in an integer kernel ({ev})")
    if variant == "hvx":
        if not ev["vrmpy"]:
            bad.append(f"{variant}: no vrmpy -- the fast path degenerated to scalar")
        if not ev["vmemu_loads"]:
            bad.append(f"{variant}: no vector loads")
        if not ev["vmemu_stores"]:
            bad.append(f"{variant}: no vector stores")
        if not ev["vsplat"]:
            bad.append(f"{variant}: no activation splat")
    else:
        if ev["vrmpy"]:
            bad.append(f"{variant}: vrmpy present in a scalar reference path")
    return bad


def expected_counts(m: int, k: int, n: int) -> dict[str, int]:
    """Dynamic work implied by the shape -- the formula the run must match."""
    d = k // pf.K_BLOCK
    n_tiles = n // pf.N_TILE
    return {
        "k_blocks": d,
        "n_tiles": n_tiles,
        "accumulator_resets": m * n_tiles * d,
        # 2 vrmpy per K-chunk (one per N-block of the tile), 64 K-chunks per block
        "vrmpy_calls": m * n_tiles * d * 64 * 2,
        "partials": m * d * n,
        "mac_ops": m * d * n * pf.K_BLOCK,
    }


# --- percentiles -------------------------------------------------------------
def percentiles(samples: list[float]) -> dict[str, float]:
    a = np.asarray(samples, dtype=np.float64)
    return {
        "n": int(a.size),
        "median": float(np.median(a)),
        "p10": float(np.percentile(a, 10)),
        "p90": float(np.percentile(a, 90)),
        "min": float(a.min()),
        "max": float(a.max()),
    }
