"""M5-D1 judge: negative controls and evidence for the scalar float epilogue.

Every control here is a REORDERING or a misplacement, never a value change --
which is the point. All four compute the mathematically identical expression and
differ only in rounding, so the corpus has to be built so that rounding actually
diverges. ``assert_controls_are_falsifiable`` proves that on the host BEFORE any
of them is built, because a control that cannot fail reports "caught nothing" and
reads exactly like a clean run (which is how ``actsum_leak`` slipped through in
M5-C).
"""

from __future__ import annotations

import numpy as np

from helion._compiler.qualcomm import f32_epilogue as ep

from qualcomm_m5b_judge import entry_disassembly  # noqa: F401
from qualcomm_m5b_judge import percentiles  # noqa: F401

_SCALAR = ep.KERNEL_SCALAR_C


def _mut(name: str, why: str, *pairs: tuple[str, str]) -> tuple[str, str, str]:
    src = _SCALAR
    for old, new in pairs:
        assert old in src, f"{name}: anchor missing, refusing a no-op control"
        src = src.replace(old, new)
    assert src != _SCALAR, f"{name}: mutation produced an identical kernel"
    return (name, why, src)


NC_D_REVERSE = _mut(
    "d_reverse", "D accumulated in descending order",
    ("for (int d = 0; d < D; ++d) {          /* strictly ascending */",
     "for (int d = D - 1; d >= 0; --d) {"),
)

NC_ASCALE_IN_LOOP = _mut(
    "ascale_in_loop", "activation scale multiplied inside the D loop",
    ("                acc = acc + term;                  /* separate add: no FMA */",
     "                acc = acc + term * ascale[m];"),
    ("            float o = acc * ascale[m];             /* per-row, applied ONCE */",
     "            float o = acc;"),
)

NC_WSCALE_INDEX = _mut(
    "wscale_index", "weight scale indexed [n][d] instead of [d][n]",
    ("float term = p * wscale[d * N + n];", "float term = p * wscale[n * D + d];"),
)

NEGATIVE_CONTROLS = (NC_D_REVERSE, NC_ASCALE_IN_LOOP, NC_WSCALE_INDEX)


# --- host models of the WRONG implementations --------------------------------
def wrong_d_reverse(p, ws, a):
    m, d, n = p.shape
    acc = np.zeros((m, n), np.float32)
    for dd in reversed(range(d)):
        acc = acc + p[:, dd, :].astype(np.float32) * ws[dd].astype(np.float32)
    return (acc * a.astype(np.float32)[:, None]).astype(np.float32)


def wrong_ascale_in_loop(p, ws, a):
    m, d, n = p.shape
    acc = np.zeros((m, n), np.float32)
    for dd in range(d):
        term = p[:, dd, :].astype(np.float32) * ws[dd].astype(np.float32)
        acc = acc + term * a.astype(np.float32)[:, None]
    return acc.astype(np.float32)


def wrong_wscale_index(p, ws, a):
    """Index transposed. Only meaningful when the scale grid is not symmetric."""
    m, d, n = p.shape
    flat = ws.astype(np.float32).reshape(-1)
    acc = np.zeros((m, n), np.float32)
    idx = (np.arange(n)[None, :] * d + np.arange(d)[:, None]) % flat.size
    for dd in range(d):
        acc = acc + p[:, dd, :].astype(np.float32) * flat[idx[dd]]
    return (acc * a.astype(np.float32)[:, None]).astype(np.float32)


WRONG_MODELS = {
    "d_reverse": wrong_d_reverse,
    "ascale_in_loop": wrong_ascale_in_loop,
    "wscale_index": wrong_wscale_index,
}


def assert_controls_are_falsifiable(p, ws, a) -> dict[str, int]:
    """Every control must actually diverge on THIS corpus. Fails loud if not."""
    ref = ep.reference_fp32_ops(p, ws, a)
    counts = {}
    for name, fn in WRONG_MODELS.items():
        diff = int((fn(p, ws, a) != ref).sum())
        if diff == 0:
            raise AssertionError(
                f"control {name!r} produces bit-identical output on this corpus "
                f"-- it cannot fail, so running it proves nothing"
            )
        counts[name] = diff
    return counts


def variant_sources(variant: str, mode: int) -> tuple[str, str]:
    for name, _why, src in NEGATIVE_CONTROLS:
        if variant == f"nc_{name}":
            return (ep.BLOB_CHECK_C + '#include "helion_f32_epilogue.h"\n' + src,
                    ep.adapter_c(mode))
    return ep.kernel_c(), ep.adapter_c(mode)


def mismatch_report_2d(got: np.ndarray, want: np.ndarray) -> str:
    """First differing (m, n), both bit patterns, ULP distance and count."""
    if got.shape != want.shape:
        return f"shape {got.shape} != {want.shape}"
    diff = np.flatnonzero(got.reshape(-1) != want.reshape(-1))
    if diff.size == 0:
        return "bit-exact"
    m, n = np.unravel_index(diff[0], want.shape)
    g, w = np.float32(got[m, n]), np.float32(want[m, n])
    gb = int(g.view(np.uint32)) if hasattr(g, "view") else 0
    wb = int(np.float32(w).view(np.uint32))
    ulp = int(ep.ulp_diff(np.array([g]), np.array([w]))[0])
    return (
        f"first mismatch at (m={m}, n={n}): actual {float(g)!r} (0x{gb:08X}) vs "
        f"expected {float(w)!r} (0x{wb:08X}), {ulp} ULP; "
        f"{int((got != want).sum())}/{want.size} differ"
    )


def scalar_float_evidence(so_path, sdk_root, symbol="f32_epilogue_scalar") -> dict:
    """The epilogue must use SCALAR IEEE float ops and no vector float ops."""
    body = entry_disassembly(so_path, sdk_root, symbol).lower()
    return {
        "symbol": symbol,
        "sfadd": body.count("sfadd"),
        "sfmpy": body.count("sfmpy"),
        "conv_w2sf": body.count("convert_w2sf") + body.count("conv_sf2w"),
        "qf32": body.count("qf32"),
        "vrmpy": body.count("vrmpy"),
        "vmpy": body.count("vmpy"),
        "sffma": body.count("sffma") + body.count("sfmpyacc"),
        "instructions": sum(1 for ln in body.splitlines() if ln.strip()),
    }


def assert_scalar_float_evidence(ev: dict) -> list[str]:
    bad = []
    if not ev["sfadd"]:
        bad.append("no scalar IEEE add (sfadd) -- this must not be a vector path")
    if not ev["sfmpy"]:
        bad.append("no scalar IEEE multiply (sfmpy)")
    if ev["qf32"]:
        bad.append(
            "qf32 present -- that is the UNVALIDATED error model, not scalar IEEE"
        )
    if ev["sffma"]:
        bad.append("fused multiply-add present -- -ffp-contract=off was defeated")
    if ev["vrmpy"] or ev["vmpy"]:
        bad.append("vector arithmetic present in the scalar epilogue")
    return bad
