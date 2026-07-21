"""The int8-activation bridge: torch's activation convention onto the kernel's.

The Hexagon kernels take **uint8 activations with no zero point** (M5-B chose
that deliberately). Every PyTorch quantization flow produces **int8**, quantized
per token, symmetric or asymmetric. This module is the whole of the difference,
and it is arithmetic on the host -- no kernel, ABI, blob-format or
numerics-status change.

## The frozen contract

Given torch's per-token quantized activation ``q_s8`` with scale ``ascale[m]``
and zero point ``z_s8[m]`` (0 in the symmetric case)::

    u8[m,k]  = q_s8[m,k] + 128            exact: [-128,127] -> [0,255]
    z_u8[m]  = z_s8[m]  + 128

    desired[m,n] = ascale[m] * SUM_d ( partial_u8[m,d,n] - z_u8[m]*sumw[d,n] )
                                        * wscale[d,n]

The kernel returns ``ascale[m] * SUM_d partial_u8[m,d,n] * wscale[d,n]``, so the
whole correction is::

    corr[n] = SUM_d sumw[d,n] * wscale[d,n]        per COLUMN, per weight
    out    -= (ascale[m] * z_u8[m]) OUTER corr[n]

Two properties make this cheap, and they are the reason no kernel change is
needed:

* ``sumw`` is **already in every blob** (``HPK_W_SUMW_*``, validated since M5 but
  never consumed). ``corr`` is derived once per weight, at load.
* The correction is **rank one** -- and stays rank one for a per-token
  ``z_s8[m]``, because ``z`` is indexed only by ``m``. So symmetric and
  asymmetric activations cost exactly the same.

## What this is NOT

It is **not bit-exact** against a dequantised reference, and no test here claims
it is. The device collapses the ``d`` axis before the per-``d`` term can be
subtracted, so the correction is applied afterwards in a different association
order. ``BRIDGE_TOLERANCE`` states the resulting criterion and where its
constants come from; the M5 staged bit-exact judge does not apply and is not
reused.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from . import pack_format as pf


class ActivationBridgeError(ValueError):
    """The activation convention did not hold. Never silently repaired."""


# The int8 -> uint8 offset. Not a tunable: it is the width of the signed domain,
# and the tests assert z_s8=0 maps to exactly this.
UINT8_OFFSET = 128


@dataclass(frozen=True)
class BridgeTolerance:
    """Scale-aware acceptance for the bridged path.

    ``max_abs_err <= atol + rtol_fs * max|reference|`` -- the error is judged
    against the **full scale of the output**, not element by element.

    That choice is deliberate and was made after the first version of this class
    got it wrong. Judging ``abs_err <= atol + rtol*|ref|`` per element looks
    stricter and is not: the outputs contain near-zero elements produced by
    cancellation, where any absolute error is a huge *relative* one. Measured
    across the S0 matrix, per-element ``max_rel`` reaches **4.675e-01** on
    Q4/K768/N3072 while ``max_abs`` there is **8.6e-07** against an output whose
    full scale is 0.78. A per-element criterion loose enough to admit that is
    loose enough to admit almost anything, and the first draft of this file
    passed every negative control's cousin for exactly that reason.

    Constants, derived from measurement rather than tuned until green -- worst
    observed ``max_abs / max|ref|`` over the whole S0 matrix (Q8 and Q4, K512
    N128 and K768 N3072, M in 1/4/6, symmetric and asymmetric):

        Q8   6.197e-06 / 12.7  = 4.9e-07
        Q4   8.592e-07 / 0.784 = 1.1e-06      <- worst

    ``rtol_fs = 1e-5`` therefore sits about 9x above the worst measured value:
    tight enough that a real defect moves it, loose enough to survive fp32
    ordering. ``atol`` only protects an all-zero output from dividing by nothing.

    ``max_rel`` and ``rel_rms`` are still computed and REPORTED, because they are
    useful diagnostics -- they are just not the gate.
    """

    atol: float = 1e-6
    rtol_fs: float = 1e-5

    def passes(self, got: np.ndarray, ref: np.ndarray) -> dict[str, object]:
        got = np.asarray(got, dtype=np.float64)
        ref = np.asarray(ref, dtype=np.float64)
        err = np.abs(got - ref)
        full_scale = float(np.abs(ref).max())
        bound = self.atol + self.rtol_fs * full_scale
        rel = err / np.maximum(np.abs(ref), 1e-30)
        max_abs = float(err.max())
        return {
            "max_abs": max_abs,
            "max_rel": float(rel.max()),          # diagnostic, NOT the gate
            "rel_rms": float(np.sqrt(np.mean(rel**2))),
            "full_scale": full_scale,
            "abs_over_full_scale": max_abs / max(full_scale, 1e-30),
            "bound": bound,
            "passes": bool(max_abs <= bound),
            "atol": self.atol,
            "rtol_fs": self.rtol_fs,
        }


BRIDGE_TOLERANCE = BridgeTolerance()


def _check_scale(ascale: torch.Tensor, m: int) -> None:
    if not isinstance(ascale, torch.Tensor) or ascale.dtype != torch.float32:
        raise ActivationBridgeError(
            f"activation scale must be a float32 tensor, got "
            f"{getattr(ascale, 'dtype', type(ascale))}")
    if ascale.ndim != 1 or ascale.shape[0] != m:
        raise ActivationBridgeError(
            f"activation scale must be [M]={m}, got {tuple(ascale.shape)}")
    if not bool(torch.isfinite(ascale).all()):
        raise ActivationBridgeError("activation scale has a non-finite entry")


def _check_zero_point(zp_s8: torch.Tensor, m: int) -> None:
    if not isinstance(zp_s8, torch.Tensor):
        raise ActivationBridgeError("zero point must be a tensor")
    if zp_s8.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64):
        raise ActivationBridgeError(
            f"zero point must be an integer tensor, got {zp_s8.dtype}")
    if zp_s8.ndim != 1 or zp_s8.shape[0] != m:
        raise ActivationBridgeError(
            f"zero point must be [M]={m}, got {tuple(zp_s8.shape)}")
    lo = int(zp_s8.min())
    hi = int(zp_s8.max())
    # The signed domain, checked BEFORE the offset: a zero point outside it
    # means the caller is handing us a uint8 zero point already offset, and
    # adding 128 again would be a silent 128-count bias in every output.
    if lo < -128 or hi > 127:
        raise ActivationBridgeError(
            f"int8 zero point out of range: [{lo}, {hi}] is not within "
            f"[-128, 127]. A zero point already in the uint8 domain must not be "
            f"passed here -- it would be offset twice")


def to_uint8(q_s8: torch.Tensor, zp_s8: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(q_s8 + 128, zp_s8 + 128)``, with both ranges checked fail-loud."""
    if not isinstance(q_s8, torch.Tensor) or q_s8.dtype != torch.int8:
        raise ActivationBridgeError(
            f"quantized activation must be int8 [M, K]; got "
            f"{getattr(q_s8, 'dtype', type(q_s8))}. uint8 here would mean the "
            f"caller already offset it, and offsetting twice is silent bias")
    if q_s8.ndim != 2:
        raise ActivationBridgeError(
            f"quantized activation must be 2D [M, K], got {q_s8.ndim}D")
    m = q_s8.shape[0]
    _check_zero_point(zp_s8, m)
    # widen before adding: int8 + 128 overflows int8
    u8 = (q_s8.to(torch.int16) + UINT8_OFFSET).to(torch.uint8)
    zp_u8 = zp_s8.to(torch.int32) + UINT8_OFFSET
    if int(zp_u8.min()) < 0 or int(zp_u8.max()) > 255:
        raise ActivationBridgeError(
            f"uint8 zero point out of range after the offset: "
            f"[{int(zp_u8.min())}, {int(zp_u8.max())}]")
    return u8, zp_u8


def correction_vector(handle) -> torch.Tensor:
    """``corr[n] = SUM_d sumw[d,n] * wscale[d,n]``, from the blob's own sections.

    Accumulated over ``d`` **ascending, in fp32**, deliberately: that is the
    order the frozen epilogue uses (``f32_epilogue.reference_fp32_ops``), and the
    correction is subtracted from that epilogue's result. Summing in fp64 here
    would be more accurate in isolation and *less* faithful in context.
    """
    geo = pf.blob_geometry(handle.layout_id, handle.k, handle.n)
    blob = handle.blob
    wscale = np.frombuffer(
        blob[geo.scale_off: geo.scale_off + geo.scale_bytes],
        dtype=np.float32).reshape(handle.d, handle.n)
    sumw = np.frombuffer(
        blob[geo.sumw_off: geo.sumw_off + geo.sumw_bytes],
        dtype=np.int32).reshape(handle.d, handle.n)
    acc = np.zeros(handle.n, dtype=np.float32)
    for dd in range(handle.d):  # ASCENDING, and that is part of the contract
        acc = (acc + sumw[dd].astype(np.float32) * wscale[dd]).astype(np.float32)
    return torch.from_numpy(acc.copy())


def apply_correction(out: torch.Tensor, ascale: torch.Tensor,
                     zp_u8: torch.Tensor, corr: torch.Tensor) -> torch.Tensor:
    """``out - (ascale * zp_u8) OUTER corr``. Shapes are checked, not broadcast."""
    if out.ndim != 2:
        raise ActivationBridgeError(f"output must be 2D [M, N], got {out.ndim}D")
    m, n = out.shape
    _check_scale(ascale, m)
    if zp_u8.ndim != 1 or zp_u8.shape[0] != m:
        raise ActivationBridgeError(
            f"uint8 zero point must be [M]={m}, got {tuple(zp_u8.shape)}")
    if corr.ndim != 1 or corr.shape[0] != n:
        raise ActivationBridgeError(
            f"correction must be [N]={n}, got {tuple(corr.shape)} -- a "
            f"correction indexed by D or by K would be silently wrong here")
    row = (ascale.to(torch.float32) * zp_u8.to(torch.float32))
    return out - torch.outer(row, corr.to(torch.float32))


def quantize_activation_per_token(
    x: torch.Tensor, *, symmetric: bool = True
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """fp32 ``[M, K]`` -> ``(q_s8, scale, zp_s8)``, per token.

    Matches the semantics of torchao's per-token int8 dynamic activation
    quantization closely enough to be judged against it; S1 consumes torchao's
    own qparams instead of these, so this exists to make the bridge testable
    without pulling the quantizer into the contract.
    """
    if x.ndim != 2:
        raise ActivationBridgeError(f"activation must be 2D [M, K], got {x.ndim}D")
    x = x.to(torch.float32)
    if symmetric:
        amax = x.abs().amax(dim=1).clamp(min=1e-12)
        scale = (amax / 127.0).to(torch.float32)
        q = torch.round(x / scale[:, None]).clamp(-128, 127).to(torch.int8)
        zp = torch.zeros(x.shape[0], dtype=torch.int32)
    else:
        lo = x.amin(dim=1)
        hi = x.amax(dim=1)
        scale = ((hi - lo) / 255.0).clamp(min=1e-12).to(torch.float32)
        # zero point in the SIGNED domain, which is what to_uint8 expects
        zp = torch.round(-128.0 - lo / scale).clamp(-128, 127).to(torch.int32)
        q = torch.round(x / scale[:, None] + zp[:, None]).clamp(-128, 127).to(torch.int8)
    return q, scale, zp


# ---------------------------------------------------------------------------
# An error bound derived from the arithmetic, not from the acceptance corpus
# ---------------------------------------------------------------------------
#
# BRIDGE_TOLERANCE's constants came from the worst error measured on the very
# cases it then judged. Even with headroom that is fitting the gate to the
# answers. What follows is independent of any corpus: it is the standard
# floating-point bound for the operation chain this path actually performs.
#
#     out = ascale * SUM_d (partial*wscale)  -  (ascale*z_u8) * SUM_d (sumw*wscale)
#
# Both sums are accumulated over d ASCENDING in fp32. For a sequential sum of D
# rounded products, the classic bound (Higham, *Accuracy and Stability of
# Numerical Algorithms*) is |error| <= gamma_k * SUM |terms|, with
# gamma_k = k*u / (1 - k*u) and u = 2**-24 for fp32.
#
# COUNT THE ROUNDINGS, do not guess at them. Per output element:
#
#   chain 1 (the kernel's own epilogue)
#       D  multiplications  partial[d] * wscale[d]
#       D  additions        acc += ...          (the first is exact; counted anyway)
#       1  multiplication   acc * ascale
#       -> 2D + 1
#   chain 2 (the correction)
#       D  multiplications  sumw[d] * wscale[d]
#       D  additions        corr += ...
#       2  multiplications  ascale * z_u8, then * corr
#       -> 2D + 2
#   final
#       1  subtraction, covered by the ulp32 term below
#
# So k = 2D + 2 bounds BOTH chains. An earlier version of this file wrote
# k = D + 3, which happens to coincide at D = 1 and is too small for every
# larger D -- it counted the sum as D roundings rather than 2D. The held-out
# numbers did not catch it, because a bound can be too small and still hold on
# the data you happen to have; that is exactly why the count is written out
# here rather than justified by results.
#
#     B = safety * gamma(2D+2) * |ascale| * (S_partial + S_corr)
#         + safety * ulp32(reference)
#     S_partial[m,n] = SUM_d |partial_u8[m,d,n] * wscale[d,n]|
#     S_corr[m,n]    = |z_u8[m]| * SUM_d |sumw[d,n] * wscale[d,n]|
#
# The ulp term covers the representation of the result itself, which no relative
# bound can absorb.
#
# SAFETY was fixed at 2.0 on the DEVELOPMENT corpus (the original 24
# combinations), where the worst observed |err|/B at safety=1 was 0.3717 with
# the (too small) k = D+3 -- so the bound already held with 2.7x margin before
# any factor was applied, and correcting k to 2D+2 only loosens it. It was then
# frozen, and only afterwards evaluated on a held-out corpus that took no part
# in choosing it.

FP32_U = 2.0**-24
BOUND_SAFETY = 2.0


def _gamma(k: int, u: float = FP32_U) -> float:
    ku = k * u
    if ku >= 1.0:
        raise ActivationBridgeError(f"gamma({k}) is undefined: k*u >= 1")
    return ku / (1.0 - ku)


def error_bound(partial_u8: np.ndarray, wscale: np.ndarray, sumw: np.ndarray,
                ascale: np.ndarray, zp_u8: np.ndarray, reference: np.ndarray,
                *, safety: float = BOUND_SAFETY) -> np.ndarray:
    """Per-element bound ``B[m,n]`` on the host bridge's fp32 error.

    A verification facility, not part of the production path: it needs the
    integer partials, which the fast path never materialises.
    """
    partial_u8 = np.asarray(partial_u8, dtype=np.float64)
    wscale = np.asarray(wscale, dtype=np.float64)
    sumw = np.asarray(sumw, dtype=np.float64)
    ascale = np.asarray(ascale, dtype=np.float64)
    zp_u8 = np.asarray(zp_u8, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    m, d, n = partial_u8.shape
    if wscale.shape != (d, n) or sumw.shape != (d, n):
        raise ActivationBridgeError(
            f"wscale/sumw must be [D, N]=({d}, {n}); got {wscale.shape} and "
            f"{sumw.shape}")
    s_partial = np.abs(partial_u8 * wscale[None, :, :]).sum(axis=1)
    s_corr = np.abs(zp_u8)[:, None] * np.abs(sumw * wscale).sum(axis=0)[None, :]
    g = _gamma(2 * d + 2)
    ulp = np.abs(np.spacing(reference.astype(np.float32)).astype(np.float64))
    return safety * (g * np.abs(ascale)[:, None] * (s_partial + s_corr) + ulp)


def bound_report(got: np.ndarray, reference: np.ndarray,
                 bound: np.ndarray) -> dict[str, float]:
    """``|error| / B`` distribution. ``max`` must be <= 1."""
    err = np.abs(np.asarray(got, dtype=np.float64)
                 - np.asarray(reference, dtype=np.float64))
    ratio = err / np.maximum(np.asarray(bound, dtype=np.float64), 1e-300)
    return {
        "p50": float(np.percentile(ratio, 50)),
        "p90": float(np.percentile(ratio, 90)),
        "p99": float(np.percentile(ratio, 99)),
        "max": float(ratio.max()),
        "within_bound": bool(ratio.max() <= 1.0),
    }
