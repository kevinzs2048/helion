"""``V73_QF32_EPILOGUE``: the error envelope for the vector float epilogue.

The scalar epilogue is judged by bit equality. The HVX one cannot be: v73 has no
IEEE fp32 vector multiply or add, so it computes through ``qf32`` intermediates
whose rounding is genuinely different. This module states the bound that
difference is allowed to have, **fixed in advance**, and never fitted afterwards.

Per element::

    u_q      = 2^-13                       # qf32 unit roundoff (specification)
    gamma(k) = k*u_q / (1 - k*u_q)         # standard accumulated-rounding factor
    D        = K / 256

    S[m,n] = SUM_d | float32(partial[m,d,n]) * wscale[d,n] |
    A[m]   = | ascale[m] |

    B[m,n] = 2 * gamma(2D + 2) * A[m] * S[m,n]
             + 2 * ulp32(scalar_reference[m,n])

    accept  iff  | hvx - scalar | <= B

Two things about the shape of this bound, both deliberate:

* it is built from ``S`` -- the sum of ABSOLUTE term magnitudes -- not from the
  final result. Under cancellation the result is near zero while the terms are
  not, and a relative criterion would read a perfectly ordinary rounding as a
  catastrophic failure. The measured qf32 add confirms this: on a cancelling
  corpus its relative error is 0.25 while its absolute error is one ULP of the
  operands;
* the ``2 * ulp32(scalar)`` term keeps the bound meaningful when ``S`` is tiny or
  zero, where a purely multiplicative bound would collapse to zero and demand bit
  equality from an arithmetic that cannot deliver it.

``2D + 2`` counts the roundings: one multiply and one add per K-block (2D), plus
the final activation-scale multiply, plus one for the qf32->IEEE narrowing. The
leading factor 2 is the safety factor; it is FIXED HERE and must not be raised
after looking at a measurement.

The specified ``u_q = 2^-13`` is conservative: M5-D2.0 measured the qf32 add at
~2^-19 and the multiply at ~2^-23 on the normal domain. The envelope should
therefore hold with margin, and the utilisation ratios report how much.
"""

from __future__ import annotations

import numpy as np

# Specification constant, NOT a measurement. M5-D2.0 measured better than this;
# the envelope stays stated at the conservative value.
U_Q = 2.0**-13

ENVELOPE_SAFETY_FACTOR = 2.0
ULP_TERM_FACTOR = 2.0


def gamma(k: int, u: float = U_Q) -> float:
    """Standard ``k*u/(1-k*u)`` accumulated-rounding factor.

    Diverges once ``k*u >= 1``; that is a real limit of the model rather than a
    number to clamp, so it raises instead of silently returning something large.
    """
    ku = k * u
    if ku >= 1.0:
        raise ValueError(
            f"gamma model breaks down: k={k}, u={u}, k*u={ku} >= 1 "
            f"(D is too large for this unit roundoff)"
        )
    return ku / (1.0 - ku)


def ulp32(x: np.ndarray) -> np.ndarray:
    """Spacing of fp32 at ``x``. At zero this is the smallest subnormal."""
    a = np.abs(np.asarray(x, dtype=np.float32).astype(np.float64))
    nxt = np.nextafter(a, np.float64(np.inf))
    return (nxt - a).astype(np.float64)


def term_magnitude_sum(partial: np.ndarray, wscale: np.ndarray) -> np.ndarray:
    """``S[m,n] = SUM_d |float32(partial) * wscale|``, computed in float64.

    The magnitudes are summed in float64 on purpose: S is part of the BOUND, and
    a bound that is itself computed in the arithmetic under test would move with
    the thing it is supposed to be judging.
    """
    p = partial.astype(np.float32).astype(np.float64)
    w = wscale.astype(np.float32).astype(np.float64)
    return np.abs(p * w[None, :, :]).sum(axis=1)


def envelope_bound(
    partial: np.ndarray,
    wscale: np.ndarray,
    ascale: np.ndarray,
    scalar_reference: np.ndarray,
) -> np.ndarray:
    """``B[m,n]``, the fixed per-element absolute bound."""
    d = partial.shape[1]
    g = gamma(2 * d + 2)
    s = term_magnitude_sum(partial, wscale)
    a = np.abs(ascale.astype(np.float32).astype(np.float64))[:, None]
    return (
        ENVELOPE_SAFETY_FACTOR * g * a * s
        + ULP_TERM_FACTOR * ulp32(scalar_reference)
    )


def envelope_verdict(
    hvx: np.ndarray,
    scalar: np.ndarray,
    partial: np.ndarray,
    wscale: np.ndarray,
    ascale: np.ndarray,
) -> dict[str, object]:
    """Judge one result set. ``max_ratio <= 1`` is the gate."""
    b = envelope_bound(partial, wscale, ascale, scalar)
    err = np.abs(hvx.astype(np.float64) - scalar.astype(np.float64))
    # B is strictly positive (the ulp term never vanishes), so the ratio is safe
    ratio = err / b
    new_nan = int((np.isnan(hvx) & ~np.isnan(scalar)).sum())
    new_inf = int((np.isinf(hvx) & ~np.isinf(scalar)).sum())
    worst = int(np.argmax(ratio))
    m, n = np.unravel_index(worst, ratio.shape)
    return {
        "max_ratio": float(ratio.max()),
        "p50": float(np.percentile(ratio, 50)),
        "p90": float(np.percentile(ratio, 90)),
        "p99": float(np.percentile(ratio, 99)),
        "max_abs_err": float(err.max()),
        "bound_at_worst": float(b[m, n]),
        "err_at_worst": float(err[m, n]),
        "worst_coord": [int(m), int(n)],
        "new_nan": new_nan,
        "new_inf": new_inf,
        "passes": bool(ratio.max() <= 1.0 and new_nan == 0 and new_inf == 0),
    }


# --- the subnormal / non-finite domain ---------------------------------------
# M5-D2.0: qf32 MULTIPLY is wrong by rel 2^-2 on subnormal operands (the add is
# fine at 2^-23). So the unsupported domain is defined by what reaches a qf32
# multiply, and the answer is to compute those lanes in the scalar order --
# never to widen B until the misbehaviour fits.
F32_TINY = float(np.finfo(np.float32).tiny)


def is_normal_positive_or_zero(x: np.ndarray) -> np.ndarray:
    """Scales the HVX path may consume: +0.0, or a finite normal positive."""
    a = np.asarray(x, dtype=np.float32)
    bits = a.view(np.uint32)
    positive = (bits & np.uint32(0x80000000)) == 0
    finite = np.isfinite(a)
    normal_or_zero = (a == 0) | (np.abs(a) >= np.float32(F32_TINY))
    return positive & finite & normal_or_zero


def predict_fallback_lanes(
    partial: np.ndarray,
    wscale: np.ndarray,
    ascale: np.ndarray,
    scalar_reference: np.ndarray,
) -> dict[str, np.ndarray]:
    """Which lanes the device must compute in scalar, and why.

    The host predicting this independently is what makes the device's counters
    checkable: a kernel that simply never fell back would otherwise report zero
    and look compliant.
    """
    m, d, n = partial.shape
    bad_w = ~is_normal_positive_or_zero(wscale)  # [d, n]
    bad_a = ~is_normal_positive_or_zero(ascale)  # [m]
    w_lane = np.broadcast_to(bad_w.any(axis=0)[None, :], (m, n))
    a_lane = np.broadcast_to(bad_a[:, None], (m, n))
    acc = scalar_reference.astype(np.float64)
    ref32 = scalar_reference.astype(np.float32)
    tiny_lane = (np.abs(acc) > 0) & (np.abs(acc) < F32_TINY)
    nonfinite = ~np.isfinite(ref32)
    return {
        "weight_scale": w_lane,
        "activation_scale": a_lane,
        "acc_or_product": tiny_lane,
        "nonfinite": nonfinite,
        "any": w_lane | a_lane | tiny_lane | nonfinite,
    }
