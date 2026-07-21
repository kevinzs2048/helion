"""Numerics status: what a path's arithmetic has actually been shown to do.

A kernel can be correct in the sense of "computes the intended formula" and still
have an unvalidated ERROR MODEL -- the operations it uses may not be the ones its
tolerance entry was derived for. That is not a bug report, it is a gap in the
evidence, and it needs to be visible on the artifact rather than remembered.

The live example, found by the M5-D0 audit:

* ``tolerance.py`` derives the dequant envelope assuming the inter-block sum runs
  on **DSP scalar IEEE** (``u = 2^-24``), and says in as many words that this is
  an implementation choice to be re-evaluated "if it moves to qf32 (2^-13)";
* the committed HVX dequant epilogue in ``matmul_region_codegen.py`` does that
  sum with ``Q6_Vqf32_vadd_VsfVsf`` -- i.e. it is ALREADY in the state the note
  says requires re-derivation, and the re-derivation never happened.

So the HVX epilogue is marked ``QF32_EPILOGUE_UNVALIDATED``. It is not deleted or
disabled -- it works and it is fast -- but it may not be called production-ready,
and its correctness may not be argued from the old tolerance entry. The scalar
epilogue runs true IEEE scalar ops, which is exactly what that entry assumed, and
is marked ``SCALAR_IEEE_VALIDATED`` once bit-equality against a per-operation fp32
reference is demonstrated on the board.
"""

from __future__ import annotations

# Bit-equal to a per-operation IEEE fp32 reference, verified on-device. The
# arithmetic is the arithmetic the tolerance entry was derived for.
SCALAR_IEEE_VALIDATED = "scalar_ieee_validated"

# Computes the right formula with qf32 intermediates, whose error model has NOT
# been derived. Usable, measurable, not production-ready.
QF32_EPILOGUE_UNVALIDATED = "qf32_epilogue_unvalidated"

# The qf32 vector epilogue, measured against the scalar IEEE gold and found
# inside the V73_QF32_EPILOGUE envelope, WITH the subnormal / non-finite domain
# routed to scalar. Architecture-specific by construction: the envelope rests on
# v73's qf32 behaviour and does not transfer to another ISA.
QF32_EPILOGUE_VALIDATED_V73 = "qf32_epilogue_validated_v73"

# The FUSED matmuls: integer dot and qf32 epilogue in one pass, verified
# bit-identical to the staged chain (same arithmetic, same order -- fusing moves
# where the partial lives, not what it means) and inside the same envelope
# against the scalar gold. Same v73 restriction and same subnormal domain.
Q8_FUSED_QF32_VALIDATED_V73 = "q8_fused_qf32_validated_v73"
Q4_FUSED_QF32_VALIDATED_V73 = "q4_fused_qf32_validated_v73"

# The Q4 fidelity mode's PENDING status. HISTORICAL. Mode 18 carried this while D2.1/D2.2/D4 were being produced, and
# the committed reports from those stages record it. It is kept so those files
# can still be parsed and judged, and it is deliberately still NOT
# production-ready -- no mode produces it any more, so nothing can be selected
# through it.
Q4_FUSED_SCALAR_IEEE_VTCM_V73_PENDING_MODEL = (
    "q4_fused_scalar_ieee_vtcm_validated_v73_pending_model")

# The status D4 earned. The arithmetic was already bit-equal to the frozen fp32
# order at the kernel level (D2.1); what was missing was evidence that the whole
# recursion agrees, and that is what D4 supplied: three fixed prompts, sixteen
# greedy tokens each, logits/hidden/KV bit-identical to the host bridge at every
# step, tokens identical to both CPU references, decisive-gap ratio 0.0000.
#
# The scope of that evidence is exactly those three prompts at sixteen tokens on
# GPT-2. It is not a claim about arbitrary prompts, models or lengths.
Q4_FUSED_SCALAR_IEEE_VTCM_V73 = "q4_fused_scalar_ieee_vtcm_validated_v73"

# Integer-only paths: no rounding exists, so there is nothing to validate.
INTEGER_EXACT = "integer_exact"

# Nothing has been established about this path's arithmetic.
UNKNOWN = "unknown"

ALL_STATUSES = (
    SCALAR_IEEE_VALIDATED,
    QF32_EPILOGUE_VALIDATED_V73,
    Q8_FUSED_QF32_VALIDATED_V73,
    Q4_FUSED_QF32_VALIDATED_V73,
    Q4_FUSED_SCALAR_IEEE_VTCM_V73_PENDING_MODEL,
    Q4_FUSED_SCALAR_IEEE_VTCM_V73,
    QF32_EPILOGUE_UNVALIDATED,
    INTEGER_EXACT,
    UNKNOWN,
)

# The ONLY statuses a production-ready check may accept. Kept as an explicit
# allow-list rather than a deny-list: a status added later is not production
# ready until someone says so.
PRODUCTION_READY_STATUSES = frozenset(
    {
        SCALAR_IEEE_VALIDATED,
        QF32_EPILOGUE_VALIDATED_V73,
        Q8_FUSED_QF32_VALIDATED_V73,
        Q4_FUSED_QF32_VALIDATED_V73,
        Q4_FUSED_SCALAR_IEEE_VTCM_V73,
        INTEGER_EXACT,
    }
)

STATUS_REASONS = {
    SCALAR_IEEE_VALIDATED: (
        "bit-equal to a per-operation IEEE fp32 reference on-device"
    ),
    QF32_EPILOGUE_UNVALIDATED: (
        "qf32 intermediates; the tolerance entry was derived for scalar IEEE "
        "(u=2^-24) and explicitly requires re-derivation for qf32 (u=2^-13)"
    ),
    QF32_EPILOGUE_VALIDATED_V73: (
        "inside the V73_QF32_EPILOGUE envelope on v73, with the subnormal "
        "and non-finite domain routed to the scalar path; NOT transferable "
        "to another architecture"
    ),
    Q8_FUSED_QF32_VALIDATED_V73: (
        "fused Q8 matmul: bit-identical to the staged chain and inside "
        "V73_QF32_EPILOGUE against the scalar gold, on v73"
    ),
    Q4_FUSED_QF32_VALIDATED_V73: (
        "fused Q4 matmul: bit-identical to the staged chain and inside "
        "V73_QF32_EPILOGUE against the scalar gold, on v73"
    ),
    Q4_FUSED_SCALAR_IEEE_VTCM_V73_PENDING_MODEL: (
        "fused Q4 with the scalar IEEE epilogue and the partial in a per-RPC "
        "VTCM lease: bit-equal to the frozen per-operation fp32 order on v73, "
        "but the end-to-end token evidence (D4) has not been produced and the "
        "error model has not been re-argued -- NOT production-ready"
    ),
    Q4_FUSED_SCALAR_IEEE_VTCM_V73: (
        "fused Q4 with the scalar IEEE epilogue and the partial in a per-RPC "
        "VTCM lease: bit-equal to the frozen per-operation fp32 order on v73, "
        "and (D4) bit-identical logits/hidden/KV plus token identity against "
        "both CPU references over three fixed prompts x 16 greedy tokens on "
        "GPT-2 -- which is the extent of the model-level evidence"
    ),
    INTEGER_EXACT: "integer arithmetic; no rounding to model",
    UNKNOWN: "no evidence recorded",
}


class NumericsNotValidated(RuntimeError):
    """Raised when a path is used where production readiness is required."""


def is_production_ready(status: str) -> bool:
    if status not in ALL_STATUSES:
        raise KeyError(f"unknown numerics status {status!r} (have {ALL_STATUSES})")
    return status in PRODUCTION_READY_STATUSES


def assert_production_ready(status: str, what: str = "path") -> None:
    """Fail loud, with the reason, rather than letting an unvalidated path pass."""
    if not is_production_ready(status):
        raise NumericsNotValidated(
            f"{what} carries numerics status {status!r} and is not "
            f"production-ready: {STATUS_REASONS[status]}"
        )
