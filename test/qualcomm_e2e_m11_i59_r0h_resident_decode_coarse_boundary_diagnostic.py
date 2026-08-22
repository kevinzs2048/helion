"""I59 R0H resident-decode coarse-boundary diagnostic contract."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import re
from typing import Final


WORK_ORDER: Final = (
    "M11-R0H-OFFBOARD-RESIDENT-DECODE-COARSE-BOUNDARY-DIAGNOSTIC-PACKAGE"
)
PURPOSE: Final = "M11-R0H-RESIDENT-DECODE-COARSE-BOUNDARY-DIAGNOSTIC"
OUTPUT_PATH: Final = (
    "/home/kevin/m11_r0h_resident_decode_coarse_boundary_redacted_result.json"
)
SCHEMA: Final = (
    "helion.qualcomm.e2e_m11.i59_r0h_resident_decode_coarse_boundary_"
    "diagnostic.v3"
)
LAYER_COUNT: Final = 12
TAPS: Final = ("A", "B", "C")
BOUNDARIES: Final = (
    ("A", "ln1_out"),
    ("B", "residual1"),
    ("C", "next_hidden"),
)
SHAPE: Final = (1, 768)
DTYPE: Final = "fp32"
BYTE_ORDER: Final = "little"
LAYOUT: Final = "C"
MANIFEST_COUNT: Final = LAYER_COUNT * len(TAPS)
SHA256_RE: Final = re.compile(r"[0-9a-f]{64}\Z")
REFUSAL: Final = "OFFBOARD_I59_R0H_COARSE_BOUNDARY_DIAGNOSTIC_REFUSED"
RELEASE_BLOCKED: Final = True
RELEASE_POLICY: Final = (
    ("diagnostic_only", True),
    ("release_authority", False),
    ("release_blocked", True),
)
TAXONOMIES: Final = (
    ("A", "FIRST_MISMATCH_LN1_OR_LAYER_INPUT_PARTITION"),
    ("B", "FIRST_MISMATCH_ATTENTION_OR_RESIDUAL1_PARTITION"),
    ("C", "FIRST_MISMATCH_LN2_MLP_OR_RESIDUAL2_PARTITION"),
)
TAXONOMY_TERMINAL: Final = (
    "FIRST_MISMATCH_FINAL_LN_OR_TERMINAL_PARTITION"
)
PRE_LN_CAPTURE_POINT: Final = "layer0_mode528_preinvoke_resident_inputs"
PRE_LN_EVIDENCE_LEVEL: Final = "MEASURED"
NATIVE_ORDER_CAPTURE_POINT: Final = "layer0_mode528_postinvoke_tap_a_ln1_out"
F_B7_ATOL: Final = 2.9999999242136255e-05
F_B7_RTOL: Final = 9.999999747378752e-06
CLASS_NATIVE_ORDER_EXACT: Final = "BOARD_TAP_A_STRICT_NATIVE_ORDER_EXACT"
CLASS_NATIVE_ORDER_WITHIN: Final = (
    "BOARD_TAP_A_STRICT_NATIVE_ORDER_WITHIN_F_B7"
)
CLASS_NATIVE_ORDER_OUTSIDE: Final = (
    "BOARD_TAP_A_STRICT_NATIVE_ORDER_OUTSIDE_F_B7"
)
PRE_LN_TAXONOMIES: Final = (
    ("ingress", "FIRST_MISMATCH_PRE_LN_RESIDENT_INGRESS"),
    ("gamma", "FIRST_MISMATCH_PRE_LN_RESIDENT_LN1_GAMMA"),
    ("beta", "FIRST_MISMATCH_PRE_LN_RESIDENT_LN1_BETA"),
)
TAXONOMY_EXACT: Final = (
    "PRE_LN_RESIDENT_INPUTS_EXACT_ALL_36_EXACT_TERMINAL_ANCHOR_EXACT"
)
CHECKPOINT_KEYS: Final = (
    "layer",
    "tap",
    "boundary",
    "shape",
    "dtype",
    "byte_order",
    "layout",
    "oracle_a_sha256",
    "oracle_b_sha256",
    "oracle_exact",
    "measured_sha256",
    "measured_exact",
)
TERMINAL_KEYS: Final = (
    "shape",
    "dtype",
    "byte_order",
    "layout",
    "oracle_a_sha256",
    "oracle_b_sha256",
    "oracle_exact",
    "measured_sha256",
    "measured_exact",
)
PRE_LN_KEYS: Final = (
    "capture_point",
    "evidence_level",
    "same_session",
    "ingress",
    "gamma",
    "beta",
    "all_exact",
)
PRE_LN_COMPARISON_KEYS: Final = (
    "oracle_a_sha256",
    "oracle_b_sha256",
    "oracle_exact",
    "measured_sha256",
    "measured_exact",
)
NATIVE_ORDER_KEYS: Final = (
    "capture_point",
    "evidence_level",
    "same_session",
    "pre_ln_digests",
    "host_to_strict",
    "strict_to_measured",
    "classification",
)
NATIVE_ORDER_PRE_LN_KEYS: Final = (
    "ingress_sha256",
    "gamma_sha256",
    "beta_sha256",
)
NATIVE_ORDER_HOST_TO_STRICT_KEYS: Final = (
    "reference_sha256",
    "observed_sha256",
    "max_abs",
    "max_rel",
    "bitwise_diff_count",
    "reference_zero_observed_nonzero_count",
    "atol",
    "rtol",
    "within_tolerance",
)
NATIVE_ORDER_STRICT_TO_MEASURED_KEYS: Final = (
    "reference_sha256",
    "observed_sha256",
    "exact",
    "max_abs",
    "max_rel",
    "bitwise_diff_count",
    "reference_zero_observed_nonzero_count",
    "atol",
    "rtol",
    "within_tolerance",
)
FIRST_MISMATCH_KEYS: Final = ("layer", "tap", "boundary")
CLAIM_KEYS: Final = (
    "root_cause_claimed",
    "release_claimed",
    "board_claimed",
)
ARTIFACT_KEYS: Final = (
    "schema",
    "purpose",
    "oracle_consensus",
    "pre_ln_resident",
    "native_order_tap_a",
    "checkpoints",
    "terminal_anchor",
    "taxonomy",
    "first_mismatch",
    "claims",
    "release_blocked",
)


class R0HCoarseBoundaryDiagnosticRefusedError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class CoarseBoundaryDigest:
    layer: int
    tap: str
    boundary: str
    shape: tuple[int, int]
    dtype: str
    byte_order: str
    layout: str
    sha256: str


@dataclass(frozen=True, slots=True)
class PreLNResidentDigests:
    ingress_sha256: str
    gamma_sha256: str
    beta_sha256: str


@dataclass(frozen=True, slots=True)
class NativeOrderHostToStrict:
    reference_sha256: str
    observed_sha256: str
    max_abs: float
    max_rel: float
    bitwise_diff_count: int
    reference_zero_observed_nonzero_count: int
    atol: float
    rtol: float
    within_tolerance: bool


@dataclass(frozen=True, slots=True)
class NativeOrderStrictToMeasured:
    reference_sha256: str
    observed_sha256: str
    exact: bool
    max_abs: float
    max_rel: float
    bitwise_diff_count: int
    reference_zero_observed_nonzero_count: int
    atol: float
    rtol: float
    within_tolerance: bool


@dataclass(frozen=True, slots=True)
class NativeOrderTapAAttribution:
    capture_point: str
    evidence_level: str
    same_session: bool
    ingress_sha256: str
    gamma_sha256: str
    beta_sha256: str
    host_to_strict: NativeOrderHostToStrict
    strict_to_measured: NativeOrderStrictToMeasured
    classification: str


def canonical_coordinates() -> tuple[tuple[int, str], ...]:
    return tuple((layer, tap) for layer in range(LAYER_COUNT) for tap in TAPS)


def _boundary_for(tap: str) -> str | None:
    return next((boundary for key, boundary in BOUNDARIES if key == tap), None)


def _taxonomy_for(tap: str) -> str | None:
    return next((taxonomy for key, taxonomy in TAXONOMIES if key == tap), None)


def validate_boundary_digest(
    value: object,
    *,
    expected_layer: int,
    expected_tap: str,
) -> bool:
    return (
        type(value) is CoarseBoundaryDigest
        and type(expected_layer) is int
        and type(expected_tap) is str
        and type(value.layer) is int
        and value.layer == expected_layer
        and 0 <= value.layer < LAYER_COUNT
        and type(value.tap) is str
        and value.tap == expected_tap
        and type(value.boundary) is str
        and value.boundary == _boundary_for(expected_tap)
        and type(value.shape) is tuple
        and len(value.shape) == 2
        and all(type(dimension) is int for dimension in value.shape)
        and value.shape == SHAPE
        and type(value.dtype) is str
        and value.dtype == DTYPE
        and type(value.byte_order) is str
        and value.byte_order == BYTE_ORDER
        and type(value.layout) is str
        and value.layout == LAYOUT
        and type(value.sha256) is str
        and SHA256_RE.fullmatch(value.sha256) is not None
    )


def validate_manifest(value: object) -> bool:
    return (
        type(value) is tuple
        and len(value) == MANIFEST_COUNT
        and all(
            validate_boundary_digest(
                item,
                expected_layer=layer,
                expected_tap=tap,
            )
            for item, (layer, tap) in zip(value, canonical_coordinates())
        )
    )


def _valid_sha256(value: object) -> bool:
    return type(value) is str and SHA256_RE.fullmatch(value) is not None


def validate_native_order_host_to_strict(value: object) -> bool:
    if not (
        type(value) is NativeOrderHostToStrict
        and tuple(type(value).__dataclass_fields__)
        == NATIVE_ORDER_HOST_TO_STRICT_KEYS
        and _valid_sha256(value.reference_sha256)
        and _valid_sha256(value.observed_sha256)
        and type(value.max_abs) is float
        and math.isfinite(value.max_abs)
        and value.max_abs >= 0.0
        and type(value.max_rel) is float
        and math.isfinite(value.max_rel)
        and value.max_rel >= 0.0
        and type(value.bitwise_diff_count) is int
        and 0 <= value.bitwise_diff_count <= SHAPE[1]
        and type(value.reference_zero_observed_nonzero_count) is int
        and 0 <= value.reference_zero_observed_nonzero_count <= SHAPE[1]
        and type(value.atol) is float
        and value.atol == F_B7_ATOL
        and type(value.rtol) is float
        and value.rtol == F_B7_RTOL
        and type(value.within_tolerance) is bool
    ):
        return False
    exact = value.reference_sha256 == value.observed_sha256
    return (
        exact
        and value.max_abs == 0.0
        and value.max_rel == 0.0
        and value.bitwise_diff_count == 0
        and value.reference_zero_observed_nonzero_count == 0
        and value.within_tolerance is True
    ) or (not exact and value.bitwise_diff_count > 0)


def validate_native_order_strict_to_measured(value: object) -> bool:
    if not (
        type(value) is NativeOrderStrictToMeasured
        and tuple(type(value).__dataclass_fields__)
        == NATIVE_ORDER_STRICT_TO_MEASURED_KEYS
        and _valid_sha256(value.reference_sha256)
        and _valid_sha256(value.observed_sha256)
        and type(value.exact) is bool
        and type(value.max_abs) is float
        and math.isfinite(value.max_abs)
        and value.max_abs >= 0.0
        and type(value.max_rel) is float
        and math.isfinite(value.max_rel)
        and value.max_rel >= 0.0
        and type(value.bitwise_diff_count) is int
        and 0 <= value.bitwise_diff_count <= SHAPE[1]
        and type(value.reference_zero_observed_nonzero_count) is int
        and 0 <= value.reference_zero_observed_nonzero_count <= SHAPE[1]
        and type(value.atol) is float
        and value.atol == F_B7_ATOL
        and type(value.rtol) is float
        and value.rtol == F_B7_RTOL
        and type(value.within_tolerance) is bool
        and value.exact
        is (value.reference_sha256 == value.observed_sha256)
    ):
        return False
    return (
        value.exact
        and value.max_abs == 0.0
        and value.max_rel == 0.0
        and value.bitwise_diff_count == 0
        and value.reference_zero_observed_nonzero_count == 0
        and value.within_tolerance is True
    ) or (not value.exact and value.bitwise_diff_count > 0)


def validate_native_order_tap_a_attribution(value: object) -> bool:
    if (
        type(value) is not NativeOrderTapAAttribution
        or tuple(type(value).__dataclass_fields__) != (
            "capture_point",
            "evidence_level",
            "same_session",
            "ingress_sha256",
            "gamma_sha256",
            "beta_sha256",
            "host_to_strict",
            "strict_to_measured",
            "classification",
        )
        or value.capture_point != NATIVE_ORDER_CAPTURE_POINT
        or value.evidence_level != PRE_LN_EVIDENCE_LEVEL
        or value.same_session is not True
        or not _valid_sha256(value.ingress_sha256)
        or not _valid_sha256(value.gamma_sha256)
        or not _valid_sha256(value.beta_sha256)
        or validate_native_order_host_to_strict(value.host_to_strict) is not True
        or validate_native_order_strict_to_measured(value.strict_to_measured)
        is not True
        or value.host_to_strict.observed_sha256
        != value.strict_to_measured.reference_sha256
    ):
        return False
    expected_classification = (
        CLASS_NATIVE_ORDER_EXACT
        if value.strict_to_measured.exact
        and value.host_to_strict.within_tolerance
        else CLASS_NATIVE_ORDER_WITHIN
        if value.strict_to_measured.within_tolerance
        and value.host_to_strict.within_tolerance
        else CLASS_NATIVE_ORDER_OUTSIDE
    )
    return value.classification == expected_classification


def validate_pre_ln_resident_digests(value: object) -> bool:
    return (
        type(value) is PreLNResidentDigests
        and _valid_sha256(value.ingress_sha256)
        and _valid_sha256(value.gamma_sha256)
        and _valid_sha256(value.beta_sha256)
    )


def _pre_ln_field(
    value: PreLNResidentDigests,
    field: str,
) -> str:
    digest = getattr(value, f"{field}_sha256", None)
    if not _valid_sha256(digest):
        raise RuntimeError
    assert type(digest) is str
    return digest


def _pre_ln_taxonomy(field: str) -> str | None:
    return next(
        (taxonomy for key, taxonomy in PRE_LN_TAXONOMIES if key == field),
        None,
    )


def _plain(value: object) -> bool:
    if value is None or type(value) in (bool, int, str):
        return True
    if type(value) is float:
        return math.isfinite(value)
    if type(value) is list:
        return all(_plain(item) for item in value)
    if type(value) is dict:
        return all(
            type(key) is str and _plain(item) for key, item in value.items()
        )
    return False


def classify_r0h_coarse_boundary_diagnostic(
    *,
    oracle_pre_ln_a: object,
    oracle_pre_ln_b: object,
    measured_pre_ln: object,
    oracle_a: object,
    oracle_b: object,
    measured: object,
    oracle_terminal_a_sha256: object,
    oracle_terminal_b_sha256: object,
    measured_terminal_sha256: object,
) -> tuple[str, dict[str, object] | None]:
    if (
        not validate_pre_ln_resident_digests(oracle_pre_ln_a)
        or not validate_pre_ln_resident_digests(oracle_pre_ln_b)
        or not validate_pre_ln_resident_digests(measured_pre_ln)
        or not validate_manifest(oracle_a)
        or not validate_manifest(oracle_b)
        or not validate_manifest(measured)
        or not _valid_sha256(oracle_terminal_a_sha256)
        or not _valid_sha256(oracle_terminal_b_sha256)
        or not _valid_sha256(measured_terminal_sha256)
    ):
        raise R0HCoarseBoundaryDiagnosticRefusedError(REFUSAL) from None
    assert type(oracle_a) is tuple
    assert type(oracle_b) is tuple
    assert type(measured) is tuple
    assert type(oracle_pre_ln_a) is PreLNResidentDigests
    assert type(oracle_pre_ln_b) is PreLNResidentDigests
    assert type(measured_pre_ln) is PreLNResidentDigests
    assert type(oracle_terminal_a_sha256) is str
    assert type(oracle_terminal_b_sha256) is str
    assert type(measured_terminal_sha256) is str
    if (
        oracle_pre_ln_a != oracle_pre_ln_b
        or oracle_a != oracle_b
        or oracle_terminal_a_sha256 != oracle_terminal_b_sha256
    ):
        raise R0HCoarseBoundaryDiagnosticRefusedError(REFUSAL) from None
    for field in ("ingress", "gamma", "beta"):
        if _pre_ln_field(oracle_pre_ln_a, field) != _pre_ln_field(
            measured_pre_ln,
            field,
        ):
            taxonomy = _pre_ln_taxonomy(field)
            if taxonomy is None:
                raise R0HCoarseBoundaryDiagnosticRefusedError(REFUSAL) from None
            return taxonomy, {
                "layer": 0,
                "tap": "PRE_LN",
                "boundary": f"resident_{field}",
            }
    for oracle, observed in zip(oracle_a, measured):
        if oracle.sha256 != observed.sha256:
            taxonomy = _taxonomy_for(oracle.tap)
            if taxonomy is None:
                raise R0HCoarseBoundaryDiagnosticRefusedError(REFUSAL) from None
            return taxonomy, {
                "layer": oracle.layer,
                "tap": oracle.tap,
                "boundary": oracle.boundary,
            }
    if oracle_terminal_a_sha256 != measured_terminal_sha256:
        return TAXONOMY_TERMINAL, {
            "layer": None,
            "tap": "terminal",
            "boundary": "terminal_anchor",
        }
    return TAXONOMY_EXACT, None


def _checkpoint(
    oracle_a: CoarseBoundaryDigest,
    oracle_b: CoarseBoundaryDigest,
    measured: CoarseBoundaryDigest,
    *,
    oracle_consensus: bool,
) -> dict[str, object]:
    value = {
        "layer": oracle_a.layer,
        "tap": oracle_a.tap,
        "boundary": oracle_a.boundary,
        "shape": list(SHAPE),
        "dtype": DTYPE,
        "byte_order": BYTE_ORDER,
        "layout": LAYOUT,
        "oracle_a_sha256": oracle_a.sha256,
        "oracle_b_sha256": oracle_b.sha256,
        "oracle_exact": oracle_a.sha256 == oracle_b.sha256,
        "measured_sha256": measured.sha256,
        "measured_exact": (
            oracle_a.sha256 == measured.sha256 if oracle_consensus else None
        ),
    }
    if tuple(value) != CHECKPOINT_KEYS or not _plain(value):
        raise RuntimeError
    return value


def _terminal_anchor(
    oracle_a_sha256: str,
    oracle_b_sha256: str,
    measured_sha256: str,
    *,
    oracle_consensus: bool,
) -> dict[str, object]:
    value = {
        "shape": list(SHAPE),
        "dtype": DTYPE,
        "byte_order": BYTE_ORDER,
        "layout": LAYOUT,
        "oracle_a_sha256": oracle_a_sha256,
        "oracle_b_sha256": oracle_b_sha256,
        "oracle_exact": oracle_a_sha256 == oracle_b_sha256,
        "measured_sha256": measured_sha256,
        "measured_exact": (
            oracle_a_sha256 == measured_sha256 if oracle_consensus else None
        ),
    }
    if tuple(value) != TERMINAL_KEYS or not _plain(value):
        raise RuntimeError
    return value


def _pre_ln_comparison(
    oracle_a_sha256: str,
    oracle_b_sha256: str,
    measured_sha256: str,
) -> dict[str, object]:
    value = {
        "oracle_a_sha256": oracle_a_sha256,
        "oracle_b_sha256": oracle_b_sha256,
        "oracle_exact": oracle_a_sha256 == oracle_b_sha256,
        "measured_sha256": measured_sha256,
        "measured_exact": oracle_a_sha256 == measured_sha256,
    }
    if tuple(value) != PRE_LN_COMPARISON_KEYS or not _plain(value):
        raise RuntimeError
    return value


def _pre_ln_resident_anchor(
    oracle_a: PreLNResidentDigests,
    oracle_b: PreLNResidentDigests,
    measured: PreLNResidentDigests,
    *,
    evidence_level: str,
    same_session: bool,
) -> dict[str, object]:
    comparisons = {
        field: _pre_ln_comparison(
            _pre_ln_field(oracle_a, field),
            _pre_ln_field(oracle_b, field),
            _pre_ln_field(measured, field),
        )
        for field in ("ingress", "gamma", "beta")
    }
    value = {
        "capture_point": PRE_LN_CAPTURE_POINT,
        "evidence_level": evidence_level,
        "same_session": same_session,
        "ingress": comparisons["ingress"],
        "gamma": comparisons["gamma"],
        "beta": comparisons["beta"],
        "all_exact": all(
            comparison["measured_exact"] is True
            for comparison in comparisons.values()
        ),
    }
    if tuple(value) != PRE_LN_KEYS or not _plain(value):
        raise RuntimeError
    return value


def _native_order_tap_a_anchor(
    value: NativeOrderTapAAttribution,
) -> dict[str, object]:
    if validate_native_order_tap_a_attribution(value) is not True:
        raise RuntimeError
    host_to_strict = {
        "reference_sha256": value.host_to_strict.reference_sha256,
        "observed_sha256": value.host_to_strict.observed_sha256,
        "max_abs": value.host_to_strict.max_abs,
        "max_rel": value.host_to_strict.max_rel,
        "bitwise_diff_count": value.host_to_strict.bitwise_diff_count,
        "reference_zero_observed_nonzero_count": (
            value.host_to_strict.reference_zero_observed_nonzero_count
        ),
        "atol": value.host_to_strict.atol,
        "rtol": value.host_to_strict.rtol,
        "within_tolerance": value.host_to_strict.within_tolerance,
    }
    strict_to_measured = {
        "reference_sha256": value.strict_to_measured.reference_sha256,
        "observed_sha256": value.strict_to_measured.observed_sha256,
        "exact": value.strict_to_measured.exact,
        "max_abs": value.strict_to_measured.max_abs,
        "max_rel": value.strict_to_measured.max_rel,
        "bitwise_diff_count": value.strict_to_measured.bitwise_diff_count,
        "reference_zero_observed_nonzero_count": (
            value.strict_to_measured.reference_zero_observed_nonzero_count
        ),
        "atol": value.strict_to_measured.atol,
        "rtol": value.strict_to_measured.rtol,
        "within_tolerance": value.strict_to_measured.within_tolerance,
    }
    anchor = {
        "capture_point": value.capture_point,
        "evidence_level": value.evidence_level,
        "same_session": value.same_session,
        "pre_ln_digests": {
            "ingress_sha256": value.ingress_sha256,
            "gamma_sha256": value.gamma_sha256,
            "beta_sha256": value.beta_sha256,
        },
        "host_to_strict": host_to_strict,
        "strict_to_measured": strict_to_measured,
        "classification": value.classification,
    }
    if (
        tuple(anchor) != NATIVE_ORDER_KEYS
        or tuple(anchor["pre_ln_digests"]) != NATIVE_ORDER_PRE_LN_KEYS
        or tuple(host_to_strict) != NATIVE_ORDER_HOST_TO_STRICT_KEYS
        or tuple(strict_to_measured)
        != NATIVE_ORDER_STRICT_TO_MEASURED_KEYS
        or not _plain(anchor)
    ):
        raise RuntimeError
    return anchor


def _native_order_tap_a_context_matches(
    value: object,
    *,
    measured_pre_ln: PreLNResidentDigests,
    oracle_a_tap_a: CoarseBoundaryDigest,
    oracle_b_tap_a: CoarseBoundaryDigest,
    measured_tap_a: CoarseBoundaryDigest,
) -> bool:
    return (
        validate_native_order_tap_a_attribution(value) is True
        and type(value) is NativeOrderTapAAttribution
        and value.ingress_sha256 == measured_pre_ln.ingress_sha256
        and value.gamma_sha256 == measured_pre_ln.gamma_sha256
        and value.beta_sha256 == measured_pre_ln.beta_sha256
        and value.host_to_strict.reference_sha256 == oracle_a_tap_a.sha256
        and value.host_to_strict.reference_sha256 == oracle_b_tap_a.sha256
        and value.strict_to_measured.observed_sha256
        == measured_tap_a.sha256
    )


def compose_r0h_coarse_boundary_diagnostic(
    *,
    oracle_pre_ln_a: object,
    oracle_pre_ln_b: object,
    measured_pre_ln: object,
    pre_ln_evidence_level: object,
    pre_ln_same_session: object,
    native_order_tap_a: object,
    oracle_a: object,
    oracle_b: object,
    measured: object,
    oracle_terminal_a_sha256: object,
    oracle_terminal_b_sha256: object,
    measured_terminal_sha256: object,
) -> dict[str, object]:
    """Compose a redacted diagnostic from two exact oracles and one measurement."""
    try:
        if (
            pre_ln_evidence_level != PRE_LN_EVIDENCE_LEVEL
            or type(pre_ln_evidence_level) is not str
            or pre_ln_same_session is not True
        ):
            raise RuntimeError
        taxonomy, first_mismatch = classify_r0h_coarse_boundary_diagnostic(
            oracle_pre_ln_a=oracle_pre_ln_a,
            oracle_pre_ln_b=oracle_pre_ln_b,
            measured_pre_ln=measured_pre_ln,
            oracle_a=oracle_a,
            oracle_b=oracle_b,
            measured=measured,
            oracle_terminal_a_sha256=oracle_terminal_a_sha256,
            oracle_terminal_b_sha256=oracle_terminal_b_sha256,
            measured_terminal_sha256=measured_terminal_sha256,
        )
        assert type(oracle_a) is tuple
        assert type(oracle_b) is tuple
        assert type(measured) is tuple
        assert type(oracle_pre_ln_a) is PreLNResidentDigests
        assert type(oracle_pre_ln_b) is PreLNResidentDigests
        assert type(measured_pre_ln) is PreLNResidentDigests
        assert type(pre_ln_evidence_level) is str
        assert type(pre_ln_same_session) is bool
        assert type(oracle_terminal_a_sha256) is str
        assert type(oracle_terminal_b_sha256) is str
        assert type(measured_terminal_sha256) is str
        if not _native_order_tap_a_context_matches(
            native_order_tap_a,
            measured_pre_ln=measured_pre_ln,
            oracle_a_tap_a=oracle_a[0],
            oracle_b_tap_a=oracle_b[0],
            measured_tap_a=measured[0],
        ):
            raise RuntimeError
        assert type(native_order_tap_a) is NativeOrderTapAAttribution
        checkpoints = [
            _checkpoint(
                first,
                second,
                observed,
                oracle_consensus=True,
            )
            for first, second, observed in zip(oracle_a, oracle_b, measured)
        ]
        terminal = _terminal_anchor(
            oracle_terminal_a_sha256,
            oracle_terminal_b_sha256,
            measured_terminal_sha256,
            oracle_consensus=True,
        )
        artifact = {
            "schema": SCHEMA,
            "purpose": PURPOSE,
            "oracle_consensus": True,
            "pre_ln_resident": _pre_ln_resident_anchor(
                oracle_pre_ln_a,
                oracle_pre_ln_b,
                measured_pre_ln,
                evidence_level=pre_ln_evidence_level,
                same_session=pre_ln_same_session,
            ),
            "native_order_tap_a": _native_order_tap_a_anchor(
                native_order_tap_a
            ),
            "checkpoints": checkpoints,
            "terminal_anchor": terminal,
            "taxonomy": taxonomy,
            "first_mismatch": first_mismatch,
            "claims": {
                "root_cause_claimed": False,
                "release_claimed": False,
                "board_claimed": False,
            },
            "release_blocked": RELEASE_BLOCKED,
        }
        if tuple(artifact) != ARTIFACT_KEYS or not _plain(artifact):
            raise RuntimeError
        return artifact
    except BaseException:
        raise R0HCoarseBoundaryDiagnosticRefusedError(REFUSAL) from None


def _records_from_checkpoint(
    value: object,
) -> tuple[CoarseBoundaryDigest, CoarseBoundaryDigest, CoarseBoundaryDigest]:
    if type(value) is not dict or tuple(value) != CHECKPOINT_KEYS:
        raise RuntimeError
    shape = value["shape"]
    if type(shape) is not list or shape != list(SHAPE):
        raise RuntimeError
    if (
        not _valid_sha256(value["oracle_a_sha256"])
        or not _valid_sha256(value["oracle_b_sha256"])
        or not _valid_sha256(value["measured_sha256"])
        or value["oracle_exact"] is not True
        or value["oracle_a_sha256"] != value["oracle_b_sha256"]
        or type(value["measured_exact"]) is not bool
        or value["measured_exact"]
        is not (value["oracle_a_sha256"] == value["measured_sha256"])
    ):
        raise RuntimeError
    common = {
        "layer": value["layer"],
        "tap": value["tap"],
        "boundary": value["boundary"],
        "shape": (shape[0], shape[1]),
        "dtype": value["dtype"],
        "byte_order": value["byte_order"],
        "layout": value["layout"],
    }
    return tuple(
        CoarseBoundaryDigest(**common, sha256=value[key])
        for key in ("oracle_a_sha256", "oracle_b_sha256", "measured_sha256")
    )  # type: ignore[return-value]


def _records_from_pre_ln_resident(
    value: object,
) -> tuple[
    PreLNResidentDigests,
    PreLNResidentDigests,
    PreLNResidentDigests,
]:
    if (
        type(value) is not dict
        or tuple(value) != PRE_LN_KEYS
        or value["capture_point"] != PRE_LN_CAPTURE_POINT
        or type(value["capture_point"]) is not str
        or value["evidence_level"] != PRE_LN_EVIDENCE_LEVEL
        or type(value["evidence_level"]) is not str
        or value["same_session"] is not True
        or type(value["all_exact"]) is not bool
    ):
        raise RuntimeError
    rows: dict[str, tuple[str, str, str]] = {}
    for field in ("ingress", "gamma", "beta"):
        comparison = value[field]
        if (
            type(comparison) is not dict
            or tuple(comparison) != PRE_LN_COMPARISON_KEYS
            or not _valid_sha256(comparison["oracle_a_sha256"])
            or not _valid_sha256(comparison["oracle_b_sha256"])
            or not _valid_sha256(comparison["measured_sha256"])
            or comparison["oracle_exact"] is not True
            or comparison["oracle_a_sha256"]
            != comparison["oracle_b_sha256"]
            or type(comparison["measured_exact"]) is not bool
            or comparison["measured_exact"]
            is not (
                comparison["oracle_a_sha256"]
                == comparison["measured_sha256"]
            )
        ):
            raise RuntimeError
        rows[field] = (
            comparison["oracle_a_sha256"],
            comparison["oracle_b_sha256"],
            comparison["measured_sha256"],
        )
    expected_all_exact = all(
        value[field]["measured_exact"] is True
        for field in ("ingress", "gamma", "beta")
    )
    if value["all_exact"] is not expected_all_exact:
        raise RuntimeError
    return tuple(
        PreLNResidentDigests(
            ingress_sha256=rows["ingress"][index],
            gamma_sha256=rows["gamma"][index],
            beta_sha256=rows["beta"][index],
        )
        for index in range(3)
    )  # type: ignore[return-value]


def _record_from_native_order_tap_a(
    value: object,
    *,
    measured_pre_ln: PreLNResidentDigests,
    checkpoint_zero: tuple[
        CoarseBoundaryDigest,
        CoarseBoundaryDigest,
        CoarseBoundaryDigest,
    ],
) -> NativeOrderTapAAttribution:
    if type(value) is not dict or tuple(value) != NATIVE_ORDER_KEYS:
        raise RuntimeError
    pre_ln_digests = value["pre_ln_digests"]
    host = value["host_to_strict"]
    strict = value["strict_to_measured"]
    if (
        type(pre_ln_digests) is not dict
        or tuple(pre_ln_digests) != NATIVE_ORDER_PRE_LN_KEYS
        or type(host) is not dict
        or tuple(host) != NATIVE_ORDER_HOST_TO_STRICT_KEYS
        or type(strict) is not dict
        or tuple(strict) != NATIVE_ORDER_STRICT_TO_MEASURED_KEYS
    ):
        raise RuntimeError
    attribution = NativeOrderTapAAttribution(
        capture_point=value["capture_point"],  # type: ignore[arg-type]
        evidence_level=value["evidence_level"],  # type: ignore[arg-type]
        same_session=value["same_session"],  # type: ignore[arg-type]
        ingress_sha256=pre_ln_digests["ingress_sha256"],  # type: ignore[arg-type]
        gamma_sha256=pre_ln_digests["gamma_sha256"],  # type: ignore[arg-type]
        beta_sha256=pre_ln_digests["beta_sha256"],  # type: ignore[arg-type]
        host_to_strict=NativeOrderHostToStrict(
            reference_sha256=host["reference_sha256"],  # type: ignore[arg-type]
            observed_sha256=host["observed_sha256"],  # type: ignore[arg-type]
            max_abs=host["max_abs"],  # type: ignore[arg-type]
            max_rel=host["max_rel"],  # type: ignore[arg-type]
            bitwise_diff_count=host["bitwise_diff_count"],  # type: ignore[arg-type]
            reference_zero_observed_nonzero_count=host[
                "reference_zero_observed_nonzero_count"
            ],  # type: ignore[arg-type]
            atol=host["atol"],  # type: ignore[arg-type]
            rtol=host["rtol"],  # type: ignore[arg-type]
            within_tolerance=host["within_tolerance"],  # type: ignore[arg-type]
        ),
        strict_to_measured=NativeOrderStrictToMeasured(
            reference_sha256=strict["reference_sha256"],  # type: ignore[arg-type]
            observed_sha256=strict["observed_sha256"],  # type: ignore[arg-type]
            exact=strict["exact"],  # type: ignore[arg-type]
            max_abs=strict["max_abs"],  # type: ignore[arg-type]
            max_rel=strict["max_rel"],  # type: ignore[arg-type]
            bitwise_diff_count=strict["bitwise_diff_count"],  # type: ignore[arg-type]
            reference_zero_observed_nonzero_count=strict[
                "reference_zero_observed_nonzero_count"
            ],  # type: ignore[arg-type]
            atol=strict["atol"],  # type: ignore[arg-type]
            rtol=strict["rtol"],  # type: ignore[arg-type]
            within_tolerance=strict["within_tolerance"],  # type: ignore[arg-type]
        ),
        classification=value["classification"],  # type: ignore[arg-type]
    )
    if not _native_order_tap_a_context_matches(
        attribution,
        measured_pre_ln=measured_pre_ln,
        oracle_a_tap_a=checkpoint_zero[0],
        oracle_b_tap_a=checkpoint_zero[1],
        measured_tap_a=checkpoint_zero[2],
    ):
        raise RuntimeError
    return attribution


def validate_r0h_coarse_boundary_diagnostic(value: object) -> bool:
    try:
        if (
            type(value) is not dict
            or tuple(value) != ARTIFACT_KEYS
            or type(value["schema"]) is not str
            or value["schema"] != SCHEMA
            or type(value["purpose"]) is not str
            or value["purpose"] != PURPOSE
            or value["oracle_consensus"] is not True
            or value["release_blocked"] is not True
            or not _plain(value)
        ):
            return False
        claims = value["claims"]
        if (
            type(claims) is not dict
            or tuple(claims) != CLAIM_KEYS
            or any(claims[key] is not False for key in CLAIM_KEYS)
        ):
            return False
        pre_ln = value["pre_ln_resident"]
        pre_ln_records = _records_from_pre_ln_resident(pre_ln)
        first_mismatch = value["first_mismatch"]
        if first_mismatch is not None:
            if (
                type(first_mismatch) is not dict
                or tuple(first_mismatch) != FIRST_MISMATCH_KEYS
                or (
                    first_mismatch["layer"] is not None
                    and type(first_mismatch["layer"]) is not int
                )
                or type(first_mismatch["tap"]) is not str
                or type(first_mismatch["boundary"]) is not str
            ):
                return False
        checkpoints = value["checkpoints"]
        if type(checkpoints) is not list or len(checkpoints) != MANIFEST_COUNT:
            return False
        triples = tuple(_records_from_checkpoint(item) for item in checkpoints)
        oracle_a_records = tuple(triple[0] for triple in triples)
        oracle_b_records = tuple(triple[1] for triple in triples)
        measured_records = tuple(triple[2] for triple in triples)
        if not all(
            validate_manifest(records)
            for records in (oracle_a_records, oracle_b_records, measured_records)
        ):
            return False
        native_order_tap_a = _record_from_native_order_tap_a(
            value["native_order_tap_a"],
            measured_pre_ln=pre_ln_records[2],
            checkpoint_zero=triples[0],
        )
        terminal = value["terminal_anchor"]
        if (
            type(terminal) is not dict
            or tuple(terminal) != TERMINAL_KEYS
            or type(terminal["shape"]) is not list
            or len(terminal["shape"]) != 2
            or any(type(dimension) is not int for dimension in terminal["shape"])
            or terminal["shape"] != list(SHAPE)
            or type(terminal["dtype"]) is not str
            or terminal["dtype"] != DTYPE
            or type(terminal["byte_order"]) is not str
            or terminal["byte_order"] != BYTE_ORDER
            or type(terminal["layout"]) is not str
            or terminal["layout"] != LAYOUT
            or not _valid_sha256(terminal["oracle_a_sha256"])
            or not _valid_sha256(terminal["oracle_b_sha256"])
            or not _valid_sha256(terminal["measured_sha256"])
            or terminal["oracle_exact"] is not True
            or terminal["oracle_a_sha256"] != terminal["oracle_b_sha256"]
            or type(terminal["measured_exact"]) is not bool
            or terminal["measured_exact"]
            is not (
                terminal["oracle_a_sha256"] == terminal["measured_sha256"]
            )
        ):
            return False
        recomposed = compose_r0h_coarse_boundary_diagnostic(
            oracle_pre_ln_a=pre_ln_records[0],
            oracle_pre_ln_b=pre_ln_records[1],
            measured_pre_ln=pre_ln_records[2],
            pre_ln_evidence_level=pre_ln["evidence_level"],
            pre_ln_same_session=pre_ln["same_session"],
            native_order_tap_a=native_order_tap_a,
            oracle_a=oracle_a_records,
            oracle_b=oracle_b_records,
            measured=measured_records,
            oracle_terminal_a_sha256=terminal["oracle_a_sha256"],
            oracle_terminal_b_sha256=terminal["oracle_b_sha256"],
            measured_terminal_sha256=terminal["measured_sha256"],
        )
        return recomposed == value
    except BaseException:
        return False


def canonical_r0h_coarse_boundary_diagnostic(value: object) -> bytes:
    try:
        if validate_r0h_coarse_boundary_diagnostic(value) is not True:
            raise RuntimeError
        return (
            json.dumps(
                value,
                sort_keys=False,
                separators=(",", ":"),
                ensure_ascii=True,
                allow_nan=False,
            ).encode("ascii")
            + b"\n"
        )
    except BaseException:
        raise R0HCoarseBoundaryDiagnosticRefusedError(REFUSAL) from None


def canonical_r0h_coarse_boundary_sha256(value: object) -> str:
    return hashlib.sha256(canonical_r0h_coarse_boundary_diagnostic(value)).hexdigest()
