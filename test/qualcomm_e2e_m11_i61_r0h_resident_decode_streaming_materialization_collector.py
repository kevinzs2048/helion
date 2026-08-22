"""I61 R0H streaming materialization collector seam contract."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Final

import numpy as np

from test import (
    qualcomm_e2e_m11_i59_r0h_resident_decode_coarse_boundary_diagnostic as i59,
)
from test import (
    qualcomm_e2e_m11_i60_r0h_resident_decode_capture_transport_boundary as i60,
)


WORK_ORDER: Final = (
    "M11-R0H-OFFBOARD-RESIDENT-DECODE-STREAMING-MATERIALIZATION-"
    "COLLECTOR-SEAM"
)
PURPOSE: Final = (
    "M11-R0H-RESIDENT-DECODE-STREAMING-MATERIALIZATION-COLLECTOR"
)
REFUSAL: Final = (
    "OFFBOARD_I61_R0H_STREAMING_MATERIALIZATION_COLLECTOR_REFUSED"
)
STATE_OPEN: Final = "OPEN"
STATE_FINALIZED: Final = "FINALIZED"
STATE_POISONED: Final = "POISONED"
_HIDDEN: Final = 768
_LN_EPS: Final = np.float32(1.0e-5)
_F_B7_ATOL: Final = np.float32(3.0e-5)
_F_B7_RTOL: Final = np.float32(1.0e-5)
_CLASS_EXACT: Final = "EXACT"
_CLASS_WITHIN_F_B7: Final = "WITHIN_F_B7"
_CLASS_OUTSIDE_F_B7: Final = "OUTSIDE_F_B7"
_CLASS_NATIVE_ORDER_EXACT: Final = (
    "BOARD_TAP_A_STRICT_NATIVE_ORDER_EXACT"
)
_CLASS_NATIVE_ORDER_WITHIN: Final = (
    "BOARD_TAP_A_STRICT_NATIVE_ORDER_WITHIN_F_B7"
)
_CLASS_NATIVE_ORDER_OUTSIDE: Final = (
    "BOARD_TAP_A_STRICT_NATIVE_ORDER_OUTSIDE_F_B7"
)


class R0HStreamingMaterializationCollectorRefusedError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class _ScalarFB7Comparison:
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
    classification: str


@dataclass(frozen=True, slots=True)
class _NativeOrderTapAComparison:
    ingress_sha256: str
    gamma_sha256: str
    beta_sha256: str
    host_to_strict: _ScalarFB7Comparison
    strict_to_measured: _ScalarFB7Comparison
    classification: str


def _valid_sha256(value: object) -> bool:
    return (
        type(value) is str
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _validate_scalar_f_b7_comparison(value: object) -> bool:
    try:
        if (
            type(value) is not _ScalarFB7Comparison
            or tuple(type(value).__dataclass_fields__) != (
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
                "classification",
            )
        ):
            return False
        expected_classification = (
            _CLASS_EXACT
            if value.exact
            else _CLASS_WITHIN_F_B7
            if value.within_tolerance
            else _CLASS_OUTSIDE_F_B7
        )
        return (
            _valid_sha256(value.reference_sha256)
            and _valid_sha256(value.observed_sha256)
            and type(value.exact) is bool
            and type(value.max_abs) is float
            and bool(np.isfinite(value.max_abs))
            and value.max_abs >= 0.0
            and type(value.max_rel) is float
            and bool(np.isfinite(value.max_rel))
            and value.max_rel >= 0.0
            and type(value.bitwise_diff_count) is int
            and 0 <= value.bitwise_diff_count <= _HIDDEN
            and type(value.reference_zero_observed_nonzero_count) is int
            and 0 <= value.reference_zero_observed_nonzero_count <= _HIDDEN
            and type(value.atol) is float
            and value.atol == float(_F_B7_ATOL)
            and type(value.rtol) is float
            and value.rtol == float(_F_B7_RTOL)
            and type(value.within_tolerance) is bool
            and value.classification == expected_classification
            and (
                not value.exact
                or (
                    value.reference_sha256 == value.observed_sha256
                    and value.bitwise_diff_count == 0
                    and value.max_abs == 0.0
                    and value.max_rel == 0.0
                    and value.reference_zero_observed_nonzero_count == 0
                    and value.within_tolerance is True
                )
            )
            and (
                value.exact
                or (
                    value.reference_sha256 != value.observed_sha256
                    and value.bitwise_diff_count > 0
                )
            )
        )
    except BaseException:
        return False


def _validate_native_order_tap_a_comparison(value: object) -> bool:
    try:
        if (
            type(value) is not _NativeOrderTapAComparison
            or tuple(type(value).__dataclass_fields__) != (
                "ingress_sha256",
                "gamma_sha256",
                "beta_sha256",
                "host_to_strict",
                "strict_to_measured",
                "classification",
            )
            or _validate_scalar_f_b7_comparison(value.host_to_strict) is not True
            or _validate_scalar_f_b7_comparison(value.strict_to_measured)
            is not True
        ):
            return False
        expected_classification = (
            _CLASS_NATIVE_ORDER_EXACT
            if value.strict_to_measured.exact
            and value.host_to_strict.within_tolerance
            else _CLASS_NATIVE_ORDER_WITHIN
            if value.strict_to_measured.within_tolerance
            and value.host_to_strict.within_tolerance
            else _CLASS_NATIVE_ORDER_OUTSIDE
        )
        return (
            _valid_sha256(value.ingress_sha256)
            and _valid_sha256(value.gamma_sha256)
            and _valid_sha256(value.beta_sha256)
            and value.host_to_strict.observed_sha256
            == value.strict_to_measured.reference_sha256
            and value.classification == expected_classification
        )
    except BaseException:
        return False


def _guard_readonly_fp32(
    value: object,
    shape: tuple[int, ...],
) -> np.ndarray:
    if (
        type(value) is not np.ndarray
        or value.dtype.str != "<f4"
        or value.shape != shape
        or value.flags.c_contiguous is not True
        or value.flags.writeable is not False
        or value.base is not None
        or bool(
            np.logical_and.reduce(
                np.isfinite(value).reshape(-1), initial=True
            )
        )
        is not True
    ):
        raise R0HStreamingMaterializationCollectorRefusedError(
            REFUSAL
        ) from None
    return value


def _strict_scalar_layernorm_expected(
    ingress: object,
    gamma: object,
    beta: object,
) -> np.ndarray:
    """Mirror mode 528's scalar C/fp32 evaluation order for M=1,N=768."""

    output: np.ndarray | None = None
    try:
        x = _guard_readonly_fp32(ingress, (1, _HIDDEN))
        g = _guard_readonly_fp32(gamma, (_HIDDEN,))
        b = _guard_readonly_fp32(beta, (_HIDDEN,))
        row = x[0]
        inverse_n = np.float32(np.float32(1.0) / np.float32(_HIDDEN))
        total = np.float32(0.0)
        for value in row:
            total = np.float32(total + value)
        mean = np.float32(total * inverse_n)
        variance_total = np.float32(0.0)
        for value in row:
            centered = np.float32(value - mean)
            variance_total = np.float32(
                variance_total + np.float32(centered * centered)
            )
        variance = np.float32(variance_total * inverse_n)
        inverse = np.float32(
            np.float32(1.0)
            / np.sqrt(np.float32(variance + _LN_EPS))
        )
        output = np.empty((1, _HIDDEN), dtype=np.dtype("<f4"), order="C")
        for index, value in enumerate(row):
            centered = np.float32(value - mean)
            normalized = np.float32(centered * inverse)
            scaled = np.float32(normalized * g[index])
            output[0, index] = np.float32(scaled + b[index])
        if bool(
            np.logical_and.reduce(
                np.isfinite(output).reshape(-1), initial=True
            )
        ) is not True:
            raise RuntimeError
        output.flags.writeable = False
        return output
    except BaseException:
        if type(output) is np.ndarray:
            try:
                output.flags.writeable = True
                output.fill(np.float32(0.0))
            except BaseException:
                pass
        raise R0HStreamingMaterializationCollectorRefusedError(
            REFUSAL
        ) from None


def _sha256_fp32(value: np.ndarray) -> str:
    return hashlib.sha256(memoryview(value).cast("B")).hexdigest()


def _redacted_scalar_f_b7_comparison(
    reference: object,
    observed: object,
) -> _ScalarFB7Comparison:
    """Compare two fp32 rows without allocating an array-valued delta."""

    try:
        expected = _guard_readonly_fp32(reference, (1, _HIDDEN))
        actual = _guard_readonly_fp32(observed, (1, _HIDDEN))
        maximum_absolute = 0.0
        maximum_relative = 0.0
        bitwise_difference_count = 0
        reference_zero_observed_nonzero_count = 0
        within_tolerance = True
        tiny = float(np.finfo(np.float32).tiny)
        atol = float(_F_B7_ATOL)
        rtol = float(_F_B7_RTOL)
        for index in range(_HIDDEN):
            expected_value = expected[0, index]
            actual_value = actual[0, index]
            expected_float = float(expected_value)
            actual_float = float(actual_value)
            difference = abs(actual_float - expected_float)
            denominator = max(abs(expected_float), tiny)
            relative = difference / denominator
            maximum_absolute = max(maximum_absolute, difference)
            maximum_relative = max(maximum_relative, relative)
            if expected_value.tobytes() != actual_value.tobytes():
                bitwise_difference_count += 1
            if expected_value == np.float32(0.0) and actual_value != np.float32(0.0):
                reference_zero_observed_nonzero_count += 1
            if difference > atol + rtol * abs(expected_float):
                within_tolerance = False
        exact = bitwise_difference_count == 0
        classification = (
            _CLASS_EXACT
            if exact
            else _CLASS_WITHIN_F_B7
            if within_tolerance
            else _CLASS_OUTSIDE_F_B7
        )
        result = _ScalarFB7Comparison(
            reference_sha256=_sha256_fp32(expected),
            observed_sha256=_sha256_fp32(actual),
            exact=exact,
            max_abs=maximum_absolute,
            max_rel=maximum_relative,
            bitwise_diff_count=bitwise_difference_count,
            reference_zero_observed_nonzero_count=(
                reference_zero_observed_nonzero_count
            ),
            atol=atol,
            rtol=rtol,
            within_tolerance=within_tolerance,
            classification=classification,
        )
        if _validate_scalar_f_b7_comparison(result) is not True:
            raise RuntimeError
        return result
    except BaseException:
        raise R0HStreamingMaterializationCollectorRefusedError(
            REFUSAL
        ) from None


def _wipe_arrays_independent(*values: object) -> bool:
    success = True
    seen: set[int] = set()
    for value in values:
        if type(value) is not np.ndarray or id(value) in seen:
            continue
        seen.add(id(value))
        try:
            value.flags.writeable = True
            value.fill(np.float32(0.0))
        except BaseException:
            success = False
    return success


def _owned_host_layernorm_reference(
    ingress: object,
    gamma: object,
    beta: object,
) -> np.ndarray:
    """Build an owned checked-C fp32 oracle while wiping all scratch arrays."""

    owned: list[np.ndarray] = []
    output: np.ndarray | None = None
    transferred = False
    failure: BaseException | None = None
    try:
        x = _guard_readonly_fp32(ingress, (1, _HIDDEN))
        g = _guard_readonly_fp32(gamma, (_HIDDEN,))
        b = _guard_readonly_fp32(beta, (_HIDDEN,))
        xf = np.array(x, dtype="<f4", order="C", copy=True)
        owned.append(xf)
        gf = np.array(g, dtype="<f4", order="C", copy=True)
        owned.append(gf)
        bf = np.array(b, dtype="<f4", order="C", copy=True)
        owned.append(bf)
        inverse_n = np.float32(
            np.float32(1.0) / np.float32(_HIDDEN)
        )
        total = np.float32(0.0)
        for value in xf[0]:
            total = np.float32(total + value)
        mean = np.float32(total * inverse_n)
        variance_total = np.float32(0.0)
        for value in xf[0]:
            centered = np.float32(value - mean)
            variance_total = np.float32(
                variance_total + np.float32(centered * centered)
            )
        variance = np.float32(variance_total * inverse_n)
        inverse = np.float32(
            np.float32(1.0)
            / np.sqrt(np.float32(variance + _LN_EPS))
        )
        output = np.empty((1, _HIDDEN), dtype="<f4", order="C")
        owned.append(output)
        for index, value in enumerate(xf[0]):
            centered = np.float32(value - mean)
            normalized = np.float32(centered * inverse)
            scaled = np.float32(normalized * gf[index])
            output[0, index] = np.float32(scaled + bf[index])
        if (
            type(output) is not np.ndarray
            or output.dtype.str != "<f4"
            or output.shape != (1, _HIDDEN)
            or output.flags.c_contiguous is not True
            or output.base is not None
            or bool(
                np.logical_and.reduce(
                    np.isfinite(output).reshape(-1), initial=True
                )
            )
            is not True
        ):
            raise RuntimeError
        output.flags.writeable = False
        transferred = True
    except BaseException as error:
        failure = error
    scratch = tuple(
        value for value in owned if not (transferred and value is output)
    )
    if _wipe_arrays_independent(*scratch) is not True:
        failure = RuntimeError()
    if failure is not None or type(output) is not np.ndarray:
        _wipe_arrays_independent(output)
        raise R0HStreamingMaterializationCollectorRefusedError(
            REFUSAL
        ) from None
    return output


def validate_next_coordinate(
    next_index: object,
    layer: object,
    tap: object,
) -> bool:
    return (
        type(next_index) is int
        and type(layer) is int
        and type(tap) is str
        and 0 <= next_index < i59.MANIFEST_COUNT
        and (layer, tap) == i59.canonical_coordinates()[next_index]
    )


def validate_materialized_fp32(value: object) -> bool:
    return (
        type(value) is np.ndarray
        and value.dtype.str == "<f4"
        and value.shape == i59.SHAPE
        and value.ndim == 2
        and value.flags.c_contiguous is True
        and value.strides == (3072, 4)
        and value.nbytes == 3072
        and value.base is None
        and bool(
            np.logical_and.reduce(
                np.isfinite(value).reshape(-1), initial=True
            )
        )
        is True
    )


def validate_materialized_ln_param(value: object) -> bool:
    return (
        type(value) is np.ndarray
        and value.dtype.str == "<f4"
        and value.shape == (768,)
        and value.ndim == 1
        and value.flags.c_contiguous is True
        and value.flags.writeable is False
        and value.strides == (4,)
        and value.nbytes == 3072
        and value.base is None
        and bool(
            np.logical_and.reduce(
                np.isfinite(value).reshape(-1), initial=True
            )
        )
        is True
    )


def _clear_materialized(value: object) -> None:
    if type(value) is np.ndarray:
        value.flags.writeable = True
        value.fill(np.float32(0.0))


class StreamingMaterializationCollector:
    __slots__ = (
        "_state",
        "_next_index",
        "_captures",
        "_require_pre_ln",
        "_pre_ln_resident",
        "_require_native_order_tap_a",
        "_pending_strict_expected",
        "_pending_host_to_strict",
        "_native_order_tap_a",
    )

    def __init__(
        self,
        *,
        require_pre_ln: bool = False,
        require_native_order_tap_a: bool = False,
    ) -> None:
        if (
            type(require_pre_ln) is not bool
            or type(require_native_order_tap_a) is not bool
            or (require_native_order_tap_a and not require_pre_ln)
        ):
            raise R0HStreamingMaterializationCollectorRefusedError(
                REFUSAL
            ) from None
        self._state = STATE_OPEN
        self._next_index = 0
        self._captures: list[object] = []
        self._require_pre_ln = require_pre_ln
        self._pre_ln_resident: object = None
        self._require_native_order_tap_a = require_native_order_tap_a
        self._pending_strict_expected: object = None
        self._pending_host_to_strict: object = None
        self._native_order_tap_a: object = None

    @property
    def state(self) -> str:
        return self._state

    @property
    def next_coordinate(self) -> tuple[int, str] | None:
        if (
            self._state != STATE_OPEN
            or self._next_index == i59.MANIFEST_COUNT
        ):
            return None
        return i59.canonical_coordinates()[self._next_index]

    @property
    def captured_count(self) -> int:
        return len(self._captures)

    @property
    def pre_ln_captured(self) -> bool:
        return self._pre_ln_resident is not None

    @property
    def native_order_tap_a(self) -> _NativeOrderTapAComparison | None:
        value = self._native_order_tap_a
        return (
            value
            if _validate_native_order_tap_a_comparison(value) is True
            else None
        )

    @property
    def native_order_expected_pending(self) -> bool:
        return type(self._pending_strict_expected) is np.ndarray

    def _wipe_pending_strict_expected(self) -> bool:
        value = self._pending_strict_expected
        self._pending_strict_expected = None
        return _wipe_arrays_independent(value)

    def _poison(self) -> bool:
        wiped = self._wipe_pending_strict_expected()
        self._captures.clear()
        self._pre_ln_resident = None
        self._pending_host_to_strict = None
        self._native_order_tap_a = None
        self._state = STATE_POISONED
        return wiped

    def abort(self) -> None:
        if self._state == STATE_OPEN:
            if self._poison() is not True:
                raise R0HStreamingMaterializationCollectorRefusedError(
                    REFUSAL
                ) from None
        return None

    def capture_pre_ln(
        self,
        runner: object,
        ingress_handle: object,
        ln_params: object,
    ) -> None:
        ingress = gamma = beta = None
        strict_expected = host_reference = None
        try:
            if (
                self._state != STATE_OPEN
                or self._next_index != 0
                or self._captures
                or self._pre_ln_resident is not None
                or getattr(ingress_handle, "released") is not False
                or getattr(ln_params, "released") is not False
            ):
                raise RuntimeError
            materialize_ingress = getattr(runner, "materialize_resident_fp32")
            materialize_params = getattr(
                runner, "materialize_resident_ln_params"
            )
            if not callable(materialize_ingress) or not callable(materialize_params):
                raise RuntimeError
            ingress = materialize_ingress(ingress_handle, release=False)
            if (
                validate_materialized_fp32(ingress) is not True
                or getattr(ingress_handle, "released") is not False
            ):
                raise RuntimeError
            params_result = materialize_params(ln_params)
            if type(params_result) is not tuple or len(params_result) != 2:
                raise RuntimeError
            gamma, beta = params_result
            if (
                validate_materialized_ln_param(gamma) is not True
                or validate_materialized_ln_param(beta) is not True
                or getattr(ln_params, "released") is not False
            ):
                raise RuntimeError
            capture = i60.PreLNResidentDigestCapture(
                capture_point=i60.PRE_LN_CAPTURE_POINT,
                ingress_sha256=hashlib.sha256(
                    memoryview(ingress).cast("B")
                ).hexdigest(),
                gamma_sha256=hashlib.sha256(
                    memoryview(gamma).cast("B")
                ).hexdigest(),
                beta_sha256=hashlib.sha256(
                    memoryview(beta).cast("B")
                ).hexdigest(),
            )
            if i60.validate_pre_ln_resident_digest_capture(capture) is not True:
                raise RuntimeError
            if self._require_native_order_tap_a:
                assert type(ingress) is np.ndarray
                assert type(gamma) is np.ndarray
                assert type(beta) is np.ndarray
                for value in (ingress, gamma, beta):
                    value.flags.writeable = False
                strict_expected = _strict_scalar_layernorm_expected(
                    ingress, gamma, beta
                )
                host_reference = _owned_host_layernorm_reference(
                    ingress, gamma, beta
                )
                host_to_strict = _redacted_scalar_f_b7_comparison(
                    host_reference, strict_expected
                )
                if (
                    host_to_strict.observed_sha256
                    != _sha256_fp32(strict_expected)
                    or host_to_strict.reference_sha256
                    != _sha256_fp32(host_reference)
                    or capture.ingress_sha256 != _sha256_fp32(ingress)
                    or capture.gamma_sha256 != _sha256_fp32(gamma)
                    or capture.beta_sha256 != _sha256_fp32(beta)
                ):
                    raise RuntimeError
                self._pending_strict_expected = strict_expected
                strict_expected = None
                self._pending_host_to_strict = host_to_strict
            self._pre_ln_resident = capture
            return None
        except BaseException:
            if self._state == STATE_OPEN:
                self._poison()
            raise R0HStreamingMaterializationCollectorRefusedError(
                REFUSAL
            ) from None
        finally:
            if _wipe_arrays_independent(
                ingress,
                gamma,
                beta,
                strict_expected,
                host_reference,
            ) is not True:
                if self._state == STATE_OPEN:
                    self._poison()
                raise R0HStreamingMaterializationCollectorRefusedError(
                    REFUSAL
                ) from None

    def capture(
        self,
        runner: object,
        handle: object,
        layer: object,
        tap: object,
    ) -> None:
        materialized = None
        consume_native_expected = False
        try:
            if (
                self._state != STATE_OPEN
                or (self._require_pre_ln and self._pre_ln_resident is None)
                or not validate_next_coordinate(
                    self._next_index,
                    layer,
                    tap,
                )
            ):
                raise RuntimeError
            materialize = getattr(runner, "materialize_resident_fp32")
            if not callable(materialize) or getattr(handle, "released") is not False:
                raise RuntimeError
            materialized = materialize(handle, release=False)
            if (
                validate_materialized_fp32(materialized) is not True
                or getattr(handle, "released") is not False
            ):
                raise RuntimeError
            native_order_tap_a = None
            if (
                self._require_native_order_tap_a
                and self._native_order_tap_a is None
            ):
                if (layer, tap) != (0, "A"):
                    raise RuntimeError
                strict_expected = self._pending_strict_expected
                host_to_strict = self._pending_host_to_strict
                capture = self._pre_ln_resident
                if (
                    type(strict_expected) is not np.ndarray
                    or _validate_scalar_f_b7_comparison(host_to_strict)
                    is not True
                    or i60.validate_pre_ln_resident_digest_capture(capture)
                    is not True
                ):
                    raise RuntimeError
                assert type(materialized) is np.ndarray
                materialized.flags.writeable = False
                strict_to_measured = _redacted_scalar_f_b7_comparison(
                    strict_expected, materialized
                )
                classification = (
                    _CLASS_NATIVE_ORDER_EXACT
                    if strict_to_measured.exact
                    and host_to_strict.within_tolerance
                    else _CLASS_NATIVE_ORDER_WITHIN
                    if strict_to_measured.within_tolerance
                    and host_to_strict.within_tolerance
                    else _CLASS_NATIVE_ORDER_OUTSIDE
                )
                native_order_tap_a = _NativeOrderTapAComparison(
                    ingress_sha256=capture.ingress_sha256,
                    gamma_sha256=capture.gamma_sha256,
                    beta_sha256=capture.beta_sha256,
                    host_to_strict=host_to_strict,
                    strict_to_measured=strict_to_measured,
                    classification=classification,
                )
                if (
                    _validate_native_order_tap_a_comparison(
                        native_order_tap_a
                    )
                    is not True
                ):
                    raise RuntimeError
                consume_native_expected = True
            elif self._require_native_order_tap_a:
                if (
                    self._pending_strict_expected is not None
                    or self._pending_host_to_strict is not None
                    or _validate_native_order_tap_a_comparison(
                        self._native_order_tap_a
                    )
                    is not True
                ):
                    raise RuntimeError
            payload = materialized.tobytes(order="C")
            if type(payload) is not bytes or len(payload) != i60.PAYLOAD_NBYTES:
                raise RuntimeError
            assert type(layer) is int
            assert type(tap) is str
            boundary = next(
                boundary
                for key, boundary in i59.BOUNDARIES
                if key == tap
            )
            capture = i60.BoundaryCaptureBytes(
                layer=layer,
                tap=tap,
                boundary=boundary,
                shape=i59.SHAPE,
                dtype=i59.DTYPE,
                byte_order=i59.BYTE_ORDER,
                layout=i59.LAYOUT,
                payload=payload,
            )
            if i60.validate_boundary_capture(
                capture,
                expected_layer=layer,
                expected_tap=tap,
            ) is not True:
                raise RuntimeError
            self._captures.append(capture)
            self._next_index += 1
            if native_order_tap_a is not None:
                self._native_order_tap_a = native_order_tap_a
                self._pending_host_to_strict = None
            return None
        except BaseException:
            if self._state == STATE_OPEN:
                self._poison()
            raise R0HStreamingMaterializationCollectorRefusedError(
                REFUSAL
            ) from None
        finally:
            cleanup_ok = _wipe_arrays_independent(materialized)
            if consume_native_expected:
                cleanup_ok = (
                    self._wipe_pending_strict_expected() and cleanup_ok
                )
            if cleanup_ok is not True:
                if self._state == STATE_OPEN:
                    self._poison()
                raise R0HStreamingMaterializationCollectorRefusedError(
                    REFUSAL
                ) from None

    def finalize(self, terminal: object) -> i60.CaptureDigestPackage:
        try:
            if (
                self._state != STATE_OPEN
                or self._next_index != i59.MANIFEST_COUNT
                or len(self._captures) != i59.MANIFEST_COUNT
                or (
                    self._require_pre_ln
                    and i60.validate_pre_ln_resident_digest_capture(
                        self._pre_ln_resident
                    )
                    is not True
                )
                or (
                    self._require_native_order_tap_a
                    and (
                        self._pending_strict_expected is not None
                        or self._pending_host_to_strict is not None
                        or _validate_native_order_tap_a_comparison(
                            self._native_order_tap_a
                        )
                        is not True
                    )
                )
                or validate_materialized_fp32(terminal) is not True
            ):
                raise RuntimeError
            assert type(terminal) is np.ndarray
            payload = terminal.tobytes(order="C")
            if type(payload) is not bytes or len(payload) != i60.PAYLOAD_NBYTES:
                raise RuntimeError
            terminal_capture = i60.TerminalCaptureBytes(
                boundary=i60.TERMINAL_BOUNDARY,
                shape=i59.SHAPE,
                dtype=i59.DTYPE,
                byte_order=i59.BYTE_ORDER,
                layout=i59.LAYOUT,
                payload=payload,
            )
            if i60.validate_terminal_capture(terminal_capture) is not True:
                raise RuntimeError
            package = i60.build_capture_digest_package(
                captures=tuple(self._captures),
                terminal=terminal_capture,
                pre_ln_resident=self._pre_ln_resident,
            )
            if i60.validate_capture_digest_package(package) is not True:
                raise RuntimeError
            self._state = STATE_FINALIZED
            return package
        except BaseException:
            if self._state == STATE_OPEN:
                self._poison()
            raise R0HStreamingMaterializationCollectorRefusedError(
                REFUSAL
            ) from None
        finally:
            self._captures.clear()
            self._pre_ln_resident = None
