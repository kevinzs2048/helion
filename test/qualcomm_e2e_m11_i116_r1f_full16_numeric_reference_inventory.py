"""Reference-only inventory for future full-16 numeric board comparison."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Any, Callable, Final, NoReturn


SCHEMA: Final = "qualcomm-e2e-m11-i116-r1f-full16-numeric-reference-v1"
STATUS: Final = "FULL16_NUMERIC_REFERENCE_ONLY_RELEASE_BLOCKED"
REFUSAL: Final = "i116 r1f full16 numeric reference inventory refused"
RESIDENT_STEPS: Final = 15
LAYERS: Final = 12
TAPS: Final = ("A", "B", "C")
BOUNDARIES: Final = (
    ("A", "ln1_out"), ("B", "residual1"), ("C", "next_hidden"),
)
SHAPE: Final = (1, 768)
DTYPE: Final = "fp32"
BYTE_ORDER: Final = "little"
LAYOUT: Final = "C"
ELEMENT_BYTES: Final = 4
VECTOR_BYTES: Final = 3_072
COORDINATE_COUNT: Final = 540
REFERENCE_BYTES: Final = 1_658_880
FROZEN_PERFORMANCE_THRESHOLD: Final = 0.20
NUMERIC_ATOL: Final = 2.9999999242136255e-05
NUMERIC_RTOL: Final = 9.999999747378752e-06
CLAIM_FIELDS: Final = (
    "board_capture_present", "measured_digest_present",
    "numeric_statistics_present", "full16_numeric_equivalence_verified",
    "release_authorized", "release_claimed",
)


class Full16NumericReferenceInventoryError(ValueError):
    """The I116 reference-only contract was violated."""


@dataclass(frozen=True, slots=True)
class NumericReferenceCoordinate:
    resident_step: int
    selection_index: int
    layer: int
    tap: str
    boundary: str
    shape: tuple[int, int]
    dtype: str
    byte_order: str
    layout: str
    reference_sha256: str
    measured_sha256: None
    max_abs: None
    max_rel: None
    reference_zero_measured_nonzero_count: None
    bitwise_diff_count: None
    within_numeric_tolerance: None


@dataclass(frozen=True, slots=True)
class Full16NumericReferenceInventory:
    schema: str
    status: str
    coordinate_count: int
    resident_numeric_coordinate_count: int
    prior_step0_digest_coordinate_count: int
    missing_resident_measured_coordinate_count: int
    reference_byte_count: int
    initial_selection_numeric_covered: bool
    initial_selection_numeric_gap: str
    performance_gate_threshold: float
    numeric_atol: float
    numeric_rtol: float
    digest_exact_is_numeric_tolerance: bool
    coordinates: tuple[NumericReferenceCoordinate, ...]
    claims: tuple[tuple[str, bool], ...]
    release_blocked: bool


class Full16NumericReferenceBundle:
    """One-shot in-process payload provider; raw vectors are never in receipt."""

    __slots__ = ("inventory", "_payloads", "_next", "_released")

    def __init__(
        self, inventory: Full16NumericReferenceInventory,
        payloads: list[bytearray],
    ) -> None:
        copies: list[bytearray] = []
        try:
            if (
                validate_full16_numeric_reference_inventory(inventory) is not True
                or type(payloads) is not list
                or len(payloads) != COORDINATE_COUNT
                or any(
                    type(payload) is not bytearray
                    or len(payload) != VECTOR_BYTES
                    or hashlib.sha256(payload).hexdigest()
                    != inventory.coordinates[index].reference_sha256
                    for index, payload in enumerate(payloads)
                )
            ):
                _fail()
            copies = [bytearray(payload) for payload in payloads]
        finally:
            if type(payloads) is list:
                for payload in payloads:
                    if type(payload) is bytearray:
                        payload[:] = bytes(len(payload))
        self.inventory = inventory
        self._payloads: list[bytearray | None] = copies
        self._next = 0
        self._released = False

    @property
    def released(self) -> bool:
        return self._released

    def take(self, step: int, layer: int, tap: str) -> bytearray:
        try:
            coordinates = canonical_coordinates()
            if self._released or self._next >= len(coordinates):
                _fail()
            expected = coordinates[self._next]
            if (
                type(step) is not int or type(layer) is not int
                or type(tap) is not str or (step, layer, tap) != expected
            ):
                self.abort_wipe()
                _fail()
            payload = self._payloads[self._next]
            record = self.inventory.coordinates[self._next]
            if (
                type(payload) is not bytearray or len(payload) != VECTOR_BYTES
                or hashlib.sha256(payload).hexdigest() != record.reference_sha256
            ):
                self.abort_wipe()
                _fail()
            result = bytearray(payload)
            payload[:] = bytes(VECTOR_BYTES)
            self._payloads[self._next] = None
            self._next += 1
            if self._next == COORDINATE_COUNT:
                self._released = True
            return result
        except Full16NumericReferenceInventoryError:
            raise
        except BaseException:
            self.abort_wipe()
            _fail()

    def abort_wipe(self) -> None:
        for index, payload in enumerate(self._payloads):
            if type(payload) is bytearray:
                payload[:] = bytes(len(payload))
                self._payloads[index] = None
        self._released = True


def _fail() -> NoReturn:
    raise Full16NumericReferenceInventoryError(REFUSAL) from None


def canonical_coordinates() -> tuple[tuple[int, int, str], ...]:
    return tuple(
        (step, layer, tap)
        for step in range(RESIDENT_STEPS)
        for layer in range(LAYERS)
        for tap in TAPS
    )


def _digest(value: Any) -> bool:
    return (
        type(value) is str and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def validate_numeric_reference_coordinate(
    value: Any, expected: tuple[int, int, str],
) -> bool:
    try:
        step, layer, tap = expected
        return bool(
            type(value) is NumericReferenceCoordinate
            and tuple(type(value).__dataclass_fields__) == (
                "resident_step", "selection_index", "layer", "tap",
                "boundary", "shape", "dtype", "byte_order", "layout",
                "reference_sha256", "measured_sha256",
                "max_abs", "max_rel",
                "reference_zero_measured_nonzero_count", "bitwise_diff_count",
                "within_numeric_tolerance",
            )
            and type(value.resident_step) is int
            and type(value.selection_index) is int
            and type(value.layer) is int and type(value.tap) is str
            and (value.resident_step, value.layer, value.tap) == expected
            and value.selection_index == step + 1
            and value.boundary == dict(BOUNDARIES)[tap]
            and value.shape == SHAPE and value.dtype == DTYPE
            and value.byte_order == BYTE_ORDER
            and value.layout == LAYOUT
            and _digest(value.reference_sha256)
            and value.measured_sha256 is None
            and value.max_abs is None and value.max_rel is None
            and value.reference_zero_measured_nonzero_count is None
            and value.bitwise_diff_count is None
            and value.within_numeric_tolerance is None
        )
    except BaseException:
        return False


def validate_full16_numeric_reference_inventory(value: Any) -> bool:
    try:
        coordinates = canonical_coordinates()
        return bool(
            type(value) is Full16NumericReferenceInventory
            and tuple(type(value).__dataclass_fields__) == (
                "schema", "status", "coordinate_count",
                "resident_numeric_coordinate_count",
                "prior_step0_digest_coordinate_count",
                "missing_resident_measured_coordinate_count",
                "reference_byte_count",
                "initial_selection_numeric_covered",
                "initial_selection_numeric_gap",
                "performance_gate_threshold", "numeric_atol", "numeric_rtol",
                "digest_exact_is_numeric_tolerance", "coordinates", "claims",
                "release_blocked",
            )
            and value.schema == SCHEMA and value.status == STATUS
            and value.coordinate_count == COORDINATE_COUNT
            and value.resident_numeric_coordinate_count == COORDINATE_COUNT
            and value.prior_step0_digest_coordinate_count == 36
            and value.missing_resident_measured_coordinate_count == 504
            and value.prior_step0_digest_coordinate_count
            + value.missing_resident_measured_coordinate_count
            == value.resident_numeric_coordinate_count
            and value.reference_byte_count == REFERENCE_BYTES
            and value.initial_selection_numeric_covered is False
            and value.initial_selection_numeric_gap
            == "CANONICAL_PREFIX_FINAL_LN_LM_HEAD_NOT_YET_NUMERIC_CAPTURED"
            and value.performance_gate_threshold == 0.20
            and value.numeric_atol == NUMERIC_ATOL
            and value.numeric_rtol == NUMERIC_RTOL
            and value.digest_exact_is_numeric_tolerance is False
            and type(value.coordinates) is tuple
            and len(value.coordinates) == COORDINATE_COUNT
            and all(
                validate_numeric_reference_coordinate(item, expected)
                for item, expected in zip(value.coordinates, coordinates)
            )
            and value.claims == tuple((name, False) for name in CLAIM_FIELDS)
            and value.release_blocked is True
        )
    except BaseException:
        return False


def produce_full16_numeric_reference_inventory(
    read_reference_bytes: Any,
) -> Full16NumericReferenceBundle:
    """Hash one exact little-endian fp32 vector for every canonical coordinate."""

    payloads: list[bytearray] = []
    try:
        if not callable(read_reference_bytes):
            _fail()
        records: list[NumericReferenceCoordinate] = []
        for step, layer, tap in canonical_coordinates():
            payload = read_reference_bytes(step, layer, tap)
            if type(payload) is not bytes or len(payload) != VECTOR_BYTES:
                _fail()
            payloads.append(bytearray(payload))
            records.append(
                NumericReferenceCoordinate(
                    resident_step=step, selection_index=step + 1,
                    layer=layer, tap=tap,
                    boundary=dict(BOUNDARIES)[tap], shape=SHAPE, dtype=DTYPE,
                    byte_order=BYTE_ORDER, layout=LAYOUT,
                    reference_sha256=hashlib.sha256(payload).hexdigest(),
                    measured_sha256=None, max_abs=None, max_rel=None,
                    reference_zero_measured_nonzero_count=None,
                    bitwise_diff_count=None, within_numeric_tolerance=None,
                )
            )
        inventory = Full16NumericReferenceInventory(
            schema=SCHEMA, status=STATUS,
            coordinate_count=COORDINATE_COUNT,
            resident_numeric_coordinate_count=COORDINATE_COUNT,
            prior_step0_digest_coordinate_count=36,
            missing_resident_measured_coordinate_count=504,
            reference_byte_count=REFERENCE_BYTES,
            initial_selection_numeric_covered=False,
            initial_selection_numeric_gap=(
                "CANONICAL_PREFIX_FINAL_LN_LM_HEAD_NOT_YET_NUMERIC_CAPTURED"
            ),
            performance_gate_threshold=FROZEN_PERFORMANCE_THRESHOLD,
            numeric_atol=NUMERIC_ATOL, numeric_rtol=NUMERIC_RTOL,
            digest_exact_is_numeric_tolerance=False,
            coordinates=tuple(records),
            claims=tuple((name, False) for name in CLAIM_FIELDS),
            release_blocked=True,
        )
        if validate_full16_numeric_reference_inventory(inventory) is not True:
            _fail()
        bundle = Full16NumericReferenceBundle(inventory, payloads)
        for payload in payloads:
            payload[:] = bytes(len(payload))
        return bundle
    except Full16NumericReferenceInventoryError:
        for payload in payloads:
            payload[:] = bytes(len(payload))
        raise
    except BaseException:
        for payload in payloads:
            payload[:] = bytes(len(payload))
        _fail()
