"""I119 full-15 authentic reference/observed numeric comparison receipt."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Any, Final, NoReturn

import numpy as np

from helion._compiler.qualcomm import resident_gpt2_generation as generation
from helion._compiler.qualcomm.resident_gpt2 import ResidentDiagnosticBatchBundle
from test import qualcomm_e2e_m11_i116_r1f_full16_numeric_reference_inventory as i116


SCHEMA: Final = "qualcomm-e2e-m11-i119-r1h-full15-numeric-comparison-v1"
STATUS: Final = "FULL15_NUMERIC_COMPARISON_BOARD_FREE_RELEASE_BLOCKED"
REFUSAL: Final = "i119 r1h full15 numeric batch orchestration refused"
INITIAL_SELECTION_GAP: Final = (
    "CANONICAL_PREFIX_FINAL_LN_LM_HEAD_NOT_YET_NUMERIC_CAPTURED"
)
CLAIMS: Final = (
    ("board_capture_present", False),
    ("measured_capture_verified", False),
    ("full16_numeric_equivalence_verified", False),
    ("performance_gate_met", False),
    ("release_authorized", False),
    ("release_claimed", False),
)


class Full15NumericBatchOrchestrationError(RuntimeError):
    """The I119 comparison or ownership contract was violated."""


@dataclass(frozen=True, slots=True)
class NumericCoordinateComparison:
    resident_step: int
    selection_index: int
    layer: int
    tap: str
    reference_sha256: str
    observed_sha256: str
    digest_exact: bool
    max_abs: float
    max_rel: float
    bitwise_diff_count: int
    reference_zero_observed_nonzero_count: int
    within_f_b7: bool


@dataclass(frozen=True, slots=True)
class Full15NumericComparisonReceipt:
    schema: str
    status: str
    reference_inventory: i116.Full16NumericReferenceInventory
    reference_inventory_sha256: str
    coordinates: tuple[NumericCoordinateComparison, ...]
    reference_generated_token_ids: tuple[int, ...]
    observed_generated_token_ids: tuple[int, ...]
    generated_tokens_exact: bool
    reference_decode_ingress_sha256s: tuple[str, ...]
    observed_decode_ingress_sha256s: tuple[str, ...]
    decode_ingress_digests_exact: bool
    reference_selection_logits_sha256s: tuple[str, ...]
    observed_selection_logits_sha256s: tuple[str, ...]
    selection_logits_digests_exact: bool
    resident_step_count: int
    coordinate_count: int
    direct_producer_write_count: int
    diagnostic_copy_invoke_count: int
    diagnostic_slab_allocation_count: int
    diagnostic_slab_release_count: int
    diagnostic_host_materialization_count: int
    existing_terminal_materialization_count_excluded: int
    total_physical_host_materialization_count_expected: int
    initial_selection_numeric_covered: bool
    initial_selection_numeric_gap: str
    performance_gate_threshold: float
    claims: tuple[tuple[str, bool], ...]
    release_blocked: bool


def _fail() -> NoReturn:
    raise Full15NumericBatchOrchestrationError(REFUSAL) from None


def _sha(value: Any) -> bool:
    return (
        type(value) is str
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _valid_result(value: Any) -> bool:
    try:
        return bool(
            type(value) is generation.ExperimentalCanonicalPrefixGenerationResult
            and value.max_new_tokens == 16
            and value.eos_token_id is None
            and value.finish_reason == "max_new_tokens"
            and len(value.generated_token_ids) == 16
            and value.resident_decode_token_step_count == 15
            and value.resident_decode_terminal_materialization_count == 15
            and len(value.decode_ingress_sha256s) == 15
            and len(value.selection_logits_sha256s) == 16
            and all(
                _sha(item)
                for item in (
                    *value.decode_ingress_sha256s,
                    *value.selection_logits_sha256s,
                )
            )
            and value.high_performance is False
            and value.product_route_eligible is False
            and value.default_route_eligible is False
            and value.device_execution_claimed is False
        )
    except BaseException:
        return False


def reference_inventory_sha256(
    inventory: i116.Full16NumericReferenceInventory,
) -> str:
    if i116.validate_full16_numeric_reference_inventory(inventory) is not True:
        _fail()
    digest = hashlib.sha256(b"i119.reference.inventory.v1\x00")
    for item in inventory.coordinates:
        digest.update(
            f"{item.resident_step}:{item.selection_index}:{item.layer}:"
            f"{item.tap}:{item.reference_sha256}\n".encode("ascii")
        )
    return digest.hexdigest()


def _compare(
    reference_payload: bytearray,
    observed_payload: bytearray,
    *,
    coordinate: tuple[int, int, str],
) -> NumericCoordinateComparison:
    step, layer, tap = coordinate
    try:
        if (
            type(reference_payload) is not bytearray
            or type(observed_payload) is not bytearray
            or len(reference_payload) != i116.VECTOR_BYTES
            or len(observed_payload) != i116.VECTOR_BYTES
        ):
            _fail()
        expected = np.frombuffer(reference_payload, dtype="<f4")
        actual = np.frombuffer(observed_payload, dtype="<f4")
        if (
            expected.shape != (768,)
            or actual.shape != (768,)
            or not bool(np.isfinite(expected).all())
            or not bool(np.isfinite(actual).all())
        ):
            _fail()
        max_abs = 0.0
        max_rel = 0.0
        bitwise_diff = 0
        zero_nonzero = 0
        within = True
        tiny = float(np.finfo(np.float32).tiny)
        atol = float(np.float32(i116.NUMERIC_ATOL))
        rtol = float(np.float32(i116.NUMERIC_RTOL))
        for index in range(768):
            reference_value = expected[index]
            observed_value = actual[index]
            difference = abs(float(observed_value) - float(reference_value))
            relative = difference / max(abs(float(reference_value)), tiny)
            max_abs = max(max_abs, difference)
            max_rel = max(max_rel, relative)
            if reference_value.tobytes() != observed_value.tobytes():
                bitwise_diff += 1
            if reference_value == np.float32(0.0) and observed_value != np.float32(0.0):
                zero_nonzero += 1
            if difference > atol + rtol * abs(float(reference_value)):
                within = False
        return NumericCoordinateComparison(
            resident_step=step,
            selection_index=step + 1,
            layer=layer,
            tap=tap,
            reference_sha256=hashlib.sha256(reference_payload).hexdigest(),
            observed_sha256=hashlib.sha256(observed_payload).hexdigest(),
            digest_exact=bitwise_diff == 0,
            max_abs=max_abs,
            max_rel=max_rel,
            bitwise_diff_count=bitwise_diff,
            reference_zero_observed_nonzero_count=zero_nonzero,
            within_f_b7=within,
        )
    finally:
        if type(reference_payload) is bytearray:
            reference_payload[:] = bytes(len(reference_payload))
        if type(observed_payload) is bytearray:
            observed_payload[:] = bytes(len(observed_payload))


def validate_full15_numeric_comparison_receipt(value: Any) -> bool:
    try:
        return bool(
            type(value) is Full15NumericComparisonReceipt
            and tuple(type(value).__dataclass_fields__) == (
                "schema",
                "status",
                "reference_inventory",
                "reference_inventory_sha256",
                "coordinates",
                "reference_generated_token_ids",
                "observed_generated_token_ids",
                "generated_tokens_exact",
                "reference_decode_ingress_sha256s",
                "observed_decode_ingress_sha256s",
                "decode_ingress_digests_exact",
                "reference_selection_logits_sha256s",
                "observed_selection_logits_sha256s",
                "selection_logits_digests_exact",
                "resident_step_count",
                "coordinate_count",
                "direct_producer_write_count",
                "diagnostic_copy_invoke_count",
                "diagnostic_slab_allocation_count",
                "diagnostic_slab_release_count",
                "diagnostic_host_materialization_count",
                "existing_terminal_materialization_count_excluded",
                "total_physical_host_materialization_count_expected",
                "initial_selection_numeric_covered",
                "initial_selection_numeric_gap",
                "performance_gate_threshold",
                "claims",
                "release_blocked",
            )
            and value.schema == SCHEMA
            and value.status == STATUS
            and i116.validate_full16_numeric_reference_inventory(
                value.reference_inventory
            )
            is True
            and _sha(value.reference_inventory_sha256)
            and value.reference_inventory_sha256
            == reference_inventory_sha256(value.reference_inventory)
            and type(value.coordinates) is tuple
            and len(value.coordinates) == i116.COORDINATE_COUNT
            and all(
                type(item) is NumericCoordinateComparison
                and tuple(type(item).__dataclass_fields__) == (
                    "resident_step",
                    "selection_index",
                    "layer",
                    "tap",
                    "reference_sha256",
                    "observed_sha256",
                    "digest_exact",
                    "max_abs",
                    "max_rel",
                    "bitwise_diff_count",
                    "reference_zero_observed_nonzero_count",
                    "within_f_b7",
                )
                and (
                    item.resident_step,
                    item.layer,
                    item.tap,
                )
                == expected
                and type(item.resident_step) is int
                and type(item.selection_index) is int
                and type(item.layer) is int
                and type(item.tap) is str
                and item.selection_index == expected[0] + 1
                and item.reference_sha256
                == value.reference_inventory.coordinates[index].reference_sha256
                and _sha(item.observed_sha256)
                and type(item.digest_exact) is bool
                and type(item.max_abs) is float
                and np.isfinite(item.max_abs)
                and item.max_abs >= 0.0
                and type(item.max_rel) is float
                and np.isfinite(item.max_rel)
                and item.max_rel >= 0.0
                and type(item.bitwise_diff_count) is int
                and 0 <= item.bitwise_diff_count <= 768
                and type(item.reference_zero_observed_nonzero_count) is int
                and 0 <= item.reference_zero_observed_nonzero_count <= 768
                and type(item.within_f_b7) is bool
                and item.digest_exact
                == (
                    item.reference_sha256 == item.observed_sha256
                    and item.bitwise_diff_count == 0
                )
                and (
                    (
                        item.max_abs == 0.0
                        and item.max_rel == 0.0
                        and item.reference_zero_observed_nonzero_count == 0
                        and item.within_f_b7 is True
                    )
                    if item.digest_exact
                    else (
                        item.reference_sha256 != item.observed_sha256
                        and item.bitwise_diff_count > 0
                    )
                )
                for index, (item, expected) in enumerate(
                    zip(value.coordinates, i116.canonical_coordinates())
                )
            )
            and type(value.reference_generated_token_ids) is tuple
            and len(value.reference_generated_token_ids) == 16
            and all(
                type(item) is int and 0 <= item < generation.GPT2_VOCAB_SIZE
                for item in value.reference_generated_token_ids
            )
            and type(value.observed_generated_token_ids) is tuple
            and len(value.observed_generated_token_ids) == 16
            and all(
                type(item) is int and 0 <= item < generation.GPT2_VOCAB_SIZE
                for item in value.observed_generated_token_ids
            )
            and type(value.generated_tokens_exact) is bool
            and value.generated_tokens_exact
            == (
                value.reference_generated_token_ids
                == value.observed_generated_token_ids
            )
            and type(value.reference_decode_ingress_sha256s) is tuple
            and len(value.reference_decode_ingress_sha256s) == 15
            and type(value.observed_decode_ingress_sha256s) is tuple
            and len(value.observed_decode_ingress_sha256s) == 15
            and all(
                _sha(item)
                for item in (
                    *value.reference_decode_ingress_sha256s,
                    *value.observed_decode_ingress_sha256s,
                )
            )
            and type(value.decode_ingress_digests_exact) is bool
            and value.decode_ingress_digests_exact
            == (
                value.reference_decode_ingress_sha256s
                == value.observed_decode_ingress_sha256s
            )
            and type(value.reference_selection_logits_sha256s) is tuple
            and len(value.reference_selection_logits_sha256s) == 16
            and type(value.observed_selection_logits_sha256s) is tuple
            and len(value.observed_selection_logits_sha256s) == 16
            and all(
                _sha(item)
                for item in (
                    *value.reference_selection_logits_sha256s,
                    *value.observed_selection_logits_sha256s,
                )
            )
            and type(value.selection_logits_digests_exact) is bool
            and value.selection_logits_digests_exact
            == (
                value.reference_selection_logits_sha256s
                == value.observed_selection_logits_sha256s
            )
            and all(
                type(getattr(value, name)) is int
                for name in (
                    "resident_step_count",
                    "coordinate_count",
                    "direct_producer_write_count",
                    "diagnostic_copy_invoke_count",
                    "diagnostic_slab_allocation_count",
                    "diagnostic_slab_release_count",
                    "diagnostic_host_materialization_count",
                    "existing_terminal_materialization_count_excluded",
                    "total_physical_host_materialization_count_expected",
                )
            )
            and value.resident_step_count == 15
            and value.coordinate_count == 540
            and value.direct_producer_write_count == 540
            and value.diagnostic_copy_invoke_count == 0
            and value.diagnostic_slab_allocation_count == 1
            and value.diagnostic_slab_release_count == 1
            and value.diagnostic_host_materialization_count == 15
            and value.existing_terminal_materialization_count_excluded == 15
            and value.total_physical_host_materialization_count_expected == 30
            and type(value.initial_selection_numeric_covered) is bool
            and value.initial_selection_numeric_covered is False
            and value.initial_selection_numeric_gap == INITIAL_SELECTION_GAP
            and type(value.performance_gate_threshold) is float
            and value.performance_gate_threshold == 0.20
            and type(value.claims) is tuple
            and all(
                type(name) is str and type(claim) is bool
                for name, claim in value.claims
            )
            and value.claims == CLAIMS
            and type(value.release_blocked) is bool
            and value.release_blocked is True
        )
    except BaseException:
        return False


def compare_full15_numeric_batches(
    reference_result: Any,
    reference_bundle: Any,
    observed_result: Any,
    observed_bundle: Any,
) -> Full15NumericComparisonReceipt:
    """Consume both one-shot bundles and return a raw-payload-free receipt."""

    reference_steps: tuple[bytearray, ...] = ()
    observed_steps: tuple[bytearray, ...] = ()
    inventory_bundle: i116.Full16NumericReferenceBundle | None = None
    try:
        if (
            not _valid_result(reference_result)
            or not _valid_result(observed_result)
            or type(reference_bundle) is not ResidentDiagnosticBatchBundle
            or type(observed_bundle) is not ResidentDiagnosticBatchBundle
            or reference_bundle is observed_bundle
        ):
            _fail()
        reference_steps = reference_bundle.take()
        observed_steps = observed_bundle.take()
        if (
            len(reference_steps) != 15
            or len(observed_steps) != 15
            or any(
                type(payload) is not bytearray
                or len(payload) != 110_592
                for payload in (*reference_steps, *observed_steps)
            )
        ):
            _fail()

        def read_reference(step: int, layer: int, tap: str) -> bytes:
            coordinate = layer * 3 + ("A", "B", "C").index(tap)
            start = coordinate * i116.VECTOR_BYTES
            return bytes(reference_steps[step][start : start + i116.VECTOR_BYTES])

        inventory_bundle = i116.produce_full16_numeric_reference_inventory(
            read_reference
        )
        for payload in reference_steps:
            payload[:] = bytes(len(payload))
        reference_steps = ()

        comparisons: list[NumericCoordinateComparison] = []
        for step, layer, tap in i116.canonical_coordinates():
            reference_payload = inventory_bundle.take(step, layer, tap)
            coordinate = layer * 3 + ("A", "B", "C").index(tap)
            start = coordinate * i116.VECTOR_BYTES
            observed_payload = observed_steps[step][
                start : start + i116.VECTOR_BYTES
            ]
            comparisons.append(
                _compare(
                    reference_payload,
                    observed_payload,
                    coordinate=(step, layer, tap),
                )
            )
        for payload in observed_steps:
            payload[:] = bytes(len(payload))
        observed_steps = ()

        receipt = Full15NumericComparisonReceipt(
            schema=SCHEMA,
            status=STATUS,
            reference_inventory=inventory_bundle.inventory,
            reference_inventory_sha256=reference_inventory_sha256(
                inventory_bundle.inventory
            ),
            coordinates=tuple(comparisons),
            reference_generated_token_ids=reference_result.generated_token_ids,
            observed_generated_token_ids=observed_result.generated_token_ids,
            generated_tokens_exact=(
                reference_result.generated_token_ids
                == observed_result.generated_token_ids
            ),
            reference_decode_ingress_sha256s=(
                reference_result.decode_ingress_sha256s
            ),
            observed_decode_ingress_sha256s=(
                observed_result.decode_ingress_sha256s
            ),
            decode_ingress_digests_exact=(
                reference_result.decode_ingress_sha256s
                == observed_result.decode_ingress_sha256s
            ),
            reference_selection_logits_sha256s=(
                reference_result.selection_logits_sha256s
            ),
            observed_selection_logits_sha256s=(
                observed_result.selection_logits_sha256s
            ),
            selection_logits_digests_exact=(
                reference_result.selection_logits_sha256s
                == observed_result.selection_logits_sha256s
            ),
            resident_step_count=15,
            coordinate_count=540,
            direct_producer_write_count=540,
            diagnostic_copy_invoke_count=0,
            diagnostic_slab_allocation_count=1,
            diagnostic_slab_release_count=1,
            diagnostic_host_materialization_count=15,
            existing_terminal_materialization_count_excluded=15,
            total_physical_host_materialization_count_expected=30,
            initial_selection_numeric_covered=False,
            initial_selection_numeric_gap=INITIAL_SELECTION_GAP,
            performance_gate_threshold=0.20,
            claims=CLAIMS,
            release_blocked=True,
        )
        if validate_full15_numeric_comparison_receipt(receipt) is not True:
            _fail()
        return receipt
    except Full15NumericBatchOrchestrationError:
        raise
    except BaseException:
        _fail()
    finally:
        for payload in (*reference_steps, *observed_steps):
            if type(payload) is bytearray:
                payload[:] = bytes(len(payload))
        if inventory_bundle is not None and not inventory_bundle.released:
            inventory_bundle.abort_wipe()
        if type(reference_bundle) is ResidentDiagnosticBatchBundle:
            reference_bundle.abort_wipe()
        if type(observed_bundle) is ResidentDiagnosticBatchBundle:
            observed_bundle.abort_wipe()
