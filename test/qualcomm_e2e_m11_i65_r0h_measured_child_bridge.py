"""I65 R0H measured-child bridge contract."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Any, Final

from helion._compiler.qualcomm import (
    resident_gpt2_experimental_canonical_prefix as canonical_prefix,
)
from helion._compiler.qualcomm import resident_gpt2_generation as generation
from helion._compiler.qualcomm import (
    resident_gpt2_experimental_canonical_prefix_measured_q8 as measured_q8,
)
from helion._compiler.qualcomm.device.hexagon_bridge import ChainWindowGuard
from test import (
    qualcomm_e2e_m11_i59_r0h_resident_decode_coarse_boundary_diagnostic as i59,
)
from test import (
    qualcomm_e2e_m11_i60_r0h_resident_decode_capture_transport_boundary as i60,
)
from test import (
    qualcomm_e2e_m11_i61_r0h_resident_decode_streaming_materialization_collector
    as i61,
)
from test import qualcomm_e2e_m11_i63_r0h_dual_reference_oracle_capture as i63
from test import (
    qualcomm_e2e_m11_i76_r0o_exact_generation_diagnostic_envelope as i76,
)
from test import (
    qualcomm_e2e_m11_i77_r0p_full_generation_request_result_receipt as i77,
)
from test import qualcomm_e2e_m11_i96_r0z_post_open_telemetry as i96


WORK_ORDER: Final = "M11-R0H-MEASURED-CHILD-BRIDGE"
PURPOSE: Final = "M11-R0H-MEASURED-CHILD-BRIDGE"
REFUSAL: Final = "I65_R0H_MEASURED_CHILD_BRIDGE_REFUSED"
RESULT_FIELDS: Final = (
    "artifact",
    "exact_generation_diagnostic_envelope",
    "full_generation_request_result_receipt",
    "oracle_a_generation_witness",
    "oracle_b_generation_witness",
    "measured_generation_witness",
    "measured_ingress_sha256",
    "measured_decode_step_count",
    "board_authoritative",
    "evidence_level",
    "control",
    "physical_materialize_count",
    "logical_terminal_count",
    "resident_invoke_count",
    "seed_host_append_count",
    "resident_append_count",
    "kv_capacity",
    "all_resources_released",
    "live_allocations_after_request",
    "guard_opened_at",
    "guard_closed_at",
    "adb_in_window",
    "same_session",
    "runner_close_count",
)


class R0HMeasuredChildBridgeRefusedError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class R0HMeasuredChildHostHandoff:
    model: generation.ResidentGPT2Q8GenerationModel
    state: canonical_prefix.ExperimentalCanonicalPrefixState
    oracle: i63.DualReferenceOracleCaptureResult
    provenance_guard: str


@dataclass(frozen=True, slots=True)
class R0HMeasuredChildBridgeResult:
    artifact: Any
    exact_generation_diagnostic_envelope: dict[str, object]
    full_generation_request_result_receipt: dict[str, object]
    oracle_a_generation_witness: i63.R0HGenerationWitness
    oracle_b_generation_witness: i63.R0HGenerationWitness
    measured_generation_witness: i63.R0HGenerationWitness
    measured_ingress_sha256: str
    measured_decode_step_count: int
    board_authoritative: bool
    evidence_level: str
    control: bool
    physical_materialize_count: int
    logical_terminal_count: int
    resident_invoke_count: int
    seed_host_append_count: int
    resident_append_count: int
    kv_capacity: int
    all_resources_released: bool
    live_allocations_after_request: int
    guard_opened_at: int
    guard_closed_at: int
    adb_in_window: int
    same_session: bool
    runner_close_count: int


def validate_r0h_measured_child_bridge_result(value: object) -> bool:
    try:
        if (
            type(value) is not R0HMeasuredChildBridgeResult
            or tuple(value.__dataclass_fields__) != RESULT_FIELDS
            or i59.validate_r0h_coarse_boundary_diagnostic(value.artifact)
            is not True
            or i76.validate_r0o_exact_generation_diagnostic_envelope(
                value.exact_generation_diagnostic_envelope
            )
            is not True
            or i77.validate_r0p_full_generation_request_result_receipt(
                value.full_generation_request_result_receipt
            )
            is not True
            or value.full_generation_request_result_receipt[
                "exact_generation_diagnostic_envelope"
            ]
            != value.exact_generation_diagnostic_envelope
            or value.exact_generation_diagnostic_envelope[
                "coarse_boundary_diagnostic"
            ]
            != value.artifact
            or value.artifact["claims"]
            != {
                "root_cause_claimed": False,
                "release_claimed": False,
                "board_claimed": False,
            }
            or value.artifact["release_blocked"] is not True
            or i63.validate_generation_witness(
                value.oracle_a_generation_witness
            )
            is not True
            or i63.validate_generation_witness(
                value.oracle_b_generation_witness
            )
            is not True
            or i63.validate_generation_witness(
                value.measured_generation_witness
            )
            is not True
            or value.oracle_a_generation_witness
            != value.oracle_b_generation_witness
            or value.oracle_a_generation_witness
            != value.measured_generation_witness
            or type(value.measured_ingress_sha256) is not str
            or i59.SHA256_RE.fullmatch(value.measured_ingress_sha256) is None
        ):
            return False
        exact_ints = (
            value.measured_decode_step_count,
            value.physical_materialize_count,
            value.logical_terminal_count,
            value.resident_invoke_count,
            value.seed_host_append_count,
            value.resident_append_count,
            value.kv_capacity,
            value.live_allocations_after_request,
            value.guard_opened_at,
            value.guard_closed_at,
            value.adb_in_window,
            value.runner_close_count,
        )
        receipt = value.exact_generation_diagnostic_envelope[
            "generation_receipt"
        ]
        full_receipt = value.full_generation_request_result_receipt[
            "full_generation_request_result_receipt"
        ]
        if type(receipt) is not dict or type(full_receipt) is not dict:
            return False
        return (
            all(type(item) is int for item in exact_ints)
            and value.measured_decode_step_count == 1
            and type(value.board_authoritative) is bool
            and value.board_authoritative is True
            and type(value.evidence_level) is str
            and value.evidence_level == "MEASURED"
            and type(value.control) is bool
            and value.control is False
            and value.measured_ingress_sha256
            == value.artifact["pre_ln_resident"]["ingress"][
                "measured_sha256"
            ]
            and value.measured_generation_witness.decode_ingress_sha256s
            == (value.measured_ingress_sha256,)
            and value.measured_generation_witness.terminal_sha256
            == value.artifact["terminal_anchor"]["measured_sha256"]
            and value.physical_materialize_count == 40
            and value.logical_terminal_count == 1
            and value.resident_invoke_count == 433
            and value.seed_host_append_count == 168
            and value.resident_append_count == 24
            and value.kv_capacity == 8
            and type(value.all_resources_released) is bool
            and value.all_resources_released is True
            and value.live_allocations_after_request == 0
            and value.guard_opened_at >= 0
            and value.guard_closed_at > value.guard_opened_at
            and value.adb_in_window == 0
            and type(value.same_session) is bool
            and value.same_session is True
            and value.runner_close_count == 0
            and receipt["oracle_a_generation_witness"]
            == i76._witness_object(value.oracle_a_generation_witness)
            and receipt["oracle_b_generation_witness"]
            == i76._witness_object(value.oracle_b_generation_witness)
            and receipt["measured_generation_witness"]
            == i76._witness_object(value.measured_generation_witness)
            and receipt["board_authoritative"] is value.board_authoritative
            and receipt["evidence_level"] == value.evidence_level
            and receipt["control"] is value.control
            and receipt["same_session"] is value.same_session
            and receipt["measured_decode_step_count"]
            == value.measured_decode_step_count
            and receipt["physical_materialize_count"]
            == value.physical_materialize_count
            and receipt["logical_terminal_count"]
            == value.logical_terminal_count
            and receipt["resident_invoke_count"] == value.resident_invoke_count
            and receipt["seed_host_append_count"]
            == value.seed_host_append_count
            and receipt["resident_append_count"] == value.resident_append_count
            and receipt["kv_capacity"] == value.kv_capacity
            and receipt["all_resources_released"]
            is value.all_resources_released
            and receipt["live_allocations_after_request"]
            == value.live_allocations_after_request
            and receipt["guard_opened_at"] == value.guard_opened_at
            and receipt["guard_closed_at"] == value.guard_closed_at
            and receipt["adb_in_window"] == value.adb_in_window
            and receipt["runner_close_count"] == value.runner_close_count
            and receipt["root_cause_claimed"]
            is value.artifact["claims"]["root_cause_claimed"]
            and receipt["release_claimed"]
            is value.artifact["claims"]["release_claimed"]
            and receipt["board_claimed"]
            is value.artifact["claims"]["board_claimed"]
            and receipt["release_blocked"] is value.artifact["release_blocked"]
            and full_receipt["prompt_token_ids"]
            == list(i77.EXPECTED_PROMPT_TOKEN_IDS)
            and full_receipt["generated_token_ids"]
            == list(value.measured_generation_witness.generated_token_ids)
            and full_receipt["all_token_ids"]
            == full_receipt["prompt_token_ids"]
            + full_receipt["generated_token_ids"]
            and full_receipt["max_new_tokens"] == 2
            and full_receipt["eos_token_id"] is None
            and full_receipt["finish_reason"] == "max_new_tokens"
            and full_receipt["canonical_prefix_seeded"] is True
            and full_receipt[
                "canonical_prefix_host_to_resident_row_count"
            ]
            == value.seed_host_append_count
            and full_receipt["resident_decode_token_step_count"]
            == value.measured_decode_step_count
            and full_receipt[
                "resident_decode_terminal_materialization_count"
            ]
            == value.logical_terminal_count
            and full_receipt["decode_ingress_sha256s"]
            == list(value.measured_generation_witness.decode_ingress_sha256s)
            and full_receipt["selection_logits_sha256s"]
            == list(value.measured_generation_witness.selection_logits_sha256s)
            and full_receipt["imported_final_hidden_sha256"]
            == value.measured_generation_witness.imported_final_hidden_sha256
            and full_receipt["terminal_sha256"]
            == value.measured_generation_witness.terminal_sha256
            and full_receipt["board_authoritative"]
            is value.board_authoritative
            and full_receipt["device_execution_claimed"] is False
            and full_receipt["high_performance"] is False
            and full_receipt["product_route_eligible"] is False
            and full_receipt["default_route_eligible"] is False
            and full_receipt["evidence_level"] == value.evidence_level
            and full_receipt["control"] is value.control
            and full_receipt["physical_materialize_count"]
            == value.physical_materialize_count
            and full_receipt["resident_invoke_count"]
            == value.resident_invoke_count
            and full_receipt["seed_host_append_count"]
            == value.seed_host_append_count
            and full_receipt["resident_append_count"]
            == value.resident_append_count
            and full_receipt["kv_capacity"] == value.kv_capacity
            and full_receipt["all_resources_released"]
            is value.all_resources_released
            and full_receipt["live_allocations_after_request"]
            == value.live_allocations_after_request
            and full_receipt["guard_opened_at"] == value.guard_opened_at
            and full_receipt["guard_closed_at"] == value.guard_closed_at
            and full_receipt["adb_in_window"] == value.adb_in_window
            and full_receipt["same_session"] is value.same_session
            and full_receipt["runner_close_count"] == value.runner_close_count
            and full_receipt["root_cause_claimed"]
            is value.artifact["claims"]["root_cause_claimed"]
            and full_receipt["release_claimed"]
            is value.artifact["claims"]["release_claimed"]
            and full_receipt["board_claimed"]
            is value.artifact["claims"]["board_claimed"]
            and full_receipt["release_blocked"]
            is value.artifact["release_blocked"]
        )
    except BaseException:
        return False


def _handoff_guard(
    model: generation.ResidentGPT2Q8GenerationModel,
    state: canonical_prefix.ExperimentalCanonicalPrefixState,
    oracle: i63.DualReferenceOracleCaptureResult,
) -> str:
    provenance = model.assets.provenance
    exact_model, exact_state, prompt = i63._validate_model_and_state(
        model,
        state,
    )
    _snapshot, derived_ingress_sha256 = i63._ingress_snapshot(
        exact_model,
        exact_state,
        prompt,
    )
    oracle_pre_ln_a = _require_pre_ln_capture(
        oracle.oracle_a_package.pre_ln_resident
    )
    oracle_pre_ln_b = _require_pre_ln_capture(
        oracle.oracle_b_package.pre_ln_resident
    )
    values = (
        provenance.model_id,
        provenance.model_state_sha256,
        provenance.manifest_sha256,
        provenance.quantization_contract_id,
        i63._state_guard(state),
        derived_ingress_sha256,
        *(item.sha256 for item in oracle.oracle_a_package.manifest),
        oracle_pre_ln_a.capture_point,
        oracle_pre_ln_a.ingress_sha256,
        oracle_pre_ln_a.gamma_sha256,
        oracle_pre_ln_a.beta_sha256,
        oracle.oracle_a_package.terminal_sha256,
        *(item.sha256 for item in oracle.oracle_b_package.manifest),
        oracle_pre_ln_b.capture_point,
        oracle_pre_ln_b.ingress_sha256,
        oracle_pre_ln_b.gamma_sha256,
        oracle_pre_ln_b.beta_sha256,
        oracle.oracle_b_package.terminal_sha256,
        repr(oracle.arm_a_generation_witness.generated_token_ids),
        repr(oracle.arm_a_generation_witness.selection_logits_sha256s),
        oracle.arm_a_generation_witness.imported_final_hidden_sha256,
        repr(oracle.arm_a_generation_witness.decode_ingress_sha256s),
        oracle.arm_a_generation_witness.terminal_sha256,
        repr(oracle.arm_b_generation_witness.generated_token_ids),
        repr(oracle.arm_b_generation_witness.selection_logits_sha256s),
        oracle.arm_b_generation_witness.imported_final_hidden_sha256,
        repr(oracle.arm_b_generation_witness.decode_ingress_sha256s),
        oracle.arm_b_generation_witness.terminal_sha256,
        oracle.ingress_sha256,
        oracle.layer0_ln1_gamma_sha256,
        oracle.layer0_ln1_beta_sha256,
    )
    if any(type(value) is not str for value in values):
        raise ValueError("handoff provenance")
    digest = hashlib.sha256()
    for value in values:
        encoded = value.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return digest.hexdigest()


def _require_pre_ln_capture(
    value: object,
) -> i60.PreLNResidentDigestCapture:
    if (
        type(value) is not i60.PreLNResidentDigestCapture
        or i60.validate_pre_ln_resident_digest_capture(value) is not True
        or value.capture_point != i60.PRE_LN_CAPTURE_POINT
        or value.capture_point != i59.PRE_LN_CAPTURE_POINT
    ):
        raise ValueError("pre-LN capture contract")
    return value


def _to_i59_pre_ln(value: object) -> i59.PreLNResidentDigests:
    capture = _require_pre_ln_capture(value)
    return i59.PreLNResidentDigests(
        ingress_sha256=capture.ingress_sha256,
        gamma_sha256=capture.gamma_sha256,
        beta_sha256=capture.beta_sha256,
    )


def _to_i59_native_order_tap_a(
    value: object,
) -> i59.NativeOrderTapAAttribution:
    if i61._validate_native_order_tap_a_comparison(value) is not True:
        raise ValueError("native-order Tap A contract")
    assert type(value) is i61._NativeOrderTapAComparison
    host = value.host_to_strict
    strict = value.strict_to_measured
    if (
        type(host) is not i61._ScalarFB7Comparison
        or type(strict) is not i61._ScalarFB7Comparison
    ):
        raise ValueError("native-order F-B7 contract")
    converted = i59.NativeOrderTapAAttribution(
        capture_point=i59.NATIVE_ORDER_CAPTURE_POINT,
        evidence_level=i59.PRE_LN_EVIDENCE_LEVEL,
        same_session=True,
        ingress_sha256=value.ingress_sha256,
        gamma_sha256=value.gamma_sha256,
        beta_sha256=value.beta_sha256,
        host_to_strict=i59.NativeOrderHostToStrict(
            reference_sha256=host.reference_sha256,
            observed_sha256=host.observed_sha256,
            max_abs=host.max_abs,
            max_rel=host.max_rel,
            bitwise_diff_count=host.bitwise_diff_count,
            reference_zero_observed_nonzero_count=(
                host.reference_zero_observed_nonzero_count
            ),
            atol=host.atol,
            rtol=host.rtol,
            within_tolerance=host.within_tolerance,
        ),
        strict_to_measured=i59.NativeOrderStrictToMeasured(
            reference_sha256=strict.reference_sha256,
            observed_sha256=strict.observed_sha256,
            exact=strict.exact,
            max_abs=strict.max_abs,
            max_rel=strict.max_rel,
            bitwise_diff_count=strict.bitwise_diff_count,
            reference_zero_observed_nonzero_count=(
                strict.reference_zero_observed_nonzero_count
            ),
            atol=strict.atol,
            rtol=strict.rtol,
            within_tolerance=strict.within_tolerance,
        ),
        classification=value.classification,
    )
    if i59.validate_native_order_tap_a_attribution(converted) is not True:
        raise ValueError("native-order durable contract")
    return converted


def validate_r0h_measured_child_host_handoff(value: object) -> bool:
    try:
        if (
            type(value) is not R0HMeasuredChildHostHandoff
            or type(value.model)
            is not generation.ResidentGPT2Q8GenerationModel
            or type(value.state)
            is not canonical_prefix.ExperimentalCanonicalPrefixState
            or i63.validate_dual_reference_result(value.oracle) is not True
            or type(value.provenance_guard) is not str
            or i59.SHA256_RE.fullmatch(value.provenance_guard) is None
            or _handoff_guard(value.model, value.state, value.oracle)
            != value.provenance_guard
        ):
            return False
        oracle_pre_ln_a = _require_pre_ln_capture(
            value.oracle.oracle_a_package.pre_ln_resident
        )
        oracle_pre_ln_b = _require_pre_ln_capture(
            value.oracle.oracle_b_package.pre_ln_resident
        )
        exact_model, exact_state, prompt = i63._validate_model_and_state(
            value.model,
            value.state,
        )
        ingress_snapshot, ingress_sha256 = i63._ingress_snapshot(
            exact_model,
            exact_state,
            prompt,
        )
        return (
            len(ingress_snapshot) == i60.PAYLOAD_NBYTES
            and ingress_sha256 == value.oracle.ingress_sha256
            and oracle_pre_ln_a == oracle_pre_ln_b
            and oracle_pre_ln_a.ingress_sha256 == value.oracle.ingress_sha256
            and oracle_pre_ln_a.gamma_sha256
            == value.oracle.layer0_ln1_gamma_sha256
            and oracle_pre_ln_a.beta_sha256
            == value.oracle.layer0_ln1_beta_sha256
        )
    except BaseException:
        return False


def _validate_generation_and_receipt(
    handoff: R0HMeasuredChildHostHandoff,
    generation_result: object,
    receipt: object,
) -> bool:
    return not _generation_receipt_failure_names(
        handoff,
        generation_result,
        receipt,
    )


def _generation_receipt_failure_names(
    handoff: R0HMeasuredChildHostHandoff,
    generation_result: object,
    receipt: object,
) -> tuple[str, ...]:
    try:
        if type(generation_result) is not generation.ExperimentalCanonicalPrefixGenerationResult:
            return ("generation_result_shape",)
        if type(receipt) is not measured_q8.MeasuredR0Receipt:
            return ("receipt_shape",)
        expected_final_hidden = generation._sha256_fp32_c_little_endian(
            handoff.state.final_hidden,
            path="handoff.state.final_hidden",
        )

        def exact_pairs(value: object, expected: dict[str, int]) -> bool:
            return bool(
                type(value) is tuple
                and all(
                    type(pair) is tuple
                    and len(pair) == 2
                    and type(pair[0]) is str
                    and type(pair[1]) is int
                    for pair in value
                )
                and value == tuple(sorted(expected.items()))
            )

        generated_token_present = bool(
            type(generation_result.generated_token_ids) is tuple
            and len(generation_result.generated_token_ids) > 0
        )
        checks = (
            (
                "prompt_tokens",
                generation_result.prompt_token_ids
                == handoff.state.prompt_token_ids
                == measured_q8.R0_EXPECTED_PROMPT_TOKEN_IDS,
            ),
            (
                "generation_result_shape",
                generation_result.max_new_tokens == 2
                and generation_result.eos_token_id is None,
            ),
            (
                "canonical_prefix_seeded",
                generation_result.canonical_prefix_seeded is True,
            ),
            (
                "generation_seed_rows",
                generation_result.canonical_prefix_host_to_resident_row_count
                == 2
                * generation.GPT2_LAYER_COUNT
                * len(handoff.state.prompt_token_ids),
            ),
            (
                "resident_decode_steps",
                generation_result.resident_decode_token_step_count == 1,
            ),
            (
                "terminal_materializations",
                generation_result
                .resident_decode_terminal_materialization_count
                == 1,
            ),
            (
                "live_input_drift",
                generation_result.decode_ingress_sha256s
                == (handoff.oracle.ingress_sha256,)
                and generation_result.imported_final_hidden_sha256
                == expected_final_hidden,
            ),
            (
                "receipt_header",
                receipt.schema == measured_q8.R0_SCHEMA
                and type(receipt.board_authoritative) is bool
                and receipt.evidence_level
                == (
                    "MEASURED"
                    if receipt.board_authoritative
                    else "STRUCTURAL"
                )
                and receipt.control is False,
            ),
            (
                "seed_host_append_count",
                receipt.seed_host_append_count
                == measured_q8.R0_EXPECTED_SEED_HOST_APPENDS,
            ),
            (
                "resident_append_count",
                receipt.resident_append_count
                == measured_q8.R0_EXPECTED_RESIDENT_APPENDS,
            ),
            ("decode_ingress_count", receipt.decode_ingress_count == 1),
            ("materialize_count", receipt.materialize_count == 40),
            ("legacy_invoke_count", receipt.legacy_invoke_count == 0),
            (
                "kv_capacity",
                receipt.kv_capacity == len(handoff.state.prompt_token_ids) + 1,
            ),
            (
                "stage_resource_counts",
                exact_pairs(
                    receipt.stage_resource_ref_counts,
                    measured_q8.R0_EXPECTED_STAGE_RESOURCE_REFS,
                )
                and exact_pairs(
                    receipt.stage_arena_allocation_counts,
                    measured_q8.R0_EXPECTED_STAGE_ARENA_ALLOCS,
                )
                and sum(
                    pair[1]
                    for pair in receipt.stage_arena_allocation_counts
                    if type(pair) is tuple
                    and len(pair) == 2
                    and type(pair[1]) is int
                )
                == 39,
            ),
            (
                "kv_transitions",
                measured_q8._kv_transitions_exact(
                    receipt.kv_append_transitions
                )
                is True
                and len(receipt.final_append_positions) == 24
                and set(receipt.final_append_positions)
                == {receipt.kv_capacity},
            ),
            (
                "resources_released",
                receipt.all_tracked_resources_released is True
                and receipt.context_live_allocations_after_request == 0,
            ),
            (
                "guard_bounds",
                type(receipt.guard_opened_at) is int
                and type(receipt.guard_closed_at) is int
                and receipt.guard_closed_at > receipt.guard_opened_at,
            ),
            ("adb_in_window", receipt.adb_in_window == 0),
            ("same_session", receipt.same_session is True),
            (
                "generated_tokens",
                receipt.prompt_token_ids == generation_result.prompt_token_ids
                and receipt.generated_token_ids
                == generation_result.generated_token_ids,
            ),
            (
                "decode_ingress_position",
                receipt.decode_ingress_position
                == len(receipt.prompt_token_ids)
                == measured_q8.R0_EXPECTED_DECODE_INGRESS_POSITION,
            ),
            (
                "decode_ingress_token",
                generated_token_present
                and receipt.decode_ingress_token_id
                == generation_result.generated_token_ids[0]
                == measured_q8.R0_EXPECTED_DECODE_INGRESS_TOKEN_ID,
            ),
            ("generated_token_count", receipt.generated_token_count == 2),
            ("selection_logits_count", receipt.selection_logits_count == 2),
            (
                "generation_seeded",
                receipt.generation_seeded is True,
            ),
            (
                "generation_seed_rows",
                receipt.generation_seed_row_count
                == generation_result.canonical_prefix_host_to_resident_row_count,
            ),
            (
                "generation_decode_steps",
                receipt.generation_decode_step_count == 1,
            ),
            (
                "generation_materializations",
                receipt.generation_materialization_count == 1,
            ),
            ("session_close_exact", receipt.session_close_stats == ()),
            (
                "resident_invoke_count",
                len(receipt.invocations)
                == measured_q8.R0_EXPECTED_TOTAL_INVOKES,
            ),
            (
                "invoke_inventory",
                exact_pairs(
                    receipt.invoke_inventory,
                    measured_q8.R0_EXPECTED_INVOKE_INVENTORY,
                ),
            ),
        )
        failures = [name for name, accepted in checks if accepted is not True]
        try:
            measured_result = measured_q8.MeasuredR0GenerationResult(
                generation_result=generation_result,
                receipt=receipt,
            )
            decision = measured_q8.evaluate_measured_r0(measured_result)
            decision_checks = dict(decision.contract_checks)
            classification_ok = (
                type(decision) is measured_q8.MeasuredR0Decision
                and decision.classification == measured_q8.R0_REJECT
                and {
                    name
                    for name, accepted in decision_checks.items()
                    if accepted is not True
                }
                == {"runner_counts_exact", "session_close_exact"}
            )
        except BaseException:
            classification_ok = False
        if not classification_ok:
            failures.append("classification")
        return tuple(failures)
    except BaseException:
        return ("exception",)


def prepare_r0h_measured_child_bridge(
    model: object,
    state: object,
) -> R0HMeasuredChildHostHandoff:
    try:
        if type(model) is not generation.ResidentGPT2Q8GenerationModel:
            raise TypeError("model type")
        if type(state) is not canonical_prefix.ExperimentalCanonicalPrefixState:
            raise TypeError("state type")
        exact_model, exact_state, prompt = i63._validate_model_and_state(
            model,
            state,
        )
        before = i63._state_guard(state)
        ingress_before = i63._ingress_snapshot(
            exact_model,
            exact_state,
            prompt,
        )
        oracle = i63.capture_dual_reference_oracle(model, state)
        if (
            i63.validate_dual_reference_result(oracle) is not True
            or i63._state_guard(state) != before
            or i63._ingress_snapshot(
                exact_model,
                exact_state,
                prompt,
            )
            != ingress_before
            or oracle.ingress_sha256 != ingress_before[1]
        ):
            raise RuntimeError("host oracle contract")
        handoff = R0HMeasuredChildHostHandoff(
            model=model,
            state=state,
            oracle=oracle,
            provenance_guard=_handoff_guard(model, state, oracle),
        )
        if validate_r0h_measured_child_host_handoff(handoff) is not True:
            raise RuntimeError("host handoff contract")
        return handoff
    except BaseException:
        raise R0HMeasuredChildBridgeRefusedError(REFUSAL) from None


def _run_instrumented_r0h_measured_child_bridge(
    handoff: object,
    measured_runner: object,
    *,
    stage_recorder: object,
) -> R0HMeasuredChildBridgeResult:
    collector: i61.StreamingMaterializationCollector | None = None
    record: object = None
    try:
        if stage_recorder is not None:
            if (
                type(stage_recorder) is not i96.PostOpenStageRecorder
                or tuple(type(stage_recorder).__dataclass_fields__)
                != i96.RECORDER_FIELDS
                or not callable(stage_recorder.record)
            ):
                raise TypeError("stage recorder type")
            record = stage_recorder.record

        def emit(
            stage: str,
            event: str,
            *,
            failing_check: str | None = None,
            error: BaseException | None = None,
            details: tuple[tuple[str, bool | int], ...] = (),
        ) -> None:
            if record is not None and record(
                stage,
                event,
                failing_check=failing_check,
                error=error,
                details=details,
            ) is not True:
                raise RuntimeError("stage recorder refused")

        if validate_r0h_measured_child_host_handoff(handoff) is not True:
            raise TypeError("handoff type")
        assert type(handoff) is R0HMeasuredChildHostHandoff
        if type(measured_runner) is not measured_q8.MeasuredHexagonDeviceRunner:
            raise TypeError("measured runner type")
        exact_model, exact_state, prompt = i63._validate_model_and_state(
            handoff.model,
            handoff.state,
        )
        before_guard = i63._state_guard(exact_state)
        before_ingress = i63._ingress_snapshot(
            exact_model,
            exact_state,
            prompt,
        )
        if (
            _handoff_guard(
                handoff.model,
                handoff.state,
                handoff.oracle,
            )
            != handoff.provenance_guard
            or before_ingress[1] != handoff.oracle.ingress_sha256
        ):
            raise RuntimeError("live handoff drift")

        collector = i61.StreamingMaterializationCollector(
            require_pre_ln=True,
            require_native_order_tap_a=True,
        )
        if type(collector) is not i61.StreamingMaterializationCollector:
            raise TypeError("collector type")
        measured_runner.reset_measurements()
        guard = ChainWindowGuard()
        opened_at = measured_runner.context.request_event_mark()
        guard.open(at_request_id=opened_at)
        emit("generation", "ENTERED")
        try:
            generation_result, measured_package = (
                handoff.model
                .generate_from_experimental_canonical_prefix_with_diagnostic(
                    measured_runner,
                    handoff.state,
                    collector,
                    max_new_tokens=2,
                    eos_token_id=None,
                )
            )
        except BaseException as body_error:
            emit(
                "generation",
                "FAILED",
                failing_check="exception",
                error=body_error,
            )
            try:
                emit("guard_close", "ENTERED")
                guard.close(
                    at_request_id=(
                        measured_runner.context.request_event_mark()
                    )
                )
                emit("guard_close", "PASSED")
            except BaseException as close_error:
                try:
                    emit(
                        "guard_close",
                        "FAILED",
                        failing_check="exception",
                        error=close_error,
                    )
                except BaseException:
                    pass
                raise body_error from close_error
            raise
        emit("generation", "PASSED")
        emit("guard_close", "ENTERED")
        try:
            guard.close(
                at_request_id=measured_runner.context.request_event_mark()
            )
        except BaseException as error:
            emit(
                "guard_close",
                "FAILED",
                failing_check="exception",
                error=error,
            )
            raise
        emit("guard_close", "PASSED")
        emit("live_input_stable", "ENTERED")
        try:
            live_input_stable = bool(
                validate_r0h_measured_child_host_handoff(handoff) is True
                and i63._state_guard(exact_state) == before_guard
                and i63._ingress_snapshot(
                    exact_model,
                    exact_state,
                    prompt,
                )
                == before_ingress
            )
        except BaseException as error:
            emit(
                "live_input_stable",
                "FAILED",
                failing_check="exception",
                error=error,
            )
            raise
        if not live_input_stable:
            emit(
                "live_input_stable",
                "FAILED",
                failing_check="live_input_drift",
            )
            raise RuntimeError("measured live input drift")
        emit("live_input_stable", "PASSED")
        emit("receipt_build", "ENTERED")
        try:
            receipt = measured_runner.build_receipt(generation_result, guard)
        except BaseException as error:
            emit(
                "receipt_build",
                "FAILED",
                failing_check="exception",
                error=error,
            )
            raise
        emit("receipt_build", "PASSED")

        checks = (
            (
                "capture_package_validate",
                "capture_package_invalid",
                lambda: i60.validate_capture_digest_package(measured_package)
                is True,
            ),
            (
                "collector_state_validate",
                "collector_state_not_finalized",
                lambda: collector.state == i61.STATE_FINALIZED,
            ),
            (
                "collector_count_validate",
                "collector_count_nonzero",
                lambda: collector.captured_count == 0,
            ),
            (
                "collector_coordinate_validate",
                "collector_coordinate_present",
                lambda: collector.next_coordinate is None,
            ),
        )
        failed = False
        for stage, failing_check, predicate in checks:
            emit(stage, "ENTERED")
            try:
                accepted = predicate() is True
            except BaseException as error:
                emit(
                    stage,
                    "FAILED",
                    failing_check="exception",
                    error=error,
                )
                raise
            emit(
                stage,
                "PASSED" if accepted else "FAILED",
                failing_check=None if accepted else failing_check,
            )
            failed = failed or not accepted
            if not accepted:
                break
        if failed:
            raise RuntimeError("measured live contract")
        emit("generation_receipt_validate", "ENTERED")
        generation_receipt_failures = _generation_receipt_failure_names(
            handoff,
            generation_result,
            receipt,
        )
        if generation_receipt_failures:
            emit(
                "generation_receipt_validate",
                "FAILED",
                failing_check=generation_receipt_failures[0],
            )
            raise RuntimeError("measured live contract")
        emit("generation_receipt_validate", "PASSED")
        emit("receipt_live_input_stable", "ENTERED")
        try:
            receipt_live_input_stable = bool(
                validate_r0h_measured_child_host_handoff(handoff) is True
                and i63._state_guard(exact_state) == before_guard
                and i63._ingress_snapshot(
                    exact_model,
                    exact_state,
                    prompt,
                )
                == before_ingress
            )
        except BaseException as error:
            emit(
                "receipt_live_input_stable",
                "FAILED",
                failing_check="exception",
                error=error,
            )
            raise
        if not receipt_live_input_stable:
            emit(
                "receipt_live_input_stable",
                "FAILED",
                failing_check="live_input_drift",
            )
            raise RuntimeError("measured receipt changed live input")
        emit("receipt_live_input_stable", "PASSED")

        emit("artifact_compose_validate", "ENTERED")
        try:
            oracle_pre_ln_a = _to_i59_pre_ln(
                handoff.oracle.oracle_a_package.pre_ln_resident
            )
            oracle_pre_ln_b = _to_i59_pre_ln(
                handoff.oracle.oracle_b_package.pre_ln_resident
            )
            measured_pre_ln = _to_i59_pre_ln(measured_package.pre_ln_resident)
            native_order_tap_a = _to_i59_native_order_tap_a(
                collector.native_order_tap_a
            )
            artifact = i59.compose_r0h_coarse_boundary_diagnostic(
                oracle_pre_ln_a=oracle_pre_ln_a,
                oracle_pre_ln_b=oracle_pre_ln_b,
                measured_pre_ln=measured_pre_ln,
                pre_ln_evidence_level=receipt.evidence_level,
                pre_ln_same_session=receipt.same_session,
                native_order_tap_a=native_order_tap_a,
                oracle_a=handoff.oracle.oracle_a_package.manifest,
                oracle_b=handoff.oracle.oracle_b_package.manifest,
                measured=measured_package.manifest,
                oracle_terminal_a_sha256=(
                    handoff.oracle.oracle_a_package.terminal_sha256
                ),
                oracle_terminal_b_sha256=(
                    handoff.oracle.oracle_b_package.terminal_sha256
                ),
                measured_terminal_sha256=measured_package.terminal_sha256,
            )
        except BaseException as error:
            emit(
                "artifact_compose_validate",
                "FAILED",
                failing_check="exception",
                error=error,
            )
            raise
        if i59.validate_r0h_coarse_boundary_diagnostic(artifact) is not True:
            emit(
                "artifact_compose_validate",
                "FAILED",
                failing_check="artifact_invalid",
            )
            raise RuntimeError("measured artifact contract")
        emit("artifact_compose_validate", "PASSED")
        emit("witness_validate", "ENTERED")
        try:
            measured_generation_witness = i63.R0HGenerationWitness(
                generated_token_ids=generation_result.generated_token_ids,
                selection_logits_sha256s=(
                    generation_result.selection_logits_sha256s
                ),
                imported_final_hidden_sha256=(
                    generation_result.imported_final_hidden_sha256
                ),
                decode_ingress_sha256s=(
                    generation_result.decode_ingress_sha256s
                ),
                terminal_sha256=measured_package.terminal_sha256,
            )
        except BaseException as error:
            emit(
                "witness_validate",
                "FAILED",
                failing_check="exception",
                error=error,
            )
            raise
        if (
            i63.validate_generation_witness(measured_generation_witness)
            is not True
            or measured_generation_witness
            != handoff.oracle.arm_a_generation_witness
            or measured_generation_witness
            != handoff.oracle.arm_b_generation_witness
            or measured_generation_witness.imported_final_hidden_sha256
            != generation._sha256_fp32_c_little_endian(
                handoff.state.final_hidden,
                path="handoff.state.final_hidden",
            )
        ):
            emit(
                "witness_validate",
                "FAILED",
                failing_check="witness_invalid",
            )
            raise RuntimeError("measured generation witness contract")
        emit("witness_validate", "PASSED")
        emit("diagnostic_envelope_compose", "ENTERED")
        try:
            exact_generation_diagnostic_envelope = (
                i76.compose_r0o_exact_generation_diagnostic_envelope(
                coarse_boundary_diagnostic=artifact,
                oracle_a_generation_witness=(
                    handoff.oracle.arm_a_generation_witness
                ),
                oracle_b_generation_witness=(
                    handoff.oracle.arm_b_generation_witness
                ),
                measured_generation_witness=measured_generation_witness,
                board_authoritative=receipt.board_authoritative,
                evidence_level=receipt.evidence_level,
                control=receipt.control,
                measured_decode_step_count=(
                    generation_result.resident_decode_token_step_count
                ),
                physical_materialize_count=receipt.materialize_count,
                logical_terminal_count=(
                    generation_result
                    .resident_decode_terminal_materialization_count
                ),
                resident_invoke_count=len(receipt.invocations),
                seed_host_append_count=receipt.seed_host_append_count,
                resident_append_count=receipt.resident_append_count,
                kv_capacity=receipt.kv_capacity,
                all_resources_released=(
                    receipt.all_tracked_resources_released
                ),
                live_allocations_after_request=(
                    receipt.context_live_allocations_after_request
                ),
                guard_opened_at=receipt.guard_opened_at,
                guard_closed_at=receipt.guard_closed_at,
                adb_in_window=receipt.adb_in_window,
                same_session=receipt.same_session,
                runner_close_count=0,
                )
            )
        except BaseException as error:
            emit(
                "diagnostic_envelope_compose",
                "FAILED",
                failing_check="exception",
                error=error,
            )
            raise
        emit("diagnostic_envelope_compose", "PASSED")
        emit("generation_receipt_compose", "ENTERED")
        try:
            full_generation_request_result_receipt = (
                i77.compose_r0p_full_generation_request_result_receipt(
                exact_generation_diagnostic_envelope=(
                    exact_generation_diagnostic_envelope
                ),
                prompt_token_ids=generation_result.prompt_token_ids,
                generated_token_ids=generation_result.generated_token_ids,
                all_token_ids=generation_result.all_token_ids,
                max_new_tokens=generation_result.max_new_tokens,
                eos_token_id=generation_result.eos_token_id,
                finish_reason=generation_result.finish_reason,
                canonical_prefix_seeded=(
                    generation_result.canonical_prefix_seeded
                ),
                canonical_prefix_host_to_resident_row_count=(
                    generation_result
                    .canonical_prefix_host_to_resident_row_count
                ),
                resident_decode_token_step_count=(
                    generation_result.resident_decode_token_step_count
                ),
                resident_decode_terminal_materialization_count=(
                    generation_result
                    .resident_decode_terminal_materialization_count
                ),
                decode_ingress_sha256s=(
                    generation_result.decode_ingress_sha256s
                ),
                selection_logits_sha256s=(
                    generation_result.selection_logits_sha256s
                ),
                imported_final_hidden_sha256=(
                    generation_result.imported_final_hidden_sha256
                ),
                terminal_sha256=measured_package.terminal_sha256,
                high_performance=generation_result.high_performance,
                product_route_eligible=(
                    generation_result.product_route_eligible
                ),
                default_route_eligible=(
                    generation_result.default_route_eligible
                ),
                device_execution_claimed=(
                    generation_result.device_execution_claimed
                ),
                m7_evidence_basis_only=(
                    generation_result.m7_evidence_basis_only
                ),
                m7_current_run_reproduced=(
                    generation_result.m7_current_run_reproduced
                ),
                executor_provenance_verified=(
                    generation_result.executor_provenance_verified
                ),
                canonical_prefix_equivalence_claimed=(
                    generation_result
                    .canonical_prefix_equivalence_claimed
                ),
                orchestration_scope=generation_result.orchestration_scope,
                orchestration_contract_id=(
                    generation_result.orchestration_contract_id
                ),
                )
            )
        except BaseException as error:
            emit(
                "generation_receipt_compose",
                "FAILED",
                failing_check="exception",
                error=error,
            )
            raise
        emit("generation_receipt_compose", "PASSED")
        emit("bridge_result_validate", "ENTERED")
        try:
            result = R0HMeasuredChildBridgeResult(
                artifact=artifact,
            exact_generation_diagnostic_envelope=(
                exact_generation_diagnostic_envelope
            ),
            full_generation_request_result_receipt=(
                full_generation_request_result_receipt
            ),
            oracle_a_generation_witness=(
                handoff.oracle.arm_a_generation_witness
            ),
            oracle_b_generation_witness=(
                handoff.oracle.arm_b_generation_witness
            ),
            measured_generation_witness=measured_generation_witness,
            measured_ingress_sha256=measured_pre_ln.ingress_sha256,
            measured_decode_step_count=(
                generation_result.resident_decode_token_step_count
            ),
            board_authoritative=receipt.board_authoritative,
            evidence_level=receipt.evidence_level,
            control=receipt.control,
            physical_materialize_count=receipt.materialize_count,
            logical_terminal_count=(
                generation_result.resident_decode_terminal_materialization_count
            ),
            resident_invoke_count=len(receipt.invocations),
            seed_host_append_count=receipt.seed_host_append_count,
            resident_append_count=receipt.resident_append_count,
            kv_capacity=receipt.kv_capacity,
            all_resources_released=receipt.all_tracked_resources_released,
            live_allocations_after_request=(
                receipt.context_live_allocations_after_request
            ),
            guard_opened_at=receipt.guard_opened_at,
            guard_closed_at=receipt.guard_closed_at,
            adb_in_window=receipt.adb_in_window,
            same_session=receipt.same_session,
                runner_close_count=0,
            )
            result_valid = (
                validate_r0h_measured_child_bridge_result(result) is True
            )
        except BaseException as error:
            emit(
                "bridge_result_validate",
                "FAILED",
                failing_check="exception",
                error=error,
            )
            raise
        if not result_valid:
            emit(
                "bridge_result_validate",
                "FAILED",
                failing_check="validator_false",
            )
            raise RuntimeError("measured result contract")
        emit("bridge_result_validate", "PASSED")
        del (
            collector,
            measured_runner,
            generation_result,
            measured_package,
            receipt,
            guard,
        )
        return result
    except BaseException:
        if type(collector) is i61.StreamingMaterializationCollector:
            try:
                collector.abort()
            except BaseException:
                pass
        raise R0HMeasuredChildBridgeRefusedError(REFUSAL) from None


def run_r0h_measured_child_bridge(
    handoff: object,
    measured_runner: object,
) -> R0HMeasuredChildBridgeResult:
    """Run the stable two-argument bridge without post-open instrumentation."""

    return _run_instrumented_r0h_measured_child_bridge(
        handoff,
        measured_runner,
        stage_recorder=None,
    )


def build_injected_instrumented_r0h_measured_child_bridge(
    *,
    measured_bridge: object,
    stage_recorder: object,
) -> object:
    """Bind one recorder while preserving the bridge's two-argument ABI."""

    try:
        if (
            measured_bridge is not run_r0h_measured_child_bridge
            or type(stage_recorder) is not i96.PostOpenStageRecorder
            or tuple(type(stage_recorder).__dataclass_fields__)
            != i96.RECORDER_FIELDS
            or not callable(stage_recorder.record)
        ):
            raise TypeError
        recorder = stage_recorder

        def run(
            handoff: object,
            measured_runner: object,
        ) -> R0HMeasuredChildBridgeResult:
            return _run_instrumented_r0h_measured_child_bridge(
                handoff,
                measured_runner,
                stage_recorder=recorder,
            )

        return run
    except BaseException:
        raise R0HMeasuredChildBridgeRefusedError(REFUSAL) from None
