"""Pure contracts for the full-16 live in-memory measured bridge."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import re
from typing import Any, Final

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
from test import qualcomm_e2e_m11_i65_r0h_measured_child_bridge as i65
from test import (
    qualcomm_e2e_m11_i79_r0r_full16_unverified_generation_witness as i79,
)
from test import qualcomm_e2e_m11_i96_r0z_post_open_telemetry as i96


REFUSAL: Final = "I81_R0T_FULL16_LIVE_IN_MEMORY_BRIDGE_REFUSED"
PACKAGE_SCHEMA: Final = "i81-r0t-first-decode-diagnostic-package-projection-v1"
PACKAGE_DOMAIN: Final = b"helion.qualcomm.e2e.m11.i81.r0t.first-decode-package.v1"
RESULT_FIELDS: Final = (
    "full16_unverified_generation_witness",
    "first_decode_diagnostic_package",
    "first_decode_oracle_consensus_package_sha256",
    "first_decode_measured_package_sha256",
    "board_authoritative",
    "evidence_level",
    "control",
    "physical_materialize_count",
    "resident_invoke_count",
    "resident_invoke_inventory",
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
_DIGEST_FIELDS: Final = (
    "layer",
    "tap",
    "boundary",
    "shape",
    "dtype",
    "byte_order",
    "layout",
    "sha256",
)
_PRE_LN_FIELDS: Final = (
    "capture_point",
    "ingress_sha256",
    "gamma_sha256",
    "beta_sha256",
)
_LOWER_SHA256 = re.compile(r"^[0-9a-f]{64}$")
EXPECTED_FULL15_INVENTORY: Final = (
    ("f_a3_bias_add_f32", 720),
    ("f_a3_q8_projection_m1", 180),
    ("f_a4_cproj_q8_projection_m1", 180),
    ("f_a4_gelu_new_f32", 180),
    ("f_a4_requant_u8", 180),
    ("f_a4_residual_add_f32", 360),
    ("f_a5_attn_cproj_q8_projection_m1", 180),
    ("f_a5_c_attn_q8_projection_m1", 180),
    ("f_a5_ctx_requant_u8", 180),
    ("f_a5_kv_append_read", 528),
    ("f_a5_qk_scaled", 180),
    ("f_a5_softmax_causal_f32", 180),
    ("f_a5_v_aggregate", 180),
    ("f_a6_layernorm_f32", 375),
    ("f_a6_ln_requant_u8", 360),
)
EXPECTED_STAGE_RESOURCE_REF_COUNTS: Final = (
    ("key_slabs", 12),
    ("layer_norms", 25),
    ("value_slabs", 12),
    ("weights", 48),
)
EXPECTED_STAGE_ARENA_ALLOCATION_COUNTS: Final = (
    ("key_slabs", 1),
    ("layer_norms", 1),
    ("value_slabs", 1),
    ("weights", 36),
)


class Full16LiveInMemoryBridgeRefusedError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class Full16LiveInMemoryBridgeResult:
    full16_unverified_generation_witness: dict[str, Any]
    first_decode_diagnostic_package: i60.CaptureDigestPackage
    first_decode_oracle_consensus_package_sha256: str
    first_decode_measured_package_sha256: str
    board_authoritative: bool
    evidence_level: str
    control: bool
    physical_materialize_count: int
    resident_invoke_count: int
    resident_invoke_inventory: tuple[tuple[str, int], ...]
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


def _refuse() -> None:
    raise Full16LiveInMemoryBridgeRefusedError(REFUSAL) from None


def _package_projection(package: Any) -> dict[str, Any]:
    try:
        if (
            type(package) is not i60.CaptureDigestPackage
            or tuple(type(package).__dataclass_fields__)
            != ("manifest", "terminal_sha256", "pre_ln_resident")
            or i60.validate_capture_digest_package(package) is not True
            or type(package.manifest) is not tuple
            or package.pre_ln_resident is None
            or type(package.pre_ln_resident) is not i60.PreLNResidentDigestCapture
            or tuple(type(package.pre_ln_resident).__dataclass_fields__)
            != _PRE_LN_FIELDS
        ):
            _refuse()
        manifest: list[dict[str, Any]] = []
        for digest in package.manifest:
            if (
                type(digest) is not i59.CoarseBoundaryDigest
                or tuple(type(digest).__dataclass_fields__) != _DIGEST_FIELDS
                or type(digest.layer) is not int
                or type(digest.tap) is not str
                or type(digest.boundary) is not str
                or type(digest.shape) is not tuple
                or len(digest.shape) != 2
                or not all(type(item) is int for item in digest.shape)
                or type(digest.dtype) is not str
                or type(digest.byte_order) is not str
                or type(digest.layout) is not str
                or type(digest.sha256) is not str
            ):
                _refuse()
            manifest.append(
                {
                    "layer": digest.layer,
                    "tap": digest.tap,
                    "boundary": digest.boundary,
                    "shape": list(digest.shape),
                    "dtype": digest.dtype,
                    "byte_order": digest.byte_order,
                    "layout": digest.layout,
                    "sha256": digest.sha256,
                }
            )
        pre_ln = package.pre_ln_resident
        assert type(pre_ln) is i60.PreLNResidentDigestCapture
        return {
            "schema": PACKAGE_SCHEMA,
            "manifest": manifest,
            "terminal_sha256": package.terminal_sha256,
            "pre_ln_resident": {
                "capture_point": pre_ln.capture_point,
                "ingress_sha256": pre_ln.ingress_sha256,
                "gamma_sha256": pre_ln.gamma_sha256,
                "beta_sha256": pre_ln.beta_sha256,
            },
        }
    except Full16LiveInMemoryBridgeRefusedError:
        raise
    except BaseException:
        _refuse()


def canonical_first_decode_diagnostic_package(package: Any) -> bytes:
    projection = _package_projection(package)
    try:
        return json.dumps(
            projection,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("ascii") + b"\n"
    except BaseException:
        _refuse()


def first_decode_diagnostic_package_sha256(package: Any) -> str:
    canonical = canonical_first_decode_diagnostic_package(package)
    return hashlib.sha256(PACKAGE_DOMAIN + b"\x00" + canonical).hexdigest()


def validate_full16_live_in_memory_bridge_result(value: Any) -> bool:
    try:
        if (
            type(value) is not Full16LiveInMemoryBridgeResult
            or tuple(type(value).__dataclass_fields__) != RESULT_FIELDS
            or i79.validate_full16_unverified_generation_witness(
                value.full16_unverified_generation_witness
            )
            is not True
            or i60.validate_capture_digest_package(
                value.first_decode_diagnostic_package
            )
            is not True
        ):
            return False
        measured_digest = first_decode_diagnostic_package_sha256(
            value.first_decode_diagnostic_package
        )
        if (
            type(value.first_decode_oracle_consensus_package_sha256) is not str
            or _LOWER_SHA256.fullmatch(
                value.first_decode_oracle_consensus_package_sha256
            )
            is None
            or type(value.first_decode_measured_package_sha256) is not str
            or _LOWER_SHA256.fullmatch(
                value.first_decode_measured_package_sha256
            )
            is None
            or value.first_decode_oracle_consensus_package_sha256
            != value.first_decode_measured_package_sha256
            or value.first_decode_measured_package_sha256 != measured_digest
            or value.board_authoritative is not True
            or type(value.evidence_level) is not str
            or value.evidence_level != "MEASURED"
            or value.control is not False
        ):
            return False
        return (
            type(value.physical_materialize_count) is int
            and value.physical_materialize_count == 54
            and type(value.resident_invoke_count) is int
            and value.resident_invoke_count == 4143
            and type(value.resident_invoke_inventory) is tuple
            and value.resident_invoke_inventory == EXPECTED_FULL15_INVENTORY
            and all(
                type(item) is tuple
                and len(item) == 2
                and type(item[0]) is str
                and type(item[1]) is int
                for item in value.resident_invoke_inventory
            )
            and sum(
                count for _kernel, count in value.resident_invoke_inventory
            )
            == value.resident_invoke_count
            and type(value.seed_host_append_count) is int
            and value.seed_host_append_count == 168
            and type(value.resident_append_count) is int
            and value.resident_append_count == 360
            and type(value.kv_capacity) is int
            and value.kv_capacity == 22
            and
            value.all_resources_released is True
            and type(value.live_allocations_after_request) is int
            and value.live_allocations_after_request == 0
            and type(value.guard_opened_at) is int
            and value.guard_opened_at >= 0
            and type(value.guard_closed_at) is int
            and value.guard_closed_at > value.guard_opened_at
            and type(value.adb_in_window) is int
            and value.adb_in_window == 0
            and value.same_session is True
            and type(value.runner_close_count) is int
            and value.runner_close_count == 0
        )
    except BaseException:
        return False


def _result_matches_oracle_prefix(
    result: Any,
    oracle: i63.DualReferenceOracleCaptureResult,
) -> bool:
    try:
        arm_a = oracle.arm_a_generation_witness
        arm_b = oracle.arm_b_generation_witness
        return (
            type(result)
            is generation.ExperimentalCanonicalPrefixGenerationResult
            and i63.validate_generation_witness(arm_a) is True
            and arm_a == arm_b
            and result.generated_token_ids[:2] == arm_a.generated_token_ids
            and result.selection_logits_sha256s[:2]
            == arm_a.selection_logits_sha256s
            and result.decode_ingress_sha256s[:1]
            == arm_a.decode_ingress_sha256s
            and result.imported_final_hidden_sha256
            == arm_a.imported_final_hidden_sha256
        )
    except BaseException:
        return False


def _valid_identity(value: Any) -> bool:
    try:
        return (
            type(value) is measured_q8.MeasuredResidentIdentity
            and type(value.storage_label) is str
            and bool(value.storage_label)
            and type(value.generation) is int
            and value.generation >= 1
            and type(value.byte_offset) is int
            and value.byte_offset >= 0
            and type(value.span) is int
            and value.span > 0
        )
    except BaseException:
        return False


def _valid_measured_invocations(value: Any) -> bool:
    try:
        return (
            type(value) is tuple
            and len(value) == 4143
            and all(
                type(item) is measured_q8.MeasuredResidentInvocation
                and type(item.kernel_id) is str
                and item.kernel_id
                and type(item.requested_mode) is int
                and item.requested_mode
                == measured_q8.resident_abi.resident_mode_for(item.kernel_id)
                and type(item.reply_mode) is int
                and item.reply_mode == item.requested_mode
                and type(item.rpc_rc) is int
                and item.rpc_rc == 0
                and type(item.abi_path) is str
                and item.abi_path == measured_q8.ABI_PATH_BOARD
                and type(item.canary_ok) is int
                and item.canary_ok == 1
                and type(item.mapping) is str
                and item.mapping == "hit"
                and type(item.mapping_status) is int
                and item.mapping_status == measured_q8.resident_abi.HEX_OK
                and type(item.evidence_rc) is int
                and item.evidence_rc == 0
                and type(item.evidence_abi_version) is int
                and item.evidence_abi_version
                == measured_q8.resident_abi.RESIDENT_ENTRY_ABI_VERSION
                and type(item.evidence_magic) is int
                and item.evidence_magic
                == measured_q8.resident_abi.RESIDENT_EVIDENCE_ABI_TAG
                and item.evidence_level == "MEASURED"
                and type(item.evidence_level) is str
                and item.board_authoritative is True
                and item.dsp_evidence_verified is True
                and item.mode_binding_valid is True
                and item.session_identity_present is True
                and type(item.session_label) is str
                and bool(item.session_label)
                and type(item.inputs) is tuple
                and bool(item.inputs)
                and type(item.n_inputs) is int
                and item.n_inputs == len(item.inputs)
                and type(item.n_operands) is int
                and item.n_operands == len(item.inputs) + 1
                and all(
                    _valid_identity(identity) is True
                    for identity in item.inputs
                )
                and _valid_identity(item.output) is True
                and type(item.resident_invokes) is int
                and item.resident_invokes == index
                and (
                    item.kernel_id != "f_a5_kv_append_read"
                    or item.inputs[0] == item.output
                )
                for index, item in enumerate(value, 1)
            )
            and tuple(sorted(Counter(item.kernel_id for item in value).items()))
            == EXPECTED_FULL15_INVENTORY
            and len({item.session_label for item in value}) == 1
        )
    except BaseException:
        return False


def _valid_stage_counts(resource_counts: Any, arena_counts: Any) -> bool:
    try:
        return (
            type(resource_counts) is tuple
            and resource_counts == EXPECTED_STAGE_RESOURCE_REF_COUNTS
            and type(arena_counts) is tuple
            and arena_counts == EXPECTED_STAGE_ARENA_ALLOCATION_COUNTS
            and all(
                type(item) is tuple
                and len(item) == 2
                and type(item[0]) is str
                and type(item[1]) is int
                for item in (*resource_counts, *arena_counts)
            )
            and sum(count for _name, count in arena_counts) == 39
        )
    except BaseException:
        return False


def _valid_kv_receipt_shape(transitions: Any, final_positions: Any) -> bool:
    try:
        return (
            type(transitions) is tuple
            and len(transitions) == 528
            and all(
                type(item) is measured_q8.MeasuredKVAppendTransition
                and type(item.slab_label) is str
                and type(item.kind) is str
                and type(item.before) is int
                and type(item.after) is int
                for item in transitions
            )
            and type(final_positions) is tuple
            and final_positions == (22,) * 24
            and all(type(position) is int for position in final_positions)
        )
    except BaseException:
        return False


def _valid_receipt_header(value: Any) -> bool:
    try:
        return (
            type(value) is measured_q8.MeasuredR0Receipt
            and type(value.schema) is str
            and value.schema == measured_q8.R0_SCHEMA
            and value.board_authoritative is True
            and type(value.evidence_level) is str
            and value.evidence_level == "MEASURED"
            and value.control is False
        )
    except BaseException:
        return False


def run_full16_live_in_memory_bridge(
    handoff: Any,
    measured_runner: Any,
) -> Full16LiveInMemoryBridgeResult:
    collector: i61.StreamingMaterializationCollector | None = None
    guard: ChainWindowGuard | None = None
    try:
        if (
            type(handoff) is not i65.R0HMeasuredChildHostHandoff
            or i65.validate_r0h_measured_child_host_handoff(handoff) is not True
            or type(measured_runner) is not measured_q8.MeasuredHexagonDeviceRunner
        ):
            _refuse()
        exact_model, exact_state, prompt = i63._validate_model_and_state(
            handoff.model,
            handoff.state,
        )
        state_before = i63._state_guard(exact_state)
        ingress_before = i63._ingress_snapshot(exact_model, exact_state, prompt)
        oracle = handoff.oracle
        if (
            i63.validate_dual_reference_result(oracle) is not True
            or oracle.oracle_a_package != oracle.oracle_b_package
        ):
            _refuse()
        consensus_sha = first_decode_diagnostic_package_sha256(
            oracle.oracle_a_package
        )
        collector = i61.StreamingMaterializationCollector(require_pre_ln=True)
        measured_runner.reset_measurements()
        guard = ChainWindowGuard()
        guard.open(
            at_request_id=measured_runner.context.request_event_mark()
        )
        try:
            generation_result, measured_package = (
                handoff.model
                .generate_from_experimental_canonical_prefix_with_first_decode_diagnostic(
                    measured_runner,
                    handoff.state,
                    collector,
                    max_new_tokens=16,
                    eos_token_id=None,
                )
            )
        except BaseException as body_error:
            try:
                guard.close(
                    at_request_id=(
                        measured_runner.context.request_event_mark()
                    )
                )
            except BaseException as close_error:
                raise body_error from close_error
            raise
        guard.close(
            at_request_id=measured_runner.context.request_event_mark()
        )
        if (
            i65.validate_r0h_measured_child_host_handoff(handoff) is not True
            or i63._state_guard(exact_state) != state_before
            or i63._ingress_snapshot(exact_model, exact_state, prompt)
            != ingress_before
            or _result_matches_oracle_prefix(generation_result, oracle)
            is not True
            or measured_package != oracle.oracle_a_package
        ):
            _refuse()
        measured_sha = first_decode_diagnostic_package_sha256(
            measured_package
        )
        if measured_sha != consensus_sha:
            _refuse()
        receipt = measured_runner.build_receipt(generation_result, guard)
        if (
            _valid_receipt_header(receipt) is not True
            or receipt.materialize_count != 54
            or receipt.seed_host_append_count != 168
            or receipt.resident_append_count != 360
            or receipt.kv_capacity != 22
            or receipt.decode_ingress_count != 15
            or receipt.legacy_invoke_count != 0
            or len(receipt.invocations) != 4143
            or _valid_measured_invocations(receipt.invocations) is not True
            or receipt.invoke_inventory != EXPECTED_FULL15_INVENTORY
            or receipt.prompt_token_ids != generation_result.prompt_token_ids
            or receipt.generated_token_ids
            != generation_result.generated_token_ids
            or receipt.generated_token_count != 16
            or receipt.selection_logits_count != 16
            or receipt.decode_ingress_position != 7
            or receipt.decode_ingress_token_id
            != generation_result.generated_token_ids[0]
            or receipt.generation_seeded is not True
            or receipt.generation_seed_row_count != 168
            or receipt.generation_decode_step_count != 15
            or receipt.generation_materialization_count != 15
            or _valid_stage_counts(
                receipt.stage_resource_ref_counts,
                receipt.stage_arena_allocation_counts,
            ) is not True
            or receipt.all_tracked_resources_released is not True
            or receipt.context_live_allocations_after_request != 0
            or receipt.guard_opened_at != guard.opened_at
            or receipt.guard_closed_at != guard.closed_at
            or receipt.guard_closed_at <= receipt.guard_opened_at
            or receipt.adb_in_window != 0
            or receipt.same_session is not True
            or receipt.session_close_stats != ()
            or _valid_kv_receipt_shape(
                receipt.kv_append_transitions,
                receipt.final_append_positions,
            ) is not True
            or collector.state != i61.STATE_FINALIZED
            or collector.captured_count != 0
            or collector.next_coordinate is not None
        ):
            _refuse()
        for label in (
            *(f"key_{index:02d}" for index in range(12)),
            *(f"value_{index:02d}" for index in range(12)),
        ):
            transitions = tuple(
                item
                for item in receipt.kv_append_transitions
                if item.slab_label == label
            )
            expected = tuple(
                measured_q8.MeasuredKVAppendTransition(
                    label,
                    "host" if before < 7 else "resident",
                    before,
                    before + 1,
                )
                for before in range(22)
            )
            if transitions != expected:
                _refuse()
        if (
            i65.validate_r0h_measured_child_host_handoff(handoff) is not True
            or i63._state_guard(exact_state) != state_before
            or i63._ingress_snapshot(exact_model, exact_state, prompt)
            != ingress_before
        ):
            _refuse()
        witness = i79.compose_full16_unverified_generation_witness(
            prompt_token_ids=generation_result.prompt_token_ids,
            generated_token_ids=generation_result.generated_token_ids,
            all_token_ids=generation_result.all_token_ids,
            max_new_tokens=generation_result.max_new_tokens,
            eos_token_id=generation_result.eos_token_id,
            finish_reason=generation_result.finish_reason,
            canonical_prefix_seeded=generation_result.canonical_prefix_seeded,
            canonical_prefix_host_to_resident_row_count=(
                generation_result.canonical_prefix_host_to_resident_row_count
            ),
            resident_decode_token_step_count=(
                generation_result.resident_decode_token_step_count
            ),
            resident_decode_terminal_materialization_count=(
                generation_result
                .resident_decode_terminal_materialization_count
            ),
            decode_ingress_sha256s=generation_result.decode_ingress_sha256s,
            selection_logits_sha256s=(
                generation_result.selection_logits_sha256s
            ),
            imported_final_hidden_sha256=(
                generation_result.imported_final_hidden_sha256
            ),
            high_performance=generation_result.high_performance,
            product_route_eligible=generation_result.product_route_eligible,
            default_route_eligible=generation_result.default_route_eligible,
            device_execution_claimed=generation_result.device_execution_claimed,
            m7_evidence_basis_only=generation_result.m7_evidence_basis_only,
            m7_current_run_reproduced=(
                generation_result.m7_current_run_reproduced
            ),
            executor_provenance_verified=(
                generation_result.executor_provenance_verified
            ),
            canonical_prefix_equivalence_claimed=(
                generation_result.canonical_prefix_equivalence_claimed
            ),
            orchestration_scope=generation_result.orchestration_scope,
            orchestration_contract_id=(
                generation_result.orchestration_contract_id
            ),
        )
        result = Full16LiveInMemoryBridgeResult(
            full16_unverified_generation_witness=witness,
            first_decode_diagnostic_package=measured_package,
            first_decode_oracle_consensus_package_sha256=consensus_sha,
            first_decode_measured_package_sha256=measured_sha,
            board_authoritative=receipt.board_authoritative,
            evidence_level=receipt.evidence_level,
            control=receipt.control,
            physical_materialize_count=receipt.materialize_count,
            resident_invoke_count=len(receipt.invocations),
            resident_invoke_inventory=receipt.invoke_inventory,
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
        if validate_full16_live_in_memory_bridge_result(result) is not True:
            _refuse()
        return result
    except BaseException:
        if collector is not None:
            try:
                collector.abort()
            except BaseException:
                pass
        _refuse()


def build_injected_instrumented_full16_live_in_memory_bridge(
    *,
    measured_bridge: object,
    stage_recorder: object,
) -> object:
    """Bind coarse FULL16 execution telemetry without changing the public ABI."""

    try:
        if (
            measured_bridge is not run_full16_live_in_memory_bridge
            or type(stage_recorder) is not i96.PostOpenStageRecorder
            or tuple(type(stage_recorder).__dataclass_fields__)
            != i96.RECORDER_FIELDS
            or not callable(stage_recorder.record)
        ):
            raise TypeError
        bridge = measured_bridge
        recorder = stage_recorder
        result_type = Full16LiveInMemoryBridgeResult
        validate_result = validate_full16_live_in_memory_bridge_result
        called = False

        def run(
            handoff: object,
            measured_runner: object,
        ) -> Full16LiveInMemoryBridgeResult:
            nonlocal called
            if called:
                _refuse()
            called = True
            if recorder.record("generation", "ENTERED") is not True:
                raise RuntimeError("post-open recorder refused")
            try:
                result = bridge(handoff, measured_runner)
            except BaseException as error:
                if recorder.record(
                    "generation",
                    "FAILED",
                    failing_check="exception",
                    error=error,
                ) is not True:
                    raise RuntimeError("post-open recorder refused")
                raise
            if recorder.record("generation", "PASSED") is not True:
                raise RuntimeError("post-open recorder refused")
            if recorder.record("bridge_result_validate", "ENTERED") is not True:
                raise RuntimeError("post-open recorder refused")
            if type(result) is not result_type:
                if recorder.record(
                    "bridge_result_validate",
                    "FAILED",
                    failing_check="wrong_type",
                ) is not True:
                    raise RuntimeError("post-open recorder refused")
                _refuse()
            if validate_result(result) is not True:
                if recorder.record(
                    "bridge_result_validate",
                    "FAILED",
                    failing_check="validator_false",
                ) is not True:
                    raise RuntimeError("post-open recorder refused")
                _refuse()
            if recorder.record("bridge_result_validate", "PASSED") is not True:
                raise RuntimeError("post-open recorder refused")
            return result

        return run
    except Full16LiveInMemoryBridgeRefusedError:
        raise
    except BaseException:
        _refuse()
