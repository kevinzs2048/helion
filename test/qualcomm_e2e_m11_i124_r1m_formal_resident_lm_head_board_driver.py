"""I124 measured ruler for resident tied-WTE LM-head full-16 capture."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
from typing import Final, NoReturn

import numpy as np

from helion._compiler.qualcomm import (
    resident_gpt2_experimental_canonical_prefix_measured_q8 as measured,
)
from helion._compiler.qualcomm.device import abi
from helion._compiler.qualcomm.device.hexagon_bridge import ChainWindowGuard
from helion._compiler.qualcomm.device.hexagon_device_tensor import ABI_PATH_BOARD
from test import qualcomm_e2e_m11_i111_r1a_full16_token_sequence_reference_admission as i111
from test import qualcomm_e2e_m11_i116_r1f_full16_numeric_reference_inventory as i116
from test import qualcomm_e2e_m11_i123_r1l_board_free_embedding_runner as ref_runner_mod
from test import qualcomm_e2e_m11_i123_r1l_same_request_full16_embedding_capture as old_capture
from test import qualcomm_e2e_m11_i124_r1m_full16_numpy_reference as numpy_ref
from test import qualcomm_e2e_m11_i124_r1m_same_request_full16_lm_head_capture as capture


SCHEMA: Final = "qualcomm-e2e-m11-i124-r1m-formal-resident-lm-head-v1"
PURPOSE: Final = "M11-R1M-FULL16-RESIDENT-TIED-WTE-LM-HEAD-NUMERIC"
STATUS_PASS: Final = "RESIDENT_LM_HEAD_593_WITHIN_F_B7_RELEASE_BLOCKED"
STATUS_FAIL: Final = "RESIDENT_LM_HEAD_593_NOT_WITHIN_F_B7_RELEASE_BLOCKED"
EXPECTED_INVENTORY: Final = tuple(sorted({
    "f_i123_embedding_lookup_add_f32": 22,
    "f_i124_tied_wte_lm_head_argmax_f32": 16,
    "f_a3_bias_add_f32": 1_056,
    "f_a5_c_attn_q8_projection_m1": 264,
    "f_a5_attn_cproj_q8_projection_m1": 264,
    "f_a3_q8_projection_m1": 264,
    "f_a4_cproj_q8_projection_m1": 264,
    "f_a4_gelu_new_f32": 264,
    "f_a4_requant_u8": 264,
    "f_a5_ctx_requant_u8": 264,
    "f_a5_qk_scaled": 264,
    "f_a5_softmax_causal_f32": 264,
    "f_a5_v_aggregate": 264,
    "f_a4_residual_add_f32": 528,
    "f_a5_kv_append_read": 528,
    "f_a6_layernorm_f32": 550,
    "f_a6_ln_requant_u8": 528,
}.items()))
EXPECTED_COUNTERS: Final = measured.MeasuredDiagnosticCounters(
    2, 16, 576, 576, 16, 2
)
EXPECTED_EMBEDDING: Final = measured.MeasuredEmbeddingMeasurements(
    2, 2, 38, 22, 0, 1, True
)
EXPECTED_SELECTION: Final = measured.MeasuredI124SelectionMeasurements(16, 16)


class FormalI124Error(RuntimeError):
    pass


def _fail() -> NoReturn:
    raise FormalI124Error("i124 formal resident lm-head ruler refused") from None


@dataclass(frozen=True, slots=True)
class _ReceiptShim:
    prompt_token_ids: tuple[int, ...]
    generated_token_ids: tuple[int, ...]
    selection_logits_sha256s: tuple[str, ...]
    canonical_prefix_seeded: bool = False
    canonical_prefix_host_to_resident_row_count: int = 0
    resident_decode_token_step_count: int = 22
    resident_decode_terminal_materialization_count: int = 16


@dataclass(slots=True)
class PreparedReference:
    result: numpy_ref.I124NumpyReferenceResult
    bundle: numpy_ref.I124NumpyReferenceBundle
    released: bool = False

    def take(self) -> numpy_ref.I124NumpyReferenceBundle:
        if self.released or self.bundle.released:
            _fail()
        self.released = True
        return self.bundle

    def abort_wipe(self) -> None:
        self.bundle.abort_wipe()
        self.released = True


@dataclass(slots=True)
class LockedCapture:
    result: capture.I124LmHeadResult
    bundle: capture.I124LmHeadCaptureBundle
    receipt: measured.MeasuredR0Receipt
    counters: measured.MeasuredDiagnosticCounters
    embedding: measured.MeasuredEmbeddingMeasurements
    selection: measured.MeasuredI124SelectionMeasurements
    released: bool = False

    def take(self) -> capture.I124LmHeadCaptureBundle:
        if self.released or self.bundle.released:
            _fail()
        self.released = True
        return self.bundle

    def abort_wipe(self) -> None:
        self.bundle.abort_wipe()
        self.released = True


@dataclass(frozen=True, slots=True)
class I124NumericComparison:
    schema: str
    status: str
    coordinate_count: int
    digest_exact_count: int
    within_f_b7_count: int
    max_abs: float
    max_rel: float
    bitwise_diff_count: int
    reference_zero_observed_nonzero_count: int
    reference_joined_coordinates_sha256: str
    observed_joined_coordinates_sha256: str
    generated_tokens_exact: bool
    selection_logits_exact: bool
    embedding_requests_exact: bool
    measured_route_verified: bool
    complete_board_e2e: bool
    performance_gate_met: bool
    release_blocked: bool


def prepare_independent_reference(model: object) -> PreparedReference:
    runner = ref_runner_mod.BoardFreeI123EmbeddingRunner()
    result, bundle = numpy_ref.capture_full16_numpy_reference(model, runner)
    old_runner = ref_runner_mod.BoardFreeI123EmbeddingRunner()
    old_result = None
    old_bundle = None
    rebuilt: numpy_ref.I124NumpyReferenceBundle | None = None
    kept: list[bytearray] = []
    receipt = bundle.receipt
    try:
        old_result, old_bundle = old_capture.capture_i123_resident_embedding_full16(
            model, old_runner
        )
        if (
            old_capture.validate_result(old_result) is not True
            or old_capture.validate_receipt(old_bundle.receipt) is not True
            or result.generated_token_ids != old_result.generated_token_ids
            or result.selection_logits_sha256s
            != old_result.selection_logits_sha256s
            or result.embedding_request_sha256s
            != old_result.embedding_request_sha256s
        ):
            _fail()
        for ordinal in range(capture.COORDINATE_COUNT):
            new_payload = old_payload = None
            try:
                new_payload = bundle.take(ordinal)
                if ordinal < old_capture.COORDINATE_COUNT:
                    old_payload = old_bundle.take(ordinal)
                    if new_payload != old_payload:
                        _fail()
                kept.append(new_payload)
                new_payload = None
            finally:
                if new_payload is not None:
                    new_payload[:] = bytes(len(new_payload))
                if old_payload is not None:
                    old_payload[:] = bytes(len(old_payload))
        rebuilt = numpy_ref.I124NumpyReferenceBundle(receipt, kept)
        kept = []
    finally:
        if old_bundle is not None:
            old_bundle.abort_wipe()
        bundle.abort_wipe()
        for payload in kept:
            payload[:] = bytes(len(payload))
    if (
        numpy_ref.validate_result(result) is not True
        or numpy_ref.validate_receipt(receipt) is not True
        or result.generated_token_ids != i111.EXPECTED_TOKENS
        or runner.embedding_lookup_count != 22
        or runner.host_hidden_ingress_count != 0
        or len(runner.numeric_operations) != 5_852
        or len(runner.kv_append_records) != 528
        or runner.materialization_count != 16
        or runner.diagnostic_materialization_count != 16
        or runner.slab_allocation_count != 2
        or runner.slab_release_count != 2
        or len(runner.arenas) != 17
        or any(not arena.released or arena.release_count != 1
               for arena in runner.arenas)
        or old_runner.embedding_lookup_count != 22
        or len(old_runner.numeric_operations) != 5_852
        or rebuilt is None
    ):
        if rebuilt is not None:
            rebuilt.abort_wipe()
        _fail()
    return PreparedReference(result, rebuilt)


def _transitions_exact(receipt: measured.MeasuredR0Receipt) -> bool:
    if len(receipt.kv_append_transitions) != 528:
        return False
    for kind in ("key", "value"):
        for index in range(12):
            label = f"{kind}_{index:02d}"
            got = [
                (item.kind, item.before, item.after)
                for item in receipt.kv_append_transitions
                if item.slab_label == label
            ]
            if got != [("resident", p, p + 1) for p in range(22)]:
                return False
    return True


def validate_measured_i124(
    receipt: object,
    counters: object,
    embedding: object,
    selection: object,
    result: object,
) -> bool:
    """Accept only measured board facts, including exact mode-531 topology."""

    try:
        invocations = receipt.invocations
        embedding_invocations = [
            item for item in invocations
            if item.kernel_id == "f_i123_embedding_lookup_add_f32"
        ]
        lm_head_invocations = [
            item for item in invocations
            if item.kernel_id == "f_i124_tied_wte_lm_head_argmax_f32"
        ]
        feed = result.prompt_token_ids + result.generated_token_ids[:-1]
        wte = embedding_invocations[0].inputs[0]
        selected_starts = tuple(1_596 + step * 267 for step in range(16))
        return bool(
            type(receipt) is measured.MeasuredR0Receipt
            and type(counters) is measured.MeasuredDiagnosticCounters
            and type(embedding) is measured.MeasuredEmbeddingMeasurements
            and type(selection) is measured.MeasuredI124SelectionMeasurements
            and counters == EXPECTED_COUNTERS
            and embedding == EXPECTED_EMBEDDING
            and selection == EXPECTED_SELECTION
            and capture.validate_result(result) is True
            and result.generated_token_ids == i111.EXPECTED_TOKENS
            and receipt.evidence_level == "MEASURED"
            and receipt.board_authoritative is True
            and receipt.control is False
            and receipt.seed_host_append_count == 0
            and receipt.resident_append_count == 528
            and receipt.decode_ingress_count == 0
            and receipt.materialize_count == 48
            and receipt.legacy_invoke_count == 0
            and receipt.kv_capacity == 22
            and receipt.stage_resource_ref_counts == (
                ("key_slabs", 12), ("layer_norms", 25),
                ("value_slabs", 12), ("weights", 48),
            )
            and receipt.stage_arena_allocation_counts == (
                ("key_slabs", 1), ("layer_norms", 1),
                ("value_slabs", 1), ("weights", 36),
            )
            and receipt.final_append_positions == (22,) * 24
            and receipt.invoke_inventory == EXPECTED_INVENTORY
            and len(invocations) == 5_868
            and tuple(sorted(Counter(item.kernel_id for item in invocations).items()))
            == EXPECTED_INVENTORY
            and tuple(item.resident_invokes for item in invocations)
            == tuple(range(1, 5_869))
            and len({item.session_label for item in invocations}) == 1
            and all(
                item.board_authoritative
                and item.dsp_evidence_verified
                and item.rpc_rc == 0
                and item.abi_path == ABI_PATH_BOARD
                and item.canary_ok == 1
                and item.mapping == "hit"
                and item.mapping_status == abi.HEX_OK
                and item.evidence_rc == 0
                and item.evidence_abi_version == abi.RESIDENT_ENTRY_ABI_VERSION
                and item.evidence_magic == abi.RESIDENT_EVIDENCE_ABI_TAG
                and item.mode_binding_valid
                and item.session_identity_present
                and item.evidence_level == "MEASURED"
                and item.n_inputs == len(item.inputs)
                and item.n_operands == len(item.inputs) + 1
                and item.output is not None
                for item in invocations
            )
            and len(embedding_invocations) == 22
            and all(
                item.requested_mode == item.reply_mode == 530
                and item.requested_M == feed[position]
                and item.requested_N == position
                and item.requested_K == 768
                and item.n_inputs == 2
                and tuple(value.span for value in item.inputs)
                == (154_389_504, 3_145_728)
                and item.output.span == 3_072
                and item.inputs[0] == wte
                for position, item in enumerate(embedding_invocations)
            )
            and all(
                invocations[step * 266] == embedding_invocations[step]
                and embedding_invocations[step].output
                == invocations[step * 266 + 1].inputs[0]
                for step in range(6)
            )
            and all(
                invocations[start] == embedding_invocations[step + 6]
                and embedding_invocations[step + 6].output
                == invocations[start + 1].inputs[0]
                and invocations[start + 266] == lm_head_invocations[step]
                and invocations[start + 265].kernel_id == "f_a6_layernorm_f32"
                and invocations[start + 265].output
                == lm_head_invocations[step].inputs[0]
                for step, start in enumerate(selected_starts)
            )
            and len(lm_head_invocations) == 16
            and all(
                item.requested_mode == item.reply_mode == 531
                and item.requested_M == 1
                and item.requested_N == 50_257
                and item.requested_K == 768
                and item.n_inputs == 2
                and tuple(value.span for value in item.inputs)
                == (3_072, 154_389_504)
                and item.inputs[1] == wte
                and item.output.span == 201_032
                for item in lm_head_invocations
            )
            and all(
                item.inputs[0] == item.output
                for item in invocations
                if item.kernel_id == "f_a5_kv_append_read"
            )
            and receipt.same_session is True
            and receipt.guard_opened_at is not None
            and receipt.guard_closed_at is not None
            and receipt.guard_closed_at >= receipt.guard_opened_at
            and receipt.adb_in_window == 0
            and receipt.all_tracked_resources_released is True
            and receipt.context_live_allocations_after_request == 0
            and receipt.prompt_token_ids == i111.EXPECTED_PROMPT
            and receipt.generated_token_ids == i111.EXPECTED_TOKENS
            and receipt.generated_token_count == 16
            and receipt.selection_logits_count == 16
            and receipt.generation_seeded is False
            and receipt.generation_seed_row_count == 0
            and receipt.generation_decode_step_count == 22
            and receipt.generation_materialization_count == 16
            and _transitions_exact(receipt)
        )
    except BaseException:
        return False


def capture_locked_once(
    model: object,
    measured_runner: measured.MeasuredHexagonDeviceRunner,
) -> LockedCapture:
    bundle = None
    try:
        measured_runner.reset_measurements()
        guard = ChainWindowGuard()
        guard.open(at_request_id=measured_runner.context.request_event_mark())
        try:
            result, bundle = capture.capture_i124_resident_lm_head_full16(
                model, measured_runner
            )
        finally:
            guard.close(at_request_id=measured_runner.context.request_event_mark())
        receipt = measured_runner.build_receipt(
            _ReceiptShim(
                result.prompt_token_ids,
                result.generated_token_ids,
                result.selection_logits_sha256s,
            ),
            guard,
        )
        counters = measured_runner.diagnostic_counters
        embedding = measured_runner.embedding_measurements
        selection = measured_runner.i124_selection_measurements
        if validate_measured_i124(
            receipt, counters, embedding, selection, result
        ) is not True:
            _fail()
        return LockedCapture(
            result, bundle, receipt, counters, embedding, selection
        )
    except BaseException:
        if bundle is not None:
            bundle.abort_wipe()
        raise


def compare_after_lock_release(
    reference: PreparedReference, observed: LockedCapture
) -> I124NumericComparison:
    ref_bundle = obs_bundle = None
    digest_exact = within = bitwise = zero_nonzero = 0
    max_abs = max_rel = 0.0
    try:
        ref_bundle = reference.take()
        obs_bundle = observed.take()
        for ordinal in range(capture.COORDINATE_COUNT):
            left_payload = right_payload = None
            try:
                left_payload = ref_bundle.take(ordinal)
                right_payload = obs_bundle.take(ordinal)
                if hashlib.sha256(left_payload).digest() == hashlib.sha256(
                    right_payload
                ).digest():
                    digest_exact += 1
                left = np.frombuffer(left_payload, dtype="<f4")
                right = np.frombuffer(right_payload, dtype="<f4")
                diff = np.abs(right.astype(np.float64) - left.astype(np.float64))
                denom = np.maximum(
                    np.abs(left.astype(np.float64)), np.finfo(np.float32).tiny
                )
                max_abs = max(max_abs, float(diff.max(initial=0.0)))
                max_rel = max(max_rel, float((diff / denom).max(initial=0.0)))
                bitwise += int(np.count_nonzero(
                    left.view(np.uint32) != right.view(np.uint32)
                ))
                zero_nonzero += int(np.count_nonzero((left == 0) & (right != 0)))
                if bool(np.all(
                    diff <= i116.NUMERIC_ATOL
                    + i116.NUMERIC_RTOL * np.abs(left.astype(np.float64))
                )):
                    within += 1
            finally:
                if left_payload is not None:
                    left_payload[:] = bytes(len(left_payload))
                if right_payload is not None:
                    right_payload[:] = bytes(len(right_payload))
        route_verified = validate_measured_i124(
            observed.receipt,
            observed.counters,
            observed.embedding,
            observed.selection,
            observed.result,
        )
        passed = bool(
            route_verified
            and within == capture.COORDINATE_COUNT
            and reference.result.generated_token_ids
            == observed.result.generated_token_ids
            and reference.result.embedding_request_sha256s
            == observed.result.embedding_request_sha256s
        )
        return I124NumericComparison(
            schema=SCHEMA,
            status=STATUS_PASS if passed else STATUS_FAIL,
            coordinate_count=capture.COORDINATE_COUNT,
            digest_exact_count=digest_exact,
            within_f_b7_count=within,
            max_abs=max_abs,
            max_rel=max_rel,
            bitwise_diff_count=bitwise,
            reference_zero_observed_nonzero_count=zero_nonzero,
            reference_joined_coordinates_sha256=(
                ref_bundle.receipt.joined_coordinates_sha256
            ),
            observed_joined_coordinates_sha256=(
                obs_bundle.receipt.joined_coordinates_sha256
            ),
            generated_tokens_exact=(
                reference.result.generated_token_ids
                == observed.result.generated_token_ids
            ),
            selection_logits_exact=(
                reference.result.selection_logits_sha256s
                == observed.result.selection_logits_sha256s
            ),
            embedding_requests_exact=(
                reference.result.embedding_request_sha256s
                == observed.result.embedding_request_sha256s
            ),
            measured_route_verified=route_verified,
            complete_board_e2e=passed,
            performance_gate_met=False,
            release_blocked=True,
        )
    finally:
        if ref_bundle is not None:
            ref_bundle.abort_wipe()
        if obs_bundle is not None:
            obs_bundle.abort_wipe()
