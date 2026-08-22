"""Focused I126-R1O physical correctness ruler for the public token-ID API."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Final, NoReturn

from helion._compiler.qualcomm import resident_gpt2_generation as generation
from helion._compiler.qualcomm import (
    resident_gpt2_experimental_canonical_prefix_measured_q8 as measured,
)
from helion._compiler.qualcomm.device import abi
from helion._compiler.qualcomm.device.hexagon_bridge import ChainWindowGuard
from helion._compiler.qualcomm.device.hexagon_device_tensor import ABI_PATH_BOARD
from test import (
    qualcomm_e2e_m11_i111_r1a_full16_token_sequence_reference_admission as i111,
)


SCHEMA: Final = "qualcomm-e2e-m11-i126-r1o-token-only-correctness-v1"
PURPOSE: Final = "M11-R1O-FULL16-PUBLIC-TOKEN-ONLY-CORRECTNESS"
STATUS_PASS: Final = "I126_PUBLIC_TOKEN_ONLY_FULL16_CORRECTNESS_PASS"
EXPECTED_INVENTORY: Final = tuple(
    sorted(
        {
            "f_i123_embedding_lookup_add_f32": 22,
            "f_i126_tied_wte_token_argmax_i32": 16,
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
        }.items()
    )
)
EXPECTED_EMBEDDING: Final = measured.MeasuredEmbeddingMeasurements(
    2, 2, 38, 22, 0, 1, True
)
EXPECTED_TOKEN: Final = measured.MeasuredI126TokenMeasurements(16, 16, 16, 64)


class FormalI126Error(RuntimeError):
    pass


def _fail() -> NoReturn:
    raise FormalI126Error("i126 formal token-only ruler refused") from None


@dataclass(frozen=True, slots=True)
class LockedI126Capture:
    result: generation.ResidentGPT2TokenOnlyGenerationResult
    execution: measured.MeasuredI126ExecutionMeasurements
    embedding: measured.MeasuredEmbeddingMeasurements
    token: measured.MeasuredI126TokenMeasurements


def _transitions_exact(
    transitions: tuple[measured.MeasuredKVAppendTransition, ...],
) -> bool:
    if len(transitions) != 528:
        return False
    for kind in ("key", "value"):
        for index in range(12):
            label = f"{kind}_{index:02d}"
            got = [
                (item.kind, item.before, item.after)
                for item in transitions
                if item.slab_label == label
            ]
            if got != [("resident", position, position + 1) for position in range(22)]:
                return False
    return True


def validate_measured_i126(capture: object) -> bool:
    """Accept only the exact physical mode-530/532 topology and lifecycle."""

    try:
        if type(capture) is not LockedI126Capture:
            return False
        result = capture.result
        execution = capture.execution
        invocations = execution.invocations
        embedding_invocations = [
            item
            for item in invocations
            if item.kernel_id == "f_i123_embedding_lookup_add_f32"
        ]
        token_invocations = [
            item
            for item in invocations
            if item.kernel_id == "f_i126_tied_wte_token_argmax_i32"
        ]
        feed = result.prompt_token_ids + result.generated_token_ids[:-1]
        wte = embedding_invocations[0].inputs[0]
        selected_starts = tuple(1_596 + step * 267 for step in range(16))
        return bool(
            type(result) is generation.ResidentGPT2TokenOnlyGenerationResult
            and type(execution) is measured.MeasuredI126ExecutionMeasurements
            and capture.embedding == EXPECTED_EMBEDDING
            and capture.token == EXPECTED_TOKEN
            and result.prompt_token_ids == i111.EXPECTED_PROMPT
            and result.generated_token_ids == i111.EXPECTED_TOKENS
            and result.max_new_tokens == 16
            and result.eos_token_id is None
            and result.finish_reason == "max_new_tokens"
            and result.transformer_step_count == 22
            and result.token_only_selection_count == 16
            and result.token_d2h_byte_count == 64
            and result.host_hidden_ingress_count == 0
            and result.terminal_hidden_materialization_count == 0
            and result.full_logits_materialization_count == 0
            and result.text_input_conversion_owner == "caller"
            and result.text_output_conversion_owner == "caller"
            and execution.resident_append_count == 528
            and execution.host_hidden_ingress_call_count == 0
            and execution.total_materialization_count == 16
            and execution.legacy_invoke_count == 0
            and execution.kv_capacity == 22
            and execution.stage_resource_ref_counts
            == (
                ("key_slabs", 12),
                ("layer_norms", 25),
                ("value_slabs", 12),
                ("weights", 48),
            )
            and execution.stage_arena_allocation_counts
            == (
                ("key_slabs", 1),
                ("layer_norms", 1),
                ("value_slabs", 1),
                ("weights", 36),
            )
            and execution.final_append_positions == (22,) * 24
            and execution.invoke_inventory == EXPECTED_INVENTORY
            and dict(execution.invoke_inventory).get(
                "f_i124_tied_wte_lm_head_argmax_f32", 0
            )
            == 0
            and len(invocations) == 5_868
            and tuple(
                sorted(Counter(item.kernel_id for item in invocations).items())
            )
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
            and len(token_invocations) == 16
            and all(
                invocations[start] == embedding_invocations[step + 6]
                and embedding_invocations[step + 6].output
                == invocations[start + 1].inputs[0]
                and invocations[start + 266] == token_invocations[step]
                and invocations[start + 265].kernel_id == "f_a6_layernorm_f32"
                and invocations[start + 265].output == token_invocations[step].inputs[0]
                for step, start in enumerate(selected_starts)
            )
            and all(
                item.requested_mode == item.reply_mode == 532
                and item.requested_M == 1
                and item.requested_N == 50_257
                and item.requested_K == 768
                and item.n_inputs == 2
                and tuple(value.span for value in item.inputs)
                == (3_072, 154_389_504)
                and item.inputs[1] == wte
                and item.output.span == 4
                for item in token_invocations
            )
            and all(
                item.inputs[0] == item.output
                for item in invocations
                if item.kernel_id == "f_a5_kv_append_read"
            )
            and execution.same_session is True
            and execution.guard_opened_at is not None
            and execution.guard_closed_at is not None
            and execution.guard_closed_at >= execution.guard_opened_at
            and execution.adb_in_window == 0
            and execution.all_tracked_resources_released is True
            and execution.context_live_allocations_after_request == 0
            and _transitions_exact(execution.kv_append_transitions)
        )
    except BaseException:
        return False


def capture_locked_once(
    model: generation.ResidentGPT2Q8GenerationModel,
    measured_runner: measured.MeasuredHexagonDeviceRunner,
) -> LockedI126Capture:
    """Execute exactly the stable public token-ID generation API once."""

    measured_runner.reset_measurements()
    guard = ChainWindowGuard()
    guard.open(at_request_id=measured_runner.context.request_event_mark())
    try:
        result = model.generate_resident_from_ids(
            measured_runner,
            i111.EXPECTED_PROMPT,
            max_new_tokens=16,
        )
    finally:
        guard.close(at_request_id=measured_runner.context.request_event_mark())
    capture = LockedI126Capture(
        result=result,
        execution=measured_runner.i126_execution_measurements(guard),
        embedding=measured_runner.embedding_measurements,
        token=measured_runner.i126_token_measurements,
    )
    if validate_measured_i126(capture) is not True:
        _fail()
    return capture
