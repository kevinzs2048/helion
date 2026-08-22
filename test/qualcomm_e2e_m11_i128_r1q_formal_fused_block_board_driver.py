"""I128-R1Q physical ruler for the fused GPT-2 Q8 block request path.

This module is deliberately a ruler, not a board launcher.  The deployment
parent owns board admission/build/locking; this file owns the exact public API
call and the fail-closed measured topology accepted from that call.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Final, NoReturn

from helion._compiler.qualcomm import resident_gpt2_generation as generation
from helion._compiler.qualcomm import (
    resident_gpt2_experimental_canonical_prefix_measured_q8 as measured,
)
from helion._compiler.qualcomm.device import abi
from helion._compiler.qualcomm.device import i128_block_plan as block_plan
from helion._compiler.qualcomm.device.hexagon_bridge import ChainWindowGuard
from helion._compiler.qualcomm.device.hexagon_device_tensor import ABI_PATH_BOARD
from test import (
    qualcomm_e2e_m11_i111_r1a_full16_token_sequence_reference_admission as i111,
)


SCHEMA: Final = "qualcomm-e2e-m11-i128-r1q-fused-block-correctness-v1"
PURPOSE: Final = "M11-R1Q-I128-FUSED-BLOCK-FULL16-CORRECTNESS"
STATUS_PASS: Final = "I128_FUSED_BLOCK_FULL16_CORRECTNESS_PASS"
TRANSFORMER_STEPS: Final = 22
BLOCKS_PER_STEP: Final = 12
MODE530_INVOKES: Final = 22
MODE533_INVOKES: Final = TRANSFORMER_STEPS * BLOCKS_PER_STEP
MODE528_INVOKES: Final = 22
MODE532_INVOKES: Final = 16
TOTAL_INVOKES: Final = (
    MODE530_INVOKES + MODE533_INVOKES + MODE528_INVOKES + MODE532_INVOKES
)
TOKEN_D2H_EVENTS: Final = 16
TOKEN_D2H_BYTES: Final = 64
BLOCK_STAGE_ALLOCATIONS: Final = 2
BLOCK_STAGE_H2D_EVENTS: Final = 36
EXPECTED_INVENTORY: Final = tuple(sorted({
    "f_i123_embedding_lookup_add_f32": MODE530_INVOKES,
    block_plan.I128_KERNEL_ID: MODE533_INVOKES,
    "f_a6_layernorm_f32": MODE528_INVOKES,
    "f_i126_tied_wte_token_argmax_i32": MODE532_INVOKES,
}.items()))


class FormalI128Error(RuntimeError):
    pass


def _fail() -> NoReturn:
    raise FormalI128Error("i128 formal fused-block ruler refused") from None


@dataclass(frozen=True, slots=True)
class MeasuredI128Execution:
    block_stage_arena_allocation_count: int
    block_stage_buffer_copy_h2d_event_count: int
    block_stage_resource_count: int
    final_committed_lengths: tuple[int, ...]
    hot_h2d_event_count: int
    hot_d2h_event_count: int
    layer_norm_resource_count: int
    layer_norm_arena_allocation_count: int
    all_tracked_resources_released: bool
    context_live_allocations_after_request: int
    guard_opened_at: int | None
    guard_closed_at: int | None
    adb_in_window: int
    invocations: tuple[measured.MeasuredResidentInvocation, ...]
    invoke_inventory: tuple[tuple[str, int], ...]
    same_session: bool


@dataclass(frozen=True, slots=True)
class LockedI128Capture:
    result: generation.ResidentGPT2TokenOnlyGenerationResult
    execution: MeasuredI128Execution
    embedding: measured.MeasuredEmbeddingMeasurements
    token: measured.MeasuredI126TokenMeasurements


class I128MeasuredRunner(measured.MeasuredHexagonDeviceRunner):
    """Measured public-runner adapter for the two-arena mode-533 owner."""

    def __init__(self, delegate: Any, context: Any) -> None:
        super().__init__(delegate, context)
        self._i128_arenas: Any | None = None
        self._i128_stage_allocations = 0
        self._i128_stage_h2d = 0
        self._hot_start: int | None = None
        self._hot_end: int | None = None

    def reset_measurements(self) -> None:
        super().reset_measurements()
        self._i128_arenas = None
        self._i128_stage_allocations = 0
        self._i128_stage_h2d = 0
        self._hot_start = None
        self._hot_end = None

    def resident_i128_block_arenas(self, materials: Any) -> Any:
        if self._i128_arenas is not None:
            _fail()
        event_log = self.context.session.event_log
        start = event_log.mark()
        before = set(self.context.live_allocation_ids())
        arenas = self.delegate.resident_i128_block_arenas(materials)
        end = event_log.mark()
        after = set(self.context.live_allocation_ids())
        self._i128_stage_allocations = len(after - before)
        self._i128_stage_h2d = event_log.count(
            "buffer_copy_h2d", start, end
        )
        self._i128_arenas = arenas
        return arenas

    def resident_i128_block_q8_m1(
        self,
        arenas: Any,
        layer_index: int,
        position: int,
        hidden: Any,
    ) -> Any:
        if arenas is not self._i128_arenas:
            _fail()
        return self.delegate.resident_i128_block_q8_m1(
            arenas, layer_index, position, hidden
        )

    def resident_embedding_lookup_add(
        self, arena: Any, token_id: int, position: int
    ) -> Any:
        if self._hot_start is None:
            self._hot_start = self.context.session.event_log.mark()
        return super().resident_embedding_lookup_add(arena, token_id, position)

    def finish_i128_request(self) -> None:
        if self._hot_start is None or self._hot_end is not None:
            _fail()
        self._hot_end = self.context.session.event_log.mark()

    def i128_execution_measurements(
        self, guard: ChainWindowGuard
    ) -> MeasuredI128Execution:
        arenas = self._i128_arenas
        if arenas is None or self._hot_start is None or self._hot_end is None:
            _fail()
        refs = self._measurements.stage_resource_refs
        allocations = self._measurements.stage_arena_allocations
        embedding = self._measurements.embedding_resources
        if refs is None or allocations is None or embedding is None:
            _fail()
        tracked = [arenas, *embedding, *refs["layer_norms"]]
        invocations = self.context.measured_invocations()
        inventory = tuple(sorted(Counter(
            item.kernel_id for item in invocations
        ).items()))
        session_labels = {
            item.session_label
            for item in invocations
            if item.session_identity_present
        }
        event_log = self.context.session.event_log
        return MeasuredI128Execution(
            block_stage_arena_allocation_count=self._i128_stage_allocations,
            block_stage_buffer_copy_h2d_event_count=self._i128_stage_h2d,
            block_stage_resource_count=1,
            final_committed_lengths=tuple(arenas._committed_lengths),
            hot_h2d_event_count=event_log.count(
                "buffer_copy_h2d", self._hot_start, self._hot_end
            ),
            hot_d2h_event_count=event_log.count(
                "buffer_copy_d2h", self._hot_start, self._hot_end
            ),
            layer_norm_resource_count=len(refs["layer_norms"]),
            layer_norm_arena_allocation_count=allocations["layer_norms"],
            all_tracked_resources_released=(
                bool(tracked)
                and all(getattr(resource, "released", False) for resource in tracked)
            ),
            context_live_allocations_after_request=len(
                self.context.live_allocation_ids()
            ),
            guard_opened_at=guard.opened_at,
            guard_closed_at=guard.closed_at,
            adb_in_window=guard.adb_in_window,
            invocations=invocations,
            invoke_inventory=inventory,
            same_session=(
                bool(invocations)
                and len(session_labels) == 1
                and all(item.session_identity_present for item in invocations)
            ),
        )


def _physical_invocation_exact(
    item: measured.MeasuredResidentInvocation,
) -> bool:
    return bool(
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
    )


def _step_slices() -> tuple[tuple[int, int, int | None], ...]:
    """Return (step_start, final_ln_index, selection_index) for all 22 steps."""

    cursor = 0
    result: list[tuple[int, int, int | None]] = []
    for step in range(TRANSFORMER_STEPS):
        final_ln = cursor + 1 + BLOCKS_PER_STEP
        selection = final_ln + 1 if step >= 6 else None
        result.append((cursor, final_ln, selection))
        cursor += 1 + BLOCKS_PER_STEP + 1 + (step >= 6)
    if cursor != TOTAL_INVOKES:
        _fail()
    return tuple(result)


def validate_measured_i128(
    capture: object, *, expected_first_invoke: int = 1
) -> bool:
    """Accept only the exact physical 22-step fused request and lifecycle."""

    try:
        if type(expected_first_invoke) is not int or expected_first_invoke < 1:
            return False
        if type(capture) is not LockedI128Capture:
            return False
        result = capture.result
        execution = capture.execution
        invocations = execution.invocations
        if len(invocations) != TOTAL_INVOKES:
            return False
        feed = result.prompt_token_ids + result.generated_token_ids[:-1]
        if len(feed) != TRANSFORMER_STEPS:
            return False
        steps = _step_slices()
        bundle_storage_label: str | None = None
        state_storage_label: str | None = None
        wte_identity: measured.MeasuredResidentIdentity | None = None
        wpe_identity: measured.MeasuredResidentIdentity | None = None
        final_gamma_identity: measured.MeasuredResidentIdentity | None = None
        final_beta_identity: measured.MeasuredResidentIdentity | None = None
        for step, (start, final_ln_index, selection_index) in enumerate(steps):
            embedding = invocations[start]
            if not (
                embedding.kernel_id == "f_i123_embedding_lookup_add_f32"
                and embedding.requested_mode == embedding.reply_mode == 530
                and (embedding.requested_M, embedding.requested_N,
                     embedding.requested_K) == (feed[step], step, 768)
                and embedding.n_inputs == 2
                and tuple(value.span for value in embedding.inputs)
                == (154_389_504, 3_145_728)
                and embedding.output is not None
                and embedding.output.span == 3_072
            ):
                return False
            if wte_identity is None:
                wte_identity, wpe_identity = embedding.inputs
            elif embedding.inputs != (wte_identity, wpe_identity):
                return False
            prior = embedding.output
            for layer in range(BLOCKS_PER_STEP):
                item = invocations[start + 1 + layer]
                bundle, state = item.inputs[:2]
                if bundle_storage_label is None:
                    bundle_storage_label = bundle.storage_label
                    state_storage_label = state.storage_label
                if not (
                    item.kernel_id == block_plan.I128_KERNEL_ID
                    and item.requested_mode == item.reply_mode
                    == block_plan.I128_MODE
                    and (item.requested_M, item.requested_N, item.requested_K)
                    == (step, block_plan.I128_KV_CAPACITY,
                        block_plan.I128_ROW_ELEMENTS)
                    and item.n_inputs == 3
                    and tuple(value.span for value in item.inputs)
                    == (block_plan.I128_BUNDLE_BYTES,
                        block_plan.I128_MUTABLE_LAYER_BYTES, 3_072)
                    and bundle.storage_label == bundle_storage_label
                    and state.storage_label == state_storage_label
                    and bundle_storage_label != state_storage_label
                    and bundle.byte_offset
                    == layer * block_plan.I128_BUNDLE_BYTES
                    and state.byte_offset
                    == layer * block_plan.I128_MUTABLE_LAYER_BYTES
                    and item.inputs[2] == prior
                    and item.output is not None
                    and item.output.span == 3_072
                    and len({
                        bundle.storage_label,
                        state.storage_label,
                        item.inputs[2].storage_label,
                        item.output.storage_label,
                    }) == 4
                ):
                    return False
                prior = item.output
            final_ln = invocations[final_ln_index]
            if final_gamma_identity is None:
                final_gamma_identity, final_beta_identity = final_ln.inputs[1:]
            if not (
                final_ln.kernel_id == "f_a6_layernorm_f32"
                and final_ln.requested_mode == final_ln.reply_mode == 528
                and (final_ln.requested_M, final_ln.requested_N,
                     final_ln.requested_K) == (1, 768, 0)
                and final_ln.n_inputs == 3
                and tuple(value.span for value in final_ln.inputs)
                == (3_072, 3_072, 3_072)
                and final_ln.inputs[0] == prior
                and final_ln.inputs[1] == final_gamma_identity
                and final_ln.inputs[2] == final_beta_identity
                and final_gamma_identity.storage_label
                == final_beta_identity.storage_label
                and final_gamma_identity.byte_offset == 0
                and final_beta_identity.byte_offset == 3_072
                and final_ln.output is not None
                and final_ln.output.span == 3_072
            ):
                return False
            if selection_index is not None:
                selection = invocations[selection_index]
                if not (
                    selection.kernel_id
                    == "f_i126_tied_wte_token_argmax_i32"
                    and selection.requested_mode == selection.reply_mode == 532
                    and (selection.requested_M, selection.requested_N,
                         selection.requested_K) == (1, 50_257, 768)
                    and selection.n_inputs == 2
                    and tuple(value.span for value in selection.inputs)
                    == (3_072, 154_389_504)
                    and selection.inputs[0] == final_ln.output
                    and selection.inputs[1] == wte_identity
                    and selection.output is not None
                    and selection.output.span == 4
                ):
                    return False
        return bool(
            type(result) is generation.ResidentGPT2TokenOnlyGenerationResult
            and type(execution) is MeasuredI128Execution
            and result.prompt_token_ids == i111.EXPECTED_PROMPT
            and result.generated_token_ids == i111.EXPECTED_TOKENS
            and result.transformer_step_count == TRANSFORMER_STEPS
            and result.max_new_tokens == 16
            and result.eos_token_id is None
            and result.finish_reason == "max_new_tokens"
            and result.token_only_selection_count == TOKEN_D2H_EVENTS
            and result.token_d2h_byte_count == TOKEN_D2H_BYTES
            and result.host_hidden_ingress_count == 0
            and result.terminal_hidden_materialization_count == 0
            and result.full_logits_materialization_count == 0
            and capture.token == measured.MeasuredI126TokenMeasurements(
                16, 16, TOKEN_D2H_EVENTS, TOKEN_D2H_BYTES
            )
            and capture.embedding.embedding_lookup_call_count == MODE530_INVOKES
            and capture.embedding.host_hidden_ingress_call_count == 0
            and capture.embedding.staged_resource_count == 1
            and capture.embedding.all_staged_resources_released is True
            and execution.block_stage_arena_allocation_count
            == BLOCK_STAGE_ALLOCATIONS
            and execution.block_stage_buffer_copy_h2d_event_count
            == BLOCK_STAGE_H2D_EVENTS
            and execution.block_stage_resource_count == 1
            and execution.final_committed_lengths == (22,) * 12
            and execution.hot_h2d_event_count == 0
            and execution.hot_d2h_event_count == TOKEN_D2H_EVENTS
            and execution.layer_norm_resource_count == 1
            and execution.layer_norm_arena_allocation_count == 1
            and execution.all_tracked_resources_released is True
            and execution.context_live_allocations_after_request == 0
            and execution.adb_in_window == 0
            and execution.invoke_inventory == EXPECTED_INVENTORY
            and execution.same_session is True
            and tuple(item.resident_invokes for item in invocations)
            == tuple(range(
                expected_first_invoke,
                expected_first_invoke + TOTAL_INVOKES,
            ))
            and all(_physical_invocation_exact(item) for item in invocations)
        )
    except BaseException:
        return False


def capture_locked_once(
    model: generation.ResidentGPT2Q8GenerationModel,
    runner: I128MeasuredRunner,
) -> LockedI128Capture:
    """Run the authority prompt/full16 once through the sole public API."""

    if type(runner) is not I128MeasuredRunner or runner.context.is_board is not True:
        _fail()
    runner.reset_measurements()
    guard = ChainWindowGuard()
    guard.open(at_request_id=runner.context.request_event_mark())
    try:
        result = model.generate_resident_from_ids(
            runner,
            i111.EXPECTED_PROMPT,
            max_new_tokens=16,
            use_i128_fused_blocks=True,
        )
        runner.finish_i128_request()
    finally:
        guard.close(at_request_id=runner.context.request_event_mark())
    capture = LockedI128Capture(
        result=result,
        execution=runner.i128_execution_measurements(guard),
        embedding=runner.embedding_measurements,
        token=runner.i126_token_measurements,
    )
    if not validate_measured_i128(capture):
        _fail()
    return capture
