"""Variable-length measured text driver for the I136 physical campaign.

This module owns its timing and invocation algebra.  In particular, it does
not call the fixed 22-step/16-token finishers or validators from I128/I130.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
import time
from typing import Any, Callable, Final, NoReturn

from helion._compiler.qualcomm import resident_gpt2_generation as generation
from helion._compiler.qualcomm import resident_gpt2_text as text
from helion._compiler.qualcomm.device import i128_block_plan as block_plan
from helion._compiler.qualcomm.device.hexagon_bridge import ChainWindowGuard
from test import qualcomm_e2e_m11_i128_r1q_formal_fused_block_board_driver as formal
from test import qualcomm_e2e_m11_i129_r1r_session_residency_driver as i129
from test import qualcomm_e2e_m11_i136_heterogeneous_text_contract as contract


CALLBACK_ACCOUNTING: Final = "SYNCHRONOUS_TEXT_CALLBACK_INCLUSIVE_NO_SUBTRACTION"
BLOCKS_PER_STEP: Final = 12


class I136VariableTextError(RuntimeError):
    pass


def _fail() -> NoReturn:
    raise I136VariableTextError("i136 variable text driver refused") from None


@dataclass(frozen=True, slots=True)
class I136VariableTextTiming:
    setup_ns: int
    prefix_prefill_ns: int
    first_token_step_ns: int
    internal_token_ready_ttft_ns: int
    caller_visible_ttft_ns: int
    token_ready_interval_ns: tuple[int, ...]
    delivery_interval_ns: tuple[int, ...]
    decode_ns: int
    teardown_ns: int
    return_tail_ns: int
    request_wall_ns: int
    first_delivery_delta_vs_internal_ready_ns: int
    transformer_step_count: int
    generated_token_count: int
    decode_token_count: int
    decode_tokens_per_second: float
    end_to_end_tokens_per_second: float
    callback_accounting: str = CALLBACK_ACCOUNTING


@dataclass(frozen=True, slots=True)
class I136VariableRawRequest:
    case: contract.I136TextCase
    result: text.ResidentGPT2TextGenerationResult
    events: tuple[text.ResidentGPT2TextStreamEvent, ...]
    timing: I136VariableTextTiming
    execution: i129.I129RequestExecution


@dataclass(frozen=True, slots=True)
class I136VariableCampaign:
    cold_stage: i129.I129ColdStage
    requests: tuple[I136VariableRawRequest, ...]
    expected_total_invokes: int
    observed_total_invokes: int
    persistent_identity_sha256: str
    distinct_request_state_count: int
    live_allocations_after_close: int
    text_session_closed: bool
    topology_verified: bool
    physical_execution_required: bool = True


class I136VariableTextTimedRunner(i129.I129TimedMeasuredRunner):
    """Timestamp UTF-8 callback entry and finish from observed L/G only."""

    def __init__(
        self, delegate: Any, context: Any,
        *, clock_ns: Callable[[], int] = time.perf_counter_ns,
    ) -> None:
        super().__init__(delegate, context, clock_ns=clock_ns)
        self._delivery_entry_ns: list[int] = []
        self._delivery_events: list[text.ResidentGPT2TextStreamEvent] = []

    def begin_timed_request(self) -> None:
        super().begin_timed_request()
        self._delivery_entry_ns = []
        self._delivery_events = []

    def delivery_sink(self, event: text.ResidentGPT2TextStreamEvent) -> None:
        entry_ns = self._now()
        if type(event) is not text.ResidentGPT2TextStreamEvent:
            _fail()
        self._delivery_entry_ns.append(entry_ns)
        self._delivery_events.append(event)

    def finish_variable_text_request(
        self,
        result: text.ResidentGPT2TextGenerationResult,
        case: contract.I136TextCase,
    ) -> tuple[I136VariableTextTiming, tuple[text.ResidentGPT2TextStreamEvent, ...]]:
        if (
            not self._request_active
            or type(result) is not text.ResidentGPT2TextGenerationResult
        ):
            _fail()
        token_result = result.token_result
        call_start = self._call_start_ns
        steps = tuple(self._step_start_ns)
        ready = tuple(self._token_ready_ns)
        entries = tuple(self._delivery_entry_ns)
        events = tuple(self._delivery_events)
        generated_count = len(token_result.generated_token_ids)
        prompt_length = len(token_result.prompt_token_ids)
        expected_steps = prompt_length + generated_count - 1

        # Only close the generic measurement window.  The inherited timing
        # finish is intentionally bypassed because it fixes 22/16.
        formal.I128MeasuredRunner.finish_i128_request(self)
        call_end = self._now()
        self._request_active = False
        first_generation_step = prompt_length - 1
        if (
            type(case) is not contract.I136TextCase
            or type(call_start) is not int
            or generated_count <= 0
            or len(steps) != expected_steps
            or len(ready) != generated_count
            or len(entries) != generated_count
            or events != result.events
            or token_result.prompt_token_ids != case.prompt_token_ids
            or token_result.generated_token_ids != case.expected_generated_token_ids
            or result.generated_text != case.expected_generated_text
            or tuple(event.token_index for event in events)
            != tuple(range(generated_count))
            or tuple(event.token_id for event in events)
            != token_result.generated_token_ids
            or tuple(event.ingress_position for event in events)
            != tuple(first_generation_step + index for index in range(generated_count))
            or any(
                not ready[index] <= entries[index]
                for index in range(generated_count)
            )
            or any(not entries[index] < steps[prompt_length + index]
                   for index in range(generated_count - 1))
            or not call_start < steps[0] <= steps[first_generation_step] < ready[0]
            or not entries[-1] < call_end
        ):
            _fail()

        ready_intervals = tuple(right - left for left, right in zip(ready, ready[1:]))
        delivery_intervals = tuple(
            right - left for left, right in zip(entries, entries[1:])
        )
        setup = steps[0] - call_start
        prefix = steps[first_generation_step] - steps[0]
        first = ready[0] - steps[first_generation_step]
        internal_ttft = ready[0] - call_start
        caller_ttft = entries[0] - call_start
        decode = ready[-1] - ready[0]
        teardown = call_end - ready[-1]
        return_tail = call_end - entries[-1]
        wall = call_end - call_start
        delta = entries[0] - ready[0]
        if (
            any(type(value) is not int or value <= 0 for value in (
                setup, first, internal_ttft, caller_ttft, teardown,
                return_tail, wall, *ready_intervals, *delivery_intervals,
            ))
            or type(prefix) is not int or prefix < 0
            or type(decode) is not int or decode < 0
            or type(delta) is not int or delta < 0
            or internal_ttft != setup + prefix + first
            or decode != sum(ready_intervals)
            or wall != internal_ttft + decode + teardown
            or wall != caller_ttft + sum(delivery_intervals) + return_tail
        ):
            _fail()
        decode_count = generated_count - 1
        return I136VariableTextTiming(
            setup, prefix, first, internal_ttft, caller_ttft,
            ready_intervals, delivery_intervals, decode, teardown, return_tail,
            wall, delta, expected_steps, generated_count, decode_count,
            (0.0 if decode_count == 0 else decode_count * 1_000_000_000.0 / decode),
            generated_count * 1_000_000_000.0 / wall,
        ), events

    def abort_timed_request(self) -> None:
        super().abort_timed_request()
        self._delivery_entry_ns = []
        self._delivery_events = []


def variable_step_slices(
    prompt_length: int, generated_count: int
) -> tuple[tuple[int, int, int | None], ...]:
    if type(prompt_length) is not int or type(generated_count) is not int:
        _fail()
    if prompt_length <= 0 or generated_count <= 0:
        _fail()
    total_steps = prompt_length + generated_count - 1
    if total_steps > contract.MAX_TRANSFORMER_STEPS:
        _fail()
    cursor = 0
    slices = []
    first_generation_step = prompt_length - 1
    for step in range(total_steps):
        final_ln = cursor + 1 + BLOCKS_PER_STEP
        selection = final_ln + 1 if step >= first_generation_step else None
        slices.append((cursor, final_ln, selection))
        cursor = final_ln + 1 + (selection is not None)
    expected = 14 * total_steps + generated_count
    if cursor != expected:
        _fail()
    return tuple(slices)


def variable_timing_exact(
    value: object, case: contract.I136TextCase
) -> bool:
    try:
        generated = case.expected_generated_count
        decode_count = generated - 1
        return bool(
            type(value) is I136VariableTextTiming
            and value.transformer_step_count == case.expected_transformer_steps
            and value.generated_token_count == generated
            and value.decode_token_count == decode_count
            and len(value.token_ready_interval_ns) == decode_count
            and len(value.delivery_interval_ns) == decode_count
            and all(type(item) is int and item > 0 for item in (
                value.setup_ns, value.first_token_step_ns,
                value.internal_token_ready_ttft_ns, value.caller_visible_ttft_ns,
                value.teardown_ns, value.return_tail_ns, value.request_wall_ns,
                *value.token_ready_interval_ns, *value.delivery_interval_ns,
            ))
            and type(value.prefix_prefill_ns) is int
            and value.prefix_prefill_ns >= 0
            and type(value.decode_ns) is int and value.decode_ns >= 0
            and value.internal_token_ready_ttft_ns
            == value.setup_ns + value.prefix_prefill_ns + value.first_token_step_ns
            and value.decode_ns == sum(value.token_ready_interval_ns)
            and value.request_wall_ns
            == value.internal_token_ready_ttft_ns + value.decode_ns + value.teardown_ns
            and value.request_wall_ns
            == value.caller_visible_ttft_ns
            + sum(value.delivery_interval_ns) + value.return_tail_ns
            and value.first_delivery_delta_vs_internal_ready_ns
            == value.caller_visible_ttft_ns - value.internal_token_ready_ttft_ns
            and value.first_delivery_delta_vs_internal_ready_ns >= 0
            and value.callback_accounting == CALLBACK_ACCOUNTING
            and (
                value.decode_tokens_per_second == 0.0
                if decode_count == 0
                else math.isclose(
                    value.decode_tokens_per_second,
                    decode_count * 1_000_000_000.0 / value.decode_ns,
                    rel_tol=0.0, abs_tol=0.0,
                )
            )
            and math.isclose(
                value.end_to_end_tokens_per_second,
                generated * 1_000_000_000.0 / value.request_wall_ns,
                rel_tol=0.0, abs_tol=0.0,
            )
        )
    except BaseException:
        return False


def guard_envelope_exact(value: object) -> bool:
    """Accept only a closed, zero-ADB measured request window."""
    try:
        return bool(
            type(value) is ChainWindowGuard
            and type(value.opened_at) is int
            and type(value.closed_at) is int
            and value.opened_at <= value.closed_at
            and value.is_open is False
            and value.adb_in_window == 0
        )
    except BaseException:
        return False


def validate_variable_topology(
    raw: I136VariableRawRequest, *, expected_first_invoke: int
) -> bool:
    """Validate exact physical modes/identities for arbitrary admitted L/G."""
    try:
        if type(raw) is not I136VariableRawRequest or expected_first_invoke < 1:
            return False
        case, result, execution = raw.case, raw.result, raw.execution
        token_result = result.token_result
        generated = token_result.generated_token_ids
        generated_count = len(generated)
        steps = variable_step_slices(len(case.prompt_token_ids), generated_count)
        invocations = execution.invocations
        feed = token_result.prompt_token_ids + generated[:-1]
        if len(invocations) != case.expected_invoke_count or len(feed) != len(steps):
            return False
        bundle_label = state_label = None
        wte = wpe = gamma = beta = None
        for step, (start, final_index, selection_index) in enumerate(steps):
            embedding = invocations[start]
            if not (
                embedding.kernel_id == "f_i123_embedding_lookup_add_f32"
                and embedding.requested_mode == embedding.reply_mode == 530
                and (
                    embedding.requested_M,
                    embedding.requested_N,
                    embedding.requested_K,
                )
                == (feed[step], step, 768)
                and embedding.n_inputs == 2
                and tuple(value.span for value in embedding.inputs)
                == (154_389_504, 3_145_728)
                and embedding.output is not None and embedding.output.span == 3_072
            ):
                return False
            if wte is None:
                wte, wpe = embedding.inputs
            elif embedding.inputs != (wte, wpe):
                return False
            prior = embedding.output
            for layer in range(BLOCKS_PER_STEP):
                item = invocations[start + 1 + layer]
                bundle, state = item.inputs[:2]
                if bundle_label is None:
                    bundle_label = bundle.storage_label
                    state_label = state.storage_label
                if not (
                    item.kernel_id == block_plan.I128_KERNEL_ID
                    and item.requested_mode == item.reply_mode == block_plan.I128_MODE
                    and (item.requested_M, item.requested_N, item.requested_K)
                    == (step, block_plan.I128_KV_CAPACITY, block_plan.I128_ROW_ELEMENTS)
                    and item.n_inputs == 3
                    and tuple(value.span for value in item.inputs)
                    == (block_plan.I128_BUNDLE_BYTES,
                        block_plan.I128_MUTABLE_LAYER_BYTES, 3_072)
                    and bundle.storage_label == bundle_label
                    and state.storage_label == state_label
                    and bundle_label != state_label
                    and bundle.byte_offset == layer * block_plan.I128_BUNDLE_BYTES
                    and state.byte_offset == layer * block_plan.I128_MUTABLE_LAYER_BYTES
                    and item.inputs[2] == prior and item.output is not None
                    and item.output.span == 3_072
                ):
                    return False
                prior = item.output
            final_ln = invocations[final_index]
            if gamma is None:
                gamma, beta = final_ln.inputs[1:]
            if not (
                final_ln.kernel_id == "f_a6_layernorm_f32"
                and final_ln.requested_mode == final_ln.reply_mode == 528
                and (final_ln.requested_M, final_ln.requested_N, final_ln.requested_K)
                == (1, 768, 0)
                and final_ln.n_inputs == 3
                and tuple(value.span for value in final_ln.inputs) == (3_072,) * 3
                and final_ln.inputs[0] == prior
                and final_ln.inputs[1:] == (gamma, beta)
                and gamma.storage_label == beta.storage_label
                and gamma.byte_offset == 0 and beta.byte_offset == 3_072
                and final_ln.output is not None and final_ln.output.span == 3_072
            ):
                return False
            if selection_index is not None:
                selection = invocations[selection_index]
                if not (
                    selection.kernel_id == "f_i126_tied_wte_token_argmax_i32"
                    and selection.requested_mode == selection.reply_mode == 532
                    and (
                        selection.requested_M,
                        selection.requested_N,
                        selection.requested_K,
                    )
                    == (1, 50_257, 768)
                    and selection.n_inputs == 2
                    and tuple(value.span for value in selection.inputs)
                    == (3_072, 154_389_504)
                    and selection.inputs[0] == final_ln.output
                    and selection.inputs[1] == wte
                    and selection.output is not None and selection.output.span == 4
                ):
                    return False
        expected_inventory = tuple(sorted({
            "f_i123_embedding_lookup_add_f32": len(steps),
            block_plan.I128_KERNEL_ID: len(steps) * BLOCKS_PER_STEP,
            "f_a6_layernorm_f32": len(steps),
            "f_i126_tied_wte_token_argmax_i32": generated_count,
        }.items()))
        return bool(
            type(result) is text.ResidentGPT2TextGenerationResult
            and raw.events == result.events
            and variable_timing_exact(raw.timing, case)
            and type(token_result) is generation.ResidentGPT2TokenOnlyGenerationResult
            and token_result.prompt_token_ids == case.prompt_token_ids
            and generated == case.expected_generated_token_ids
            and token_result.all_token_ids == case.prompt_token_ids + generated
            and token_result.max_new_tokens == case.max_new_tokens
            and token_result.eos_token_id == case.eos_token_id
            and token_result.finish_reason
            == ("eos" if case.eos_token_id is not None else "max_new_tokens")
            and result.generated_text == case.expected_generated_text
            and result.utf8_replacement_emitted is False
            and tuple(event.raw_bytes.hex() for event in result.events)
            == case.expected_generated_raw_byte_hex
            and tuple(event.text_delta for event in result.events)
            == case.expected_text_deltas
            and tuple(event.token_index for event in result.events)
            == tuple(range(generated_count))
            and tuple(event.token_id for event in result.events) == generated
            and tuple(event.ingress_position for event in result.events)
            == tuple(len(case.prompt_token_ids) - 1 + index
                     for index in range(generated_count))
            and tuple(event.eos_text_suppressed for event in result.events)
            == tuple(
                case.eos_token_id is not None and token == case.eos_token_id
                for token in generated
            )
            and tuple(event.utf8_replacement_emitted for event in result.events)
            == (False,) * generated_count
            and tuple(event.final for event in result.events)
            == (False,) * (generated_count - 1) + (True,)
            and token_result.transformer_step_count == len(steps)
            and token_result.token_only_selection_count == generated_count
            and token_result.token_d2h_byte_count == 4 * generated_count
            and token_result.host_hidden_ingress_count == 0
            and token_result.terminal_hidden_materialization_count == 0
            and token_result.full_logits_materialization_count == 0
            and execution.state_allocation_count == 1
            and execution.state_h2d_event_count == 12
            and execution.state_released is True
            and execution.final_committed_lengths == (len(steps),) * 12
            and execution.hot_h2d_event_count == 0
            and execution.hot_d2h_event_count == generated_count
            and execution.token.token_select_invoke_count == generated_count
            and execution.token.token_materialization_count == generated_count
            and execution.token.token_d2h_event_count == generated_count
            and execution.token.token_d2h_byte_count == 4 * generated_count
            and execution.embedding_lookup_count == len(steps)
            and execution.persistent_live_allocations_after_request
            == i129.PERSISTENT_ALLOCATION_COUNT
            and execution.persistent_resources_live is True
            and guard_envelope_exact(execution.guard)
            and execution.same_session_within_request is True
            and tuple(sorted(Counter(item.kernel_id for item in invocations).items()))
            == expected_inventory
            and tuple(item.resident_invokes for item in invocations)
            == tuple(range(expected_first_invoke,
                           expected_first_invoke + case.expected_invoke_count))
            and all(formal._physical_invocation_exact(item) for item in invocations)
        )
    except BaseException:
        return False


def run_i136_text_campaign(
    model: generation.ResidentGPT2Q8GenerationModel,
    runner: I136VariableTextTimedRunner,
    tokenizer: text.PinnedLocalGPT2Tokenizer,
) -> I136VariableCampaign:
    """Run all five cases once in one owner; the physical parent calls this once."""
    if (
        type(runner) is not I136VariableTextTimedRunner
        or runner.context.is_board is not True
    ):
        _fail()
    cold_start = runner._clock_ns()
    session: text.ResidentGPT2TextSession | None = None
    try:
        session = text.ResidentGPT2TextSession(model, runner, tokenizer)
        cold_end = runner._clock_ns()
        if cold_end <= cold_start:
            _fail()
        cold = i129.I129ColdStage(
            cold_end - cold_start,
            runner.cold_embedding_allocations, runner.cold_embedding_h2d,
            runner.cold_immutable_allocations, runner.cold_immutable_h2d,
            runner.cold_final_ln_allocations, runner.cold_final_ln_h2d,
            len(runner.context.live_allocation_ids()),
        )
    except BaseException:
        if session is not None:
            session.close()
        raise
    raws = []
    try:
        for case in contract.I136_TEXT_CASES:
            guard = ChainWindowGuard()
            guard.open(at_request_id=runner.context.request_event_mark())
            runner.begin_timed_request()
            try:
                result = session.generate(
                    case.prompt, max_new_tokens=case.max_new_tokens,
                    text_sink=runner.delivery_sink, eos_token_id=case.eos_token_id,
                )
                timing, events = runner.finish_variable_text_request(result, case)
            except BaseException:
                runner.abort_timed_request()
                raise
            finally:
                guard.close(at_request_id=runner.context.request_event_mark())
            raws.append(I136VariableRawRequest(
                case, result, events, timing, runner.request_execution(guard)
            ))
    finally:
        session.close()
    live_after_close = len(runner.context.live_allocation_ids())
    cursor = 1
    valid = True
    for raw in raws:
        valid = valid and validate_variable_topology(raw, expected_first_invoke=cursor)
        cursor += raw.case.expected_invoke_count
    signatures = tuple(i129._persistent_identity_sha256(raw.execution.invocations)
                       for raw in raws)
    state_labels = {raw.execution.state_allocation_label for raw in raws}
    session_labels = {raw.execution.session_label for raw in raws}
    observed_total = sum(len(raw.execution.invocations) for raw in raws)
    valid = bool(
        valid and len(raws) == len(contract.I136_TEXT_CASES)
        and len(set(signatures)) == 1
        and all(len(signature) == 64 for signature in signatures)
        and len(state_labels) == len(raws)
        and all(len(label) == 64 for label in state_labels)
        and len(session_labels) == 1 and bool(next(iter(session_labels), ""))
        and observed_total == contract.I136_EXPECTED_SESSION_INVOKES == 659
        and session.closed is True
        and live_after_close == 0
        and cold.embedding_allocations == 2 and cold.embedding_h2d_events == 38
        and cold.immutable_allocations == 1 and cold.immutable_h2d_events == 24
        and cold.final_ln_allocations == 1 and cold.final_ln_h2d_events == 1
        and cold.live_allocations == i129.PERSISTENT_ALLOCATION_COUNT
    )
    if not valid:
        _fail()
    return I136VariableCampaign(
        cold, tuple(raws), contract.I136_EXPECTED_SESSION_INVOKES,
        observed_total, signatures[0],
        len(state_labels), live_after_close, session.closed, True,
    )
