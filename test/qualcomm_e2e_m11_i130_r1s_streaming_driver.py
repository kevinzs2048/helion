"""I130 physical ruler for immediate token-ID callback delivery."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
import time
from typing import Any, Callable, Final, NoReturn

from helion._compiler.qualcomm import resident_gpt2_generation as generation
from helion._compiler.qualcomm import (
    resident_gpt2_experimental_canonical_prefix_measured_q8 as measured,
)
from helion._compiler.qualcomm.device.hexagon_bridge import ChainWindowGuard
from test import (
    qualcomm_e2e_m11_i111_r1a_full16_token_sequence_reference_admission as i111,
)
from test import (
    qualcomm_e2e_m11_i128_r1q_formal_fused_block_board_driver as formal,
)
from test import qualcomm_e2e_m11_i128_r1q_request_perf_driver as perf
from test import qualcomm_e2e_m11_i129_r1r_session_residency_driver as i129


SCHEMA: Final = "qualcomm-e2e-m11-i130-r1s-token-id-streaming-w1-n5-v1"
PURPOSE: Final = "M11-R1S-I130-TOKEN-ID-CALLBACK-STREAMING-W1-N5"
STATUS: Final = "I130_TOKEN_ID_STREAMING_MEASURED_RELEASE_BLOCKED"
I129_CALLER_VISIBLE_WALL_P50_NS: Final = 44_414_920_029
I129_INTERNAL_TTFT_P50_NS: Final = 10_555_420_097
CALLBACK_ACCOUNTING: Final = "SYNCHRONOUS_CALLBACK_INCLUSIVE_NO_SUBTRACTION"


class I130StreamingError(RuntimeError):
    pass


def _fail() -> NoReturn:
    raise I130StreamingError("i130 streaming campaign refused") from None


@dataclass(frozen=True, slots=True)
class I130StreamingTiming:
    setup_ns: int
    prefix_prefill_ns: int
    first_token_step_ns: int
    internal_token_ready_ttft_ns: int
    decode_ns: int
    teardown_ns: int
    token_ready_interval_ns: tuple[int, ...]
    decode_token_count: int
    generated_token_count: int
    decode_tokens_per_second: float
    end_to_end_tokens_per_second: float
    caller_visible_ttft_ns: int
    delivery_interval_ns: tuple[int, ...]
    return_tail_ns: int
    request_wall_ns: int
    first_delivery_delta_vs_internal_ready_ns: int
    streaming_supported: bool
    callback_accounting: str


@dataclass(frozen=True, slots=True)
class I130RawRequest:
    result: generation.ResidentGPT2TokenOnlyGenerationResult
    events: tuple[generation.ResidentGPT2StreamToken, ...]
    timing: I130StreamingTiming
    execution: i129.I129RequestExecution


@dataclass(frozen=True, slots=True)
class I130StreamingSample:
    request_ordinal: int
    warmup: bool
    timing: I130StreamingTiming
    internal_token_ready_ttft_ns: int
    caller_visible_ttft_ns: int
    first_delivery_delta_ns: int
    generated_token_ids: tuple[int, ...]
    delivered_events: tuple[generation.ResidentGPT2StreamToken, ...]
    first_resident_invoke: int
    last_resident_invoke: int
    total_invoke_count: int
    state_allocation_count: int
    state_h2d_event_count: int
    state_released: bool
    final_committed_lengths: tuple[int, ...]
    hot_h2d_event_count: int
    token_d2h_event_count: int
    token_d2h_byte_count: int
    persistent_live_allocations_after_request: int
    persistent_resources_live: bool
    state_allocation_label: str
    session_label: str
    persistent_identity_sha256: str
    topology_verified: bool


@dataclass(frozen=True, slots=True)
class I130StreamingAggregate:
    measured_request_count: int
    internal_token_ready_ttft_p50_ns: int
    caller_visible_ttft_p50_ns: int
    delivery_interval_p50_ns: int
    request_wall_p50_ns: int
    return_tail_p50_ns: int
    first_delivery_delta_vs_internal_ready_p50_ns: int
    caller_visible_ttft_cv: float
    request_wall_cv: float
    caller_ttft_speedup_vs_i129_batch_wall: float
    caller_ttft_ratio_vs_i129_internal_ttft: float
    caller_ttft_delta_vs_i129_internal_ttft_ns: int


@dataclass(frozen=True, slots=True)
class I130StreamingCampaign:
    schema: str
    purpose: str
    status: str
    cold_stage: i129.I129ColdStage
    warmup: I130StreamingSample
    samples: tuple[I130StreamingSample, ...]
    aggregate: I130StreamingAggregate
    persistent_identities_stable: bool
    request_state_identities_distinct: bool
    live_allocations_after_owner_close: int
    token_id_streaming: bool
    detokenization_included: bool
    complete_board_e2e: bool
    qualification_authorized: bool
    performance_threshold_defined: bool
    performance_gate_met: bool
    release_blocked: bool


class I130StreamingTimedRunner(i129.I129TimedMeasuredRunner):
    """Timestamp callback entry in the same monotonic domain as token D2H."""

    def __init__(
        self, delegate: Any, context: Any,
        *, clock_ns: Callable[[], int] = time.perf_counter_ns,
    ) -> None:
        super().__init__(delegate, context, clock_ns=clock_ns)
        self._delivery_entry_ns: list[int] = []
        self._delivery_events: list[generation.ResidentGPT2StreamToken] = []

    def begin_timed_request(self) -> None:
        super().begin_timed_request()
        self._delivery_entry_ns = []
        self._delivery_events = []

    def delivery_sink(self, event: generation.ResidentGPT2StreamToken) -> None:
        entry_ns = self._now()
        if type(event) is not generation.ResidentGPT2StreamToken:
            _fail()
        self._delivery_entry_ns.append(entry_ns)
        self._delivery_events.append(event)

    def finish_streaming_request(
        self,
        result: generation.ResidentGPT2TokenOnlyGenerationResult,
    ) -> tuple[I130StreamingTiming, tuple[generation.ResidentGPT2StreamToken, ...]]:
        call_start = self._call_start_ns
        entries = tuple(self._delivery_entry_ns)
        events = tuple(self._delivery_events)
        ready = tuple(self._token_ready_ns)
        steps = tuple(self._step_start_ns)
        internal = super().finish_timed_request()
        if (
            type(result) is not generation.ResidentGPT2TokenOnlyGenerationResult
            or type(call_start) is not int
            or len(entries) != 16
            or len(events) != 16
            or len(ready) != 16
            or len(steps) != formal.TRANSFORMER_STEPS
            or result.generated_token_ids != i111.EXPECTED_TOKENS
            or tuple(item.token_index for item in events) != tuple(range(16))
            or tuple(item.token_id for item in events) != result.generated_token_ids
            or tuple(item.ingress_position for item in events) != tuple(range(6, 22))
            or any(not ready[index] <= entries[index] for index in range(16))
            or any(not entries[index] < steps[7 + index] for index in range(15))
        ):
            _fail()
        delivery_intervals = tuple(
            right - left for left, right in zip(entries, entries[1:])
        )
        call_end = call_start + internal.request_wall_ns
        caller_ttft = entries[0] - call_start
        return_tail = call_end - entries[-1]
        delta = entries[0] - ready[0]
        if (
            any(type(value) is not int or value <= 0 for value in (
                caller_ttft, return_tail, *delivery_intervals,
            ))
            or type(delta) is not int
            or delta < 0
            or caller_ttft + sum(delivery_intervals) + return_tail
            != internal.request_wall_ns
        ):
            _fail()
        return I130StreamingTiming(
            setup_ns=internal.setup_ns,
            prefix_prefill_ns=internal.prefix_prefill_ns,
            first_token_step_ns=internal.first_token_step_ns,
            internal_token_ready_ttft_ns=internal.internal_ttft_ns,
            decode_ns=internal.decode_ns,
            teardown_ns=internal.teardown_ns,
            token_ready_interval_ns=internal.inter_token_ns,
            decode_token_count=internal.decode_token_count,
            generated_token_count=internal.generated_token_count,
            decode_tokens_per_second=internal.decode_tokens_per_second,
            end_to_end_tokens_per_second=internal.end_to_end_tokens_per_second,
            caller_visible_ttft_ns=caller_ttft,
            delivery_interval_ns=delivery_intervals,
            return_tail_ns=return_tail,
            request_wall_ns=internal.request_wall_ns,
            first_delivery_delta_vs_internal_ready_ns=delta,
            streaming_supported=True,
            callback_accounting=CALLBACK_ACCOUNTING,
        ), events


def _sample(ordinal: int, raw: I130RawRequest) -> I130StreamingSample:
    execution = raw.execution
    invocations = execution.invocations
    return I130StreamingSample(
        request_ordinal=ordinal,
        warmup=ordinal < perf.WARMUP_REQUESTS,
        timing=raw.timing,
        internal_token_ready_ttft_ns=raw.timing.internal_token_ready_ttft_ns,
        caller_visible_ttft_ns=raw.timing.caller_visible_ttft_ns,
        first_delivery_delta_ns=(
            raw.timing.first_delivery_delta_vs_internal_ready_ns
        ),
        generated_token_ids=raw.result.generated_token_ids,
        delivered_events=raw.events,
        first_resident_invoke=invocations[0].resident_invokes,
        last_resident_invoke=invocations[-1].resident_invokes,
        total_invoke_count=len(invocations),
        state_allocation_count=execution.state_allocation_count,
        state_h2d_event_count=execution.state_h2d_event_count,
        state_released=execution.state_released,
        final_committed_lengths=execution.final_committed_lengths,
        hot_h2d_event_count=execution.hot_h2d_event_count,
        token_d2h_event_count=execution.token.token_d2h_event_count,
        token_d2h_byte_count=execution.token.token_d2h_byte_count,
        persistent_live_allocations_after_request=(
            execution.persistent_live_allocations_after_request
        ),
        persistent_resources_live=execution.persistent_resources_live,
        state_allocation_label=execution.state_allocation_label,
        session_label=execution.session_label,
        persistent_identity_sha256=i129._persistent_identity_sha256(invocations),
        topology_verified=True,
    )


def _sample_exact(value: I130StreamingSample) -> bool:
    timing = value.timing
    return bool(
        type(value) is I130StreamingSample
        and type(timing) is I130StreamingTiming
        and timing.streaming_supported is True
        and timing.callback_accounting == CALLBACK_ACCOUNTING
        and timing.internal_token_ready_ttft_ns
        == timing.setup_ns + timing.prefix_prefill_ns + timing.first_token_step_ns
        and timing.decode_ns == sum(timing.token_ready_interval_ns)
        and timing.request_wall_ns
        == timing.internal_token_ready_ttft_ns + timing.decode_ns + timing.teardown_ns
        and len(timing.token_ready_interval_ns) == 15
        and timing.decode_token_count == 15
        and timing.generated_token_count == 16
        and all(type(item) is int and item > 0 for item in (
            timing.setup_ns,
            timing.prefix_prefill_ns,
            timing.first_token_step_ns,
            timing.internal_token_ready_ttft_ns,
            timing.decode_ns,
            timing.teardown_ns,
            timing.request_wall_ns,
            *timing.token_ready_interval_ns,
            *timing.delivery_interval_ns,
        ))
        and math.isclose(
            timing.decode_tokens_per_second,
            15 * 1_000_000_000.0 / timing.decode_ns,
            rel_tol=0.0,
            abs_tol=0.0,
        )
        and math.isclose(
            timing.end_to_end_tokens_per_second,
            16 * 1_000_000_000.0 / timing.request_wall_ns,
            rel_tol=0.0,
            abs_tol=0.0,
        )
        and value.internal_token_ready_ttft_ns
        == timing.internal_token_ready_ttft_ns
        and value.caller_visible_ttft_ns == timing.caller_visible_ttft_ns
        and value.first_delivery_delta_ns
        == timing.first_delivery_delta_vs_internal_ready_ns
        and value.caller_visible_ttft_ns - value.internal_token_ready_ttft_ns
        == value.first_delivery_delta_ns
        and timing.caller_visible_ttft_ns
        + sum(timing.delivery_interval_ns) + timing.return_tail_ns
        == timing.request_wall_ns
        and len(timing.delivery_interval_ns) == 15
        and timing.first_delivery_delta_vs_internal_ready_ns >= 0
        and value.generated_token_ids == i111.EXPECTED_TOKENS
        and value.delivered_events == tuple(
            generation.ResidentGPT2StreamToken(index, token, 6 + index)
            for index, token in enumerate(i111.EXPECTED_TOKENS)
        )
        and value.total_invoke_count == formal.TOTAL_INVOKES
        and value.state_allocation_count == 1
        and value.state_h2d_event_count == 12
        and value.state_released is True
        and value.final_committed_lengths == (22,) * 12
        and value.hot_h2d_event_count == 0
        and value.token_d2h_event_count == 16
        and value.token_d2h_byte_count == 64
        and value.persistent_live_allocations_after_request
        == i129.PERSISTENT_ALLOCATION_COUNT
        and value.persistent_resources_live is True
        and len(value.state_allocation_label) == 64
        and bool(value.session_label)
        and len(value.persistent_identity_sha256) == 64
        and value.topology_verified is True
    )


def _aggregate(
    samples: tuple[I130StreamingSample, ...]
) -> I130StreamingAggregate:
    if (
        type(samples) is not tuple
        or len(samples) != perf.MEASURED_REQUESTS
        or any(sample.warmup or not _sample_exact(sample) for sample in samples)
    ):
        _fail()
    caller = [sample.timing.caller_visible_ttft_ns for sample in samples]
    internal_ttft = [
        sample.timing.internal_token_ready_ttft_ns for sample in samples
    ]
    walls = [sample.timing.request_wall_ns for sample in samples]
    intervals = [
        value for sample in samples for value in sample.timing.delivery_interval_ns
    ]
    tails = [sample.timing.return_tail_ns for sample in samples]
    deltas = [
        sample.timing.first_delivery_delta_vs_internal_ready_ns
        for sample in samples
    ]
    caller_p50 = perf._median(caller)
    return I130StreamingAggregate(
        measured_request_count=perf.MEASURED_REQUESTS,
        internal_token_ready_ttft_p50_ns=perf._median(internal_ttft),
        caller_visible_ttft_p50_ns=caller_p50,
        delivery_interval_p50_ns=sorted(intervals)[len(intervals) // 2],
        request_wall_p50_ns=perf._median(walls),
        return_tail_p50_ns=perf._median(tails),
        first_delivery_delta_vs_internal_ready_p50_ns=perf._median(deltas),
        caller_visible_ttft_cv=perf._cv(caller),
        request_wall_cv=perf._cv(walls),
        caller_ttft_speedup_vs_i129_batch_wall=(
            I129_CALLER_VISIBLE_WALL_P50_NS / caller_p50
        ),
        caller_ttft_ratio_vs_i129_internal_ttft=(
            caller_p50 / I129_INTERNAL_TTFT_P50_NS
        ),
        caller_ttft_delta_vs_i129_internal_ttft_ns=(
            caller_p50 - I129_INTERNAL_TTFT_P50_NS
        ),
    )


def _validate_topology(
    ordinal: int,
    raw: I130RawRequest,
    cold: i129.I129ColdStage,
    runner: I130StreamingTimedRunner,
    live_after_close: int,
) -> bool:
    execution = raw.execution
    projected = formal.MeasuredI128Execution(
        block_stage_arena_allocation_count=(
            cold.immutable_allocations + execution.state_allocation_count
        ),
        block_stage_buffer_copy_h2d_event_count=(
            cold.immutable_h2d_events + execution.state_h2d_event_count
        ),
        block_stage_resource_count=1,
        final_committed_lengths=execution.final_committed_lengths,
        hot_h2d_event_count=execution.hot_h2d_event_count,
        hot_d2h_event_count=execution.hot_d2h_event_count,
        layer_norm_resource_count=1,
        layer_norm_arena_allocation_count=cold.final_ln_allocations,
        all_tracked_resources_released=True,
        context_live_allocations_after_request=live_after_close,
        guard_opened_at=execution.guard.opened_at,
        guard_closed_at=execution.guard.closed_at,
        adb_in_window=execution.guard.adb_in_window,
        invocations=execution.invocations,
        invoke_inventory=tuple(sorted(Counter(
            invoke.kernel_id for invoke in execution.invocations
        ).items())),
        same_session=execution.same_session_within_request,
    )
    capture = formal.LockedI128Capture(
        raw.result,
        projected,
        measured.MeasuredEmbeddingMeasurements(
            cold.embedding_allocations,
            cold.embedding_allocations,
            cold.embedding_h2d_events,
            execution.embedding_lookup_count,
            0,
            1,
            bool(runner.cold_embedding.released),
        ),
        execution.token,
    )
    return formal.validate_measured_i128(
        capture,
        expected_first_invoke=ordinal * formal.TOTAL_INVOKES + 1,
    )


def run_streaming_campaign(
    model: generation.ResidentGPT2Q8GenerationModel,
    runner: I130StreamingTimedRunner,
) -> I130StreamingCampaign:
    if type(runner) is not I130StreamingTimedRunner or runner.context.is_board is not True:
        _fail()
    cold_start = runner._clock_ns()
    session_model = model.create_i129_session_model(runner)
    cold_end = runner._clock_ns()
    if type(cold_start) is not int or type(cold_end) is not int or cold_end <= cold_start:
        _fail()
    cold = i129.I129ColdStage(
        wall_ns=cold_end - cold_start,
        embedding_allocations=runner.cold_embedding_allocations,
        embedding_h2d_events=runner.cold_embedding_h2d,
        immutable_allocations=runner.cold_immutable_allocations,
        immutable_h2d_events=runner.cold_immutable_h2d,
        final_ln_allocations=runner.cold_final_ln_allocations,
        final_ln_h2d_events=runner.cold_final_ln_h2d,
        live_allocations=len(runner.context.live_allocation_ids()),
    )
    raw: list[I130RawRequest] = []
    try:
        for _ordinal in range(perf.REQUESTS_PER_SESSION):
            guard = ChainWindowGuard()
            guard.open(at_request_id=runner.context.request_event_mark())
            runner.begin_timed_request()
            try:
                result = model.generate_resident_from_ids_streaming(
                    runner,
                    i111.EXPECTED_PROMPT,
                    max_new_tokens=16,
                    token_sink=runner.delivery_sink,
                    i129_session_model=session_model,
                )
                timing, events = runner.finish_streaming_request(result)
            except BaseException:
                runner.abort_timed_request()
                raise
            finally:
                guard.close(at_request_id=runner.context.request_event_mark())
            raw.append(I130RawRequest(
                result, events, timing, runner.request_execution(guard)
            ))
    finally:
        session_model.close()
    live_after_close = len(runner.context.live_allocation_ids())

    signatures = [
        i129._persistent_signature(item.execution.invocations) for item in raw
    ]
    state_labels = [item.execution.state_allocation_label for item in raw]
    session_labels = [item.execution.session_label for item in raw]
    stable = len(set(signatures)) == 1
    distinct_states = len(set(state_labels)) == perf.REQUESTS_PER_SESSION
    same_session = (
        len(set(session_labels)) == 1
        and bool(session_labels[0])
        and all(item.execution.same_session_within_request for item in raw)
    )
    persistent_released = all(
        owner is not None and bool(owner.released)
        for owner in (
            runner.cold_embedding,
            runner.cold_immutable,
            runner.cold_final_ln,
        )
    )
    samples: list[I130StreamingSample] = []
    for ordinal, item in enumerate(raw):
        sample = _sample(ordinal, item)
        if not (
            _validate_topology(ordinal, item, cold, runner, live_after_close)
            and _sample_exact(sample)
            and cold.embedding_allocations == 2
            and cold.embedding_h2d_events == 38
            and cold.immutable_allocations == 1
            and cold.immutable_h2d_events == 24
            and cold.final_ln_allocations == 1
            and cold.final_ln_h2d_events == 1
            and cold.live_allocations == i129.PERSISTENT_ALLOCATION_COUNT
        ):
            _fail()
        samples.append(sample)
    if not (
        stable and distinct_states and same_session and persistent_released
        and live_after_close == 0
    ):
        _fail()
    return I130StreamingCampaign(
        schema=SCHEMA,
        purpose=PURPOSE,
        status=STATUS,
        cold_stage=cold,
        warmup=samples[0],
        samples=tuple(samples[1:]),
        aggregate=_aggregate(tuple(samples[1:])),
        persistent_identities_stable=stable,
        request_state_identities_distinct=distinct_states,
        live_allocations_after_owner_close=live_after_close,
        token_id_streaming=True,
        detokenization_included=False,
        complete_board_e2e=True,
        qualification_authorized=False,
        performance_threshold_defined=False,
        performance_gate_met=False,
        release_blocked=True,
    )
