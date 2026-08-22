"""I129 physical ruler for session-scoped immutable I128 residency."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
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


SCHEMA: Final = "qualcomm-e2e-m11-i129-r1r-session-residency-w1-n5-v1"
PURPOSE: Final = "M11-R1R-I129-SESSION-IMMUTABLE-RESIDENCY-W1-N5"
STATUS: Final = "I129_SESSION_RESIDENCY_MEASURED_RELEASE_BLOCKED"
PERSISTENT_ALLOCATION_COUNT: Final = 4
I128_REQUEST_WALL_P50_NS: Final = 56_669_485_260
I128_INTERNAL_TTFT_P50_NS: Final = 22_722_405_684
I128_INTER_TOKEN_P50_NS: Final = 2_260_328_668
I128_DECODE_TOKENS_PER_SECOND_P50: Final = 0.44264494966122386


class I129ResidencyError(RuntimeError):
    pass


def _fail() -> NoReturn:
    raise I129ResidencyError("i129 session residency campaign refused") from None


@dataclass(frozen=True, slots=True)
class I129ColdStage:
    wall_ns: int
    embedding_allocations: int
    embedding_h2d_events: int
    immutable_allocations: int
    immutable_h2d_events: int
    final_ln_allocations: int
    final_ln_h2d_events: int
    live_allocations: int


@dataclass(frozen=True, slots=True)
class I129RequestExecution:
    state_allocation_count: int
    state_h2d_event_count: int
    state_released: bool
    final_committed_lengths: tuple[int, ...]
    hot_h2d_event_count: int
    hot_d2h_event_count: int
    persistent_live_allocations_after_request: int
    guard: ChainWindowGuard
    invocations: tuple[measured.MeasuredResidentInvocation, ...]
    token: measured.MeasuredI126TokenMeasurements
    embedding_lookup_count: int
    state_allocation_label: str
    session_label: str
    same_session_within_request: bool
    persistent_resources_live: bool


@dataclass(frozen=True, slots=True)
class I129RawRequest:
    result: generation.ResidentGPT2TokenOnlyGenerationResult
    timing: perf.I128RequestTiming
    execution: I129RequestExecution


@dataclass(frozen=True, slots=True)
class I129RequestSample:
    request_ordinal: int
    warmup: bool
    timing: perf.I128RequestTiming
    generated_token_ids: tuple[int, ...]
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
class I129ResidencyAggregate:
    measured_request_count: int
    request_wall_p50_ns: int
    internal_ttft_p50_ns: int
    decode_p50_ns: int
    inter_token_p50_ns: int
    decode_tokens_per_second_p50: float
    end_to_end_tokens_per_second_p50: float
    request_wall_cv: float
    internal_ttft_cv: float
    decode_cv: float
    request_wall_speedup_vs_i128: float
    internal_ttft_speedup_vs_i128: float
    inter_token_speedup_vs_i128: float
    decode_throughput_ratio_vs_i128: float


@dataclass(frozen=True, slots=True)
class I129ResidencyCampaign:
    schema: str
    purpose: str
    status: str
    cold_stage: I129ColdStage
    warmup: I129RequestSample
    samples: tuple[I129RequestSample, ...]
    aggregate: I129ResidencyAggregate
    persistent_identities_stable: bool
    request_state_identities_distinct: bool
    live_allocations_after_owner_close: int
    complete_board_e2e: bool
    qualification_authorized: bool
    performance_threshold_defined: bool
    performance_gate_met: bool
    release_blocked: bool


class I129TimedMeasuredRunner(perf.I128TimedMeasuredRunner):
    """Measure cold immutable staging and state-only warm requests separately."""

    def __init__(
        self, delegate: Any, context: Any,
        *, clock_ns: Callable[[], int] = time.perf_counter_ns,
    ) -> None:
        super().__init__(delegate, context, clock_ns=clock_ns)
        self.cold_embedding: Any | None = None
        self.cold_immutable: Any | None = None
        self.cold_final_ln: Any | None = None
        self.cold_embedding_allocations = 0
        self.cold_embedding_h2d = 0
        self.cold_immutable_allocations = 0
        self.cold_immutable_h2d = 0
        self.cold_final_ln_allocations = 0
        self.cold_final_ln_h2d = 0
        self.request_state: Any | None = None
        self.request_state_allocation_label: str | None = None
        self.request_state_allocations = 0
        self.request_state_h2d = 0

    def _measure_stage(self, operation: Any, *args: Any) -> tuple[Any, int, int]:
        log = self.context.session.event_log
        start = log.mark()
        before = set(self.context.live_allocation_ids())
        resource = operation(*args)
        end = log.mark()
        after = set(self.context.live_allocation_ids())
        return resource, len(after - before), log.count(
            "buffer_copy_h2d", start, end
        )

    def resident_embedding_arena(self, token_embedding: Any, position_embedding: Any):
        if self.cold_embedding is not None:
            _fail()
        value, allocs, h2d = self._measure_stage(
            self.delegate.resident_embedding_arena,
            token_embedding, position_embedding,
        )
        self.cold_embedding = value
        self.cold_embedding_allocations = allocs
        self.cold_embedding_h2d = h2d
        return value

    def resident_i129_immutable_block_arena(self, materials: Any):
        if self.cold_immutable is not None:
            _fail()
        value, allocs, h2d = self._measure_stage(
            self.delegate.resident_i129_immutable_block_arena, materials
        )
        self.cold_immutable = value
        self.cold_immutable_allocations = allocs
        self.cold_immutable_h2d = h2d
        return value

    def resident_ln_param_arena(self, pairs: Any):
        if self.cold_final_ln is not None:
            _fail()
        value, allocs, h2d = self._measure_stage(
            self.delegate.resident_ln_param_arena, pairs
        )
        self.cold_final_ln = value[0]
        self.cold_final_ln_allocations = allocs
        self.cold_final_ln_h2d = h2d
        return value

    def begin_timed_request(self) -> None:
        if self._request_active:
            _fail()
        measured.MeasuredHexagonDeviceRunner.reset_measurements(
            self, preserve_identity_labels=True
        )
        self._i128_arenas = None
        self._i128_stage_allocations = 0
        self._i128_stage_h2d = 0
        self._hot_start = None
        self._hot_end = None
        self.request_state = None
        self.request_state_allocation_label = None
        self.request_state_allocations = 0
        self.request_state_h2d = 0
        self._request_active = True
        self._last_clock_ns = None
        self._step_start_ns = []
        self._token_ready_ns = []
        self._call_start_ns = self._now()

    def resident_i129_request_state_arena(self):
        if self.request_state is not None:
            _fail()
        value, allocs, h2d = self._measure_stage(
            self.delegate.resident_i129_request_state_arena
        )
        self.request_state = value
        allocation_id = value._state_arena.storage.allocation_id
        if type(allocation_id) is not str or not allocation_id:
            _fail()
        # Preserve allocation uniqueness without emitting the backend's opaque ID.
        self.request_state_allocation_label = hashlib.sha256(
            b"i129-request-state\0" + allocation_id.encode("utf-8")
        ).hexdigest()
        self.request_state_allocations = allocs
        self.request_state_h2d = h2d
        return value

    def resident_i129_block_q8_m1(
        self, immutable: Any, state: Any, layer: int, position: int, hidden: Any
    ) -> Any:
        if immutable is not self.cold_immutable or state is not self.request_state:
            _fail()
        return self.delegate.resident_i129_block_q8_m1(
            immutable, state, layer, position, hidden
        )

    def request_execution(self, guard: ChainWindowGuard) -> I129RequestExecution:
        state = self.request_state
        if (
            state is None
            or self.request_state_allocation_label is None
            or self._hot_start is None
            or self._hot_end is None
        ):
            _fail()
        invocations = self.context.measured_invocations()
        mode533 = [item for item in invocations if item.requested_mode == 533]
        labels = {item.inputs[1].storage_label for item in mode533}
        if len(labels) != 1:
            _fail()
        session_labels = {
            item.session_label
            for item in invocations
            if item.session_identity_present
        }
        # These three owners account for four allocations: embedding owns WTE+WPE.
        persistent_owners = (
            self.cold_embedding,
            self.cold_immutable,
            self.cold_final_ln,
        )
        log = self.context.session.event_log
        return I129RequestExecution(
            state_allocation_count=self.request_state_allocations,
            state_h2d_event_count=self.request_state_h2d,
            state_released=bool(state.released),
            final_committed_lengths=tuple(state._committed_lengths),
            hot_h2d_event_count=log.count(
                "buffer_copy_h2d", self._hot_start, self._hot_end
            ),
            hot_d2h_event_count=log.count(
                "buffer_copy_d2h", self._hot_start, self._hot_end
            ),
            persistent_live_allocations_after_request=len(
                self.context.live_allocation_ids()
            ),
            guard=guard,
            invocations=invocations,
            token=self.i126_token_measurements,
            embedding_lookup_count=self._measurements.embedding_lookup_count,
            state_allocation_label=self.request_state_allocation_label,
            session_label=(
                next(iter(session_labels)) if len(session_labels) == 1 else ""
            ),
            same_session_within_request=(
                bool(invocations)
                and len(session_labels) == 1
                and all(item.session_identity_present for item in invocations)
            ),
            persistent_resources_live=all(
                owner is not None and not bool(owner.released)
                for owner in persistent_owners
            ),
        )


def _persistent_signature(
    invocations: tuple[measured.MeasuredResidentInvocation, ...]
) -> tuple[Any, ...]:
    def identity(value: measured.MeasuredResidentIdentity) -> tuple[Any, ...]:
        return (
            value.storage_label, value.generation,
            value.byte_offset, value.span,
        )

    embedding = next(item for item in invocations if item.requested_mode == 530)
    block = next(item for item in invocations if item.requested_mode == 533)
    final_ln = next(item for item in invocations if item.requested_mode == 528)
    return (
        identity(embedding.inputs[0]), identity(embedding.inputs[1]),
        identity(block.inputs[0]),
        identity(final_ln.inputs[1]), identity(final_ln.inputs[2]),
    )


def _persistent_identity_sha256(
    invocations: tuple[measured.MeasuredResidentInvocation, ...]
) -> str:
    payload = json.dumps(
        _persistent_signature(invocations),
        ensure_ascii=True, allow_nan=False, separators=(",", ":"),
    ).encode("ascii")
    return hashlib.sha256(b"i129-persistent-identity\0" + payload).hexdigest()


def _honest_sample(
    ordinal: int, raw: I129RawRequest
) -> I129RequestSample:
    execution = raw.execution
    invocations = execution.invocations
    return I129RequestSample(
        request_ordinal=ordinal,
        warmup=ordinal < perf.WARMUP_REQUESTS,
        timing=raw.timing,
        generated_token_ids=raw.result.generated_token_ids,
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
        persistent_identity_sha256=_persistent_identity_sha256(invocations),
        topology_verified=True,
    )


def _aggregate(
    samples: tuple[I129RequestSample, ...]
) -> I129ResidencyAggregate:
    if (
        type(samples) is not tuple
        or len(samples) != perf.MEASURED_REQUESTS
        or any(
            type(sample) is not I129RequestSample
            or sample.warmup
            or not sample.topology_verified
            or not perf._timing_exact(sample.timing)
            or sample.total_invoke_count != formal.TOTAL_INVOKES
            or sample.state_allocation_count != 1
            or sample.state_h2d_event_count != 12
            or sample.state_released is not True
            or sample.final_committed_lengths != (22,) * 12
            or sample.hot_h2d_event_count != 0
            or sample.token_d2h_event_count != 16
            or sample.token_d2h_byte_count != 64
            or sample.persistent_live_allocations_after_request
            != PERSISTENT_ALLOCATION_COUNT
            or sample.persistent_resources_live is not True
            or len(sample.state_allocation_label) != 64
            or not sample.session_label
            or len(sample.persistent_identity_sha256) != 64
            for sample in samples
        )
    ):
        _fail()
    timings = [sample.timing for sample in samples]
    walls = [item.request_wall_ns for item in timings]
    ttfts = [item.internal_ttft_ns for item in timings]
    decodes = [item.decode_ns for item in timings]
    inter = [value for item in timings for value in item.inter_token_ns]
    wall_p50 = perf._median(walls)
    ttft_p50 = perf._median(ttfts)
    decode_p50 = perf._median(decodes)
    inter_p50 = sorted(inter)[len(inter) // 2]
    decode_rate = perf._median([
        item.decode_tokens_per_second for item in timings
    ])
    e2e_rate = perf._median([
        item.end_to_end_tokens_per_second for item in timings
    ])
    return I129ResidencyAggregate(
        measured_request_count=perf.MEASURED_REQUESTS,
        request_wall_p50_ns=wall_p50,
        internal_ttft_p50_ns=ttft_p50,
        decode_p50_ns=decode_p50,
        inter_token_p50_ns=inter_p50,
        decode_tokens_per_second_p50=decode_rate,
        end_to_end_tokens_per_second_p50=e2e_rate,
        request_wall_cv=perf._cv(walls),
        internal_ttft_cv=perf._cv(ttfts),
        decode_cv=perf._cv(decodes),
        request_wall_speedup_vs_i128=I128_REQUEST_WALL_P50_NS / wall_p50,
        internal_ttft_speedup_vs_i128=I128_INTERNAL_TTFT_P50_NS / ttft_p50,
        inter_token_speedup_vs_i128=I128_INTER_TOKEN_P50_NS / inter_p50,
        decode_throughput_ratio_vs_i128=(
            decode_rate / I128_DECODE_TOKENS_PER_SECOND_P50
        ),
    )


def run_session_residency_campaign(
    model: generation.ResidentGPT2Q8GenerationModel,
    runner: I129TimedMeasuredRunner,
) -> I129ResidencyCampaign:
    if type(runner) is not I129TimedMeasuredRunner or runner.context.is_board is not True:
        _fail()
    cold_start = runner._clock_ns()
    session_model = model.create_i129_session_model(runner)
    cold_end = runner._clock_ns()
    if type(cold_start) is not int or type(cold_end) is not int or cold_end <= cold_start:
        _fail()
    cold = I129ColdStage(
        wall_ns=cold_end - cold_start,
        embedding_allocations=runner.cold_embedding_allocations,
        embedding_h2d_events=runner.cold_embedding_h2d,
        immutable_allocations=runner.cold_immutable_allocations,
        immutable_h2d_events=runner.cold_immutable_h2d,
        final_ln_allocations=runner.cold_final_ln_allocations,
        final_ln_h2d_events=runner.cold_final_ln_h2d,
        live_allocations=len(runner.context.live_allocation_ids()),
    )
    raw: list[I129RawRequest] = []
    try:
        for ordinal in range(perf.REQUESTS_PER_SESSION):
            guard = ChainWindowGuard()
            guard.open(at_request_id=runner.context.request_event_mark())
            runner.begin_timed_request()
            try:
                result = model.generate_resident_from_ids(
                    runner, i111.EXPECTED_PROMPT, max_new_tokens=16,
                    use_i128_fused_blocks=True,
                    i129_session_model=session_model,
                )
                timing = runner.finish_timed_request()
            except BaseException:
                runner.abort_timed_request()
                raise
            finally:
                guard.close(at_request_id=runner.context.request_event_mark())
            raw.append(I129RawRequest(
                result, timing, runner.request_execution(guard)
            ))
    finally:
        session_model.close()
    live_after_close = len(runner.context.live_allocation_ids())

    signatures = [_persistent_signature(item.execution.invocations) for item in raw]
    state_labels = [item.execution.state_allocation_label for item in raw]
    session_labels = [item.execution.session_label for item in raw]
    stable_signatures = len(set(signatures)) == 1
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
    samples: list[I129RequestSample] = []
    for ordinal, item in enumerate(raw):
        execution = item.execution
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
            same_session=item.execution.same_session_within_request,
        )
        capture = formal.LockedI128Capture(
            item.result,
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
        expected_first = ordinal * formal.TOTAL_INVOKES + 1
        if not (
            formal.validate_measured_i128(
                capture, expected_first_invoke=expected_first
            )
            and cold.embedding_allocations == 2
            and cold.embedding_h2d_events == 38
            and cold.immutable_allocations == 1
            and cold.immutable_h2d_events == 24
            and cold.final_ln_allocations == 1
            and cold.final_ln_h2d_events == 1
            and cold.live_allocations == PERSISTENT_ALLOCATION_COUNT
            and execution.state_allocation_count == 1
            and execution.state_h2d_event_count == 12
            and execution.state_released
            and execution.persistent_live_allocations_after_request
            == PERSISTENT_ALLOCATION_COUNT
            and execution.persistent_resources_live
        ):
            _fail()
        samples.append(_honest_sample(ordinal, item))
    if not (
        stable_signatures
        and distinct_states
        and same_session
        and persistent_released
        and live_after_close == 0
    ):
        _fail()
    warmup = samples[0]
    measured_samples = tuple(samples[1:])
    return I129ResidencyCampaign(
        schema=SCHEMA,
        purpose=PURPOSE,
        status=STATUS,
        cold_stage=cold,
        warmup=warmup,
        samples=measured_samples,
        aggregate=_aggregate(measured_samples),
        persistent_identities_stable=stable_signatures,
        request_state_identities_distinct=distinct_states,
        live_allocations_after_owner_close=live_after_close,
        complete_board_e2e=True,
        qualification_authorized=False,
        performance_threshold_defined=False,
        performance_gate_met=False,
        release_blocked=True,
    )
