"""I128-R1Q steady-session W1+N5 request performance campaign."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
import statistics
import time
from typing import Any, Callable, Final, NoReturn

from helion._compiler.qualcomm import resident_gpt2_generation as generation
from helion._compiler.qualcomm.device.hexagon_bridge import ChainWindowGuard
from test import (
    qualcomm_e2e_m11_i111_r1a_full16_token_sequence_reference_admission as i111,
)
from test import (
    qualcomm_e2e_m11_i128_r1q_formal_fused_block_board_driver as formal,
)


SCHEMA: Final = "qualcomm-e2e-m11-i128-r1q-request-perf-w1-n5-v1"
PURPOSE: Final = "M11-R1Q-I128-FUSED-BLOCK-REQUEST-PERF-W1-N5"
STATUS: Final = "I128_REQUEST_PERF_MEASURED_RELEASE_BLOCKED"
WARMUP_REQUESTS: Final = 1
MEASURED_REQUESTS: Final = 5
REQUESTS_PER_SESSION: Final = 6
TOTAL_SESSION_INVOKES: Final = REQUESTS_PER_SESSION * formal.TOTAL_INVOKES
DECODE_INTERVAL_COUNT: Final = 15

# Exact published I127-R1P physical baseline values.  These are comparison
# anchors, not thresholds: I128 publishes the measured ratios without turning
# them into a release gate.
I127_REQUEST_WALL_P50_NS: Final = 145_059_473_100
I127_INTERNAL_TTFT_P50_NS: Final = 51_124_187_414
I127_INTER_TOKEN_P50_NS: Final = 6_252_208_427
I127_DECODE_TOKENS_PER_SECOND_P50: Final = 0.15974233779696456


class I128PerfError(RuntimeError):
    pass


def _fail() -> NoReturn:
    raise I128PerfError("i128 request performance campaign refused") from None


def _canonical(value: object) -> bytes:
    try:
        return json.dumps(
            value, sort_keys=True, ensure_ascii=True, allow_nan=False,
            separators=(",", ":"),
        ).encode("ascii") + b"\n"
    except BaseException:
        _fail()


@dataclass(frozen=True, slots=True)
class I128RequestTiming:
    request_wall_ns: int
    setup_ns: int
    prefix_prefill_ns: int
    first_token_step_ns: int
    internal_ttft_ns: int
    caller_observed_ttft_ns: int
    decode_ns: int
    teardown_ns: int
    inter_token_ns: tuple[int, ...]
    decode_token_count: int
    generated_token_count: int
    decode_tokens_per_second: float
    end_to_end_tokens_per_second: float
    streaming_supported: bool


@dataclass(frozen=True, slots=True)
class I128RequestSample:
    request_ordinal: int
    warmup: bool
    timing: I128RequestTiming
    generated_token_ids: tuple[int, ...]
    first_resident_invoke: int
    last_resident_invoke: int
    total_invoke_count: int
    mode533_invoke_count: int
    hot_h2d_event_count: int
    token_d2h_event_count: int
    token_d2h_byte_count: int
    all_tracked_resources_released: bool
    context_live_allocations_after_request: int
    topology_verified: bool
    sample_domain_sha256: str


@dataclass(frozen=True, slots=True)
class I128PerfAggregate:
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
    request_wall_speedup_vs_i127: float
    internal_ttft_speedup_vs_i127: float
    inter_token_speedup_vs_i127: float
    decode_throughput_ratio_vs_i127: float
    performance_threshold_defined: bool
    performance_gate_met: bool


@dataclass(frozen=True, slots=True)
class I128PerfCampaign:
    schema: str
    purpose: str
    status: str
    timing_definition: str
    warmup: I128RequestSample
    samples: tuple[I128RequestSample, ...]
    aggregate: I128PerfAggregate
    complete_board_e2e: bool
    qualification_authorized: bool
    release_blocked: bool


@dataclass(frozen=True, slots=True)
class I128PerfCampaignCapture:
    campaign: I128PerfCampaign
    audit_capture: formal.LockedI128Capture


class I128TimedMeasuredRunner(formal.I128MeasuredRunner):
    """Add monotonic host boundaries without changing the I128 public path."""

    def __init__(
        self,
        delegate: Any,
        context: Any,
        *,
        clock_ns: Callable[[], int] = time.perf_counter_ns,
    ) -> None:
        super().__init__(delegate, context)
        if not callable(clock_ns):
            _fail()
        self._clock_ns = clock_ns
        self._request_active = False
        self._last_clock_ns: int | None = None
        self._call_start_ns: int | None = None
        self._step_start_ns: list[int] = []
        self._token_ready_ns: list[int] = []

    def _now(self) -> int:
        value = self._clock_ns()
        if type(value) is not int or value < 0:
            _fail()
        if self._last_clock_ns is not None and value < self._last_clock_ns:
            _fail()
        self._last_clock_ns = value
        return value

    def begin_timed_request(self) -> None:
        if self._request_active:
            _fail()
        super().reset_measurements()
        self._request_active = True
        self._last_clock_ns = None
        self._step_start_ns = []
        self._token_ready_ns = []
        self._call_start_ns = self._now()

    def resident_embedding_lookup_add(
        self, arena: Any, token_id: int, position: int
    ) -> Any:
        if not self._request_active:
            _fail()
        self._step_start_ns.append(self._now())
        return super().resident_embedding_lookup_add(arena, token_id, position)

    def materialize_resident_token_i32(
        self, value: Any, *, release: bool = True
    ) -> int:
        result = super().materialize_resident_token_i32(value, release=release)
        self._token_ready_ns.append(self._now())
        return result

    def finish_timed_request(self) -> I128RequestTiming:
        if not self._request_active:
            _fail()
        formal.I128MeasuredRunner.finish_i128_request(self)
        call_end = self._now()
        self._request_active = False
        call_start = self._call_start_ns
        steps = tuple(self._step_start_ns)
        tokens = tuple(self._token_ready_ns)
        if (
            type(call_start) is not int
            or len(steps) != formal.TRANSFORMER_STEPS
            or len(tokens) != formal.TOKEN_D2H_EVENTS
            or not call_start < steps[0] < steps[6] < tokens[0]
            or not tokens[0] < tokens[-1] < call_end
            or any(not steps[6 + index] < tokens[index]
                   for index in range(16))
        ):
            _fail()
        inter_token = tuple(
            right - left for left, right in zip(tokens, tokens[1:])
        )
        setup = steps[0] - call_start
        prefix = steps[6] - steps[0]
        first = tokens[0] - steps[6]
        internal_ttft = tokens[0] - call_start
        decode = tokens[-1] - tokens[0]
        teardown = call_end - tokens[-1]
        request_wall = call_end - call_start
        values = (
            request_wall, setup, prefix, first, internal_ttft, decode,
            teardown, *inter_token,
        )
        if any(type(value) is not int or value <= 0 for value in values):
            _fail()
        return I128RequestTiming(
            request_wall_ns=request_wall,
            setup_ns=setup,
            prefix_prefill_ns=prefix,
            first_token_step_ns=first,
            internal_ttft_ns=internal_ttft,
            caller_observed_ttft_ns=request_wall,
            decode_ns=decode,
            teardown_ns=teardown,
            inter_token_ns=inter_token,
            decode_token_count=DECODE_INTERVAL_COUNT,
            generated_token_count=16,
            decode_tokens_per_second=(
                DECODE_INTERVAL_COUNT * 1_000_000_000.0 / decode
            ),
            end_to_end_tokens_per_second=(
                16 * 1_000_000_000.0 / request_wall
            ),
            streaming_supported=False,
        )

    def abort_timed_request(self) -> None:
        self._request_active = False
        self._last_clock_ns = None
        self._call_start_ns = None
        self._step_start_ns = []
        self._token_ready_ns = []


def _timing_exact(value: I128RequestTiming) -> bool:
    try:
        return bool(
            type(value) is I128RequestTiming
            and len(value.inter_token_ns) == DECODE_INTERVAL_COUNT
            and value.internal_ttft_ns
            == value.setup_ns + value.prefix_prefill_ns
            + value.first_token_step_ns
            and value.decode_ns == sum(value.inter_token_ns)
            and value.request_wall_ns
            == value.internal_ttft_ns + value.decode_ns + value.teardown_ns
            and value.caller_observed_ttft_ns == value.request_wall_ns
            and value.decode_token_count == DECODE_INTERVAL_COUNT
            and value.generated_token_count == 16
            and value.streaming_supported is False
            and all(type(item) is int and item > 0 for item in (
                value.request_wall_ns, value.setup_ns, value.prefix_prefill_ns,
                value.first_token_step_ns, value.internal_ttft_ns,
                value.decode_ns, value.teardown_ns, *value.inter_token_ns,
            ))
            and math.isclose(
                value.decode_tokens_per_second,
                DECODE_INTERVAL_COUNT * 1_000_000_000.0 / value.decode_ns,
                rel_tol=0.0, abs_tol=0.0,
            )
            and math.isclose(
                value.end_to_end_tokens_per_second,
                16 * 1_000_000_000.0 / value.request_wall_ns,
                rel_tol=0.0, abs_tol=0.0,
            )
        )
    except BaseException:
        return False


def _median(values: list[Any]) -> Any:
    if len(values) != MEASURED_REQUESTS:
        _fail()
    return sorted(values)[len(values) // 2]


def _cv(values: list[int]) -> float:
    if len(values) != MEASURED_REQUESTS or any(
        type(item) is not int or item <= 0 for item in values
    ):
        _fail()
    mean = statistics.fmean(values)
    return float(statistics.pstdev(values) / mean)


def build_aggregate(
    samples: tuple[I128RequestSample, ...]
) -> I128PerfAggregate:
    if (
        type(samples) is not tuple
        or len(samples) != MEASURED_REQUESTS
        or any(sample.warmup or not sample.topology_verified
               or not _timing_exact(sample.timing) for sample in samples)
    ):
        _fail()
    timings = [sample.timing for sample in samples]
    request_wall = [item.request_wall_ns for item in timings]
    internal_ttft = [item.internal_ttft_ns for item in timings]
    decode = [item.decode_ns for item in timings]
    inter_token = [value for item in timings for value in item.inter_token_ns]
    request_p50 = _median(request_wall)
    ttft_p50 = _median(internal_ttft)
    decode_p50 = _median(decode)
    inter_p50 = sorted(inter_token)[len(inter_token) // 2]
    decode_rate_p50 = _median([
        item.decode_tokens_per_second for item in timings
    ])
    e2e_rate_p50 = _median([
        item.end_to_end_tokens_per_second for item in timings
    ])
    return I128PerfAggregate(
        measured_request_count=MEASURED_REQUESTS,
        request_wall_p50_ns=request_p50,
        internal_ttft_p50_ns=ttft_p50,
        decode_p50_ns=decode_p50,
        inter_token_p50_ns=inter_p50,
        decode_tokens_per_second_p50=decode_rate_p50,
        end_to_end_tokens_per_second_p50=e2e_rate_p50,
        request_wall_cv=_cv(request_wall),
        internal_ttft_cv=_cv(internal_ttft),
        decode_cv=_cv(decode),
        request_wall_speedup_vs_i127=I127_REQUEST_WALL_P50_NS / request_p50,
        internal_ttft_speedup_vs_i127=I127_INTERNAL_TTFT_P50_NS / ttft_p50,
        inter_token_speedup_vs_i127=I127_INTER_TOKEN_P50_NS / inter_p50,
        decode_throughput_ratio_vs_i127=(
            decode_rate_p50 / I127_DECODE_TOKENS_PER_SECOND_P50
        ),
        performance_threshold_defined=False,
        performance_gate_met=False,
    )


def _sample(
    ordinal: int,
    timing: I128RequestTiming,
    capture: formal.LockedI128Capture,
) -> I128RequestSample:
    invocations = capture.execution.invocations
    unsigned = I128RequestSample(
        request_ordinal=ordinal,
        warmup=ordinal < WARMUP_REQUESTS,
        timing=timing,
        generated_token_ids=capture.result.generated_token_ids,
        first_resident_invoke=invocations[0].resident_invokes,
        last_resident_invoke=invocations[-1].resident_invokes,
        total_invoke_count=len(invocations),
        mode533_invoke_count=formal.MODE533_INVOKES,
        hot_h2d_event_count=capture.execution.hot_h2d_event_count,
        token_d2h_event_count=capture.token.token_d2h_event_count,
        token_d2h_byte_count=capture.token.token_d2h_byte_count,
        all_tracked_resources_released=(
            capture.execution.all_tracked_resources_released
        ),
        context_live_allocations_after_request=(
            capture.execution.context_live_allocations_after_request
        ),
        topology_verified=True,
        sample_domain_sha256="",
    )
    digest = hashlib.sha256(
        b"helion.qualcomm.e2e.m11.i128.perf.sample.v1\x00"
        + _canonical(asdict(unsigned))
    ).hexdigest()
    return replace(unsigned, sample_domain_sha256=digest)


def run_request_perf_campaign(
    model: generation.ResidentGPT2Q8GenerationModel,
    runner: I128TimedMeasuredRunner,
) -> I128PerfCampaignCapture:
    if type(runner) is not I128TimedMeasuredRunner or runner.context.is_board is not True:
        _fail()
    samples: list[I128RequestSample] = []
    audit: formal.LockedI128Capture | None = None
    for ordinal in range(REQUESTS_PER_SESSION):
        guard = ChainWindowGuard()
        guard.open(at_request_id=runner.context.request_event_mark())
        runner.begin_timed_request()
        try:
            result = model.generate_resident_from_ids(
                runner,
                i111.EXPECTED_PROMPT,
                max_new_tokens=16,
                use_i128_fused_blocks=True,
            )
            timing = runner.finish_timed_request()
        except BaseException:
            runner.abort_timed_request()
            raise
        finally:
            guard.close(at_request_id=runner.context.request_event_mark())
        capture = formal.LockedI128Capture(
            result=result,
            execution=runner.i128_execution_measurements(guard),
            embedding=runner.embedding_measurements,
            token=runner.i126_token_measurements,
        )
        expected_first = ordinal * formal.TOTAL_INVOKES + 1
        if not formal.validate_measured_i128(
            capture, expected_first_invoke=expected_first
        ):
            _fail()
        if ordinal == WARMUP_REQUESTS:
            audit = capture
        samples.append(_sample(ordinal, timing, capture))
    warmup = samples[0]
    measured_samples = tuple(samples[WARMUP_REQUESTS:])
    if type(audit) is not formal.LockedI128Capture:
        _fail()
    return I128PerfCampaignCapture(
        campaign=I128PerfCampaign(
            schema=SCHEMA,
            purpose=PURPOSE,
            status=STATUS,
            timing_definition=(
                "steady_session_w1_n5;setup=public_call_start_to_first_530;"
                "prefix_prefill=step0_530_to_step6_530;"
                "first_token_step=step6_530_to_token0_d2h;"
                "internal_ttft=call_start_to_token0_d2h;"
                "decode=token0_to_token15_d2h_15_intervals;"
                "teardown=token15_d2h_to_public_call_return;"
                "caller_observed_ttft=request_wall_non_streaming"
            ),
            warmup=warmup,
            samples=measured_samples,
            aggregate=build_aggregate(measured_samples),
            complete_board_e2e=True,
            qualification_authorized=False,
            release_blocked=True,
        ),
        audit_capture=audit,
    )
