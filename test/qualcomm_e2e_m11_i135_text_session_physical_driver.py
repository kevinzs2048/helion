"""Two-request physical ruler for the I135 session-owned text API."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, NoReturn

from helion._compiler.qualcomm import resident_gpt2_generation as generation
from helion._compiler.qualcomm import resident_gpt2_text as text_api
from helion._compiler.qualcomm.device.hexagon_bridge import ChainWindowGuard
from test import qualcomm_e2e_m11_i129_r1r_session_residency_driver as i129
from test import qualcomm_e2e_m11_i130_r1s_streaming_driver as i130
from test import qualcomm_e2e_m11_i133_text_physical_driver as i133


SCHEMA: Final = "qualcomm-e2e-m11-i135-text-session-physical-w1-n1-v1"
PURPOSE: Final = "M11-I135-SESSION-OWNED-TEXT-PHYSICAL-W1-N1"
STATUS: Final = "I135_TEXT_SESSION_PHYSICAL_ENGINEERING_PASS_RELEASE_BLOCKED"
REQUEST_COUNT: Final = 2


class I135TextSessionPhysicalError(RuntimeError):
    pass


def _fail() -> NoReturn:
    raise I135TextSessionPhysicalError(
        "i135 physical text session campaign refused"
    ) from None


@dataclass(frozen=True, slots=True)
class I135TextSessionPhysicalResult:
    schema: str
    purpose: str
    status: str
    text_results: tuple[text_api.ResidentGPT2TextGenerationResult, ...]
    token_events: tuple[tuple[generation.ResidentGPT2StreamToken, ...], ...]
    text_events: tuple[tuple[text_api.ResidentGPT2TextStreamEvent, ...], ...]
    timings: tuple[i130.I130StreamingTiming, ...]
    samples: tuple[i130.I130StreamingSample, ...]
    cold_stage: i129.I129ColdStage
    live_allocations_after_owner_close: int
    persistent_identity_reused: bool
    request_state_identities_distinct: bool
    text_session_closed: bool
    complete_board_text_e2e: bool
    release_blocked: bool


def _validate_request(
    ordinal: int,
    text_result: text_api.ResidentGPT2TextGenerationResult,
    observed_text_events: tuple[text_api.ResidentGPT2TextStreamEvent, ...],
    sample: i130.I130StreamingSample,
) -> bool:
    return bool(
        text_result.prompt_text == i133.CANONICAL_PROMPT
        and text_result.prompt_token_ids == i133.i111.EXPECTED_PROMPT
        and text_result.token_result.generated_token_ids == i133.i111.EXPECTED_TOKENS
        and text_result.generated_text == i133.EXPECTED_GENERATED_TEXT
        and text_result.generated_text_sha256
        == i133.EXPECTED_GENERATED_TEXT_SHA256
        and text_result.utf8_replacement_count == 0
        and text_result.utf8_replacement_emitted is False
        and text_result.events == observed_text_events
        and len(observed_text_events) == 16
        and tuple(event.token_id for event in observed_text_events)
        == i133.i111.EXPECTED_TOKENS
        and tuple(event.ingress_position for event in observed_text_events)
        == tuple(range(6, 22))
        and all(not event.eos_text_suppressed for event in observed_text_events)
        and all(
            not event.utf8_replacement_emitted for event in observed_text_events
        )
        and i130._sample_exact(sample)
        and sample.request_ordinal == ordinal
        and sample.warmup is (ordinal == 0)
    )


def run_text_session_pair(
    model: generation.ResidentGPT2Q8GenerationModel,
    runner: i130.I130StreamingTimedRunner,
    tokenizer: text_api.PinnedLocalGPT2Tokenizer,
) -> I135TextSessionPhysicalResult:
    """Run two canonical requests through one text-owned I129 model owner."""

    if (
        type(model) is not generation.ResidentGPT2Q8GenerationModel
        or type(runner) is not i130.I130StreamingTimedRunner
        or runner.context.is_board is not True
        or type(tokenizer) is not text_api.PinnedLocalGPT2Tokenizer
        or tokenizer.seal != text_api.PINNED_GPT2_TOKENIZER_SEAL
        or tokenizer.encode(i133.CANONICAL_PROMPT) != i133.i111.EXPECTED_PROMPT
    ):
        _fail()

    text_session, cold = i133._open_text_session_and_capture_cold(
        model,
        runner,
        tokenizer,
    )
    raw_requests: list[i130.I130RawRequest] = []
    text_results: list[text_api.ResidentGPT2TextGenerationResult] = []
    all_text_events: list[tuple[text_api.ResidentGPT2TextStreamEvent, ...]] = []
    try:
        for _ordinal in range(REQUEST_COUNT):
            guard = ChainWindowGuard()
            request_text_events: list[text_api.ResidentGPT2TextStreamEvent] = []
            guard.open(at_request_id=runner.context.request_event_mark())
            runner.begin_timed_request()

            def text_sink(event: text_api.ResidentGPT2TextStreamEvent) -> None:
                runner.delivery_sink(
                    generation.ResidentGPT2StreamToken(
                        event.token_index,
                        event.token_id,
                        event.ingress_position,
                    )
                )
                request_text_events.append(event)

            try:
                text_result = text_session.generate(
                    i133.CANONICAL_PROMPT,
                    max_new_tokens=16,
                    text_sink=text_sink,
                )
                timing, token_events = runner.finish_streaming_request(
                    text_result.token_result
                )
            except BaseException:
                runner.abort_timed_request()
                raise
            finally:
                guard.close(at_request_id=runner.context.request_event_mark())
            raw_requests.append(
                i130.I130RawRequest(
                    text_result.token_result,
                    token_events,
                    timing,
                    runner.request_execution(guard),
                )
            )
            text_results.append(text_result)
            all_text_events.append(tuple(request_text_events))
    finally:
        text_session.close()
    live_after_close = len(runner.context.live_allocation_ids())
    samples = tuple(
        i130._sample(ordinal, raw)
        for ordinal, raw in enumerate(raw_requests)
    )
    persistent_reused = (
        len({sample.persistent_identity_sha256 for sample in samples}) == 1
        and len({sample.session_label for sample in samples}) == 1
        and bool(samples[0].session_label)
    )
    states_distinct = len({sample.state_allocation_label for sample in samples}) == 2
    if not (
        len(text_results) == REQUEST_COUNT
        and len(samples) == REQUEST_COUNT
        and all(
            _validate_request(
                ordinal,
                text_results[ordinal],
                all_text_events[ordinal],
                samples[ordinal],
            )
            for ordinal in range(REQUEST_COUNT)
        )
        and all(
            i130._validate_topology(
                ordinal,
                raw_requests[ordinal],
                cold,
                runner,
                live_after_close,
            )
            for ordinal in range(REQUEST_COUNT)
        )
        and cold.embedding_allocations == 2
        and cold.embedding_h2d_events == 38
        and cold.immutable_allocations == 1
        and cold.immutable_h2d_events == 24
        and cold.final_ln_allocations == 1
        and cold.final_ln_h2d_events == 1
        and cold.live_allocations == i129.PERSISTENT_ALLOCATION_COUNT
        and persistent_reused
        and states_distinct
        and text_session.closed
        and live_after_close == 0
    ):
        _fail()
    return I135TextSessionPhysicalResult(
        schema=SCHEMA,
        purpose=PURPOSE,
        status=STATUS,
        text_results=tuple(text_results),
        token_events=tuple(raw.events for raw in raw_requests),
        text_events=tuple(all_text_events),
        timings=tuple(raw.timing for raw in raw_requests),
        samples=samples,
        cold_stage=cold,
        live_allocations_after_owner_close=live_after_close,
        persistent_identity_reused=persistent_reused,
        request_state_identities_distinct=states_distinct,
        text_session_closed=text_session.closed,
        complete_board_text_e2e=True,
        release_blocked=True,
    )
