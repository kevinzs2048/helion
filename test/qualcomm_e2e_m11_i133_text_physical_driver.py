"""One-request physical ruler for pinned GPT-2 text streaming."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Final, NoReturn

from helion._compiler.qualcomm import resident_gpt2_generation as generation
from helion._compiler.qualcomm import resident_gpt2_text as text_api
from helion._compiler.qualcomm.device.hexagon_bridge import ChainWindowGuard
from test import (
    qualcomm_e2e_m11_i111_r1a_full16_token_sequence_reference_admission as i111,
)
from test import qualcomm_e2e_m11_i129_r1r_session_residency_driver as i129
from test import qualcomm_e2e_m11_i130_r1s_streaming_driver as i130


SCHEMA: Final = "qualcomm-e2e-m11-i133-text-physical-w1-v1"
PURPOSE: Final = "M11-I133-PINNED-GPT2-TEXT-PHYSICAL-W1"
STATUS: Final = "I133_TEXT_PHYSICAL_ENGINEERING_PASS_RELEASE_BLOCKED"
CANONICAL_PROMPT: Final = "The DSP runs the projections."
EXPECTED_GENERATED_TEXT: Final = (
    "\n\nThe DSP is a statistical tool that can be used to predict the"
)
EXPECTED_GENERATED_TEXT_SHA256: Final = (
    "5706253d643dfe312cc6db253fc7e624d70727630576442d538ac7022a3e216a"
)


class I133TextPhysicalError(RuntimeError):
    pass


def _fail() -> NoReturn:
    raise I133TextPhysicalError("i133 physical text request refused") from None


@dataclass(frozen=True, slots=True)
class I133TextPhysicalResult:
    schema: str
    purpose: str
    status: str
    text_result: text_api.ResidentGPT2TextGenerationResult
    token_events: tuple[generation.ResidentGPT2StreamToken, ...]
    text_events: tuple[text_api.ResidentGPT2TextStreamEvent, ...]
    timing: i130.I130StreamingTiming
    sample: i130.I130StreamingSample
    cold_stage: i129.I129ColdStage
    live_allocations_after_owner_close: int
    complete_board_text_e2e: bool
    release_blocked: bool


def _open_text_session_and_capture_cold(
    model: generation.ResidentGPT2Q8GenerationModel,
    runner: i130.I130StreamingTimedRunner,
    tokenizer: text_api.PinnedLocalGPT2Tokenizer,
) -> tuple[text_api.ResidentGPT2TextSession, i129.I129ColdStage]:
    cold_start = runner._clock_ns()
    text_session = text_api.ResidentGPT2TextSession(model, runner, tokenizer)
    try:
        cold_end = runner._clock_ns()
        if (
            type(cold_start) is not int
            or type(cold_end) is not int
            or cold_end <= cold_start
        ):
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
    except BaseException:
        text_session.close()
        raise
    return text_session, cold


def run_text_request(
    model: generation.ResidentGPT2Q8GenerationModel,
    runner: i130.I130StreamingTimedRunner,
    tokenizer: text_api.PinnedLocalGPT2Tokenizer,
) -> I133TextPhysicalResult:
    """Run one canonical text request through the current resident session."""

    if (
        type(model) is not generation.ResidentGPT2Q8GenerationModel
        or type(runner) is not i130.I130StreamingTimedRunner
        or runner.context.is_board is not True
        or type(tokenizer) is not text_api.PinnedLocalGPT2Tokenizer
        or tokenizer.seal != text_api.PINNED_GPT2_TOKENIZER_SEAL
        or tokenizer.encode(CANONICAL_PROMPT) != i111.EXPECTED_PROMPT
    ):
        _fail()

    text_session, cold = _open_text_session_and_capture_cold(
        model,
        runner,
        tokenizer,
    )
    guard = ChainWindowGuard()
    text_events: list[text_api.ResidentGPT2TextStreamEvent] = []
    try:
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
            text_events.append(event)

        try:
            text_result = text_session.generate(
                CANONICAL_PROMPT,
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
        raw = i130.I130RawRequest(
            text_result.token_result,
            token_events,
            timing,
            runner.request_execution(guard),
        )
    finally:
        text_session.close()
    live_after_close = len(runner.context.live_allocation_ids())
    sample = i130._sample(0, raw)
    observed_text_events = tuple(text_events)
    if not (
        text_result.prompt_text == CANONICAL_PROMPT
        and text_result.prompt_token_ids == i111.EXPECTED_PROMPT
        and text_result.token_result.generated_token_ids == i111.EXPECTED_TOKENS
        and text_result.generated_text == EXPECTED_GENERATED_TEXT
        and text_result.generated_text_sha256 == EXPECTED_GENERATED_TEXT_SHA256
        and hashlib.sha256(text_result.generated_text.encode("utf-8")).hexdigest()
        == EXPECTED_GENERATED_TEXT_SHA256
        and text_result.utf8_replacement_count == 0
        and text_result.utf8_replacement_emitted is False
        and text_result.events == observed_text_events
        and len(observed_text_events) == 16
        and tuple(event.token_id for event in observed_text_events)
        == i111.EXPECTED_TOKENS
        and tuple(event.ingress_position for event in observed_text_events)
        == tuple(range(6, 22))
        and all(not event.eos_text_suppressed for event in observed_text_events)
        and all(not event.utf8_replacement_emitted for event in observed_text_events)
        and i130._sample_exact(sample)
        and i130._validate_topology(0, raw, cold, runner, live_after_close)
        and cold.embedding_allocations == 2
        and cold.embedding_h2d_events == 38
        and cold.immutable_allocations == 1
        and cold.immutable_h2d_events == 24
        and cold.final_ln_allocations == 1
        and cold.final_ln_h2d_events == 1
        and cold.live_allocations == i129.PERSISTENT_ALLOCATION_COUNT
        and live_after_close == 0
    ):
        _fail()
    return I133TextPhysicalResult(
        schema=SCHEMA,
        purpose=PURPOSE,
        status=STATUS,
        text_result=text_result,
        token_events=token_events,
        text_events=observed_text_events,
        timing=timing,
        sample=sample,
        cold_stage=cold,
        live_allocations_after_owner_close=live_after_close,
        complete_board_text_e2e=True,
        release_blocked=True,
    )
