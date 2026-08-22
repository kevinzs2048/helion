"""Stable production facade for resident GPT-2 text generation."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Final, Literal

from helion._compiler.qualcomm.device import i128_block_plan
from helion._compiler.qualcomm.device_runner import HexagonDeviceRunner
from helion._compiler.qualcomm.resident_gpt2_generation import (
    ResidentGPT2GenerationError,
)
from helion._compiler.qualcomm.resident_gpt2_generation import (
    ResidentGPT2Q8GenerationModel,
)
from helion._compiler.qualcomm.resident_gpt2_text import GPT2_TEXT_CONTRACT_ID
from helion._compiler.qualcomm.resident_gpt2_text import PinnedLocalGPT2Tokenizer
from helion._compiler.qualcomm.resident_gpt2_text import (
    ResidentGPT2TextGenerationResult,
)
from helion._compiler.qualcomm.resident_gpt2_text import ResidentGPT2TextSession
from helion._compiler.qualcomm.resident_gpt2_text import (
    ResidentGPT2TextStreamEvent,
)
from helion._compiler.qualcomm.resident_gpt2_text import (
    load_pinned_local_gpt2_tokenizer,
)


RESIDENT_GPT2_TEXT_ENGINE_CONTRACT_ID: Final = (
    "helion.qualcomm.resident_gpt2_text_engine.v1"
)
RunnerOwnership = Literal["owned", "borrowed"]


def _discard_text_event(_event: ResidentGPT2TextStreamEvent) -> None:
    return None


class ResidentGPT2TextEngine:
    """Own one reusable text session and, optionally, its production runner.

    Passing a runner borrows it. Omitting the runner creates and owns a strict
    production ``HexagonDeviceRunner(counters=False)``. Session resources are
    always closed before an owned runner, and borrowed runners are never closed.
    """

    __slots__ = (
        "_closed",
        "_runner",
        "_runner_close_attempted",
        "_runner_ownership",
        "_session",
        "_tokenizer",
    )

    def __init__(
        self,
        model: ResidentGPT2Q8GenerationModel,
        tokenizer: PinnedLocalGPT2Tokenizer,
        *,
        runner: object | None = None,
    ) -> None:
        if type(model) is not ResidentGPT2Q8GenerationModel:
            raise ResidentGPT2GenerationError(
                "text engine requires an exact resident GPT-2 model"
            )
        if type(tokenizer) is not PinnedLocalGPT2Tokenizer:
            raise ResidentGPT2GenerationError(
                "text engine requires an exact pinned tokenizer"
            )
        owned = runner is None
        selected_runner = (
            HexagonDeviceRunner(counters=False) if owned else runner
        )
        if selected_runner is None:
            raise ResidentGPT2GenerationError("text engine runner is unavailable")
        try:
            session = ResidentGPT2TextSession(
                model,
                selected_runner,
                tokenizer,
            )
        except BaseException:
            if owned:
                try:
                    selected_runner.close()
                except BaseException as rollback_error:
                    raise ResidentGPT2GenerationError(
                        "text engine construction rollback failed"
                    ) from rollback_error
            raise
        self._runner = selected_runner
        self._tokenizer = tokenizer
        self._session = session
        self._runner_ownership: RunnerOwnership = (
            "owned" if owned else "borrowed"
        )
        self._runner_close_attempted = False
        self._closed = False

    @property
    def capacity(self) -> int:
        return i128_block_plan.I128_KV_CAPACITY

    @property
    def contract_id(self) -> str:
        return RESIDENT_GPT2_TEXT_ENGINE_CONTRACT_ID

    @property
    def text_contract_id(self) -> str:
        return GPT2_TEXT_CONTRACT_ID

    @property
    def runner_ownership(self) -> RunnerOwnership:
        return self._runner_ownership

    @property
    def runner(self) -> object:
        return self._runner

    @property
    def tokenizer(self) -> PinnedLocalGPT2Tokenizer:
        return self._tokenizer

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def active_request(self) -> bool:
        return self._session.active_request

    @property
    def poisoned(self) -> bool:
        return self._session.poisoned

    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int,
        text_sink: Callable[[ResidentGPT2TextStreamEvent], None] | None = None,
        eos_token_id: int | None = None,
    ) -> ResidentGPT2TextGenerationResult:
        """Generate exact text, optionally delivering synchronous events."""

        if self._closed:
            raise ResidentGPT2GenerationError("text engine is closed")
        if text_sink is not None and not callable(text_sink):
            raise ResidentGPT2GenerationError(
                "text engine text_sink must be callable or None"
            )
        sink = _discard_text_event if text_sink is None else text_sink
        return self._session.generate(
            prompt,
            max_new_tokens=max_new_tokens,
            text_sink=sink,
            eos_token_id=eos_token_id,
        )

    def _close_owned_runner(self) -> None:
        if self._runner_ownership == "owned" and not self._runner_close_attempted:
            self._runner_close_attempted = True
            self._runner.close()

    def close(self) -> None:
        """Close session first, then an owned runner; repeat calls are inert."""

        if self._closed:
            return
        try:
            self._session.close()
        except BaseException:
            if self._session.closed:
                self._closed = True
                self._close_owned_runner()
            raise
        self._closed = True
        self._close_owned_runner()

    def __enter__(self) -> ResidentGPT2TextEngine:
        if self._closed:
            raise ResidentGPT2GenerationError("text engine is closed")
        if self._session.poisoned:
            raise ResidentGPT2GenerationError("text engine is poisoned")
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def create_resident_gpt2_text_engine(
    model: ResidentGPT2Q8GenerationModel,
    tokenizer_snapshot: str | Path,
    *,
    runner: object | None = None,
) -> ResidentGPT2TextEngine:
    """Authenticate a pinned local tokenizer and create a production engine."""

    tokenizer = load_pinned_local_gpt2_tokenizer(tokenizer_snapshot)
    return ResidentGPT2TextEngine(model, tokenizer, runner=runner)


__all__ = (
    "RESIDENT_GPT2_TEXT_ENGINE_CONTRACT_ID",
    "ResidentGPT2TextEngine",
    "create_resident_gpt2_text_engine",
)
