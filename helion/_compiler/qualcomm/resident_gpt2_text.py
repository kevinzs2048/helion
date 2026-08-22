"""Pinned, offline GPT-2 text adapter for resident token streaming.

This module is deliberately additive: the resident generation implementation
continues to own token IDs only.  A caller supplies a local, revision-named
GPT-2 snapshot; all tokenizer assets are authenticated before the tokenizer is
constructed from the already-read ``tokenizer.json`` bytes.
"""

from __future__ import annotations

import codecs
from collections.abc import Callable
from dataclasses import dataclass
import hashlib
from pathlib import Path
import re
from typing import Any

from .device import i128_block_plan as i128_plan
from .resident_gpt2_generation import GPT2_POSITION_COUNT
from .resident_gpt2_generation import GPT2_VOCAB_SIZE
from .resident_gpt2_generation import ResidentGPT2GenerationError
from .resident_gpt2_generation import ResidentGPT2Q8GenerationModel
from .resident_gpt2_generation import ResidentGPT2StreamToken
from .resident_gpt2_generation import ResidentGPT2TokenOnlyGenerationResult
from .resident_gpt2 import ResidentGPT2I129SessionModel


GPT2_TEXT_MODEL_ID = "openai-community/gpt2"
GPT2_TEXT_MODEL_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
GPT2_TEXT_EOS_TOKEN_ID = 50256
GPT2_TEXT_ASSET_SHA256 = {
    "tokenizer.json": (
        "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6"
    ),
    "vocab.json": "196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783",
    "merges.txt": "1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5",
    "tokenizer_config.json": (
        "5e04eb606e3a1583530a42e36c2a6b6615c86f34fe77e44d9ddeb43ff940931f"
    ),
}
GPT2_TEXT_CONTRACT_ID = "pinned_offline_gpt2_incremental_utf8_text.v1"

_LOWER_SHA256 = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True, slots=True)
class ResidentGPT2TokenizerAssetSeal:
    """Identity and byte seals for the tokenizer loaded by the text adapter."""

    model_id: str
    revision: str
    asset_sha256: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        if self.model_id != GPT2_TEXT_MODEL_ID:
            raise ResidentGPT2GenerationError("tokenizer model ID mismatch")
        if self.revision != GPT2_TEXT_MODEL_REVISION:
            raise ResidentGPT2GenerationError("tokenizer revision mismatch")
        if tuple(name for name, _digest in self.asset_sha256) != tuple(
            GPT2_TEXT_ASSET_SHA256
        ):
            raise ResidentGPT2GenerationError("tokenizer asset inventory mismatch")
        for name, digest in self.asset_sha256:
            if type(name) is not str or not _LOWER_SHA256.fullmatch(digest):
                raise ResidentGPT2GenerationError("invalid tokenizer asset seal")
            if digest != GPT2_TEXT_ASSET_SHA256[name]:
                raise ResidentGPT2GenerationError(
                    f"tokenizer asset SHA-256 mismatch for {name}"
                )


PINNED_GPT2_TOKENIZER_SEAL = ResidentGPT2TokenizerAssetSeal(
    model_id=GPT2_TEXT_MODEL_ID,
    revision=GPT2_TEXT_MODEL_REVISION,
    asset_sha256=tuple(GPT2_TEXT_ASSET_SHA256.items()),
)


def _gpt2_byte_decoder() -> dict[str, int]:
    byte_values = list(range(ord("!"), ord("~") + 1))
    byte_values += list(range(0xA1, 0xAC + 1))
    byte_values += list(range(0xAE, 0xFF + 1))
    codepoints = byte_values.copy()
    missing_count = 0
    for value in range(256):
        if value not in byte_values:
            byte_values.append(value)
            codepoints.append(256 + missing_count)
            missing_count += 1
    return {
        chr(codepoint): byte_value
        for byte_value, codepoint in zip(byte_values, codepoints, strict=True)
    }


_GPT2_BYTE_DECODER = _gpt2_byte_decoder()


@dataclass(frozen=True, slots=True)
class PinnedLocalGPT2Tokenizer:
    """A tokenizer backend created only from authenticated local bytes."""

    seal: ResidentGPT2TokenizerAssetSeal
    snapshot_directory: str
    _backend: Any

    def encode(self, text: str) -> tuple[int, ...]:
        if type(text) is not str:
            raise ResidentGPT2GenerationError("prompt must be an exact str")
        try:
            encoded = tuple(
                self._backend.encode(text, add_special_tokens=False).ids
            )
        except BaseException as error:
            raise ResidentGPT2GenerationError(
                "prompt could not be encoded as pinned GPT-2 text"
            ) from error
        if any(type(token_id) is not int for token_id in encoded):
            raise ResidentGPT2GenerationError("tokenizer returned a non-integer ID")
        if any(not 0 <= token_id < GPT2_VOCAB_SIZE for token_id in encoded):
            raise ResidentGPT2GenerationError("tokenizer returned an invalid ID")
        return encoded

    def token_bytes(self, token_id: int) -> bytes:
        if type(token_id) is not int or not 0 <= token_id < GPT2_VOCAB_SIZE:
            raise ResidentGPT2GenerationError("text token ID is invalid")
        proxy = self._backend.id_to_token(token_id)
        if type(proxy) is not str:
            raise ResidentGPT2GenerationError(
                f"tokenizer has no byte proxy for token {token_id}"
            )
        if token_id == GPT2_TEXT_EOS_TOKEN_ID:
            return proxy.encode("utf-8")
        try:
            return bytes(_GPT2_BYTE_DECODER[character] for character in proxy)
        except KeyError as error:
            raise ResidentGPT2GenerationError(
                f"token {token_id} is not a GPT-2 byte-level token"
            ) from error


def load_pinned_local_gpt2_tokenizer(
    snapshot_directory: str | Path,
) -> PinnedLocalGPT2Tokenizer:
    """Authenticate and load the pinned tokenizer without network access."""

    if not isinstance(snapshot_directory, (str, Path)):
        raise ResidentGPT2GenerationError(
            "snapshot_directory must be a local str or Path"
        )
    snapshot = Path(snapshot_directory)
    if snapshot.name != GPT2_TEXT_MODEL_REVISION:
        raise ResidentGPT2GenerationError(
            "tokenizer snapshot directory must be named for the pinned revision"
        )

    authenticated_bytes: dict[str, bytes] = {}
    for name, expected_sha256 in GPT2_TEXT_ASSET_SHA256.items():
        asset = snapshot / name
        try:
            content = asset.read_bytes()
        except OSError as error:
            raise ResidentGPT2GenerationError(
                f"cannot read pinned tokenizer asset {name}"
            ) from error
        actual_sha256 = hashlib.sha256(content).hexdigest()
        if actual_sha256 != expected_sha256:
            raise ResidentGPT2GenerationError(
                f"tokenizer asset SHA-256 mismatch for {name}: "
                f"expected {expected_sha256}, got {actual_sha256}"
            )
        authenticated_bytes[name] = content

    try:
        from tokenizers import Tokenizer
    except ImportError as error:
        raise ResidentGPT2GenerationError(
            "the local tokenizers package is required for GPT-2 text input"
        ) from error
    try:
        tokenizer_json = authenticated_bytes["tokenizer.json"].decode("utf-8")
        backend = Tokenizer.from_str(tokenizer_json)
    except (UnicodeDecodeError, ValueError) as error:
        raise ResidentGPT2GenerationError(
            "authenticated tokenizer.json could not be loaded"
        ) from error
    return PinnedLocalGPT2Tokenizer(
        seal=PINNED_GPT2_TOKENIZER_SEAL,
        snapshot_directory=str(snapshot),
        _backend=backend,
    )


@dataclass(frozen=True, slots=True)
class ResidentGPT2TextStreamEvent:
    """Auditable UTF-8 contribution from one generated resident token."""

    token_index: int
    token_id: int
    ingress_position: int
    raw_bytes: bytes
    raw_bytes_sha256: str
    text_delta: str
    utf8_replacement_emitted: bool
    eos_text_suppressed: bool
    final: bool

    def __post_init__(self) -> None:
        ResidentGPT2StreamToken(
            token_index=self.token_index,
            token_id=self.token_id,
            ingress_position=self.ingress_position,
        )
        if type(self.raw_bytes) is not bytes:
            raise ResidentGPT2GenerationError("text event raw_bytes must be bytes")
        if self.raw_bytes_sha256 != hashlib.sha256(self.raw_bytes).hexdigest():
            raise ResidentGPT2GenerationError("text event raw byte seal mismatch")
        if type(self.text_delta) is not str:
            raise ResidentGPT2GenerationError("text event delta must be str")
        if type(self.utf8_replacement_emitted) is not bool or (
            self.utf8_replacement_emitted != ("\ufffd" in self.text_delta)
        ):
            raise ResidentGPT2GenerationError(
                "text event replacement marker does not match its delta"
            )
        if type(self.eos_text_suppressed) is not bool:
            raise ResidentGPT2GenerationError(
                "text event EOS suppression marker must be bool"
            )
        if type(self.final) is not bool:
            raise ResidentGPT2GenerationError("text event final must be bool")


@dataclass(frozen=True, slots=True)
class ResidentGPT2TextGenerationResult:
    """Final text plus the exact token-to-byte-to-text audit trail."""

    prompt_text: str
    prompt_text_sha256: str
    prompt_token_ids: tuple[int, ...]
    token_result: ResidentGPT2TokenOnlyGenerationResult
    events: tuple[ResidentGPT2TextStreamEvent, ...]
    generated_text: str
    generated_text_sha256: str
    utf8_replacement_count: int
    utf8_replacement_emitted: bool
    tokenizer_seal: ResidentGPT2TokenizerAssetSeal
    contract_id: str = GPT2_TEXT_CONTRACT_ID

    def __post_init__(self) -> None:
        if type(self.prompt_text) is not str or not self.prompt_text:
            raise ResidentGPT2GenerationError("text result prompt must be nonempty")
        if self.prompt_text_sha256 != hashlib.sha256(
            self.prompt_text.encode("utf-8")
        ).hexdigest():
            raise ResidentGPT2GenerationError("text result prompt seal mismatch")
        if self.prompt_token_ids != self.token_result.prompt_token_ids:
            raise ResidentGPT2GenerationError("text result prompt IDs mismatch")
        if tuple(event.token_index for event in self.events) != tuple(
            range(len(self.events))
        ):
            raise ResidentGPT2GenerationError("text event indexes are not contiguous")
        if tuple(event.token_id for event in self.events) != (
            self.token_result.generated_token_ids
        ):
            raise ResidentGPT2GenerationError("text event token IDs mismatch")
        expected_ingress = tuple(
            len(self.prompt_token_ids) - 1 + index
            for index in range(len(self.events))
        )
        if tuple(event.ingress_position for event in self.events) != expected_ingress:
            raise ResidentGPT2GenerationError("text event ingress positions mismatch")
        expected_suppressed = tuple(
            self.token_result.eos_token_id is not None
            and event.token_id == self.token_result.eos_token_id
            for event in self.events
        )
        if tuple(event.eos_text_suppressed for event in self.events) != (
            expected_suppressed
        ):
            raise ResidentGPT2GenerationError("text event EOS suppression mismatch")
        if self.events and (
            not self.events[-1].final
            or any(event.final for event in self.events[:-1])
        ):
            raise ResidentGPT2GenerationError("text event final marker mismatch")
        if not self.events and self.token_result.max_new_tokens != 0:
            raise ResidentGPT2GenerationError("text result unexpectedly has no events")
        if self.generated_text != "".join(event.text_delta for event in self.events):
            raise ResidentGPT2GenerationError("generated text/event mapping mismatch")
        if self.utf8_replacement_count != self.generated_text.count("\ufffd"):
            raise ResidentGPT2GenerationError(
                "generated text replacement count mismatch"
            )
        if type(self.utf8_replacement_emitted) is not bool or (
            self.utf8_replacement_emitted != (self.utf8_replacement_count != 0)
        ):
            raise ResidentGPT2GenerationError(
                "generated text replacement marker mismatch"
            )
        if self.generated_text_sha256 != hashlib.sha256(
            self.generated_text.encode("utf-8")
        ).hexdigest():
            raise ResidentGPT2GenerationError("generated text seal mismatch")
        if self.tokenizer_seal != PINNED_GPT2_TOKENIZER_SEAL:
            raise ResidentGPT2GenerationError("text result tokenizer seal mismatch")
        if self.contract_id != GPT2_TEXT_CONTRACT_ID:
            raise ResidentGPT2GenerationError("text result contract ID mismatch")


def generate_resident_text_streaming(
    model: Any,
    runner: Any,
    prompt: str,
    *,
    tokenizer: PinnedLocalGPT2Tokenizer,
    max_new_tokens: int,
    text_sink: Callable[[ResidentGPT2TextStreamEvent], None],
    eos_token_id: int | None = None,
    i129_session_model: Any,
) -> ResidentGPT2TextGenerationResult:
    """Encode text, run the existing token stream, and emit valid UTF-8 deltas."""

    if type(prompt) is not str or not prompt:
        raise ResidentGPT2GenerationError("prompt must be a nonempty exact str")
    if type(tokenizer) is not PinnedLocalGPT2Tokenizer or (
        tokenizer.seal != PINNED_GPT2_TOKENIZER_SEAL
    ):
        raise ResidentGPT2GenerationError("tokenizer assets do not match the pin")
    if type(max_new_tokens) is not int or max_new_tokens < 0:
        raise ResidentGPT2GenerationError(
            "max_new_tokens must be an exact nonnegative int"
        )
    if eos_token_id is not None and (
        type(eos_token_id) is not int
        or not 0 <= eos_token_id < GPT2_VOCAB_SIZE
    ):
        raise ResidentGPT2GenerationError("eos_token_id is invalid")
    if not callable(text_sink):
        raise ResidentGPT2GenerationError("text_sink must be callable")
    generate = getattr(model, "generate_resident_from_ids_streaming", None)
    if not callable(generate):
        raise ResidentGPT2GenerationError(
            "model must provide generate_resident_from_ids_streaming"
        )

    prompt_token_ids = tokenizer.encode(prompt)
    if not prompt_token_ids:
        raise ResidentGPT2GenerationError("prompt must encode to at least one token")
    if len(prompt_token_ids) + max_new_tokens > GPT2_POSITION_COUNT:
        raise ResidentGPT2GenerationError(
            "prompt plus max_new_tokens exceeds 1024 positions"
        )
    required_steps = len(prompt_token_ids) + max_new_tokens - 1
    if required_steps > i128_plan.I128_KV_CAPACITY:
        raise ResidentGPT2GenerationError(
            "resident text generation supports at most "
            f"{i128_plan.I128_KV_CAPACITY} transformer steps, got "
            f"{required_steps}"
        )

    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    events: list[ResidentGPT2TextStreamEvent] = []

    def token_sink(token_event: ResidentGPT2StreamToken) -> None:
        raw_bytes = tokenizer.token_bytes(token_event.token_id)
        eos_text_suppressed = (
            eos_token_id is not None and token_event.token_id == eos_token_id
        )
        final = (
            eos_text_suppressed
        ) or token_event.token_index + 1 == max_new_tokens
        text_delta = decoder.decode(
            b"" if eos_text_suppressed else raw_bytes,
            final=final,
        )
        event = ResidentGPT2TextStreamEvent(
            token_index=token_event.token_index,
            token_id=token_event.token_id,
            ingress_position=token_event.ingress_position,
            raw_bytes=raw_bytes,
            raw_bytes_sha256=hashlib.sha256(raw_bytes).hexdigest(),
            text_delta=text_delta,
            utf8_replacement_emitted="\ufffd" in text_delta,
            eos_text_suppressed=eos_text_suppressed,
            final=final,
        )
        if text_sink(event) is not None:
            raise ResidentGPT2GenerationError("text_sink must return exactly None")
        events.append(event)

    token_result = generate(
        runner,
        prompt_token_ids,
        max_new_tokens=max_new_tokens,
        token_sink=token_sink,
        eos_token_id=eos_token_id,
        use_i128_fused_blocks=True,
        i129_session_model=i129_session_model,
    )
    if type(token_result) is not ResidentGPT2TokenOnlyGenerationResult:
        raise ResidentGPT2GenerationError(
            "resident text generation requires an exact token-only result"
        )
    final_delta = decoder.decode(b"", final=True)
    if final_delta:
        raise ResidentGPT2GenerationError(
            "UTF-8 decoder produced an unauditable final fragment"
        )

    generated_text = "".join(event.text_delta for event in events)
    return ResidentGPT2TextGenerationResult(
        prompt_text=prompt,
        prompt_text_sha256=hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        prompt_token_ids=prompt_token_ids,
        token_result=token_result,
        events=tuple(events),
        generated_text=generated_text,
        generated_text_sha256=hashlib.sha256(
            generated_text.encode("utf-8")
        ).hexdigest(),
        utf8_replacement_count=generated_text.count("\ufffd"),
        utf8_replacement_emitted="\ufffd" in generated_text,
        tokenizer_seal=tokenizer.seal,
    )


class ResidentGPT2TextSession:
    """Own one reusable I129 model-resource owner for text requests.

    The model, runner, and tokenizer are borrowed and identity-bound.  This
    object owns only the I129 immutable model resources it creates.  It does
    not own or close the runner, an ADB transport, or a ResidentSession.
    Exactly one text request may be active at a time.
    """

    __slots__ = (
        "_active",
        "_closed",
        "_i129_session_model",
        "_model",
        "_poisoned",
        "_runner",
        "_tokenizer",
    )

    def __init__(
        self,
        model: ResidentGPT2Q8GenerationModel,
        runner: Any,
        tokenizer: PinnedLocalGPT2Tokenizer,
    ) -> None:
        if type(model) is not ResidentGPT2Q8GenerationModel:
            raise ResidentGPT2GenerationError(
                "text session requires an exact resident GPT-2 model"
            )
        if runner is None:
            raise ResidentGPT2GenerationError("text session runner must be non-None")
        if type(tokenizer) is not PinnedLocalGPT2Tokenizer or (
            tokenizer.seal != PINNED_GPT2_TOKENIZER_SEAL
        ):
            raise ResidentGPT2GenerationError(
                "text session tokenizer assets do not match the pin"
            )
        i129_session_model = model.create_i129_session_model(runner)
        if type(i129_session_model) is not ResidentGPT2I129SessionModel:
            try:
                close = getattr(i129_session_model, "close", None)
                if callable(close):
                    close()
            finally:
                raise ResidentGPT2GenerationError(
                    "text session creation returned an invalid I129 owner"
                )
        if (
            i129_session_model._runner is not runner
            or i129_session_model.closed
            or i129_session_model.poisoned
            or i129_session_model.active_request
        ):
            try:
                i129_session_model.close()
            finally:
                raise ResidentGPT2GenerationError(
                    "text session I129 owner is not available for the runner"
                )
        self._model = model
        self._runner = runner
        self._tokenizer = tokenizer
        self._i129_session_model = i129_session_model
        self._closed = False
        self._active = False
        self._poisoned = False

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def active_request(self) -> bool:
        return self._active

    @property
    def poisoned(self) -> bool:
        return self._poisoned

    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int,
        text_sink: Callable[[ResidentGPT2TextStreamEvent], None],
        eos_token_id: int | None = None,
    ) -> ResidentGPT2TextGenerationResult:
        """Run one request while retaining the session-owned immutable model."""

        if self._closed:
            raise ResidentGPT2GenerationError("text session is closed")
        if self._poisoned:
            raise ResidentGPT2GenerationError("text session is poisoned")
        if self._active:
            raise ResidentGPT2GenerationError(
                "text session does not allow a reentrant request"
            )
        if (
            self._i129_session_model.closed
            or self._i129_session_model.poisoned
            or self._i129_session_model.active_request
        ):
            raise ResidentGPT2GenerationError(
                "text session I129 owner is not available"
            )
        self._active = True
        try:
            return generate_resident_text_streaming(
                self._model,
                self._runner,
                prompt,
                tokenizer=self._tokenizer,
                max_new_tokens=max_new_tokens,
                text_sink=text_sink,
                eos_token_id=eos_token_id,
                i129_session_model=self._i129_session_model,
            )
        finally:
            self._active = False
            if self._i129_session_model.poisoned:
                self._poisoned = True

    def close(self) -> None:
        """Release the owned I129 resources exactly once; keep borrows open."""

        if self._closed:
            return
        if self._active:
            raise ResidentGPT2GenerationError(
                "cannot close a text session with an active request"
            )
        self._closed = True
        self._i129_session_model.close()

    def __enter__(self) -> "ResidentGPT2TextSession":
        if self._closed:
            raise ResidentGPT2GenerationError("text session is closed")
        if self._poisoned:
            raise ResidentGPT2GenerationError("text session is poisoned")
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
