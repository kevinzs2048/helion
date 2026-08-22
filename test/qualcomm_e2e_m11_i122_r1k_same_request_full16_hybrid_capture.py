"""I122 same-request full-16 hybrid numeric capture.

The transformer core and KV cache remain in one request for all 22 token
steps.  Embedding construction and the tied-WTE language-model head are still
host operations, so this module deliberately blocks release and any complete
board-E2E claim.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Any, Callable, Final, NoReturn

import numpy as np

from helion._compiler.qualcomm import resident_gpt2_generation as generation
from helion._compiler.qualcomm.resident_gpt2 import OwnedResidentDiagnosticBatch
from helion._compiler.qualcomm.resident_gpt2 import ResidentDiagnosticBatchBundle
from helion._compiler.qualcomm.resident_gpt2 import ResidentDiagnosticBatchSession
from helion._compiler.qualcomm.resident_gpt2 import (
    ResidentSingleDiagnosticBatchSession,
)
from test import qualcomm_e2e_m11_i116_r1f_full16_numeric_reference_inventory as i116
from test import qualcomm_e2e_m11_i122_r1k_initial_selection_numeric_inventory as inventory
from test import qualcomm_e2e_m11_i122_r1k_initial_selection_reference_oracle as oracle


SCHEMA: Final = "qualcomm-e2e-m11-i122-r1k-same-request-full16-hybrid-v1"
STATUS: Final = "SAME_REQUEST_FULL16_HYBRID_CAPTURE_RELEASE_BLOCKED"
REFUSAL: Final = "i122 r1k same-request full16 hybrid capture refused"
EXPECTED_PROMPT: Final = oracle.EXPECTED_PROMPT
COMPONENT_BYTES: Final = (
    inventory.LAYER_PACKET_BYTES,
    inventory.HIDDEN_ELEMENTS * inventory.ELEMENT_BYTES,
    inventory.VOCAB_ELEMENTS * inventory.ELEMENT_BYTES,
    *(i116.VECTOR_BYTES * 36 for _step in range(i116.RESIDENT_STEPS)),
)
COMPONENT_COUNT: Final = 18
COORDINATE_COUNT: Final = 578
CAPTURE_BYTES: Final = inventory.TOTAL_CAPTURE_BYTES + i116.REFERENCE_BYTES


class SameRequestFull16HybridCaptureError(RuntimeError):
    """The hybrid route or its owned evidence failed closed."""


@dataclass(frozen=True, slots=True)
class SameRequestFull16HybridResult:
    schema: str
    status: str
    prompt_token_ids: tuple[int, ...]
    generated_token_ids: tuple[int, ...]
    all_token_ids: tuple[int, ...]
    max_new_tokens: int
    finish_reason: str
    ingress_sha256s: tuple[str, ...]
    selection_logits_sha256s: tuple[str, ...]
    transformer_token_step_count: int
    prefix_discard_token_step_count: int
    terminal_host_materialization_count: int
    diagnostic_host_materialization_count: int
    combined_host_materialization_count: int
    numeric_invoke_count: int
    kv_append_invoke_count: int
    host_ingress_build_count: int
    host_lm_head_call_count: int
    board_lm_head_call_count: int
    model_core_same_request: bool
    embeddings_execution: str
    lm_head_execution: str
    current_route_is_complete_board_e2e: bool
    release_blocked: bool


@dataclass(frozen=True, slots=True)
class SameRequestFull16HybridCaptureReceipt:
    schema: str
    status: str
    component_sha256s: tuple[str, ...]
    coordinate_sha256s: tuple[str, ...]
    joined_coordinates_sha256: str
    component_count: int
    coordinate_count: int
    capture_byte_count: int
    model_core_same_request: bool
    embeddings_execution: str
    lm_head_execution: str
    current_route_is_complete_board_e2e: bool
    release_blocked: bool


def _fail() -> NoReturn:
    raise SameRequestFull16HybridCaptureError(REFUSAL) from None


def _sha(value: object) -> bool:
    return bool(
        type(value) is str
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _payload_sha256(value: bytearray) -> str:
    return hashlib.sha256(value).hexdigest()


def _coordinate_views(components: list[bytearray]) -> tuple[memoryview, ...]:
    if (
        type(components) is not list
        or len(components) != COMPONENT_COUNT
        or any(
            type(payload) is not bytearray or len(payload) != expected
            for payload, expected in zip(components, COMPONENT_BYTES)
        )
    ):
        _fail()
    views: list[memoryview] = []
    prefix = memoryview(components[0])
    for ordinal in range(inventory.LAYER_COORDINATE_COUNT):
        start = ordinal * i116.VECTOR_BYTES
        views.append(prefix[start : start + i116.VECTOR_BYTES])
    views.append(memoryview(components[1]))
    views.append(memoryview(components[2]))
    for step in range(i116.RESIDENT_STEPS):
        batch = memoryview(components[3 + step])
        for offset in range(36):
            start = offset * i116.VECTOR_BYTES
            views.append(batch[start : start + i116.VECTOR_BYTES])
    if len(views) != COORDINATE_COUNT:
        _fail()
    return tuple(views)


def joined_coordinates_sha256(coordinate_sha256s: object) -> str:
    if (
        type(coordinate_sha256s) is not tuple
        or len(coordinate_sha256s) != COORDINATE_COUNT
        or any(not _sha(value) for value in coordinate_sha256s)
    ):
        _fail()
    digest = hashlib.sha256(b"helion.qualcomm.e2e.m11.i122.hybrid.v1\x00")
    for ordinal, value in enumerate(coordinate_sha256s):
        digest.update(f"{ordinal}:{value}\n".encode("ascii"))
    return digest.hexdigest()


def validate_result(value: object) -> bool:
    try:
        return bool(
            type(value) is SameRequestFull16HybridResult
            and value.schema == SCHEMA
            and value.status == STATUS
            and value.prompt_token_ids == EXPECTED_PROMPT
            and type(value.generated_token_ids) is tuple
            and len(value.generated_token_ids) == 16
            and all(
                type(token) is int and 0 <= token < generation.GPT2_VOCAB_SIZE
                for token in value.generated_token_ids
            )
            and value.all_token_ids
            == value.prompt_token_ids + value.generated_token_ids
            and value.max_new_tokens == 16
            and value.finish_reason == "max_new_tokens"
            and type(value.ingress_sha256s) is tuple
            and len(value.ingress_sha256s) == 22
            and type(value.selection_logits_sha256s) is tuple
            and len(value.selection_logits_sha256s) == 16
            and all(
                _sha(digest)
                for digest in (
                    *value.ingress_sha256s,
                    *value.selection_logits_sha256s,
                )
            )
            and value.transformer_token_step_count == 22
            and value.prefix_discard_token_step_count == 6
            and value.terminal_host_materialization_count == 16
            and value.diagnostic_host_materialization_count == 16
            and value.combined_host_materialization_count == 32
            and value.numeric_invoke_count == 5_830
            and value.kv_append_invoke_count == 528
            and value.host_ingress_build_count == 22
            and value.host_lm_head_call_count == 16
            and value.board_lm_head_call_count == 0
            and value.model_core_same_request is True
            and value.embeddings_execution == "HOST"
            and value.lm_head_execution == "HOST_FP32_TAIL"
            and value.current_route_is_complete_board_e2e is False
            and value.release_blocked is True
        )
    except BaseException:
        return False


def validate_receipt(value: object) -> bool:
    try:
        return bool(
            type(value) is SameRequestFull16HybridCaptureReceipt
            and value.schema == SCHEMA
            and value.status == STATUS
            and type(value.component_sha256s) is tuple
            and len(value.component_sha256s) == COMPONENT_COUNT
            and all(_sha(digest) for digest in value.component_sha256s)
            and type(value.coordinate_sha256s) is tuple
            and len(value.coordinate_sha256s) == COORDINATE_COUNT
            and all(_sha(digest) for digest in value.coordinate_sha256s)
            and value.joined_coordinates_sha256
            == joined_coordinates_sha256(value.coordinate_sha256s)
            and value.component_count == COMPONENT_COUNT
            and value.coordinate_count == COORDINATE_COUNT
            and value.capture_byte_count == CAPTURE_BYTES
            and value.model_core_same_request is True
            and value.embeddings_execution == "HOST"
            and value.lm_head_execution == "HOST_FP32_TAIL"
            and value.current_route_is_complete_board_e2e is False
            and value.release_blocked is True
        )
    except BaseException:
        return False


class SameRequestFull16HybridCaptureBundle:
    """Own the 18 physical payloads and yield 578 coordinates in order."""

    __slots__ = ("receipt", "_components", "_next", "_released")

    def __init__(
        self,
        receipt: SameRequestFull16HybridCaptureReceipt,
        components: list[bytearray],
    ) -> None:
        copies: list[bytearray] = []
        try:
            views = _coordinate_views(components)
            if (
                validate_receipt(receipt) is not True
                or tuple(_payload_sha256(value) for value in components)
                != receipt.component_sha256s
                or tuple(hashlib.sha256(value).hexdigest() for value in views)
                != receipt.coordinate_sha256s
            ):
                _fail()
            copies = [bytearray(value) for value in components]
        finally:
            if type(components) is list:
                for payload in components:
                    if type(payload) is bytearray:
                        payload[:] = bytes(len(payload))
        self.receipt = receipt
        self._components: list[bytearray | None] = copies
        self._next = 0
        self._released = False

    @property
    def released(self) -> bool:
        return self._released

    def take(self, ordinal: int) -> bytearray:
        try:
            if (
                self._released
                or type(ordinal) is not int
                or ordinal != self._next
                or not 0 <= ordinal < COORDINATE_COUNT
            ):
                self.abort_wipe()
                _fail()
            if ordinal < 36:
                component_index = 0
                start = ordinal * i116.VECTOR_BYTES
                byte_count = i116.VECTOR_BYTES
            elif ordinal == 36:
                component_index, start, byte_count = 1, 0, COMPONENT_BYTES[1]
            elif ordinal == 37:
                component_index, start, byte_count = 2, 0, COMPONENT_BYTES[2]
            else:
                decode_ordinal = ordinal - 38
                component_index = 3 + decode_ordinal // 36
                start = (decode_ordinal % 36) * i116.VECTOR_BYTES
                byte_count = i116.VECTOR_BYTES
            component = self._components[component_index]
            if type(component) is not bytearray:
                self.abort_wipe()
                _fail()
            payload = bytearray(component[start : start + byte_count])
            if _payload_sha256(payload) != self.receipt.coordinate_sha256s[ordinal]:
                payload[:] = bytes(len(payload))
                self.abort_wipe()
                _fail()
            component[start : start + byte_count] = bytes(byte_count)
            last_in_component = ordinal in (35, 36, 37) or (
                ordinal >= 38 and (ordinal - 38) % 36 == 35
            )
            if last_in_component:
                component[:] = bytes(len(component))
                self._components[component_index] = None
            self._next += 1
            if self._next == COORDINATE_COUNT:
                self._released = True
            return payload
        except SameRequestFull16HybridCaptureError:
            raise
        except BaseException:
            self.abort_wipe()
            _fail()

    def abort_wipe(self) -> None:
        for index, component in enumerate(self._components):
            if type(component) is bytearray:
                component[:] = bytes(len(component))
                self._components[index] = None
        self._released = True


def _selection_once(
    terminal_hidden: object,
    lm_head_weight: object,
    matmul: Callable[[np.ndarray, np.ndarray], np.ndarray],
) -> tuple[int, str]:
    logits: np.ndarray | None = None
    transient = False
    payload = bytearray()
    try:
        terminal = generation._validate_terminal_hidden(
            terminal_hidden, hidden_size=inventory.HIDDEN_ELEMENTS
        )
        weight = generation._require_fp32_c_matrix(
            lm_head_weight,
            shape=(inventory.VOCAB_ELEMENTS, inventory.HIDDEN_ELEMENTS),
            path="i122.hybrid.lm_head_weight",
            require_immutable_bytes=False,
        )
        logits = matmul(terminal, weight.T)
        transient = bool(
            type(logits) is np.ndarray
            and not np.shares_memory(logits, terminal)
            and not np.shares_memory(logits, weight)
        )
        if not transient:
            _fail()
        logits = generation._require_fp32_c_matrix(
            logits,
            shape=(1, inventory.VOCAB_ELEMENTS),
            path="i122.hybrid.selection_logits",
            require_immutable_bytes=False,
        )
        payload = bytearray(memoryview(logits.astype("<f4", copy=False)).cast("B"))
        return int(np.argmax(logits[0])), _payload_sha256(payload)
    except SameRequestFull16HybridCaptureError:
        raise
    except BaseException:
        _fail()
    finally:
        payload[:] = bytes(len(payload))
        if transient and logits is not None:
            logits[...] = np.float32(0.0)


def _receipt_for_components(
    components: list[bytearray],
) -> SameRequestFull16HybridCaptureReceipt:
    views = _coordinate_views(components)
    coordinate_sha256s = tuple(
        hashlib.sha256(value).hexdigest() for value in views
    )
    return SameRequestFull16HybridCaptureReceipt(
        schema=SCHEMA,
        status=STATUS,
        component_sha256s=tuple(_payload_sha256(value) for value in components),
        coordinate_sha256s=coordinate_sha256s,
        joined_coordinates_sha256=joined_coordinates_sha256(coordinate_sha256s),
        component_count=COMPONENT_COUNT,
        coordinate_count=COORDINATE_COUNT,
        capture_byte_count=CAPTURE_BYTES,
        model_core_same_request=True,
        embeddings_execution="HOST",
        lm_head_execution="HOST_FP32_TAIL",
        current_route_is_complete_board_e2e=False,
        release_blocked=True,
    )


def capture_same_request_full16_hybrid(
    model: object,
    runner: object,
    *,
    prompt_token_ids: tuple[int, ...] = EXPECTED_PROMPT,
    matmul: Callable[[np.ndarray, np.ndarray], np.ndarray] = np.matmul,
) -> tuple[
    SameRequestFull16HybridResult,
    SameRequestFull16HybridCaptureBundle,
]:
    """Run all prompt/decode transformer steps in one request and capture 578."""

    if (
        type(model) is not generation.ResidentGPT2Q8GenerationModel
        or type(prompt_token_ids) is not tuple
        or prompt_token_ids != EXPECTED_PROMPT
        or not callable(matmul)
    ):
        _fail()

    request: object | None = None
    prefix_session: ResidentSingleDiagnosticBatchSession | None = None
    decode_session: ResidentDiagnosticBatchSession | None = None
    prefix_batch: OwnedResidentDiagnosticBatch | None = None
    decode_bundle: ResidentDiagnosticBatchBundle | None = None
    components: list[bytearray] = []
    raw_payloads: list[bytearray] = []
    terminal: np.ndarray | None = None
    capture_bundle: SameRequestFull16HybridCaptureBundle | None = None
    result: SameRequestFull16HybridResult | None = None
    body_error: BaseException | None = None
    try:
        request = model.assets.create_request(runner, kv_capacity=22)
        ingress_sha256s: list[str] = []
        for position, token_id in enumerate(prompt_token_ids):
            ingress = generation._build_host_ingress(
                model.token_embedding,
                model.position_embedding,
                token_id=token_id,
                position=position,
            )
            ingress_sha256s.append(
                generation._sha256_fp32_c_little_endian(
                    ingress, path="i122.hybrid.hidden_ingress"
                )
            )
            if position < 6:
                request.token_step_discard_terminal(ingress)
            else:
                prefix_session = ResidentSingleDiagnosticBatchSession(runner)
                terminal = request.token_step_with_numeric_batch(
                    ingress, prefix_session, resident_step=0
                )
                prefix_batch = prefix_session.finish()

        if terminal is None or prefix_batch is None:
            _fail()
        try:
            selection_capture = oracle.capture_selection_once(
                terminal, model.lm_head_weight, matmul=matmul
            )
            first_token, final_payload, logits_payload = selection_capture
            raw_payloads.extend((final_payload, logits_payload))
        finally:
            terminal[...] = np.float32(0.0)
            terminal = None
        generated = [first_token]
        logits_sha256s = [_payload_sha256(logits_payload)]

        decode_session = ResidentDiagnosticBatchSession(runner)
        for resident_step in range(15):
            position = len(prompt_token_ids) + resident_step
            ingress = generation._build_host_ingress(
                model.token_embedding,
                model.position_embedding,
                token_id=generated[-1],
                position=position,
            )
            ingress_sha256s.append(
                generation._sha256_fp32_c_little_endian(
                    ingress, path="i122.hybrid.hidden_ingress"
                )
            )
            terminal = request.token_step_with_numeric_batch(
                ingress, decode_session, resident_step=resident_step
            )
            try:
                token_id, logits_sha256 = _selection_once(
                    terminal, model.lm_head_weight, matmul
                )
            finally:
                terminal[...] = np.float32(0.0)
                terminal = None
            generated.append(token_id)
            logits_sha256s.append(logits_sha256)
        decode_bundle = decode_session.finish()

        prefix_payload = prefix_batch.take()
        raw_payloads.append(prefix_payload)
        prefix_batch = None
        decode_taken = decode_bundle.take()
        raw_payloads.extend(decode_taken)
        decode_payloads = list(decode_taken)
        decode_bundle = None
        components = [
            prefix_payload,
            final_payload,
            logits_payload,
            *decode_payloads,
        ]
        result = SameRequestFull16HybridResult(
            schema=SCHEMA,
            status=STATUS,
            prompt_token_ids=prompt_token_ids,
            generated_token_ids=tuple(generated),
            all_token_ids=prompt_token_ids + tuple(generated),
            max_new_tokens=16,
            finish_reason="max_new_tokens",
            ingress_sha256s=tuple(ingress_sha256s),
            selection_logits_sha256s=tuple(logits_sha256s),
            transformer_token_step_count=22,
            prefix_discard_token_step_count=6,
            terminal_host_materialization_count=16,
            diagnostic_host_materialization_count=16,
            combined_host_materialization_count=32,
            numeric_invoke_count=5_830,
            kv_append_invoke_count=528,
            host_ingress_build_count=22,
            host_lm_head_call_count=16,
            board_lm_head_call_count=0,
            model_core_same_request=True,
            embeddings_execution="HOST",
            lm_head_execution="HOST_FP32_TAIL",
            current_route_is_complete_board_e2e=False,
            release_blocked=True,
        )
        if validate_result(result) is not True:
            _fail()
        receipt = _receipt_for_components(components)
        capture_bundle = SameRequestFull16HybridCaptureBundle(receipt, components)
        components = []
    except BaseException as error:
        body_error = error
    finally:
        if terminal is not None:
            terminal[...] = np.float32(0.0)
        wiped: set[int] = set()
        for payload in (*raw_payloads, *components):
            if type(payload) is bytearray and id(payload) not in wiped:
                payload[:] = bytes(len(payload))
                wiped.add(id(payload))

        cleanup_errors: list[BaseException] = []
        for cleanup in (
            None if prefix_batch is None else prefix_batch.abort_wipe,
            None if decode_bundle is None else decode_bundle.abort_wipe,
            None if prefix_session is None else prefix_session.abort,
            None if decode_session is None else decode_session.abort,
            None if request is None else request.close,
        ):
            if cleanup is None:
                continue
            try:
                cleanup()
            except BaseException as cleanup_error:
                cleanup_errors.append(cleanup_error)
        if cleanup_errors and capture_bundle is not None:
            capture_bundle.abort_wipe()
            capture_bundle = None

    cleanup_error = cleanup_errors[0] if cleanup_errors else None
    if body_error is not None:
        if cleanup_error is not None:
            raise body_error from cleanup_error
        raise body_error
    if cleanup_error is not None:
        raise cleanup_error
    if result is None or capture_bundle is None:
        _fail()
    return result, capture_bundle
