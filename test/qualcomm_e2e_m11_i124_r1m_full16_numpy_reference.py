"""Independent host-NumPy full-16 oracle for I124 F-B7 comparison."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import struct
from typing import Final, NoReturn

import numpy as np

from helion._compiler.qualcomm import resident_gpt2_generation as generation
from helion._compiler.qualcomm.resident_gpt2 import (
    OwnedResidentDiagnosticBatch,
    ResidentDiagnosticBatchBundle,
    ResidentDiagnosticBatchSession,
    ResidentSingleDiagnosticBatchSession,
)
from test import qualcomm_e2e_m11_i124_r1m_same_request_full16_lm_head_capture as capture


SCHEMA: Final = "qualcomm-e2e-m11-i124-r1m-full16-numpy-reference-v1"
STATUS: Final = "NUMPY_REFERENCE_593_CAPTURED_RELEASE_BLOCKED"


class I124NumpyReferenceError(RuntimeError):
    pass


def _fail() -> NoReturn:
    raise I124NumpyReferenceError("i124 independent NumPy reference refused") from None


def _sha(payload: bytes | bytearray | memoryview) -> str:
    return hashlib.sha256(payload).hexdigest()


def _request_sha(token_id: int, position: int) -> str:
    return _sha(struct.pack("<II", token_id, position))


@dataclass(frozen=True, slots=True)
class I124NumpyReferenceResult:
    schema: str
    status: str
    prompt_token_ids: tuple[int, ...]
    generated_token_ids: tuple[int, ...]
    embedding_request_sha256s: tuple[str, ...]
    selection_logits_sha256s: tuple[str, ...]
    coordinate_count: int
    reference_execution: str
    board_authoritative: bool
    current_route_is_complete_board_e2e: bool
    release_blocked: bool


@dataclass(frozen=True, slots=True)
class I124NumpyReferenceReceipt:
    schema: str
    status: str
    component_sha256s: tuple[str, ...]
    coordinate_sha256s: tuple[str, ...]
    joined_coordinates_sha256: str
    component_count: int
    coordinate_count: int
    capture_byte_count: int
    reference_execution: str
    board_authoritative: bool
    current_route_is_complete_board_e2e: bool
    release_blocked: bool


class I124NumpyReferenceBundle:
    __slots__ = ("receipt", "_payloads", "_next", "_released")

    def __init__(
        self,
        receipt: I124NumpyReferenceReceipt,
        payloads: list[bytearray],
    ) -> None:
        if (
            validate_receipt(receipt) is not True
            or len(payloads) != capture.COORDINATE_COUNT
            or tuple(_sha(payload) for payload in payloads)
            != receipt.coordinate_sha256s
        ):
            for payload in payloads:
                payload[:] = bytes(len(payload))
            _fail()
        self.receipt = receipt
        self._payloads: list[bytearray | None] = payloads
        self._next = 0
        self._released = False

    @property
    def released(self) -> bool:
        return self._released

    def take(self, ordinal: int) -> bytearray:
        if self._released or type(ordinal) is not int or ordinal != self._next:
            self.abort_wipe()
            _fail()
        payload = self._payloads[ordinal]
        if type(payload) is not bytearray or _sha(payload) != (
            self.receipt.coordinate_sha256s[ordinal]
        ):
            self.abort_wipe()
            _fail()
        self._payloads[ordinal] = None
        self._next += 1
        self._released = self._next == capture.COORDINATE_COUNT
        return payload

    def abort_wipe(self) -> None:
        for index, payload in enumerate(self._payloads):
            if type(payload) is bytearray:
                payload[:] = bytes(len(payload))
                self._payloads[index] = None
        self._released = True


def validate_result(value: object) -> bool:
    try:
        return bool(
            type(value) is I124NumpyReferenceResult
            and value.schema == SCHEMA
            and value.status == STATUS
            and value.prompt_token_ids == capture.EXPECTED_PROMPT
            and type(value.generated_token_ids) is tuple
            and len(value.generated_token_ids) == 16
            and all(type(token) is int and 0 <= token < 50_257
                    for token in value.generated_token_ids)
            and type(value.embedding_request_sha256s) is tuple
            and value.embedding_request_sha256s == tuple(
                _request_sha(token_id, position)
                for position, token_id in enumerate(
                    value.prompt_token_ids + value.generated_token_ids[:-1]
                )
            )
            and type(value.selection_logits_sha256s) is tuple
            and len(value.selection_logits_sha256s) == 16
            and all(type(digest) is str and len(digest) == 64
                    for digest in value.selection_logits_sha256s)
            and value.coordinate_count == capture.COORDINATE_COUNT
            and value.reference_execution == "HOST_NUMPY_FP32_REFERENCE_ONLY"
            and value.board_authoritative is False
            and value.current_route_is_complete_board_e2e is False
            and value.release_blocked is True
        )
    except BaseException:
        return False


def _joined(coordinate_sha256s: tuple[str, ...]) -> str:
    return hashlib.sha256(
        b"helion.qualcomm.e2e.m11.i124.numpy_reference.v1\x00"
        + b"".join(
            f"{ordinal}:{digest}\n".encode("ascii")
            for ordinal, digest in enumerate(coordinate_sha256s)
        )
    ).hexdigest()


def validate_receipt(value: object) -> bool:
    try:
        return bool(
            type(value) is I124NumpyReferenceReceipt
            and value.schema == SCHEMA
            and value.status == STATUS
            and type(value.component_sha256s) is tuple
            and len(value.component_sha256s) == capture.COMPONENT_COUNT
            and type(value.coordinate_sha256s) is tuple
            and len(value.coordinate_sha256s) == capture.COORDINATE_COUNT
            and all(type(digest) is str and len(digest) == 64
                    for digest in value.component_sha256s
                    + value.coordinate_sha256s)
            and value.joined_coordinates_sha256 == _joined(
                value.coordinate_sha256s
            )
            and value.component_count == capture.COMPONENT_COUNT
            and value.coordinate_count == capture.COORDINATE_COUNT
            and value.capture_byte_count == capture.CAPTURE_BYTES
            and value.reference_execution == "HOST_NUMPY_FP32_REFERENCE_ONLY"
            and value.board_authoritative is False
            and value.current_route_is_complete_board_e2e is False
            and value.release_blocked is True
        )
    except BaseException:
        return False


def _receipt(
    components: list[bytearray], coordinates: list[bytearray]
) -> I124NumpyReferenceReceipt:
    coordinate_sha256s = tuple(_sha(value) for value in coordinates)
    return I124NumpyReferenceReceipt(
        schema=SCHEMA,
        status=STATUS,
        component_sha256s=tuple(_sha(value) for value in components),
        coordinate_sha256s=coordinate_sha256s,
        joined_coordinates_sha256=_joined(coordinate_sha256s),
        component_count=capture.COMPONENT_COUNT,
        coordinate_count=capture.COORDINATE_COUNT,
        capture_byte_count=capture.CAPTURE_BYTES,
        reference_execution="HOST_NUMPY_FP32_REFERENCE_ONLY",
        board_authoritative=False,
        current_route_is_complete_board_e2e=False,
        release_blocked=True,
    )


def _select(
    terminal: np.ndarray, weight: np.ndarray
) -> tuple[int, bytearray, bytearray]:
    logits: np.ndarray | None = None
    try:
        terminal = generation._validate_terminal_hidden(terminal, hidden_size=768)
        weight = generation._require_fp32_c_matrix(
            weight,
            shape=(50_257, 768),
            path="i124.numpy_reference.lm_head_weight",
            require_immutable_bytes=False,
        )
        logits = np.matmul(terminal, weight.T)
        logits = generation._require_fp32_c_matrix(
            logits,
            shape=(1, 50_257),
            path="i124.numpy_reference.logits",
            require_immutable_bytes=False,
        )
        if np.shares_memory(logits, terminal) or np.shares_memory(logits, weight):
            _fail()
        token_id = int(np.argmax(logits[0]))
        return (
            token_id,
            bytearray(memoryview(terminal).cast("B")),
            bytearray(memoryview(logits).cast("B")),
        )
    finally:
        if logits is not None:
            logits[...] = np.float32(0.0)
        terminal[...] = np.float32(0.0)


def capture_full16_numpy_reference(
    model: generation.ResidentGPT2Q8GenerationModel,
    runner: object,
) -> tuple[I124NumpyReferenceResult, I124NumpyReferenceBundle]:
    """Capture the same 593 coordinates without invoking mode 531."""

    if type(model) is not generation.ResidentGPT2Q8GenerationModel:
        _fail()
    request = prefix_session = decode_session = None
    prefix_batch: OwnedResidentDiagnosticBatch | None = None
    decode_bundle: ResidentDiagnosticBatchBundle | None = None
    terminal: np.ndarray | None = None
    raw: list[bytearray] = []
    bundle: I124NumpyReferenceBundle | None = None
    result: I124NumpyReferenceResult | None = None
    body_error: BaseException | None = None
    try:
        request = model.assets.create_request_with_resident_embeddings(
            runner,
            token_embedding=model.token_embedding,
            position_embedding=model.position_embedding,
            kv_capacity=22,
        )
        request_hashes: list[str] = []
        terminals: list[bytearray] = []
        logits_payloads: list[bytearray] = []
        generated: list[int] = []
        logits_hashes: list[str] = []
        for position, token_id in enumerate(capture.EXPECTED_PROMPT):
            request_hashes.append(_request_sha(token_id, position))
            if position < 6:
                request.token_step_from_ids_discard_terminal(token_id, position)
                continue
            prefix_session = ResidentSingleDiagnosticBatchSession(runner)
            terminal = request.token_step_from_ids_with_numeric_batch(
                token_id, position, prefix_session, resident_step=0
            )
            selected, terminal_payload, logits_payload = _select(
                terminal, model.lm_head_weight
            )
            terminal = None
            raw.extend((terminal_payload, logits_payload))
            terminals.append(terminal_payload)
            logits_payloads.append(logits_payload)
            generated.append(selected)
            logits_hashes.append(_sha(logits_payload))
            prefix_batch = prefix_session.finish()
        if len(generated) != 1 or prefix_batch is None:
            _fail()

        decode_session = ResidentDiagnosticBatchSession(runner)
        for resident_step in range(15):
            position = len(capture.EXPECTED_PROMPT) + resident_step
            token_id = generated[-1]
            request_hashes.append(_request_sha(token_id, position))
            terminal = request.token_step_from_ids_with_numeric_batch(
                token_id, position, decode_session, resident_step=resident_step
            )
            selected, terminal_payload, logits_payload = _select(
                terminal, model.lm_head_weight
            )
            terminal = None
            raw.extend((terminal_payload, logits_payload))
            terminals.append(terminal_payload)
            logits_payloads.append(logits_payload)
            generated.append(selected)
            logits_hashes.append(_sha(logits_payload))
        decode_bundle = decode_session.finish()

        prefix_payload = prefix_batch.take()
        prefix_batch = None
        decode_payloads = list(decode_bundle.take())
        decode_bundle = None
        raw.extend((prefix_payload, *decode_payloads))
        components = [
            prefix_payload,
            terminals[0],
            logits_payloads[0],
            *decode_payloads,
            *logits_payloads[1:],
        ]
        coordinates = capture._coordinate_payloads(components)
        receipt = _receipt(components, coordinates)
        bundle = I124NumpyReferenceBundle(receipt, coordinates)
        result = I124NumpyReferenceResult(
            schema=SCHEMA,
            status=STATUS,
            prompt_token_ids=capture.EXPECTED_PROMPT,
            generated_token_ids=tuple(generated),
            embedding_request_sha256s=tuple(request_hashes),
            selection_logits_sha256s=tuple(logits_hashes),
            coordinate_count=capture.COORDINATE_COUNT,
            reference_execution="HOST_NUMPY_FP32_REFERENCE_ONLY",
            board_authoritative=False,
            current_route_is_complete_board_e2e=False,
            release_blocked=True,
        )
        if validate_result(result) is not True:
            _fail()
    except BaseException as error:
        body_error = error
    finally:
        if terminal is not None:
            terminal[...] = np.float32(0.0)
        for payload in raw:
            payload[:] = bytes(len(payload))
        cleanup_errors: list[BaseException] = []
        for cleanup in (
            None if prefix_batch is None else prefix_batch.abort_wipe,
            None if decode_bundle is None else decode_bundle.abort_wipe,
            None if prefix_session is None else prefix_session.abort,
            None if decode_session is None else decode_session.abort,
            None if request is None else request.close,
        ):
            if cleanup is not None:
                try:
                    cleanup()
                except BaseException as error:
                    cleanup_errors.append(error)
        if cleanup_errors and bundle is not None:
            bundle.abort_wipe()
            bundle = None
    if body_error is not None:
        if cleanup_errors:
            raise body_error from cleanup_errors[0]
        raise body_error
    if cleanup_errors:
        raise cleanup_errors[0]
    if result is None or bundle is None:
        _fail()
    return result, bundle
