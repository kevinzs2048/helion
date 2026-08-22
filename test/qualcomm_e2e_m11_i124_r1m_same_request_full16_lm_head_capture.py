"""I124 full-16 capture with resident tied-WTE LM-head/argmax selection."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import struct
from typing import Final, NoReturn

import numpy as np

from helion._compiler.qualcomm import resident_gpt2_generation as generation
from helion._compiler.qualcomm.resident_gpt2 import (
    OwnedI124TiedWteSelection,
    OwnedResidentDiagnosticBatch,
    ResidentDiagnosticBatchBundle,
    ResidentDiagnosticBatchSession,
    ResidentSingleDiagnosticBatchSession,
)
from test import qualcomm_e2e_m11_i116_r1f_full16_numeric_reference_inventory as i116
from test import qualcomm_e2e_m11_i122_r1k_initial_selection_numeric_inventory as inventory
from test import qualcomm_e2e_m11_i122_r1k_initial_selection_reference_oracle as oracle


SCHEMA: Final = "qualcomm-e2e-m11-i124-r1m-resident-lm_head-v1"
STATUS: Final = "RESIDENT_LM_HEAD_FULL16_CAPTURE_RELEASE_BLOCKED"
EXPECTED_PROMPT: Final = oracle.EXPECTED_PROMPT
LOGITS_BYTES: Final = inventory.VOCAB_ELEMENTS * inventory.ELEMENT_BYTES
COMPONENT_BYTES: Final = (
    inventory.LAYER_PACKET_BYTES,
    inventory.HIDDEN_ELEMENTS * inventory.ELEMENT_BYTES,
    LOGITS_BYTES,
    *(i116.VECTOR_BYTES * 36 for _step in range(i116.RESIDENT_STEPS)),
    *(LOGITS_BYTES for _step in range(i116.RESIDENT_STEPS)),
)
COMPONENT_COUNT: Final = 33
COORDINATE_COUNT: Final = 593
CAPTURE_BYTES: Final = (
    inventory.TOTAL_CAPTURE_BYTES
    + i116.REFERENCE_BYTES
    + i116.RESIDENT_STEPS * LOGITS_BYTES
)


class I124LmHeadCaptureError(RuntimeError):
    pass


def _fail() -> NoReturn:
    raise I124LmHeadCaptureError("i124 resident lm_head capture refused") from None


def _sha(payload: bytes | bytearray | memoryview) -> str:
    return hashlib.sha256(payload).hexdigest()


def _request_sha(token_id: int, position: int) -> str:
    return _sha(struct.pack("<II", token_id, position))


def _coordinate_payloads(components: list[bytearray]) -> list[bytearray]:
    if len(components) != COMPONENT_COUNT or any(
        type(payload) is not bytearray or len(payload) != expected
        for payload, expected in zip(components, COMPONENT_BYTES)
    ):
        _fail()
    out: list[bytearray] = []
    for ordinal in range(36):
        start = ordinal * i116.VECTOR_BYTES
        out.append(bytearray(components[0][start:start + i116.VECTOR_BYTES]))
    out.extend((bytearray(components[1]), bytearray(components[2])))
    for batch in components[3:18]:
        for ordinal in range(36):
            start = ordinal * i116.VECTOR_BYTES
            out.append(bytearray(batch[start:start + i116.VECTOR_BYTES]))
    out.extend(bytearray(logits) for logits in components[18:])
    if len(out) != COORDINATE_COUNT:
        _fail()
    return out


@dataclass(frozen=True, slots=True)
class I124LmHeadResult:
    schema: str
    status: str
    prompt_token_ids: tuple[int, ...]
    generated_token_ids: tuple[int, ...]
    embedding_request_sha256s: tuple[str, ...]
    selection_logits_sha256s: tuple[str, ...]
    transformer_token_step_count: int
    prefix_discard_token_step_count: int
    terminal_host_materialization_count: int
    diagnostic_host_materialization_count: int
    numeric_invoke_count: int
    embedding_invoke_count: int
    lm_head_select_invoke_count: int
    kv_append_invoke_count: int
    host_hidden_ingress_count: int
    embedding_stage_allocation_count: int
    embedding_stage_h2d_count: int
    selection_host_materialization_count: int
    embedding_evidence_level: str
    embeddings_execution: str
    lm_head_execution: str
    current_route_is_complete_board_e2e: bool
    performance_gate_met: bool
    release_blocked: bool


@dataclass(frozen=True, slots=True)
class I124LmHeadReceipt:
    schema: str
    status: str
    component_sha256s: tuple[str, ...]
    coordinate_sha256s: tuple[str, ...]
    joined_coordinates_sha256: str
    component_count: int
    coordinate_count: int
    capture_byte_count: int
    embedding_evidence_level: str
    embeddings_execution: str
    lm_head_execution: str
    current_route_is_complete_board_e2e: bool
    release_blocked: bool


class I124LmHeadCaptureBundle:
    """Sequential one-shot ownership for the 593 copied coordinates."""

    __slots__ = ("receipt", "_payloads", "_next", "_released")

    def __init__(self, receipt: I124LmHeadReceipt,
                 payloads: list[bytearray]) -> None:
        if (
            validate_receipt(receipt) is not True
            or len(payloads) != COORDINATE_COUNT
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
        self._released = self._next == COORDINATE_COUNT
        return payload

    def abort_wipe(self) -> None:
        for index, payload in enumerate(self._payloads):
            if type(payload) is bytearray:
                payload[:] = bytes(len(payload))
                self._payloads[index] = None
        self._released = True


def _is_sha(value: object) -> bool:
    return bool(
        type(value) is str
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _joined(coordinate_sha256s: tuple[str, ...]) -> str:
    return hashlib.sha256(
        b"helion.qualcomm.e2e.m11.i124.lm_head.v1\x00"
        + b"".join(
            f"{ordinal}:{digest}\n".encode("ascii")
            for ordinal, digest in enumerate(coordinate_sha256s)
        )
    ).hexdigest()


def validate_result(value: object) -> bool:
    try:
        return bool(
            type(value) is I124LmHeadResult
            and value.schema == SCHEMA
            and value.status == STATUS
            and value.prompt_token_ids == EXPECTED_PROMPT
            and type(value.generated_token_ids) is tuple
            and len(value.generated_token_ids) == 16
            and all(type(token) is int and 0 <= token < 50257
                    for token in value.generated_token_ids)
            and type(value.embedding_request_sha256s) is tuple
            and len(value.embedding_request_sha256s) == 22
            and all(_is_sha(digest) for digest in value.embedding_request_sha256s)
            and value.embedding_request_sha256s == tuple(
                _request_sha(token_id, position)
                for position, token_id in enumerate(
                    EXPECTED_PROMPT + value.generated_token_ids[:-1]
                )
            )
            and type(value.selection_logits_sha256s) is tuple
            and len(value.selection_logits_sha256s) == 16
            and all(_is_sha(digest) for digest in value.selection_logits_sha256s)
            and value.transformer_token_step_count == 22
            and value.prefix_discard_token_step_count == 6
            and value.terminal_host_materialization_count == 16
            and value.diagnostic_host_materialization_count == 16
            and value.numeric_invoke_count == 5868
            and value.embedding_invoke_count == 22
            and value.lm_head_select_invoke_count == 16
            and value.kv_append_invoke_count == 528
            and value.host_hidden_ingress_count == 0
            and value.embedding_stage_allocation_count == 2
            and value.embedding_stage_h2d_count == 38
            and value.selection_host_materialization_count == 16
            and value.embedding_evidence_level == "STRUCTURAL_TARGET"
            and value.embeddings_execution == "DEVICE_RESIDENT_MODE_530_TARGET"
            and value.lm_head_execution == "DEVICE_RESIDENT_MODE_531_TARGET"
            and value.current_route_is_complete_board_e2e is False
            and value.performance_gate_met is False
            and value.release_blocked is True
        )
    except BaseException:
        return False


def validate_receipt(value: object) -> bool:
    try:
        return bool(
            type(value) is I124LmHeadReceipt
            and value.schema == SCHEMA
            and value.status == STATUS
            and type(value.component_sha256s) is tuple
            and len(value.component_sha256s) == COMPONENT_COUNT
            and all(_is_sha(digest) for digest in value.component_sha256s)
            and type(value.coordinate_sha256s) is tuple
            and len(value.coordinate_sha256s) == COORDINATE_COUNT
            and all(_is_sha(digest) for digest in value.coordinate_sha256s)
            and value.joined_coordinates_sha256 == _joined(
                value.coordinate_sha256s
            )
            and value.component_count == COMPONENT_COUNT
            and value.coordinate_count == COORDINATE_COUNT
            and value.capture_byte_count == CAPTURE_BYTES
            and value.embedding_evidence_level == "STRUCTURAL_TARGET"
            and value.embeddings_execution == "DEVICE_RESIDENT_MODE_530_TARGET"
            and value.lm_head_execution == "DEVICE_RESIDENT_MODE_531_TARGET"
            and value.current_route_is_complete_board_e2e is False
            and value.release_blocked is True
        )
    except BaseException:
        return False


def _receipt(components: list[bytearray],
             coordinates: list[bytearray]) -> I124LmHeadReceipt:
    coordinate_sha256s = tuple(_sha(value) for value in coordinates)
    joined = _joined(coordinate_sha256s)
    return I124LmHeadReceipt(
        schema=SCHEMA,
        status=STATUS,
        component_sha256s=tuple(_sha(value) for value in components),
        coordinate_sha256s=coordinate_sha256s,
        joined_coordinates_sha256=joined,
        component_count=COMPONENT_COUNT,
        coordinate_count=COORDINATE_COUNT,
        capture_byte_count=CAPTURE_BYTES,
        embedding_evidence_level="STRUCTURAL_TARGET",
        embeddings_execution="DEVICE_RESIDENT_MODE_530_TARGET",
        lm_head_execution="DEVICE_RESIDENT_MODE_531_TARGET",
        current_route_is_complete_board_e2e=False,
        release_blocked=True,
    )


def _consume_selection(
    terminal: np.ndarray, owner: OwnedI124TiedWteSelection
) -> tuple[int, bytearray, bytearray]:
    """Copy runner outputs for evidence; perform no host selection math."""

    selection: np.ndarray | None = None
    try:
        if type(owner) is not OwnedI124TiedWteSelection:
            _fail()
        generation._validate_terminal_hidden(terminal, hidden_size=768)
        selection, token_id = owner.take()
        if (
            type(selection) is not np.ndarray
            or selection.dtype != np.float32
            or selection.shape != (1, 50_258)
            or not selection.flags.c_contiguous
            or not bool(np.isfinite(selection).all())
            or type(token_id) is not int
            or not 0 <= token_id < 50_257
            or selection[0, 50_257] != np.float32(token_id)
        ):
            _fail()
        return (
            token_id,
            bytearray(memoryview(terminal).cast("B")),
            bytearray(memoryview(selection[:, :50_257]).cast("B")),
        )
    finally:
        terminal[...] = np.float32(0.0)
        if selection is not None:
            selection[...] = np.float32(0.0)
        if type(owner) is OwnedI124TiedWteSelection:
            owner.abort_wipe()


def capture_i124_resident_lm_head_full16(
    model: generation.ResidentGPT2Q8GenerationModel,
    runner: object,
    *,
    prompt_token_ids: tuple[int, ...] = EXPECTED_PROMPT,
) -> tuple[I124LmHeadResult, I124LmHeadCaptureBundle]:
    if (
        type(model) is not generation.ResidentGPT2Q8GenerationModel
        or prompt_token_ids != EXPECTED_PROMPT
    ):
        _fail()

    request = prefix_session = decode_session = None
    prefix_batch: OwnedResidentDiagnosticBatch | None = None
    decode_bundle: ResidentDiagnosticBatchBundle | None = None
    terminal: np.ndarray | None = None
    raw: list[bytearray] = []
    bundle: I124LmHeadCaptureBundle | None = None
    result: I124LmHeadResult | None = None
    body_error: BaseException | None = None
    try:
        request = model.assets.create_request_with_resident_embeddings(
            runner,
            token_embedding=model.token_embedding,
            position_embedding=model.position_embedding,
            kv_capacity=22,
        )
        request_hashes: list[str] = []
        logits_payloads: list[bytearray] = []
        final_payload: bytearray | None = None
        for position, token_id in enumerate(prompt_token_ids):
            request_hashes.append(_request_sha(token_id, position))
            if position < 6:
                request.token_step_from_ids_discard_terminal(token_id, position)
            else:
                prefix_session = ResidentSingleDiagnosticBatchSession(runner)
                terminal, owner = (
                    request
                    .token_step_from_ids_with_numeric_batch_and_i124_selection(
                        token_id, position, prefix_session, resident_step=0
                    )
                )
                first_token, final_payload, first_logits = _consume_selection(
                    terminal, owner
                )
                terminal = None
                raw.extend((final_payload, first_logits))
                logits_payloads.append(first_logits)
                prefix_batch = prefix_session.finish()
        if final_payload is None or prefix_batch is None:
            _fail()
        generated = [first_token]
        logits_hashes = [_sha(logits_payloads[0])]

        decode_session = ResidentDiagnosticBatchSession(runner)
        for resident_step in range(15):
            position = len(prompt_token_ids) + resident_step
            token_id = generated[-1]
            request_hashes.append(_request_sha(token_id, position))
            terminal, owner = (
                request
                .token_step_from_ids_with_numeric_batch_and_i124_selection(
                    token_id,
                    position,
                    decode_session,
                    resident_step=resident_step,
                )
            )
            selected, decode_terminal, decode_logits = _consume_selection(
                terminal, owner
            )
            terminal = None
            raw.extend((decode_terminal, decode_logits))
            logits_payloads.append(decode_logits)
            generated.append(selected)
            logits_hashes.append(_sha(decode_logits))
        decode_bundle = decode_session.finish()

        prefix_payload = prefix_batch.take()
        prefix_batch = None
        decode_payloads = list(decode_bundle.take())
        decode_bundle = None
        raw.extend((prefix_payload, *decode_payloads))
        components = [
            prefix_payload,
            final_payload,
            logits_payloads[0],
            *decode_payloads,
            *logits_payloads[1:],
        ]
        coordinates = _coordinate_payloads(components)
        receipt = _receipt(components, coordinates)
        bundle = I124LmHeadCaptureBundle(receipt, coordinates)
        result = I124LmHeadResult(
            schema=SCHEMA,
            status=STATUS,
            prompt_token_ids=prompt_token_ids,
            generated_token_ids=tuple(generated),
            embedding_request_sha256s=tuple(request_hashes),
            selection_logits_sha256s=tuple(logits_hashes),
            transformer_token_step_count=22,
            prefix_discard_token_step_count=6,
            terminal_host_materialization_count=16,
            diagnostic_host_materialization_count=16,
            numeric_invoke_count=5868,
            embedding_invoke_count=22,
            lm_head_select_invoke_count=16,
            kv_append_invoke_count=528,
            host_hidden_ingress_count=0,
            embedding_stage_allocation_count=2,
            embedding_stage_h2d_count=38,
            selection_host_materialization_count=16,
            embedding_evidence_level="STRUCTURAL_TARGET",
            embeddings_execution="DEVICE_RESIDENT_MODE_530_TARGET",
            lm_head_execution="DEVICE_RESIDENT_MODE_531_TARGET",
            current_route_is_complete_board_e2e=False,
            performance_gate_met=False,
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
