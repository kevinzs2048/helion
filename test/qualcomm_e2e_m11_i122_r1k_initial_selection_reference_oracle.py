"""Board-free I122 reference oracle and owned 38-coordinate bundle."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Any, Callable, Final, NoReturn

import numpy as np

from helion._compiler.qualcomm import resident_gpt2_generation as generation
from test import qualcomm_e2e_m11_i122_r1k_initial_selection_numeric_inventory as inventory


SCHEMA: Final = "qualcomm-e2e-m11-i122-r1k-initial-selection-oracle-v1"
REFUSAL: Final = "i122 r1k initial selection reference oracle refused"
EXPECTED_PROMPT: Final = (464, 360, 4303, 4539, 262, 19887, 13)


class I122InitialSelectionOracleError(RuntimeError):
    """The board-free oracle or owned capture contract failed closed."""


@dataclass(frozen=True, slots=True)
class InitialSelectionOracleReceipt:
    schema: str
    purpose: str
    prompt_token_ids: tuple[int, ...]
    selected_token_id: int
    final_hidden_sha256: str
    logits_sha256: str
    coordinate_sha256s: tuple[str, ...]
    joined_coordinates_sha256: str
    coordinate_count: int
    byte_count: int
    logits_compute_count: int
    request_token_step_count: int
    diagnostic_token_step_count: int
    board_touched: bool


class InitialSelectionCaptureBundle:
    """Own and release every canonical coordinate exactly once in order."""

    __slots__ = ("receipt", "_payloads", "_next", "_released")

    def __init__(
        self,
        receipt: InitialSelectionOracleReceipt,
        payloads: list[bytearray],
    ) -> None:
        copies: list[bytearray] = []
        try:
            coordinates = inventory.canonical_coordinates()
            if (
                validate_receipt(receipt) is not True
                or type(payloads) is not list
                or len(payloads) != len(coordinates)
                or any(
                    type(payload) is not bytearray
                    or len(payload) != coordinates[index].byte_count
                    or hashlib.sha256(payload).hexdigest()
                    != receipt.coordinate_sha256s[index]
                    for index, payload in enumerate(payloads)
                )
            ):
                _fail()
            copies = [bytearray(payload) for payload in payloads]
        finally:
            if type(payloads) is list:
                for payload in payloads:
                    if type(payload) is bytearray:
                        payload[:] = bytes(len(payload))
        self.receipt = receipt
        self._payloads: list[bytearray | None] = copies
        self._next = 0
        self._released = False

    @property
    def released(self) -> bool:
        return self._released

    def take(self, ordinal: int) -> bytearray:
        try:
            coordinates = inventory.canonical_coordinates()
            if (
                self._released
                or type(ordinal) is not int
                or ordinal != self._next
                or ordinal >= len(coordinates)
            ):
                self.abort_wipe()
                _fail()
            payload = self._payloads[ordinal]
            if (
                type(payload) is not bytearray
                or len(payload) != coordinates[ordinal].byte_count
                or hashlib.sha256(payload).hexdigest()
                != self.receipt.coordinate_sha256s[ordinal]
            ):
                self.abort_wipe()
                _fail()
            result = bytearray(payload)
            payload[:] = bytes(len(payload))
            self._payloads[ordinal] = None
            self._next += 1
            if self._next == len(coordinates):
                self._released = True
            return result
        except I122InitialSelectionOracleError:
            raise
        except BaseException:
            self.abort_wipe()
            _fail()

    def abort_wipe(self) -> None:
        for index, payload in enumerate(self._payloads):
            if type(payload) is bytearray:
                payload[:] = bytes(len(payload))
                self._payloads[index] = None
        self._released = True


@dataclass(slots=True)
class _LayerCapturePackage:
    layer_payloads: list[bytearray]
    final_hidden_payload: bytearray

    def abort_wipe(self) -> None:
        for payload in self.layer_payloads:
            payload[:] = bytes(len(payload))
        self.final_hidden_payload[:] = bytes(len(self.final_hidden_payload))


class _InitialSelectionCollector:
    __slots__ = ("_payloads", "_cursor", "_aborted")

    def __init__(self) -> None:
        self._payloads: list[bytearray] = []
        self._cursor = 0
        self._aborted = False

    def capture_pre_ln(
        self,
        runner: object,
        ingress_handle: object,
        ln_params: object,
    ) -> None:
        return None

    def capture(
        self,
        runner: object,
        handle: object,
        layer: int,
        tap: str,
    ) -> None:
        try:
            expected = inventory.canonical_coordinates()[self._cursor]
            if (
                self._aborted
                or self._cursor >= inventory.LAYER_COORDINATE_COUNT
                or (layer, tap) != (expected.layer, expected.tap)
            ):
                _fail()
            value = runner.materialize_resident_fp32(handle, release=False)
            payload = _fp32_payload(
                value,
                shape=(1, inventory.HIDDEN_ELEMENTS),
            )
            value[...] = np.float32(0.0)
            self._payloads.append(payload)
            self._cursor += 1
        except I122InitialSelectionOracleError:
            self.abort()
            raise
        except BaseException:
            self.abort()
            _fail()

    def finalize(self, terminal: object) -> _LayerCapturePackage:
        try:
            if (
                self._aborted
                or self._cursor != inventory.LAYER_COORDINATE_COUNT
                or len(self._payloads) != inventory.LAYER_COORDINATE_COUNT
            ):
                _fail()
            final_hidden = _fp32_payload(
                terminal,
                shape=(1, inventory.HIDDEN_ELEMENTS),
            )
            result = _LayerCapturePackage(self._payloads, final_hidden)
            self._payloads = []
            self._aborted = True
            return result
        except I122InitialSelectionOracleError:
            self.abort()
            raise
        except BaseException:
            self.abort()
            _fail()

    def abort(self) -> None:
        for payload in self._payloads:
            payload[:] = bytes(len(payload))
        self._payloads.clear()
        self._aborted = True


def _fail() -> NoReturn:
    raise I122InitialSelectionOracleError(REFUSAL) from None


def _fp32_payload(value: object, *, shape: tuple[int, int]) -> bytearray:
    try:
        if (
            type(value) is not np.ndarray
            or value.dtype != np.float32
            or value.shape != shape
            or not value.flags.c_contiguous
            or not bool(np.isfinite(value).all())
        ):
            _fail()
        little = value.astype(np.dtype("<f4"), copy=False)
        return bytearray(memoryview(little).cast("B"))
    except I122InitialSelectionOracleError:
        raise
    except BaseException:
        _fail()


def joined_coordinates_sha256(coordinate_sha256s: object) -> str:
    try:
        if (
            type(coordinate_sha256s) is not tuple
            or len(coordinate_sha256s) != inventory.TOTAL_COORDINATE_COUNT
            or any(
                type(value) is not str
                or len(value) != 64
                or any(
                    character not in "0123456789abcdef"
                    for character in value
                )
                for value in coordinate_sha256s
            )
        ):
            _fail()
        digest = hashlib.sha256(
            b"helion.qualcomm.e2e.m11.i122.coordinates.v1\x00"
        )
        for ordinal, value in enumerate(coordinate_sha256s):
            digest.update(f"{ordinal}:{value}\n".encode("ascii"))
        return digest.hexdigest()
    except I122InitialSelectionOracleError:
        raise
    except BaseException:
        _fail()


def capture_selection_once(
    terminal_hidden: object,
    lm_head_weight: object,
    *,
    matmul: Callable[[np.ndarray, np.ndarray], np.ndarray] = np.matmul,
) -> tuple[int, bytearray, bytearray]:
    """Compute logits once and return fresh final-hidden and logits bytes."""

    final_payload = bytearray()
    logits_payload = bytearray()
    logits: np.ndarray | None = None
    logits_is_transient = False
    try:
        if not callable(matmul):
            _fail()
        terminal = generation._validate_terminal_hidden(
            terminal_hidden,
            hidden_size=inventory.HIDDEN_ELEMENTS,
        )
        weight = generation._require_fp32_c_matrix(
            lm_head_weight,
            shape=(inventory.VOCAB_ELEMENTS, inventory.HIDDEN_ELEMENTS),
            path="i122.lm_head_weight",
            require_immutable_bytes=False,
        )
        final_payload = _fp32_payload(
            terminal,
            shape=(1, inventory.HIDDEN_ELEMENTS),
        )
        logits = matmul(terminal, weight.T)
        logits_is_transient = bool(
            type(logits) is np.ndarray
            and not np.shares_memory(logits, terminal)
            and not np.shares_memory(logits, weight)
        )
        if not logits_is_transient:
            _fail()
        logits_payload = _fp32_payload(
            logits,
            shape=(1, inventory.VOCAB_ELEMENTS),
        )
        token_id = int(np.argmax(logits[0]))
        return token_id, final_payload, logits_payload
    except I122InitialSelectionOracleError:
        final_payload[:] = bytes(len(final_payload))
        logits_payload[:] = bytes(len(logits_payload))
        raise
    except BaseException:
        final_payload[:] = bytes(len(final_payload))
        logits_payload[:] = bytes(len(logits_payload))
        _fail()
    finally:
        if logits_is_transient and logits is not None:
            logits[...] = np.float32(0.0)


def capture_board_free_initial_selection(
    model: object,
    runner: object,
    *,
    prompt_token_ids: tuple[int, ...] = EXPECTED_PROMPT,
    matmul: Callable[[np.ndarray, np.ndarray], np.ndarray] = np.matmul,
) -> InitialSelectionCaptureBundle:
    """Run sequential prefill and capture its terminal selection numerics."""

    request: object | None = None
    package: _LayerCapturePackage | None = None
    payloads: list[bytearray] = []
    succeeded = False
    try:
        if (
            type(model) is not generation.ResidentGPT2Q8GenerationModel
            or type(prompt_token_ids) is not tuple
            or prompt_token_ids != EXPECTED_PROMPT
        ):
            _fail()
        request = model.assets.create_request(
            runner,
            kv_capacity=len(prompt_token_ids),
        )
        terminal: np.ndarray | None = None
        regular_steps = 0
        for position, token_id in enumerate(prompt_token_ids):
            ingress = generation._build_host_ingress(
                model.token_embedding,
                model.position_embedding,
                token_id=token_id,
                position=position,
            )
            if position + 1 == len(prompt_token_ids):
                collector = _InitialSelectionCollector()
                terminal, package = request.token_step_with_diagnostic(
                    ingress, collector
                )
            else:
                terminal = request.token_step(ingress)
                regular_steps += 1
        request.close()
        request = None
        if type(package) is not _LayerCapturePackage:
            _fail()
        token_id, final_payload, logits_payload = capture_selection_once(
            terminal,
            model.lm_head_weight,
            matmul=matmul,
        )
        if package.final_hidden_payload != final_payload:
            _fail()
        package.final_hidden_payload[:] = bytes(
            len(package.final_hidden_payload)
        )
        payloads = [*package.layer_payloads, final_payload, logits_payload]
        package.layer_payloads = []
        coordinate_sha256s = tuple(
            hashlib.sha256(payload).hexdigest() for payload in payloads
        )
        receipt = InitialSelectionOracleReceipt(
            schema=SCHEMA,
            purpose=inventory.PURPOSE,
            prompt_token_ids=prompt_token_ids,
            selected_token_id=token_id,
            final_hidden_sha256=hashlib.sha256(final_payload).hexdigest(),
            logits_sha256=hashlib.sha256(logits_payload).hexdigest(),
            coordinate_sha256s=coordinate_sha256s,
            joined_coordinates_sha256=joined_coordinates_sha256(
                coordinate_sha256s
            ),
            coordinate_count=inventory.TOTAL_COORDINATE_COUNT,
            byte_count=inventory.TOTAL_CAPTURE_BYTES,
            logits_compute_count=1,
            request_token_step_count=regular_steps + 1,
            diagnostic_token_step_count=1,
            board_touched=False,
        )
        bundle = InitialSelectionCaptureBundle(receipt, payloads)
        succeeded = True
        return bundle
    except I122InitialSelectionOracleError:
        raise
    except BaseException:
        _fail()
    finally:
        if request is not None:
            try:
                request.close()
            except BaseException:
                pass
        if package is not None:
            package.abort_wipe()
        if not succeeded:
            for payload in payloads:
                payload[:] = bytes(len(payload))


def validate_receipt(value: object) -> bool:
    try:
        return bool(
            type(value) is InitialSelectionOracleReceipt
            and value.schema == SCHEMA
            and value.purpose == inventory.PURPOSE
            and value.prompt_token_ids == EXPECTED_PROMPT
            and type(value.selected_token_id) is int
            and 0 <= value.selected_token_id < inventory.VOCAB_ELEMENTS
            and all(
                type(digest) is str
                and len(digest) == 64
                and all(character in "0123456789abcdef" for character in digest)
                for digest in (
                    value.final_hidden_sha256,
                    value.logits_sha256,
                )
            )
            and type(value.coordinate_sha256s) is tuple
            and len(value.coordinate_sha256s) == 38
            and all(
                type(digest) is str
                and len(digest) == 64
                and all(
                    character in "0123456789abcdef"
                    for character in digest
                )
                for digest in value.coordinate_sha256s
            )
            and value.final_hidden_sha256 == value.coordinate_sha256s[36]
            and value.logits_sha256 == value.coordinate_sha256s[37]
            and value.joined_coordinates_sha256
            == joined_coordinates_sha256(value.coordinate_sha256s)
            and value.coordinate_count == 38
            and value.byte_count == 314_692
            and value.logits_compute_count == 1
            and value.request_token_step_count == 7
            and value.diagnostic_token_step_count == 1
            and value.board_touched is False
        )
    except BaseException:
        return False
