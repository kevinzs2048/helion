"""Actual I120 full15 capture/reference binder; caller owns lock and session."""

from __future__ import annotations

from dataclasses import asdict
from dataclasses import dataclass
import hashlib
import json
from typing import Any, Callable, Final, NoReturn

from helion._compiler.qualcomm.device.hexagon_bridge import ChainWindowGuard
from helion._compiler.qualcomm.resident_gpt2 import OwnedResidentDiagnosticBatch
from helion._compiler.qualcomm.resident_gpt2 import ResidentDiagnosticBatchBundle
from test import qualcomm_e2e_m11_i119_r1h_full15_numeric_batch_orchestration as i119
from test import qualcomm_e2e_m11_i120_r1i_formal_full15_numeric_board_driver as i120
from test import qualcomm_e2e_m2_reference_runner as reference


REFUSAL: Final = "i120 r1i actual formal binder refused"


class ActualI120BinderError(RuntimeError):
    """The actual capture/reference ownership contract failed."""


@dataclass(slots=True)
class LockedBoardCapture:
    generation_result: Any
    measured_receipt: Any
    diagnostic_counters: Any
    batches: tuple[bytearray, ...]
    execution_identity: dict[str, object]
    source_seal_manifest: dict[str, object]
    released: bool = False

    def abort_wipe(self) -> None:
        for payload in self.batches:
            payload[:] = bytes(len(payload))
        self.released = True

    def take(self) -> tuple[bytearray, ...]:
        if self.released or len(self.batches) != 15:
            _fail()
        result = self.batches
        self.batches = ()
        self.released = True
        return result


@dataclass(slots=True)
class PreparedReferenceCapture:
    generation_result: Any
    batches: tuple[bytearray, ...]
    released: bool = False

    def take(self) -> tuple[bytearray, ...]:
        if self.released or len(self.batches) != 15:
            _fail()
        result = self.batches
        self.batches = ()
        self.released = True
        return result

    def abort_wipe(self) -> None:
        for payload in self.batches:
            payload[:] = bytes(len(payload))
        self.released = True


def _fail() -> NoReturn:
    raise ActualI120BinderError(REFUSAL) from None


def capture_locked_board_request(
    prepared: Any,
    measured_runner: Any,
    execution_identity: Any,
    source_seal_manifest: Any,
) -> LockedBoardCapture:
    """Run only the board request while the caller's new-purpose lock is held."""

    bundle: ResidentDiagnosticBatchBundle | None = None
    batches: tuple[bytearray, ...] = ()
    succeeded = False
    try:
        measured_runner.reset_measurements()
        guard = ChainWindowGuard()
        guard.open(at_request_id=measured_runner.context.request_event_mark())
        try:
            result, bundle = (
                prepared.bound_model
                .generate_from_experimental_canonical_prefix_with_numeric_batches(
                    measured_runner,
                    prepared.prefix_result.state,
                    max_new_tokens=16,
                    eos_token_id=None,
                )
            )
        finally:
            guard.close(
                at_request_id=measured_runner.context.request_event_mark()
            )
        receipt = measured_runner.build_receipt(result, guard)
        counters = measured_runner.diagnostic_counters
        batches = bundle.take()
        if (
            len(batches) != 15
            or any(
                type(payload) is not bytearray or len(payload) != 110_592
                for payload in batches
            )
        ):
            _fail()
        i120.execution_identity_sha256(execution_identity)
        seal_raw = json.dumps(
            source_seal_manifest,
            separators=(",", ":"),
        ).encode("ascii") + b"\n"
        if (
            type(source_seal_manifest) is not dict
            or hashlib.sha256(seal_raw).hexdigest()
            != execution_identity["source_seal_sha256"]
        ):
            _fail()
        capture = LockedBoardCapture(
            result,
            receipt,
            counters,
            batches,
            execution_identity,
            source_seal_manifest,
        )
        succeeded = True
        return capture
    except ActualI120BinderError:
        raise
    except BaseException:
        _fail()
    finally:
        if bundle is not None:
            bundle.abort_wipe()
        if batches and not succeeded:
            for payload in batches:
                payload[:] = bytes(len(payload))


def prepare_reference_anchor(prepared: Any) -> PreparedReferenceCapture:
    """Run and retain the authentic reference before any board lock acquire."""

    payloads: tuple[bytearray, ...] = ()
    bundle: ResidentDiagnosticBatchBundle | None = None
    succeeded = False
    try:
        runner = reference.BoardFreeQ8ReferenceRunner()
        result, bundle = (
            prepared.bound_model
            .generate_from_experimental_canonical_prefix_with_full_reference_numeric_capture(  # noqa: E501
                runner,
                prepared.prefix_result.state,
                max_new_tokens=16,
                eos_token_id=None,
            )
        )
        payloads = bundle.take()
        digest = hashlib.sha256()
        for payload in payloads:
            digest.update(payload)
        if digest.hexdigest() != i120.REFERENCE_JOINED_BATCHES_SHA256:
            _fail()
        capture = PreparedReferenceCapture(result, payloads)
        succeeded = True
        return capture
    except ActualI120BinderError:
        raise
    except BaseException:
        _fail()
    finally:
        if bundle is not None:
            bundle.abort_wipe()
        if payloads and not succeeded:
            for payload in payloads:
                payload[:] = bytes(len(payload))


def compare_after_lock_release(
    prepared: Any,
    capture: Any,
    reference_capture: Any,
    *,
    session_close_stats: Any,
) -> tuple[i120.FormalBoardEvidence, bytearray]:
    """Build authentic host reference and compare only after lock/session close."""

    reference_payloads: tuple[bytearray, ...] = ()
    board_payloads: tuple[bytearray, ...] = ()
    board_for_compare: list[OwnedResidentDiagnosticBatch] = []
    reference_for_compare: list[OwnedResidentDiagnosticBatch] = []
    archive = bytearray()
    try:
        if (
            type(capture) is not LockedBoardCapture
            or capture.released
            or type(reference_capture) is not PreparedReferenceCapture
            or reference_capture.released
            or type(session_close_stats) is not dict
        ):
            _fail()
        receipt = capture.measured_receipt.with_session_close_stats(
            session_close_stats
        )
        reference_result = reference_capture.generation_result
        reference_payloads = reference_capture.take()
        board_payloads = capture.take()
        for step in range(15):
            reference_for_compare.append(
                OwnedResidentDiagnosticBatch(step, reference_payloads[step])
            )
            board_for_compare.append(
                OwnedResidentDiagnosticBatch(step, board_payloads[step])
            )
        reference_payloads = ()
        comparison = i119.compare_full15_numeric_batches(
            reference_result,
            ResidentDiagnosticBatchBundle(reference_for_compare),
            capture.generation_result,
            ResidentDiagnosticBatchBundle(board_for_compare),
        )
        reference_for_compare = []
        board_for_compare = []
        evidence = i120.build_formal_evidence_from_measured_receipt(
            comparison,
            receipt,
            capture.diagnostic_counters,
            capture.execution_identity,
        )
        archive.extend(json.dumps(
            {
                "schema": i120.SCHEMA,
                "purpose": i120.PURPOSE,
                "reference_joined_batches_sha256": (
                    i120.REFERENCE_JOINED_BATCHES_SHA256
                ),
                "comparison": asdict(comparison),
                "measured_receipt": asdict(receipt),
                "session_close_stats": session_close_stats,
                "execution_identity": capture.execution_identity,
                "source_seal_manifest": capture.source_seal_manifest,
            },
            separators=(",", ":"),
        ).encode("ascii") + b"\n")
        return evidence, archive
    except ActualI120BinderError:
        raise
    except BaseException:
        _fail()
    finally:
        for payload in reference_payloads:
            payload[:] = bytes(len(payload))
        for payload in board_payloads:
            payload[:] = bytes(len(payload))
        for batch in (*reference_for_compare, *board_for_compare):
            batch.abort_wipe()
        if type(capture) is LockedBoardCapture and not capture.released:
            capture.abort_wipe()
        if (
            type(reference_capture) is PreparedReferenceCapture
            and not reference_capture.released
        ):
            reference_capture.abort_wipe()
        if not archive:
            archive[:] = bytes(len(archive))


def build_actual_formal_run(
    *,
    prepared: Any,
    verify_prepared: Callable[[Any], None],
    acquire_lock: Callable[[], Any],
    open_fresh_stack: Callable[
        [],
        tuple[
            Any,
            Callable[[], dict[str, object]],
            dict[str, object],
        ],
    ],
    release_lock: Callable[[Any], i120.BoardLockBinding],
    publish: Callable[
        [bytearray, i120.FormalI120Receipt],
        i120.PublishedFormalArtifacts,
    ],
    cleanup: Callable[[], None],
    source_seal_manifest: dict[str, object],
    phase_changed: Callable[[str], None] | None = None,
    publish_consumed_failure: Callable[
        [str, i120.BoardLockBinding | None, bool], None
    ] | None = None,
) -> Callable[[], i120.PublishedFormalArtifacts]:
    """Bind fresh stack, locked capture, close, release, compare, and publish."""

    reference_capture: PreparedReferenceCapture | None = None
    active_phase = "ACQUIRE"

    def mark_phase(value: str) -> None:
        nonlocal active_phase
        active_phase = value
        if phase_changed is not None:
            phase_changed(value)

    def acquire_after_reference() -> Any:
        nonlocal reference_capture
        verify_prepared(prepared)
        reference_capture = prepare_reference_anchor(prepared)
        verify_prepared(prepared)
        return acquire_lock()

    def run_board() -> tuple[LockedBoardCapture, dict[str, object]]:
        measured_runner: Any = None
        close_stack: Callable[[], dict[str, object]] | None = None
        capture: LockedBoardCapture | None = None
        try:
            mark_phase("SESSION")
            measured_runner, close_stack, execution_identity = open_fresh_stack()
            mark_phase("SAMPLE")
            capture = capture_locked_board_request(
                prepared,
                measured_runner,
                execution_identity,
                source_seal_manifest,
            )
            mark_phase("CLOSE")
            close_stats = close_stack()
            close_stack = None
            return capture, close_stats
        except BaseException:
            if capture is not None:
                capture.abort_wipe()
            raise
        finally:
            if close_stack is not None:
                try:
                    close_stack()
                except BaseException:
                    pass

    def compare_released(
        value: Any,
    ) -> tuple[i120.FormalBoardEvidence, bytearray]:
        if (
            type(value) is not tuple
            or len(value) != 2
            or type(value[0]) is not LockedBoardCapture
            or type(value[1]) is not dict
        ):
            _fail()
        result = compare_after_lock_release(
            prepared,
            value[0],
            reference_capture,
            session_close_stats=value[1],
        )
        verify_prepared(prepared)
        return result

    def cleanup_all() -> None:
        if reference_capture is not None and not reference_capture.released:
            reference_capture.abort_wipe()
        cleanup()

    return i120.build_injected_formal_board_run(
        acquire_lock=acquire_after_reference,
        run_board=run_board,
        release_lock=release_lock,
        compare_after_release=compare_released,
        publish=publish,
        cleanup=cleanup_all,
        phase_changed=mark_phase,
        publish_consumed_failure=(
            None
            if publish_consumed_failure is None
            else lambda phase, lock, exact: publish_consumed_failure(
                active_phase, lock, exact
            )
        ),
    )
