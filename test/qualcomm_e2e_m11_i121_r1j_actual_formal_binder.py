"""Actual I121 full15 capture, truthful close, and formal orchestration."""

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
from test import qualcomm_e2e_m11_i120_r1i_actual_formal_binder as i120_actual
from test import qualcomm_e2e_m11_i121_r1j_actual_binder as close_binder
from test import qualcomm_e2e_m11_i121_r1j_formal_full15_numeric_board_driver as formal
from test import qualcomm_e2e_m11_i121_r1j_ready_fd_baseline_recovery as recovery


REFUSAL: Final = "i121 r1j actual formal binder refused"


class ActualI121BinderError(RuntimeError):
    """The actual I121 capture/reference ownership contract failed."""


@dataclass(slots=True)
class LockedBoardCapture:
    generation_result: Any
    measured_receipt: Any
    diagnostic_counters: Any
    batches: tuple[bytearray, ...]
    execution_identity: dict[str, object]
    source_seal_manifest: dict[str, object]
    session_stage_telemetry: recovery.RedactedSessionStageTelemetry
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


@dataclass(frozen=True, slots=True)
class OpenedI121Stack:
    measured_runner: Any
    session: Any
    ready: dict[str, object]
    execution_identity: dict[str, object]
    session_stage_telemetry: recovery.RedactedSessionStageTelemetry


def _fail() -> NoReturn:
    raise ActualI121BinderError(REFUSAL) from None


def capture_locked_board_request(
    prepared: object,
    measured_runner: object,
    execution_identity: object,
    source_seal_manifest: object,
    session_stage_telemetry: object,
) -> LockedBoardCapture:
    """Run only the full15 board request while the I121 lock is held."""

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
        seal_raw = json.dumps(
            source_seal_manifest, separators=(",", ":")
        ).encode("ascii") + b"\n"
        if (
            len(batches) != 15
            or any(
                type(payload) is not bytearray or len(payload) != 110_592
                for payload in batches
            )
            or type(execution_identity) is not dict
            or close_binder.execution_identity_sha256(execution_identity)
            == ""
            or recovery.validate_session_stage_telemetry(
                session_stage_telemetry
            )
            is not True
            or close_binder.telemetry_sha256(session_stage_telemetry)
            != execution_identity["session_stage_telemetry_sha256"]
            or type(source_seal_manifest) is not dict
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
            session_stage_telemetry,
        )
        succeeded = True
        return capture
    except ActualI121BinderError:
        raise
    except BaseException:
        _fail()
    finally:
        if bundle is not None:
            bundle.abort_wipe()
        if batches and not succeeded:
            for payload in batches:
                payload[:] = bytes(len(payload))


def compare_after_lock_release(
    capture: object,
    reference_capture: object,
    close_outcome: object,
) -> tuple[formal.FormalBoardEvidence, bytearray]:
    """Compare after close/release and archive only sanitized evidence."""

    reference_payloads: tuple[bytearray, ...] = ()
    board_payloads: tuple[bytearray, ...] = ()
    board_for_compare: list[OwnedResidentDiagnosticBatch] = []
    reference_for_compare: list[OwnedResidentDiagnosticBatch] = []
    archive = bytearray()
    succeeded = False
    try:
        if (
            type(capture) is not LockedBoardCapture
            or capture.released
            or type(reference_capture) is not i120_actual.PreparedReferenceCapture
            or reference_capture.released
            or type(close_outcome) is not close_binder.I121CloseOutcome
        ):
            _fail()
        receipt = capture.measured_receipt.with_session_close_stats(
            close_outcome.normalized_measured_close_stats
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
        board_payloads = ()
        comparison = i119.compare_full15_numeric_batches(
            reference_result,
            ResidentDiagnosticBatchBundle(reference_for_compare),
            capture.generation_result,
            ResidentDiagnosticBatchBundle(board_for_compare),
        )
        reference_for_compare = []
        board_for_compare = []
        evidence = formal.build_formal_evidence_from_measured_receipt(
            comparison,
            receipt,
            capture.diagnostic_counters,
            capture.execution_identity,
            close_outcome.binding,
        )
        archive.extend(
            json.dumps(
                {
                    "schema": formal.SCHEMA,
                    "purpose": formal.PURPOSE,
                    "reference_joined_batches_sha256": (
                        formal.REFERENCE_JOINED_BATCHES_SHA256
                    ),
                    "comparison": asdict(comparison),
                    "measured_receipt": asdict(receipt),
                    "ready_fd_binding": asdict(close_outcome.binding),
                    "normalized_session_close_stats": (
                        close_outcome.normalized_measured_close_stats
                    ),
                    "execution_identity": capture.execution_identity,
                    "session_stage_telemetry": asdict(
                        capture.session_stage_telemetry
                    ),
                    "source_seal_manifest": capture.source_seal_manifest,
                },
                ensure_ascii=True,
                allow_nan=False,
                separators=(",", ":"),
            ).encode("ascii")
            + b"\n"
        )
        succeeded = True
        return evidence, archive
    except ActualI121BinderError:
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
            type(reference_capture) is i120_actual.PreparedReferenceCapture
            and not reference_capture.released
        ):
            reference_capture.abort_wipe()
        if not succeeded:
            archive[:] = bytes(len(archive))


def build_actual_formal_run(
    *,
    prepared: object,
    verify_prepared: Callable[[object], None],
    acquire_lock: Callable[[], object],
    open_fresh_stack: Callable[[], OpenedI121Stack],
    release_lock: Callable[[object], formal.BoardLockBinding],
    publish: Callable[
        [bytearray, formal.FormalI121Receipt], formal.PublishedFormalArtifacts
    ],
    cleanup: Callable[[], None],
    source_seal_manifest: dict[str, object],
    phase_changed: Callable[[str], None] | None = None,
    publish_consumed_failure: Callable[
        [str, formal.BoardLockBinding | None, bool,
         recovery.RedactedSessionStageTelemetry | None], None
    ]
    | None = None,
    failure_telemetry: Callable[
        [], recovery.RedactedSessionStageTelemetry | None
    ]
    | None = None,
) -> Callable[[], formal.PublishedFormalArtifacts]:
    """Compose the one-shot reference, lock, session, close and publish run."""

    used = False

    def run() -> formal.PublishedFormalArtifacts:
        nonlocal used
        if used:
            _fail()
        used = True
        token: object | None = None
        lock: formal.BoardLockBinding | None = None
        reference_capture: i120_actual.PreparedReferenceCapture | None = None
        board_capture: LockedBoardCapture | None = None
        telemetry: recovery.RedactedSessionStageTelemetry | None = None
        archive = bytearray()
        succeeded = False
        consumed = False
        phase = "REFERENCE"

        def mark(value: str) -> None:
            nonlocal phase
            phase = value
            if phase_changed is not None:
                phase_changed(value)

        try:
            mark("REFERENCE")
            verify_prepared(prepared)
            reference_capture = i120_actual.prepare_reference_anchor(prepared)
            verify_prepared(prepared)
            mark("ACQUIRE")
            token = acquire_lock()
            consumed = True
            mark("SESSION")
            opened = open_fresh_stack()
            if type(opened) is not OpenedI121Stack:
                _fail()
            telemetry = opened.session_stage_telemetry
            mark("SAMPLE")
            board_capture = capture_locked_board_request(
                prepared,
                opened.measured_runner,
                opened.execution_identity,
                source_seal_manifest,
                telemetry,
            )
            mark("CLOSE")
            close_outcome = close_binder.close_and_bind_session(
                opened.session, opened.ready
            )
            mark("RELEASE")
            lock = release_lock(token)
            token = None
            mark("COMPARE")
            evidence, archive = compare_after_lock_release(
                board_capture, reference_capture, close_outcome
            )
            board_capture = None
            reference_capture = None
            verify_prepared(prepared)
            receipt = formal.build_formal_receipt(evidence, lock, archive)
            mark("PUBLISH")
            result = publish(archive, receipt)
            if (
                type(result) is not formal.PublishedFormalArtifacts
                or result.archive_sha256 != receipt.archive_sha256
                or result.receipt_sha256 != receipt.receipt_sha256
            ):
                _fail()
            succeeded = True
            return result
        except BaseException:
            pass
        finally:
            if token is not None:
                try:
                    lock = release_lock(token)
                    token = None
                except BaseException:
                    pass
            if board_capture is not None:
                board_capture.abort_wipe()
            if reference_capture is not None:
                reference_capture.abort_wipe()
            cleanup_exact = True
            if not succeeded:
                try:
                    cleanup()
                except BaseException:
                    cleanup_exact = False
                if telemetry is None and failure_telemetry is not None:
                    try:
                        telemetry = failure_telemetry()
                    except BaseException:
                        telemetry = None
                if consumed and publish_consumed_failure is not None:
                    try:
                        publish_consumed_failure(
                            phase, lock, cleanup_exact, telemetry
                        )
                    except BaseException:
                        pass
            archive[:] = bytes(len(archive))
        _fail()

    return run
