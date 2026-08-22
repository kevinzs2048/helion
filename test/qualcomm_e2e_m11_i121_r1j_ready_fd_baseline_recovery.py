"""I121 READY file-descriptor baseline and redacted session-stage contract."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from time import monotonic_ns
from typing import Callable, Final, NoReturn


SCHEMA: Final = "qualcomm-e2e-m11-i121-r1j-ready-fd-baseline-v1"
PURPOSE: Final = "M11-R1J-FULL15-NUMERIC-READY-FD-BASELINE-RECOVERY"
REFUSAL: Final = "i121 r1j ready fd baseline recovery refused"
STAGES: Final = (
    "LEASE_VALIDATE",
    "SESSION_CONSTRUCT",
    "SPAWN_READY",
    "MKDIR_SESSION",
    "PUSH_SKEL",
    "PUSH_RUNNER",
    "CHMOD",
    "READY_VALIDATE",
    "CONTEXT",
    "DELEGATE",
    "MEASURED",
)
EVENTS: Final = ("ENTERED", "PASSED", "FAILED")


class I121ReadyFdBaselineError(RuntimeError):
    """The I121 READY baseline or telemetry contract failed closed."""


@dataclass(frozen=True, slots=True)
class ReadyFdBaselineBinding:
    ready_fd_baseline: int
    close_fd_count: int
    verified_fd_leak_delta: int
    rpcmem_alloc: int
    rpcmem_free: int


@dataclass(frozen=True, slots=True)
class RedactedSessionStageEvent:
    sequence: int
    stage: str
    event: str
    elapsed_us: int
    error_fingerprint_sha256: str | None


@dataclass(frozen=True, slots=True)
class RedactedSessionStageTelemetry:
    schema: str
    purpose: str
    events: tuple[RedactedSessionStageEvent, ...]
    terminal: bool
    success: bool


def _fail() -> NoReturn:
    raise I121ReadyFdBaselineError(REFUSAL) from None


def _exact_nonnegative_int(value: object) -> bool:
    return type(value) is int and value >= 0


def bind_ready_close_fd_baseline(
    ready: object,
    close_stats: object,
    *,
    expected_session_id: object,
    expected_request_id: object,
) -> ReadyFdBaselineBinding:
    """Prove no FD leak relative to READY, without claiming baseline zero."""

    try:
        if (
            type(ready) is not dict
            or type(close_stats) is not dict
            or not _exact_nonnegative_int(ready.get("fd_count"))
            or type(expected_session_id) is not str
            or not expected_session_id
            or type(expected_request_id) is not int
            or expected_request_id <= 0
            or close_stats.get("op") != "close"
            or close_stats.get("status") != "closed"
            or close_stats.get("session_id") != expected_session_id
            or close_stats.get("request_id") != expected_request_id
            or any(
                not _exact_nonnegative_int(close_stats.get(name))
                for name in ("rpcmem_alloc", "rpcmem_free", "fd_count")
            )
            or close_stats["rpcmem_alloc"] != close_stats["rpcmem_free"]
            or close_stats["fd_count"] != ready["fd_count"]
        ):
            _fail()
        binding = ReadyFdBaselineBinding(
            ready_fd_baseline=ready["fd_count"],
            close_fd_count=close_stats["fd_count"],
            verified_fd_leak_delta=(
                close_stats["fd_count"] - ready["fd_count"]
            ),
            rpcmem_alloc=close_stats["rpcmem_alloc"],
            rpcmem_free=close_stats["rpcmem_free"],
        )
        if binding.verified_fd_leak_delta != 0:
            _fail()
        return binding
    except I121ReadyFdBaselineError:
        raise
    except BaseException:
        _fail()


def normalized_measured_close_stats(
    binding: object,
) -> dict[str, object]:
    """Expose only a verified leak delta to the legacy measured receipt."""

    if (
        type(binding) is not ReadyFdBaselineBinding
        or binding.verified_fd_leak_delta != 0
        or binding.rpcmem_alloc != binding.rpcmem_free
    ):
        _fail()
    return {
        "rpcmem_alloc": binding.rpcmem_alloc,
        "rpcmem_free": binding.rpcmem_free,
        "fd_count": binding.verified_fd_leak_delta,
    }


def error_fingerprint_sha256(stage: object, error: object) -> str:
    """Hash only the normalized stage and exception class identity."""

    try:
        if stage not in STAGES or not isinstance(error, BaseException):
            _fail()
        error_type = type(error)
        identity = (
            stage
            + "\x00"
            + error_type.__module__
            + "."
            + error_type.__qualname__
        )
        if not identity.isascii():
            _fail()
        return hashlib.sha256(identity.encode("ascii")).hexdigest()
    except I121ReadyFdBaselineError:
        raise
    except BaseException:
        _fail()


class SessionStageRecorder:
    """One-shot recorder containing no command, stderr, path, or raw payload."""

    def __init__(self, clock_ns: Callable[[], int] = monotonic_ns) -> None:
        self._clock_ns = clock_ns
        self._started_ns = clock_ns()
        self._events: list[RedactedSessionStageEvent] = []
        self._terminal = False

    def _append(
        self,
        stage: str,
        event: str,
        fingerprint: str | None,
    ) -> None:
        if self._terminal or stage not in STAGES or event not in EVENTS:
            _fail()
        elapsed_ns = self._clock_ns() - self._started_ns
        if type(elapsed_ns) is not int or elapsed_ns < 0:
            _fail()
        self._events.append(RedactedSessionStageEvent(
            sequence=len(self._events),
            stage=stage,
            event=event,
            elapsed_us=elapsed_ns // 1_000,
            error_fingerprint_sha256=fingerprint,
        ))
        if event == "FAILED":
            self._terminal = True

    def run(self, stage: str, callback: Callable[[], object]) -> object:
        self._append(stage, "ENTERED", None)
        try:
            result = callback()
        except BaseException as error:
            self._append(
                stage,
                "FAILED",
                error_fingerprint_sha256(stage, error),
            )
            raise
        self._append(stage, "PASSED", None)
        return result

    def run_nested(self, stage: str, callback: Callable[[], object]) -> object:
        """Preserve the deepest failing transport step inside an outer stage."""

        self._append(stage, "ENTERED", None)
        try:
            result = callback()
        except BaseException as error:
            if not self._terminal:
                self._append(
                    stage,
                    "FAILED",
                    error_fingerprint_sha256(stage, error),
                )
            raise
        self._append(stage, "PASSED", None)
        return result

    def finish(self) -> RedactedSessionStageTelemetry:
        if self._terminal or not self._events:
            _fail()
        self._terminal = True
        telemetry = RedactedSessionStageTelemetry(
            schema=SCHEMA,
            purpose=PURPOSE,
            events=tuple(self._events),
            terminal=True,
            success=True,
        )
        if validate_session_stage_telemetry(telemetry) is not True:
            _fail()
        return telemetry

    def failed(self) -> RedactedSessionStageTelemetry:
        telemetry = RedactedSessionStageTelemetry(
            schema=SCHEMA,
            purpose=PURPOSE,
            events=tuple(self._events),
            terminal=self._terminal,
            success=False,
        )
        if validate_session_stage_telemetry(telemetry) is not True:
            _fail()
        return telemetry


def validate_session_stage_telemetry(value: object) -> bool:
    try:
        if (
            type(value) is not RedactedSessionStageTelemetry
            or value.schema != SCHEMA
            or value.purpose != PURPOSE
            or value.terminal is not True
            or type(value.success) is not bool
            or not value.events
        ):
            return False
        failed = 0
        prior_elapsed = -1
        stack: list[str] = []
        entered_stages: list[str] = []
        for index, event in enumerate(value.events):
            if (
                type(event) is not RedactedSessionStageEvent
                or event.sequence != index
                or event.stage not in STAGES
                or event.event not in EVENTS
                or type(event.elapsed_us) is not int
                or event.elapsed_us < prior_elapsed
                or (
                    event.event == "FAILED"
                    and (
                        type(event.error_fingerprint_sha256) is not str
                        or len(event.error_fingerprint_sha256) != 64
                        or any(
                            character not in "0123456789abcdef"
                            for character in event.error_fingerprint_sha256
                        )
                    )
                )
                or (
                    event.event != "FAILED"
                    and event.error_fingerprint_sha256 is not None
                )
            ):
                return False
            if event.event == "ENTERED":
                if (
                    len(entered_stages) >= len(STAGES)
                    or event.stage != STAGES[len(entered_stages)]
                ):
                    return False
                entered_stages.append(event.stage)
                stack.append(event.stage)
            elif not stack or stack[-1] != event.stage:
                return False
            else:
                stack.pop()
            failed += event.event == "FAILED"
            prior_elapsed = event.elapsed_us
        return (
            (
                value.success
                and failed == 0
                and not stack
                and tuple(entered_stages) == STAGES
                and value.events[-1].event == "PASSED"
            )
            or (
                not value.success
                and failed == 1
                and value.events[-1].event == "FAILED"
            )
        )
    except BaseException:
        return False
