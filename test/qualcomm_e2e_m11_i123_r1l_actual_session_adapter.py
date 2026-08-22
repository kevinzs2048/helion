"""Actual-shaped I123 session opener with truthful READY FD baselines."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Final, NoReturn

from test import qualcomm_e2e_m11_i121_r1j_ready_fd_baseline_recovery as recovery


REFUSAL: Final = "i123 r1l actual session adapter refused"
SH_STAGE: Final = {
    "mkdir-session": "MKDIR_SESSION",
    "push-skel": "PUSH_SKEL",
    "push-runner": "PUSH_RUNNER",
    "chmod": "CHMOD",
}


class I123ActualSessionAdapterError(RuntimeError):
    """The instrumented physical session open contract failed closed."""


@dataclass(frozen=True, slots=True)
class OpenedI123Stack:
    session: Any
    context: Any
    measured_runner: Any
    ready: dict[str, object]
    ready_fd_baseline: int
    telemetry: recovery.RedactedSessionStageTelemetry


def _fail() -> NoReturn:
    raise I123ActualSessionAdapterError(REFUSAL) from None


def _validate_ready(
    ready: object,
    *,
    build_id: str,
    session_id: str,
) -> int:
    try:
        expected = (
            "event", "abi_version", "protocol_version", "build_id",
            "session_id", "pid", "canary_bytes", "resident_tensor_abi",
            "max_resident_buffer_bytes", "fd_count",
        )
        if (
            type(ready) is not dict
            or tuple(ready) != expected
            or ready["event"] != "ready"
            or ready["abi_version"] != 2
            or ready["protocol_version"] != 5
            or ready["build_id"] != build_id
            or ready["session_id"] != session_id
            or type(ready["pid"]) is not int
            or ready["pid"] <= 0
            or ready["canary_bytes"] != 64
            or ready["resident_tensor_abi"] != 2
            or type(ready["fd_count"]) is not int
            or ready["fd_count"] < 0
            or ready["max_resident_buffer_bytes"] != 167_772_160
        ):
            _fail()
        return ready["fd_count"]
    except I123ActualSessionAdapterError:
        raise
    except BaseException:
        _fail()


def open_i123_public_stack(
    *,
    validate_lease: Callable[[], object],
    recorder: recovery.SessionStageRecorder,
    hexagon_runner_module: Any,
    session_type: type,
    context_type: type,
    delegate_type: type,
    measured_runner_type: type,
    cfg: Any,
    skel_so: Path,
    runner_bin: Path,
    build_id: str,
    device_runner_workdir: Path,
    ownership: dict[str, object],
) -> OpenedI123Stack:
    """Open one physical stack and retain the observed READY FD baseline."""

    original_sh: Any = None
    try:
        recorder.run("LEASE_VALIDATE", validate_lease)

        def construct_session() -> object:
            candidate = session_type(cfg, skel_so, runner_bin, build_id)
            if type(candidate) is not session_type:
                _fail()
            return candidate

        session = recorder.run("SESSION_CONSTRUCT", construct_session)
        ownership["session"] = session
        original_sh = hexagon_runner_module._sh

        def instrumented_sh(command: list[str], step: str) -> str:
            stage = SH_STAGE.get(step)
            if stage is None:
                _fail()
            return recorder.run(stage, lambda: original_sh(command, step))

        hexagon_runner_module._sh = instrumented_sh
        try:
            ready = recorder.run_nested("SPAWN_READY", session.open)
        finally:
            hexagon_runner_module._sh = original_sh
            original_sh = None
        baseline = recorder.run(
            "READY_VALIDATE",
            lambda: _validate_ready(
                ready,
                build_id=build_id,
                session_id=session.session_id,
            ),
        )
        def construct_context() -> object:
            candidate = context_type(session)
            if type(candidate) is not context_type:
                _fail()
            return candidate

        context = recorder.run("CONTEXT", construct_context)
        ownership["context"] = context

        def construct_delegate() -> object:
            candidate = delegate_type(
                cfg,
                workdir=device_runner_workdir,
                resident_context=context,
            )
            if type(candidate) is not delegate_type:
                _fail()
            return candidate

        delegate = recorder.run("DELEGATE", construct_delegate)

        def construct_measured() -> object:
            candidate = measured_runner_type(delegate, context)
            if type(candidate) is not measured_runner_type:
                _fail()
            return candidate

        measured_runner = recorder.run("MEASURED", construct_measured)
        telemetry = recorder.finish()
        return OpenedI123Stack(
            session=session,
            context=context,
            measured_runner=measured_runner,
            ready=ready,
            ready_fd_baseline=baseline,
            telemetry=telemetry,
        )
    except I123ActualSessionAdapterError:
        raise
    except BaseException:
        _fail()
    finally:
        if original_sh is not None:
            hexagon_runner_module._sh = original_sh
