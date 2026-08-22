"""I124-owned physical session adapter with a truthful 160 MiB READY cap."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Final, NoReturn

from test import qualcomm_e2e_m11_i121_r1j_ready_fd_baseline_recovery as recovery
from test import qualcomm_e2e_m11_i123_r1l_actual_session_adapter as i123_session


REFUSAL: Final = "i124 r1m actual session adapter refused"
READY_MAX_RESIDENT_BUFFER_BYTES: Final = 167_772_160


class I124ActualSessionAdapterError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class OpenedI124Stack:
    session: Any
    context: Any
    measured_runner: Any
    ready: dict[str, object]
    ready_fd_baseline: int
    telemetry: recovery.RedactedSessionStageTelemetry


def _fail() -> NoReturn:
    raise I124ActualSessionAdapterError(REFUSAL) from None


def _validate_ready(
    ready: object, *, build_id: str, session_id: str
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
            or ready["max_resident_buffer_bytes"]
            != READY_MAX_RESIDENT_BUFFER_BYTES
            or type(ready["fd_count"]) is not int
            or ready["fd_count"] < 0
        ):
            _fail()
        return ready["fd_count"]
    except I124ActualSessionAdapterError:
        raise
    except BaseException:
        _fail()


def open_i124_public_stack(**kwargs: Any) -> OpenedI124Stack:
    """Use the reviewed opener, then rebind every fact to I124-owned types."""

    try:
        opened = i123_session.open_i123_public_stack(**kwargs)
        baseline = _validate_ready(
            opened.ready,
            build_id=kwargs["build_id"],
            session_id=opened.session.session_id,
        )
        if baseline != opened.ready_fd_baseline:
            _fail()
        return OpenedI124Stack(
            session=opened.session,
            context=opened.context,
            measured_runner=opened.measured_runner,
            ready=opened.ready,
            ready_fd_baseline=baseline,
            telemetry=opened.telemetry,
        )
    except I124ActualSessionAdapterError:
        raise
    except BaseException:
        _fail()
