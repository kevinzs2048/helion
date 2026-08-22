"""I121 truthful READY-baseline execution identity and close binder."""

from __future__ import annotations

from dataclasses import asdict
from dataclasses import dataclass
import hashlib
import json
from typing import Any, Final, NoReturn

from test import qualcomm_e2e_m11_i121_r1j_ready_fd_baseline_recovery as i121


REFUSAL: Final = "i121 r1j actual binder refused"
IDENTITY_FIELDS: Final = (
    "source_seal_sha256",
    "resident_so_sha256",
    "resident_build_id",
    "runner_bin_sha256",
    "ready_abi_version",
    "ready_protocol_version",
    "ready_resident_tensor_abi",
    "ready_fd_baseline",
    "ready_canary_bytes",
    "runtime_identity_sha256",
    "session_stage_telemetry_sha256",
)


class I121ActualBinderError(RuntimeError):
    """The I121 execution identity or close binding failed closed."""


@dataclass(frozen=True, slots=True)
class I121CloseOutcome:
    binding: i121.ReadyFdBaselineBinding
    normalized_measured_close_stats: dict[str, object]


def _fail() -> NoReturn:
    raise I121ActualBinderError(REFUSAL) from None


def _sha(value: object) -> bool:
    return (
        type(value) is str
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def telemetry_sha256(value: object) -> str:
    if i121.validate_session_stage_telemetry(value) is not True:
        _fail()
    raw = json.dumps(
        asdict(value),
        ensure_ascii=True,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("ascii") + b"\n"
    return hashlib.sha256(raw).hexdigest()


def build_i121_execution_identity(
    *,
    source_seal_sha256: object,
    resident_so_sha256: object,
    resident_build_id: object,
    runner_bin_sha256: object,
    ready: object,
    runtime_identity_sha256: object,
    session_stage_telemetry: object,
) -> dict[str, object]:
    try:
        if (
            type(ready) is not dict
            or any(
                not _sha(value)
                for value in (
                    source_seal_sha256,
                    resident_so_sha256,
                    runner_bin_sha256,
                    runtime_identity_sha256,
                )
            )
            or type(resident_build_id) is not str
            or not resident_build_id
            or type(ready.get("fd_count")) is not int
            or ready["fd_count"] < 0
            or (
                ready.get("abi_version"),
                ready.get("protocol_version"),
                ready.get("resident_tensor_abi"),
                ready.get("canary_bytes"),
            )
            != (2, 5, 2, 64)
        ):
            _fail()
        identity = {
            "source_seal_sha256": source_seal_sha256,
            "resident_so_sha256": resident_so_sha256,
            "resident_build_id": resident_build_id,
            "runner_bin_sha256": runner_bin_sha256,
            "ready_abi_version": ready["abi_version"],
            "ready_protocol_version": ready["protocol_version"],
            "ready_resident_tensor_abi": ready["resident_tensor_abi"],
            "ready_fd_baseline": ready["fd_count"],
            "ready_canary_bytes": ready["canary_bytes"],
            "runtime_identity_sha256": runtime_identity_sha256,
            "session_stage_telemetry_sha256": telemetry_sha256(
                session_stage_telemetry
            ),
        }
        if tuple(identity) != IDENTITY_FIELDS:
            _fail()
        return identity
    except I121ActualBinderError:
        raise
    except BaseException:
        _fail()


def execution_identity_sha256(value: object) -> str:
    try:
        if (
            type(value) is not dict
            or tuple(value) != IDENTITY_FIELDS
            or any(
                not _sha(value[name])
                for name in (
                    "source_seal_sha256",
                    "resident_so_sha256",
                    "runner_bin_sha256",
                    "runtime_identity_sha256",
                    "session_stage_telemetry_sha256",
                )
            )
            or type(value["resident_build_id"]) is not str
            or not value["resident_build_id"]
            or type(value["ready_fd_baseline"]) is not int
            or value["ready_fd_baseline"] < 0
            or (
                value["ready_abi_version"],
                value["ready_protocol_version"],
                value["ready_resident_tensor_abi"],
                value["ready_canary_bytes"],
            )
            != (2, 5, 2, 64)
        ):
            _fail()
        raw = json.dumps(
            value,
            ensure_ascii=True,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("ascii") + b"\n"
        return hashlib.sha256(
            b"helion.qualcomm.e2e.m11.i121.execution.v1\x00" + raw
        ).hexdigest()
    except I121ActualBinderError:
        raise
    except BaseException:
        _fail()


def close_and_bind_session(session: object, ready: object) -> I121CloseOutcome:
    """Close once, prove baseline equality, then expose only leak delta zero."""

    try:
        if (
            type(ready) is not dict
            or type(ready.get("session_id")) is not str
            or not ready["session_id"]
            or session.session_id != ready["session_id"]
        ):
            _fail()
        request_id_before = session._request_id
        if type(request_id_before) is not int or request_id_before < 0:
            _fail()
        raw = session.close()
        expected_request_id = session._request_id
        if (
            type(expected_request_id) is not int
            or expected_request_id != request_id_before + 1
            or type(raw) is not dict
            or type(raw.get("domain_open")) is not int
            or raw["domain_open"] != 1
            or type(raw.get("domain_close")) is not int
            or raw["domain_close"] != 1
            or type(raw.get("invoke_ok")) is not int
            or raw["invoke_ok"] != 4_143
            or type(raw.get("invoke_fail")) is not int
            or raw["invoke_fail"] != 0
        ):
            _fail()
        binding = i121.bind_ready_close_fd_baseline(
            ready,
            raw,
            expected_session_id=ready["session_id"],
            expected_request_id=expected_request_id,
        )
        normalized = i121.normalized_measured_close_stats(binding)
        return I121CloseOutcome(binding, normalized)
    except I121ActualBinderError:
        raise
    except BaseException:
        _fail()
