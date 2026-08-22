"""Reusable off-board validator for physical UTF-8 case evidence."""

from __future__ import annotations

import hashlib
import re
import subprocess
from typing import NoReturn

from test import qualcomm_e2e_m11_i150_installed_utf8_matrix_contract as matrix


CONTRACT_ID = "helion.qualcomm.e2e.m11.i162.physical-case-validator.v1"
MAX_STDERR_BYTES = 16 * 1024 * 1024
FILE_FIELDS = {"name", "sha256", "size"}
CASE_FIELDS = {
    "cli_processes",
    "command",
    "exit_code",
    "max_new_tokens",
    "name",
    "owned_roots_after",
    "owned_roots_before",
    "prompt",
    "runner_processes",
    "stderr",
    "stderr_error_detected",
    "stderr_hex",
    "stderr_nonempty",
    "stderr_traceback_detected",
    "stdout",
    "stdout_exact",
    "stdout_hex",
}
PYTHON_EXCEPTION_LINE = re.compile(
    rb"(?m)^(?:[A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception)):\s"
)


class I162CaseValidationError(RuntimeError):
    """A fail-closed I162 case-evidence refusal."""


def _fail(reason: str) -> NoReturn:
    raise I162CaseValidationError(
        f"i162 case validator refused: {reason}"
    ) from None


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _file_binding(name: str, raw: bytes) -> dict[str, object]:
    if type(name) is not str or not name or "/" in name or "\x00" in name:
        _fail("file name")
    return {"name": name, "sha256": _sha256(raw), "size": len(raw)}


def _valid_binding(value: object, name: str, raw: bytes) -> bool:
    return bool(
        type(value) is dict
        and set(value) == FILE_FIELDS
        and value["name"] == name
        and value["sha256"] == _sha256(raw)
        and type(value["size"]) is int
        and value["size"] == len(raw)
    )


def stderr_fatal_markers(raw: object) -> tuple[bool, bool, bool]:
    if type(raw) is not bytes or len(raw) > MAX_STDERR_BYTES:
        _fail("stderr bytes")
    return (
        b"Traceback (most recent call last)" in raw,
        b"qualcomm-gpt2:" in raw,
        PYTHON_EXCEPTION_LINE.search(raw) is not None,
    )


def validate_stderr(raw: object) -> bool:
    traceback, application_error, python_exception = stderr_fatal_markers(raw)
    if traceback or application_error or python_exception:
        _fail("fatal stderr")
    return True


def _validate_roots(value: object) -> tuple[str, ...]:
    if (
        type(value) is not tuple
        or tuple(sorted(value)) != value
        or len(set(value)) != len(value)
        or any(type(item) is not str or not item for item in value)
    ):
        _fail("owned roots")
    return value


def build_case_evidence(
    case: matrix.InstalledUtf8Case,
    expected_command: tuple[str, ...],
    completed: subprocess.CompletedProcess[bytes],
    roots_before: tuple[str, ...],
    roots_after: tuple[str, ...],
    cli_processes: tuple[tuple[int, str], ...],
    runner_processes: tuple[tuple[int, str], ...],
    index: int,
) -> dict[str, object]:
    if (
        type(case) is not matrix.InstalledUtf8Case
        or type(expected_command) is not tuple
        or not expected_command
        or any(type(item) is not str or not item for item in expected_command)
        or type(completed) is not subprocess.CompletedProcess
        or tuple(completed.args) != expected_command
        or type(completed.returncode) is not int
        or completed.returncode != 0
        or type(completed.stdout) is not bytes
        or completed.stdout != case.expected_stdout
        or type(completed.stderr) is not bytes
        or type(index) is not int
        or index < 0
    ):
        _fail("completed case")
    before = _validate_roots(roots_before)
    after = _validate_roots(roots_after)
    if before != after or cli_processes or runner_processes:
        _fail("case cleanup")
    validate_stderr(completed.stderr)
    stdout_name = f"{index}-{case.name}.stdout"
    stderr_name = f"{index}-{case.name}.stderr"
    return {
        "cli_processes": [],
        "command": list(expected_command),
        "exit_code": 0,
        "max_new_tokens": matrix.MAX_NEW_TOKENS,
        "name": case.name,
        "owned_roots_after": list(after),
        "owned_roots_before": list(before),
        "prompt": case.prompt,
        "runner_processes": [],
        "stderr": _file_binding(stderr_name, completed.stderr),
        "stderr_error_detected": False,
        "stderr_hex": completed.stderr.hex(),
        "stderr_nonempty": bool(completed.stderr),
        "stderr_traceback_detected": False,
        "stdout": _file_binding(stdout_name, completed.stdout),
        "stdout_exact": True,
        "stdout_hex": completed.stdout.hex(),
    }


def validate_case_evidence(
    value: object,
    case: matrix.InstalledUtf8Case,
    expected_command: tuple[str, ...],
    index: int,
) -> bool:
    try:
        assert type(value) is dict and set(value) == CASE_FIELDS
        assert type(index) is int and index >= 0
        assert type(case) is matrix.InstalledUtf8Case
        assert type(expected_command) is tuple and expected_command
        assert type(value["owned_roots_before"]) is list
        assert type(value["owned_roots_after"]) is list
        assert value["cli_processes"] == []
        assert value["runner_processes"] == []
        stdout = bytes.fromhex(value["stdout_hex"])
        stderr = bytes.fromhex(value["stderr_hex"])
        before = tuple(value["owned_roots_before"])
        after = tuple(value["owned_roots_after"])
        assert _validate_roots(before) == _validate_roots(after)
        assert validate_stderr(stderr)
        return bool(
            value["command"] == list(expected_command)
            and type(value["exit_code"]) is int
            and value["exit_code"] == 0
            and type(value["max_new_tokens"]) is int
            and value["max_new_tokens"] == matrix.MAX_NEW_TOKENS
            and value["name"] == case.name
            and value["prompt"] == case.prompt
            and value["stderr_error_detected"] is False
            and value["stderr_traceback_detected"] is False
            and value["stderr_nonempty"] is bool(stderr)
            and value["stdout_exact"] is True
            and stdout == case.expected_stdout
            and _valid_binding(
                value["stdout"], f"{index}-{case.name}.stdout", stdout
            )
            and _valid_binding(
                value["stderr"], f"{index}-{case.name}.stderr", stderr
            )
        )
    except BaseException:
        return False
