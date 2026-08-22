"""Pure and current-evidence tests for the I162 case validator."""

from __future__ import annotations

from pathlib import Path
import subprocess

import pytest

from test import qualcomm_e2e_m11_i150_installed_utf8_matrix_contract as matrix
from test import (
    qualcomm_e2e_m11_i159_fresh_exact46_connected_physical_board_once as physical,
)
from test import qualcomm_e2e_m11_i162_physical_case_validator as validator


SNAPSHOT = Path(
    "/home/kevin/.cache/huggingface/hub/"
    "models--openai-community--gpt2/snapshots/"
    "607a30d783dfa663caf39e06633721c8d4cfcd7e"
)
OUTPUT = physical.DEFAULT_OUTPUT


def _completed(
    case: matrix.InstalledUtf8Case,
    stderr: bytes = b"compiler info\nwarning: cache reused\n",
) -> tuple[tuple[str, ...], subprocess.CompletedProcess[bytes]]:
    command = physical.console_argv(SNAPSHOT, case)
    return command, subprocess.CompletedProcess(
        command,
        0,
        case.expected_stdout,
        stderr,
    )


def test_nonempty_nonfatal_stderr_roundtrip() -> None:
    case = matrix.CASES[0]
    command, completed = _completed(case)
    value = validator.build_case_evidence(
        case,
        command,
        completed,
        ("owned-a", "owned-b"),
        ("owned-a", "owned-b"),
        (),
        (),
        0,
    )
    assert value["stderr_nonempty"] is True
    assert validator.validate_case_evidence(value, case, command, 0)


@pytest.mark.parametrize(
    "stderr",
    (
        b"Traceback (most recent call last):\n",
        b"qualcomm-gpt2: failed\n",
        b"RuntimeError: device failed\n",
    ),
)
def test_fatal_stderr_is_rejected(stderr: bytes) -> None:
    case = matrix.CASES[0]
    command, completed = _completed(case, stderr)
    with pytest.raises(validator.I162CaseValidationError, match="fatal stderr"):
        validator.build_case_evidence(
            case, command, completed, (), (), (), (), 0
        )


@pytest.mark.parametrize(
    "change",
    ("returncode", "stdout", "roots", "cli", "runner"),
)
def test_runtime_failure_or_cleanup_drift_is_rejected(change: str) -> None:
    case = matrix.CASES[0]
    command, completed = _completed(case)
    before = ()
    after = () if change != "roots" else ("leak",)
    cli = () if change != "cli" else ((1, "a"),)
    runner = () if change != "runner" else ((2, "b"),)
    if change == "returncode":
        completed = subprocess.CompletedProcess(command, 1, case.expected_stdout, b"")
    if change == "stdout":
        completed = subprocess.CompletedProcess(command, 0, b"wrong", b"")
    with pytest.raises(validator.I162CaseValidationError):
        validator.build_case_evidence(
            case, command, completed, before, after, cli, runner, 0
        )


@pytest.mark.parametrize(
    "field",
    ("stderr_hex", "stdout_hex", "stderr", "stdout", "exit_code"),
)
def test_receipt_tamper_is_rejected(field: str) -> None:
    case = matrix.CASES[0]
    command, completed = _completed(case)
    value = validator.build_case_evidence(
        case, command, completed, (), (), (), (), 0
    )
    if field.endswith("_hex"):
        bad = {**value, field: "00"}
    elif field in {"stderr", "stdout"}:
        bad = {**value, field: {**value[field], "sha256": "0" * 64}}
    else:
        bad = {**value, field: True}
    assert not validator.validate_case_evidence(bad, case, command, 0)


def test_stderr_size_cap_is_enforced() -> None:
    raw = b"x" * (validator.MAX_STDERR_BYTES + 1)
    with pytest.raises(validator.I162CaseValidationError, match="stderr bytes"):
        validator.validate_stderr(raw)


@pytest.mark.parametrize("index", range(3))
def test_i159_physical_logs_validate_with_corrected_contract(index: int) -> None:
    case = matrix.CASES[index]
    command = physical.console_argv(SNAPSHOT, case)
    stdout = (OUTPUT / f"{index}-{case.name}.stdout").read_bytes()
    stderr = (OUTPUT / f"{index}-{case.name}.stderr").read_bytes()
    completed = subprocess.CompletedProcess(command, 0, stdout, stderr)
    value = validator.build_case_evidence(
        case, command, completed, (), (), (), (), index
    )
    assert validator.validate_case_evidence(value, case, command, index)
