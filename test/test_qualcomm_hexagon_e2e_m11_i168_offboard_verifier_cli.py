"""Acceptance gates for the I168 read-only verifier CLI."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

import pytest

from scripts import verify_qualcomm_e2e_m1_3 as verifier


@pytest.fixture(scope="module")
def current_summary() -> verifier.VerificationSummary:
    return verifier.verify_current()


def test_current_summary_is_exact_and_release_blocked(
    current_summary: verifier.VerificationSummary,
) -> None:
    assert verifier.validate_summary(current_summary)
    assert current_summary.result == "VERIFIED"
    assert current_summary.physical_state == "PHYSICAL_PASS"
    assert current_summary.case_count == 3
    assert current_summary.board_contacted is False
    assert current_summary.physical_subprocess_executed is False
    assert current_summary.qualification_authorized is False
    assert current_summary.release_blocked is True
    raw = verifier.canonical_summary_bytes(current_summary)
    assert raw.endswith(b"\n") and not raw.endswith(b"\n\n")
    assert verifier.validate_summary_raw(raw, current_summary)
    assert json.loads(raw) == json.loads(
        verifier._canonical(verifier.asdict(current_summary))
    )


def test_summary_raw_framing_and_canonical_json_are_strict(
    current_summary: verifier.VerificationSummary,
) -> None:
    raw = verifier.canonical_summary_bytes(current_summary)
    for malformed in (
        raw[:-1],
        raw + b"\n",
        b"\xef\xbb\xbf" + raw,
        raw.replace(b"{", b"{ ", 1),
        b'{"duplicate":1,"duplicate":1}\n',
        b'{"value":NaN}\n',
        b"\xff\n",
    ):
        assert not verifier.validate_summary_raw(malformed, current_summary)


@pytest.mark.parametrize(
    "field,value",
    (
        ("result", "FAILED"),
        ("physical_state", "CREATED"),
        ("case_count", True),
        ("i166_bundle_sha256", "0" * 64),
        ("i167_plan_sha256", "0" * 64),
        ("board_contacted", True),
        ("physical_subprocess_executed", True),
        ("qualification_authorized", True),
        ("release_blocked", False),
    ),
)
def test_summary_tamper_is_rejected_even_after_reseal(
    current_summary: verifier.VerificationSummary,
    field: str,
    value: object,
) -> None:
    drifted = replace(current_summary, **{field: value})
    resealed = replace(
        drifted,
        summary_sha256=verifier._summary_sha256(drifted),
    )
    assert not verifier.validate_summary(drifted)
    assert not verifier.validate_summary(resealed)


def test_main_emits_one_canonical_line_and_empty_stderr(
    current_summary: verifier.VerificationSummary,
    capfd: pytest.CaptureFixture[str],
) -> None:
    assert verifier.main([], lambda: current_summary) == 0
    stdout, stderr = capfd.readouterr()
    assert stdout.encode("utf-8") == verifier.canonical_summary_bytes(
        current_summary
    )
    assert stderr == ""


def test_main_failure_is_generic_and_does_not_leak_attacker_text(
    capfd: pytest.CaptureFixture[str],
) -> None:
    def fail() -> verifier.VerificationSummary:
        raise RuntimeError("attacker secret path and details")

    assert verifier.main([], fail) == 2
    stdout, stderr = capfd.readouterr()
    assert stdout == ""
    assert stderr == "i168 verifier: verification failed\n"
    assert "attacker" not in stderr


def test_main_rejects_all_arguments_without_verification(
    capfd: pytest.CaptureFixture[str],
) -> None:
    calls = 0

    def unused() -> verifier.VerificationSummary:
        nonlocal calls
        calls += 1
        raise AssertionError("must not run")

    assert verifier.main(["--unexpected"], unused) == 64
    stdout, stderr = capfd.readouterr()
    assert calls == 0
    assert stdout == ""
    assert stderr == "i168 verifier: arguments are not accepted\n"


def test_verifier_does_not_reopen_persisted_receipt_by_absolute_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_read = Path.read_bytes
    forbidden = "i167_offboard_persistence_receipt.json"
    calls = 0

    def read_bytes(path: Path) -> bytes:
        nonlocal calls
        if path.name == forbidden:
            calls += 1
            raise AssertionError("absolute receipt reopen is forbidden")
        return original_read(path)

    monkeypatch.setattr(Path, "read_bytes", read_bytes)
    summary = verifier.verify_current()
    assert verifier.validate_summary(summary)
    assert calls == 0


def test_isolated_cli_process_emits_exact_summary(
    current_summary: verifier.VerificationSummary,
    tmp_path: Path,
) -> None:
    script = Path(verifier.__file__).resolve()
    completed = subprocess.run(
        (sys.executable, "-I", "-B", str(script)),
        cwd=tmp_path,
        env={
            "HOME": "/home/kevin",
            "LANG": "C.UTF-8",
            "LC_ALL": "C.UTF-8",
            "PATH": "/usr/bin:/bin",
            "PYTHONHASHSEED": "0",
        },
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=30,
        check=False,
        close_fds=True,
    )
    assert completed.returncode == 0
    assert completed.stdout == verifier.canonical_summary_bytes(current_summary)
    assert completed.stderr == b""
