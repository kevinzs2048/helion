"""Pure/off-board gates for the I161 completion seal."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from test import qualcomm_e2e_m11_i161_e2e_m1_3_completion_seal as seal


def _binding(raw: bytes) -> dict[str, object]:
    return {
        "device": 1,
        "inode": 2,
        "mode": 0o600,
        "name": "case.stderr",
        "raw_sha256": hashlib.sha256(raw).hexdigest(),
        "size": len(raw),
    }


def test_nonempty_nonfatal_stderr_is_accepted() -> None:
    raw = b"compiler info\nwarning: cached kernel reused\n"
    assert seal.validate_nonfatal_stderr(raw, _binding(raw))


@pytest.mark.parametrize(
    "raw",
    (
        b"Traceback (most recent call last):\n",
        b"RuntimeError: device failed\n",
    ),
)
def test_fatal_stderr_is_rejected(raw: bytes) -> None:
    with pytest.raises(seal.I161SealError, match="fatal stderr"):
        seal.validate_nonfatal_stderr(raw, _binding(raw))


def test_stderr_hash_tamper_is_rejected() -> None:
    raw = b"compiler info\n"
    bad = {**_binding(raw), "raw_sha256": "0" * 64}
    with pytest.raises(seal.I161SealError, match="stderr binding"):
        seal.validate_nonfatal_stderr(raw, bad)


def test_current_completion_seal_is_exact_and_offboard() -> None:
    value = seal.build_seal(Path.cwd())
    assert seal.validate_seal(value, Path.cwd())
    assert value["completion_state"] == "PHYSICAL_PASS"
    assert value["case_count"] == 3
    assert value["i161_board_contacted"] is False
    assert value["i161_process_executed"] is False
    assert value["i159_parent_receipt_bug_contained"] is True
    assert value["lease"]["released"] is True
    assert value["qualification_authorized"] is False
    assert value["release_blocked"] is True
