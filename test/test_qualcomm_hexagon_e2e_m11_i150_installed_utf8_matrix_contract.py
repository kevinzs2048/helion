"""Board-free tests for the frozen I150 installed UTF-8 contract."""

from __future__ import annotations

import hashlib
from pathlib import Path

from test import qualcomm_e2e_m11_i150_installed_utf8_matrix_contract as contract


def test_exact_case_bytes_sizes_and_digests() -> None:
    assert tuple(case.name for case in contract.CASES) == (
        "ascii",
        "cjk",
        "emoji",
    )
    assert tuple(case.prompt for case in contract.CASES) == (
        "Hello",
        "\u4f60\u597d",
        "\U0001f642",
    )
    assert tuple(case.expected_stdout for case in contract.CASES) == (
        b", I'm sorry",
        "\u8c2d(".encode("utf-8"),
        "\u9593: I".encode("utf-8"),
    )
    assert tuple(case.expected_stdout_size for case in contract.CASES) == (
        11,
        4,
        6,
    )
    assert all(
        hashlib.sha256(case.expected_stdout).hexdigest()
        == case.expected_stdout_sha256
        for case in contract.CASES
    )


def test_exact_installed_console_argv() -> None:
    snapshot = Path("/absolute/pinned-snapshot")
    for case in contract.CASES:
        assert contract.console_argv(snapshot, case) == (
            str(contract.i149.i148.contract.CONSOLE),
            "--snapshot",
            str(snapshot),
            "--prompt",
            case.prompt,
            "--max-new-tokens",
            "4",
        )


def test_frozen_receipt_constants_and_honest_scope() -> None:
    assert contract.I149_RECEIPT.is_absolute()
    assert contract.I136_RECEIPT.is_absolute()
    assert contract.I149_SOURCE_COUNT == 133
    assert contract.I136_HISTORICAL_SOURCE_COUNT == 47
    assert contract.QUALIFICATION_SCOPE == (
        "INSTALLED_WHEEL_HETEROGENEOUS_UTF8_MATRIX_WITH_I149_AND_"
        "HISTORICAL_I136_ORACLES"
    )
