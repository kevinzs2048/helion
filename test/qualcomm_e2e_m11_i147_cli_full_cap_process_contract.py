"""Frozen contract for the I147 full-capacity CLI process acceptance."""

from __future__ import annotations

from pathlib import Path
from typing import Final

from test import qualcomm_e2e_m11_i146_cli_process_physical_board_once as i146


CONTRACT_ID: Final = "helion.qualcomm.e2e.m11.i147.cli_full_cap_process.v1"
QUALIFICATION_SCOPE: Final = "CLI_FULL_CAP_PROCESS_DELTA_WITH_I146_AND_M56"
PYTHON: Final = i146.contract.PYTHON
CLI_MODULE: Final = i146.contract.CLI_MODULE
PROMPT: Final = i146.contract.PROMPT
MAX_NEW_TOKENS: Final = 122
EXPECTED_STDOUT_SIZE: Final = 451
EXPECTED_STDOUT_SHA256: Final = (
    "6546ee776f14c624821190fa6f8a89b000ddf4648fbef2c39ed5f229cd6adbcc"
)
I146_RECEIPT: Final = Path(
    "/home/kevin/.helion/"
    "qualcomm-e2e-m11-i146-cli-process-physical-20260811-242WsZrO/"
    "i146_cli_process_board_receipt.json"
)
I146_RAW_SHA256: Final = (
    "fa642d7883b4eab8e97931838961c1490190d6faae3bf1e2f7e90bccd37e3b2a"
)
I146_SELF_SHA256: Final = (
    "e0adb6ab1c4bc0ac3aea9a5420f6898a9d724549bb3c4163e6b94c7402fee6cc"
)
M56_RECEIPT: Final = Path(
    "/home/kevin/.helion/"
    "qualcomm-e2e-m11-i144-owned-full-cap-physical-retry-20260811-VQF4NSey/"
    "i144_owned_full_cap_board_receipt.json"
)


def cli_argv(snapshot: Path) -> tuple[str, ...]:
    return (
        PYTHON,
        "-m",
        CLI_MODULE,
        "--snapshot",
        str(snapshot),
        "--prompt",
        PROMPT,
        "--max-new-tokens",
        "122",
    )


if (
    len(i146.SOURCE_FILES) != 116
    or MAX_NEW_TOKENS != 122
    or EXPECTED_STDOUT_SIZE != 451
    or len(EXPECTED_STDOUT_SHA256) != 64
    or len(cli_argv(Path("/pinned"))) != 9
):
    raise ValueError("I147 full-cap CLI process contract drifted")
