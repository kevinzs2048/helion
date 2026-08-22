"""Frozen contract for the I146 packaged CLI subprocess acceptance."""

from __future__ import annotations

from pathlib import Path
from typing import Final

from test import qualcomm_e2e_m11_i145_application_entry_physical_board_once as i145


CONTRACT_ID: Final = "helion.qualcomm.e2e.m11.i146.cli_process.v1"
QUALIFICATION_SCOPE: Final = (
    "CLI_PROCESS_DELTA_WITH_PUBLIC_FACADE_I145_AND_FULL_CAP_M56"
)
PYTHON: Final = "/home/kevin/miniconda3/envs/main/bin/python"
CLI_MODULE: Final = "helion.qualcomm_gpt2_cli"
PROMPT: Final = "The DSP runs the projections."
MAX_NEW_TOKENS: Final = 1
EXPECTED_STDOUT: Final = b"\n"
M58_RECEIPT: Final = Path(
    "/home/kevin/.helion/"
    "qualcomm-e2e-m11-i145-application-entry-physical-20260811-Da32DYLE/"
    "i145_application_entry_board_receipt.json"
)
M58_RAW_SHA256: Final = (
    "0006254b136ad4a3c1f66934eaa9b0d9778d119dee440fb3859435e16d26e5dd"
)
M58_SELF_SHA256: Final = (
    "bb0ab36b5d1f679a387aba24836ad81f9386b605db6cbcc2814c052a615f567a"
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
        "1",
    )


if (
    i145.SCHEMA != "qualcomm-e2e-m11-i145-application-entry-board-once-v1"
    or len(i145.SOURCE_FILES) != 111
    or MAX_NEW_TOKENS != 1
    or EXPECTED_STDOUT != b"\n"
    or len(cli_argv(Path("/pinned"))) != 9
):
    raise ValueError("I146 CLI process contract drifted")

