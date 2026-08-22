"""Frozen I149 installed-wheel full-capacity console contract."""

from __future__ import annotations

from pathlib import Path
from typing import Final

from test import qualcomm_e2e_m11_i148_installed_wheel_physical_board_once as i148


CONTRACT_ID: Final = "helion.qualcomm.e2e.m11.i149.installed_full_cap.v1"
QUALIFICATION_SCOPE: Final = (
    "INSTALLED_WHEEL_FULL_CAP_CONSOLE_COMPOSITION_WITH_I148_AND_M56"
)
MAX_NEW_TOKENS: Final = 122
EXPECTED_STDOUT_SIZE: Final = 451
EXPECTED_STDOUT_SHA256: Final = (
    "6546ee776f14c624821190fa6f8a89b000ddf4648fbef2c39ed5f229cd6adbcc"
)
I148_RECEIPT: Final = Path(
    "/home/kevin/.helion/"
    "qualcomm-e2e-m11-i148-installed-wheel-physical-20260811-27UJ5sQ4/"
    "i148_installed_wheel_board_receipt.json"
)
I148_RAW_SHA256: Final = (
    "a3086fa5bf23e4e236f31488b8214a63de26d80312097d008c4b014240ffe9c8"
)
I148_SELF_SHA256: Final = (
    "1ff2d7126d66a0f70864a646ef2543cd2495442e93f3900587e8f0e644ecea27"
)
M56_RECEIPT: Final = i148.i147.contract.M56_RECEIPT


def console_argv(snapshot: Path) -> tuple[str, ...]:
    return (
        str(i148.contract.CONSOLE),
        "--snapshot",
        str(snapshot),
        "--prompt",
        i148.i147.contract.PROMPT,
        "--max-new-tokens",
        "122",
    )


if len(i148.SOURCE_FILES) != 128 or len(console_argv(Path("/pinned"))) != 7:
    raise ValueError("I149 installed full-cap contract drifted")

