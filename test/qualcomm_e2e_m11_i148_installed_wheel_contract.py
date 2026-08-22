"""Frozen contract for the I148 installed-wheel console acceptance."""

from __future__ import annotations

from pathlib import Path
from typing import Final

from test import qualcomm_e2e_m11_i147_cli_full_cap_process_physical_board_once as i147


CONTRACT_ID: Final = "helion.qualcomm.e2e.m11.i148.installed_wheel_console.v1"
QUALIFICATION_SCOPE: Final = "INSTALLED_WHEEL_CONSOLE_DELTA_WITH_I147_FULL_CAP"
EVIDENCE_ROOT: Final = Path(
    "/home/kevin/.helion/i148-installed-wheel-evidence-20260811-NVYjy5Md"
)
WHEEL: Final = EVIDENCE_ROOT / "wheelhouse" / (
    "helion-1.2.1.dev292+gf7c202780.d20260811-py3-none-any.whl"
)
VENV: Final = EVIDENCE_ROOT / "venv"
SITE_PACKAGES: Final = VENV / "lib/python3.11/site-packages"
CONSOLE: Final = VENV / "bin/helion-qualcomm-gpt2"
RUN_CWD: Final = EVIDENCE_ROOT / "run-cwd"
WHEEL_SHA256: Final = (
    "031c3a9cb45e11c4de904f7b16b934f65b6723afd1460cc3f3aa1c83b67b67e7"
)
WHEEL_SIZE: Final = 2_739_270
WHEEL_MEMBER_COUNT: Final = 465
WHEEL_MEMBER_MAP_SHA256: Final = (
    "d152e3b95f682201c9639c657a507c509b29a0b665730d23f265df5e039316c3"
)
INSTALLED_RECORD_COUNT: Final = 770
INSTALLED_RECORD_MAP_SHA256: Final = (
    "c5a7eae0da5d7dec2be0d375ce082b69558924bffdff5f1dc2069deb8546e9a6"
)
INSTALLED_RECORD_SHA256: Final = (
    "05bbe968cd8f8905d1bc991270062a428abaf607361e1cdfc55928f88e17c594"
)
CONSOLE_SHA256: Final = (
    "1521a27255664d019f430a4d5a5ebb8b70cbdf17517b9979619ddf9eeb448d61"
)
CONSOLE_SIZE: Final = 290
PYPROJECT_SHA256: Final = (
    "0abc5bce8fbfd3763f90595638c2d22cc47669cf67a7d19fe5ade2ce870c2a19"
)
PRE_I148_PYPROJECT_SHA256: Final = (
    "342fba393503adc813ea48379d8ecad95e9824164a0dce7e7e4da448fee69945"
)
I147_RECEIPT: Final = Path(
    "/home/kevin/.helion/"
    "qualcomm-e2e-m11-i147-cli-full-cap-physical-20260811-MJnmlEqs/"
    "i147_cli_full_cap_board_receipt.json"
)
I147_RAW_SHA256: Final = (
    "3fdf12fd498f0e74d41c21c1af142c7b4f9cd643c0747f3b74b6b233c97f08a2"
)
I147_SELF_SHA256: Final = (
    "cca6f2668b76e6cddd21db2a63435b16d2f2f50cb05adf22f995aff067280ccd"
)
CONSOLE_NAME: Final = "helion-qualcomm-gpt2"
ENTRY_POINT: Final = "helion.qualcomm_gpt2_cli:main"


def console_argv(snapshot: Path) -> tuple[str, ...]:
    return (
        str(CONSOLE),
        "--snapshot",
        str(snapshot),
        "--prompt",
        i147.contract.PROMPT,
        "--max-new-tokens",
        "1",
    )


if (
    len(i147.SOURCE_FILES) != 121
    or len(console_argv(Path("/pinned"))) != 7
    or WHEEL_MEMBER_COUNT != 465
    or INSTALLED_RECORD_COUNT != 770
):
    raise ValueError("I148 installed-wheel contract drifted")

