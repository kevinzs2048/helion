"""Frozen I151 Qualcomm GPT-2 packaging-extra repair contract."""

from __future__ import annotations

from pathlib import Path
from typing import Final

from test import (
    qualcomm_e2e_m11_i150_installed_utf8_matrix_physical_board_once as i150,
)


CONTRACT_ID: Final = "helion.qualcomm.e2e.m11.i151.packaging_extra_repair.v1"
QUALIFICATION_SCOPE: Final = (
    "BOARD_FREE_QUALCOMM_GPT2_PACKAGING_EXTRA_METADATA_AND_WHEEL_CODE_GATE_"
    "WITH_HISTORICAL_I150_PHYSICAL_ANCHOR"
)
EXTRA_NAME: Final = "qualcomm-gpt2"
EXTRA_REQUIREMENTS: Final = (
    "torch>=2.9",
    "torchao>=0.17,<0.18",
    "transformers>=5.0.0rc1,<6",
    "tokenizers>=0.23.0rc0,<0.24",
    "safetensors>=0.8.0rc0,<0.9",
)
BASE_REQUIREMENTS: Final = (
    "typing_extensions>=4.0.0",
    "filecheck",
    "psutil",
    "rich",
    "numpy",
    "scikit-learn>=1.3.0",
)
CONSOLE_ENTRY_POINT: Final = (
    "helion-qualcomm-gpt2 = helion.qualcomm_gpt2_cli:main"
)
I150_RECEIPT: Final = Path(
    "/home/kevin/.helion/"
    "qualcomm-e2e-m11-i150-installed-utf8-matrix-physical-20260811-fYh3TgcU/"
    "i150_installed_utf8_matrix_receipt.json"
)
I150_RAW_SHA256: Final = (
    "cb7854e1844af22a7d817f7302e114fffa1dfc42263dbecde302502f5d6e549e"
)
I150_SELF_SHA256: Final = (
    "f1d8ee723b0a4618c023c377ea8fc7db0a8219af032517f1ccb390f3260323cf"
)
I150_SOURCE_COUNT: Final = 138
I150_SOURCE_MAP_SHA256: Final = (
    "086e6e66b902c1db132deaf65195f1c8dfae2e656f034ba03877742ae35e2a3a"
)
EVIDENCE_ROOT: Final = Path(
    "/home/kevin/.helion/i151-packaging-extra-evidence-20260811"
)
WHEELHOUSE: Final = EVIDENCE_ROOT / "wheelhouse"
BUILT_WHEEL: Final = WHEELHOUSE / (
    "helion-1.2.1.dev292+gf7c202780.d20260811-py3-none-any.whl"
)
BUILT_WHEEL_SIZE: Final = 2_739_568
BUILT_WHEEL_SHA256: Final = (
    "e50a774c59b9d98958e86e3903c934827081c2a8fe967e467b6f6ca65b571eba"
)
RECEIPT_BASENAME: Final = "i151_packaging_extra_code_gate_receipt.json"


if len(i150.SOURCE_FILES) != I150_SOURCE_COUNT:
    raise ValueError("I151 historical I150 source-count anchor drifted")
