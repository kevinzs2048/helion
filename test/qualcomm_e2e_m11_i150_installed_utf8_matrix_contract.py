"""Frozen I150 installed-console heterogeneous UTF-8 matrix contract."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Final

from test import (
    qualcomm_e2e_m11_i149_installed_wheel_full_cap_physical_board_once as i149,
)


CONTRACT_ID: Final = "helion.qualcomm.e2e.m11.i150.installed_utf8_matrix.v1"
QUALIFICATION_SCOPE: Final = (
    "INSTALLED_WHEEL_HETEROGENEOUS_UTF8_MATRIX_WITH_I149_AND_"
    "HISTORICAL_I136_ORACLES"
)
MAX_NEW_TOKENS: Final = 4
I149_SOURCE_COUNT: Final = 133
I136_HISTORICAL_SOURCE_COUNT: Final = 47
I149_RECEIPT: Final = Path(
    "/home/kevin/.helion/"
    "qualcomm-e2e-m11-i149-installed-full-cap-physical-20260811-0hQupgPY/"
    "i149_installed_full_cap_board_receipt.json"
)
I149_RAW_SHA256: Final = (
    "325c4799647ea64b5b7020c55404edc1943fbbc1c7049ba82ffdbf33790937b3"
)
I149_SELF_SHA256: Final = (
    "b1a3e12f9b1640233b21597b0c54db2a543b44ede9b242e8f5f9e1ec3d209997"
)
I149_SOURCE_MAP_SHA256: Final = (
    "fdf5007d16e90fcfdc00d437604f79d61c34b32389df6cf4dd1f6a9a0feedb54"
)
I136_RECEIPT: Final = Path(
    "/home/kevin/.helion/"
    "qualcomm-e2e-m11-i136-heterogeneous-text-physical-20260811-Eso9EA/"
    "i136_heterogeneous_text_board_receipt.json"
)
I136_RAW_SHA256: Final = (
    "a6b62bafd0937471cd54edbe43883dacbc43d6d4597f850e8c8a3664550e558c"
)
I136_SELF_SHA256: Final = (
    "4c1f151fb42cf0973b240074ccc765686f0cdea17908ce8345101b5b759e57d5"
)


@dataclass(frozen=True, slots=True)
class InstalledUtf8Case:
    """One exact installed-console request and its historical byte oracle."""

    name: str
    prompt: str
    expected_stdout: bytes
    expected_stdout_sha256: str

    @property
    def expected_stdout_size(self) -> int:
        return len(self.expected_stdout)


CASES: Final = (
    InstalledUtf8Case(
        name="ascii",
        prompt="Hello",
        expected_stdout=b", I'm sorry",
        expected_stdout_sha256=(
            "e5840c3f1b107a51516657cfe2bcf9bf16119b28d05ac8a593bfea94a80d6066"
        ),
    ),
    InstalledUtf8Case(
        name="cjk",
        prompt="\u4f60\u597d",
        expected_stdout="\u8c2d(".encode("utf-8"),
        expected_stdout_sha256=(
            "87c1b5c32c4d01c5d575a044eeff963ef91e494426dbb35d4e890781bbdec4e1"
        ),
    ),
    InstalledUtf8Case(
        name="emoji",
        prompt="\U0001f642",
        expected_stdout="\u9593: I".encode("utf-8"),
        expected_stdout_sha256=(
            "6a6e34b98f3a3b6055fa5731aa58d8067c2c38bd8b035cb3d2c2ec0c683d6c55"
        ),
    ),
)


def console_argv(
    snapshot: Path,
    case: InstalledUtf8Case,
) -> tuple[str, ...]:
    """Return the exact frozen installed-console argv for one child."""
    return (
        str(i149.i148.contract.CONSOLE),
        "--snapshot",
        str(snapshot),
        "--prompt",
        case.prompt,
        "--max-new-tokens",
        str(MAX_NEW_TOKENS),
    )


if (
    len(i149.SOURCE_FILES) != I149_SOURCE_COUNT
    or len(CASES) != 3
    or tuple(case.expected_stdout_size for case in CASES) != (11, 4, 6)
    or any(
        hashlib.sha256(case.expected_stdout).hexdigest()
        != case.expected_stdout_sha256
        for case in CASES
    )
    or any(len(console_argv(Path("/pinned"), case)) != 7 for case in CASES)
):
    raise ValueError("I150 installed UTF-8 matrix contract drifted")
