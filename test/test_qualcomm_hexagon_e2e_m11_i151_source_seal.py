"""Current-source and historical-prefix tests for I151."""

from __future__ import annotations

import hashlib
from pathlib import Path

from test import qualcomm_e2e_m11_i151_packaging_extra_parent as parent


def test_i151_source_graph_names_historical_prefix_and_current_repair() -> None:
    assert len(parent.SOURCE_FILES) == 144
    assert parent.SOURCE_FILES[:138] == parent.contract.i150.SOURCE_FILES
    assert parent.SOURCE_FILES[138:] == (
        "README.md",
        "test/qualcomm_e2e_m11_i151_packaging_extra_contract.py",
        "test/qualcomm_e2e_m11_i151_packaging_extra_parent.py",
        "test/test_qualcomm_hexagon_e2e_m11_i151_packaging_extra_contract.py",
        "test/test_qualcomm_hexagon_e2e_m11_i151_packaging_extra_parent.py",
        "test/test_qualcomm_hexagon_e2e_m11_i151_source_seal.py",
    )
    current = parent._source_hashes(Path.cwd())
    assert tuple(current) == parent.SOURCE_FILES
    assert len(current) == 144


def test_i150_is_historical_not_current_after_pyproject_repair() -> None:
    historical = parent.validate_historical_i150_receipt(
        parent.contract.I150_RECEIPT
    )
    current = parent._source_hashes(Path.cwd())
    assert historical["source_files"]["pyproject.toml"] != current["pyproject.toml"]
    historical_map = hashlib.sha256(
        parent.contract.i150._canonical(historical["source_files"])
    ).hexdigest()
    assert historical_map == parent.contract.I150_SOURCE_MAP_SHA256


def test_current_source_map_is_canonical_and_complete() -> None:
    current = parent._source_hashes(Path.cwd())
    digest = hashlib.sha256(parent._canonical(current)).hexdigest()
    assert len(digest) == 64
