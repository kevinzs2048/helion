"""Source-extension and frozen-receipt tests for I150."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from test import (
    qualcomm_e2e_m11_i150_installed_utf8_matrix_physical_board_once as parent,
)
from test import qualcomm_e2e_m11_i151_packaging_extra_parent as transition


def test_i149_historical_anchor_fails_closed_on_i151_pyproject_delta() -> None:
    repo = Path.cwd()
    historical = transition.validate_historical_i150_receipt(
        transition.contract.I150_RECEIPT
    )
    current = parent._source_hashes(repo)
    drift = {
        name
        for name in parent.SOURCE_FILES
        if historical["source_files"][name] != current[name]
    }
    transition_tests = {
        "test/test_qualcomm_hexagon_e2e_m11_i150_installed_utf8_matrix_parent.py",
        "test/test_qualcomm_hexagon_e2e_m11_i150_source_seal.py",
    }
    assert drift == {"pyproject.toml", *transition_tests}
    assert drift - transition_tests == {"pyproject.toml"}
    with pytest.raises(
        parent.i149.i148.I148PhysicalParentError,
        match="installed console, origins, or pyproject",
    ):
        parent.validate_i149_receipt(parent.contract.I149_RECEIPT, repo)


def test_i150_is_an_exact_five_file_extension() -> None:
    assert len(parent.SOURCE_FILES) == 138
    assert parent.SOURCE_FILES[:133] == parent.i149.SOURCE_FILES
    source_hashes = parent._source_hashes(Path.cwd())
    assert tuple(source_hashes) == parent.SOURCE_FILES
    assert all(len(digest) == 64 for digest in source_hashes.values())
    assert hashlib.sha256(parent._canonical(source_hashes)).hexdigest()


def test_historical_i136_is_validated_without_current_source_claim() -> None:
    receipt = parent.validate_i136_receipt(parent.contract.I136_RECEIPT)
    assert receipt["schema"] == parent.i136.SCHEMA
    assert len(receipt["source_files"]) == 47
    assert len(receipt["source_files"]) != len(parent.SOURCE_FILES)


def test_receipt_paths_must_be_absolute_regular_non_symlinks(tmp_path) -> None:
    with pytest.raises(parent.I150PhysicalParentError, match="I149 receipt path"):
        parent.validate_i149_receipt(Path("relative.json"), Path.cwd())
    link = tmp_path / "i136-link.json"
    link.symlink_to(parent.contract.I136_RECEIPT)
    with pytest.raises(
        parent.I150PhysicalParentError,
        match="historical I136 receipt path",
    ):
        parent.validate_i136_receipt(link)
