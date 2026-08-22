"""Current-source and historical-prefix tests for I152."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from test import qualcomm_e2e_m11_i152_exact_wheelhouse_parent as parent
from test import qualcomm_e2e_m11_i153_revision_transition_contract as transition


def test_i152_source_graph_is_exact_i151_prefix_plus_five() -> None:
    assert len(parent.SOURCE_FILES) == 149
    assert parent.SOURCE_FILES[:144] == parent.i151.SOURCE_FILES
    assert parent.SOURCE_FILES[144:] == (
        "test/qualcomm_e2e_m11_i152_exact_wheelhouse_contract.json",
        "test/qualcomm_e2e_m11_i152_exact_wheelhouse_parent.py",
        "test/test_qualcomm_hexagon_e2e_m11_i152_exact_wheelhouse_contract.py",
        "test/test_qualcomm_hexagon_e2e_m11_i152_exact_wheelhouse_parent.py",
        "test/test_qualcomm_hexagon_e2e_m11_i152_source_seal.py",
    )


def test_i151_current_adapter_fails_closed_and_i153_preserves_history() -> None:
    _raw, manifest = parent.load_manifest(Path.cwd())
    with pytest.raises(
        parent.I152ExactWheelhouseError,
        match="historical I151 receipt binding",
    ):
        parent.validate_historical_i151(manifest)
    historical = transition.validate_frozen_receipt(transition.I151_ANCHOR)
    assert len(historical["source_files"]) == 144
    assert not parent.i151.validate_receipt(historical)


def test_current_source_map_is_canonical_and_complete() -> None:
    current = parent._source_hashes(Path.cwd())
    assert tuple(current) == parent.SOURCE_FILES
    digest = hashlib.sha256(parent._canonical(current)).hexdigest()
    assert len(current) == 149
    assert len(digest) == 64
