"""Host-only tests for the I153 revision-transition adapter."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from test import qualcomm_e2e_m11_i153_revision_transition_contract as contract


CURRENT_RECEIPT_RAW_SHA256 = (
    "f7725fb22dc13b9aac493bc64e41efd0751224c6203f33574701653df80d8677"
)
CURRENT_SOURCE_MAP_SHA256 = (
    "ad80cd72907d25d9bd2ec9514742e405c0c28fc82de667d8c1a21537e493d65b"
)


def test_all_three_historical_receipts_have_independent_frozen_truth() -> None:
    values = tuple(
        contract.validate_frozen_receipt(anchor) for anchor in contract.ANCHORS
    )
    assert tuple(value["schema"] for value in values) == tuple(
        anchor.schema for anchor in contract.ANCHORS
    )
    assert tuple(len(value["source_files"]) for value in values) == (138, 144, 149)


def test_current_validators_refuse_historical_receipts() -> None:
    audit = contract.audit_revision_transition(Path.cwd())
    assert audit.current_validators_passed == (False, False, False)
    assert audit.initial_product_drift == ("pyproject.toml",)
    assert audit.i150_current_drift == (
        "pyproject.toml",
        *tuple(sorted(contract.I150_TRANSITION_TESTS)),
    )
    assert audit.i151_current_drift == tuple(sorted(contract.I150_TRANSITION_TESTS))
    assert audit.i152_current_drift == tuple(
        sorted((*contract.I150_TRANSITION_TESTS, *contract.I152_TRANSITION_FILES))
    )


def test_current_source_graph_is_exact_i152_prefix_plus_one() -> None:
    assert contract.SOURCE_FILES[:149] == contract.i152.SOURCE_FILES
    assert contract.SOURCE_FILES[149:] == (
        "test/qualcomm_e2e_m11_i153_revision_transition_contract.py",
    )
    audit = contract.audit_revision_transition(Path.cwd())
    assert audit.source_count == len(contract.SOURCE_FILES) == 150
    assert audit.source_map_sha256 == CURRENT_SOURCE_MAP_SHA256


def test_current_receipt_is_frozen_outside_the_source_graph() -> None:
    raw = contract.CURRENT_RECEIPT.read_bytes()
    assert contract._sha256(raw) == CURRENT_RECEIPT_RAW_SHA256
    value = contract.validate_current_receipt(Path.cwd())
    assert value["source_map_sha256"] == CURRENT_SOURCE_MAP_SHA256
    assert value["source_count"] == 150


@pytest.mark.parametrize("anchor", contract.ANCHORS)
def test_frozen_anchor_tamper_is_refused(anchor: contract.FrozenReceiptAnchor) -> None:
    with pytest.raises(
        contract.I153RevisionTransitionError,
        match="raw/canonical/schema/source",
    ):
        contract.validate_frozen_receipt(replace(anchor, raw_sha256="0" * 64))
