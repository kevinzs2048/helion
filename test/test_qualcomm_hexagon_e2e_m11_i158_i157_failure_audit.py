"""Tests for the I158 postmortem receipt."""

from __future__ import annotations

from pathlib import Path

from test import qualcomm_e2e_m11_i158_i157_failure_audit as audit


def test_current_failure_evidence_is_exact_and_fail_closed() -> None:
    value = audit.build_failure_receipt(Path.cwd())
    assert audit.validate_failure_receipt(value, Path.cwd())
    assert value["physical_pass"] is False
    assert value["case_count"] == 0
    assert value["board_identity_obtained"] is False
    assert value["lease"]["count"] == 1
    assert value["lease"]["released"] is True
    assert value["lease"]["lock_absent"] is True
    assert value["retry_authorized"] is False
    assert value["qualification_authorized"] is False


def test_resealed_success_or_case_claim_is_rejected() -> None:
    value = audit.build_failure_receipt(Path.cwd())
    unsigned = dict(value)
    unsigned.pop("receipt_domain_sha256")
    unsigned.pop("receipt_self_sha256")
    for field, replacement in (("physical_pass", True), ("case_count", 1)):
        tampered = audit._seal({**unsigned, field: replacement})
        assert not audit.validate_failure_receipt(tampered, Path.cwd())
