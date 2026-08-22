"""Read-only tests for the I156 host install/origin evidence contract."""

from __future__ import annotations

from pathlib import Path
import hashlib
import json

import pytest

from test import qualcomm_e2e_m11_i154_stdlib_wheel_installer as i154
from test import qualcomm_e2e_m11_i156_host_install_origin_contract as contract


def test_historical_sources_and_b2_evidence_are_bound() -> None:
    repo = Path.cwd()
    assert contract.validate_source_pins(repo)
    assert contract.validate_b2_evidence()


def test_installed_plan_is_reconstructed_but_cannot_be_reapplied() -> None:
    plan = contract.reconstruct_installed_plan(Path.cwd())
    assert plan.plan_sha256 == contract.INSTALL_PLAN_SHA256
    with pytest.raises(
        i154.I154WheelInstallError,
        match="preexisting destination",
    ):
        i154.revalidate_plan(plan)


def test_exact_installed_target_postverification() -> None:
    result = contract.verify_installed_target(Path.cwd())
    assert result.static_verified is True
    assert result.durability_complete is False


def test_actual_host_receipt_is_canonical_and_honest() -> None:
    receipt = contract.build_host_receipt(Path.cwd())
    raw = contract.host_receipt_bytes(receipt)
    assert contract.validate_host_receipt(receipt)
    assert contract.validate_host_receipt_current(receipt, Path.cwd())
    assert raw.endswith(b"\n") and not raw.endswith(b"\n\n")
    assert json.loads(raw) == receipt
    domain = {**receipt, "receipt_self_sha256": "0" * 64}
    assert receipt["receipt_self_sha256"] == hashlib.sha256(
        contract._canonical(domain)
    ).hexdigest()
    helion = next(
        item
        for item in receipt["cli_results"]
        if item["name"] == "helion-qualcomm-gpt2"
    )
    assert helion["classification"] == "success"
    assert helion["returncode"] == 0
    assert helion["stderr_bytes"] == 0
