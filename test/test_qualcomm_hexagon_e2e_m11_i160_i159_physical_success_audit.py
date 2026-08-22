"""Offline tests for the I160 audit of the consumed I159 run."""

from __future__ import annotations

from pathlib import Path

from test import qualcomm_e2e_m11_i160_i159_physical_success_audit as audit


def test_build_receipt_accepts_exact_consumed_physical_evidence() -> None:
    value = audit.build_receipt(Path.cwd())
    assert audit.validate_receipt(value, Path.cwd())
    assert value["physical_board_executed"] is True
    assert value["physical_pass"] is True
    assert value["case_count"] == 3
    assert [case["name"] for case in value["case_results"]] == [
        "ascii",
        "cjk",
        "emoji",
    ]
    assert all(case["stdout_exact"] is True for case in value["case_results"])
    assert all(
        case["stderr_traceback_detected"] is False
        and case["stderr_error_detected"] is False
        for case in value["case_results"]
    )
    assert value["lease"]["released"] is True
    assert value["i159_parent_receipt_written"] is False
    assert value["retry_authorized"] is False


def test_adb_and_case_bytes_are_frozen() -> None:
    adb = audit._adb_logs()
    cases = audit._case_results()
    assert adb["adb-connect.stdout"]["raw_sha256"] == (
        "d916985310b34d3ffc4151d94951f1908aae343e0b4bc4d7e6c9ed20df977247"
    )
    assert [case["stdout"]["raw_sha256"] for case in cases] == [
        "e5840c3f1b107a51516657cfe2bcf9bf16119b28d05ac8a593bfea94a80d6066",
        "87c1b5c32c4d01c5d575a044eeff963ef91e494426dbb35d4e890781bbdec4e1",
        "6a6e34b98f3a3b6055fa5731aa58d8067c2c38bd8b035cb3d2c2ec0c683d6c55",
    ]


def test_receipt_refuses_source_drift(monkeypatch: object) -> None:
    original = audit.I159_PRODUCTION_SHA256
    audit.I159_PRODUCTION_SHA256 = "0" * 64
    try:
        try:
            audit.build_receipt(Path.cwd())
        except audit.I160AuditError:
            pass
        else:
            raise AssertionError("source drift accepted")
    finally:
        audit.I159_PRODUCTION_SHA256 = original
