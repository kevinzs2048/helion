"""Wheel, receipt, and tamper tests for the I151 packaging gate."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import stat

import pytest

from test import qualcomm_e2e_m11_i151_packaging_extra_parent as parent


def _unsigned() -> dict[str, object]:
    repo = Path.cwd()
    return {
        "schema": parent.SCHEMA,
        "status": parent.STATUS,
        "purpose": parent.PURPOSE,
        "contract_id": parent.contract.CONTRACT_ID,
        "qualification_scope": parent.contract.QUALIFICATION_SCOPE,
        "board_or_adb_executed": False,
        "pip_install_executed": False,
        "network_access_used": False,
        "manual_wheel_mutation_used": False,
        "backend_wheel_build_executed": True,
        "code_ready": True,
        "isolated_install_physical_pass": False,
        "dependency_closure_physical_pass": False,
        "release_blocked": True,
        "qualification_authorized": False,
        "historical_i150_binding": {
            "path": str(parent.contract.I150_RECEIPT),
            "raw_sha256": parent.contract.I150_RAW_SHA256,
            "receipt_self_sha256": parent.contract.I150_SELF_SHA256,
            "canonical_bytes": True,
            "schema": parent.contract.i150.SCHEMA,
            "independent_self_seal_validated": True,
            "historical_source_count": 138,
            "historical_source_map_sha256": (
                parent.contract.I150_SOURCE_MAP_SHA256
            ),
            "historical_sources_current_claimed": False,
            "current_validator_passed": False,
            "current_validator_requires_historical_source_bytes": True,
        },
        "build_provenance": {
            "backend": "hatchling 1.32.0",
            "backend_command": (
                "python -m hatchling build -t wheel -d <wheelhouse>"
            ),
            "pip_no_index": True,
            "pip_subcommand_executed": False,
            "network_tool_executed": False,
            "build_inputs": parent.validate_build_inputs(),
        },
        "wheel_binding": parent.validate_built_wheel(repo),
        "packaging_contract": {
            "extra_name": parent.contract.EXTRA_NAME,
            "source_requirements": list(parent.contract.EXTRA_REQUIREMENTS),
            "triton_in_extra": False,
            "console_entry_point": parent.contract.CONSOLE_ENTRY_POINT,
            "plain_wheel_generation_closure_promised": False,
            "qualified_install_target": "helion[qualcomm-gpt2]",
        },
        "source_files": parent._source_hashes(repo),
        "source_checkpoint_count": 2,
        "receipt_domain_sha256": "",
        "receipt_self_sha256": "",
    }


def _tamper(
    value: dict[str, object],
    path: tuple[object, ...],
    replacement: object,
) -> dict[str, object]:
    bad = copy.deepcopy(value)
    target = bad
    for part in path[:-1]:
        target = target[part]
    target[path[-1]] = replacement
    return bad


def test_historical_i150_raw_canonical_self_and_schema() -> None:
    value = parent.validate_historical_i150_receipt(parent.contract.I150_RECEIPT)
    assert value["schema"] == parent.contract.i150.SCHEMA
    assert len(value["source_files"]) == 138
    assert not parent.contract.i150.validate_receipt(value)


def test_build_inputs_are_exact_regular_zip_wheels() -> None:
    inputs = parent.validate_build_inputs()
    assert len(inputs) == 8
    assert all(item["regular_zip_wheel"] is True for item in inputs)
    assert inputs[0]["metadata_member"] == "hatchling-1.32.0.dist-info/METADATA"


def test_built_wheel_minimal_metadata_and_record_delta() -> None:
    value = parent.validate_built_wheel(Path.cwd())
    assert value["sha256"] == parent.contract.BUILT_WHEEL_SHA256
    assert value["mode"] == 0o600
    assert value["member_count"] == value["record_row_count"] == 465
    assert value["changed_member_suffixes"] == ["METADATA", "RECORD"]
    assert value["unchanged_members_byte_equal_i148"] == 463
    assert value["native_asset_counts"] == {
        ".c": 16,
        ".cpp": 1,
        ".h": 14,
        ".idl": 1,
        ".bin": 1,
    }
    assert value["triton_in_qualcomm_extra"] is False


def test_canonical_receipt_reload_and_nonempty_seal_refusal() -> None:
    receipt = parent._seal_receipt(_unsigned())
    assert parent.validate_receipt(receipt)
    serialized = parent._canonical(receipt)
    assert parent.validate_receipt(json.loads(serialized))
    assert serialized == parent._canonical(json.loads(serialized))
    with pytest.raises(parent.I151PackagingExtraError, match="nonempty"):
        parent._seal_receipt(receipt)


@pytest.mark.parametrize(
    "path,replacement",
    (
        (("unexpected",), True),
        (("board_or_adb_executed",), True),
        (("pip_install_executed",), True),
        (("network_access_used",), True),
        (("manual_wheel_mutation_used",), True),
        (("isolated_install_physical_pass",), True),
        (("dependency_closure_physical_pass",), True),
        (("release_blocked",), False),
        (("historical_i150_binding", "raw_sha256"), "0" * 64),
        (("historical_i150_binding", "historical_sources_current_claimed"), True),
        (("build_provenance", "pip_no_index"), False),
        (("build_provenance", "build_inputs", 0, "sha256"), "0" * 64),
        (("wheel_binding", "sha256"), "0" * 64),
        (("wheel_binding", "changed_member_suffixes"), ["METADATA"]),
        (("wheel_binding", "native_asset_counts", ".c"), 15),
        (("packaging_contract", "triton_in_extra"), True),
        (("packaging_contract", "qualified_install_target"), "helion"),
        (("source_files", parent.SOURCE_FILES[-1]), "0" * 64),
        (("source_checkpoint_count",), 1),
    ),
)
def test_critical_nested_tamper_refused(
    path: tuple[object, ...], replacement: object
) -> None:
    bad = parent._seal_receipt(_tamper(_unsigned(), path, replacement))
    assert not parent.validate_receipt(bad)


def test_safe_mode_0600_short_write_and_directory_fsync_publish(
    tmp_path, monkeypatch
) -> None:
    tmp_path.chmod(0o700)
    original_write = parent.os.write

    def short_write(fd: int, payload: object) -> int:
        return original_write(fd, payload[:2])

    monkeypatch.setattr(parent.os, "write", short_write)
    parent._publish(tmp_path, b"abcdef")
    output = tmp_path / parent.contract.RECEIPT_BASENAME
    assert output.read_bytes() == b"abcdef"
    assert output.stat().st_uid == os.getuid()
    assert stat.S_IMODE(output.stat().st_mode) == 0o600


def test_execute_code_gate_publishes_board_free_receipt(tmp_path) -> None:
    tmp_path.chmod(0o700)
    output = parent.execute_code_gate(str(tmp_path))
    value = json.loads(output.read_bytes())
    assert parent.validate_receipt(value)
    assert value["board_or_adb_executed"] is False
    assert value["isolated_install_physical_pass"] is False
