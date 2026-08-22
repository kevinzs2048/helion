"""Board-free receipt and tamper tests for the I150 physical parent."""

from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import stat

import pytest

from test import (
    qualcomm_e2e_m11_i150_installed_utf8_matrix_physical_board_once as parent,
)
from test import qualcomm_e2e_m11_i151_packaging_extra_parent as transition


def _provenance() -> dict[str, bool]:
    return parent._expected_provenance()


def _case_result(index: int) -> dict[str, object]:
    case = parent.contract.CASES[index]
    snapshot = Path("/absolute/pinned-snapshot")
    return {
        "name": case.name,
        "prompt": case.prompt,
        "command": list(parent.contract.console_argv(snapshot, case)),
        "child_cwd": str(parent.i149.i148.contract.RUN_CWD),
        "child_timeout_seconds": parent.CHILD_TIMEOUT_SECONDS,
        "child_exit_code": 0,
        "max_new_tokens": parent.contract.MAX_NEW_TOKENS,
        "stdout_size": case.expected_stdout_size,
        "stdout_sha256": case.expected_stdout_sha256,
        "stdout_hex": case.expected_stdout.hex(),
        "stdout_equal_expected_bytes": True,
        "stderr_size": 0,
        "stderr_sha256": hashlib.sha256(b"").hexdigest(),
        "stderr_traceback_detected": False,
        "stderr_error_detected": False,
        "stdout_stderr_captured_separately": True,
        "owned_roots_before": [],
        "owned_roots_after": [],
        "owned_root_set_unchanged": True,
        "live_cli_processes_after": [],
        "live_runner_processes_after": [],
        "provenance": _provenance(),
    }


def _oracles() -> list[dict[str, object]]:
    return [
        {
            "name": case.name,
            "prompt": case.prompt,
            "stdout_size": case.expected_stdout_size,
            "stdout_sha256": case.expected_stdout_sha256,
            "stdout_hex": case.expected_stdout.hex(),
            "max_new_tokens": parent.contract.MAX_NEW_TOKENS,
        }
        for case in parent.contract.CASES
    ]


def _environment() -> dict[str, object]:
    host = parent.i149.i148.i147.i146.i145.i143.i141.i140.base.i135_parent
    return {
        "snapshot_path": "/absolute/pinned-snapshot",
        "device": parent.BOARD_DEVICE,
        "adb_path": host.engineering.ADB_PATH,
        "device_sdk_root": host.engineering.SDK_PATH,
        "remote_directory": host.engineering.REMOTE_DIRECTORY,
        "cross_sdk_root": host.engineering.SDK_PATH,
        "cross_dsp_arch": host.r0.HEXAGON_DSP_ARCH,
        "ndk_root": host.engineering.NDK_PATH,
        "weight_cache_bytes": host.engineering.WEIGHT_CACHE_BYTES,
    }


def _unsigned() -> dict[str, object]:
    repo = Path.cwd()
    i149_sources = parent.i149._source_hashes(repo)
    return {
        "schema": parent.SCHEMA,
        "status": parent.STATUS,
        "purpose": parent.PURPOSE,
        "contract_id": parent.contract.CONTRACT_ID,
        "qualification_scope": parent.contract.QUALIFICATION_SCOPE,
        "physical_board_executed": True,
        "installed_wheel_console_physical_executed": True,
        **_provenance(),
        "release_blocked": True,
        "qualification_authorized": False,
        "remote_session_directory_cleanup_claimed": False,
        "one_correctness_lease_three_independent_children": True,
        "child_count": 3,
        "max_new_tokens": 4,
        "case_results": [_case_result(index) for index in range(3)],
        "child_transport_internal_counts_observed": False,
        "rpcmem_count_reclaimed": False,
        "invoke_count_reclaimed": False,
        "i149_installed_binding": {
            "path": str(parent.contract.I149_RECEIPT),
            "raw_sha256": parent.contract.I149_RAW_SHA256,
            "receipt_self_sha256": parent.contract.I149_SELF_SHA256,
            "canonical_bytes": True,
            "validator_passed": True,
            "current_source_equality_validated": True,
            "source_count": 133,
            "source_map_sha256": hashlib.sha256(
                parent._canonical(i149_sources)
            ).hexdigest(),
            "installed_full_cap_console_physical_executed": True,
            "artifact_binding_equal": True,
        },
        "historical_i136_binding": {
            "path": str(parent.contract.I136_RECEIPT),
            "raw_sha256": parent.contract.I136_RAW_SHA256,
            "receipt_self_sha256": parent.contract.I136_SELF_SHA256,
            "canonical_bytes": True,
            "validator_passed": True,
            "schema": parent.i136.SCHEMA,
            "historical_source_count": 47,
            "historical_sources_current_claimed": False,
            "oracle_results": _oracles(),
        },
        "artifact_binding": parent._artifact_expected(),
        "physical_environment": _environment(),
        "source_checkpoint_count": parent.CHECKPOINT_COUNT,
        "source_files": parent._source_hashes(repo),
        "tokenizer": {
            "model_id": parent.text.GPT2_TEXT_MODEL_ID,
            "revision": parent.text.GPT2_TEXT_MODEL_REVISION,
            "asset_sha256": dict(parent.text.GPT2_TEXT_ASSET_SHA256),
        },
        "git_tip": "1" * 40,
        "board_identity_sha256": "2" * 64,
        "board_lock_acquire_count": 1,
        "board_lease_validation_count": parent.LEASE_VALIDATION_COUNT,
        "board_lock_released": True,
        "board_lock_absent_after_release": True,
        "board_lock_token_sha256": "3" * 64,
        "board_lock_acquire_ledger_sha256": "5" * 64,
        "board_lock_release_ledger_sha256": "4" * 64,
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


def test_historical_canonical_reload_and_nonempty_seal_refusal() -> None:
    receipt = transition.validate_historical_i150_receipt(
        transition.contract.I150_RECEIPT
    )
    serialized = transition.contract.I150_RECEIPT.read_bytes()
    assert serialized == parent._canonical(receipt)
    assert hashlib.sha256(serialized).hexdigest() == transition.contract.I150_RAW_SHA256
    assert receipt["receipt_self_sha256"] == transition.contract.I150_SELF_SHA256
    assert not parent.validate_receipt(receipt)
    with pytest.raises(parent.I150PhysicalParentError, match="nonempty"):
        parent._seal_receipt(receipt)


@pytest.mark.parametrize(
    "path,replacement",
    (
        (("unexpected",), True),
        (("qualification_scope",), "broader"),
        (("physical_board_executed",), False),
        (("actual_subprocess_executed",), False),
        (("direct_main_call_used",), True),
        (("shell_used",), True),
        (("runner_argument_supplied",), True),
        (("fallback_transport_used",), True),
        (("repo_cwd_used",), True),
        (("repo_pythonpath_present",), True),
        (("python_no_user_site",), False),
        (("release_blocked",), False),
        (("qualification_authorized",), True),
        (("remote_session_directory_cleanup_claimed",), True),
        (("child_count",), 2),
        (("max_new_tokens",), 5),
        (("case_results", 0, "command", 6), "5"),
        (("case_results", 0, "stdout_hex"), "00"),
        (("case_results", 1, "stdout_size"), 3),
        (("case_results", 1, "stdout_equal_expected_bytes"), False),
        (("case_results", 2, "stderr_traceback_detected"), True),
        (("case_results", 2, "stderr_error_detected"), True),
        (("case_results", 2, "owned_roots_after"), ["/tmp/residue"]),
        (
            ("case_results", 1, "owned_roots_before"),
            ["/tmp/helion_qapi_valid", "/tmp/helion_qapi_valid"],
        ),
        (("case_results", 1, "owned_roots_after"), ["/nested/helion_qapi_x"]),
        (("case_results", 0, "live_cli_processes_after"), [[1, "0" * 64]]),
        (("case_results", 0, "provenance", "shell_used"), True),
        (("child_transport_internal_counts_observed",), True),
        (("rpcmem_count_reclaimed",), True),
        (("invoke_count_reclaimed",), True),
        (("i149_installed_binding", "raw_sha256"), "0" * 64),
        (("i149_installed_binding", "canonical_bytes"), False),
        (("i149_installed_binding", "source_count"), 132),
        (("i149_installed_binding", "source_map_sha256"), "0" * 64),
        (("historical_i136_binding", "schema"), "wrong"),
        (
            ("historical_i136_binding", "historical_sources_current_claimed"),
            True,
        ),
        (
            ("historical_i136_binding", "oracle_results", 1, "stdout_sha256"),
            "0" * 64,
        ),
        (("artifact_binding", "wheel_sha256"), "0" * 64),
        (("artifact_binding", "installed_record_count"), 1),
        (("artifact_binding", "native_asset_counts", ".c"), 15),
        (("artifact_binding", "installed_tree_origin", "cli"), "/repo/cli"),
        (("physical_environment", "device"), "wrong"),
        (("physical_environment", "adb_path"), "/wrong"),
        (("physical_environment", "device_sdk_root"), "/wrong"),
        (("physical_environment", "remote_directory"), "/wrong"),
        (("physical_environment", "cross_sdk_root"), "/wrong"),
        (("physical_environment", "cross_dsp_arch"), 1),
        (("physical_environment", "ndk_root"), "/wrong"),
        (("physical_environment", "weight_cache_bytes"), 1),
        (("source_checkpoint_count",), 4),
        (("source_files", parent.SOURCE_FILES[-1]), "0" * 64),
        (("tokenizer", "revision"), "wrong"),
        (("tokenizer", "asset_sha256", "vocab.json"), "0" * 64),
        (("board_lock_acquire_count",), 2),
        (("board_lease_validation_count",), 5),
        (("board_lock_released",), False),
        (("board_lock_absent_after_release",), False),
        (("board_lock_acquire_ledger_sha256",), "bad"),
    ),
)
def test_broad_nested_tamper_refused(
    path: tuple[object, ...], replacement: object
) -> None:
    tampered = _tamper(_unsigned(), path, replacement)
    assert not parent.validate_receipt(parent._seal_receipt(tampered))


def test_parent_skeleton_fails_closed_on_i151_pyproject_transition() -> None:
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
        parent.build_parent_skeleton(repo)


def test_output_preflight_short_writes_mode_and_durable_publish(
    tmp_path, monkeypatch
) -> None:
    tmp_path.chmod(0o700)
    assert parent._preflight_output(str(tmp_path)) == tmp_path
    original_write = parent.os.write

    def short_write(fd: int, payload: object) -> int:
        return original_write(fd, payload[:2])

    monkeypatch.setattr(parent.os, "write", short_write)
    parent._publish(tmp_path, b"abcdef")
    output = tmp_path / parent.RECEIPT_BASENAME
    assert output.read_bytes() == b"abcdef"
    assert output.stat().st_uid == os.getuid()
    assert stat.S_IMODE(output.stat().st_mode) == 0o600


def test_preexisting_output_and_unarmed_main_refused(
    tmp_path, monkeypatch
) -> None:
    tmp_path.chmod(0o700)
    (tmp_path / parent.RECEIPT_BASENAME).write_bytes(b"occupied")
    with pytest.raises(parent.I150PhysicalParentError, match="output"):
        parent._preflight_output(str(tmp_path))
    monkeypatch.delenv(parent.ARM_ENV, raising=False)
    with pytest.raises(parent.I150PhysicalParentError, match="arm environment"):
        parent.main()


def test_sanitized_installed_environment_is_repo_external(monkeypatch) -> None:
    monkeypatch.setenv("PYTHONPATH", "/home/kevin/helion-torch-e2e-m1")
    monkeypatch.setenv("PYTHONHOME", "/wrong")
    child = parent.i149.i148._sanitized_installed_env()
    assert "PYTHONPATH" not in child
    assert "PYTHONHOME" not in child
    assert child["PYTHONNOUSERSITE"] == "1"
    assert child["VIRTUAL_ENV"] == str(parent.i149.i148.contract.VENV)
    assert Path(child["PATH"].split(":", 1)[0]) == (
        parent.i149.i148.contract.VENV / "bin"
    )
