"""Fail-closed physical parent for the I150 installed UTF-8 matrix."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import tempfile
from typing import Final, NoReturn

from helion._compiler.qualcomm import resident_gpt2_text as text
from test import qualcomm_e2e_m11_i136_heterogeneous_text_physical_board_once as i136
from test import (
    qualcomm_e2e_m11_i149_installed_wheel_full_cap_physical_board_once as i149,
)
from test import qualcomm_e2e_m11_i150_installed_utf8_matrix_contract as contract


SCHEMA: Final = "qualcomm-e2e-m11-i150-installed-utf8-matrix-v1"
STATUS: Final = "I150_INSTALLED_UTF8_MATRIX_PHYSICAL_PASS_RELEASE_BLOCKED"
PURPOSE: Final = "M11-I150-INSTALLED-UTF8-MATRIX-W1"
ARM_ENV: Final = "HELION_I150_INSTALLED_UTF8_MATRIX_BOARD"
OUTPUT_ENV: Final = "HELION_I150_INSTALLED_UTF8_MATRIX_OUTPUT"
SNAPSHOT_ENV: Final = i149.SNAPSHOT_ENV
I149_RECEIPT_ENV: Final = "HELION_I150_I149_RECEIPT"
RECEIPT_BASENAME: Final = "i150_installed_utf8_matrix_receipt.json"
CHILD_TIMEOUT_SECONDS: Final = 1_800
CHECKPOINT_COUNT: Final = 5
LEASE_VALIDATION_COUNT: Final = 7
BOARD_DEVICE: Final = "192.168.31.249:5555"
SOURCE_FILES: Final = i149.SOURCE_FILES + (
    "test/qualcomm_e2e_m11_i150_installed_utf8_matrix_contract.py",
    "test/qualcomm_e2e_m11_i150_installed_utf8_matrix_physical_board_once.py",
    "test/test_qualcomm_hexagon_e2e_m11_i150_installed_utf8_matrix_contract.py",
    "test/test_qualcomm_hexagon_e2e_m11_i150_installed_utf8_matrix_parent.py",
    "test/test_qualcomm_hexagon_e2e_m11_i150_source_seal.py",
)
PROVENANCE_FIELDS: Final = {
    "actual_subprocess_executed",
    "direct_main_call_used",
    "shell_used",
    "runner_argument_supplied",
    "fallback_transport_used",
    "repo_cwd_used",
    "repo_pythonpath_present",
    "python_no_user_site",
}
CASE_FIELDS: Final = {
    "name",
    "prompt",
    "command",
    "child_cwd",
    "child_timeout_seconds",
    "child_exit_code",
    "max_new_tokens",
    "stdout_size",
    "stdout_sha256",
    "stdout_hex",
    "stdout_equal_expected_bytes",
    "stderr_size",
    "stderr_sha256",
    "stderr_traceback_detected",
    "stderr_error_detected",
    "stdout_stderr_captured_separately",
    "owned_roots_before",
    "owned_roots_after",
    "owned_root_set_unchanged",
    "live_cli_processes_after",
    "live_runner_processes_after",
    "provenance",
}
ENVIRONMENT_FIELDS: Final = {
    "snapshot_path",
    "device",
    "adb_path",
    "device_sdk_root",
    "remote_directory",
    "cross_sdk_root",
    "cross_dsp_arch",
    "ndk_root",
    "weight_cache_bytes",
}
I149_BINDING_FIELDS: Final = {
    "path",
    "raw_sha256",
    "receipt_self_sha256",
    "canonical_bytes",
    "validator_passed",
    "current_source_equality_validated",
    "source_count",
    "source_map_sha256",
    "installed_full_cap_console_physical_executed",
    "artifact_binding_equal",
}
I136_BINDING_FIELDS: Final = {
    "path",
    "raw_sha256",
    "receipt_self_sha256",
    "canonical_bytes",
    "validator_passed",
    "schema",
    "historical_source_count",
    "historical_sources_current_claimed",
    "oracle_results",
}
ORACLE_FIELDS: Final = {
    "name",
    "prompt",
    "stdout_size",
    "stdout_sha256",
    "stdout_hex",
    "max_new_tokens",
}
RECEIPT_FIELDS: Final = {
    "schema",
    "status",
    "purpose",
    "contract_id",
    "qualification_scope",
    "physical_board_executed",
    "installed_wheel_console_physical_executed",
    "actual_subprocess_executed",
    "direct_main_call_used",
    "shell_used",
    "runner_argument_supplied",
    "fallback_transport_used",
    "repo_cwd_used",
    "repo_pythonpath_present",
    "python_no_user_site",
    "release_blocked",
    "qualification_authorized",
    "remote_session_directory_cleanup_claimed",
    "one_correctness_lease_three_independent_children",
    "child_count",
    "max_new_tokens",
    "case_results",
    "child_transport_internal_counts_observed",
    "rpcmem_count_reclaimed",
    "invoke_count_reclaimed",
    "i149_installed_binding",
    "historical_i136_binding",
    "artifact_binding",
    "physical_environment",
    "source_checkpoint_count",
    "source_files",
    "tokenizer",
    "git_tip",
    "board_identity_sha256",
    "board_lock_acquire_count",
    "board_lease_validation_count",
    "board_lock_released",
    "board_lock_absent_after_release",
    "board_lock_token_sha256",
    "board_lock_acquire_ledger_sha256",
    "board_lock_release_ledger_sha256",
    "receipt_domain_sha256",
    "receipt_self_sha256",
}


class I150PhysicalParentError(RuntimeError):
    pass


def _fail(reason: str) -> NoReturn:
    raise I150PhysicalParentError(
        f"i150 installed UTF-8 matrix parent refused: {reason}"
    ) from None


def _canonical(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


def _is_sha256(value: object) -> bool:
    return bool(
        type(value) is str
        and len(value) == 64
        and set(value) <= set("0123456789abcdef")
    )


def _source_hashes(repo: Path) -> dict[str, str]:
    result = {}
    for relative in SOURCE_FILES:
        path = repo / relative
        if not path.is_file() or path.is_symlink():
            _fail(f"source path is not regular: {relative}")
        result[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def _read_json_receipt(path: Path, label: str) -> tuple[bytes, dict[str, object]]:
    if not path.is_absolute() or not path.is_file() or path.is_symlink():
        _fail(f"{label} receipt path")
    try:
        raw = path.read_bytes()
        value = json.loads(raw)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        _fail(f"{label} receipt JSON")
    if type(value) is not dict:
        _fail(f"{label} receipt root")
    return raw, value


def _artifact_expected() -> dict[str, object]:
    artifact = i149.i148.contract
    site = artifact.SITE_PACKAGES
    return {
        "wheel_path": str(artifact.WHEEL),
        "wheel_size": artifact.WHEEL_SIZE,
        "wheel_sha256": artifact.WHEEL_SHA256,
        "wheel_member_count": artifact.WHEEL_MEMBER_COUNT,
        "wheel_member_map_sha256": artifact.WHEEL_MEMBER_MAP_SHA256,
        "wheel_generator": "hatchling 1.32.0",
        "entry_point": f"{artifact.CONSOLE_NAME} = {artifact.ENTRY_POINT}",
        "native_asset_counts": {
            ".c": 16,
            ".cpp": 1,
            ".h": 14,
            ".idl": 1,
            ".bin": 1,
        },
        "installed_record_count": artifact.INSTALLED_RECORD_COUNT,
        "installed_record_map_sha256": artifact.INSTALLED_RECORD_MAP_SHA256,
        "installed_record_sha256": artifact.INSTALLED_RECORD_SHA256,
        "installed_wheel_members_byte_equal": artifact.WHEEL_MEMBER_COUNT - 1,
        "installed_tree_origin": {
            "helion": str(site / "helion/__init__.py"),
            "public_facade": str(site / "helion/qualcomm_gpt2.py"),
            "cli": str(site / "helion/qualcomm_gpt2_cli.py"),
        },
        "installed_console_path": str(artifact.CONSOLE),
        "installed_console_size": artifact.CONSOLE_SIZE,
        "installed_console_sha256": artifact.CONSOLE_SHA256,
        "system_site_packages_enabled": True,
    }


def validate_i149_receipt(path: Path, repo: Path) -> dict[str, object]:
    """Validate canonical I149 bytes against all 133 current source bytes."""
    raw, value = _read_json_receipt(path, "I149")
    artifact = i149.i148.validate_frozen_artifact(repo)
    current_sources = i149._source_hashes(repo)
    if (
        hashlib.sha256(raw).hexdigest() != contract.I149_RAW_SHA256
        or raw != i149._canonical(value)
        or not i149.validate_receipt(value)
        or value["receipt_self_sha256"] != contract.I149_SELF_SHA256
        or value["source_files"] != current_sources
        or len(current_sources) != contract.I149_SOURCE_COUNT
        or value["artifact_binding"] != artifact
        or value["installed_full_cap_console_physical_executed"] is not True
    ):
        _fail("I149 canonical/current/artifact binding")
    return value


def validate_i136_receipt(path: Path) -> dict[str, object]:
    """Validate historical I136 bytes without claiming its sources current."""
    raw, value = _read_json_receipt(path, "historical I136")
    if (
        hashlib.sha256(raw).hexdigest() != contract.I136_RAW_SHA256
        or raw != i136.i135_parent.i133_parent._canonical(value)
        or not i136.validate_receipt(value)
        or value.get("schema") != i136.SCHEMA
        or value.get("receipt_self_sha256") != contract.I136_SELF_SHA256
        or type(value.get("source_files")) is not dict
        or len(value["source_files"]) != contract.I136_HISTORICAL_SOURCE_COUNT
    ):
        _fail("historical I136 canonical/schema/self binding")
    requests = value.get("text_requests")
    if type(requests) is not list:
        _fail("historical I136 text requests")
    for case in contract.CASES:
        matches = [item for item in requests if item.get("prompt_text") == case.prompt]
        if len(matches) != 1:
            _fail(f"historical I136 {case.name} oracle cardinality")
        request = matches[0]
        generated = request.get("generated_text")
        token_result = request.get("token_result")
        if (
            type(generated) is not str
            or generated.encode("utf-8") != case.expected_stdout
            or request.get("generated_text_sha256")
            != case.expected_stdout_sha256
            or type(token_result) is not dict
            or token_result.get("max_new_tokens") != contract.MAX_NEW_TOKENS
        ):
            _fail(f"historical I136 {case.name} oracle")
    return value


def _historical_oracles(value: dict[str, object]) -> list[dict[str, object]]:
    requests = value["text_requests"]
    assert type(requests) is list
    result = []
    for case in contract.CASES:
        request = next(item for item in requests if item["prompt_text"] == case.prompt)
        result.append(
            {
                "name": case.name,
                "prompt": case.prompt,
                "stdout_size": case.expected_stdout_size,
                "stdout_sha256": case.expected_stdout_sha256,
                "stdout_hex": case.expected_stdout.hex(),
                "max_new_tokens": request["token_result"]["max_new_tokens"],
            }
        )
    return result


@dataclass(frozen=True, slots=True)
class I150PhysicalParentSkeleton:
    schema: str
    contract_id: str
    wheel_sha256: str
    source_sha256s: tuple[tuple[str, str], ...]
    physical_board_executed: bool
    review_required_before_arm: bool


def build_parent_skeleton(repo: Path) -> I150PhysicalParentSkeleton:
    """Perform local admission checks without contacting the board."""
    if not repo.is_absolute() or not repo.is_dir() or repo.is_symlink():
        _fail("repository path")
    i149.i148.validate_frozen_artifact(repo)
    validate_i149_receipt(contract.I149_RECEIPT, repo)
    validate_i136_receipt(contract.I136_RECEIPT)
    value = I150PhysicalParentSkeleton(
        schema=SCHEMA,
        contract_id=contract.CONTRACT_ID,
        wheel_sha256=i149.i148.contract.WHEEL_SHA256,
        source_sha256s=tuple(_source_hashes(repo).items()),
        physical_board_executed=False,
        review_required_before_arm=True,
    )
    if not validate_parent_skeleton(value):
        _fail("skeleton validation")
    return value


def validate_parent_skeleton(value: object) -> bool:
    try:
        return bool(
            type(value) is I150PhysicalParentSkeleton
            and value.schema == SCHEMA
            and value.contract_id == contract.CONTRACT_ID
            and value.wheel_sha256 == i149.i148.contract.WHEEL_SHA256
            and tuple(name for name, _digest in value.source_sha256s)
            == SOURCE_FILES
            and len(value.source_sha256s) == 138
            and all(_is_sha256(digest) for _name, digest in value.source_sha256s)
            and value.physical_board_executed is False
            and value.review_required_before_arm is True
        )
    except BaseException:
        return False


def _preflight_output(directory: str) -> Path:
    path = Path(directory)
    if (
        not path.is_absolute()
        or not path.is_dir()
        or path.is_symlink()
        or path.stat().st_uid != os.getuid()
        or stat.S_IMODE(path.stat().st_mode) != 0o700
        or (path / RECEIPT_BASENAME).exists()
    ):
        _fail("output directory")
    return path


def _publish(directory: Path, payload: bytes) -> None:
    fd, temporary = tempfile.mkstemp(prefix=".i150_utf8_", dir=directory)
    try:
        os.fchmod(fd, 0o600)
        view = memoryview(payload)
        while view:
            written = os.write(fd, view)
            if written <= 0:
                _fail("receipt write")
            view = view[written:]
        os.fsync(fd)
        os.close(fd)
        fd = -1
        os.replace(temporary, directory / RECEIPT_BASENAME)
        directory_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if fd >= 0:
            os.close(fd)
        Path(temporary).unlink(missing_ok=True)


def _seal_receipt(value: dict[str, object]) -> dict[str, object]:
    if value.get("receipt_domain_sha256") or value.get("receipt_self_sha256"):
        _fail("nonempty receipt seal")
    sealed = dict(value)
    sealed["receipt_domain_sha256"] = hashlib.sha256(
        b"helion.qualcomm.e2e.m11.i150.installed-utf8.receipt.domain.v1\0"
        + _canonical(value)
    ).hexdigest()
    sealed["receipt_self_sha256"] = hashlib.sha256(
        b"helion.qualcomm.e2e.m11.i150.installed-utf8.receipt.self.v1\0"
        + _canonical(sealed)
    ).hexdigest()
    return sealed


def _expected_provenance() -> dict[str, bool]:
    return {
        "actual_subprocess_executed": True,
        "direct_main_call_used": False,
        "shell_used": False,
        "runner_argument_supplied": False,
        "fallback_transport_used": False,
        "repo_cwd_used": False,
        "repo_pythonpath_present": False,
        "python_no_user_site": True,
    }


def _valid_case(value: object, index: int) -> bool:
    try:
        case = contract.CASES[index]
        assert type(value) is dict
        snapshot = Path(value["command"][2])
        provenance = value["provenance"]
        return bool(
            set(value) == CASE_FIELDS
            and value["name"] == case.name
            and value["prompt"] == case.prompt
            and value["command"] == list(contract.console_argv(snapshot, case))
            and snapshot.is_absolute()
            and value["child_cwd"] == str(i149.i148.contract.RUN_CWD)
            and value["child_timeout_seconds"] == CHILD_TIMEOUT_SECONDS
            and value["child_exit_code"] == 0
            and value["max_new_tokens"] == contract.MAX_NEW_TOKENS
            and value["stdout_size"] == case.expected_stdout_size
            and value["stdout_sha256"] == case.expected_stdout_sha256
            and value["stdout_hex"] == case.expected_stdout.hex()
            and value["stdout_equal_expected_bytes"] is True
            and type(value["stderr_size"]) is int
            and value["stderr_size"] >= 0
            and _is_sha256(value["stderr_sha256"])
            and value["stderr_traceback_detected"] is False
            and value["stderr_error_detected"] is False
            and value["stdout_stderr_captured_separately"] is True
            and _valid_owned_roots(value["owned_roots_before"])
            and _valid_owned_roots(value["owned_roots_after"])
            and value["owned_roots_before"] == value["owned_roots_after"]
            and value["owned_root_set_unchanged"] is True
            and value["live_cli_processes_after"] == []
            and value["live_runner_processes_after"] == []
            and set(provenance) == PROVENANCE_FIELDS
            and provenance == _expected_provenance()
        )
    except BaseException:
        return False


def _valid_owned_roots(value: object) -> bool:
    try:
        return bool(
            type(value) is list
            and value == sorted(set(value))
            and all(
                type(item) is str
                and Path(item).is_absolute()
                and Path(item).parent == Path("/tmp")
                and Path(item).name.startswith("helion_qapi_")
                and Path(item).name != "helion_qapi_"
                for item in value
            )
        )
    except BaseException:
        return False


def _valid_i149_binding(value: object) -> bool:
    try:
        assert type(value) is dict
        return bool(
            set(value) == I149_BINDING_FIELDS
            and value["path"] == str(contract.I149_RECEIPT)
            and value["raw_sha256"] == contract.I149_RAW_SHA256
            and value["receipt_self_sha256"] == contract.I149_SELF_SHA256
            and value["canonical_bytes"] is True
            and value["validator_passed"] is True
            and value["current_source_equality_validated"] is True
            and value["source_count"] == contract.I149_SOURCE_COUNT
            and value["source_map_sha256"]
            == contract.I149_SOURCE_MAP_SHA256
            and value["installed_full_cap_console_physical_executed"] is True
            and value["artifact_binding_equal"] is True
        )
    except BaseException:
        return False


def _valid_historical_binding(value: object) -> bool:
    try:
        assert type(value) is dict
        oracles = value["oracle_results"]
        if type(oracles) is not list or len(oracles) != len(contract.CASES):
            return False
        for got, case in zip(oracles, contract.CASES, strict=True):
            if (
                type(got) is not dict
                or set(got) != ORACLE_FIELDS
                or got["name"] != case.name
                or got["prompt"] != case.prompt
                or got["stdout_size"] != case.expected_stdout_size
                or got["stdout_sha256"] != case.expected_stdout_sha256
                or got["stdout_hex"] != case.expected_stdout.hex()
                or got["max_new_tokens"] != contract.MAX_NEW_TOKENS
            ):
                return False
        return bool(
            set(value) == I136_BINDING_FIELDS
            and value["path"] == str(contract.I136_RECEIPT)
            and value["raw_sha256"] == contract.I136_RAW_SHA256
            and value["receipt_self_sha256"] == contract.I136_SELF_SHA256
            and value["canonical_bytes"] is True
            and value["validator_passed"] is True
            and value["schema"] == i136.SCHEMA
            and value["historical_source_count"]
            == contract.I136_HISTORICAL_SOURCE_COUNT
            and value["historical_sources_current_claimed"] is False
        )
    except BaseException:
        return False


def _valid_environment(value: object) -> bool:
    try:
        assert type(value) is dict
        host = i149.i148.i147.i146.i145.i143.i141.i140.base.i135_parent
        return bool(
            set(value) == ENVIRONMENT_FIELDS
            and Path(value["snapshot_path"]).is_absolute()
            and value["device"] == BOARD_DEVICE
            and value["adb_path"] == host.engineering.ADB_PATH
            and value["device_sdk_root"] == host.engineering.SDK_PATH
            and value["remote_directory"] == host.engineering.REMOTE_DIRECTORY
            and value["cross_sdk_root"] == host.engineering.SDK_PATH
            and value["cross_dsp_arch"] == host.r0.HEXAGON_DSP_ARCH
            and value["ndk_root"] == host.engineering.NDK_PATH
            and value["weight_cache_bytes"]
            == host.engineering.WEIGHT_CACHE_BYTES
        )
    except BaseException:
        return False


def _validate_payload(value: dict[str, object]) -> bool:
    try:
        cases = value["case_results"]
        tokenizer = value["tokenizer"]
        environment = value["physical_environment"]
        repo = Path(__file__).resolve().parents[1]
        expected_sources = _source_hashes(repo)
        return bool(
            set(value) == RECEIPT_FIELDS
            and value["schema"] == SCHEMA
            and value["status"] == STATUS
            and value["purpose"] == PURPOSE
            and value["contract_id"] == contract.CONTRACT_ID
            and value["qualification_scope"] == contract.QUALIFICATION_SCOPE
            and value["physical_board_executed"] is True
            and value["installed_wheel_console_physical_executed"] is True
            and all(
                value[field] == expected
                for field, expected in _expected_provenance().items()
            )
            and value["release_blocked"] is True
            and value["qualification_authorized"] is False
            and value["remote_session_directory_cleanup_claimed"] is False
            and value["one_correctness_lease_three_independent_children"]
            is True
            and value["child_count"] == len(contract.CASES)
            and value["max_new_tokens"] == contract.MAX_NEW_TOKENS
            and type(cases) is list
            and len(cases) == len(contract.CASES)
            and all(_valid_case(case, index) for index, case in enumerate(cases))
            and all(
                case["command"][2] == environment["snapshot_path"]
                for case in cases
            )
            and value["child_transport_internal_counts_observed"] is False
            and value["rpcmem_count_reclaimed"] is False
            and value["invoke_count_reclaimed"] is False
            and _valid_i149_binding(value["i149_installed_binding"])
            and _valid_historical_binding(value["historical_i136_binding"])
            and value["artifact_binding"] == _artifact_expected()
            and _valid_environment(value["physical_environment"])
            and value["source_checkpoint_count"] == CHECKPOINT_COUNT
            and value["source_files"] == expected_sources
            and len(expected_sources) == len(SOURCE_FILES) == 138
            and tokenizer
            == {
                "model_id": text.GPT2_TEXT_MODEL_ID,
                "revision": text.GPT2_TEXT_MODEL_REVISION,
                "asset_sha256": dict(text.GPT2_TEXT_ASSET_SHA256),
            }
            and type(value["git_tip"]) is str
            and len(value["git_tip"]) == 40
            and set(value["git_tip"]) <= set("0123456789abcdef")
            and _is_sha256(value["board_identity_sha256"])
            and value["board_lock_acquire_count"] == 1
            and value["board_lease_validation_count"]
            == LEASE_VALIDATION_COUNT
            and value["board_lock_released"] is True
            and value["board_lock_absent_after_release"] is True
            and _is_sha256(value["board_lock_token_sha256"])
            and _is_sha256(value["board_lock_acquire_ledger_sha256"])
            and _is_sha256(value["board_lock_release_ledger_sha256"])
        )
    except BaseException:
        return False


def validate_receipt(value: object) -> bool:
    try:
        if type(value) is not dict or not _validate_payload(value):
            return False
        unsigned = dict(value)
        domain = unsigned["receipt_domain_sha256"]
        self_digest = unsigned["receipt_self_sha256"]
        unsigned["receipt_domain_sha256"] = ""
        unsigned["receipt_self_sha256"] = ""
        expected_domain = hashlib.sha256(
            b"helion.qualcomm.e2e.m11.i150.installed-utf8.receipt.domain.v1\0"
            + _canonical(unsigned)
        ).hexdigest()
        with_domain = dict(unsigned)
        with_domain["receipt_domain_sha256"] = expected_domain
        expected_self = hashlib.sha256(
            b"helion.qualcomm.e2e.m11.i150.installed-utf8.receipt.self.v1\0"
            + _canonical(with_domain)
        ).hexdigest()
        return domain == expected_domain and self_digest == expected_self
    except BaseException:
        return False


def _physical_environment(snapshot: Path) -> tuple[object, dict[str, object]]:
    from helion._compiler.qualcomm.device import hexagon_cross as hx
    from helion._compiler.qualcomm.device import hexagon_runner as hr
    from helion._compiler.qualcomm.hexagon_device import DeviceConfig

    host = i149.i148.i147.i146.i145.i143.i141.i140.base.i135_parent
    cfg = DeviceConfig.from_env()
    cross = hx.CrossToolchain.from_env()
    ndk = hr.NdkToolchain.from_env()
    cache = os.environ.get("HELION_HEXAGON_WEIGHT_CACHE_BYTES")
    try:
        cache_value = int(cache or "")
    except ValueError:
        _fail("weight-cache environment")
    value = {
        "snapshot_path": str(snapshot),
        "device": cfg.device,
        "adb_path": cfg.adb,
        "device_sdk_root": str(cfg.sdk_root),
        "remote_directory": cfg.remote_dir,
        "cross_sdk_root": str(cross.sdk_root),
        "cross_dsp_arch": cross.dsp_arch,
        "ndk_root": str(ndk.root),
        "weight_cache_bytes": cache_value,
    }
    if not _valid_environment(value):
        _fail("physical environment parity")
    return cfg, value


def _validate_exact_lease(lock_module: object, acquired: object) -> dict:
    try:
        if type(acquired) is not dict:
            raise ValueError
        live_fields = set(lock_module.REQUIRED_LIVE_FIELDS)
        if set(acquired) != live_fields | {"acquire_ledger_sha256"}:
            raise ValueError
        if not _is_sha256(acquired["acquire_ledger_sha256"]):
            raise ValueError
        live = lock_module.read_live()
        expected = {field: acquired[field] for field in live_fields}
        if (
            type(live) is not dict
            or set(live) != live_fields
            or live != expected
            or acquired["holder"] != "A"
            or acquired["purpose"] != PURPOSE
            or acquired["measurement_kind"] != "correctness"
            or acquired["pid"] != os.getpid()
            or not acquired["token"]
        ):
            raise ValueError
        return acquired
    except BaseException:
        _fail("exact board lease")


def _case_result(
    case: contract.InstalledUtf8Case,
    snapshot: Path,
    baseline: tuple,
    completed: subprocess.CompletedProcess[bytes],
    roots_after: tuple,
    cli_processes: tuple,
    runner_processes: tuple,
) -> dict[str, object]:
    stderr_traceback, stderr_error = i149.i148.i147.i146._stderr_fatal_markers(
        completed.stderr
    )
    if (
        completed.returncode != 0
        or completed.stdout != case.expected_stdout
        or stderr_traceback
        or stderr_error
        or roots_after != baseline
        or cli_processes
        or runner_processes
    ):
        _fail(f"{case.name} child result or cleanup")
    return {
        "name": case.name,
        "prompt": case.prompt,
        "command": list(contract.console_argv(snapshot, case)),
        "child_cwd": str(i149.i148.contract.RUN_CWD),
        "child_timeout_seconds": CHILD_TIMEOUT_SECONDS,
        "child_exit_code": completed.returncode,
        "max_new_tokens": contract.MAX_NEW_TOKENS,
        "stdout_size": len(completed.stdout),
        "stdout_sha256": hashlib.sha256(completed.stdout).hexdigest(),
        "stdout_hex": completed.stdout.hex(),
        "stdout_equal_expected_bytes": True,
        "stderr_size": len(completed.stderr),
        "stderr_sha256": hashlib.sha256(completed.stderr).hexdigest(),
        "stderr_traceback_detected": stderr_traceback,
        "stderr_error_detected": stderr_error,
        "stdout_stderr_captured_separately": True,
        "owned_roots_before": list(baseline),
        "owned_roots_after": list(roots_after),
        "owned_root_set_unchanged": True,
        "live_cli_processes_after": list(cli_processes),
        "live_runner_processes_after": list(runner_processes),
        "provenance": _expected_provenance(),
    }


def execute_physical_once(
    output_directory: str,
    snapshot_directory: str,
    i149_receipt_path: str,
) -> Path:
    output = _preflight_output(output_directory)
    snapshot = Path(snapshot_directory)
    i149_path = Path(i149_receipt_path)
    repo = Path(__file__).resolve().parents[1]
    if (
        not snapshot.is_absolute()
        or not snapshot.is_dir()
        or snapshot.is_symlink()
    ):
        _fail("snapshot directory")
    if i149_path != contract.I149_RECEIPT:
        _fail("frozen I149 receipt path")
    source_hashes = _source_hashes(repo)
    i149_receipt = validate_i149_receipt(i149_path, repo)
    i136_receipt = validate_i136_receipt(contract.I136_RECEIPT)
    artifact = i149.i148.validate_frozen_artifact(repo)
    if artifact != _artifact_expected():
        _fail("full frozen artifact binding")
    host = i149.i148.i147.i146.i145.i143.i141.i140.base.i135_parent
    tokenizer_hashes = host.i133_parent._tokenizer_hashes(snapshot)
    if tokenizer_hashes != dict(text.GPT2_TEXT_ASSET_SHA256):
        _fail("tokenizer assets")
    git_tip = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    cfg, environment = _physical_environment(snapshot)
    lock_module = host.r0._load_lock_module()
    child_env = i149.i148._sanitized_installed_env()
    if (
        "PYTHONPATH" in child_env
        or "PYTHONHOME" in child_env
        or child_env.get("PYTHONNOUSERSITE") != "1"
    ):
        _fail("installed child environment")
    checkpoint_count = 0

    def checkpoint() -> None:
        nonlocal checkpoint_count
        current_i149 = validate_i149_receipt(i149_path, repo)
        current_i136 = validate_i136_receipt(contract.I136_RECEIPT)
        if (
            _source_hashes(repo) != source_hashes
            or current_i149["receipt_self_sha256"] != contract.I149_SELF_SHA256
            or current_i136["receipt_self_sha256"] != contract.I136_SELF_SHA256
            or i149.i148.validate_frozen_artifact(repo) != artifact
            or host.i133_parent._tokenizer_hashes(snapshot) != tokenizer_hashes
        ):
            _fail("source/receipt/artifact/tokenizer checkpoint")
        checkpoint_count += 1

    lease = None
    lease_validation_count = 0
    try:
        checkpoint()
        if lock_module.LOCK_PATH.exists():
            _fail("preexisting lock")
        lease = lock_module.acquire(
            holder="A",
            purpose=PURPOSE,
            measurement_kind="correctness",
            git_tip=git_tip,
        )

        def validate_lease() -> dict:
            nonlocal lease_validation_count
            value = _validate_exact_lease(lock_module, lease)
            if value["git_tip"] != git_tip:
                _fail("board lease git tip")
            lease_validation_count += 1
            return value

        validate_lease()
        board_identity = host.i126_actual._read_board_identity(cfg)
        baseline = i149.i148.i147.i146._owned_roots()
        case_results = []
        for case in contract.CASES:
            validate_lease()
            argv = contract.console_argv(snapshot, case)
            completed = subprocess.run(
                list(argv),
                cwd=i149.i148.contract.RUN_CWD,
                env=child_env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
                shell=False,
                timeout=CHILD_TIMEOUT_SECONDS,
            )
            roots_after = i149.i148.i147.i146._owned_roots()
            cli_processes, runner_processes = i149.i148._live_installed_processes()
            case_results.append(
                _case_result(
                    case,
                    snapshot,
                    baseline,
                    completed,
                    roots_after,
                    cli_processes,
                    runner_processes,
                )
            )
            validate_lease()
            checkpoint()
        token_sha256 = hashlib.sha256(lease["token"].encode()).hexdigest()
        acquire_ledger_sha256 = lease["acquire_ledger_sha256"]
        release = lock_module.release(holder="A", token=lease["token"])
        lease = None
        checkpoint()
        if (
            lock_module.LOCK_PATH.exists()
            or checkpoint_count != CHECKPOINT_COUNT
            or lease_validation_count != LEASE_VALIDATION_COUNT
            or type(release) is not dict
            or release.get("event") != "RELEASE"
            or not _is_sha256(release.get("release_ledger_sha256"))
        ):
            _fail("board lock release or checkpoint cardinality")
        i149_source_map_sha256 = hashlib.sha256(
            _canonical(i149_receipt["source_files"])
        ).hexdigest()
        if i149_source_map_sha256 != contract.I149_SOURCE_MAP_SHA256:
            _fail("frozen I149 source-map SHA-256")
        receipt = _seal_receipt(
            {
                "schema": SCHEMA,
                "status": STATUS,
                "purpose": PURPOSE,
                "contract_id": contract.CONTRACT_ID,
                "qualification_scope": contract.QUALIFICATION_SCOPE,
                "physical_board_executed": True,
                "installed_wheel_console_physical_executed": True,
                **_expected_provenance(),
                "release_blocked": True,
                "qualification_authorized": False,
                "remote_session_directory_cleanup_claimed": False,
                "one_correctness_lease_three_independent_children": True,
                "child_count": len(case_results),
                "max_new_tokens": contract.MAX_NEW_TOKENS,
                "case_results": case_results,
                "child_transport_internal_counts_observed": False,
                "rpcmem_count_reclaimed": False,
                "invoke_count_reclaimed": False,
                "i149_installed_binding": {
                    "path": str(i149_path),
                    "raw_sha256": contract.I149_RAW_SHA256,
                    "receipt_self_sha256": contract.I149_SELF_SHA256,
                    "canonical_bytes": True,
                    "validator_passed": True,
                    "current_source_equality_validated": True,
                    "source_count": len(i149_receipt["source_files"]),
                    "source_map_sha256": i149_source_map_sha256,
                    "installed_full_cap_console_physical_executed": True,
                    "artifact_binding_equal": True,
                },
                "historical_i136_binding": {
                    "path": str(contract.I136_RECEIPT),
                    "raw_sha256": contract.I136_RAW_SHA256,
                    "receipt_self_sha256": contract.I136_SELF_SHA256,
                    "canonical_bytes": True,
                    "validator_passed": True,
                    "schema": i136.SCHEMA,
                    "historical_source_count": len(i136_receipt["source_files"]),
                    "historical_sources_current_claimed": False,
                    "oracle_results": _historical_oracles(i136_receipt),
                },
                "artifact_binding": artifact,
                "physical_environment": environment,
                "source_checkpoint_count": checkpoint_count,
                "source_files": source_hashes,
                "tokenizer": {
                    "model_id": text.GPT2_TEXT_MODEL_ID,
                    "revision": text.GPT2_TEXT_MODEL_REVISION,
                    "asset_sha256": tokenizer_hashes,
                },
                "git_tip": git_tip,
                "board_identity_sha256": board_identity,
                "board_lock_acquire_count": 1,
                "board_lease_validation_count": lease_validation_count,
                "board_lock_released": True,
                "board_lock_absent_after_release": True,
                "board_lock_token_sha256": token_sha256,
                "board_lock_acquire_ledger_sha256": acquire_ledger_sha256,
                "board_lock_release_ledger_sha256": release[
                    "release_ledger_sha256"
                ],
                "receipt_domain_sha256": "",
                "receipt_self_sha256": "",
            }
        )
        if not validate_receipt(receipt):
            _fail("receipt validation")
        serialized = _canonical(receipt)
        if not validate_receipt(json.loads(serialized)):
            _fail("canonical receipt reload")
        _publish(output, serialized)
        return output / RECEIPT_BASENAME
    finally:
        if type(lease) is dict and type(lease.get("token")) is str:
            try:
                lock_module.release(holder="A", token=lease["token"])
            except BaseException:
                pass


def main() -> int:
    if os.environ.get(ARM_ENV) != "1":
        _fail("arm environment")
    output = os.environ.get(OUTPUT_ENV)
    snapshot = os.environ.get(SNAPSHOT_ENV)
    i149_receipt = os.environ.get(I149_RECEIPT_ENV)
    required = (output, snapshot, i149_receipt)
    if not all(type(value) is str and value for value in required):
        _fail("required environment")
    print(execute_physical_once(output, snapshot, i149_receipt))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
