"""One-shot physical parent for the I147 full-capacity CLI process."""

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
from test import qualcomm_e2e_m11_i146_cli_process_physical_board_once as i146
from test import qualcomm_e2e_m11_i147_cli_full_cap_process_contract as contract


SCHEMA: Final = "qualcomm-e2e-m11-i147-cli-full-cap-board-once-v1"
STATUS: Final = "I147_CLI_FULL_CAP_PHYSICAL_PASS_RELEASE_BLOCKED"
PURPOSE: Final = "M11-I147-CLI-FULL-CAP-W1"
ARM_ENV: Final = "HELION_I147_CLI_FULL_CAP_BOARD"
OUTPUT_ENV: Final = "HELION_I147_CLI_FULL_CAP_OUTPUT"
SNAPSHOT_ENV: Final = i146.SNAPSHOT_ENV
I146_RECEIPT_ENV: Final = "HELION_I147_I146_RECEIPT"
RECEIPT_BASENAME: Final = "i147_cli_full_cap_board_receipt.json"
CHILD_TIMEOUT_SECONDS: Final = 1_800
SOURCE_FILES: Final = i146.SOURCE_FILES + (
    "test/qualcomm_e2e_m11_i147_cli_full_cap_process_contract.py",
    "test/qualcomm_e2e_m11_i147_cli_full_cap_process_physical_board_once.py",
    "test/test_qualcomm_hexagon_e2e_m11_i147_cli_full_cap_process_contract.py",
    (
        "test/test_qualcomm_hexagon_e2e_m11_i147_cli_full_cap_process_"
        "physical_board_once.py"
    ),
    "test/test_qualcomm_hexagon_e2e_m11_i147_source_seal.py",
)
I146_BINDING_FIELDS: Final = {
    "raw_sha256", "receipt_self_sha256", "current_source_equality_validated",
    "source_count", "cli_process_physical_executed", "child_exit_code",
    "stdout_size", "stdout_sha256",
}
M56_BINDING_FIELDS: Final = {
    "raw_sha256", "receipt_self_sha256", "current_source_equality_validated",
    "complete_board_text_e2e", "max_new_tokens", "generated_text_size",
    "generated_text_sha256",
}
RECEIPT_FIELDS: Final = {
    "schema", "status", "purpose", "contract_id", "qualification_scope",
    "physical_board_executed", "cli_full_cap_process_physical_executed",
    "actual_subprocess_executed", "direct_main_call_used", "shell_used",
    "runner_argument_supplied", "fallback_transport_used", "release_blocked",
    "qualification_authorized", "remote_session_directory_cleanup_claimed",
    "command", "child_cwd", "child_timeout_seconds", "child_exit_code",
    "max_new_tokens", "stdout_size", "stdout_sha256",
    "stdout_equal_m56_generated_text", "stderr_size", "stderr_sha256",
    "stderr_traceback_detected", "stderr_error_detected",
    "stdout_stderr_captured_separately", "owned_roots_before",
    "owned_roots_after", "owned_root_set_unchanged",
    "live_cli_processes_after", "live_runner_processes_after",
    "child_transport_internal_counts_observed", "rpcmem_count_reclaimed",
    "invoke_count_reclaimed", "i146_cli_process_binding",
    "m56_full_cap_stdout_binding", "source_checkpoint_count", "source_files",
    "tokenizer", "git_tip", "board_identity_sha256",
    "board_lock_acquire_count", "board_lock_released",
    "board_lock_token_sha256", "receipt_domain_sha256",
    "receipt_self_sha256",
}


class I147PhysicalParentError(RuntimeError):
    pass


def _fail(reason: str) -> NoReturn:
    raise I147PhysicalParentError(
        f"i147 full-cap CLI physical parent refused: {reason}"
    ) from None


def _canonical(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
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


def validate_i146_receipt(path: Path, repo: Path) -> dict[str, object]:
    if not path.is_absolute() or not path.is_file() or path.is_symlink():
        _fail("I146 receipt path")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != contract.I146_RAW_SHA256:
        _fail("I146 raw SHA-256")
    try:
        value = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError):
        _fail("I146 JSON")
    current = i146._source_hashes(repo)
    if (
        not i146.validate_receipt(value)
        or value["receipt_self_sha256"] != contract.I146_SELF_SHA256
        or value["cli_process_physical_executed"] is not True
        or value["child_exit_code"] != 0
        or value["stdout_size"] != 1
        or value["source_files"] != current
        or len(current) != 116
    ):
        _fail("I146 current-source validation")
    return value


def validate_m56_stdout(repo: Path) -> tuple[dict[str, object], bytes]:
    m56 = i146.i145.validate_m56_receipt(contract.M56_RECEIPT, repo)
    generated = m56["text_request"]["generated_text"].encode("utf-8")
    if (
        len(generated) != contract.EXPECTED_STDOUT_SIZE
        or hashlib.sha256(generated).hexdigest()
        != contract.EXPECTED_STDOUT_SHA256
        or m56["text_request"]["max_new_tokens"] != 122
        or m56["complete_board_text_e2e"] is not True
    ):
        _fail("M56 generated-text oracle")
    return m56, generated


@dataclass(frozen=True, slots=True)
class I147PhysicalParentSkeleton:
    schema: str
    contract_id: str
    max_new_tokens: int
    expected_stdout_size: int
    expected_stdout_sha256: str
    source_sha256s: tuple[tuple[str, str], ...]
    physical_board_executed: bool
    review_required_before_arm: bool


def build_parent_skeleton(repo: Path) -> I147PhysicalParentSkeleton:
    if not repo.is_absolute() or not repo.is_dir() or repo.is_symlink():
        _fail("repository path")
    value = I147PhysicalParentSkeleton(
        schema=SCHEMA,
        contract_id=contract.CONTRACT_ID,
        max_new_tokens=contract.MAX_NEW_TOKENS,
        expected_stdout_size=contract.EXPECTED_STDOUT_SIZE,
        expected_stdout_sha256=contract.EXPECTED_STDOUT_SHA256,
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
            type(value) is I147PhysicalParentSkeleton
            and value.schema == SCHEMA
            and value.contract_id == contract.CONTRACT_ID
            and value.max_new_tokens == 122
            and value.expected_stdout_size == 451
            and value.expected_stdout_sha256
            == contract.EXPECTED_STDOUT_SHA256
            and tuple(name for name, _digest in value.source_sha256s)
            == SOURCE_FILES
            and len(value.source_sha256s) == 121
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
    fd, temporary = tempfile.mkstemp(prefix=".i147_full_cli_", dir=directory)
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
        b"helion.qualcomm.e2e.m11.i147.full-cli.receipt.domain.v1\0"
        + _canonical(value)
    ).hexdigest()
    sealed["receipt_self_sha256"] = hashlib.sha256(
        b"helion.qualcomm.e2e.m11.i147.full-cli.receipt.self.v1\0"
        + _canonical(sealed)
    ).hexdigest()
    return sealed


def _validate_payload(value: dict[str, object]) -> bool:
    try:
        i146_binding = value["i146_cli_process_binding"]
        m56 = value["m56_full_cap_stdout_binding"]
        snapshot = Path(value["command"][4])
        return bool(
            set(value) == RECEIPT_FIELDS
            and value["schema"] == SCHEMA
            and value["status"] == STATUS
            and value["purpose"] == PURPOSE
            and value["contract_id"] == contract.CONTRACT_ID
            and value["qualification_scope"] == contract.QUALIFICATION_SCOPE
            and value["physical_board_executed"] is True
            and value["cli_full_cap_process_physical_executed"] is True
            and value["actual_subprocess_executed"] is True
            and value["direct_main_call_used"] is False
            and value["shell_used"] is False
            and value["runner_argument_supplied"] is False
            and value["fallback_transport_used"] is False
            and value["release_blocked"] is True
            and value["qualification_authorized"] is False
            and value["remote_session_directory_cleanup_claimed"] is False
            and value["command"] == list(contract.cli_argv(snapshot))
            and snapshot.is_absolute()
            and value["child_cwd"] == str(Path(__file__).resolve().parents[1])
            and value["child_timeout_seconds"] == CHILD_TIMEOUT_SECONDS
            and value["child_exit_code"] == 0
            and value["max_new_tokens"] == 122
            and value["stdout_size"] == contract.EXPECTED_STDOUT_SIZE
            and value["stdout_sha256"] == contract.EXPECTED_STDOUT_SHA256
            and value["stdout_equal_m56_generated_text"] is True
            and type(value["stderr_size"]) is int
            and value["stderr_size"] >= 0
            and _is_sha256(value["stderr_sha256"])
            and value["stderr_traceback_detected"] is False
            and value["stderr_error_detected"] is False
            and value["stdout_stderr_captured_separately"] is True
            and value["owned_roots_before"] == value["owned_roots_after"]
            and value["owned_roots_before"]
            == sorted(set(value["owned_roots_before"]))
            and all(
                Path(item).parent == Path("/tmp")
                and Path(item).name.startswith("helion_qapi_")
                for item in value["owned_roots_before"]
            )
            and value["owned_root_set_unchanged"] is True
            and value["live_cli_processes_after"] == []
            and value["live_runner_processes_after"] == []
            and value["child_transport_internal_counts_observed"] is False
            and value["rpcmem_count_reclaimed"] is False
            and value["invoke_count_reclaimed"] is False
            and set(i146_binding) == I146_BINDING_FIELDS
            and i146_binding["raw_sha256"] == contract.I146_RAW_SHA256
            and i146_binding["receipt_self_sha256"]
            == contract.I146_SELF_SHA256
            and i146_binding["current_source_equality_validated"] is True
            and i146_binding["source_count"] == 116
            and i146_binding["cli_process_physical_executed"] is True
            and i146_binding["child_exit_code"] == 0
            and i146_binding["stdout_size"] == 1
            and i146_binding["stdout_sha256"]
            == hashlib.sha256(b"\n").hexdigest()
            and set(m56) == M56_BINDING_FIELDS
            and m56["raw_sha256"] == i146.i145.contract.M56_RECEIPT_SHA256
            and m56["receipt_self_sha256"]
            == i146.i145.contract.M56_RECEIPT_SELF_SHA256
            and m56["current_source_equality_validated"] is True
            and m56["complete_board_text_e2e"] is True
            and m56["max_new_tokens"] == 122
            and m56["generated_text_size"] == 451
            and m56["generated_text_sha256"]
            == contract.EXPECTED_STDOUT_SHA256
            and value["source_checkpoint_count"] == 3
            and set(value["source_files"]) == set(SOURCE_FILES)
            and len(value["source_files"]) == 121
            and all(_is_sha256(item) for item in value["source_files"].values())
            and value["tokenizer"] == {
                "model_id": text.GPT2_TEXT_MODEL_ID,
                "revision": text.GPT2_TEXT_MODEL_REVISION,
                "asset_sha256": dict(text.GPT2_TEXT_ASSET_SHA256),
            }
            and type(value["git_tip"]) is str
            and len(value["git_tip"]) == 40
            and set(value["git_tip"]) <= set("0123456789abcdef")
            and _is_sha256(value["board_identity_sha256"])
            and value["board_lock_acquire_count"] == 1
            and value["board_lock_released"] is True
            and _is_sha256(value["board_lock_token_sha256"])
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
            b"helion.qualcomm.e2e.m11.i147.full-cli.receipt.domain.v1\0"
            + _canonical(unsigned)
        ).hexdigest()
        with_domain = dict(unsigned)
        with_domain["receipt_domain_sha256"] = expected_domain
        expected_self = hashlib.sha256(
            b"helion.qualcomm.e2e.m11.i147.full-cli.receipt.self.v1\0"
            + _canonical(with_domain)
        ).hexdigest()
        return domain == expected_domain and self_digest == expected_self
    except BaseException:
        return False


def execute_physical_once(
    output_directory: str,
    snapshot_directory: str,
    i146_receipt_path: str,
) -> Path:
    output = _preflight_output(output_directory)
    snapshot = Path(snapshot_directory)
    repo = Path(__file__).resolve().parents[1]
    if not snapshot.is_absolute() or not snapshot.is_dir() or snapshot.is_symlink():
        _fail("snapshot directory")
    python = Path(contract.PYTHON)
    if not python.is_file() or not os.access(python, os.X_OK):
        _fail("exact Python interpreter")
    source_hashes = _source_hashes(repo)
    i146_path = Path(i146_receipt_path)
    i146_receipt = validate_i146_receipt(i146_path, repo)
    m56, expected_stdout = validate_m56_stdout(repo)
    host_base = i146.i145.i143.i141.i140.base.i135_parent
    tokenizer_hashes = host_base.i133_parent._tokenizer_hashes(snapshot)
    if tokenizer_hashes != dict(text.GPT2_TEXT_ASSET_SHA256):
        _fail("tokenizer assets")
    git_tip = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

    from helion._compiler.qualcomm.device import hexagon_cross as hx
    from helion._compiler.qualcomm.device import hexagon_runner as hr
    from helion._compiler.qualcomm.hexagon_device import DeviceConfig

    cfg = DeviceConfig.from_env()
    cross = hx.CrossToolchain.from_env()
    ndk = hr.NdkToolchain.from_env()
    lock_module = host_base.r0._load_lock_module()
    cache_capacity = os.environ.get("HELION_HEXAGON_WEIGHT_CACHE_BYTES")
    try:
        cache_capacity_value = int(cache_capacity or "")
    except ValueError:
        _fail("weight-cache environment")
    if (
        cfg.device != lock_module.BOARD_DEVICE
        or cfg.adb != host_base.engineering.ADB_PATH
        or cfg.sdk_root != host_base.engineering.SDK_PATH
        or cfg.remote_dir != host_base.engineering.REMOTE_DIRECTORY
        or str(cross.sdk_root) != host_base.engineering.SDK_PATH
        or str(ndk.root) != host_base.engineering.NDK_PATH
        or cross.dsp_arch != host_base.r0.HEXAGON_DSP_ARCH
        or cache_capacity_value != host_base.engineering.WEIGHT_CACHE_BYTES
    ):
        _fail("physical environment preflight")

    child_env = os.environ.copy()
    child_env["PYTHONPATH"] = str(repo)
    child_env["PYTHONDONTWRITEBYTECODE"] = "1"
    argv = contract.cli_argv(snapshot)

    def checkpoint() -> None:
        if (
            _source_hashes(repo) != source_hashes
            or host_base.i133_parent._tokenizer_hashes(snapshot)
            != tokenizer_hashes
            or hashlib.sha256(i146_path.read_bytes()).hexdigest()
            != contract.I146_RAW_SHA256
            or hashlib.sha256(contract.M56_RECEIPT.read_bytes()).hexdigest()
            != i146.i145.contract.M56_RECEIPT_SHA256
        ):
            _fail("source/tokenizer/I146/M56 checkpoint")

    lease = None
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

        def validate_lease() -> None:
            if (
                type(lease) is not dict
                or lease.get("holder") != "A"
                or lease.get("purpose") != PURPOSE
                or lease.get("measurement_kind") != "correctness"
                or lease.get("git_tip") != git_tip
                or lease.get("pid") != os.getpid()
                or type(lease.get("token")) is not str
                or not lease["token"]
            ):
                _fail("board lease")

        validate_lease()
        board_identity = host_base.i126_actual._read_board_identity(cfg)
        roots_before = i146._owned_roots()
        completed = subprocess.run(
            list(argv),
            cwd=repo,
            env=child_env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            shell=False,
            timeout=CHILD_TIMEOUT_SECONDS,
        )
        roots_after = i146._owned_roots()
        cli_processes, runner_processes = i146._live_processes()
        stderr_traceback, stderr_error = i146._stderr_fatal_markers(
            completed.stderr
        )
        validate_lease()
        checkpoint()
        if (
            completed.returncode != 0
            or completed.stdout != expected_stdout
            or stderr_traceback
            or stderr_error
            or roots_after != roots_before
            or cli_processes
            or runner_processes
        ):
            _fail("full-cap CLI process result or cleanup")
        token_sha = hashlib.sha256(lease["token"].encode()).hexdigest()
        lock_module.release(holder="A", token=lease["token"])
        lease = None
        checkpoint()
        if lock_module.LOCK_PATH.exists():
            _fail("board lock release")

        receipt = _seal_receipt({
            "schema": SCHEMA,
            "status": STATUS,
            "purpose": PURPOSE,
            "contract_id": contract.CONTRACT_ID,
            "qualification_scope": contract.QUALIFICATION_SCOPE,
            "physical_board_executed": True,
            "cli_full_cap_process_physical_executed": True,
            "actual_subprocess_executed": True,
            "direct_main_call_used": False,
            "shell_used": False,
            "runner_argument_supplied": False,
            "fallback_transport_used": False,
            "release_blocked": True,
            "qualification_authorized": False,
            "remote_session_directory_cleanup_claimed": False,
            "command": list(argv),
            "child_cwd": str(repo),
            "child_timeout_seconds": CHILD_TIMEOUT_SECONDS,
            "child_exit_code": completed.returncode,
            "max_new_tokens": contract.MAX_NEW_TOKENS,
            "stdout_size": len(completed.stdout),
            "stdout_sha256": hashlib.sha256(completed.stdout).hexdigest(),
            "stdout_equal_m56_generated_text": True,
            "stderr_size": len(completed.stderr),
            "stderr_sha256": hashlib.sha256(completed.stderr).hexdigest(),
            "stderr_traceback_detected": stderr_traceback,
            "stderr_error_detected": stderr_error,
            "stdout_stderr_captured_separately": True,
            "owned_roots_before": list(roots_before),
            "owned_roots_after": list(roots_after),
            "owned_root_set_unchanged": True,
            "live_cli_processes_after": list(cli_processes),
            "live_runner_processes_after": list(runner_processes),
            "child_transport_internal_counts_observed": False,
            "rpcmem_count_reclaimed": False,
            "invoke_count_reclaimed": False,
            "i146_cli_process_binding": {
                "raw_sha256": contract.I146_RAW_SHA256,
                "receipt_self_sha256": contract.I146_SELF_SHA256,
                "current_source_equality_validated": True,
                "source_count": 116,
                "cli_process_physical_executed": True,
                "child_exit_code": i146_receipt["child_exit_code"],
                "stdout_size": i146_receipt["stdout_size"],
                "stdout_sha256": i146_receipt["stdout_sha256"],
            },
            "m56_full_cap_stdout_binding": {
                "raw_sha256": i146.i145.contract.M56_RECEIPT_SHA256,
                "receipt_self_sha256": (
                    i146.i145.contract.M56_RECEIPT_SELF_SHA256
                ),
                "current_source_equality_validated": True,
                "complete_board_text_e2e": True,
                "max_new_tokens": m56["text_request"]["max_new_tokens"],
                "generated_text_size": len(expected_stdout),
                "generated_text_sha256": hashlib.sha256(
                    expected_stdout
                ).hexdigest(),
            },
            "source_checkpoint_count": 3,
            "source_files": source_hashes,
            "tokenizer": {
                "model_id": text.GPT2_TEXT_MODEL_ID,
                "revision": text.GPT2_TEXT_MODEL_REVISION,
                "asset_sha256": tokenizer_hashes,
            },
            "git_tip": git_tip,
            "board_identity_sha256": board_identity,
            "board_lock_acquire_count": 1,
            "board_lock_released": True,
            "board_lock_token_sha256": token_sha,
            "receipt_domain_sha256": "",
            "receipt_self_sha256": "",
        })
        if not validate_receipt(receipt):
            _fail("receipt validation")
        serialized = _canonical(receipt)
        if not validate_receipt(json.loads(serialized)):
            _fail("receipt reload")
        _publish(output, serialized)
        return output / RECEIPT_BASENAME
    finally:
        if lease is not None and type(lease.get("token")) is str:
            try:
                lock_module.release(holder="A", token=lease["token"])
            except BaseException:
                pass


def main() -> int:
    if os.environ.get(ARM_ENV) != "1":
        _fail("arm environment")
    output = os.environ.get(OUTPUT_ENV)
    snapshot = os.environ.get(SNAPSHOT_ENV)
    i146_receipt = os.environ.get(I146_RECEIPT_ENV)
    if not all(
        type(value) is str and value
        for value in (output, snapshot, i146_receipt)
    ):
        _fail("required environment")
    print(execute_physical_once(output, snapshot, i146_receipt))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

