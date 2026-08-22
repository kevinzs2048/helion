"""One-shot physical parent for the packaged I146 CLI process boundary."""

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
from test import qualcomm_e2e_m11_i145_application_entry_physical_board_once as i145
from test import qualcomm_e2e_m11_i146_cli_process_contract as contract


SCHEMA: Final = "qualcomm-e2e-m11-i146-cli-process-board-once-v1"
STATUS: Final = "I146_CLI_PROCESS_PHYSICAL_PASS_RELEASE_BLOCKED"
PURPOSE: Final = "M11-I146-CLI-PROCESS-W1"
ARM_ENV: Final = "HELION_I146_CLI_PROCESS_BOARD"
OUTPUT_ENV: Final = "HELION_I146_CLI_PROCESS_OUTPUT"
SNAPSHOT_ENV: Final = i145.SNAPSHOT_ENV
M58_RECEIPT_ENV: Final = "HELION_I146_M58_RECEIPT"
RECEIPT_BASENAME: Final = "i146_cli_process_board_receipt.json"
CHILD_TIMEOUT_SECONDS: Final = 1_800
SOURCE_FILES: Final = i145.SOURCE_FILES + (
    "test/qualcomm_e2e_m11_i146_cli_process_contract.py",
    "test/qualcomm_e2e_m11_i146_cli_process_physical_board_once.py",
    "test/test_qualcomm_hexagon_e2e_m11_i146_cli_process_contract.py",
    (
        "test/test_qualcomm_hexagon_e2e_m11_i146_cli_process_"
        "physical_board_once.py"
    ),
    "test/test_qualcomm_hexagon_e2e_m11_i146_source_seal.py",
)
M58_BINDING_FIELDS: Final = {
    "raw_sha256", "receipt_self_sha256", "current_source_equality_validated",
    "source_count", "public_facade_physical_executed",
    "cli_physical_executed", "m56_raw_sha256", "m56_receipt_self_sha256",
}
RECEIPT_FIELDS: Final = {
    "schema", "status", "purpose", "contract_id", "qualification_scope",
    "physical_board_executed", "cli_process_physical_executed",
    "actual_subprocess_executed", "direct_main_call_used", "shell_used",
    "runner_argument_supplied", "fallback_transport_used", "release_blocked",
    "qualification_authorized", "remote_session_directory_cleanup_claimed",
    "command", "child_cwd", "child_timeout_seconds", "child_exit_code",
    "stdout_size", "stdout_sha256", "stdout_hex", "stderr_size",
    "stderr_sha256", "stderr_traceback_detected", "stderr_error_detected",
    "stdout_stderr_captured_separately", "owned_roots_before",
    "owned_roots_after", "owned_root_set_unchanged",
    "live_cli_processes_after", "live_runner_processes_after",
    "child_transport_internal_counts_observed", "rpcmem_count_reclaimed",
    "invoke_count_reclaimed", "m58_application_binding",
    "source_checkpoint_count", "source_files", "tokenizer", "git_tip",
    "board_identity_sha256", "board_lock_acquire_count",
    "board_lock_released", "board_lock_token_sha256",
    "receipt_domain_sha256", "receipt_self_sha256",
}


class I146PhysicalParentError(RuntimeError):
    pass


def _fail(reason: str) -> NoReturn:
    raise I146PhysicalParentError(
        f"i146 CLI process physical parent refused: {reason}"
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


def validate_m58_receipt(path: Path, repo: Path) -> dict[str, object]:
    if not path.is_absolute() or not path.is_file() or path.is_symlink():
        _fail("M58 receipt path")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != contract.M58_RAW_SHA256:
        _fail("M58 raw SHA-256")
    try:
        value = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError):
        _fail("M58 JSON")
    current = i145._source_hashes(repo)
    if (
        not i145.validate_receipt(value)
        or value["receipt_self_sha256"] != contract.M58_SELF_SHA256
        or value["status"] != i145.STATUS
        or value["public_facade_physical_executed"] is not True
        or value["cli_physical_executed"] is not False
        or value["source_files"] != current
        or len(current) != 111
    ):
        _fail("M58 current-source validation")
    return value


@dataclass(frozen=True, slots=True)
class I146PhysicalParentSkeleton:
    schema: str
    contract_id: str
    python: str
    cli_module: str
    source_sha256s: tuple[tuple[str, str], ...]
    physical_board_executed: bool
    review_required_before_arm: bool


def build_parent_skeleton(repo: Path) -> I146PhysicalParentSkeleton:
    if not repo.is_absolute() or not repo.is_dir() or repo.is_symlink():
        _fail("repository path")
    value = I146PhysicalParentSkeleton(
        schema=SCHEMA,
        contract_id=contract.CONTRACT_ID,
        python=contract.PYTHON,
        cli_module=contract.CLI_MODULE,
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
            type(value) is I146PhysicalParentSkeleton
            and value.schema == SCHEMA
            and value.contract_id == contract.CONTRACT_ID
            and value.python == contract.PYTHON
            and value.cli_module == contract.CLI_MODULE
            and tuple(name for name, _digest in value.source_sha256s)
            == SOURCE_FILES
            and len(value.source_sha256s) == 116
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
    fd, temporary = tempfile.mkstemp(prefix=".i146_cli_", dir=directory)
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
        b"helion.qualcomm.e2e.m11.i146.cli.receipt.domain.v1\0"
        + _canonical(value)
    ).hexdigest()
    sealed["receipt_self_sha256"] = hashlib.sha256(
        b"helion.qualcomm.e2e.m11.i146.cli.receipt.self.v1\0"
        + _canonical(sealed)
    ).hexdigest()
    return sealed


def _owned_roots() -> tuple[str, ...]:
    try:
        names = tuple(
            sorted(
                entry.name
                for entry in os.scandir("/tmp")
                if entry.name.startswith("helion_qapi_")
            )
        )
    except OSError:
        _fail("owned-root inventory")
    return tuple(f"/tmp/{name}" for name in names)


def _live_processes() -> tuple[tuple[int, str], tuple[int, str]]:
    cli = []
    runners = []
    try:
        entries = tuple(os.scandir("/proc"))
    except OSError:
        _fail("process inventory")
    for entry in entries:
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue
        process = Path(entry.path)
        try:
            if process.stat().st_uid != os.getuid():
                continue
            raw = (process / "cmdline").read_bytes()
        except FileNotFoundError:
            continue
        except OSError:
            _fail("process cmdline inventory")
        argv = tuple(
            part.decode("utf-8", "surrogateescape")
            for part in raw.split(b"\0")
            if part
        )
        digest = hashlib.sha256(raw).hexdigest()
        pid = int(entry.name)
        if contract.CLI_MODULE in argv:
            cli.append((pid, digest))
        if any("helion_runner" in part for part in argv):
            runners.append((pid, digest))
    return tuple(sorted(cli)), tuple(sorted(runners))


def _stderr_fatal_markers(stderr: bytes) -> tuple[bool, bool]:
    return (
        b"Traceback (most recent call last)" in stderr,
        b"qualcomm-gpt2:" in stderr,
    )


def _validate_payload(value: dict[str, object]) -> bool:
    try:
        m58 = value["m58_application_binding"]
        snapshot = Path(value["command"][4])
        return bool(
            set(value) == RECEIPT_FIELDS
            and value["schema"] == SCHEMA
            and value["status"] == STATUS
            and value["purpose"] == PURPOSE
            and value["contract_id"] == contract.CONTRACT_ID
            and value["qualification_scope"] == contract.QUALIFICATION_SCOPE
            and value["physical_board_executed"] is True
            and value["cli_process_physical_executed"] is True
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
            and value["stdout_size"] == 1
            and value["stdout_sha256"] == hashlib.sha256(b"\n").hexdigest()
            and value["stdout_hex"] == "0a"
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
            and set(m58) == M58_BINDING_FIELDS
            and m58["raw_sha256"] == contract.M58_RAW_SHA256
            and m58["receipt_self_sha256"] == contract.M58_SELF_SHA256
            and m58["current_source_equality_validated"] is True
            and m58["source_count"] == 111
            and m58["public_facade_physical_executed"] is True
            and m58["cli_physical_executed"] is False
            and m58["m56_raw_sha256"] == i145.contract.M56_RECEIPT_SHA256
            and m58["m56_receipt_self_sha256"]
            == i145.contract.M56_RECEIPT_SELF_SHA256
            and value["source_checkpoint_count"] == 3
            and set(value["source_files"]) == set(SOURCE_FILES)
            and len(value["source_files"]) == 116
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
            b"helion.qualcomm.e2e.m11.i146.cli.receipt.domain.v1\0"
            + _canonical(unsigned)
        ).hexdigest()
        with_domain = dict(unsigned)
        with_domain["receipt_domain_sha256"] = expected_domain
        expected_self = hashlib.sha256(
            b"helion.qualcomm.e2e.m11.i146.cli.receipt.self.v1\0"
            + _canonical(with_domain)
        ).hexdigest()
        return domain == expected_domain and self_digest == expected_self
    except BaseException:
        return False


def execute_physical_once(
    output_directory: str,
    snapshot_directory: str,
    m58_receipt_path: str,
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
    m58_path = Path(m58_receipt_path)
    m58 = validate_m58_receipt(m58_path, repo)
    host_base = i145.i143.i141.i140.base.i135_parent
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
            or hashlib.sha256(m58_path.read_bytes()).hexdigest()
            != contract.M58_RAW_SHA256
        ):
            _fail("source/tokenizer/M58 checkpoint")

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
        roots_before = _owned_roots()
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
        roots_after = _owned_roots()
        cli_processes, runner_processes = _live_processes()
        stderr_traceback, stderr_error = _stderr_fatal_markers(completed.stderr)
        validate_lease()
        checkpoint()
        if (
            completed.returncode != 0
            or completed.stdout != contract.EXPECTED_STDOUT
            or stderr_traceback
            or stderr_error
            or roots_after != roots_before
            or cli_processes
            or runner_processes
        ):
            _fail("CLI process result or cleanup")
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
            "cli_process_physical_executed": True,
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
            "stdout_size": len(completed.stdout),
            "stdout_sha256": hashlib.sha256(completed.stdout).hexdigest(),
            "stdout_hex": completed.stdout.hex(),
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
            "m58_application_binding": {
                "raw_sha256": contract.M58_RAW_SHA256,
                "receipt_self_sha256": contract.M58_SELF_SHA256,
                "current_source_equality_validated": True,
                "source_count": 111,
                "public_facade_physical_executed": True,
                "cli_physical_executed": False,
                "m56_raw_sha256": i145.contract.M56_RECEIPT_SHA256,
                "m56_receipt_self_sha256": (
                    i145.contract.M56_RECEIPT_SELF_SHA256
                ),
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
    m58 = os.environ.get(M58_RECEIPT_ENV)
    if not all(type(value) is str and value for value in (output, snapshot, m58)):
        _fail("required environment")
    print(execute_physical_once(output, snapshot, m58))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
