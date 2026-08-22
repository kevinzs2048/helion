"""One-shot physical UTF-8 matrix for the I155/I156 fresh exact-46 venv."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
from typing import NoReturn

from test import qualcomm_e2e_m11_i150_installed_utf8_matrix_contract as matrix
from test import (
    qualcomm_e2e_m11_i150_installed_utf8_matrix_physical_board_once as old,
)
from test import qualcomm_e2e_m11_i156_host_install_origin_contract as host


CONTRACT_ID = "helion.qualcomm.e2e.m11.i157.fresh-exact46-physical.v1"
SCHEMA = 1
STATUS = "I157_FRESH_EXACT46_UTF8_PHYSICAL_PASS_RELEASE_BLOCKED"
PURPOSE = "M11-I157-FRESH-EXACT46-UTF8-W1"
ARM_ENV = "HELION_I157_FRESH_EXACT46_BOARD"
SNAPSHOT_ENV = "HELION_I133_GPT2_SNAPSHOT"
OUTPUT_ENV = "HELION_I157_PHYSICAL_OUTPUT"
BOARD_DEVICE = "192.168.31.249:5555"
BOARD_IDENTITY_SHA256 = (
    "18f9a858a7f6e2bedc49a4a0ecccefd11b24192b827325f195aa1e9108d95303"
)
HOST_RECEIPT_RAW_SHA256 = (
    "55a2b4e511c94c02e71506fc448a34abeab7d92601313596f8bd2d799a7635d1"
)
HOST_RECEIPT_SELF_SHA256 = (
    "3415bb2c745a029ab2cfedf6c4877776a9a58963a6161a6e13300d0dae1aca07"
)
DEFAULT_OUTPUT = Path("/home/kevin/.helion/i157-physical-evidence-1")
RECEIPT_NAME = "i157_physical_receipt.json"
CHILD_TIMEOUT_SECONDS = 1_800
SOURCE_PATHS = (
    host.I154_PRODUCTION,
    host.I154_TEST,
    host.I155_PRODUCTION,
    host.I155_TEST,
    host.I156_PRODUCTION,
    host.I156_TEST,
    Path("test/qualcomm_e2e_m11_i157_fresh_exact46_physical_board_once.py"),
    Path(
        "test/test_qualcomm_hexagon_e2e_m11_i157_fresh_exact46_"
        "physical_board_once.py"
    ),
)
FILE_BINDING_FIELDS = {"name", "sha256", "size"}
CASE_RESULT_FIELDS = {
    "command",
    "exit_code",
    "max_new_tokens",
    "name",
    "owned_roots_after",
    "owned_roots_before",
    "prompt",
    "stderr",
    "stderr_error_detected",
    "stderr_traceback_detected",
    "stdout",
    "stdout_equal_expected",
    "stdout_hex",
}
PREBOARD_FIELDS = {
    "board_contacted",
    "commands",
    "console_sha256",
    "contract_id",
    "device",
    "explicit_go_required",
    "host_receipt_raw_sha256",
    "host_receipt_self_sha256",
    "install_plan_sha256",
    "physical_board_executed",
    "physical_environment",
    "physical_tooling",
    "source_files",
    "tokenizer_hashes",
}
RECEIPT_FIELDS = {
    "actual_subprocess_executed",
    "board_identity_sha256",
    "board_lock_absent_after_release",
    "board_lock_acquire_count",
    "board_lock_acquire_ledger_sha256",
    "board_lock_release_ledger_sha256",
    "board_lock_released",
    "board_lock_token_sha256",
    "board_lock_validation_count",
    "case_results",
    "child_count",
    "console_sha256",
    "contract_id",
    "device",
    "git_tip",
    "host_known_limitations",
    "host_receipt_raw_sha256",
    "host_receipt_self_sha256",
    "install_plan_sha256",
    "output_device",
    "output_inode",
    "output_path",
    "physical_board_executed",
    "physical_environment",
    "physical_tooling",
    "preboard_evidence",
    "preboard_file",
    "purpose",
    "qualification_authorized",
    "receipt_domain_sha256",
    "receipt_self_sha256",
    "release_blocked",
    "schema",
    "source_files",
    "status",
    "tokenizer_assets",
}


class I157PhysicalError(RuntimeError):
    """A fail-closed I157 physical-run refusal."""


def _fail(reason: str) -> NoReturn:
    raise I157PhysicalError(f"i157 physical refused: {reason}") from None


def _canonical(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _is_sha256(value: object) -> bool:
    return bool(
        type(value) is str
        and len(value) == 64
        and set(value) <= set("0123456789abcdef")
    )


def _sha256(path: Path) -> str:
    if not path.is_file() or path.is_symlink():
        _fail("source path")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tool_file_evidence(prefix: str, path: Path) -> dict[str, object]:
    try:
        logical = os.lstat(path)
        if not (stat.S_ISREG(logical.st_mode) or stat.S_ISLNK(logical.st_mode)):
            _fail("physical tooling type")
        link_target = os.readlink(path) if stat.S_ISLNK(logical.st_mode) else ""
        resolved = path.resolve(strict=True)
        descriptor = os.open(
            resolved,
            os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW,
        )
    except OSError:
        _fail("physical tooling file")
    try:
        before = os.fstat(descriptor)
        if (
            not stat.S_ISREG(before.st_mode)
            or before.st_uid != os.getuid()
            or stat.S_IMODE(before.st_mode) & 0o111 == 0
        ):
            _fail("physical tooling identity")
        digest = hashlib.sha256()
        while True:
            block = os.read(descriptor, 1024 * 1024)
            if not block:
                break
            digest.update(block)
        after = os.fstat(descriptor)
        named = os.stat(path, follow_symlinks=True)
    finally:
        os.close(descriptor)
    state = lambda value: (
        value.st_dev,
        value.st_ino,
        value.st_uid,
        value.st_gid,
        stat.S_IMODE(value.st_mode),
        value.st_nlink,
        value.st_size,
        value.st_ctime_ns,
        value.st_mtime_ns,
    )
    if state(before) != state(after) or state(before) != state(named):
        _fail("physical tooling changed")
    return {
        f"{prefix}_ctime_ns": before.st_ctime_ns,
        f"{prefix}_device": before.st_dev,
        f"{prefix}_gid": before.st_gid,
        f"{prefix}_inode": before.st_ino,
        f"{prefix}_link_target": link_target,
        f"{prefix}_mode": stat.S_IMODE(before.st_mode),
        f"{prefix}_mtime_ns": before.st_mtime_ns,
        f"{prefix}_nlink": before.st_nlink,
        f"{prefix}_path": str(path),
        f"{prefix}_resolved_path": str(resolved),
        f"{prefix}_sha256": digest.hexdigest(),
        f"{prefix}_size": before.st_size,
        f"{prefix}_uid": before.st_uid,
    }


def _physical_tooling() -> tuple[tuple[str, object], ...]:
    from helion._compiler.qualcomm.device.hexagon_cross import CrossToolchain
    from helion._compiler.qualcomm.device.hexagon_runner import NdkToolchain

    try:
        cross = CrossToolchain.from_env()
        ndk = NdkToolchain.from_env()
        paths = {
            "adb": Path(os.environ["HELION_HEXAGON_ADB"]),
            "hexagon_clang": cross.clang,
            "hexagon_clangxx": cross.clangxx,
            "hexagon_link": cross.clang.with_name("hexagon-link"),
            "ndk_cc": ndk.cc,
            "ndk_clang": ndk.cc.parent / "clang",
            "ndk_cxx": ndk.cxx,
            "ndk_lld": ndk.cc.parent / "ld.lld",
        }
        if any(path is None for path in paths.values()):
            _fail("physical tooling paths")
        evidence: dict[str, object] = {
            "hexagon_version": cross.version,
            "ndk_version": ndk.version,
        }
        for prefix, path in paths.items():
            evidence.update(_tool_file_evidence(prefix, Path(path)))
    except Exception:
        _fail("physical tooling evidence")
    return tuple(sorted(evidence.items()))


def _source_files(repo: Path) -> dict[str, str]:
    return {str(path): _sha256(repo / path) for path in SOURCE_PATHS}


def _host_receipt(repo: Path) -> tuple[bytes, dict[str, object]]:
    try:
        raw = host.HOST_RECEIPT.read_bytes()
        value = json.loads(raw)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        _fail("host receipt bytes")
    if (
        hashlib.sha256(raw).hexdigest() != HOST_RECEIPT_RAW_SHA256
        or value.get("receipt_self_sha256") != HOST_RECEIPT_SELF_SHA256
        or raw != host.host_receipt_bytes(value)
        or not host.validate_host_receipt_current(value, repo)
    ):
        _fail("host receipt binding")
    return raw, value


def _tokenizer_hashes(snapshot: Path) -> dict[str, str]:
    base = old.i149.i148.i147.i146.i145.i143.i141.i140.base.i135_parent
    observed = base.i133_parent._tokenizer_hashes(snapshot)
    expected = dict(old.text.GPT2_TEXT_ASSET_SHA256)
    if observed != expected:
        _fail("tokenizer assets")
    return observed


def console_argv(
    snapshot: Path,
    case: matrix.InstalledUtf8Case,
) -> tuple[str, ...]:
    return (
        str(host.TARGET / "bin/helion-qualcomm-gpt2"),
        "--snapshot",
        str(snapshot),
        "--prompt",
        case.prompt,
        "--max-new-tokens",
        str(matrix.MAX_NEW_TOKENS),
    )


def _console_sha256(repo: Path) -> str:
    plan = host.reconstruct_installed_plan(repo)
    expected = next(
        item
        for item in plan.console_scripts
        if item.name == "helion-qualcomm-gpt2"
    )
    path = host.TARGET / "bin/helion-qualcomm-gpt2"
    try:
        observed = os.lstat(path)
        raw = path.read_bytes()
    except OSError:
        _fail("installed console")
    if (
        not stat.S_ISREG(observed.st_mode)
        or stat.S_IMODE(observed.st_mode) != 0o755
        or observed.st_uid != os.getuid()
        or observed.st_nlink != 1
        or raw != expected.payload
    ):
        _fail("installed console binding")
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True, slots=True)
class PreboardEvidence:
    contract_id: str
    device: str
    host_receipt_raw_sha256: str
    host_receipt_self_sha256: str
    install_plan_sha256: str
    console_sha256: str
    tokenizer_hashes: tuple[tuple[str, str], ...]
    commands: tuple[tuple[str, ...], ...]
    source_files: tuple[tuple[str, str], ...]
    physical_environment: tuple[tuple[str, object], ...]
    physical_tooling: tuple[tuple[str, object], ...]
    board_contacted: bool
    physical_board_executed: bool
    explicit_go_required: bool


def _validated_physical_environment(
    snapshot: Path,
) -> tuple[object, dict[str, object]]:
    try:
        cfg, environment = old._physical_environment(snapshot)
    except Exception:
        _fail("physical environment")
    if type(environment) is not dict or environment.get("device") != BOARD_DEVICE:
        _fail("physical environment")
    return cfg, environment


def build_preboard_evidence(
    repo: Path,
    snapshot: Path,
) -> PreboardEvidence:
    if (
        not repo.is_absolute()
        or not repo.is_dir()
        or repo.is_symlink()
        or not snapshot.is_absolute()
        or not snapshot.is_dir()
        or snapshot.is_symlink()
    ):
        _fail("preboard paths")
    _host_receipt(repo)
    result = host.verify_installed_target(repo)
    console_sha256 = _console_sha256(repo)
    tokenizer = _tokenizer_hashes(snapshot)
    _, environment = _validated_physical_environment(snapshot)
    tooling = _physical_tooling()
    base = old.i149.i148.i147.i146.i145.i143.i141.i140.base.i135_parent
    lock = base.r0._load_lock_module()
    if lock.LOCK_PATH.exists():
        _fail("preexisting board lock")
    adb = Path(base.engineering.ADB_PATH)
    if (
        not adb.is_file()
        or not os.access(adb, os.X_OK)
        or not Path(base.engineering.SDK_PATH).is_dir()
        or not Path(base.engineering.NDK_PATH).is_dir()
    ):
        _fail("physical tooling")
    value = PreboardEvidence(
        CONTRACT_ID,
        BOARD_DEVICE,
        HOST_RECEIPT_RAW_SHA256,
        HOST_RECEIPT_SELF_SHA256,
        result.plan_sha256,
        console_sha256,
        tuple(sorted(tokenizer.items())),
        tuple(console_argv(snapshot, case) for case in matrix.CASES),
        tuple(_source_files(repo).items()),
        tuple(sorted(environment.items())),
        tooling,
        False,
        False,
        True,
    )
    if (
        value.install_plan_sha256 != host.INSTALL_PLAN_SHA256
        or len(value.commands) != 3
        or any(len(command) != 7 for command in value.commands)
        or value.board_contacted is not False
        or value.physical_board_executed is not False
        or value.explicit_go_required is not True
    ):
        _fail("preboard evidence")
    return value


def _create_output(path: Path, repo: Path) -> tuple[int, int, int]:
    if (
        not path.is_absolute()
        or path != DEFAULT_OUTPUT
        or path.parent != host.TARGET.parent
        or path == host.TARGET
        or path == host.EVIDENCE
        or path == host.HOST_EVIDENCE
    ):
        _fail("output path")
    try:
        path.relative_to(repo)
    except ValueError:
        pass
    else:
        _fail("output inside repository")
    parent_fd = os.open(
        path.parent,
        os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW,
    )
    output_fd = -1
    try:
        try:
            os.stat(path.name, dir_fd=parent_fd, follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            _fail("output requires absent")
        os.mkdir(path.name, 0o700, dir_fd=parent_fd)
        os.fsync(parent_fd)
        output_fd = os.open(
            path.name,
            os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW,
            dir_fd=parent_fd,
        )
        os.fchmod(output_fd, 0o700)
        observed = os.fstat(output_fd)
        if (
            observed.st_uid != os.getuid()
            or stat.S_IMODE(observed.st_mode) != 0o700
        ):
            _fail("output identity")
        result = output_fd, observed.st_dev, observed.st_ino
        output_fd = -1
        return result
    finally:
        if output_fd >= 0:
            os.close(output_fd)
        os.close(parent_fd)


def _write_once(directory_fd: int, name: str, raw: bytes) -> dict[str, object]:
    descriptor = os.open(
        name,
        os.O_WRONLY
        | os.O_CREAT
        | os.O_EXCL
        | os.O_CLOEXEC
        | os.O_NOFOLLOW,
        0o600,
        dir_fd=directory_fd,
    )
    try:
        os.fchmod(descriptor, 0o600)
        view = memoryview(raw)
        while view:
            written = os.write(descriptor, view)
            if written <= 0:
                _fail("evidence write")
            view = view[written:]
        os.fsync(descriptor)
        observed = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    os.fsync(directory_fd)
    if observed.st_nlink != 1 or stat.S_IMODE(observed.st_mode) != 0o600:
        _fail("evidence file")
    return {
        "name": name,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "size": len(raw),
    }


def _child_environment() -> dict[str, str]:
    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)
    environment.pop("PYTHONHOME", None)
    environment.update(
        {
            "DO_NOT_TRACK": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "HF_HUB_OFFLINE": "1",
            "PATH": f"{host.TARGET}/bin:" + environment.get("PATH", ""),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "VIRTUAL_ENV": str(host.TARGET),
        }
    )
    return environment


def _live_processes() -> tuple[tuple[int, str], tuple[int, str]]:
    return old.i149.i148._live_installed_processes()


def _validate_lease(lock: object, acquired: object) -> dict[str, object]:
    try:
        assert type(acquired) is dict
        fields = set(lock.REQUIRED_LIVE_FIELDS)
        assert set(acquired) == fields | {"acquire_ledger_sha256"}
        assert len(acquired["acquire_ledger_sha256"]) == 64
        live = lock.read_live()
        expected = {field: acquired[field] for field in fields}
        assert live == expected
        assert acquired["holder"] == "A"
        assert acquired["purpose"] == PURPOSE
        assert acquired["measurement_kind"] == "correctness"
        assert acquired["pid"] == os.getpid()
        assert acquired["token"]
        return acquired
    except BaseException:
        _fail("exact board lease")


def _case_result(
    case: matrix.InstalledUtf8Case,
    command: tuple[str, ...],
    completed: subprocess.CompletedProcess[bytes],
    baseline: tuple[str, ...],
    roots_after: tuple[str, ...],
    cli_processes: tuple[tuple[int, str], ...],
    runner_processes: tuple[tuple[int, str], ...],
    stdout_file: dict[str, object],
    stderr_file: dict[str, object],
) -> dict[str, object]:
    traceback, error = old.i149.i148.i147.i146._stderr_fatal_markers(
        completed.stderr
    )
    if (
        completed.returncode != 0
        or completed.stdout != case.expected_stdout
        or traceback
        or error
        or roots_after != baseline
        or cli_processes
        or runner_processes
    ):
        _fail(f"{case.name} child result")
    return {
        "command": list(command),
        "exit_code": completed.returncode,
        "max_new_tokens": matrix.MAX_NEW_TOKENS,
        "name": case.name,
        "owned_roots_after": list(roots_after),
        "owned_roots_before": list(baseline),
        "prompt": case.prompt,
        "stderr": stderr_file,
        "stderr_error_detected": error,
        "stderr_traceback_detected": traceback,
        "stdout": stdout_file,
        "stdout_equal_expected": True,
        "stdout_hex": completed.stdout.hex(),
    }


def _valid_file_binding(value: object, name: str, raw: bytes) -> bool:
    return bool(
        type(value) is dict
        and set(value) == FILE_BINDING_FIELDS
        and value["name"] == name
        and value["sha256"] == hashlib.sha256(raw).hexdigest()
        and value["size"] == len(raw)
    )


def _valid_case_result(
    value: object,
    index: int,
    case: matrix.InstalledUtf8Case,
    snapshot: Path,
) -> bool:
    try:
        assert type(value) is dict and set(value) == CASE_RESULT_FIELDS
        before = value["owned_roots_before"]
        after = value["owned_roots_after"]
        assert type(before) is list and type(after) is list
        assert before == after and before == sorted(before)
        assert all(type(item) is str for item in before)
        return bool(
            value["command"] == list(console_argv(snapshot, case))
            and type(value["exit_code"]) is int
            and value["exit_code"] == 0
            and type(value["max_new_tokens"]) is int
            and value["max_new_tokens"] == matrix.MAX_NEW_TOKENS
            and value["name"] == case.name
            and value["prompt"] == case.prompt
            and value["stderr_error_detected"] is False
            and value["stderr_traceback_detected"] is False
            and value["stdout_equal_expected"] is True
            and value["stdout_hex"] == case.expected_stdout.hex()
            and _valid_file_binding(
                value["stdout"],
                f"{index}-{case.name}.stdout",
                case.expected_stdout,
            )
            and _valid_file_binding(
                value["stderr"],
                f"{index}-{case.name}.stderr",
                b"",
            )
        )
    except BaseException:
        return False


def _valid_preboard_binding(
    evidence: object,
    file_binding: object,
    receipt: dict[str, object],
) -> bool:
    try:
        assert type(evidence) is dict and set(evidence) == PREBOARD_FIELDS
        raw = _canonical(evidence) + b"\n"
        commands = evidence["commands"]
        cases = receipt["case_results"]
        assert type(commands) is list and type(cases) is list
        return bool(
            _valid_file_binding(file_binding, "preboard.json", raw)
            and evidence["contract_id"] == CONTRACT_ID
            and evidence["device"] == BOARD_DEVICE
            and evidence["host_receipt_raw_sha256"]
            == HOST_RECEIPT_RAW_SHA256
            and evidence["host_receipt_self_sha256"]
            == HOST_RECEIPT_SELF_SHA256
            and evidence["install_plan_sha256"] == host.INSTALL_PLAN_SHA256
            and evidence["console_sha256"] == receipt["console_sha256"]
            and dict(evidence["tokenizer_hashes"])
            == receipt["tokenizer_assets"]
            and dict(evidence["source_files"]) == receipt["source_files"]
            and dict(evidence["physical_environment"])
            == receipt["physical_environment"]
            and dict(evidence["physical_tooling"])
            == receipt["physical_tooling"]
            and commands == [item["command"] for item in cases]
            and evidence["board_contacted"] is False
            and evidence["physical_board_executed"] is False
            and evidence["explicit_go_required"] is True
        )
    except BaseException:
        return False


def _seal_receipt(value: dict[str, object]) -> dict[str, object]:
    domain = hashlib.sha256(
        b"helion.i157.physical.domain.v1\0" + _canonical(value)
    ).hexdigest()
    with_domain = {**value, "receipt_domain_sha256": domain}
    self_digest = hashlib.sha256(
        b"helion.i157.physical.self.v1\0" + _canonical(with_domain)
    ).hexdigest()
    return {**with_domain, "receipt_self_sha256": self_digest}


def validate_receipt(value: object, repo: Path) -> bool:
    try:
        assert type(value) is dict and set(value) == RECEIPT_FIELDS
        cases = value["case_results"]
        environment = value["physical_environment"]
        snapshot = Path(environment["snapshot_path"])
        assert type(cases) is list and len(cases) == 3
        assert all(
            _valid_case_result(item, index, case, snapshot)
            for index, (item, case) in enumerate(zip(cases, matrix.CASES))
        )
        assert _valid_preboard_binding(
            value["preboard_evidence"],
            value["preboard_file"],
            value,
        )
        assert value["schema"] == SCHEMA
        assert value["contract_id"] == CONTRACT_ID
        assert value["status"] == STATUS
        assert value["purpose"] == PURPOSE
        assert value["device"] == BOARD_DEVICE
        assert value["board_identity_sha256"] == BOARD_IDENTITY_SHA256
        assert value["host_receipt_raw_sha256"] == HOST_RECEIPT_RAW_SHA256
        assert value["host_receipt_self_sha256"] == HOST_RECEIPT_SELF_SHA256
        assert value["install_plan_sha256"] == host.INSTALL_PLAN_SHA256
        assert value["source_files"] == _source_files(repo)
        assert value["console_sha256"] == _console_sha256(repo)
        assert value["tokenizer_assets"] == _tokenizer_hashes(snapshot)
        assert old._valid_environment(environment)
        assert value["physical_tooling"] == dict(_physical_tooling())
        assert value["output_path"] == str(DEFAULT_OUTPUT)
        assert type(value["output_device"]) is int
        assert type(value["output_inode"]) is int
        assert value["output_device"] > 0 and value["output_inode"] > 0
        assert type(value["git_tip"]) is str
        assert len(value["git_tip"]) == 40
        assert set(value["git_tip"]) <= set("0123456789abcdef")
        assert value["physical_board_executed"] is True
        assert value["actual_subprocess_executed"] is True
        assert type(value["child_count"]) is int and value["child_count"] == 3
        assert type(value["board_lock_acquire_count"]) is int
        assert value["board_lock_acquire_count"] == 1
        assert type(value["board_lock_validation_count"]) is int
        assert value["board_lock_validation_count"] == 8
        assert _is_sha256(value["board_lock_acquire_ledger_sha256"])
        assert _is_sha256(value["board_lock_release_ledger_sha256"])
        assert _is_sha256(value["board_lock_token_sha256"])
        assert value["board_lock_released"] is True
        assert value["board_lock_absent_after_release"] is True
        assert value["release_blocked"] is True
        assert value["qualification_authorized"] is False
        _, host_value = _host_receipt(repo)
        assert value["host_known_limitations"] == host_value["known_limitations"]
        unsigned = dict(value)
        self_digest = unsigned.pop("receipt_self_sha256")
        domain = unsigned.pop("receipt_domain_sha256")
        expected_domain = hashlib.sha256(
            b"helion.i157.physical.domain.v1\0" + _canonical(unsigned)
        ).hexdigest()
        with_domain = {**unsigned, "receipt_domain_sha256": expected_domain}
        expected_self = hashlib.sha256(
            b"helion.i157.physical.self.v1\0" + _canonical(with_domain)
        ).hexdigest()
        return domain == expected_domain and self_digest == expected_self
    except BaseException:
        return False


def execute_physical_once(
    repo: Path,
    output: Path,
    snapshot: Path,
) -> Path:
    preboard = build_preboard_evidence(repo, snapshot)
    cfg, environment = _validated_physical_environment(snapshot)
    tooling = _physical_tooling()
    if tuple(sorted(environment.items())) != preboard.physical_environment:
        _fail("physical environment drift")
    if tooling != preboard.physical_tooling:
        _fail("physical tooling drift")
    source_files = _source_files(repo)
    host_raw, host_value = _host_receipt(repo)
    tokenizer = _tokenizer_hashes(snapshot)
    console_sha256 = preboard.console_sha256
    output_fd, output_device, output_inode = _create_output(output, repo)
    run_cwd = output / "run-cwd"
    lease = None
    lock = None
    release = None
    case_results = []
    lease_validation_count = 0
    try:
        os.mkdir("run-cwd", 0o700, dir_fd=output_fd)
        os.fsync(output_fd)
        preboard_value = json.loads(_canonical(asdict(preboard)))
        preboard_file = _write_once(
            output_fd,
            "preboard.json",
            _canonical(preboard_value) + b"\n",
        )
        base = old.i149.i148.i147.i146.i145.i143.i141.i140.base.i135_parent
        lock = base.r0._load_lock_module()
        if lock.LOCK_PATH.exists():
            _fail("preexisting board lock")
        git_tip = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        lease = lock.acquire(
            holder="A",
            purpose=PURPOSE,
            measurement_kind="correctness",
            git_tip=git_tip,
        )

        def checkpoint() -> None:
            nonlocal lease_validation_count
            _, current_environment = _validated_physical_environment(snapshot)
            current_tooling = _physical_tooling()
            if (
                _source_files(repo) != source_files
                or hashlib.sha256(host.HOST_RECEIPT.read_bytes()).hexdigest()
                != HOST_RECEIPT_RAW_SHA256
                or _tokenizer_hashes(snapshot) != tokenizer
                or _sha256(host.TARGET / "bin/helion-qualcomm-gpt2")
                != console_sha256
                or current_environment != environment
                or current_tooling != tooling
            ):
                _fail("physical checkpoint")
            _validate_lease(lock, lease)
            lease_validation_count += 1

        checkpoint()
        board_identity = base.i126_actual._read_board_identity(cfg)
        if board_identity != BOARD_IDENTITY_SHA256:
            _fail("board identity drift")
        baseline = old.i149.i148.i147.i146._owned_roots()
        child_environment = _child_environment()
        if (
            "PYTHONPATH" in child_environment
            or "PYTHONHOME" in child_environment
            or child_environment.get("PYTHONNOUSERSITE") != "1"
            or child_environment.get("VIRTUAL_ENV") != str(host.TARGET)
        ):
            _fail("child environment")
        for index, case in enumerate(matrix.CASES):
            checkpoint()
            command = console_argv(snapshot, case)
            if command != preboard.commands[index]:
                _fail("command drift")
            completed = subprocess.run(
                list(command),
                cwd=run_cwd,
                env=child_environment,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
                shell=False,
                timeout=CHILD_TIMEOUT_SECONDS,
            )
            stdout_file = _write_once(
                output_fd,
                f"{index}-{case.name}.stdout",
                completed.stdout,
            )
            stderr_file = _write_once(
                output_fd,
                f"{index}-{case.name}.stderr",
                completed.stderr,
            )
            roots_after = old.i149.i148.i147.i146._owned_roots()
            cli_processes, runner_processes = _live_processes()
            case_results.append(
                _case_result(
                    case,
                    command,
                    completed,
                    baseline,
                    roots_after,
                    cli_processes,
                    runner_processes,
                    stdout_file,
                    stderr_file,
                )
            )
            checkpoint()
        checkpoint()
        token_sha256 = hashlib.sha256(lease["token"].encode()).hexdigest()
        acquire_sha256 = lease["acquire_ledger_sha256"]
        release = lock.release(holder="A", token=lease["token"])
        lease = None
        if lock.LOCK_PATH.exists():
            _fail("board lock release")
        receipt = _seal_receipt(
            {
                "actual_subprocess_executed": True,
                "board_identity_sha256": board_identity,
                "board_lock_absent_after_release": True,
                "board_lock_acquire_count": 1,
                "board_lock_acquire_ledger_sha256": acquire_sha256,
                "board_lock_release_ledger_sha256": release[
                    "release_ledger_sha256"
                ],
                "board_lock_released": True,
                "board_lock_token_sha256": token_sha256,
                "board_lock_validation_count": lease_validation_count,
                "case_results": case_results,
                "child_count": len(case_results),
                "console_sha256": console_sha256,
                "contract_id": CONTRACT_ID,
                "device": BOARD_DEVICE,
                "git_tip": git_tip,
                "host_known_limitations": host_value["known_limitations"],
                "host_receipt_raw_sha256": hashlib.sha256(host_raw).hexdigest(),
                "host_receipt_self_sha256": host_value[
                    "receipt_self_sha256"
                ],
                "install_plan_sha256": host.INSTALL_PLAN_SHA256,
                "output_device": output_device,
                "output_inode": output_inode,
                "output_path": str(output),
                "physical_board_executed": True,
                "physical_environment": environment,
                "physical_tooling": dict(tooling),
                "preboard_evidence": preboard_value,
                "preboard_file": preboard_file,
                "purpose": PURPOSE,
                "qualification_authorized": False,
                "release_blocked": True,
                "schema": SCHEMA,
                "source_files": source_files,
                "status": STATUS,
                "tokenizer_assets": tokenizer,
            }
        )
        if not validate_receipt(receipt, repo):
            _fail("physical receipt")
        raw = _canonical(receipt) + b"\n"
        _write_once(output_fd, RECEIPT_NAME, raw)
        return output / RECEIPT_NAME
    finally:
        if type(lease) is dict and lock is not None:
            try:
                lock.release(holder="A", token=lease["token"])
            except BaseException:
                pass
        os.close(output_fd)


def main() -> int:
    if os.environ.get(ARM_ENV) != "1":
        _fail("arm environment")
    output = os.environ.get(OUTPUT_ENV)
    snapshot = os.environ.get(SNAPSHOT_ENV)
    if (
        type(output) is not str
        or not output
        or type(snapshot) is not str
        or not snapshot
    ):
        _fail("required environment")
    path = execute_physical_once(
        Path(__file__).resolve().parents[1],
        Path(output),
        Path(snapshot),
    )
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
