"""Connected one-shot physical UTF-8 matrix for the fresh exact-46 venv."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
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
from test import qualcomm_e2e_m11_i158_i157_failure_audit as failure


CONTRACT_ID = "helion.qualcomm.e2e.m11.i159.connected-fresh-exact46-physical.v1"
SCHEMA = 1
STATUS = "I159_CONNECTED_FRESH_EXACT46_UTF8_PHYSICAL_PASS_RELEASE_BLOCKED"
PURPOSE = "M11-I159-CONNECTED-FRESH-EXACT46-UTF8-W1"
ARM_ENV = "HELION_I159_FRESH_EXACT46_BOARD"
SNAPSHOT_ENV = "HELION_I133_GPT2_SNAPSHOT"
OUTPUT_ENV = "HELION_I159_PHYSICAL_OUTPUT"
BOARD_DEVICE = "192.168.31.249:5555"
BOARD_IDENTITY_SHA256 = (
    "18f9a858a7f6e2bedc49a4a0ecccefd11b24192b827325f195aa1e9108d95303"
)
FRESH_TARGET = Path("/home/kevin/.helion/i159-fresh-venv-1")
FRESH_SITE = FRESH_TARGET / "lib/python3.11/site-packages"
FRESH_HOST_EVIDENCE = Path("/home/kevin/.helion/i159-host-evidence-1")
FRESH_HOST_RECEIPT = FRESH_HOST_EVIDENCE / "host_receipt.json"
FRESH_INSTALL_PLAN_SHA256 = (
    "277af6ad2c79a7f993d40803e032da45912b5707875c855786d8a81492f76143"
)
HOST_RECEIPT_RAW_SHA256 = (
    "843eb66d60e84957a0970b11e75dbb898dac83687f1a717a535cb26dcef5007d"
)
HOST_RECEIPT_SELF_SHA256 = (
    "1512226756c197b00e946edb887abde92797e82b15ba503e9f3b2da3023ae607"
)
HOST_RECEIPT_FIELDS = {
    "console_sha256",
    "contract_id",
    "install_result",
    "known_limitations",
    "network_access_requested",
    "package_install_executed",
    "physical_board_executed",
    "pip_executed",
    "receipt_self_sha256",
    "schema",
    "source_files",
    "target",
    "target_device",
    "target_inode",
    "target_mode",
}
DEFAULT_OUTPUT = Path("/home/kevin/.helion/i159-physical-evidence-1")
RECEIPT_NAME = "i159_physical_receipt.json"
CHILD_TIMEOUT_SECONDS = 1_800
ADB_TIMEOUT_SECONDS = 30
ADB_DAEMON_START_STDERR = (
    b"* daemon not running; starting now at tcp:5037\n"
    b"* daemon started successfully\n"
)
SOURCE_PATHS = (
    host.I154_PRODUCTION,
    host.I154_TEST,
    host.I155_PRODUCTION,
    host.I155_TEST,
    host.I156_PRODUCTION,
    host.I156_TEST,
    failure.I157_PRODUCTION,
    failure.I157_TEST,
    failure.I158_PRODUCTION,
    failure.I158_TEST,
    Path(
        "test/qualcomm_e2e_m11_i159_fresh_exact46_"
        "connected_physical_board_once.py"
    ),
    Path(
        "test/test_qualcomm_hexagon_e2e_m11_i159_fresh_exact46_"
        "connected_physical_board_once.py"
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
    "adb_commands",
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
    "adb_session",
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
ADB_RESULT_FIELDS = {
    "command",
    "exit_code",
    "stderr",
    "stderr_hex",
    "stdout",
    "stdout_hex",
}
ADB_SESSION_FIELDS = {
    "connect",
    "get_state",
    "identity",
}


class I159PhysicalError(RuntimeError):
    """A fail-closed I159 physical-run refusal."""


def _fail(reason: str) -> NoReturn:
    raise I159PhysicalError(f"i159 physical refused: {reason}") from None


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


def _fresh_target_scheme() -> host.installer.TargetScheme:
    return host.installer.TargetScheme(
        FRESH_TARGET,
        FRESH_TARGET / "bin/python",
        FRESH_SITE,
        FRESH_SITE,
        FRESH_TARGET / "bin",
        FRESH_TARGET,
        FRESH_TARGET / "include",
    )


def _reconstruct_fresh_plan(repo: Path) -> host.installer.InstallPlan:
    installer = host.installer
    expected = installer.frozen_i152_expected_wheels(repo)
    tags = installer.frozen_i152_target_tags(repo)
    target = _fresh_target_scheme()
    limits = installer.ArchiveLimits()
    allowances = (installer.I152_NUMPY_PYC_ALLOWANCE,)
    allowance_map = {item.project: item for item in allowances}
    wheels = tuple(
        installer.preflight_wheel(
            item,
            target,
            tags,
            limits,
            allowance_map.get(
                str(installer.parse_wheel_filename(item.logical_filename)[0])
            ),
        )
        for item in expected
    )
    files = tuple(item for wheel in wheels for item in wheel.files)
    consoles = tuple(
        item for wheel in wheels for item in wheel.console_scripts
    )
    generated = installer._generated_file_plans(wheels, target)
    plan = installer.InstallPlan(
        installer.CONTRACT_ID,
        target,
        wheels,
        tuple(sorted(consoles, key=lambda item: str(item.destination))),
        generated,
        len(files) + len(generated),
        installer.DIRECT_URL_POLICY,
        sum(item.preexisting_pyc_count for item in wheels),
        0,
        tags,
        limits,
        allowances,
        "",
    )
    sealed = replace(plan, plan_sha256=installer._plan_sha256(plan))
    if (
        sealed.plan_sha256 != FRESH_INSTALL_PLAN_SHA256
        or sealed.destination_count != 22_775
        or len(sealed.console_scripts) != 17
    ):
        _fail("fresh install plan")
    return sealed


def _verify_fresh_target(repo: Path) -> host.installer.InstallResult:
    plan = _reconstruct_fresh_plan(repo)
    try:
        descriptor = os.open(
            FRESH_TARGET,
            os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW,
        )
    except OSError:
        _fail("fresh target descriptor")
    try:
        result = host.installer.verify_installed_environment(plan, descriptor)
    finally:
        os.close(descriptor)
    if (
        result.plan_sha256 != FRESH_INSTALL_PLAN_SHA256
        or result.wheel_count != 46
        or result.console_count != 17
        or result.record_count != 46
        or result.installed_file_count != 22_775
        or result.installed_bytes != 1_051_696_200
        or result.preexisting_pyc_count != 1
        or result.generated_pyc_count != 0
        or result.direct_url_created is not False
        or result.rollback_performed is not False
        or result.static_verified is not True
        or result.durability_complete is not False
    ):
        _fail("fresh installed result")
    return result


def persist_fresh_host_receipt(repo: Path) -> tuple[str, str]:
    result = _verify_fresh_target(repo)
    target = os.lstat(FRESH_TARGET)
    if (
        not stat.S_ISDIR(target.st_mode)
        or stat.S_IMODE(target.st_mode) != 0o700
        or target.st_uid != os.getuid()
    ):
        _fail("fresh target root")
    source_files = {
        str(path): _sha256(repo / path) for path in SOURCE_PATHS[:-2]
    }
    unsigned = {
        "console_sha256": _console_sha256(repo),
        "contract_id": "helion.qualcomm.e2e.m11.i159.fresh-host.v1",
        "install_result": asdict(result),
        "known_limitations": [
            "huggingface-cli is deprecated and intentionally returns 1",
            "transformers CLI requires an unfrozen optional serving extra",
        ],
        "network_access_requested": False,
        "package_install_executed": True,
        "physical_board_executed": False,
        "pip_executed": False,
        "schema": 1,
        "source_files": source_files,
        "target": str(FRESH_TARGET),
        "target_device": target.st_dev,
        "target_inode": target.st_ino,
        "target_mode": stat.S_IMODE(target.st_mode),
    }
    self_digest = hashlib.sha256(_canonical(unsigned)).hexdigest()
    raw = _canonical({**unsigned, "receipt_self_sha256": self_digest}) + b"\n"
    parent_fd = os.open(
        FRESH_HOST_EVIDENCE.parent,
        os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW,
    )
    directory_fd = -1
    try:
        try:
            os.stat(
                FRESH_HOST_EVIDENCE.name,
                dir_fd=parent_fd,
                follow_symlinks=False,
            )
        except FileNotFoundError:
            pass
        else:
            _fail("fresh host evidence requires absent")
        os.mkdir(FRESH_HOST_EVIDENCE.name, 0o700, dir_fd=parent_fd)
        os.fsync(parent_fd)
        directory_fd = os.open(
            FRESH_HOST_EVIDENCE.name,
            os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW,
            dir_fd=parent_fd,
        )
        os.fchmod(directory_fd, 0o700)
        _write_once(directory_fd, FRESH_HOST_RECEIPT.name, raw)
    finally:
        if directory_fd >= 0:
            os.close(directory_fd)
        os.close(parent_fd)
    return hashlib.sha256(raw).hexdigest(), self_digest


def _host_receipt(repo: Path) -> tuple[bytes, dict[str, object]]:
    try:
        raw = FRESH_HOST_RECEIPT.read_bytes()
        value = json.loads(raw)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        _fail("host receipt bytes")
    unsigned = dict(value)
    self_digest = unsigned.pop("receipt_self_sha256", None)
    target = os.lstat(FRESH_TARGET)
    source_files = {
        str(path): _sha256(repo / path) for path in SOURCE_PATHS[:-2]
    }
    if (
        set(value) != HOST_RECEIPT_FIELDS
        or hashlib.sha256(raw).hexdigest() != HOST_RECEIPT_RAW_SHA256
        or self_digest != HOST_RECEIPT_SELF_SHA256
        or raw != _canonical(value) + b"\n"
        or self_digest != hashlib.sha256(_canonical(unsigned)).hexdigest()
        or value.get("contract_id")
        != "helion.qualcomm.e2e.m11.i159.fresh-host.v1"
        or value.get("target") != str(FRESH_TARGET)
        or value.get("target_device") != target.st_dev
        or value.get("target_inode") != target.st_ino
        or value.get("target_mode") != 0o700
        or value.get("source_files") != source_files
        or value.get("install_result") != asdict(_verify_fresh_target(repo))
        or value.get("console_sha256") != _console_sha256(repo)
        or value.get("package_install_executed") is not True
        or value.get("pip_executed") is not False
        or value.get("network_access_requested") is not False
        or value.get("physical_board_executed") is not False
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
        str(FRESH_TARGET / "bin/helion-qualcomm-gpt2"),
        "--snapshot",
        str(snapshot),
        "--prompt",
        case.prompt,
        "--max-new-tokens",
        str(matrix.MAX_NEW_TOKENS),
    )


def _console_sha256(repo: Path) -> str:
    plan = _reconstruct_fresh_plan(repo)
    expected = next(
        item
        for item in plan.console_scripts
        if item.name == "helion-qualcomm-gpt2"
    )
    path = FRESH_TARGET / "bin/helion-qualcomm-gpt2"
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
    adb_commands: tuple[tuple[str, ...], ...]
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


def _adb_commands(cfg: object) -> tuple[tuple[str, ...], ...]:
    adb = str(cfg.adb)
    device = str(cfg.device)
    commands = (
        (adb, "connect", device),
        (adb, "-s", device, "get-state"),
        (adb, "-s", device, "shell", "getprop", "ro.product.model"),
        (adb, "-s", device, "shell", "getprop", "ro.board.platform"),
        (adb, "-s", device, "shell", "uname", "-m"),
    )
    if device != BOARD_DEVICE or any(command[0] != adb for command in commands):
        _fail("adb commands")
    return commands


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
    result = _verify_fresh_target(repo)
    console_sha256 = _console_sha256(repo)
    tokenizer = _tokenizer_hashes(snapshot)
    cfg, environment = _validated_physical_environment(snapshot)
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
        _adb_commands(cfg),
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
        value.install_plan_sha256 != FRESH_INSTALL_PLAN_SHA256
        or len(value.adb_commands) != 5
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
        or path.parent != FRESH_TARGET.parent
        or path == FRESH_TARGET
        or path == host.EVIDENCE
        or path == host.HOST_EVIDENCE
        or path == FRESH_HOST_EVIDENCE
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


def _run_adb_command(
    command: tuple[str, ...],
    output_fd: int,
    stem: str,
    runner: object = subprocess.run,
) -> tuple[subprocess.CompletedProcess[bytes], dict[str, object]]:
    try:
        completed = runner(
            list(command),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            shell=False,
            timeout=ADB_TIMEOUT_SECONDS,
        )
    except BaseException:
        _fail(f"{stem} command")
    if (
        type(completed.returncode) is not int
        or type(completed.stdout) is not bytes
        or type(completed.stderr) is not bytes
    ):
        _fail(f"{stem} result")
    stdout = _write_once(output_fd, f"adb-{stem}.stdout", completed.stdout)
    stderr = _write_once(output_fd, f"adb-{stem}.stderr", completed.stderr)
    value = {
        "command": list(command),
        "exit_code": completed.returncode,
        "stderr": stderr,
        "stderr_hex": completed.stderr.hex(),
        "stdout": stdout,
        "stdout_hex": completed.stdout.hex(),
    }
    return completed, value


def _connect_and_identify(
    cfg: object,
    output_fd: int,
    runner: object = subprocess.run,
) -> tuple[str, dict[str, object]]:
    commands = _adb_commands(cfg)
    connect, connect_value = _run_adb_command(
        commands[0], output_fd, "connect", runner
    )
    accepted_connect = {
        f"connected to {BOARD_DEVICE}\n".encode(),
        f"already connected to {BOARD_DEVICE}\n".encode(),
    }
    if (
        connect.returncode != 0
        or connect.stdout not in accepted_connect
        or connect.stderr not in {b"", ADB_DAEMON_START_STDERR}
    ):
        _fail("adb connect")
    state, state_value = _run_adb_command(
        commands[1], output_fd, "get-state", runner
    )
    if state.returncode != 0 or state.stdout != b"device\n" or state.stderr:
        _fail("adb state")
    identity_values = []
    identity_results = []
    expected = (b"RhinoPi-X1\n", b"kalama\n", b"aarch64\n")
    stems = ("product-model", "board-platform", "machine")
    for command, stem, expected_stdout in zip(commands[2:], stems, expected):
        completed, result = _run_adb_command(command, output_fd, stem, runner)
        if (
            completed.returncode != 0
            or completed.stdout != expected_stdout
            or completed.stderr
        ):
            _fail("board identity command")
        identity_values.append(completed.stdout.decode("ascii").strip())
        identity_results.append(result)
    identity = old.i149.i148.i147.i146.i145.i143.i141.i140.base.i135_parent
    board_identity = identity.i126_actual._validate_board_identity_values(
        *identity_values
    )
    if board_identity != BOARD_IDENTITY_SHA256:
        _fail("board identity drift")
    return board_identity, {
        "connect": connect_value,
        "get_state": state_value,
        "identity": identity_results,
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
            "PATH": f"{FRESH_TARGET}/bin:" + environment.get("PATH", ""),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "VIRTUAL_ENV": str(FRESH_TARGET),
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


def _valid_adb_result(
    value: object,
    command: tuple[str, ...],
    stem: str,
    accepted_stdout: set[bytes],
    accepted_stderr: set[bytes],
) -> bool:
    try:
        assert type(value) is dict and set(value) == ADB_RESULT_FIELDS
        stdout = bytes.fromhex(value["stdout_hex"])
        stderr = bytes.fromhex(value["stderr_hex"])
        return bool(
            value["command"] == list(command)
            and value["exit_code"] == 0
            and stdout in accepted_stdout
            and stderr in accepted_stderr
            and _valid_file_binding(
                value["stdout"], f"adb-{stem}.stdout", stdout
            )
            and _valid_file_binding(
                value["stderr"], f"adb-{stem}.stderr", stderr
            )
        )
    except BaseException:
        return False


def _valid_adb_session(value: object, environment: object) -> bool:
    try:
        assert type(value) is dict and set(value) == ADB_SESSION_FIELDS
        assert type(environment) is dict
        adb = environment["adb_path"]
        device = environment["device"]
        commands = (
            (adb, "connect", device),
            (adb, "-s", device, "get-state"),
            (adb, "-s", device, "shell", "getprop", "ro.product.model"),
            (adb, "-s", device, "shell", "getprop", "ro.board.platform"),
            (adb, "-s", device, "shell", "uname", "-m"),
        )
        identity = value["identity"]
        assert type(identity) is list and len(identity) == 3
        accepted_connect = {
            f"connected to {BOARD_DEVICE}\n".encode(),
            f"already connected to {BOARD_DEVICE}\n".encode(),
        }
        return bool(
            _valid_adb_result(
                value["connect"],
                commands[0],
                "connect",
                accepted_connect,
                {b"", ADB_DAEMON_START_STDERR},
            )
            and _valid_adb_result(
                value["get_state"],
                commands[1],
                "get-state",
                {b"device\n"},
                {b""},
            )
            and all(
                _valid_adb_result(item, command, stem, {stdout}, {b""})
                for item, command, stem, stdout in zip(
                    identity,
                    commands[2:],
                    ("product-model", "board-platform", "machine"),
                    (b"RhinoPi-X1\n", b"kalama\n", b"aarch64\n"),
                )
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
            and evidence["adb_commands"]
            == [result["command"] for result in (
                receipt["adb_session"]["connect"],
                receipt["adb_session"]["get_state"],
                *receipt["adb_session"]["identity"],
            )]
            and evidence["host_receipt_raw_sha256"]
            == HOST_RECEIPT_RAW_SHA256
            and evidence["host_receipt_self_sha256"]
            == HOST_RECEIPT_SELF_SHA256
            and evidence["install_plan_sha256"] == FRESH_INSTALL_PLAN_SHA256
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
        b"helion.i159.physical.domain.v1\0" + _canonical(value)
    ).hexdigest()
    with_domain = {**value, "receipt_domain_sha256": domain}
    self_digest = hashlib.sha256(
        b"helion.i159.physical.self.v1\0" + _canonical(with_domain)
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
        assert value["install_plan_sha256"] == FRESH_INSTALL_PLAN_SHA256
        assert value["source_files"] == _source_files(repo)
        assert value["console_sha256"] == _console_sha256(repo)
        assert value["tokenizer_assets"] == _tokenizer_hashes(snapshot)
        assert old._valid_environment(environment)
        assert value["physical_tooling"] == dict(_physical_tooling())
        assert _valid_adb_session(value["adb_session"], environment)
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
        assert value["board_lock_validation_count"] == 9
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
            b"helion.i159.physical.domain.v1\0" + _canonical(unsigned)
        ).hexdigest()
        with_domain = {**unsigned, "receipt_domain_sha256": expected_domain}
        expected_self = hashlib.sha256(
            b"helion.i159.physical.self.v1\0" + _canonical(with_domain)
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
                or hashlib.sha256(FRESH_HOST_RECEIPT.read_bytes()).hexdigest()
                != HOST_RECEIPT_RAW_SHA256
                or _tokenizer_hashes(snapshot) != tokenizer
                or _sha256(FRESH_TARGET / "bin/helion-qualcomm-gpt2")
                != console_sha256
                or current_environment != environment
                or current_tooling != tooling
            ):
                _fail("physical checkpoint")
            _validate_lease(lock, lease)
            lease_validation_count += 1

        checkpoint()
        board_identity, adb_session = _connect_and_identify(cfg, output_fd)
        checkpoint()
        baseline = old.i149.i148.i147.i146._owned_roots()
        child_environment = _child_environment()
        if (
            "PYTHONPATH" in child_environment
            or "PYTHONHOME" in child_environment
            or child_environment.get("PYTHONNOUSERSITE") != "1"
            or child_environment.get("VIRTUAL_ENV") != str(FRESH_TARGET)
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
                "adb_session": adb_session,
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
                "install_plan_sha256": FRESH_INSTALL_PLAN_SHA256,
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
