"""One-shot physical parent for the installed I148 console script."""

from __future__ import annotations

from dataclasses import dataclass
import csv
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import tempfile
from typing import Final, NoReturn
import zipfile

from helion._compiler.qualcomm import resident_gpt2_text as text
from test import qualcomm_e2e_m11_i147_cli_full_cap_process_physical_board_once as i147
from test import qualcomm_e2e_m11_i148_installed_wheel_contract as contract


SCHEMA: Final = "qualcomm-e2e-m11-i148-installed-wheel-board-once-v1"
STATUS: Final = "I148_INSTALLED_WHEEL_CONSOLE_PHYSICAL_PASS_RELEASE_BLOCKED"
PURPOSE: Final = "M11-I148-INSTALLED-WHEEL-CONSOLE-W1"
ARM_ENV: Final = "HELION_I148_INSTALLED_WHEEL_BOARD"
OUTPUT_ENV: Final = "HELION_I148_INSTALLED_WHEEL_OUTPUT"
SNAPSHOT_ENV: Final = i147.SNAPSHOT_ENV
I147_RECEIPT_ENV: Final = "HELION_I148_I147_RECEIPT"
RECEIPT_BASENAME: Final = "i148_installed_wheel_board_receipt.json"
CHILD_TIMEOUT_SECONDS: Final = 1_800
SOURCE_FILES: Final = i147.SOURCE_FILES + (
    "pyproject.toml",
    "test/qualcomm_e2e_m11_i148_installed_wheel_contract.py",
    "test/qualcomm_e2e_m11_i148_installed_wheel_physical_board_once.py",
    "test/test_qualcomm_hexagon_e2e_m11_i148_installed_wheel_contract.py",
    (
        "test/test_qualcomm_hexagon_e2e_m11_i148_installed_wheel_"
        "physical_board_once.py"
    ),
    "test/test_qualcomm_hexagon_e2e_m11_i148_source_seal.py",
    "test/test_qualcomm_hexagon_e2e_m11_i148_wheel_inventory.py",
)
I147_BINDING_FIELDS: Final = {
    "raw_sha256", "receipt_self_sha256", "current_source_equality_validated",
    "source_count", "cli_full_cap_process_physical_executed",
    "child_exit_code", "stdout_size", "stdout_sha256",
}
ARTIFACT_FIELDS: Final = {
    "wheel_path", "wheel_size", "wheel_sha256", "wheel_member_count",
    "wheel_member_map_sha256", "wheel_generator", "entry_point",
    "native_asset_counts", "installed_record_count",
    "installed_record_map_sha256", "installed_record_sha256",
    "installed_wheel_members_byte_equal", "installed_tree_origin",
    "installed_console_path", "installed_console_size",
    "installed_console_sha256", "system_site_packages_enabled",
}
PROVENANCE_FIELDS: Final = {
    "pre_i148_packaging_omission_proved", "pre_i148_pyproject_sha256",
    "current_pyproject_sha256", "build_isolation_used", "build_command",
    "build_frontend", "wheel_backend_generator", "install_command",
    "install_no_deps", "venv_system_site_packages",
}
RECEIPT_FIELDS: Final = {
    "schema", "status", "purpose", "contract_id", "qualification_scope",
    "physical_board_executed", "installed_wheel_console_physical_executed",
    "actual_subprocess_executed", "direct_main_call_used", "shell_used",
    "repo_cwd_used", "repo_pythonpath_present", "python_no_user_site",
    "runner_argument_supplied", "fallback_transport_used", "release_blocked",
    "qualification_authorized", "remote_session_directory_cleanup_claimed",
    "command", "child_cwd", "child_timeout_seconds", "child_exit_code",
    "stdout_size", "stdout_sha256", "stdout_hex", "stderr_size",
    "stderr_sha256", "stderr_traceback_detected", "stderr_error_detected",
    "stdout_stderr_captured_separately", "owned_roots_before",
    "owned_roots_after", "owned_root_set_unchanged",
    "live_cli_processes_after", "live_runner_processes_after",
    "child_transport_internal_counts_observed", "rpcmem_count_reclaimed",
    "invoke_count_reclaimed", "i147_full_cap_binding", "artifact_binding",
    "artifact_provenance", "source_checkpoint_count", "source_files",
    "tokenizer", "git_tip", "board_identity_sha256",
    "board_lock_acquire_count", "board_lock_released",
    "board_lock_token_sha256", "receipt_domain_sha256",
    "receipt_self_sha256",
}


class I148PhysicalParentError(RuntimeError):
    pass


def _fail(reason: str) -> NoReturn:
    raise I148PhysicalParentError(
        f"i148 installed-wheel physical parent refused: {reason}"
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


def validate_i147_receipt(path: Path, repo: Path) -> dict[str, object]:
    if not path.is_absolute() or not path.is_file() or path.is_symlink():
        _fail("I147 receipt path")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != contract.I147_RAW_SHA256:
        _fail("I147 raw SHA-256")
    try:
        value = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError):
        _fail("I147 JSON")
    current = i147._source_hashes(repo)
    if (
        not i147.validate_receipt(value)
        or value["receipt_self_sha256"] != contract.I147_SELF_SHA256
        or value["cli_full_cap_process_physical_executed"] is not True
        or value["child_exit_code"] != 0
        or value["stdout_size"] != 451
        or value["source_files"] != current
        or len(current) != 121
    ):
        _fail("I147 current-source validation")
    return value


def _within(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def _sanitized_installed_env() -> dict[str, str]:
    child_env = os.environ.copy()
    child_env.pop("PYTHONPATH", None)
    child_env.pop("PYTHONHOME", None)
    child_env["PYTHONNOUSERSITE"] = "1"
    child_env["PYTHONDONTWRITEBYTECODE"] = "1"
    child_env["VIRTUAL_ENV"] = str(contract.VENV)
    child_env["PATH"] = f"{contract.VENV}/bin:" + child_env.get("PATH", "")
    return child_env


def _installed_origin_probe() -> dict[str, str]:
    code = (
        "import json, pathlib, helion, helion.qualcomm_gpt2 as facade, "
        "helion.qualcomm_gpt2_cli as cli; "
        "print(json.dumps({'helion':str(pathlib.Path(helion.__file__).resolve()),"
        "'public_facade':str(pathlib.Path(facade.__file__).resolve()),"
        "'cli':str(pathlib.Path(cli.__file__).resolve())},sort_keys=True))"
    )
    completed = subprocess.run(
        [str(contract.VENV / "bin/python"), "-I", "-c", code],
        cwd=contract.RUN_CWD,
        env=_sanitized_installed_env(),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
        shell=False,
        timeout=60,
    )
    traceback, error = i147.i146._stderr_fatal_markers(completed.stderr)
    try:
        value = json.loads(completed.stdout)
    except (UnicodeDecodeError, json.JSONDecodeError):
        _fail("installed origin probe JSON")
    if (
        completed.returncode != 0
        or traceback
        or error
        or type(value) is not dict
        or set(value) != {"helion", "public_facade", "cli"}
        or not all(type(item) is str for item in value.values())
    ):
        _fail("installed origin probe")
    return value


def _live_installed_processes() -> tuple[tuple[int, str], tuple[int, str]]:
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
        if (
            i147.i146.contract.CLI_MODULE in argv
            or str(contract.CONSOLE) in argv
            or any(Path(part).name == contract.CONSOLE_NAME for part in argv)
        ):
            cli.append((pid, digest))
        if any("helion_runner" in part for part in argv):
            runners.append((pid, digest))
    return tuple(sorted(cli)), tuple(sorted(runners))


def validate_frozen_artifact(repo: Path) -> dict[str, object]:
    root = contract.EVIDENCE_ROOT
    wheel = contract.WHEEL
    site = contract.SITE_PACKAGES
    console = contract.CONSOLE
    run_cwd = contract.RUN_CWD
    if (
        not root.is_absolute()
        or not root.is_dir()
        or root.is_symlink()
        or root.stat().st_uid != os.getuid()
        or stat.S_IMODE(root.stat().st_mode) != 0o700
        or not wheel.is_file()
        or wheel.is_symlink()
        or wheel.stat().st_uid != os.getuid()
        or stat.S_IMODE(wheel.stat().st_mode) != 0o600
        or not site.is_dir()
        or site.is_symlink()
        or not console.is_file()
        or console.is_symlink()
        or not os.access(console, os.X_OK)
        or not run_cwd.is_dir()
        or run_cwd.is_symlink()
        or stat.S_IMODE(run_cwd.stat().st_mode) != 0o700
        or _within(root, repo)
        or _within(run_cwd, repo)
    ):
        _fail("artifact path ownership or isolation")
    wheel_raw = wheel.read_bytes()
    if (
        len(wheel_raw) != contract.WHEEL_SIZE
        or hashlib.sha256(wheel_raw).hexdigest() != contract.WHEEL_SHA256
    ):
        _fail("wheel raw bytes")
    try:
        archive = zipfile.ZipFile(wheel)
    except (OSError, zipfile.BadZipFile):
        _fail("wheel archive")
    with archive:
        infos = archive.infolist()
        names = [item.filename for item in infos if not item.is_dir()]
        if (
            len(names) != len(set(names))
            or len(names) != contract.WHEEL_MEMBER_COUNT
            or any(
                Path(name).is_absolute() or ".." in Path(name).parts
                for name in names
            )
            or any(stat.S_ISLNK(item.external_attr >> 16) for item in infos)
        ):
            _fail("wheel member paths")
        member_hashes = {
            name: hashlib.sha256(archive.read(name)).hexdigest()
            for name in names
        }
        member_map_sha = hashlib.sha256(_canonical(member_hashes)).hexdigest()
        if member_map_sha != contract.WHEEL_MEMBER_MAP_SHA256:
            _fail("wheel member map")
        entry_names = [name for name in names if name.endswith("entry_points.txt")]
        wheel_names = [name for name in names if name.endswith(".dist-info/WHEEL")]
        record_names = [name for name in names if name.endswith(".dist-info/RECORD")]
        if (
            len(entry_names) != 1
            or len(wheel_names) != 1
            or len(record_names) != 1
        ):
            _fail("wheel metadata cardinality")
        entry_point = archive.read(entry_names[0]).decode("utf-8")
        generator = archive.read(wheel_names[0]).decode("utf-8")
        expected_entry_point = (
            "[console_scripts]\n"
            "helion-qualcomm-gpt2 = helion.qualcomm_gpt2_cli:main\n"
        )
        if (
            entry_point != expected_entry_point
            or "Generator: hatchling 1.32.0\n" not in generator
        ):
            _fail("wheel entry point or generator")
        native_counts = {
            suffix: sum(name.endswith(suffix) for name in names)
            for suffix in (".c", ".cpp", ".h", ".idl", ".bin")
        }
        if native_counts != {".c": 16, ".cpp": 1, ".h": 14, ".idl": 1, ".bin": 1}:
            _fail("wheel native asset inventory")
        record_member = record_names[0]
        byte_equal_count = 0
        for name in names:
            installed = site / name
            if not installed.is_file() or installed.is_symlink():
                _fail("installed wheel member missing")
            if name == record_member:
                continue
            installed_sha256 = hashlib.sha256(installed.read_bytes()).hexdigest()
            if installed_sha256 != member_hashes[name]:
                _fail("installed wheel member bytes")
            byte_equal_count += 1

    installed_record = site / record_member
    if hashlib.sha256(installed_record.read_bytes()).hexdigest() != (
        contract.INSTALLED_RECORD_SHA256
    ):
        _fail("installed RECORD bytes")
    rows = list(csv.reader(installed_record.read_text().splitlines()))
    installed_hashes = {}
    for row in rows:
        if len(row) != 3:
            _fail("installed RECORD row")
        installed = (site / row[0]).resolve()
        if not (_within(installed, site) or installed == console):
            _fail("installed RECORD path")
        if not installed.is_file() or installed.is_symlink():
            _fail("installed RECORD target")
        installed_hashes[row[0]] = hashlib.sha256(installed.read_bytes()).hexdigest()
    if (
        len(rows) != contract.INSTALLED_RECORD_COUNT
        or len(installed_hashes) != contract.INSTALLED_RECORD_COUNT
        or hashlib.sha256(_canonical(installed_hashes)).hexdigest()
        != contract.INSTALLED_RECORD_MAP_SHA256
        or byte_equal_count != contract.WHEEL_MEMBER_COUNT - 1
    ):
        _fail("installed RECORD inventory")
    console_raw = console.read_bytes()
    expected_shebang = f"#!{contract.VENV}/bin/python\n".encode()
    pyvenv = (contract.VENV / "pyvenv.cfg").read_text()
    expected_origins = {
        "helion": str(site / "helion/__init__.py"),
        "public_facade": str(site / "helion/qualcomm_gpt2.py"),
        "cli": str(site / "helion/qualcomm_gpt2_cli.py"),
    }
    origins = _installed_origin_probe()
    if (
        len(console_raw) != contract.CONSOLE_SIZE
        or hashlib.sha256(console_raw).hexdigest() != contract.CONSOLE_SHA256
        or not console_raw.startswith(expected_shebang)
        or "include-system-site-packages = true" not in pyvenv
        or origins != expected_origins
        or any(not Path(path).is_file() for path in origins.values())
        or hashlib.sha256((repo / "pyproject.toml").read_bytes()).hexdigest()
        != contract.PYPROJECT_SHA256
    ):
        _fail("installed console, origins, or pyproject")
    return {
        "wheel_path": str(wheel),
        "wheel_size": len(wheel_raw),
        "wheel_sha256": contract.WHEEL_SHA256,
        "wheel_member_count": len(member_hashes),
        "wheel_member_map_sha256": member_map_sha,
        "wheel_generator": "hatchling 1.32.0",
        "entry_point": f"{contract.CONSOLE_NAME} = {contract.ENTRY_POINT}",
        "native_asset_counts": native_counts,
        "installed_record_count": len(installed_hashes),
        "installed_record_map_sha256": contract.INSTALLED_RECORD_MAP_SHA256,
        "installed_record_sha256": contract.INSTALLED_RECORD_SHA256,
        "installed_wheel_members_byte_equal": byte_equal_count,
        "installed_tree_origin": origins,
        "installed_console_path": str(console),
        "installed_console_size": len(console_raw),
        "installed_console_sha256": contract.CONSOLE_SHA256,
        "system_site_packages_enabled": True,
    }


@dataclass(frozen=True, slots=True)
class I148PhysicalParentSkeleton:
    schema: str
    contract_id: str
    wheel_sha256: str
    source_sha256s: tuple[tuple[str, str], ...]
    physical_board_executed: bool
    review_required_before_arm: bool


def build_parent_skeleton(repo: Path) -> I148PhysicalParentSkeleton:
    if not repo.is_absolute() or not repo.is_dir() or repo.is_symlink():
        _fail("repository path")
    validate_frozen_artifact(repo)
    value = I148PhysicalParentSkeleton(
        schema=SCHEMA,
        contract_id=contract.CONTRACT_ID,
        wheel_sha256=contract.WHEEL_SHA256,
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
            type(value) is I148PhysicalParentSkeleton
            and value.schema == SCHEMA
            and value.contract_id == contract.CONTRACT_ID
            and value.wheel_sha256 == contract.WHEEL_SHA256
            and tuple(name for name, _digest in value.source_sha256s)
            == SOURCE_FILES
            and len(value.source_sha256s) == 128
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
    fd, temporary = tempfile.mkstemp(prefix=".i148_wheel_", dir=directory)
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
        b"helion.qualcomm.e2e.m11.i148.wheel.receipt.domain.v1\0"
        + _canonical(value)
    ).hexdigest()
    sealed["receipt_self_sha256"] = hashlib.sha256(
        b"helion.qualcomm.e2e.m11.i148.wheel.receipt.self.v1\0"
        + _canonical(sealed)
    ).hexdigest()
    return sealed


def artifact_provenance() -> dict[str, object]:
    return {
        "pre_i148_packaging_omission_proved": True,
        "pre_i148_pyproject_sha256": contract.PRE_I148_PYPROJECT_SHA256,
        "current_pyproject_sha256": contract.PYPROJECT_SHA256,
        "build_isolation_used": True,
        "build_command": [
            "/home/kevin/miniconda3/envs/main/bin/python", "-m", "pip",
            "wheel", "--no-deps", "--wheel-dir",
            str(contract.EVIDENCE_ROOT / "wheelhouse"), ".",
        ],
        "build_frontend": "pip 26.0.1 / Python 3.11.15",
        "wheel_backend_generator": "hatchling 1.32.0",
        "install_command": [
            str(contract.VENV / "bin/python"), "-m", "pip", "install",
            "--no-deps", str(contract.WHEEL),
        ],
        "install_no_deps": True,
        "venv_system_site_packages": True,
    }


def _validate_payload(value: dict[str, object]) -> bool:
    try:
        binding = value["i147_full_cap_binding"]
        artifact = value["artifact_binding"]
        provenance = value["artifact_provenance"]
        snapshot = Path(value["command"][2])
        return bool(
            set(value) == RECEIPT_FIELDS
            and value["schema"] == SCHEMA
            and value["status"] == STATUS
            and value["purpose"] == PURPOSE
            and value["contract_id"] == contract.CONTRACT_ID
            and value["qualification_scope"] == contract.QUALIFICATION_SCOPE
            and value["physical_board_executed"] is True
            and value["installed_wheel_console_physical_executed"] is True
            and value["actual_subprocess_executed"] is True
            and value["direct_main_call_used"] is False
            and value["shell_used"] is False
            and value["repo_cwd_used"] is False
            and value["repo_pythonpath_present"] is False
            and value["python_no_user_site"] is True
            and value["runner_argument_supplied"] is False
            and value["fallback_transport_used"] is False
            and value["release_blocked"] is True
            and value["qualification_authorized"] is False
            and value["remote_session_directory_cleanup_claimed"] is False
            and value["command"] == list(contract.console_argv(snapshot))
            and snapshot.is_absolute()
            and value["child_cwd"] == str(contract.RUN_CWD)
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
            and value["owned_root_set_unchanged"] is True
            and value["live_cli_processes_after"] == []
            and value["live_runner_processes_after"] == []
            and value["child_transport_internal_counts_observed"] is False
            and value["rpcmem_count_reclaimed"] is False
            and value["invoke_count_reclaimed"] is False
            and set(binding) == I147_BINDING_FIELDS
            and binding["raw_sha256"] == contract.I147_RAW_SHA256
            and binding["receipt_self_sha256"] == contract.I147_SELF_SHA256
            and binding["current_source_equality_validated"] is True
            and binding["source_count"] == 121
            and binding["cli_full_cap_process_physical_executed"] is True
            and binding["child_exit_code"] == 0
            and binding["stdout_size"] == 451
            and binding["stdout_sha256"]
            == i147.contract.EXPECTED_STDOUT_SHA256
            and set(artifact) == ARTIFACT_FIELDS
            and artifact["wheel_path"] == str(contract.WHEEL)
            and artifact["wheel_size"] == contract.WHEEL_SIZE
            and artifact["wheel_sha256"] == contract.WHEEL_SHA256
            and artifact["wheel_member_count"] == contract.WHEEL_MEMBER_COUNT
            and artifact["wheel_member_map_sha256"]
            == contract.WHEEL_MEMBER_MAP_SHA256
            and artifact["wheel_generator"] == "hatchling 1.32.0"
            and artifact["entry_point"]
            == "helion-qualcomm-gpt2 = helion.qualcomm_gpt2_cli:main"
            and artifact["native_asset_counts"]
            == {".c": 16, ".cpp": 1, ".h": 14, ".idl": 1, ".bin": 1}
            and artifact["installed_record_count"]
            == contract.INSTALLED_RECORD_COUNT
            and artifact["installed_record_map_sha256"]
            == contract.INSTALLED_RECORD_MAP_SHA256
            and artifact["installed_record_sha256"]
            == contract.INSTALLED_RECORD_SHA256
            and artifact["installed_wheel_members_byte_equal"] == 464
            and artifact["installed_tree_origin"] == {
                "helion": str(contract.SITE_PACKAGES / "helion/__init__.py"),
                "public_facade": str(
                    contract.SITE_PACKAGES / "helion/qualcomm_gpt2.py"
                ),
                "cli": str(
                    contract.SITE_PACKAGES / "helion/qualcomm_gpt2_cli.py"
                ),
            }
            and artifact["installed_console_path"] == str(contract.CONSOLE)
            and artifact["installed_console_size"] == contract.CONSOLE_SIZE
            and artifact["installed_console_sha256"] == contract.CONSOLE_SHA256
            and artifact["system_site_packages_enabled"] is True
            and set(provenance) == PROVENANCE_FIELDS
            and provenance == artifact_provenance()
            and value["source_checkpoint_count"] == 3
            and set(value["source_files"]) == set(SOURCE_FILES)
            and len(value["source_files"]) == 128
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
            b"helion.qualcomm.e2e.m11.i148.wheel.receipt.domain.v1\0"
            + _canonical(unsigned)
        ).hexdigest()
        with_domain = dict(unsigned)
        with_domain["receipt_domain_sha256"] = expected_domain
        expected_self = hashlib.sha256(
            b"helion.qualcomm.e2e.m11.i148.wheel.receipt.self.v1\0"
            + _canonical(with_domain)
        ).hexdigest()
        return domain == expected_domain and self_digest == expected_self
    except BaseException:
        return False


def execute_physical_once(
    output_directory: str,
    snapshot_directory: str,
    i147_receipt_path: str,
) -> Path:
    output = _preflight_output(output_directory)
    snapshot = Path(snapshot_directory)
    repo = Path(__file__).resolve().parents[1]
    if not snapshot.is_absolute() or not snapshot.is_dir() or snapshot.is_symlink():
        _fail("snapshot directory")
    source_hashes = _source_hashes(repo)
    i147_path = Path(i147_receipt_path)
    i147_receipt = validate_i147_receipt(i147_path, repo)
    artifact = validate_frozen_artifact(repo)
    host_base = i147.i146.i145.i143.i141.i140.base.i135_parent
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

    child_env = _sanitized_installed_env()
    argv = contract.console_argv(snapshot)

    def checkpoint() -> None:
        if (
            _source_hashes(repo) != source_hashes
            or host_base.i133_parent._tokenizer_hashes(snapshot)
            != tokenizer_hashes
            or hashlib.sha256(i147_path.read_bytes()).hexdigest()
            != contract.I147_RAW_SHA256
            or validate_frozen_artifact(repo) != artifact
        ):
            _fail("source/tokenizer/I147/wheel/install checkpoint")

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
        roots_before = i147.i146._owned_roots()
        completed = subprocess.run(
            list(argv),
            cwd=contract.RUN_CWD,
            env=child_env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            shell=False,
            timeout=CHILD_TIMEOUT_SECONDS,
        )
        roots_after = i147.i146._owned_roots()
        cli_processes, runner_processes = _live_installed_processes()
        stderr_traceback, stderr_error = i147.i146._stderr_fatal_markers(
            completed.stderr
        )
        validate_lease()
        checkpoint()
        if (
            completed.returncode != 0
            or completed.stdout != b"\n"
            or stderr_traceback
            or stderr_error
            or roots_after != roots_before
            or cli_processes
            or runner_processes
        ):
            _fail("installed console result or cleanup")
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
            "installed_wheel_console_physical_executed": True,
            "actual_subprocess_executed": True,
            "direct_main_call_used": False,
            "shell_used": False,
            "repo_cwd_used": False,
            "repo_pythonpath_present": False,
            "python_no_user_site": True,
            "runner_argument_supplied": False,
            "fallback_transport_used": False,
            "release_blocked": True,
            "qualification_authorized": False,
            "remote_session_directory_cleanup_claimed": False,
            "command": list(argv),
            "child_cwd": str(contract.RUN_CWD),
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
            "i147_full_cap_binding": {
                "raw_sha256": contract.I147_RAW_SHA256,
                "receipt_self_sha256": contract.I147_SELF_SHA256,
                "current_source_equality_validated": True,
                "source_count": 121,
                "cli_full_cap_process_physical_executed": True,
                "child_exit_code": i147_receipt["child_exit_code"],
                "stdout_size": i147_receipt["stdout_size"],
                "stdout_sha256": i147_receipt["stdout_sha256"],
            },
            "artifact_binding": artifact,
            "artifact_provenance": artifact_provenance(),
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
    i147_receipt = os.environ.get(I147_RECEIPT_ENV)
    if not all(
        type(value) is str and value
        for value in (output, snapshot, i147_receipt)
    ):
        _fail("required environment")
    print(execute_physical_once(output, snapshot, i147_receipt))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
