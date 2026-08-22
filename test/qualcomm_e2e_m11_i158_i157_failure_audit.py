"""Postmortem receipt for the fail-closed I157 board-identity refusal."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import stat
from typing import NoReturn


CONTRACT_ID = "helion.qualcomm.e2e.m11.i158.i157-failure-audit.v1"
SCHEMA = 1
STATUS = "I157_BOARD_IDENTITY_COMMAND_FAILED_RELEASED"
PURPOSE = "M11-I157-FRESH-EXACT46-UTF8-W1"
DEVICE = "192.168.31.249:5555"
OUTPUT = Path("/home/kevin/.helion/i157-physical-evidence-1")
PREBOARD = OUTPUT / "preboard.json"
PARENT_STDERR = OUTPUT / "postmortem-parent.stderr"
RECEIPT = OUTPUT / "i158_i157_failure_receipt.json"
LOCK_PATH = Path("/home/kevin/helion-int8-relay/team2/.board_lock")
LEDGER_PATH = Path(
    "/home/kevin/helion-int8-relay/team2/.board_lock_ledger.jsonl"
)
I157_PRODUCTION = Path(
    "test/qualcomm_e2e_m11_i157_fresh_exact46_physical_board_once.py"
)
I157_TEST = Path(
    "test/test_qualcomm_hexagon_e2e_m11_i157_fresh_exact46_"
    "physical_board_once.py"
)
I158_PRODUCTION = Path("test/qualcomm_e2e_m11_i158_i157_failure_audit.py")
I158_TEST = Path("test/test_qualcomm_hexagon_e2e_m11_i158_i157_failure_audit.py")
I157_PRODUCTION_SHA256 = (
    "8ddb1dc25e7d3645f965afab0c34475904dd4f33eb55c74fcbf4fd58b3ae59e6"
)
I157_TEST_SHA256 = (
    "6d0dbc4318def6894e17b0fa331f83008d75d7ed3e51510fb9a85eaa5b34ff4e"
)
PREBOARD_SHA256 = (
    "a562486ba8a74ac717117a8edab45c9ed2bce8b9bdf9e2ca9b8616ff7437ecc7"
)
PARENT_STDERR_SHA256 = (
    "f93cce93a3c1184739690713f75a5a8a3affcf8ec5f015853fbaab3b52945564"
)
ACQUIRE_RAW_SHA256 = (
    "58e2e69f86092db8deba4b4d26eb784fb5f65c9e1fbe03f1c05f6644ae5ed5e7"
)
RELEASE_RAW_SHA256 = (
    "47f57f7562bc81b7606ed770ebf33593b27d777a10e3cfcd5257300aa14b969d"
)
TOKEN_SHA256 = (
    "5bb9335bb4d15c7d3dc3f3fd4529d734cca64a3ec987760d24be46d5ac42853d"
)
ADB_COMMAND = (
    "/home/kevin/aosp/prebuilts/runtime/adb",
    "-s",
    DEVICE,
    "shell",
    "getprop",
    "ro.product.model",
)
SOURCE_PATHS = (
    I157_PRODUCTION,
    I157_TEST,
    I158_PRODUCTION,
    I158_TEST,
)
RECEIPT_FIELDS = {
    "adb_command",
    "adb_returncode",
    "adb_stderr_captured",
    "adb_stdout_captured",
    "attempt_consumed",
    "board_identity_obtained",
    "board_identity_subprocess_executed",
    "case_count",
    "contract_id",
    "device",
    "failure_stage",
    "generation_subprocess_count",
    "lease",
    "output",
    "parent_stderr",
    "physical_pass",
    "preboard",
    "qualification_authorized",
    "receipt_domain_sha256",
    "receipt_self_sha256",
    "release_blocked",
    "retry_authorized",
    "schema",
    "source_files",
    "status",
}


class I158FailureAuditError(RuntimeError):
    """A failure-audit construction or validation refusal."""


def _fail(reason: str) -> NoReturn:
    raise I158FailureAuditError(f"i158 failure audit refused: {reason}") from None


def _canonical(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _is_sha256(value: object) -> bool:
    return bool(
        type(value) is str
        and len(value) == 64
        and set(value) <= set("0123456789abcdef")
    )


def _read_regular(path: Path, mode: int) -> tuple[bytes, os.stat_result]:
    try:
        observed = os.lstat(path)
        raw = path.read_bytes()
        after = os.lstat(path)
    except OSError:
        _fail("evidence file")
    def state(value: os.stat_result) -> tuple[int, ...]:
        return (
            value.st_dev,
            value.st_ino,
            value.st_uid,
            stat.S_IMODE(value.st_mode),
            value.st_nlink,
            value.st_size,
            value.st_ctime_ns,
            value.st_mtime_ns,
        )
    if (
        not stat.S_ISREG(observed.st_mode)
        or observed.st_uid != os.getuid()
        or stat.S_IMODE(observed.st_mode) != mode
        or observed.st_nlink != 1
        or state(observed) != state(after)
        or len(raw) != observed.st_size
    ):
        _fail("evidence file identity")
    return raw, observed


def _source_files(repo: Path) -> dict[str, str]:
    result = {}
    for relative in SOURCE_PATHS:
        raw, _ = _read_regular(repo / relative, 0o664)
        result[str(relative)] = _sha256(raw)
    if (
        result[str(I157_PRODUCTION)] != I157_PRODUCTION_SHA256
        or result[str(I157_TEST)] != I157_TEST_SHA256
    ):
        _fail("i157 source drift")
    return result


def _preboard_evidence() -> dict[str, object]:
    raw, observed = _read_regular(PREBOARD, 0o600)
    try:
        value = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError):
        _fail("preboard json")
    if (
        _sha256(raw) != PREBOARD_SHA256
        or raw != _canonical(value) + b"\n"
        or value.get("contract_id")
        != "helion.qualcomm.e2e.m11.i157.fresh-exact46-physical.v1"
        or value.get("device") != DEVICE
        or value.get("board_contacted") is not False
        or value.get("physical_board_executed") is not False
        or value.get("explicit_go_required") is not True
        or len(value.get("commands", ())) != 3
        or value["source_files"][-2:] != [
            [str(I157_PRODUCTION), I157_PRODUCTION_SHA256],
            [str(I157_TEST), I157_TEST_SHA256],
        ]
    ):
        _fail("preboard binding")
    return {
        "device": observed.st_dev,
        "inode": observed.st_ino,
        "mode": stat.S_IMODE(observed.st_mode),
        "raw_sha256": PREBOARD_SHA256,
        "size": len(raw),
    }


def _parent_stderr_evidence() -> dict[str, object]:
    raw, observed = _read_regular(PARENT_STDERR, 0o600)
    if (
        _sha256(raw) != PARENT_STDERR_SHA256
        or b"subprocess.CalledProcessError" not in raw
        or repr(list(ADB_COMMAND)).encode() not in raw
        or b"non-zero exit status 1" not in raw
    ):
        _fail("parent stderr binding")
    return {
        "captured_after_attempt": True,
        "capture_kind": "orchestrator_postmortem",
        "device": observed.st_dev,
        "inode": observed.st_ino,
        "mode": stat.S_IMODE(observed.st_mode),
        "raw_sha256": PARENT_STDERR_SHA256,
        "size": len(raw),
    }


def _ledger_evidence() -> dict[str, object]:
    raw, _ = _read_regular(LEDGER_PATH, 0o664)
    selected = []
    for line_number, line in enumerate(raw.splitlines(keepends=True), 1):
        try:
            value = json.loads(line)
        except (UnicodeDecodeError, json.JSONDecodeError):
            _fail("ledger json")
        if value.get("purpose") == PURPOSE:
            selected.append((line_number, line, value))
    if len(selected) != 2 or LOCK_PATH.exists():
        _fail("lease count or live lock")
    acquire_number, acquire_raw, acquire = selected[0]
    release_number, release_raw, release = selected[1]
    common = {
        key: acquire[key]
        for key in acquire
        if key not in {"event", "end_ts"}
    }
    released_common = {
        key: release[key]
        for key in release
        if key not in {"event", "end_ts"}
    }
    if (
        acquire["event"] != "ACQUIRE"
        or acquire["end_ts"] is not None
        or release["event"] != "RELEASE"
        or type(release["end_ts"]) is not str
        or common != released_common
        or acquire["board_device"] != DEVICE
        or acquire["holder"] != "A"
        or acquire["measurement_kind"] != "correctness"
        or _sha256(acquire["token"].encode()) != TOKEN_SHA256
        or _sha256(release["token"].encode()) != TOKEN_SHA256
        or _sha256(acquire_raw) != ACQUIRE_RAW_SHA256
        or _sha256(release_raw) != RELEASE_RAW_SHA256
    ):
        _fail("lease binding")
    return {
        "acquire_line": acquire_number,
        "acquire_raw_sha256": ACQUIRE_RAW_SHA256,
        "acquire_timestamp": acquire["start_ts"],
        "count": 1,
        "lock_absent": True,
        "lock_sha256": acquire["lock_sha256"],
        "pid": acquire["pid"],
        "release_line": release_number,
        "release_raw_sha256": RELEASE_RAW_SHA256,
        "release_timestamp": release["end_ts"],
        "released": True,
        "token_sha256": TOKEN_SHA256,
    }


def _output_evidence() -> dict[str, object]:
    try:
        observed = os.lstat(OUTPUT)
        run_cwd = os.lstat(OUTPUT / "run-cwd")
        names = sorted(os.listdir(OUTPUT))
        run_names = os.listdir(OUTPUT / "run-cwd")
    except OSError:
        _fail("output evidence")
    allowed = ["postmortem-parent.stderr", "preboard.json", "run-cwd"]
    if RECEIPT.exists():
        allowed.insert(0, RECEIPT.name)
    if (
        not stat.S_ISDIR(observed.st_mode)
        or not stat.S_ISDIR(run_cwd.st_mode)
        or observed.st_uid != os.getuid()
        or run_cwd.st_uid != os.getuid()
        or stat.S_IMODE(observed.st_mode) != 0o700
        or stat.S_IMODE(run_cwd.st_mode) != 0o700
        or names != allowed
        or run_names
    ):
        _fail("output tree")
    return {
        "device": observed.st_dev,
        "directory_mode": 0o700,
        "file_names_before_receipt": [
            "postmortem-parent.stderr",
            "preboard.json",
        ],
        "inode": observed.st_ino,
        "path": str(OUTPUT),
        "run_cwd_empty": True,
    }


def _seal(value: dict[str, object]) -> dict[str, object]:
    domain = _sha256(b"helion.i158.failure.domain.v1\0" + _canonical(value))
    with_domain = {**value, "receipt_domain_sha256": domain}
    self_digest = _sha256(
        b"helion.i158.failure.self.v1\0" + _canonical(with_domain)
    )
    return {**with_domain, "receipt_self_sha256": self_digest}


def build_failure_receipt(repo: Path) -> dict[str, object]:
    return _seal(
        {
            "adb_command": list(ADB_COMMAND),
            "adb_returncode": 1,
            "adb_stderr_captured": False,
            "adb_stdout_captured": False,
            "attempt_consumed": True,
            "board_identity_obtained": False,
            "board_identity_subprocess_executed": True,
            "case_count": 0,
            "contract_id": CONTRACT_ID,
            "device": DEVICE,
            "failure_stage": "board_identity",
            "generation_subprocess_count": 0,
            "lease": _ledger_evidence(),
            "output": _output_evidence(),
            "parent_stderr": _parent_stderr_evidence(),
            "physical_pass": False,
            "preboard": _preboard_evidence(),
            "qualification_authorized": False,
            "release_blocked": True,
            "retry_authorized": False,
            "schema": SCHEMA,
            "source_files": _source_files(repo),
            "status": STATUS,
        }
    )


def validate_failure_receipt(value: object, repo: Path) -> bool:
    try:
        assert type(value) is dict and set(value) == RECEIPT_FIELDS
        expected = build_failure_receipt(repo)
        assert value == expected
        unsigned = dict(value)
        self_digest = unsigned.pop("receipt_self_sha256")
        domain = unsigned.pop("receipt_domain_sha256")
        assert _is_sha256(domain) and _is_sha256(self_digest)
        assert _seal(unsigned) == value
        return True
    except BaseException:
        return False


def persist_failure_receipt(repo: Path) -> Path:
    value = build_failure_receipt(repo)
    if not validate_failure_receipt(value, repo):
        _fail("receipt validation")
    raw = _canonical(value) + b"\n"
    descriptor = os.open(
        RECEIPT,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC | os.O_NOFOLLOW,
        0o600,
    )
    try:
        os.fchmod(descriptor, 0o600)
        view = memoryview(raw)
        while view:
            written = os.write(descriptor, view)
            if written <= 0:
                _fail("receipt write")
            view = view[written:]
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    directory = os.open(
        OUTPUT,
        os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW,
    )
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    persisted, _ = _read_regular(RECEIPT, 0o600)
    loaded = json.loads(persisted)
    if persisted != _canonical(loaded) + b"\n" or not validate_failure_receipt(
        loaded,
        repo,
    ):
        _fail("receipt readback")
    return RECEIPT
