"""Offline success audit for the consumed I159 connected physical run."""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import stat
from typing import NoReturn

from test import (
    qualcomm_e2e_m11_i159_fresh_exact46_connected_physical_board_once as parent,
)


CONTRACT_ID = "helion.qualcomm.e2e.m11.i160.i159-success-audit.v1"
SCHEMA = 1
STATUS = "I159_PHYSICAL_CASES_PASS_RECEIPT_VALIDATOR_BUG_RELEASED"
OUTPUT = parent.DEFAULT_OUTPUT
RECEIPT = OUTPUT / "i160_i159_physical_success_receipt.json"
LEDGER = Path("/home/kevin/helion-int8-relay/team2/.board_lock_ledger.jsonl")
LOCK = Path("/home/kevin/helion-int8-relay/team2/.board_lock")
I159_PRODUCTION = Path(
    "test/qualcomm_e2e_m11_i159_fresh_exact46_"
    "connected_physical_board_once.py"
)
I159_TEST = Path(
    "test/test_qualcomm_hexagon_e2e_m11_i159_fresh_exact46_"
    "connected_physical_board_once.py"
)
I160_PRODUCTION = Path(
    "test/qualcomm_e2e_m11_i160_i159_physical_success_audit.py"
)
I160_TEST = Path(
    "test/test_qualcomm_hexagon_e2e_m11_i160_i159_physical_success_audit.py"
)
I159_PRODUCTION_SHA256 = (
    "99bdcc4758e3789ca3ec27069fccd90cf6e957c3d9ea904d7d36ed8128fcf782"
)
I159_TEST_SHA256 = (
    "ac30118193b9e0bcb3621c9d84de1375cec8d331f8fb481a50b78416dc72fcba"
)
PREBOARD_SHA256 = (
    "c244f1f8af950d5d7cb04e7ba9b42ec9f4a52ac98726d8aa57e77bfa95c7b0bb"
)
ACQUIRE_SHA256 = (
    "232b1d365c56140b87e80afd36631cb77bf1b3d13249fa75a944126d033cdc9d"
)
RELEASE_SHA256 = (
    "861065df0129f4401c700fbf8988042e3f15f518f93cb1eca04f6e8a49deb783"
)
SOURCE_PATHS = (I159_PRODUCTION, I159_TEST, I160_PRODUCTION, I160_TEST)


class I160AuditError(RuntimeError):
    """A fail-closed I160 success-audit refusal."""


def _fail(reason: str) -> NoReturn:
    raise I160AuditError(f"i160 audit refused: {reason}") from None


def _canonical(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _read_regular(path: Path, mode: int) -> tuple[bytes, os.stat_result]:
    try:
        before = os.lstat(path)
        raw = path.read_bytes()
        after = os.lstat(path)
    except OSError:
        _fail("evidence file")
    state = lambda value: (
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
        not stat.S_ISREG(before.st_mode)
        or stat.S_ISLNK(before.st_mode)
        or before.st_uid != os.getuid()
        or stat.S_IMODE(before.st_mode) != mode
        or before.st_nlink != 1
        or state(before) != state(after)
        or len(raw) != before.st_size
    ):
        _fail("evidence identity")
    return raw, before


def _file_evidence(path: Path, mode: int = 0o600) -> dict[str, object]:
    raw, observed = _read_regular(path, mode)
    return {
        "device": observed.st_dev,
        "inode": observed.st_ino,
        "mode": stat.S_IMODE(observed.st_mode),
        "name": path.name,
        "raw_sha256": _sha256(raw),
        "size": len(raw),
    }


def _source_files(repo: Path) -> dict[str, str]:
    result = {
        str(path): _sha256(_read_regular(repo / path, 0o664)[0])
        for path in SOURCE_PATHS
    }
    if (
        result[str(I159_PRODUCTION)] != I159_PRODUCTION_SHA256
        or result[str(I159_TEST)] != I159_TEST_SHA256
    ):
        _fail("I159 source drift")
    return result


def _preboard(repo: Path) -> dict[str, object]:
    raw, observed = _read_regular(OUTPUT / "preboard.json", 0o600)
    try:
        value = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError):
        _fail("preboard json")
    if (
        _sha256(raw) != PREBOARD_SHA256
        or raw != parent._canonical(value) + b"\n"
        or value.get("contract_id") != parent.CONTRACT_ID
        or value.get("device") != parent.BOARD_DEVICE
        or value.get("board_contacted") is not False
        or value.get("physical_board_executed") is not False
        or value.get("explicit_go_required") is not True
        or value.get("source_files")[-2:]
        != [
            [str(I159_PRODUCTION), I159_PRODUCTION_SHA256],
            [str(I159_TEST), I159_TEST_SHA256],
        ]
        or parent._source_files(repo) != dict(value["source_files"])
        or len(value.get("adb_commands", ())) != 5
        or len(value.get("commands", ())) != 3
    ):
        _fail("preboard binding")
    return {
        **_file_evidence(OUTPUT / "preboard.json"),
        "contract_id": value["contract_id"],
    }


def _adb_logs() -> dict[str, dict[str, object]]:
    expected = {
        "adb-connect.stdout": f"connected to {parent.BOARD_DEVICE}\n".encode(),
        "adb-connect.stderr": parent.ADB_DAEMON_START_STDERR,
        "adb-get-state.stdout": b"device\n",
        "adb-get-state.stderr": b"",
        "adb-product-model.stdout": b"RhinoPi-X1\n",
        "adb-product-model.stderr": b"",
        "adb-board-platform.stdout": b"kalama\n",
        "adb-board-platform.stderr": b"",
        "adb-machine.stdout": b"aarch64\n",
        "adb-machine.stderr": b"",
    }
    result = {}
    for name, expected_raw in expected.items():
        path = OUTPUT / name
        raw, _ = _read_regular(path, 0o600)
        if raw != expected_raw:
            _fail("ADB log bytes")
        result[name] = _file_evidence(path)
    return result


def _case_results() -> list[dict[str, object]]:
    result = []
    snapshot = Path(
        "/home/kevin/.cache/huggingface/hub/"
        "models--openai-community--gpt2/snapshots/"
        "607a30d783dfa663caf39e06633721c8d4cfcd7e"
    )
    for index, case in enumerate(parent.matrix.CASES):
        stdout_path = OUTPUT / f"{index}-{case.name}.stdout"
        stderr_path = OUTPUT / f"{index}-{case.name}.stderr"
        stdout, _ = _read_regular(stdout_path, 0o600)
        stderr, _ = _read_regular(stderr_path, 0o600)
        traceback, error = (
            parent.old.i149.i148.i147.i146._stderr_fatal_markers(stderr)
        )
        if stdout != case.expected_stdout or traceback or error or not stderr:
            _fail(f"{case.name} result")
        result.append(
            {
                "command": list(parent.console_argv(snapshot, case)),
                "exit_code": 0,
                "name": case.name,
                "prompt": case.prompt,
                "stderr": _file_evidence(stderr_path),
                "stderr_error_detected": error,
                "stderr_traceback_detected": traceback,
                "stdout": _file_evidence(stdout_path),
                "stdout_exact": True,
                "stdout_hex": stdout.hex(),
            }
        )
    return result


def _lease() -> dict[str, object]:
    raw, _ = _read_regular(LEDGER, 0o664)
    selected = []
    for line_number, line in enumerate(raw.splitlines(keepends=True), 1):
        try:
            value = json.loads(line)
        except (UnicodeDecodeError, json.JSONDecodeError):
            _fail("ledger json")
        if value.get("purpose") == parent.PURPOSE:
            selected.append((line_number, line, value))
    if len(selected) != 2 or LOCK.exists():
        _fail("lease count or live lock")
    acquire_number, acquire_raw, acquire = selected[0]
    release_number, release_raw, release = selected[1]
    if (
        acquire["event"] != "ACQUIRE"
        or release["event"] != "RELEASE"
        or acquire["token"] != release["token"]
        or acquire["purpose"] != parent.PURPOSE
        or acquire["board_device"] != parent.BOARD_DEVICE
        or acquire["holder"] != "A"
        or _sha256(acquire_raw) != ACQUIRE_SHA256
        or _sha256(release_raw) != RELEASE_SHA256
    ):
        _fail("lease binding")
    return {
        "acquire_line": acquire_number,
        "acquire_raw_sha256": ACQUIRE_SHA256,
        "release_line": release_number,
        "release_raw_sha256": RELEASE_SHA256,
        "released": True,
        "token_sha256": _sha256(acquire["token"].encode()),
    }


def build_receipt(repo: Path) -> dict[str, object]:
    if (OUTPUT / parent.RECEIPT_NAME).exists():
        _fail("I159 parent receipt must be absent")
    host_raw, host_value = parent._host_receipt(repo)
    result = parent._verify_fresh_target(repo)
    output = os.lstat(OUTPUT)
    if (
        not stat.S_ISDIR(output.st_mode)
        or stat.S_IMODE(output.st_mode) != 0o700
        or output.st_uid != os.getuid()
    ):
        _fail("output identity")
    unsigned = {
        "adb_logs": _adb_logs(),
        "adb_server_stopped_after": True,
        "attempt_consumed": True,
        "board_identity_sha256": parent.BOARD_IDENTITY_SHA256,
        "case_count": 3,
        "case_results": _case_results(),
        "contract_id": CONTRACT_ID,
        "device": parent.BOARD_DEVICE,
        "fresh_install_result": asdict(result),
        "host_receipt_raw_sha256": _sha256(host_raw),
        "host_receipt_self_sha256": host_value["receipt_self_sha256"],
        "i159_parent_receipt_written": False,
        "i159_receipt_failure": "NONEMPTY_NONFATAL_STDERR_VALIDATOR_BUG",
        "lease": _lease(),
        "output_device": output.st_dev,
        "output_inode": output.st_ino,
        "physical_board_executed": True,
        "physical_pass": True,
        "preboard": _preboard(repo),
        "qualification_authorized": False,
        "release_blocked": True,
        "retry_authorized": False,
        "schema": SCHEMA,
        "source_files": _source_files(repo),
        "status": STATUS,
    }
    self_digest = _sha256(_canonical(unsigned))
    return {**unsigned, "receipt_self_sha256": self_digest}


def validate_receipt(value: object, repo: Path) -> bool:
    try:
        assert type(value) is dict
        self_digest = value["receipt_self_sha256"]
        unsigned = dict(value)
        unsigned.pop("receipt_self_sha256")
        assert self_digest == _sha256(_canonical(unsigned))
        expected = build_receipt(repo)
        return value == expected
    except BaseException:
        return False


def persist_receipt(repo: Path) -> Path:
    if RECEIPT.exists():
        _fail("receipt requires absent")
    value = build_receipt(repo)
    if not validate_receipt(value, repo):
        _fail("receipt validation")
    raw = _canonical(value) + b"\n"
    directory_fd = os.open(
        OUTPUT,
        os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW,
    )
    try:
        parent._write_once(directory_fd, RECEIPT.name, raw)
    finally:
        os.close(directory_fd)
    return RECEIPT
