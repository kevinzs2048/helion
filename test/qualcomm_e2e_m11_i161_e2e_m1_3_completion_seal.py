"""Off-board completion seal for the connected GPT-2 physical matrix."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import stat
from typing import NoReturn

from test import qualcomm_e2e_m11_i160_i159_physical_success_audit as physical


CONTRACT_ID = "helion.qualcomm.e2e.m11.i161.e2e-m1-3-completion-seal.v1"
SCHEMA = 1
STATUS = "E2E_M1_3_PHYSICAL_PASS_OFFBOARD_SEALED_RELEASE_BLOCKED"
EVIDENCE = Path("/home/kevin/.helion/i161-offboard-completion-seal-1")
RECEIPT = EVIDENCE / "i161_e2e_m1_3_completion_seal.json"
I161_PRODUCTION = Path("test/qualcomm_e2e_m11_i161_e2e_m1_3_completion_seal.py")
I161_TEST = Path(
    "test/test_qualcomm_hexagon_e2e_m11_i161_e2e_m1_3_completion_seal.py"
)
I159_PRODUCTION_SHA256 = physical.I159_PRODUCTION_SHA256
I159_TEST_SHA256 = physical.I159_TEST_SHA256
I160_PRODUCTION_SHA256 = (
    "d27fd2f09ec5165fd46b68fa992654fafb819c9827bf7219bddbcaa526ecd26f"
)
I160_TEST_SHA256 = (
    "7de206cc226573a7d1975ac02b20e8a3364e7ca3565debfd29417c79592aef4e"
)
PHYSICAL_RECEIPT_RAW_SHA256 = (
    "c0a95ba831a9d3a1ce6506a3fe1edbd615d5672a287ee85e4618cd06da7e1c97"
)
PHYSICAL_RECEIPT_SELF_SHA256 = (
    "694c790201064a098f9bbf03dc66bb155c69c1d5f6ebcf42c03af610a0b0049a"
)
SOURCE_PATHS = (
    physical.I159_PRODUCTION,
    physical.I159_TEST,
    physical.I160_PRODUCTION,
    physical.I160_TEST,
    I161_PRODUCTION,
    I161_TEST,
)
EXPECTED_OUTPUT_FILES = frozenset(
    {
        "0-ascii.stderr",
        "0-ascii.stdout",
        "1-cjk.stderr",
        "1-cjk.stdout",
        "2-emoji.stderr",
        "2-emoji.stdout",
        "adb-board-platform.stderr",
        "adb-board-platform.stdout",
        "adb-connect.stderr",
        "adb-connect.stdout",
        "adb-get-state.stderr",
        "adb-get-state.stdout",
        "adb-machine.stderr",
        "adb-machine.stdout",
        "adb-product-model.stderr",
        "adb-product-model.stdout",
        physical.RECEIPT.name,
        "preboard.json",
    }
)
PYTHON_EXCEPTION_LINE = re.compile(
    rb"(?m)^(?:[A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception)):\s"
)


class I161SealError(RuntimeError):
    """A fail-closed I161 completion-seal refusal."""


def _fail(reason: str) -> NoReturn:
    raise I161SealError(f"i161 seal refused: {reason}") from None


def _canonical(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _state(value: os.stat_result) -> tuple[int, ...]:
    return (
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


def _read_regular(path: Path, mode: int) -> tuple[bytes, os.stat_result]:
    try:
        before = os.lstat(path)
        raw = path.read_bytes()
        after = os.lstat(path)
    except OSError:
        _fail("regular evidence")
    if (
        not stat.S_ISREG(before.st_mode)
        or stat.S_ISLNK(before.st_mode)
        or before.st_uid != os.getuid()
        or stat.S_IMODE(before.st_mode) != mode
        or before.st_nlink != 1
        or _state(before) != _state(after)
        or len(raw) != before.st_size
    ):
        _fail("regular evidence identity")
    return raw, before


def _file_evidence(path: Path, mode: int) -> dict[str, object]:
    raw, observed = _read_regular(path, mode)
    return {
        "device": observed.st_dev,
        "inode": observed.st_ino,
        "mode": stat.S_IMODE(observed.st_mode),
        "raw_sha256": _sha256(raw),
        "size": len(raw),
    }


def _source_files(repo: Path) -> dict[str, str]:
    result = {
        str(path): _sha256(_read_regular(repo / path, 0o664)[0])
        for path in SOURCE_PATHS
    }
    expected = {
        str(physical.I159_PRODUCTION): I159_PRODUCTION_SHA256,
        str(physical.I159_TEST): I159_TEST_SHA256,
        str(physical.I160_PRODUCTION): I160_PRODUCTION_SHA256,
        str(physical.I160_TEST): I160_TEST_SHA256,
    }
    if any(result[name] != digest for name, digest in expected.items()):
        _fail("historical source drift")
    return result


def validate_nonfatal_stderr(raw: object, evidence: object) -> bool:
    if (
        type(raw) is not bytes
        or type(evidence) is not dict
        or set(evidence)
        != {"device", "inode", "mode", "name", "raw_sha256", "size"}
        or evidence["mode"] != 0o600
        or evidence["size"] != len(raw)
        or evidence["raw_sha256"] != _sha256(raw)
    ):
        _fail("stderr binding")
    traceback, error = (
        physical.parent.old.i149.i148.i147.i146._stderr_fatal_markers(raw)
    )
    if traceback or error or PYTHON_EXCEPTION_LINE.search(raw):
        _fail("fatal stderr")
    return True


def _physical_receipt(repo: Path) -> tuple[bytes, dict[str, object]]:
    raw, _ = _read_regular(physical.RECEIPT, 0o600)
    try:
        value = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError):
        _fail("physical receipt JSON")
    if (
        _sha256(raw) != PHYSICAL_RECEIPT_RAW_SHA256
        or raw != physical._canonical(value) + b"\n"
        or value.get("receipt_self_sha256") != PHYSICAL_RECEIPT_SELF_SHA256
        or not physical.validate_receipt(value, repo)
        or value.get("physical_pass") is not True
        or value.get("case_count") != 3
        or value.get("lease", {}).get("released") is not True
        or value.get("retry_authorized") is not False
    ):
        _fail("physical receipt binding")
    for case in value["case_results"]:
        path = physical.OUTPUT / case["stderr"]["name"]
        stderr, _ = _read_regular(path, 0o600)
        validate_nonfatal_stderr(stderr, case["stderr"])
    return raw, value


def _output_inventory() -> tuple[dict[str, dict[str, object]], str]:
    root = os.lstat(physical.OUTPUT)
    run_cwd = os.lstat(physical.OUTPUT / "run-cwd")
    names = {path.name for path in physical.OUTPUT.iterdir()}
    if (
        not stat.S_ISDIR(root.st_mode)
        or stat.S_IMODE(root.st_mode) != 0o700
        or root.st_uid != os.getuid()
        or names != EXPECTED_OUTPUT_FILES | {"run-cwd"}
        or not stat.S_ISDIR(run_cwd.st_mode)
        or stat.S_IMODE(run_cwd.st_mode) != 0o700
        or run_cwd.st_uid != os.getuid()
        or any((physical.OUTPUT / "run-cwd").iterdir())
    ):
        _fail("output inventory geometry")
    inventory = {
        name: _file_evidence(physical.OUTPUT / name, 0o600)
        for name in sorted(EXPECTED_OUTPUT_FILES)
    }
    return inventory, _sha256(_canonical(inventory))


def build_seal(repo: Path) -> dict[str, object]:
    physical_raw, physical_value = _physical_receipt(repo)
    inventory, inventory_sha256 = _output_inventory()
    unsigned = {
        "board_identity_sha256": physical_value["board_identity_sha256"],
        "case_count": 3,
        "completion_state": "PHYSICAL_PASS",
        "contract_id": CONTRACT_ID,
        "device": physical_value["device"],
        "fresh_install_plan_sha256": physical_value[
            "fresh_install_result"
        ]["plan_sha256"],
        "host_receipt_raw_sha256": physical_value[
            "host_receipt_raw_sha256"
        ],
        "i159_parent_receipt_bug_contained": True,
        "i161_board_contacted": False,
        "i161_process_executed": False,
        "lease": physical_value["lease"],
        "output_inventory": inventory,
        "output_inventory_sha256": inventory_sha256,
        "physical_receipt_raw_sha256": _sha256(physical_raw),
        "physical_receipt_self_sha256": physical_value[
            "receipt_self_sha256"
        ],
        "qualification_authorized": False,
        "release_blocked": True,
        "schema": SCHEMA,
        "source_files": _source_files(repo),
        "status": STATUS,
    }
    return {**unsigned, "receipt_self_sha256": _sha256(_canonical(unsigned))}


def validate_seal(value: object, repo: Path) -> bool:
    try:
        assert type(value) is dict
        unsigned = dict(value)
        self_digest = unsigned.pop("receipt_self_sha256")
        assert self_digest == _sha256(_canonical(unsigned))
        return value == build_seal(repo)
    except BaseException:
        return False


def persist_seal(repo: Path) -> Path:
    if EVIDENCE.exists():
        _fail("seal evidence requires absent")
    value = build_seal(repo)
    if not validate_seal(value, repo):
        _fail("seal validation")
    raw = _canonical(value) + b"\n"
    parent_fd = os.open(
        EVIDENCE.parent,
        os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW,
    )
    directory_fd = -1
    try:
        os.mkdir(EVIDENCE.name, 0o700, dir_fd=parent_fd)
        os.fsync(parent_fd)
        directory_fd = os.open(
            EVIDENCE.name,
            os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW,
            dir_fd=parent_fd,
        )
        os.fchmod(directory_fd, 0o700)
        physical.parent._write_once(directory_fd, RECEIPT.name, raw)
    finally:
        if directory_fd >= 0:
            os.close(directory_fd)
        os.close(parent_fd)
    return RECEIPT
