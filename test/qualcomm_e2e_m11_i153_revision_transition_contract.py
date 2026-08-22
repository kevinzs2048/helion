"""Historical-receipt adapter for the I150-I152 revision transition."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import stat
from typing import Final, NoReturn

from test import (
    qualcomm_e2e_m11_i150_installed_utf8_matrix_physical_board_once as i150,
)
from test import qualcomm_e2e_m11_i151_packaging_extra_parent as i151
from test import qualcomm_e2e_m11_i152_exact_wheelhouse_parent as i152


CONTRACT_ID: Final = "helion.qualcomm.e2e.m11.i153.revision_transition.v1"
I150_TRANSITION_TESTS: Final = (
    "test/test_qualcomm_hexagon_e2e_m11_i150_installed_utf8_matrix_parent.py",
    "test/test_qualcomm_hexagon_e2e_m11_i150_source_seal.py",
)
I152_TRANSITION_FILES: Final = (
    "test/test_qualcomm_hexagon_e2e_m11_i152_exact_wheelhouse_parent.py",
    "test/test_qualcomm_hexagon_e2e_m11_i152_source_seal.py",
)
SOURCE_FILES: Final = i152.SOURCE_FILES + (
    "test/qualcomm_e2e_m11_i153_revision_transition_contract.py",
)
CURRENT_RECEIPT: Final = Path(
    "/home/kevin/.helion/i153-revision-transition-20260816/"
    "i153_revision_transition_receipt.json"
)
CURRENT_RECEIPT_SCHEMA: Final = (
    "qualcomm-e2e-m11-i153-revision-transition-code-gate-v1"
)
CURRENT_RECEIPT_FIELDS: Final = {
    "schema",
    "contract_id",
    "board_or_adb_executed",
    "network_access_used",
    "package_install_executed",
    "pip_subcommand_executed",
    "physical_pass",
    "release_blocked",
    "qualification_authorized",
    "historical_receipt_raw_sha256s",
    "current_validators_passed",
    "initial_product_drift",
    "source_count",
    "source_map_sha256",
    "receipt_domain_sha256",
    "receipt_self_sha256",
}


class I153RevisionTransitionError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class FrozenReceiptAnchor:
    path: Path
    raw_sha256: str
    schema: str
    receipt_self_sha256: str
    source_count: int
    source_map_sha256: str
    ensure_ascii: bool
    domain_prefix: bytes
    self_prefix: bytes


@dataclass(frozen=True, slots=True)
class RevisionTransitionAudit:
    contract_id: str
    historical_receipts: tuple[str, ...]
    initial_product_drift: tuple[str, ...]
    i150_current_drift: tuple[str, ...]
    i151_current_drift: tuple[str, ...]
    i152_current_drift: tuple[str, ...]
    current_validators_passed: tuple[bool, ...]
    source_count: int
    source_map_sha256: str


I150_ANCHOR: Final = FrozenReceiptAnchor(
    i151.contract.I150_RECEIPT,
    i151.contract.I150_RAW_SHA256,
    i150.SCHEMA,
    i151.contract.I150_SELF_SHA256,
    138,
    i151.contract.I150_SOURCE_MAP_SHA256,
    False,
    b"helion.qualcomm.e2e.m11.i150.installed-utf8.receipt.domain.v1\0",
    b"helion.qualcomm.e2e.m11.i150.installed-utf8.receipt.self.v1\0",
)
I151_ANCHOR: Final = FrozenReceiptAnchor(
    Path(
        "/home/kevin/.helion/i151-packaging-extra-evidence-20260811/"
        "i151_packaging_extra_code_gate_receipt.json"
    ),
    "edcbc53008eb66b724e0fb94118b42fe310b5dc1144abb415fe69cf0ae1087a8",
    i151.SCHEMA,
    "4cf6012b0195e4d6fafbfe98a89ef6be6550a9f9b0b481cc8b2f12036758c030",
    144,
    "6ebd5ae717ba84e2dd83b939dd02515e8354db61a0bd8ea2779de27cdcb68bdc",
    True,
    b"helion.qualcomm.e2e.m11.i151.packaging.extra.domain.v1\0",
    b"helion.qualcomm.e2e.m11.i151.packaging.extra.self.v1\0",
)
I152_ANCHOR: Final = FrozenReceiptAnchor(
    i152.EVIDENCE_ROOT / i152.RECEIPT_BASENAME,
    "e6822c207e084148bcd5a921502421a8e2c7faf8364050e9a6242a328f1e73f7",
    i152.SCHEMA,
    "116aa5d17360fc0dc0e3be46dd5add17474fbed7cae78bd28f8885d3db135f50",
    149,
    "9a52d75f8ae66d2400fc3db1c94132481b38d16b8f5777463f483ad892e6b50a",
    True,
    b"helion.qualcomm.e2e.m11.i152.wheelhouse.domain.v1\0",
    b"helion.qualcomm.e2e.m11.i152.wheelhouse.self.v1\0",
)
ANCHORS: Final = (I150_ANCHOR, I151_ANCHOR, I152_ANCHOR)


def _fail(reason: str) -> NoReturn:
    raise I153RevisionTransitionError(
        f"i153 revision transition refused: {reason}"
    ) from None


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _canonical(value: object, *, ensure_ascii: bool = True) -> bytes:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=ensure_ascii,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("ascii" if ensure_ascii else "utf-8")


def _source_hashes(repo: Path) -> dict[str, str]:
    if not repo.is_absolute() or not repo.is_dir() or repo.is_symlink():
        _fail("repository path")
    result = {}
    for relative in SOURCE_FILES:
        path = repo / relative
        if not path.is_file() or path.is_symlink():
            _fail(f"source path: {relative}")
        result[relative] = _sha256(path.read_bytes())
    return result


def validate_frozen_receipt(anchor: FrozenReceiptAnchor) -> dict[str, object]:
    if (
        type(anchor) is not FrozenReceiptAnchor
        or not anchor.path.is_absolute()
        or not anchor.path.is_file()
        or anchor.path.is_symlink()
        or anchor.path.stat().st_uid != os.getuid()
    ):
        _fail("historical receipt path")
    try:
        raw = anchor.path.read_bytes()
        value = json.loads(raw)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        _fail("historical receipt JSON")
    if type(value) is not dict:
        _fail("historical receipt root")
    source_files = value.get("source_files")
    if (
        _sha256(raw) != anchor.raw_sha256
        or raw != _canonical(value, ensure_ascii=anchor.ensure_ascii)
        or value.get("schema") != anchor.schema
        or value.get("receipt_self_sha256") != anchor.receipt_self_sha256
        or type(source_files) is not dict
        or len(source_files) != anchor.source_count
        or _sha256(_canonical(source_files, ensure_ascii=anchor.ensure_ascii))
        != anchor.source_map_sha256
    ):
        _fail("historical raw/canonical/schema/source binding")
    unsigned = dict(value)
    domain = unsigned.get("receipt_domain_sha256")
    self_digest = unsigned.get("receipt_self_sha256")
    unsigned["receipt_domain_sha256"] = ""
    unsigned["receipt_self_sha256"] = ""
    expected_domain = _sha256(
        anchor.domain_prefix
        + _canonical(unsigned, ensure_ascii=anchor.ensure_ascii)
    )
    with_domain = dict(unsigned)
    with_domain["receipt_domain_sha256"] = expected_domain
    expected_self = _sha256(
        anchor.self_prefix
        + _canonical(with_domain, ensure_ascii=anchor.ensure_ascii)
    )
    if domain != expected_domain or self_digest != expected_self:
        _fail("historical receipt seal")
    return value


def _drift(
    historical: dict[str, object],
    current: dict[str, str],
) -> tuple[str, ...]:
    source_files = historical["source_files"]
    if type(source_files) is not dict or set(source_files) != set(current):
        _fail("source inventory")
    return tuple(
        name for name in current if source_files[name] != current[name]
    )


def audit_revision_transition(repo: Path) -> RevisionTransitionAudit:
    historical_i150, historical_i151, historical_i152 = (
        validate_frozen_receipt(anchor) for anchor in ANCHORS
    )
    current_i150 = i150._source_hashes(repo)
    current_i151 = i151._source_hashes(repo)
    current_i152 = i152._source_hashes(repo)
    i150_drift = _drift(historical_i150, current_i150)
    i151_drift = _drift(historical_i151, current_i151)
    i152_drift = _drift(historical_i152, current_i152)
    transition_tests = tuple(sorted(I150_TRANSITION_TESTS))
    expected_i150 = tuple(sorted(("pyproject.toml", *transition_tests)))
    expected_i151 = transition_tests
    expected_i152 = tuple(sorted((*transition_tests, *I152_TRANSITION_FILES)))
    if (
        tuple(sorted(i150_drift)) != expected_i150
        or tuple(sorted(i151_drift)) != expected_i151
        or tuple(sorted(i152_drift)) != expected_i152
    ):
        _fail("authorized transition drift")
    validator_results = (
        i150.validate_receipt(historical_i150),
        i151.validate_receipt(historical_i151),
        i152.validate_receipt(historical_i152),
    )
    if validator_results != (False, False, False):
        _fail("historical receipt accepted as current")
    sources = _source_hashes(repo)
    return RevisionTransitionAudit(
        CONTRACT_ID,
        tuple(anchor.schema for anchor in ANCHORS),
        ("pyproject.toml",),
        tuple(sorted(i150_drift)),
        tuple(sorted(i151_drift)),
        tuple(sorted(i152_drift)),
        validator_results,
        len(sources),
        _sha256(_canonical(sources)),
    )


def validate_current_receipt(repo: Path) -> dict[str, object]:
    if (
        not CURRENT_RECEIPT.is_absolute()
        or not CURRENT_RECEIPT.is_file()
        or CURRENT_RECEIPT.is_symlink()
        or CURRENT_RECEIPT.stat().st_uid != os.getuid()
        or not stat.S_ISREG(CURRENT_RECEIPT.stat().st_mode)
        or stat.S_IMODE(CURRENT_RECEIPT.stat().st_mode) != 0o600
        or CURRENT_RECEIPT.stat().st_nlink != 1
    ):
        _fail("current receipt path")
    try:
        raw = CURRENT_RECEIPT.read_bytes()
        value = json.loads(raw)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        _fail("current receipt JSON")
    if type(value) is not dict or raw != _canonical(value) + b"\n":
        _fail("current receipt canonical bytes")
    audit = audit_revision_transition(repo)
    if (
        set(value) != CURRENT_RECEIPT_FIELDS
        or value["schema"] != CURRENT_RECEIPT_SCHEMA
        or value["contract_id"] != CONTRACT_ID
        or value["board_or_adb_executed"] is not False
        or value["network_access_used"] is not False
        or value["package_install_executed"] is not False
        or value["pip_subcommand_executed"] is not False
        or value["physical_pass"] is not False
        or value["release_blocked"] is not True
        or value["qualification_authorized"] is not False
        or value["historical_receipt_raw_sha256s"]
        != [anchor.raw_sha256 for anchor in ANCHORS]
        or value["current_validators_passed"] != [False, False, False]
        or value["initial_product_drift"] != ["pyproject.toml"]
        or value["source_count"] != audit.source_count
        or value["source_map_sha256"] != audit.source_map_sha256
    ):
        _fail("current receipt payload")
    unsigned = dict(value)
    domain = unsigned["receipt_domain_sha256"]
    self_digest = unsigned["receipt_self_sha256"]
    unsigned["receipt_domain_sha256"] = ""
    unsigned["receipt_self_sha256"] = ""
    expected_domain = _sha256(
        b"helion.qualcomm.e2e.m11.i153.transition.domain.v1\0"
        + _canonical(unsigned)
    )
    with_domain = dict(unsigned)
    with_domain["receipt_domain_sha256"] = expected_domain
    expected_self = _sha256(
        b"helion.qualcomm.e2e.m11.i153.transition.self.v1\0"
        + _canonical(with_domain)
    )
    if domain != expected_domain or self_digest != expected_self:
        _fail("current receipt seal")
    return value
