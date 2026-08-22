"""Host-only contract primitives for fresh-venv origin qualification."""

from __future__ import annotations

from dataclasses import dataclass, replace
import errno
from enum import Enum
from functools import wraps
import hashlib
import json
import os
from pathlib import PurePosixPath
import re
import shlex
import stat
import types
from typing import Callable, NoReturn


CONTRACT_ID = "helion.qualcomm.e2e.m11.i155.fresh-venv-origin.v1"
I154_PRODUCTION_PATH = (
    "test/qualcomm_e2e_m11_i154_stdlib_wheel_installer.py"
)
I154_PRODUCTION_SHA256 = (
    "3f79bf0025ed1a201699857847a7e6cf03b3bc4ef816d3bae96e7cfaf644716c"
)
I154_TEST_PATH = (
    "test/test_qualcomm_hexagon_e2e_m11_i154_stdlib_wheel_installer.py"
)
I154_TEST_SHA256 = (
    "cb0907accf6fe5aae0779604e2345ecb37f33e9291f7e00e6311f1c3ce068f39"
)
I153_RECEIPT_RAW_SHA256 = (
    "f7725fb22dc13b9aac493bc64e41efd0751224c6203f33574701653df80d8677"
)
B0_PARENT_PRODUCTION_PATH = (
    "test/qualcomm_e2e_m11_i155_fresh_venv_origin_contract.py"
)
B0_PARENT_PRODUCTION_SHA256 = (
    "21c7946f2e338c0abfc56c8bbf28f60683f1646d5de3ec74ac49bf9636ae8ecd"
)
B0_PARENT_TEST_PATH = (
    "test/test_qualcomm_hexagon_e2e_m11_i155_fresh_venv_origin_contract.py"
)
B0_PARENT_TEST_SHA256 = (
    "f26ce636c3a66adc4e03fbe1897392770e70ff93e54a5600ea9e6ad9cc26b0d3"
)
B1_PARENT_PRODUCTION_SHA256 = (
    "0592a459399c5bcf379a2c9234eba7154c4b44f3ca0a3bcbf59bb089c790b77b"
)
B1_PARENT_TEST_SHA256 = (
    "1858eed885813f126b34abff4da600d929d4b0b579d96a0d22cbd46982f73c24"
)
APPROVED_FRESH_VENV_ROOT = "/home/kevin/.helion"
B2_TARGET_ROOT = "/home/kevin/.helion/i155-b2-attempt-1"
B2_EVIDENCE_ROOT = "/home/kevin/.helion/i155-b2-evidence-1"
B2_RECEIPT_PATH = f"{B2_EVIDENCE_ROOT}/creation.json"
B2_SNAPSHOT_PATH = f"{B2_EVIDENCE_ROOT}/snapshot.json"
VENV_AUTHORITY_ROOT = "/home/kevin/miniconda3/envs/main/lib/python3.11/venv"
VENV_AUTHORITY_DIRECTORY_UID = 1000
VENV_AUTHORITY_DIRECTORY_MODE = 0o775
SITE_PACKAGES_RELATIVE = "lib/python3.11/site-packages"
MAX_SNAPSHOT_ENTRIES = 4096
MAX_SNAPSHOT_DEPTH = 16
MAX_SNAPSHOT_PATH_BYTES = 1024 * 1024
MAX_SNAPSHOT_REGULAR_BYTES = 128 * 1024 * 1024
MAX_PYVENV_CFG_BYTES = 16 * 1024
MAX_CHILD_JSON_BYTES = 1024 * 1024
MAX_STRING_BYTES = 4096
MAX_STRING_LIST_ITEMS = 4096
FACT_KINDS = (
    "bool",
    "nonnegative_int",
    "sha256",
    "relative_posix",
    "string",
    "string_list",
)
COMMAND_PHASES = ("origin", "metadata", "cli")
CHILD_ENV_KEYS = (
    "HOME",
    "PATH",
    "PYTHONDONTWRITEBYTECODE",
    "PYTHONHASHSEED",
    "PYTHONNOUSERSITE",
)
_SAFE_ID = re.compile(r"[a-z][a-z0-9_.-]{0,127}\Z")
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")


class I155ContractError(ValueError):
    """A fail-closed I155 contract refusal."""


class QualificationState(str, Enum):
    CREATED = "CREATED"
    INSTALLED = "INSTALLED"
    STATIC_VERIFIED = "STATIC_VERIFIED"
    ORIGIN_VERIFIED = "ORIGIN_VERIFIED"
    CLI_VERIFIED = "CLI_VERIFIED"
    PHYSICAL_BLOCKED = "PHYSICAL_BLOCKED"


QUALIFICATION_STATES = tuple(state.value for state in QualificationState)


@dataclass(frozen=True, slots=True)
class ParentPins:
    i154_production_path: str = I154_PRODUCTION_PATH
    i154_production_sha256: str = I154_PRODUCTION_SHA256
    i154_test_path: str = I154_TEST_PATH
    i154_test_sha256: str = I154_TEST_SHA256
    i153_receipt_raw_sha256: str = I153_RECEIPT_RAW_SHA256


PARENT_PINS = ParentPins()


@dataclass(frozen=True, slots=True)
class BaseInterpreterFacts:
    invoke_path: str
    resolved_path: str
    sha256: str
    implementation: str
    version: str
    system: str
    machine: str
    platform_tag: str


@dataclass(frozen=True, slots=True)
class BaseInterpreterRuntimeEvidence:
    invoke_target: str
    invoke_device: int
    invoke_inode: int
    invoke_uid: int
    invoke_gid: int
    invoke_mode: int
    invoke_nlink: int
    invoke_size: int
    invoke_ctime_ns: int
    invoke_mtime_ns: int
    resolved: CreatedNodeEvidence
    evidence_sha256: str


BASE_INTERPRETER = BaseInterpreterFacts(
    "/home/kevin/miniconda3/envs/main/bin/python",
    "/home/kevin/miniconda3/envs/main/bin/python3.11",
    "4e91ed2996061bd2697608978dc3ba3e7f7e94d875d7c9f487fb8382282e5235",
    "CPython",
    "3.11.15",
    "linux",
    "x86_64",
    "linux-x86_64",
)
BASE_INTERPRETER_SIZE = 25555040
VENV_AUTHORITY_BASE_INTERPRETER = BASE_INTERPRETER


@dataclass(frozen=True, slots=True)
class AuthorityFile:
    relative_path: str
    sha256: str
    size: int
    mode: int
    uid: int
    nlink: int


VENV_AUTHORITY_FILES = (
    AuthorityFile(
        "__init__.py",
        "8671bc5810ee3e52a5ae7aa3b625764688cf12513b2f8e1b0b82aaec93f118a6",
        26323,
        0o664,
        1000,
        2,
    ),
    AuthorityFile(
        "scripts/common/Activate.ps1",
        "3795a060dea7d621320d6d841deb37591fadf7f5592c5cb2286f9867af0e91df",
        9033,
        0o664,
        1000,
        2,
    ),
    AuthorityFile(
        "scripts/common/activate",
        "3fcfc8c48cb6210e2e73d69d0d758c87e5b44d0aba6ad422b458d001bdb8d263",
        1709,
        0o664,
        1000,
        2,
    ),
    AuthorityFile(
        "scripts/posix/activate.csh",
        "36f88a305c0ad1c92b46e47ee070f1ea375e7cfd1fdf727081734adc0f6767ba",
        933,
        0o664,
        1000,
        2,
    ),
    AuthorityFile(
        "scripts/posix/activate.fish",
        "10c67a991cfe4b0551adef183a73b900d445ed608b979357c3f72e6c890daf64",
        2209,
        0o664,
        1000,
        2,
    ),
)


@dataclass(frozen=True, slots=True)
class VenvAuthorityManifest:
    root: str
    directory_uid: int
    directory_mode: int
    files: tuple[AuthorityFile, ...]
    base_interpreter: BaseInterpreterFacts
    base_interpreter_size: int
    b1_production_sha256: str
    b1_test_sha256: str
    i154_production_sha256: str
    i154_test_sha256: str
    i153_receipt_raw_sha256: str
    manifest_sha256: str


@dataclass(frozen=True, slots=True)
class VenvAuthorityRuntimeFile:
    relative_path: str
    device: int
    inode: int
    uid: int
    gid: int
    mode: int
    nlink: int
    size: int
    ctime_ns: int
    mtime_ns: int
    sha256: str


@dataclass(frozen=True, slots=True)
class VenvAuthorityRuntimeEvidence:
    manifest_sha256: str
    root_device: int
    root_inode: int
    root_uid: int
    root_gid: int
    root_mode: int
    root_nlink: int
    root_size: int
    root_ctime_ns: int
    root_mtime_ns: int
    template_tree_sha256: str
    files: tuple[VenvAuthorityRuntimeFile, ...]
    evidence_sha256: str


@dataclass(frozen=True, slots=True)
class VenvAuthorityContent:
    relative_path: str
    raw: bytes
    sha256: str


@dataclass(frozen=True, slots=True)
class VenvAuthorityCapture:
    evidence: VenvAuthorityRuntimeEvidence
    contents: tuple[VenvAuthorityContent, ...]


@dataclass(frozen=True, slots=True)
class ExpectedFreshVenvEntry:
    path: str
    kind: str
    uid: int
    mode: int
    nlink: int
    size: int | None
    sha256: str
    target: str


@dataclass(frozen=True, slots=True)
class ExpectedFreshVenvTree:
    attempt_plan_sha256: str
    authority_evidence_sha256: str
    entries: tuple[ExpectedFreshVenvEntry, ...]
    tree_sha256: str


@dataclass(frozen=True, slots=True)
class FreshVenvPlan:
    contract_id: str
    b0_production_sha256: str
    b0_test_sha256: str
    approved_root: str
    i154_production_sha256: str
    i154_test_sha256: str
    i153_receipt_raw_sha256: str
    base_interpreter: BaseInterpreterFacts
    target_root: str
    python_path: str
    cfg_path: str
    requires_absent: bool
    system_site_packages: bool
    clear: bool
    symlinks: bool
    upgrade: bool
    with_pip: bool
    upgrade_deps: bool
    prompt: str | None
    plan_sha256: str


@dataclass(frozen=True, slots=True)
class AttemptPlan:
    contract_id: str
    b1_production_sha256: str
    b1_test_sha256: str
    fresh_plan: FreshVenvPlan
    fresh_plan_sha256: str
    attempt_id: int
    target_root: str
    evidence_root: str
    receipt_path: str
    snapshot_path: str
    target_requires_absent: bool
    evidence_requires_absent: bool
    no_retry: bool
    cleanup_exact_target: bool
    owner_uid: int
    target_mode: int
    evidence_dir_mode: int
    receipt_mode: int
    snapshot_mode: int
    venv_authority_manifest_sha256: str
    plan_sha256: str


@dataclass(frozen=True, slots=True)
class CreatedNodeEvidence:
    path: str
    kind: str
    device: int
    inode: int
    uid: int
    mode: int
    nlink: int
    size: int
    sha256: str


@dataclass(frozen=True, slots=True)
class SnapshotEntry:
    path: str
    kind: str
    uid: int
    mode: int
    nlink: int
    size: int
    sha256: str
    target: str


@dataclass(frozen=True, slots=True)
class DirectorySnapshot:
    entries: tuple[SnapshotEntry, ...]
    entry_count: int
    regular_bytes: int
    snapshot_sha256: str


@dataclass(frozen=True, slots=True)
class CreationSnapshotArtifact:
    schema: int
    contract_id: str
    attempt_plan_sha256: str
    snapshot_path: str
    snapshot_mode: int
    target: CreatedNodeEvidence
    site: CreatedNodeEvidence
    target_snapshot: DirectorySnapshot
    site_snapshot: DirectorySnapshot


@dataclass(frozen=True, slots=True)
class PyVenvFacts:
    home: str
    implementation: str
    version: str
    executable: str
    include_system_site_packages: bool


@dataclass(frozen=True, slots=True)
class CapturedPyVenvConfigFacts:
    home: str
    include_system_site_packages: bool
    version: str
    executable: str
    command: str


@dataclass(frozen=True, slots=True)
class InterpreterConfigCapture:
    interpreter: CreatedNodeEvidence
    cfg: CreatedNodeEvidence
    pyvenv: CapturedPyVenvConfigFacts


@dataclass(frozen=True, slots=True)
class CreationEvidence:
    schema: int
    contract_id: str
    attempt_plan_sha256: str
    fresh_plan_sha256: str
    b1_production_sha256: str
    b1_test_sha256: str
    base_interpreter: BaseInterpreterFacts
    attempt_id: int
    state: QualificationState
    flags: HonestFlags
    target: CreatedNodeEvidence
    interpreter: CreatedNodeEvidence
    cfg: CreatedNodeEvidence
    site: CreatedNodeEvidence
    target_snapshot: DirectorySnapshot
    site_snapshot: DirectorySnapshot
    snapshot_artifact_sha256: str
    pyvenv: PyVenvFacts
    pip_present: bool
    system_site_packages: bool
    package_install_executed: bool
    network_access_used: bool
    process_executed: bool
    adb_executed: bool


@dataclass(frozen=True, slots=True)
class CreationEvidenceBundle:
    artifact: CreationSnapshotArtifact
    artifact_raw: bytes
    evidence: CreationEvidence
    receipt_raw: bytes


@dataclass(frozen=True, slots=True)
class PersistedCreationEvidence:
    directory_device: int
    directory_inode: int
    directory_uid: int
    directory_mode: int
    snapshot: CreatedNodeEvidence
    receipt: CreatedNodeEvidence


@dataclass(frozen=True, slots=True)
class PersistedFailureEvidence:
    directory_device: int
    directory_inode: int
    directory_uid: int
    directory_mode: int
    receipt: CreatedNodeEvidence


@dataclass(frozen=True, slots=True)
class FreshVenvCreationResult:
    attempt_plan_sha256: str
    authority_evidence_sha256: str
    base_interpreter_evidence_sha256: str
    expected_tree_sha256: str
    target_device: int
    target_inode: int
    bundle: CreationEvidenceBundle
    persisted: PersistedCreationEvidence


@dataclass(frozen=True, slots=True)
class FailureEvidence:
    schema: int
    contract_id: str
    attempt_plan_sha256: str
    fresh_plan_sha256: str
    attempt_id: int
    state: str
    attempt_consumed: bool
    no_retry: bool
    target_created: bool
    target_removed: bool
    target_absent: bool
    cleanup_complete: bool
    reason_code: str
    error_class_sha256: str
    package_install_executed: bool
    network_access_used: bool
    process_executed: bool
    adb_executed: bool


class _CreationAttemptError(I155ContractError):
    def __init__(self, evidence: FailureEvidence) -> None:
        super().__init__(
            "i155 origin contract refused: fresh venv creation failed"
        )
        self.evidence = evidence


@dataclass(frozen=True, slots=True)
class FactSpec:
    name: str
    kind: str
    max_items: int = 0

    def __post_init__(self) -> None:
        if (
            type(self.name) is not str
            or not _SAFE_ID.fullmatch(self.name)
            or type(self.kind) is not str
            or self.kind not in FACT_KINDS
        ):
            _refuse("fact specification")
        if self.kind == "string_list":
            if type(self.max_items) is not int or not (
                1 <= self.max_items <= MAX_STRING_LIST_ITEMS
            ):
                _refuse("fact list bound")
        elif self.max_items != 0:
            _refuse("fact unexpected list bound")


@dataclass(frozen=True, slots=True)
class ChildCommandSpec:
    command_id: str
    phase: str
    success_state: QualificationState
    target_root: str
    executable: str
    cwd: str
    argv: tuple[str, ...]
    environment: tuple[tuple[str, str], ...]
    probe_sha256: str
    fact_specs: tuple[FactSpec, ...]
    timeout_seconds: int
    max_stdout_bytes: int
    require_empty_stderr: bool

    def __post_init__(self) -> None:
        validate_command_spec(self)


@dataclass(frozen=True, slots=True)
class HonestFlags:
    created: bool
    installed: bool
    static_verified: bool
    process_executed: bool
    origin_verified: bool
    cli_verified: bool
    physical_board_executed: bool
    qualification_authorized: bool


@dataclass(frozen=True, slots=True)
class ChildEvidence:
    schema: int
    contract_id: str
    command_id: str
    phase: str
    state: QualificationState
    ok: bool
    flags: HonestFlags
    facts: tuple[tuple[str, object], ...]
    raw_sha256: str


def _refuse(reason: str) -> NoReturn:
    raise I155ContractError(f"i155 origin contract refused: {reason}") from None


def _guard_public(reason: str):
    def decorate(function):
        @wraps(function)
        def guarded(*args, **kwargs):
            try:
                return function(*args, **kwargs)
            except I155ContractError:
                raise
            except (MemoryError, SystemExit, KeyboardInterrupt):
                raise
            except Exception:
                _refuse(reason)

        return guarded

    return decorate


def _reject_constant(value: str) -> NoReturn:
    _refuse(f"JSON constant {value}")


def _reject_duplicates(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = {}
    for key, value in pairs:
        if key in result:
            _refuse("duplicate JSON key")
        result[key] = value
    return result


def _load_canonical_json(raw: bytes) -> object:
    """Load one canonical JSON object from a bounded single UTF-8 line."""
    if type(raw) is not bytes or not raw or len(raw) > MAX_CHILD_JSON_BYTES:
        _refuse("JSON byte envelope")
    if raw.startswith(b"\xef\xbb\xbf") or b"\x00" in raw or b"\r" in raw:
        _refuse("JSON forbidden byte")
    if not raw.endswith(b"\n") or b"\n" in raw[:-1]:
        _refuse("JSON line framing")
    try:
        text = raw[:-1].decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        _refuse("JSON UTF-8")
    try:
        value = json.loads(
            text,
            object_pairs_hook=_reject_duplicates,
            parse_constant=_reject_constant,
        )
    except I155ContractError:
        raise
    except (json.JSONDecodeError, TypeError, ValueError):
        _refuse("JSON syntax")
    try:
        canonical = json.dumps(
            value,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("ascii") + b"\n"
    except (TypeError, ValueError, UnicodeError, OverflowError):
        _refuse("JSON canonical encoding")
    if canonical != raw:
        _refuse("JSON canonical bytes")
    return value


def _safe_relative_posix(value: object) -> bool:
    if type(value) is not str or not value:
        return False
    try:
        if len(value.encode("utf-8")) > MAX_STRING_BYTES:
            return False
    except UnicodeEncodeError:
        return False
    if "\\" in value or _has_controls(value):
        return False
    path = PurePosixPath(value)
    parts = value.split("/")
    return (
        not path.is_absolute()
        and all(part not in ("", ".", "..") for part in parts)
        and path.as_posix() == value
    )


def _has_controls(value: str) -> bool:
    return any(ord(character) < 32 or ord(character) == 127 for character in value)


def _safe_absolute_posix(value: object) -> bool:
    if type(value) is not str or not value or _has_controls(value):
        return False
    try:
        if len(value.encode("utf-8")) > MAX_STRING_BYTES:
            return False
    except UnicodeEncodeError:
        return False
    path = PurePosixPath(value)
    parts = value.split("/")
    return (
        path.is_absolute()
        and value.startswith("/")
        and all(part not in ("", ".", "..") for part in parts[1:])
        and path.as_posix() == value
    )


def _contained(root: str, value: str, *, allow_equal: bool) -> bool:
    root_parts = PurePosixPath(root).parts
    value_parts = PurePosixPath(value).parts
    return (
        value_parts[: len(root_parts)] == root_parts
        and (allow_equal or len(value_parts) > len(root_parts))
    )


def validate_transition(
    current: QualificationState | None,
    next_state: QualificationState,
) -> bool:
    if current is None:
        if next_state is QualificationState.CREATED:
            return True
        _refuse("qualification state transition")
    if (
        type(current) is not QualificationState
        or type(next_state) is not QualificationState
    ):
        _refuse("qualification state type")
    index = tuple(QualificationState).index(current)
    if index + 1 < len(QualificationState):
        if tuple(QualificationState)[index + 1] is next_state:
            return True
    _refuse("qualification state transition")


def validate_command_spec(spec: ChildCommandSpec) -> bool:
    if type(spec) is not ChildCommandSpec:
        _refuse("command specification type")
    expected_state = {
        "origin": QualificationState.ORIGIN_VERIFIED,
        "metadata": QualificationState.ORIGIN_VERIFIED,
        "cli": QualificationState.CLI_VERIFIED,
    }
    if (
        type(spec.command_id) is not str
        or not _SAFE_ID.fullmatch(spec.command_id)
        or spec.phase not in COMMAND_PHASES
        or type(spec.success_state) is not QualificationState
        or spec.success_state is not expected_state[spec.phase]
        or not _safe_absolute_posix(spec.target_root)
        or not _safe_absolute_posix(spec.executable)
        or not _safe_absolute_posix(spec.cwd)
        or not _contained(spec.target_root, spec.executable, allow_equal=False)
        or not _contained(spec.target_root, spec.cwd, allow_equal=True)
        or spec.executable == spec.target_root
        or type(spec.probe_sha256) is not str
        or not _SHA256.fullmatch(spec.probe_sha256)
        or type(spec.argv) is not tuple
        or len(spec.argv) != 5
        or spec.argv[0] != spec.executable
        or spec.argv[1:3] != ("-I", "-s")
        or spec.argv[3] != "-c"
        or any(
            type(item) is not str
            or _has_controls(item)
            or not _safe_bounded_string(item)
            for item in spec.argv
        )
        or type(spec.environment) is not tuple
        or any(
            type(item) is not tuple
            or len(item) != 2
            or type(item[0]) is not str
            or type(item[1]) is not str
            or _has_controls(item[1])
            or not _safe_bounded_string(item[1])
            for item in spec.environment
        )
        or tuple(item[0] for item in spec.environment) != CHILD_ENV_KEYS
        or type(spec.fact_specs) is not tuple
        or any(type(item) is not FactSpec for item in spec.fact_specs)
        or tuple(item.name for item in spec.fact_specs)
        != tuple(sorted({item.name for item in spec.fact_specs}))
        or type(spec.timeout_seconds) is not int
        or not 1 <= spec.timeout_seconds <= 300
        or type(spec.max_stdout_bytes) is not int
        or not 1 <= spec.max_stdout_bytes <= MAX_CHILD_JSON_BYTES
        or spec.require_empty_stderr is not True
    ):
        _refuse("command specification")
    environment = dict(spec.environment)
    if (
        environment["PATH"] != f"{spec.target_root}/bin"
        or not _safe_absolute_posix(environment["HOME"])
        or not _contained(spec.target_root, environment["HOME"], allow_equal=True)
        or environment["PYTHONDONTWRITEBYTECODE"] != "1"
        or environment["PYTHONHASHSEED"] != "0"
        or environment["PYTHONNOUSERSITE"] != "1"
    ):
        _refuse("command environment")
    if hashlib.sha256(spec.argv[4].encode("utf-8")).hexdigest() != (
        spec.probe_sha256
    ):
        _refuse("command probe hash")
    return True


def honest_flags_for_state(state: QualificationState) -> HonestFlags:
    if type(state) is not QualificationState:
        _refuse("honest flags state")
    order = tuple(QualificationState)
    index = order.index(state)
    return HonestFlags(
        created=True,
        installed=index >= order.index(QualificationState.INSTALLED),
        static_verified=index >= order.index(QualificationState.STATIC_VERIFIED),
        process_executed=index >= order.index(QualificationState.ORIGIN_VERIFIED),
        origin_verified=index >= order.index(QualificationState.ORIGIN_VERIFIED),
        cli_verified=index >= order.index(QualificationState.CLI_VERIFIED),
        physical_board_executed=False,
        qualification_authorized=False,
    )


def validate_honest_flags(
    state: QualificationState,
    flags: HonestFlags,
) -> bool:
    if type(flags) is not HonestFlags or flags != honest_flags_for_state(state):
        _refuse("honest flags")
    return True


def _validate_string(value: object) -> str:
    if type(value) is not str or _has_controls(value):
        _refuse("fact string")
    try:
        if len(value.encode("utf-8")) > MAX_STRING_BYTES:
            _refuse("fact string")
    except UnicodeEncodeError:
        _refuse("fact string")
    return value


def _safe_bounded_string(value: object) -> bool:
    if type(value) is not str or _has_controls(value):
        return False
    try:
        return len(value.encode("utf-8")) <= MAX_STRING_BYTES
    except UnicodeEncodeError:
        return False


def _validate_fact(value: object, spec: FactSpec) -> object:
    if spec.kind == "bool":
        if type(value) is not bool:
            _refuse("fact bool")
        return value
    if spec.kind == "nonnegative_int":
        if type(value) is not int or value < 0:
            _refuse("fact nonnegative int")
        return value
    if spec.kind == "sha256":
        if type(value) is not str or not _SHA256.fullmatch(value):
            _refuse("fact sha256")
        return value
    if spec.kind == "relative_posix":
        if not _safe_relative_posix(value):
            _refuse("fact relative POSIX")
        return value
    if spec.kind == "string":
        return _validate_string(value)
    if type(value) is not list or not 0 <= len(value) <= spec.max_items:
        _refuse("fact string list")
    converted = tuple(_validate_string(item) for item in value)
    if converted != tuple(sorted(set(converted))):
        _refuse("fact string list order")
    return converted


def validate_child_json(raw: bytes, spec: ChildCommandSpec) -> ChildEvidence:
    validate_command_spec(spec)
    if type(raw) is not bytes or len(raw) > spec.max_stdout_bytes:
        _refuse("child stdout bound")
    value = _load_canonical_json(raw)
    top_keys = {
        "schema",
        "contract_id",
        "command_id",
        "phase",
        "state",
        "ok",
        "flags",
        "facts",
    }
    if type(value) is not dict or set(value) != top_keys:
        _refuse("child top keys")
    if (
        type(value["schema"]) is not int
        or value["schema"] != 1
        or type(value["contract_id"]) is not str
        or value["contract_id"] != CONTRACT_ID
        or type(value["command_id"]) is not str
        or value["command_id"] != spec.command_id
        or type(value["phase"]) is not str
        or value["phase"] != spec.phase
        or type(value["state"]) is not str
        or value["state"] != spec.success_state.value
        or value["ok"] is not True
        or type(value["flags"]) is not dict
        or type(value["facts"]) is not dict
    ):
        _refuse("child binding")
    facts = value["facts"]
    flags_value = value["flags"]
    if set(flags_value) != set(HonestFlags.__slots__) or any(
        type(item) is not bool for item in flags_value.values()
    ):
        _refuse("child flag keys")
    flags = HonestFlags(
        **{name: flags_value[name] for name in HonestFlags.__slots__}
    )
    validate_honest_flags(spec.success_state, flags)
    if set(facts) != {item.name for item in spec.fact_specs}:
        _refuse("child fact keys")
    validated = tuple(
        (item.name, _validate_fact(facts[item.name], item))
        for item in spec.fact_specs
    )
    return ChildEvidence(
        1,
        CONTRACT_ID,
        spec.command_id,
        spec.phase,
        spec.success_state,
        True,
        flags,
        validated,
        hashlib.sha256(raw).hexdigest(),
    )


def validate_child_evidence(
    evidence: ChildEvidence,
    raw: bytes,
    spec: ChildCommandSpec,
) -> bool:
    if type(evidence) is not ChildEvidence:
        _refuse("child evidence type")
    if validate_child_json(raw, spec) != evidence:
        _refuse("child evidence binding")
    return True


_load_canonical_json = _guard_public("JSON untrusted shape")(
    _load_canonical_json
)
validate_transition = _guard_public("transition untrusted shape")(
    validate_transition
)
validate_command_spec = _guard_public("command untrusted shape")(
    validate_command_spec
)
validate_honest_flags = _guard_public("flags untrusted shape")(
    validate_honest_flags
)
validate_child_json = _guard_public("child JSON untrusted shape")(
    validate_child_json
)
validate_child_evidence = _guard_public("evidence untrusted shape")(
    validate_child_evidence
)


def _fresh_venv_projection_unchecked(plan: FreshVenvPlan) -> dict[str, object]:
    approved = PurePosixPath(APPROVED_FRESH_VENV_ROOT)
    target = PurePosixPath(plan.target_root)
    target_relative = target.relative_to(approved).as_posix()
    if (
        not _safe_absolute_posix(plan.python_path)
        or not _safe_absolute_posix(plan.cfg_path)
        or not _contained(plan.target_root, plan.python_path, allow_equal=False)
        or not _contained(plan.target_root, plan.cfg_path, allow_equal=False)
    ):
        _refuse("fresh venv projection path")
    python_relative = PurePosixPath(plan.python_path).relative_to(target).as_posix()
    cfg_relative = PurePosixPath(plan.cfg_path).relative_to(target).as_posix()
    return {
        "contract_id": plan.contract_id,
        "b0_production_sha256": plan.b0_production_sha256,
        "b0_test_sha256": plan.b0_test_sha256,
        "approved_root": plan.approved_root,
        "i154_production_sha256": plan.i154_production_sha256,
        "i154_test_sha256": plan.i154_test_sha256,
        "i153_receipt_raw_sha256": plan.i153_receipt_raw_sha256,
        "base": {
            "invoke_path": plan.base_interpreter.invoke_path,
            "resolved_path": plan.base_interpreter.resolved_path,
            "sha256": plan.base_interpreter.sha256,
            "implementation": plan.base_interpreter.implementation,
            "version": plan.base_interpreter.version,
            "system": plan.base_interpreter.system,
            "machine": plan.base_interpreter.machine,
            "platform_tag": plan.base_interpreter.platform_tag,
        },
        "target_relative": target_relative,
        "python_relative": python_relative,
        "cfg_relative": cfg_relative,
        "requires_absent": plan.requires_absent,
        "system_site_packages": plan.system_site_packages,
        "clear": plan.clear,
        "symlinks": plan.symlinks,
        "upgrade": plan.upgrade,
        "with_pip": plan.with_pip,
        "upgrade_deps": plan.upgrade_deps,
        "prompt": plan.prompt,
    }


def _fresh_venv_plan_sha256(plan: FreshVenvPlan) -> str:
    raw = json.dumps(
        _fresh_venv_projection_unchecked(plan),
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")
    return hashlib.sha256(raw).hexdigest()


@_guard_public("fresh venv plan untrusted shape")
def validate_fresh_venv_plan(plan: FreshVenvPlan) -> bool:
    if type(plan) is not FreshVenvPlan:
        _refuse("fresh venv plan type")
    if (
        type(plan.plan_sha256) is not str
        or not _SHA256.fullmatch(plan.plan_sha256)
        or plan.plan_sha256 != _fresh_venv_plan_sha256(plan)
    ):
        _refuse("fresh venv plan hash")
    if (
        plan.contract_id != CONTRACT_ID
        or plan.b0_production_sha256 != B0_PARENT_PRODUCTION_SHA256
        or plan.b0_test_sha256 != B0_PARENT_TEST_SHA256
        or plan.approved_root != APPROVED_FRESH_VENV_ROOT
        or plan.i154_production_sha256 != I154_PRODUCTION_SHA256
        or plan.i154_test_sha256 != I154_TEST_SHA256
        or plan.i153_receipt_raw_sha256 != I153_RECEIPT_RAW_SHA256
        or type(plan.base_interpreter) is not BaseInterpreterFacts
        or plan.base_interpreter != BASE_INTERPRETER
        or not _safe_absolute_posix(plan.target_root)
        or not _contained(
            APPROVED_FRESH_VENV_ROOT,
            plan.target_root,
            allow_equal=False,
        )
        or plan.python_path != f"{plan.target_root}/bin/python"
        or plan.cfg_path != f"{plan.target_root}/pyvenv.cfg"
        or plan.requires_absent is not True
        or plan.system_site_packages is not False
        or plan.clear is not False
        or plan.symlinks is not False
        or plan.upgrade is not False
        or plan.with_pip is not False
        or plan.upgrade_deps is not False
        or plan.prompt is not None
    ):
        _refuse("fresh venv plan")
    return True


@_guard_public("fresh venv projection untrusted shape")
def fresh_venv_plan_projection(plan: FreshVenvPlan) -> dict[str, object]:
    validate_fresh_venv_plan(plan)
    return _fresh_venv_projection_unchecked(plan)


@_guard_public("fresh venv builder untrusted shape")
def build_fresh_venv_plan(target_root: str) -> FreshVenvPlan:
    if not _safe_absolute_posix(target_root):
        _refuse("fresh venv target")
    plan = FreshVenvPlan(
        CONTRACT_ID,
        B0_PARENT_PRODUCTION_SHA256,
        B0_PARENT_TEST_SHA256,
        APPROVED_FRESH_VENV_ROOT,
        I154_PRODUCTION_SHA256,
        I154_TEST_SHA256,
        I153_RECEIPT_RAW_SHA256,
        BASE_INTERPRETER,
        target_root,
        f"{target_root}/bin/python",
        f"{target_root}/pyvenv.cfg",
        True,
        False,
        False,
        False,
        False,
        False,
        False,
        None,
        "0" * 64,
    )
    sealed = replace(plan, plan_sha256=_fresh_venv_plan_sha256(plan))
    validate_fresh_venv_plan(sealed)
    return sealed


def _venv_authority_projection(
    manifest: VenvAuthorityManifest,
) -> dict[str, object]:
    return {
        "b1_production_sha256": manifest.b1_production_sha256,
        "b1_test_sha256": manifest.b1_test_sha256,
        "base_interpreter": {
            name: getattr(manifest.base_interpreter, name)
            for name in BaseInterpreterFacts.__slots__
        },
        "base_interpreter_size": manifest.base_interpreter_size,
        "directory_mode": manifest.directory_mode,
        "directory_uid": manifest.directory_uid,
        "files": [
            {name: getattr(item, name) for name in AuthorityFile.__slots__}
            for item in manifest.files
        ],
        "i153_receipt_raw_sha256": manifest.i153_receipt_raw_sha256,
        "i154_production_sha256": manifest.i154_production_sha256,
        "i154_test_sha256": manifest.i154_test_sha256,
        "root": manifest.root,
    }


def _venv_authority_sha256(manifest: VenvAuthorityManifest) -> str:
    raw = json.dumps(
        _venv_authority_projection(manifest),
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")
    return hashlib.sha256(raw).hexdigest()


@_guard_public("venv authority manifest untrusted shape")
def validate_venv_authority_manifest(
    manifest: VenvAuthorityManifest,
) -> bool:
    if (
        type(manifest) is not VenvAuthorityManifest
        or manifest.root != VENV_AUTHORITY_ROOT
        or not _safe_absolute_posix(manifest.root)
        or type(manifest.directory_uid) is not int
        or manifest.directory_uid != VENV_AUTHORITY_DIRECTORY_UID
        or type(manifest.directory_mode) is not int
        or manifest.directory_mode != VENV_AUTHORITY_DIRECTORY_MODE
        or type(manifest.files) is not tuple
        or type(manifest.base_interpreter) is not BaseInterpreterFacts
        or manifest.base_interpreter != VENV_AUTHORITY_BASE_INTERPRETER
        or type(manifest.base_interpreter_size) is not int
        or manifest.base_interpreter_size != BASE_INTERPRETER_SIZE
        or manifest.b1_production_sha256 != B1_PARENT_PRODUCTION_SHA256
        or manifest.b1_test_sha256 != B1_PARENT_TEST_SHA256
        or manifest.i154_production_sha256 != I154_PRODUCTION_SHA256
        or manifest.i154_test_sha256 != I154_TEST_SHA256
        or manifest.i153_receipt_raw_sha256 != I153_RECEIPT_RAW_SHA256
        or type(manifest.manifest_sha256) is not str
        or not _SHA256.fullmatch(manifest.manifest_sha256)
    ):
        _refuse("venv authority manifest")
    paths = []
    for item in manifest.files:
        if (
            type(item) is not AuthorityFile
            or not _safe_relative_posix(item.relative_path)
            or type(item.sha256) is not str
            or not _SHA256.fullmatch(item.sha256)
            or type(item.size) is not int
            or item.size < 0
            or type(item.mode) is not int
            or type(item.uid) is not int
            or type(item.nlink) is not int
        ):
            _refuse("venv authority file")
        paths.append(item.relative_path)
    if (
        tuple(paths) != tuple(sorted(set(paths)))
        or manifest.files != VENV_AUTHORITY_FILES
        or manifest.manifest_sha256 != _venv_authority_sha256(manifest)
    ):
        _refuse("venv authority semantics")
    return True


@_guard_public("venv authority builder untrusted shape")
def build_venv_authority_manifest() -> VenvAuthorityManifest:
    manifest = VenvAuthorityManifest(
        VENV_AUTHORITY_ROOT,
        VENV_AUTHORITY_DIRECTORY_UID,
        VENV_AUTHORITY_DIRECTORY_MODE,
        VENV_AUTHORITY_FILES,
        VENV_AUTHORITY_BASE_INTERPRETER,
        BASE_INTERPRETER_SIZE,
        B1_PARENT_PRODUCTION_SHA256,
        B1_PARENT_TEST_SHA256,
        I154_PRODUCTION_SHA256,
        I154_TEST_SHA256,
        I153_RECEIPT_RAW_SHA256,
        "0" * 64,
    )
    sealed = replace(
        manifest,
        manifest_sha256=_venv_authority_sha256(manifest),
    )
    validate_venv_authority_manifest(sealed)
    return sealed


def _venv_authority_runtime_projection(
    evidence: VenvAuthorityRuntimeEvidence,
) -> dict[str, object]:
    return {
        "files": [
            {
                name: getattr(item, name)
                for name in VenvAuthorityRuntimeFile.__slots__
            }
            for item in evidence.files
        ],
        "manifest_sha256": evidence.manifest_sha256,
        "root_ctime_ns": evidence.root_ctime_ns,
        "root_device": evidence.root_device,
        "root_gid": evidence.root_gid,
        "root_inode": evidence.root_inode,
        "root_mode": evidence.root_mode,
        "root_mtime_ns": evidence.root_mtime_ns,
        "root_nlink": evidence.root_nlink,
        "root_size": evidence.root_size,
        "root_uid": evidence.root_uid,
        "template_tree_sha256": evidence.template_tree_sha256,
    }


def _venv_authority_runtime_sha256(
    evidence: VenvAuthorityRuntimeEvidence,
) -> str:
    raw = json.dumps(
        _venv_authority_runtime_projection(evidence),
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")
    return hashlib.sha256(raw).hexdigest()


@_guard_public("venv authority runtime evidence untrusted shape")
def validate_venv_authority_runtime_evidence(
    evidence: VenvAuthorityRuntimeEvidence,
    manifest: VenvAuthorityManifest,
) -> bool:
    validate_venv_authority_manifest(manifest)
    if (
        type(evidence) is not VenvAuthorityRuntimeEvidence
        or evidence.manifest_sha256 != manifest.manifest_sha256
        or type(evidence.files) is not tuple
        or len(evidence.files) != len(manifest.files)
        or any(
            type(value) is not int or value < 0
            for value in (
                evidence.root_device,
                evidence.root_inode,
                evidence.root_uid,
                evidence.root_gid,
                evidence.root_mode,
                evidence.root_nlink,
                evidence.root_size,
                evidence.root_ctime_ns,
                evidence.root_mtime_ns,
            )
        )
        or evidence.root_uid != manifest.directory_uid
        or evidence.root_mode != manifest.directory_mode
        or evidence.root_nlink < 2
        or type(evidence.template_tree_sha256) is not str
        or not _SHA256.fullmatch(evidence.template_tree_sha256)
        or type(evidence.evidence_sha256) is not str
        or not _SHA256.fullmatch(evidence.evidence_sha256)
    ):
        _refuse("venv authority runtime evidence")
    identities = []
    for actual, expected in zip(
        evidence.files,
        manifest.files,
        strict=True,
    ):
        if (
            type(actual) is not VenvAuthorityRuntimeFile
            or actual.relative_path != expected.relative_path
            or any(
                type(value) is not int or value < 0
                for value in (
                    actual.device,
                    actual.inode,
                    actual.uid,
                    actual.gid,
                    actual.mode,
                    actual.nlink,
                    actual.size,
                    actual.ctime_ns,
                    actual.mtime_ns,
                )
            )
            or actual.uid != expected.uid
            or actual.mode != expected.mode
            or actual.nlink != expected.nlink
            or actual.size != expected.size
            or actual.sha256 != expected.sha256
        ):
            _refuse("venv authority runtime file")
        identities.append((actual.device, actual.inode))
    if (
        len(set(identities)) != len(identities)
        or evidence.evidence_sha256
        != _venv_authority_runtime_sha256(evidence)
    ):
        _refuse("venv authority runtime semantics")
    return True


@_guard_public("venv authority capture untrusted shape")
def validate_venv_authority_capture(
    capture: VenvAuthorityCapture,
    manifest: VenvAuthorityManifest,
) -> bool:
    validate_venv_authority_manifest(manifest)
    if type(capture) is not VenvAuthorityCapture:
        _refuse("venv authority capture type")
    validate_venv_authority_runtime_evidence(capture.evidence, manifest)
    if (
        type(capture.contents) is not tuple
        or len(capture.contents) != len(manifest.files)
    ):
        _refuse("venv authority capture contents")
    for content, expected, runtime in zip(
        capture.contents,
        manifest.files,
        capture.evidence.files,
        strict=True,
    ):
        if (
            type(content) is not VenvAuthorityContent
            or content.relative_path != expected.relative_path
            or type(content.raw) is not bytes
            or len(content.raw) != expected.size
            or type(content.sha256) is not str
            or content.sha256 != expected.sha256
            or hashlib.sha256(content.raw).hexdigest() != content.sha256
            or runtime.relative_path != content.relative_path
            or runtime.sha256 != content.sha256
            or runtime.size != len(content.raw)
        ):
            _refuse("venv authority capture binding")
    return True


def _attempt_projection(plan: AttemptPlan) -> dict[str, object]:
    return {
        "attempt_id": plan.attempt_id,
        "b1_production_sha256": plan.b1_production_sha256,
        "b1_test_sha256": plan.b1_test_sha256,
        "cleanup_exact_target": plan.cleanup_exact_target,
        "contract_id": plan.contract_id,
        "evidence_dir_mode": plan.evidence_dir_mode,
        "evidence_requires_absent": plan.evidence_requires_absent,
        "evidence_root": plan.evidence_root,
        "fresh_plan": _fresh_venv_projection_unchecked(plan.fresh_plan),
        "fresh_plan_sha256": plan.fresh_plan_sha256,
        "no_retry": plan.no_retry,
        "owner_uid": plan.owner_uid,
        "receipt_mode": plan.receipt_mode,
        "receipt_path": plan.receipt_path,
        "snapshot_mode": plan.snapshot_mode,
        "snapshot_path": plan.snapshot_path,
        "target_requires_absent": plan.target_requires_absent,
        "target_mode": plan.target_mode,
        "target_root": plan.target_root,
        "venv_authority_manifest_sha256": (
            plan.venv_authority_manifest_sha256
        ),
    }


def _attempt_sha256(plan: AttemptPlan) -> str:
    raw = json.dumps(
        _attempt_projection(plan),
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")
    return hashlib.sha256(raw).hexdigest()


@_guard_public("attempt plan untrusted shape")
def validate_attempt_plan(plan: AttemptPlan) -> bool:
    if type(plan) is not AttemptPlan:
        _refuse("attempt plan type")
    validate_fresh_venv_plan(plan.fresh_plan)
    authority = build_venv_authority_manifest()
    if (
        plan.contract_id != CONTRACT_ID
        or plan.b1_production_sha256 != B1_PARENT_PRODUCTION_SHA256
        or plan.b1_test_sha256 != B1_PARENT_TEST_SHA256
        or plan.fresh_plan_sha256 != plan.fresh_plan.plan_sha256
        or type(plan.attempt_id) is not int
        or plan.attempt_id != 1
        or plan.target_root != B2_TARGET_ROOT
        or plan.fresh_plan.target_root != plan.target_root
        or plan.evidence_root != B2_EVIDENCE_ROOT
        or plan.receipt_path != B2_RECEIPT_PATH
        or plan.snapshot_path != B2_SNAPSHOT_PATH
        or not _safe_absolute_posix(plan.target_root)
        or not _safe_absolute_posix(plan.evidence_root)
        or not _safe_absolute_posix(plan.receipt_path)
        or not _safe_absolute_posix(plan.snapshot_path)
        or not _contained(plan.evidence_root, plan.receipt_path, allow_equal=False)
        or not _contained(plan.evidence_root, plan.snapshot_path, allow_equal=False)
        or plan.snapshot_path == plan.receipt_path
        or plan.target_requires_absent is not True
        or plan.evidence_requires_absent is not True
        or plan.no_retry is not True
        or plan.cleanup_exact_target is not True
        or type(plan.owner_uid) is not int
        or plan.owner_uid != 1000
        or type(plan.target_mode) is not int
        or plan.target_mode != 0o700
        or plan.evidence_dir_mode != 0o700
        or plan.receipt_mode != 0o600
        or plan.snapshot_mode != 0o600
        or type(plan.venv_authority_manifest_sha256) is not str
        or plan.venv_authority_manifest_sha256
        != authority.manifest_sha256
        or type(plan.plan_sha256) is not str
        or not _SHA256.fullmatch(plan.plan_sha256)
        or plan.plan_sha256 != _attempt_sha256(plan)
    ):
        _refuse("attempt plan")
    return True


@_guard_public("attempt builder untrusted shape")
def build_attempt_plan() -> AttemptPlan:
    fresh = build_fresh_venv_plan(B2_TARGET_ROOT)
    authority = build_venv_authority_manifest()
    plan = AttemptPlan(
        CONTRACT_ID,
        B1_PARENT_PRODUCTION_SHA256,
        B1_PARENT_TEST_SHA256,
        fresh,
        fresh.plan_sha256,
        1,
        B2_TARGET_ROOT,
        B2_EVIDENCE_ROOT,
        B2_RECEIPT_PATH,
        B2_SNAPSHOT_PATH,
        True,
        True,
        True,
        True,
        1000,
        0o700,
        0o700,
        0o600,
        0o600,
        authority.manifest_sha256,
        "0" * 64,
    )
    sealed = replace(plan, plan_sha256=_attempt_sha256(plan))
    validate_attempt_plan(sealed)
    return sealed


def _node_projection(node: CreatedNodeEvidence) -> dict[str, object]:
    return {name: getattr(node, name) for name in CreatedNodeEvidence.__slots__}


def _snapshot_projection(
    snapshot: DirectorySnapshot,
    *,
    include_hash: bool,
) -> dict[str, object]:
    value = {
        "entries": [
            {name: getattr(entry, name) for name in SnapshotEntry.__slots__}
            for entry in snapshot.entries
        ],
        "entry_count": snapshot.entry_count,
        "regular_bytes": snapshot.regular_bytes,
    }
    if include_hash:
        value["snapshot_sha256"] = snapshot.snapshot_sha256
    return value


def _snapshot_sha256(snapshot: DirectorySnapshot) -> str:
    raw = json.dumps(
        _snapshot_projection(snapshot, include_hash=False),
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")
    return hashlib.sha256(raw).hexdigest()


def _resolve_snapshot_link(path: str, target: str) -> str:
    if (
        type(target) is not str
        or not target
        or target.startswith("/")
        or "\\" in target
        or _has_controls(target)
    ):
        _refuse("snapshot symlink target")
    try:
        if len(target.encode("utf-8")) > MAX_STRING_BYTES:
            _refuse("snapshot symlink target")
    except UnicodeEncodeError:
        _refuse("snapshot symlink target")
    parts = path.split("/")[:-1]
    for part in target.split("/"):
        if part in ("", "."):
            _refuse("snapshot symlink target")
        if part == "..":
            if not parts:
                _refuse("snapshot symlink escape")
            parts.pop()
        else:
            parts.append(part)
    if not parts:
        _refuse("snapshot symlink target")
    return "/".join(parts)


@_guard_public("directory snapshot untrusted shape")
def validate_directory_snapshot(snapshot: DirectorySnapshot) -> bool:
    if (
        type(snapshot) is not DirectorySnapshot
        or type(snapshot.entries) is not tuple
        or len(snapshot.entries) > MAX_SNAPSHOT_ENTRIES
        or type(snapshot.entry_count) is not int
        or snapshot.entry_count != len(snapshot.entries)
        or type(snapshot.regular_bytes) is not int
        or snapshot.regular_bytes < 0
        or snapshot.regular_bytes > MAX_SNAPSHOT_REGULAR_BYTES
        or type(snapshot.snapshot_sha256) is not str
        or not _SHA256.fullmatch(snapshot.snapshot_sha256)
    ):
        _refuse("directory snapshot envelope")
    paths = tuple(entry.path for entry in snapshot.entries)
    if paths != tuple(sorted(set(paths))):
        _refuse("directory snapshot order")
    path_bytes = 0
    regular_bytes = 0
    by_path = {entry.path: entry for entry in snapshot.entries}
    for entry in snapshot.entries:
        if type(entry) is not SnapshotEntry or not _safe_relative_posix(entry.path):
            _refuse("snapshot entry path")
        path_bytes += len(entry.path.encode("utf-8"))
        if entry.kind == "symlink":
            try:
                path_bytes += len(entry.target.encode("utf-8"))
            except UnicodeEncodeError:
                _refuse("snapshot symlink target")
        if path_bytes > MAX_SNAPSHOT_PATH_BYTES:
            _refuse("snapshot path bytes")
        if len(entry.path.split("/")) > MAX_SNAPSHOT_DEPTH:
            _refuse("snapshot depth")
        if (
            entry.kind not in ("dir", "regular", "symlink")
            or type(entry.uid) is not int
            or entry.uid < 0
            or type(entry.mode) is not int
            or type(entry.nlink) is not int
            or entry.nlink < 1
            or type(entry.size) is not int
            or entry.size < 0
            or type(entry.sha256) is not str
            or type(entry.target) is not str
        ):
            _refuse("snapshot entry metadata")
        if entry.kind == "regular":
            if (
                entry.nlink != 1
                or entry.mode not in (0o600, 0o644, 0o700, 0o755)
                or not _SHA256.fullmatch(entry.sha256)
                or entry.target != ""
            ):
                _refuse("snapshot regular payload")
            regular_bytes += entry.size
        elif entry.kind == "dir":
            if (
                entry.nlink < 2
                or entry.mode not in (0o700, 0o755)
                or entry.sha256 != ""
                or entry.target != ""
            ):
                _refuse("snapshot directory payload")
        elif (
            entry.nlink != 1
            or entry.mode != 0o777
            or entry.sha256 != ""
            or not entry.target
        ):
            _refuse("snapshot symlink payload")
    for entry in snapshot.entries:
        parts = entry.path.split("/")
        if len(parts) > 1:
            parent = by_path.get("/".join(parts[:-1]))
            if parent is None or parent.kind != "dir":
                _refuse("snapshot topology")
        if entry.kind == "symlink":
            destination = by_path.get(
                _resolve_snapshot_link(entry.path, entry.target)
            )
            if destination is None or destination.kind != "dir":
                _refuse("snapshot symlink destination")
    directories = {""} | {
        entry.path for entry in snapshot.entries if entry.kind == "dir"
    }
    edges = {path: set() for path in directories}
    for entry in snapshot.entries:
        parent = entry.path.rpartition("/")[0]
        if entry.kind == "dir":
            edges[parent].add(entry.path)
        elif entry.kind == "symlink":
            edges[parent].add(_resolve_snapshot_link(entry.path, entry.target))
    ordered_edges = {path: tuple(sorted(children)) for path, children in edges.items()}
    color = {path: 0 for path in sorted(directories)}
    stack = [("", 0)]
    color[""] = 1
    while stack:
        path, index = stack[-1]
        children = ordered_edges[path]
        if index == len(children):
            color[path] = 2
            stack.pop()
            continue
        child = children[index]
        stack[-1] = (path, index + 1)
        if color[child] == 1:
            _refuse("snapshot directory cycle")
        if color[child] == 0:
            color[child] = 1
            stack.append((child, 0))
    if (
        regular_bytes != snapshot.regular_bytes
        or regular_bytes > MAX_SNAPSHOT_REGULAR_BYTES
        or snapshot.snapshot_sha256 != _snapshot_sha256(snapshot)
    ):
        _refuse("directory snapshot hash")
    return True


@_guard_public("directory snapshot builder untrusted shape")
def build_directory_snapshot(
    entries: tuple[SnapshotEntry, ...],
) -> DirectorySnapshot:
    if type(entries) is not tuple:
        _refuse("directory snapshot entries")
    regular_bytes = sum(
        entry.size
        for entry in entries
        if type(entry) is SnapshotEntry and entry.kind == "regular"
    )
    snapshot = DirectorySnapshot(entries, len(entries), regular_bytes, "0" * 64)
    sealed = replace(snapshot, snapshot_sha256=_snapshot_sha256(snapshot))
    validate_directory_snapshot(sealed)
    return sealed


def _creation_snapshot_artifact_projection(
    artifact: CreationSnapshotArtifact,
) -> dict[str, object]:
    return {
        "attempt_plan_sha256": artifact.attempt_plan_sha256,
        "contract_id": artifact.contract_id,
        "schema": artifact.schema,
        "site": _node_projection(artifact.site),
        "site_snapshot": _snapshot_projection(
            artifact.site_snapshot,
            include_hash=True,
        ),
        "snapshot_mode": artifact.snapshot_mode,
        "snapshot_path": artifact.snapshot_path,
        "target": _node_projection(artifact.target),
        "target_snapshot": _snapshot_projection(
            artifact.target_snapshot,
            include_hash=True,
        ),
    }


@_guard_public("creation site subtree untrusted shape")
def project_site_snapshot_from_target(
    target_snapshot: DirectorySnapshot,
    owner_uid: int,
) -> DirectorySnapshot:
    validate_directory_snapshot(target_snapshot)
    if type(owner_uid) is not int or owner_uid < 0:
        _refuse("creation site subtree owner")
    roots = tuple(
        entry
        for entry in target_snapshot.entries
        if entry.path == SITE_PACKAGES_RELATIVE
    )
    if (
        len(roots) != 1
        or roots[0].kind != "dir"
        or roots[0].uid != owner_uid
        or roots[0].mode != 0o755
    ):
        _refuse("creation site subtree root")
    prefix = f"{SITE_PACKAGES_RELATIVE}/"
    projected = tuple(
        replace(entry, path=entry.path[len(prefix) :])
        for entry in target_snapshot.entries
        if entry.path.startswith(prefix)
    )
    return build_directory_snapshot(projected)


@_guard_public("creation snapshot artifact untrusted shape")
def validate_creation_snapshot_artifact(
    artifact: CreationSnapshotArtifact,
    plan: AttemptPlan,
) -> bool:
    validate_attempt_plan(plan)
    if type(artifact) is not CreationSnapshotArtifact:
        _refuse("creation snapshot artifact type")
    validate_directory_snapshot(artifact.target_snapshot)
    validate_directory_snapshot(artifact.site_snapshot)
    projected_site = project_site_snapshot_from_target(
        artifact.target_snapshot,
        plan.owner_uid,
    )
    if any(
        entry.uid != plan.owner_uid
        for snapshot in (artifact.target_snapshot, artifact.site_snapshot)
        for entry in snapshot.entries
    ):
        _refuse("creation snapshot artifact owner")
    _validate_created_node(
        artifact.target,
        plan.target_root,
        "directory",
        plan.owner_uid,
        plan.target_mode,
    )
    site_path = f"{plan.target_root}/lib/python3.11/site-packages"
    _validate_created_node(
        artifact.site,
        site_path,
        "directory",
        plan.owner_uid,
        0o755,
    )
    if (
        type(artifact.schema) is not int
        or artifact.schema != 1
        or artifact.contract_id != CONTRACT_ID
        or artifact.attempt_plan_sha256 != plan.plan_sha256
        or artifact.snapshot_path != plan.snapshot_path
        or artifact.snapshot_mode != plan.snapshot_mode
        or artifact.target.sha256
        != artifact.target_snapshot.snapshot_sha256
        or artifact.site.sha256 != artifact.site_snapshot.snapshot_sha256
        or artifact.site_snapshot != projected_site
    ):
        _refuse("creation snapshot artifact")
    return True


@_guard_public("creation snapshot artifact untrusted shape")
def creation_snapshot_artifact_bytes(
    artifact: CreationSnapshotArtifact,
    plan: AttemptPlan,
) -> bytes:
    validate_creation_snapshot_artifact(artifact, plan)
    return json.dumps(
        _creation_snapshot_artifact_projection(artifact),
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii") + b"\n"


@_guard_public("creation snapshot artifact untrusted shape")
def creation_snapshot_artifact_sha256(
    artifact: CreationSnapshotArtifact,
    plan: AttemptPlan,
) -> str:
    return hashlib.sha256(
        creation_snapshot_artifact_bytes(artifact, plan)
    ).hexdigest()


@_guard_public("creation snapshot artifact raw untrusted shape")
def validate_creation_snapshot_artifact_raw(
    raw: bytes,
    artifact: CreationSnapshotArtifact,
    plan: AttemptPlan,
) -> bool:
    validate_attempt_plan(plan)
    validate_creation_snapshot_artifact(artifact, plan)
    if type(raw) is not bytes:
        _refuse("creation snapshot artifact raw type")
    value = _load_canonical_json(raw)
    if (
        raw != creation_snapshot_artifact_bytes(artifact, plan)
        or value != _creation_snapshot_artifact_projection(artifact)
    ):
        _refuse("creation snapshot artifact raw binding")
    return True


def _scanner_node_state(value: os.stat_result) -> tuple[int, ...]:
    return (
        value.st_mode,
        value.st_dev,
        value.st_ino,
        value.st_uid,
        value.st_gid,
        value.st_nlink,
        value.st_size,
        value.st_ctime_ns,
        value.st_mtime_ns,
    )


def _scan_regular_at(
    directory_fd: int,
    name: str,
    relative_path: str,
    owner_uid: int,
    remaining_bytes: int,
) -> SnapshotEntry:
    before = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
    if (
        not stat.S_ISREG(before.st_mode)
        or before.st_uid != owner_uid
        or before.st_size > remaining_bytes
    ):
        _refuse("snapshot scan regular preflight")
    leaf_fd = -1
    result = None
    active_error = None
    try:
        leaf_fd = os.open(
            name,
            os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW,
            dir_fd=directory_fd,
        )
        if _scanner_node_state(os.fstat(leaf_fd)) != _scanner_node_state(before):
            _refuse("snapshot scan regular identity")
        digest = hashlib.sha256()
        total = 0
        while True:
            remaining = before.st_size - total
            chunk = os.read(leaf_fd, min(65536, max(1, remaining + 1)))
            if not chunk:
                break
            total += len(chunk)
            if total > before.st_size:
                _refuse("snapshot scan regular growth")
            digest.update(chunk)
        after_fd = os.fstat(leaf_fd)
        after_name = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
        if (
            total != before.st_size
            or _scanner_node_state(after_fd) != _scanner_node_state(before)
            or _scanner_node_state(after_name) != _scanner_node_state(before)
        ):
            _refuse("snapshot scan regular stability")
        result = SnapshotEntry(
            relative_path,
            "regular",
            before.st_uid,
            stat.S_IMODE(before.st_mode),
            before.st_nlink,
            before.st_size,
            digest.hexdigest(),
            "",
        )
    except BaseException as error:
        active_error = error
    close_error = None
    if leaf_fd >= 0:
        try:
            _close_scanner_owned(leaf_fd, "regular-leaf")
        except BaseException as error:
            close_error = error
    _resolve_scanner_active_close(active_error, close_error)
    if result is None:
        _refuse("snapshot scanner regular missing result")
    return result


def _scan_directory_contents(
    directory_fd: int,
    prefix: str,
    owner_uid: int,
    counters: dict[str, int],
) -> list[SnapshotEntry]:
    names = []
    with os.scandir(directory_fd) as iterator:
        for item in iterator:
            names.append(item.name)
            if counters["entries"] + len(names) > MAX_SNAPSHOT_ENTRIES:
                _refuse("snapshot scanner entries")
            if not _safe_relative_posix(item.name):
                _refuse("snapshot scanner name")
    entries = []
    for name in sorted(names):
        relative = name if not prefix else f"{prefix}/{name}"
        counters["entries"] += 1
        counters["path_bytes"] += len(relative.encode("utf-8"))
        if counters["entries"] > MAX_SNAPSHOT_ENTRIES:
            _refuse("snapshot scanner entries")
        if counters["path_bytes"] > MAX_SNAPSHOT_PATH_BYTES:
            _refuse("snapshot scanner path bytes")
        if len(relative.split("/")) > MAX_SNAPSHOT_DEPTH:
            _refuse("snapshot scanner depth")
        before = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
        if stat.S_ISREG(before.st_mode):
            entry = _scan_regular_at(
                directory_fd,
                name,
                relative,
                owner_uid,
                MAX_SNAPSHOT_REGULAR_BYTES - counters["regular_bytes"],
            )
            counters["regular_bytes"] += entry.size
            entries.append(entry)
            continue
        if stat.S_ISLNK(before.st_mode):
            if (
                before.st_uid != owner_uid
                or stat.S_IMODE(before.st_mode) != 0o777
                or before.st_nlink != 1
            ):
                _refuse("snapshot scanner symlink preflight")
            target = os.readlink(name, dir_fd=directory_fd)
            counters["path_bytes"] += len(target.encode("utf-8"))
            if counters["path_bytes"] > MAX_SNAPSHOT_PATH_BYTES:
                _refuse("snapshot scanner path bytes")
            after_name = os.stat(
                name,
                dir_fd=directory_fd,
                follow_symlinks=False,
            )
            if _scanner_node_state(after_name) != _scanner_node_state(before):
                _refuse("snapshot scanner symlink stability")
            entries.append(
                SnapshotEntry(
                    relative,
                    "symlink",
                    before.st_uid,
                    stat.S_IMODE(before.st_mode),
                    before.st_nlink,
                    before.st_size,
                    "",
                    target,
                )
            )
            continue
        if not stat.S_ISDIR(before.st_mode) or before.st_uid != owner_uid:
            _refuse("snapshot scanner unsupported entry")
        child_fd = -1
        active_error = None
        try:
            child_fd = os.open(
                name,
                os.O_RDONLY
                | os.O_DIRECTORY
                | os.O_CLOEXEC
                | os.O_NOFOLLOW,
                dir_fd=directory_fd,
            )
            if _scanner_node_state(os.fstat(child_fd)) != _scanner_node_state(
                before
            ):
                _refuse("snapshot scanner directory identity")
            entries.append(
                SnapshotEntry(
                    relative,
                    "dir",
                    before.st_uid,
                    stat.S_IMODE(before.st_mode),
                    before.st_nlink,
                    before.st_size,
                    "",
                    "",
                )
            )
            entries.extend(
                _scan_directory_contents(
                    child_fd,
                    relative,
                    owner_uid,
                    counters,
                )
            )
            after_fd = os.fstat(child_fd)
            after_name = os.stat(
                name,
                dir_fd=directory_fd,
                follow_symlinks=False,
            )
            if (
                _scanner_node_state(after_fd) != _scanner_node_state(before)
                or _scanner_node_state(after_name)
                != _scanner_node_state(before)
            ):
                _refuse("snapshot scanner directory stability")
        except BaseException as error:
            active_error = error
        close_error = None
        if child_fd >= 0:
            try:
                _close_scanner_owned(child_fd, "child-dir")
            except BaseException as error:
                close_error = error
        _resolve_scanner_active_close(active_error, close_error)
    return entries


class _ScannerCloseError(I155ContractError):
    def __init__(
        self,
        resource: str,
        detail: str,
        outcome: str,
        class_sha256: str,
    ) -> None:
        super().__init__(f"i155 origin contract refused: {detail}")
        self.resource = resource
        self.outcome = outcome
        self.class_sha256 = class_sha256


def _raise_scanner_active_close(
    active_error: BaseException,
    close_error: _ScannerCloseError,
) -> NoReturn:
    resource = close_error.resource
    composite = I155ContractError(
        "i155 origin contract refused: scanner active failure; "
        f"close count=1/{resource}"
    )
    composite.add_note(
        f"{resource} close class_sha256={close_error.class_sha256}"
    )
    if close_error.outcome == "unreleased":
        composite.add_note(f"{resource} close outcome=unreleased")
    raise composite from active_error


def _resolve_scanner_active_close(
    active_error: BaseException | None,
    close_error: BaseException | None,
) -> None:
    if active_error is not None:
        if isinstance(active_error, (MemoryError, SystemExit, KeyboardInterrupt)):
            raise active_error
        if close_error is not None:
            if not isinstance(close_error, _ScannerCloseError):
                _refuse("scanner close outcome type")
            _raise_scanner_active_close(active_error, close_error)
        raise active_error
    if close_error is not None:
        raise close_error


def _raise_scanner_close(
    resource: str,
    detail: str,
    outcome: str,
    original: BaseException,
) -> NoReturn:
    identity = (
        f"{type(original).__module__}.{type(original).__qualname__}"
    ).encode("utf-8")
    raise _ScannerCloseError(
        resource,
        detail,
        outcome,
        hashlib.sha256(identity).hexdigest(),
    ) from original


def _close_scanner_owned(fd: int, resource: str) -> None:
    if resource not in (
        "root-copy",
        "child-dir",
        "regular-leaf",
        "site-component",
        "capture-bin",
        "capture-leaf",
        "authority-root-copy",
        "authority-parent",
        "authority-leaf",
        "creation-target",
        "creation-child",
    ):
        _refuse("scanner close resource")
    close_error = None
    try:
        os.close(fd)
        return
    except (MemoryError, SystemExit, KeyboardInterrupt):
        raise
    except BaseException as error:
        close_error = error
    try:
        os.fstat(fd)
    except OSError as probe:
        if probe.errno == errno.EBADF:
            _raise_scanner_close(
                resource,
                f"scanner close {resource}",
                "closed",
                close_error,
            )
        _raise_scanner_close(
            resource,
            f"scanner close {resource} probe",
            "uncertain",
            close_error,
        )
    try:
        os.close(fd)
    except (MemoryError, SystemExit, KeyboardInterrupt):
        raise
    except BaseException:
        try:
            os.fstat(fd)
        except OSError as probe:
            if probe.errno == errno.EBADF:
                _raise_scanner_close(
                    resource,
                    f"scanner close {resource}",
                    "closed",
                    close_error,
                )
            _raise_scanner_close(
                resource,
                f"scanner close {resource} probe",
                "uncertain",
                close_error,
            )
        _raise_scanner_close(
            resource,
            f"scanner close {resource} unreleased",
            "unreleased",
            close_error,
        )
    try:
        os.fstat(fd)
    except OSError as probe:
        if probe.errno == errno.EBADF:
            _raise_scanner_close(
                resource,
                f"scanner close {resource}",
                "closed",
                close_error,
            )
    _raise_scanner_close(
        resource,
        f"scanner close {resource} unreleased",
        "unreleased",
        close_error,
    )


def _resolve_authority_active_closes(
    active_error: BaseException | None,
    close_errors: list[BaseException],
) -> None:
    if active_error is not None and isinstance(
        active_error,
        (MemoryError, SystemExit, KeyboardInterrupt),
    ):
        raise active_error
    if close_errors:
        if any(not isinstance(error, _ScannerCloseError) for error in close_errors):
            _refuse("venv authority close outcome type")
        resources = ",".join(error.resource for error in close_errors)
        composite = I155ContractError(
            "i155 origin contract refused: venv authority close failure; "
            f"count={len(close_errors)}/{resources}"
        )
        for error in close_errors:
            composite.add_note(
                f"{error.resource} close class_sha256={error.class_sha256}"
            )
            if error.outcome == "unreleased":
                composite.add_note(
                    f"{error.resource} close outcome=unreleased"
                )
        if active_error is not None:
            raise composite from active_error
        raise composite from close_errors[0]
    if active_error is not None:
        raise active_error


def _authority_runtime_file(
    manifest_file: AuthorityFile,
    root_fd: int,
    directory_uid: int,
    directory_mode: int,
) -> tuple[VenvAuthorityRuntimeFile, VenvAuthorityContent]:
    parts = PurePosixPath(manifest_file.relative_path).parts
    owned: list[tuple[int, str]] = []
    result = None
    content = None
    active_error = None
    try:
        parent_fd = os.dup(root_fd)
        owned.append((parent_fd, "authority-root-copy"))
        for component in parts[:-1]:
            before = os.stat(
                component,
                dir_fd=parent_fd,
                follow_symlinks=False,
            )
            if (
                not stat.S_ISDIR(before.st_mode)
                or before.st_uid != directory_uid
                or stat.S_IMODE(before.st_mode) != directory_mode
            ):
                _refuse("venv authority parent preflight")
            child_fd = os.open(
                component,
                os.O_RDONLY
                | os.O_DIRECTORY
                | os.O_CLOEXEC
                | os.O_NOFOLLOW,
                dir_fd=parent_fd,
            )
            owned.append((child_fd, "authority-parent"))
            after_fd = os.fstat(child_fd)
            after_name = os.stat(
                component,
                dir_fd=parent_fd,
                follow_symlinks=False,
            )
            if (
                _scanner_node_state(after_fd) != _scanner_node_state(before)
                or _scanner_node_state(after_name)
                != _scanner_node_state(before)
            ):
                _refuse("venv authority parent stability")
            parent_fd = child_fd
        name = parts[-1]
        before = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        if (
            not stat.S_ISREG(before.st_mode)
            or before.st_uid != manifest_file.uid
            or stat.S_IMODE(before.st_mode) != manifest_file.mode
            or before.st_nlink != manifest_file.nlink
            or before.st_size != manifest_file.size
        ):
            _refuse("venv authority leaf preflight")
        leaf_fd = os.open(
            name,
            os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW,
            dir_fd=parent_fd,
        )
        owned.append((leaf_fd, "authority-leaf"))
        if _scanner_node_state(os.fstat(leaf_fd)) != _scanner_node_state(before):
            _refuse("venv authority leaf identity")
        digest = hashlib.sha256()
        chunks = []
        total = 0
        while True:
            remaining = manifest_file.size - total
            chunk = os.read(leaf_fd, min(65536, max(1, remaining + 1)))
            if not chunk:
                break
            total += len(chunk)
            if total > manifest_file.size:
                _refuse("venv authority leaf growth")
            digest.update(chunk)
            chunks.append(chunk)
        after_fd = os.fstat(leaf_fd)
        after_name = os.stat(
            name,
            dir_fd=parent_fd,
            follow_symlinks=False,
        )
        if (
            total != manifest_file.size
            or digest.hexdigest() != manifest_file.sha256
            or _scanner_node_state(after_fd) != _scanner_node_state(before)
            or _scanner_node_state(after_name) != _scanner_node_state(before)
        ):
            _refuse("venv authority leaf stability")
        result = VenvAuthorityRuntimeFile(
            manifest_file.relative_path,
            after_fd.st_dev,
            after_fd.st_ino,
            after_fd.st_uid,
            after_fd.st_gid,
            stat.S_IMODE(after_fd.st_mode),
            after_fd.st_nlink,
            after_fd.st_size,
            after_fd.st_ctime_ns,
            after_fd.st_mtime_ns,
            digest.hexdigest(),
        )
        content = VenvAuthorityContent(
            manifest_file.relative_path,
            b"".join(chunks),
            digest.hexdigest(),
        )
    except BaseException as error:
        active_error = error
    close_errors = []
    for fd, resource in reversed(owned):
        try:
            _close_scanner_owned(fd, resource)
        except BaseException as error:
            close_errors.append(error)
    _resolve_authority_active_closes(active_error, close_errors)
    if result is None or content is None:
        _refuse("venv authority runtime file result")
    return result, content


def _authority_template_entry(
    relative_path: str,
    kind: str,
    value: os.stat_result,
    sha256: str,
) -> dict[str, object]:
    return {
        "ctime_ns": value.st_ctime_ns,
        "device": value.st_dev,
        "gid": value.st_gid,
        "inode": value.st_ino,
        "kind": kind,
        "mode": stat.S_IMODE(value.st_mode),
        "mtime_ns": value.st_mtime_ns,
        "nlink": value.st_nlink,
        "path": relative_path,
        "sha256": sha256,
        "size": value.st_size,
        "uid": value.st_uid,
    }


def _walk_authority_template_tree(
    directory_fd: int,
    prefix: str,
    expected_files: dict[str, AuthorityFile],
    expected_directories: set[str],
    directory_uid: int,
    directory_mode: int,
    entries: list[dict[str, object]],
) -> None:
    expected_paths = (*expected_directories, *expected_files)
    expected_names = tuple(
        sorted(
            path.rsplit("/", 1)[-1]
            for path in expected_paths
            if path.rpartition("/")[0] == prefix
        )
    )
    names = []
    with os.scandir(directory_fd) as iterator:
        for item in iterator:
            names.append(item.name)
            if len(names) > len(expected_names):
                _refuse("venv authority template exact set")
    if tuple(sorted(names)) != expected_names:
        _refuse("venv authority template exact set")
    for name in sorted(names):
        relative_path = f"{prefix}/{name}" if prefix else name
        before = os.stat(
            name,
            dir_fd=directory_fd,
            follow_symlinks=False,
        )
        if relative_path in expected_directories:
            if (
                not stat.S_ISDIR(before.st_mode)
                or before.st_uid != directory_uid
                or stat.S_IMODE(before.st_mode) != directory_mode
            ):
                _refuse("venv authority template directory")
            child_fd = -1
            active_error = None
            try:
                child_fd = os.open(
                    name,
                    os.O_RDONLY
                    | os.O_DIRECTORY
                    | os.O_CLOEXEC
                    | os.O_NOFOLLOW,
                    dir_fd=directory_fd,
                )
                if _scanner_node_state(os.fstat(child_fd)) != (
                    _scanner_node_state(before)
                ):
                    _refuse("venv authority template directory identity")
                entries.append(
                    _authority_template_entry(
                        relative_path,
                        "dir",
                        before,
                        "",
                    )
                )
                _walk_authority_template_tree(
                    child_fd,
                    relative_path,
                    expected_files,
                    expected_directories,
                    directory_uid,
                    directory_mode,
                    entries,
                )
                after_fd = os.fstat(child_fd)
                after_name = os.stat(
                    name,
                    dir_fd=directory_fd,
                    follow_symlinks=False,
                )
                if (
                    _scanner_node_state(after_fd)
                    != _scanner_node_state(before)
                    or _scanner_node_state(after_name)
                    != _scanner_node_state(before)
                ):
                    _refuse("venv authority template directory stability")
            except BaseException as error:
                active_error = error
            close_errors = []
            if child_fd >= 0:
                try:
                    _close_scanner_owned(child_fd, "authority-parent")
                except BaseException as error:
                    close_errors.append(error)
            _resolve_authority_active_closes(active_error, close_errors)
            continue
        expected = expected_files.get(relative_path)
        if (
            expected is None
            or not stat.S_ISREG(before.st_mode)
            or before.st_uid != expected.uid
            or stat.S_IMODE(before.st_mode) != expected.mode
            or before.st_nlink != expected.nlink
            or before.st_size != expected.size
        ):
            _refuse("venv authority template file")
        entries.append(
            _authority_template_entry(
                relative_path,
                "regular",
                before,
                expected.sha256,
            )
        )


def _authority_template_tree_sha256(
    manifest: VenvAuthorityManifest,
    root_fd: int,
) -> str:
    template_files = tuple(
        item
        for item in manifest.files
        if item.relative_path.startswith("scripts/")
    )
    if not template_files:
        _refuse("venv authority template manifest")
    expected_files = {
        item.relative_path.removeprefix("scripts/"): item
        for item in template_files
    }
    expected_directories = set()
    for relative_path in expected_files:
        parts = PurePosixPath(relative_path).parts
        for index in range(1, len(parts)):
            expected_directories.add(PurePosixPath(*parts[:index]).as_posix())
    scripts_before = os.stat(
        "scripts",
        dir_fd=root_fd,
        follow_symlinks=False,
    )
    if (
        not stat.S_ISDIR(scripts_before.st_mode)
        or scripts_before.st_uid != manifest.directory_uid
        or stat.S_IMODE(scripts_before.st_mode) != manifest.directory_mode
    ):
        _refuse("venv authority template root")
    scripts_fd = -1
    entries = []
    active_error = None
    try:
        scripts_fd = os.open(
            "scripts",
            os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW,
            dir_fd=root_fd,
        )
        if _scanner_node_state(os.fstat(scripts_fd)) != _scanner_node_state(
            scripts_before
        ):
            _refuse("venv authority template root identity")
        _walk_authority_template_tree(
            scripts_fd,
            "",
            expected_files,
            expected_directories,
            manifest.directory_uid,
            manifest.directory_mode,
            entries,
        )
        scripts_after_fd = os.fstat(scripts_fd)
        scripts_after_name = os.stat(
            "scripts",
            dir_fd=root_fd,
            follow_symlinks=False,
        )
        if (
            _scanner_node_state(scripts_after_fd)
            != _scanner_node_state(scripts_before)
            or _scanner_node_state(scripts_after_name)
            != _scanner_node_state(scripts_before)
        ):
            _refuse("venv authority template root stability")
    except BaseException as error:
        active_error = error
    close_errors = []
    if scripts_fd >= 0:
        try:
            _close_scanner_owned(scripts_fd, "authority-parent")
        except BaseException as error:
            close_errors.append(error)
    _resolve_authority_active_closes(active_error, close_errors)
    raw = json.dumps(
        sorted(entries, key=lambda item: item["path"]),
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")
    return hashlib.sha256(raw).hexdigest()


@_guard_public("venv authority fd capture untrusted shape")
def capture_venv_authority_fd(
    manifest: VenvAuthorityManifest,
    root_fd: int,
) -> VenvAuthorityCapture:
    validate_venv_authority_manifest(manifest)
    if type(root_fd) is not int or root_fd < 0:
        _refuse("venv authority descriptor")
    root_before = os.fstat(root_fd)
    if (
        not stat.S_ISDIR(root_before.st_mode)
        or root_before.st_uid != manifest.directory_uid
        or stat.S_IMODE(root_before.st_mode) != manifest.directory_mode
    ):
        _refuse("venv authority root")
    template_tree_before = _authority_template_tree_sha256(
        manifest,
        root_fd,
    )
    captured = tuple(
        _authority_runtime_file(
            item,
            root_fd,
            manifest.directory_uid,
            manifest.directory_mode,
        )
        for item in manifest.files
    )
    files = tuple(item[0] for item in captured)
    contents = tuple(item[1] for item in captured)
    template_tree_after = _authority_template_tree_sha256(
        manifest,
        root_fd,
    )
    root_after = os.fstat(root_fd)
    if (
        template_tree_after != template_tree_before
        or _scanner_node_state(root_after) != _scanner_node_state(root_before)
    ):
        _refuse("venv authority root stability")
    evidence = VenvAuthorityRuntimeEvidence(
        manifest.manifest_sha256,
        root_after.st_dev,
        root_after.st_ino,
        root_after.st_uid,
        root_after.st_gid,
        stat.S_IMODE(root_after.st_mode),
        root_after.st_nlink,
        root_after.st_size,
        root_after.st_ctime_ns,
        root_after.st_mtime_ns,
        template_tree_after,
        files,
        "0" * 64,
    )
    sealed = replace(
        evidence,
        evidence_sha256=_venv_authority_runtime_sha256(evidence),
    )
    validate_venv_authority_runtime_evidence(sealed, manifest)
    capture = VenvAuthorityCapture(sealed, contents)
    validate_venv_authority_capture(capture, manifest)
    return capture


@_guard_public("venv authority fd verification untrusted shape")
def verify_venv_authority_fd(
    manifest: VenvAuthorityManifest,
    root_fd: int,
) -> VenvAuthorityRuntimeEvidence:
    return capture_venv_authority_fd(manifest, root_fd).evidence


def _run_with_creation_umask(operation: Callable[[], object]) -> object:
    if not callable(operation):
        _refuse("creation umask operation")
    old_umask = os.umask(0o022)
    result = None
    active_error = None
    try:
        result = operation()
    except BaseException as error:
        active_error = error
    restore_error = None
    observed = None
    try:
        observed = os.umask(old_umask)
    except BaseException as error:
        restore_error = error
    if restore_error is not None:
        if isinstance(active_error, (MemoryError, SystemExit, KeyboardInterrupt)):
            raise active_error
        composite = I155ContractError(
            "i155 origin contract refused: creation umask restore failed"
        )
        if active_error is not None:
            raise composite from active_error
        raise composite from restore_error
    if observed != 0o022:
        composite = I155ContractError(
            "i155 origin contract refused: creation umask drift"
        )
        if active_error is not None:
            raise composite from active_error
        raise composite
    if active_error is not None:
        raise active_error
    return result


@_guard_public("sealed venv builder untrusted shape")
def build_sealed_venv_builder(
    capture: VenvAuthorityCapture,
):
    manifest = build_venv_authority_manifest()
    validate_venv_authority_capture(capture, manifest)
    source = next(
        item for item in capture.contents if item.relative_path == "__init__.py"
    )
    filename = f"{manifest.root}/__init__.py"
    namespace = {
        "__builtins__": __builtins__,
        "__file__": filename,
        "__name__": "_i155_sealed_venv",
        "__package__": None,
    }
    code = compile(source.raw, filename, "exec", dont_inherit=True)
    module = types.ModuleType("_i155_sealed_venv")
    module.__dict__.update(namespace)
    exec(code, module.__dict__)
    base_builder = module.__dict__.get("EnvBuilder")
    if not isinstance(base_builder, type):
        _refuse("sealed venv builder class")

    class NoProcessEnvBuilder(base_builder):
        def _call_new_python(self, context, *args, **kwargs):
            _refuse("sealed venv child process")

    builder = NoProcessEnvBuilder(
        system_site_packages=False,
        clear=False,
        symlinks=False,
        upgrade=False,
        with_pip=False,
        prompt=None,
        upgrade_deps=False,
    )
    if (
        builder.system_site_packages is not False
        or builder.clear is not False
        or builder.symlinks is not False
        or builder.upgrade is not False
        or builder.with_pip is not False
        or builder.upgrade_deps is not False
        or builder.orig_prompt is not None
    ):
        _refuse("sealed venv builder flags")
    return builder


def _owned_directory_identity(value: os.stat_result) -> tuple[int, ...]:
    return (
        value.st_dev,
        value.st_ino,
        value.st_uid,
        value.st_gid,
        stat.S_IMODE(value.st_mode),
    )


def _clear_owned_creation_tree(
    directory_fd: int,
    counters: dict[str, int],
    owner_uid: int,
) -> None:
    names = []
    with os.scandir(directory_fd) as iterator:
        for item in iterator:
            names.append(item.name)
            counters["entries"] += 1
            if counters["entries"] > MAX_SNAPSHOT_ENTRIES:
                _refuse("creation cleanup entry cap")
    for name in sorted(names):
        before = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
        if before.st_uid != owner_uid:
            _refuse("creation cleanup entry owner")
        if stat.S_ISDIR(before.st_mode):
            child_fd = -1
            active_error = None
            try:
                child_fd = os.open(
                    name,
                    os.O_RDONLY
                    | os.O_DIRECTORY
                    | os.O_CLOEXEC
                    | os.O_NOFOLLOW,
                    dir_fd=directory_fd,
                )
                if _scanner_node_state(os.fstat(child_fd)) != (
                    _scanner_node_state(before)
                ):
                    _refuse("creation cleanup directory identity")
                _clear_owned_creation_tree(child_fd, counters, owner_uid)
                os.fsync(child_fd)
                after_fd = os.fstat(child_fd)
                after_name = os.stat(
                    name,
                    dir_fd=directory_fd,
                    follow_symlinks=False,
                )
                if (
                    _owned_directory_identity(after_fd)
                    != _owned_directory_identity(before)
                    or _scanner_node_state(after_name)
                    != _scanner_node_state(after_fd)
                    or after_fd.st_nlink != 2
                ):
                    _refuse("creation cleanup directory stability")
            except BaseException as error:
                active_error = error
            close_errors = []
            if child_fd >= 0:
                try:
                    _close_scanner_owned(child_fd, "creation-child")
                except BaseException as error:
                    close_errors.append(error)
            _resolve_authority_active_closes(active_error, close_errors)
            final_name = os.stat(
                name,
                dir_fd=directory_fd,
                follow_symlinks=False,
            )
            if _scanner_node_state(final_name) != _scanner_node_state(after_fd):
                _refuse("creation cleanup directory final identity")
            os.rmdir(name, dir_fd=directory_fd)
            os.fsync(directory_fd)
            continue
        if (
            not (stat.S_ISREG(before.st_mode) or stat.S_ISLNK(before.st_mode))
            or before.st_nlink != 1
        ):
            _refuse("creation cleanup special entry")
        final_name = os.stat(
            name,
            dir_fd=directory_fd,
            follow_symlinks=False,
        )
        if _scanner_node_state(final_name) != _scanner_node_state(before):
            _refuse("creation cleanup leaf stability")
        os.unlink(name, dir_fd=directory_fd)
        os.fsync(directory_fd)


@_guard_public("creation cleanup untrusted shape")
def remove_exact_owned_creation_target(
    parent_fd: int,
    name: str,
    target_fd: int,
    expected_device: int,
    expected_inode: int,
    owner_uid: int,
) -> bool:
    if (
        type(parent_fd) is not int
        or parent_fd < 0
        or type(target_fd) is not int
        or target_fd < 0
        or type(name) is not str
        or not _SAFE_ID.fullmatch(name)
        or type(expected_device) is not int
        or expected_device < 0
        or type(expected_inode) is not int
        or expected_inode < 0
        or type(owner_uid) is not int
        or owner_uid < 0
    ):
        _refuse("creation cleanup arguments")
    target_before = os.fstat(target_fd)
    parent_name = os.stat(
        name,
        dir_fd=parent_fd,
        follow_symlinks=False,
    )
    if (
        not stat.S_ISDIR(target_before.st_mode)
        or target_before.st_dev != expected_device
        or target_before.st_ino != expected_inode
        or target_before.st_uid != owner_uid
        or _scanner_node_state(parent_name)
        != _scanner_node_state(target_before)
    ):
        _refuse("creation cleanup target identity")
    active_error = None
    try:
        _clear_owned_creation_tree(target_fd, {"entries": 0}, owner_uid)
        os.fsync(target_fd)
    except BaseException as error:
        active_error = error
    close_errors = []
    try:
        _close_scanner_owned(target_fd, "creation-target")
    except BaseException as error:
        close_errors.append(error)
    _resolve_authority_active_closes(active_error, close_errors)
    final_name = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    if (
        final_name.st_dev != expected_device
        or final_name.st_ino != expected_inode
        or final_name.st_uid != owner_uid
        or not stat.S_ISDIR(final_name.st_mode)
        or final_name.st_nlink != 2
    ):
        _refuse("creation cleanup target final identity")
    os.rmdir(name, dir_fd=parent_fd)
    os.fsync(parent_fd)
    try:
        os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    except FileNotFoundError:
        return True
    _refuse("creation cleanup target remains")


def _write_creation_evidence_file(
    directory_fd: int,
    name: str,
    declared_path: str,
    raw: bytes,
    mode: int,
    owner_uid: int,
) -> CreatedNodeEvidence:
    file_fd = -1
    active_error = None
    try:
        file_fd = os.open(
            name,
            os.O_WRONLY
            | os.O_CREAT
            | os.O_EXCL
            | os.O_CLOEXEC
            | os.O_NOFOLLOW,
            mode,
            dir_fd=directory_fd,
        )
        os.fchmod(file_fd, mode)
        offset = 0
        while offset < len(raw):
            written = os.write(file_fd, raw[offset:])
            if written <= 0:
                _refuse("creation evidence short write")
            offset += written
        os.fsync(file_fd)
    except BaseException as error:
        active_error = error
    close_errors = []
    if file_fd >= 0:
        try:
            _close_scanner_owned(file_fd, "capture-leaf")
        except BaseException as error:
            close_errors.append(error)
    _resolve_authority_active_closes(active_error, close_errors)
    os.fsync(directory_fd)
    node, observed = _capture_bound_regular_node(
        directory_fd,
        name,
        declared_path,
        owner_uid,
        mode,
        len(raw),
        True,
    )
    if observed != raw or node.sha256 != hashlib.sha256(raw).hexdigest():
        _refuse("creation evidence readback")
    return node


@_guard_public("creation evidence persistence untrusted shape")
def persist_creation_evidence(
    plan: AttemptPlan,
    parent_fd: int,
    bundle: CreationEvidenceBundle,
) -> PersistedCreationEvidence:
    validate_attempt_plan(plan)
    validate_creation_evidence_bundle(bundle, plan)
    if type(parent_fd) is not int or parent_fd < 0:
        _refuse("creation evidence parent descriptor")
    parent_before = os.fstat(parent_fd)
    if (
        not stat.S_ISDIR(parent_before.st_mode)
        or parent_before.st_uid != plan.owner_uid
        or stat.S_IMODE(parent_before.st_mode) != 0o700
    ):
        _refuse("creation evidence parent")
    name = PurePosixPath(plan.evidence_root).name
    try:
        os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    except FileNotFoundError:
        pass
    else:
        _refuse("creation evidence requires absent")
    os.mkdir(name, plan.evidence_dir_mode, dir_fd=parent_fd)
    os.fsync(parent_fd)
    reserved = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    if (
        not stat.S_ISDIR(reserved.st_mode)
        or reserved.st_uid != plan.owner_uid
    ):
        _refuse("creation evidence reservation")
    evidence_fd = -1
    evidence_device = reserved.st_dev
    evidence_inode = reserved.st_ino
    active_error = None
    snapshot = None
    receipt = None
    try:
        evidence_fd = os.open(
            name,
            os.O_RDONLY
            | os.O_DIRECTORY
            | os.O_CLOEXEC
            | os.O_NOFOLLOW,
            dir_fd=parent_fd,
        )
        os.fchmod(evidence_fd, plan.evidence_dir_mode)
        created = os.fstat(evidence_fd)
        created_name = os.stat(
            name,
            dir_fd=parent_fd,
            follow_symlinks=False,
        )
        if (
            _scanner_node_state(created_name) != _scanner_node_state(created)
            or created.st_uid != plan.owner_uid
            or stat.S_IMODE(created.st_mode) != plan.evidence_dir_mode
        ):
            _refuse("creation evidence directory identity")
        snapshot = _write_creation_evidence_file(
            evidence_fd,
            PurePosixPath(plan.snapshot_path).name,
            plan.snapshot_path,
            bundle.artifact_raw,
            plan.snapshot_mode,
            plan.owner_uid,
        )
        receipt = _write_creation_evidence_file(
            evidence_fd,
            PurePosixPath(plan.receipt_path).name,
            plan.receipt_path,
            bundle.receipt_raw,
            plan.receipt_mode,
            plan.owner_uid,
        )
        os.fsync(evidence_fd)
    except BaseException as error:
        active_error = error
    if active_error is not None:
        cleanup_error = None
        if evidence_fd < 0:
            try:
                evidence_fd = os.open(
                    name,
                    os.O_RDONLY
                    | os.O_DIRECTORY
                    | os.O_CLOEXEC
                    | os.O_NOFOLLOW,
                    dir_fd=parent_fd,
                )
                reopened = os.fstat(evidence_fd)
                if (
                    reopened.st_dev != evidence_device
                    or reopened.st_ino != evidence_inode
                ):
                    _refuse("creation evidence cleanup identity")
            except BaseException as error:
                cleanup_error = error
        if evidence_fd >= 0 and cleanup_error is None:
            try:
                remove_exact_owned_creation_target(
                    parent_fd,
                    name,
                    evidence_fd,
                    evidence_device,
                    evidence_inode,
                    plan.owner_uid,
                )
                evidence_fd = -1
            except BaseException as error:
                cleanup_error = error
        if cleanup_error is not None:
            composite = I155ContractError(
                "i155 origin contract refused: creation evidence cleanup failed"
            )
            raise composite from active_error
        raise active_error
    directory = os.fstat(evidence_fd)
    close_error = None
    try:
        _close_scanner_owned(evidence_fd, "creation-target")
        evidence_fd = -1
    except BaseException as error:
        close_error = error
    _resolve_authority_active_closes(None, [close_error] if close_error else [])
    os.fsync(parent_fd)
    final_name = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    if (
        _scanner_node_state(final_name) != _scanner_node_state(directory)
        or snapshot is None
        or receipt is None
    ):
        _refuse("creation evidence final identity")
    return PersistedCreationEvidence(
        directory.st_dev,
        directory.st_ino,
        directory.st_uid,
        stat.S_IMODE(directory.st_mode),
        snapshot,
        receipt,
    )


def _normalize_fresh_venv_files(target_fd: int, owner_uid: int) -> None:
    expected_modes = {
        "Activate.ps1": 0o644,
        "activate": 0o644,
        "activate.csh": 0o644,
        "activate.fish": 0o644,
        "python": 0o755,
        "python3": 0o755,
        "python3.11": 0o755,
    }
    bin_before = os.stat("bin", dir_fd=target_fd, follow_symlinks=False)
    if not stat.S_ISDIR(bin_before.st_mode) or bin_before.st_uid != owner_uid:
        _refuse("creation normalize bin")
    bin_fd = os.open(
        "bin",
        os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW,
        dir_fd=target_fd,
    )
    active_error = None
    try:
        if _scanner_node_state(os.fstat(bin_fd)) != _scanner_node_state(
            bin_before
        ):
            _refuse("creation normalize bin identity")
        for name, mode in expected_modes.items():
            before = os.stat(name, dir_fd=bin_fd, follow_symlinks=False)
            if (
                not stat.S_ISREG(before.st_mode)
                or before.st_uid != owner_uid
                or before.st_nlink != 1
            ):
                _refuse("creation normalize file")
            leaf_fd = os.open(
                name,
                os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW,
                dir_fd=bin_fd,
            )
            leaf_error = None
            try:
                opened = os.fstat(leaf_fd)
                if (
                    opened.st_dev != before.st_dev
                    or opened.st_ino != before.st_ino
                ):
                    _refuse("creation normalize file identity")
                os.fchmod(leaf_fd, mode)
                os.fsync(leaf_fd)
                after_fd = os.fstat(leaf_fd)
                after_name = os.stat(
                    name,
                    dir_fd=bin_fd,
                    follow_symlinks=False,
                )
                if (
                    _scanner_node_state(after_name)
                    != _scanner_node_state(after_fd)
                    or stat.S_IMODE(after_fd.st_mode) != mode
                ):
                    _refuse("creation normalize file stability")
            except BaseException as error:
                leaf_error = error
            close_errors = []
            try:
                _close_scanner_owned(leaf_fd, "capture-leaf")
            except BaseException as error:
                close_errors.append(error)
            _resolve_authority_active_closes(leaf_error, close_errors)
        os.fsync(bin_fd)
    except BaseException as error:
        active_error = error
    close_errors = []
    try:
        _close_scanner_owned(bin_fd, "creation-child")
    except BaseException as error:
        close_errors.append(error)
    _resolve_authority_active_closes(active_error, close_errors)
    cfg_fd = os.open(
        "pyvenv.cfg",
        os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW,
        dir_fd=target_fd,
    )
    cfg_error = None
    try:
        cfg_stat = os.fstat(cfg_fd)
        if (
            not stat.S_ISREG(cfg_stat.st_mode)
            or cfg_stat.st_uid != owner_uid
            or cfg_stat.st_nlink != 1
        ):
            _refuse("creation normalize cfg")
        os.fchmod(cfg_fd, 0o644)
        os.fsync(cfg_fd)
    except BaseException as error:
        cfg_error = error
    close_errors = []
    try:
        _close_scanner_owned(cfg_fd, "capture-leaf")
    except BaseException as error:
        close_errors.append(error)
    _resolve_authority_active_closes(cfg_error, close_errors)
    os.fsync(target_fd)


def _fsync_fresh_venv_tree(
    directory_fd: int,
    owner_uid: int,
    counters: dict[str, int],
) -> None:
    names = []
    with os.scandir(directory_fd) as iterator:
        for item in iterator:
            names.append(item.name)
            counters["entries"] += 1
            if counters["entries"] > MAX_SNAPSHOT_ENTRIES:
                _refuse("creation fsync entry cap")
    for name in sorted(names):
        before = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
        if before.st_uid != owner_uid:
            _refuse("creation fsync owner")
        if stat.S_ISDIR(before.st_mode):
            child_fd = os.open(
                name,
                os.O_RDONLY
                | os.O_DIRECTORY
                | os.O_CLOEXEC
                | os.O_NOFOLLOW,
                dir_fd=directory_fd,
            )
            child_error = None
            try:
                if _scanner_node_state(os.fstat(child_fd)) != (
                    _scanner_node_state(before)
                ):
                    _refuse("creation fsync directory identity")
                _fsync_fresh_venv_tree(child_fd, owner_uid, counters)
                os.fsync(child_fd)
            except BaseException as error:
                child_error = error
            close_errors = []
            try:
                _close_scanner_owned(child_fd, "creation-child")
            except BaseException as error:
                close_errors.append(error)
            _resolve_authority_active_closes(child_error, close_errors)
            continue
        if stat.S_ISLNK(before.st_mode):
            continue
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
            _refuse("creation fsync file")
        leaf_fd = os.open(
            name,
            os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW,
            dir_fd=directory_fd,
        )
        leaf_error = None
        try:
            if _scanner_node_state(os.fstat(leaf_fd)) != (
                _scanner_node_state(before)
            ):
                _refuse("creation fsync file identity")
            os.fsync(leaf_fd)
        except BaseException as error:
            leaf_error = error
        close_errors = []
        try:
            _close_scanner_owned(leaf_fd, "capture-leaf")
        except BaseException as error:
            close_errors.append(error)
        _resolve_authority_active_closes(leaf_error, close_errors)
    os.fsync(directory_fd)


def _open_fresh_site_fd(target_fd: int, owner_uid: int) -> int:
    owned = []
    parent_fd = target_fd
    try:
        for name in ("lib", "python3.11", "site-packages"):
            before = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
            if not stat.S_ISDIR(before.st_mode) or before.st_uid != owner_uid:
                _refuse("creation site component")
            child_fd = os.open(
                name,
                os.O_RDONLY
                | os.O_DIRECTORY
                | os.O_CLOEXEC
                | os.O_NOFOLLOW,
                dir_fd=parent_fd,
            )
            owned.append(child_fd)
            if _scanner_node_state(os.fstat(child_fd)) != (
                _scanner_node_state(before)
            ):
                _refuse("creation site component identity")
            parent_fd = child_fd
        result = owned.pop()
    except BaseException:
        for fd in reversed(owned):
            try:
                os.close(fd)
            except OSError:
                pass
        raise
    for fd in reversed(owned):
        _close_scanner_owned(fd, "creation-child")
    return result


@_guard_public("directory scanner untrusted shape")
def scan_directory_snapshot(root_fd: int, owner_uid: int) -> DirectorySnapshot:
    if (
        type(root_fd) is not int
        or root_fd < 0
        or type(owner_uid) is not int
        or owner_uid < 0
    ):
        _refuse("snapshot scanner arguments")
    internal_fd = -1
    result = None
    active_error = None
    try:
        internal_fd = os.dup(root_fd)
        root_before = os.fstat(internal_fd)
        if not stat.S_ISDIR(root_before.st_mode) or root_before.st_uid != owner_uid:
            _refuse("snapshot scanner root")
        counters = {"entries": 0, "path_bytes": 0, "regular_bytes": 0}
        entries = _scan_directory_contents(
            internal_fd,
            "",
            owner_uid,
            counters,
        )
        root_after = os.fstat(internal_fd)
        if _scanner_node_state(root_after) != _scanner_node_state(root_before):
            _refuse("snapshot scanner root stability")
        result = build_directory_snapshot(tuple(entries))
    except BaseException as error:
        active_error = error
    close_error = None
    if internal_fd >= 0:
        try:
            _close_scanner_owned(internal_fd, "root-copy")
        except BaseException as error:
            close_error = error
    _resolve_scanner_active_close(active_error, close_error)
    if result is None:
        _refuse("snapshot scanner missing result")
    return result


def _prove_site_component_relation(
    target_fd: int,
    site_before: os.stat_result,
    owner_uid: int,
) -> None:
    component_fds = []
    active_error = None
    try:
        parent_fd = target_fd
        for name in ("lib", "python3.11", "site-packages"):
            before = os.stat(
                name,
                dir_fd=parent_fd,
                follow_symlinks=False,
            )
            if not stat.S_ISDIR(before.st_mode) or before.st_uid != owner_uid:
                _refuse("creation snapshot site component")
            child_fd = os.open(
                name,
                os.O_RDONLY
                | os.O_DIRECTORY
                | os.O_CLOEXEC
                | os.O_NOFOLLOW,
                dir_fd=parent_fd,
            )
            component_fds.append(child_fd)
            if _scanner_node_state(os.fstat(child_fd)) != _scanner_node_state(
                before
            ):
                _refuse("creation snapshot site component identity")
            after_name = os.stat(
                name,
                dir_fd=parent_fd,
                follow_symlinks=False,
            )
            if _scanner_node_state(after_name) != _scanner_node_state(before):
                _refuse("creation snapshot site component stability")
            parent_fd = child_fd
        if _scanner_node_state(os.fstat(component_fds[-1])) != (
            _scanner_node_state(site_before)
        ):
            _refuse("creation snapshot site relation")
    except BaseException as error:
        active_error = error
    close_errors = []
    for fd in reversed(component_fds):
        try:
            _close_scanner_owned(fd, "site-component")
        except BaseException as error:
            close_errors.append(error)
    _resolve_scanner_active_close(
        active_error,
        close_errors[0] if close_errors else None,
    )


def _created_directory_from_fd(
    path: str,
    value: os.stat_result,
    snapshot: DirectorySnapshot,
) -> CreatedNodeEvidence:
    return CreatedNodeEvidence(
        path,
        "directory",
        value.st_dev,
        value.st_ino,
        value.st_uid,
        stat.S_IMODE(value.st_mode),
        value.st_nlink,
        value.st_size,
        snapshot.snapshot_sha256,
    )


@_guard_public("creation snapshot capture untrusted shape")
def capture_creation_snapshot_artifact(
    plan: AttemptPlan,
    target_fd: int,
    site_fd: int,
) -> CreationSnapshotArtifact:
    validate_attempt_plan(plan)
    if (
        type(target_fd) is not int
        or target_fd < 0
        or type(site_fd) is not int
        or site_fd < 0
    ):
        _refuse("creation snapshot capture descriptors")
    target_before = os.fstat(target_fd)
    site_before = os.fstat(site_fd)
    if (
        not stat.S_ISDIR(target_before.st_mode)
        or target_before.st_uid != plan.owner_uid
        or stat.S_IMODE(target_before.st_mode) != plan.target_mode
        or not stat.S_ISDIR(site_before.st_mode)
        or site_before.st_uid != plan.owner_uid
        or stat.S_IMODE(site_before.st_mode) != 0o755
    ):
        _refuse("creation snapshot capture roots")
    _prove_site_component_relation(target_fd, site_before, plan.owner_uid)
    target_snapshot = scan_directory_snapshot(target_fd, plan.owner_uid)
    site_snapshot = scan_directory_snapshot(site_fd, plan.owner_uid)
    target_after = os.fstat(target_fd)
    site_after = os.fstat(site_fd)
    if (
        _scanner_node_state(target_after) != _scanner_node_state(target_before)
        or _scanner_node_state(site_after) != _scanner_node_state(site_before)
    ):
        _refuse("creation snapshot capture stability")
    artifact = CreationSnapshotArtifact(
        1,
        CONTRACT_ID,
        plan.plan_sha256,
        plan.snapshot_path,
        plan.snapshot_mode,
        _created_directory_from_fd(
            plan.target_root,
            target_after,
            target_snapshot,
        ),
        _created_directory_from_fd(
            f"{plan.target_root}/lib/python3.11/site-packages",
            site_after,
            site_snapshot,
        ),
        target_snapshot,
        site_snapshot,
    )
    validate_creation_snapshot_artifact(artifact, plan)
    return artifact


def _expected_pyvenv_cfg_bytes(plan: AttemptPlan) -> bytes:
    expected_home = BASE_INTERPRETER.resolved_path.rsplit("/", 1)[0]
    expected_command = (
        f"{BASE_INTERPRETER.invoke_path} -m venv --copies --without-pip "
        f"{plan.target_root}"
    )
    return (
        f"home = {expected_home}\n"
        "include-system-site-packages = false\n"
        f"version = {BASE_INTERPRETER.version}\n"
        f"executable = {BASE_INTERPRETER.resolved_path}\n"
        f"command = {expected_command}\n"
    ).encode("utf-8")


def _replace_expected_venv_template(
    content: VenvAuthorityContent,
    plan: AttemptPlan,
) -> bytes:
    try:
        text = content.raw.decode("utf-8", errors="strict")
    except UnicodeError:
        _refuse("expected venv template utf8")
    name = PurePosixPath(plan.target_root).name
    replacements = {
        "__VENV_BIN_NAME__": "bin",
        "__VENV_DIR__": plan.target_root,
        "__VENV_NAME__": name,
        "__VENV_PROMPT__": f"({name}) ",
        "__VENV_PYTHON__": f"{plan.target_root}/bin/python3.11",
    }
    if content.relative_path.endswith(".ps1"):
        quote = lambda value: "'" + value.replace("'", "''") + "'"
    else:
        quote = shlex.quote
    for key, value in replacements.items():
        text = text.replace(key, quote(value))
    return text.encode("utf-8")


def _expected_fresh_venv_tree_projection(
    tree: ExpectedFreshVenvTree,
) -> dict[str, object]:
    return {
        "attempt_plan_sha256": tree.attempt_plan_sha256,
        "authority_evidence_sha256": tree.authority_evidence_sha256,
        "entries": [
            {
                name: getattr(item, name)
                for name in ExpectedFreshVenvEntry.__slots__
            }
            for item in tree.entries
        ],
    }


def _expected_fresh_venv_tree_sha256(tree: ExpectedFreshVenvTree) -> str:
    raw = json.dumps(
        _expected_fresh_venv_tree_projection(tree),
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")
    return hashlib.sha256(raw).hexdigest()


def _derive_expected_fresh_venv_tree(
    plan: AttemptPlan,
    capture: VenvAuthorityCapture,
) -> ExpectedFreshVenvTree:
    contents = {item.relative_path: item for item in capture.contents}
    script_mapping = {
        "scripts/common/Activate.ps1": "bin/Activate.ps1",
        "scripts/common/activate": "bin/activate",
        "scripts/posix/activate.csh": "bin/activate.csh",
        "scripts/posix/activate.fish": "bin/activate.fish",
    }
    entries = [
        ExpectedFreshVenvEntry(
            "bin", "dir", plan.owner_uid, 0o755, 2, None, "", ""
        ),
        ExpectedFreshVenvEntry(
            "include", "dir", plan.owner_uid, 0o755, 3, None, "", ""
        ),
        ExpectedFreshVenvEntry(
            "include/python3.11",
            "dir",
            plan.owner_uid,
            0o755,
            2,
            None,
            "",
            "",
        ),
        ExpectedFreshVenvEntry("lib", "dir", plan.owner_uid, 0o755, 3, None, "", ""),
        ExpectedFreshVenvEntry(
            "lib/python3.11",
            "dir",
            plan.owner_uid,
            0o755,
            3,
            None,
            "",
            "",
        ),
        ExpectedFreshVenvEntry(
            SITE_PACKAGES_RELATIVE,
            "dir",
            plan.owner_uid,
            0o755,
            2,
            None,
            "",
            "",
        ),
        ExpectedFreshVenvEntry(
            "lib64",
            "symlink",
            plan.owner_uid,
            0o777,
            1,
            3,
            "",
            "lib",
        ),
    ]
    cfg_raw = _expected_pyvenv_cfg_bytes(plan)
    entries.append(
        ExpectedFreshVenvEntry(
            "pyvenv.cfg",
            "regular",
            plan.owner_uid,
            0o644,
            1,
            len(cfg_raw),
            hashlib.sha256(cfg_raw).hexdigest(),
            "",
        )
    )
    manifest = build_venv_authority_manifest()
    for source, destination in script_mapping.items():
        content = contents.get(source)
        if content is None:
            _refuse("expected venv template content")
        raw = _replace_expected_venv_template(content, plan)
        entries.append(
            ExpectedFreshVenvEntry(
                destination,
                "regular",
                plan.owner_uid,
                0o644,
                1,
                len(raw),
                hashlib.sha256(raw).hexdigest(),
                "",
            )
        )
    for name in ("python", "python3", "python3.11"):
        entries.append(
            ExpectedFreshVenvEntry(
                f"bin/{name}",
                "regular",
                plan.owner_uid,
                0o755,
                1,
                manifest.base_interpreter_size,
                BASE_INTERPRETER.sha256,
                "",
            )
        )
    ordered = tuple(sorted(entries, key=lambda item: item.path))
    tree = ExpectedFreshVenvTree(
        plan.plan_sha256,
        capture.evidence.evidence_sha256,
        ordered,
        "0" * 64,
    )
    return replace(tree, tree_sha256=_expected_fresh_venv_tree_sha256(tree))


@_guard_public("expected fresh venv tree untrusted shape")
def validate_expected_fresh_venv_tree(
    tree: ExpectedFreshVenvTree,
    plan: AttemptPlan,
    capture: VenvAuthorityCapture,
) -> bool:
    validate_attempt_plan(plan)
    manifest = build_venv_authority_manifest()
    validate_venv_authority_capture(capture, manifest)
    if type(tree) is not ExpectedFreshVenvTree:
        _refuse("expected fresh venv tree type")
    expected = _derive_expected_fresh_venv_tree(plan, capture)
    if tree != expected:
        _refuse("expected fresh venv tree semantics")
    return True


@_guard_public("expected fresh venv tree builder untrusted shape")
def build_expected_fresh_venv_tree(
    plan: AttemptPlan,
    capture: VenvAuthorityCapture,
) -> ExpectedFreshVenvTree:
    validate_attempt_plan(plan)
    manifest = build_venv_authority_manifest()
    validate_venv_authority_capture(capture, manifest)
    tree = _derive_expected_fresh_venv_tree(plan, capture)
    validate_expected_fresh_venv_tree(tree, plan, capture)
    return tree


@_guard_public("fresh venv snapshot qualification untrusted shape")
def validate_fresh_venv_snapshot(
    snapshot: DirectorySnapshot,
    expected: ExpectedFreshVenvTree,
    plan: AttemptPlan,
    capture: VenvAuthorityCapture,
) -> bool:
    validate_directory_snapshot(snapshot)
    validate_expected_fresh_venv_tree(expected, plan, capture)
    if tuple(item.path for item in snapshot.entries) != tuple(
        item.path for item in expected.entries
    ):
        _refuse("fresh venv snapshot exact set")
    for actual, wanted in zip(
        snapshot.entries,
        expected.entries,
        strict=True,
    ):
        if (
            actual.path != wanted.path
            or actual.kind != wanted.kind
            or actual.uid != wanted.uid
            or actual.mode != wanted.mode
            or actual.nlink != wanted.nlink
            or actual.sha256 != wanted.sha256
            or actual.target != wanted.target
            or (wanted.size is not None and actual.size != wanted.size)
        ):
            _refuse("fresh venv snapshot entry")
    return True


@_guard_public("pyvenv config untrusted shape")
def parse_captured_pyvenv_cfg(
    raw: bytes,
    plan: AttemptPlan,
) -> CapturedPyVenvConfigFacts:
    validate_attempt_plan(plan)
    if (
        type(raw) is not bytes
        or not raw
        or len(raw) > MAX_PYVENV_CFG_BYTES
        or raw.startswith(b"\xef\xbb\xbf")
        or b"\x00" in raw
        or b"\r" in raw
        or not raw.endswith(b"\n")
        or raw.endswith(b"\n\n")
    ):
        _refuse("pyvenv config framing")
    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeError:
        _refuse("pyvenv config utf8")
    lines = text[:-1].split("\n")
    keys = (
        "home",
        "include-system-site-packages",
        "version",
        "executable",
        "command",
    )
    if len(lines) != len(keys) or any(not line for line in lines):
        _refuse("pyvenv config lines")
    parsed = []
    for expected_key, line in zip(keys, lines, strict=True):
        parts = line.split(" = ")
        if len(parts) != 2 or parts[0] != expected_key:
            _refuse("pyvenv config keys")
        parsed.append(parts[1])
    if raw != _expected_pyvenv_cfg_bytes(plan):
        _refuse("pyvenv config values")
    return CapturedPyVenvConfigFacts(
        parsed[0],
        False,
        parsed[2],
        parsed[3],
        parsed[4],
    )


def _capture_bound_regular_node(
    parent_fd: int,
    name: str,
    declared_path: str,
    owner_uid: int,
    expected_mode: int,
    byte_cap: int,
    collect: bool,
) -> tuple[CreatedNodeEvidence, bytes]:
    before = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    if (
        not stat.S_ISREG(before.st_mode)
        or before.st_uid != owner_uid
        or stat.S_IMODE(before.st_mode) != expected_mode
        or before.st_nlink != 1
        or before.st_size > byte_cap
    ):
        _refuse("creation capture regular preflight")
    leaf_fd = -1
    result = None
    collected = []
    active_error = None
    try:
        leaf_fd = os.open(
            name,
            os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW,
            dir_fd=parent_fd,
        )
        if _scanner_node_state(os.fstat(leaf_fd)) != _scanner_node_state(before):
            _refuse("creation capture regular identity")
        digest = hashlib.sha256()
        total = 0
        while True:
            remaining = before.st_size - total
            chunk = os.read(leaf_fd, min(65536, max(1, remaining + 1)))
            if not chunk:
                break
            total += len(chunk)
            if total > before.st_size or total > byte_cap:
                _refuse("creation capture regular growth")
            digest.update(chunk)
            if collect:
                collected.append(chunk)
        after_fd = os.fstat(leaf_fd)
        after_name = os.stat(
            name,
            dir_fd=parent_fd,
            follow_symlinks=False,
        )
        if (
            total != before.st_size
            or _scanner_node_state(after_fd) != _scanner_node_state(before)
            or _scanner_node_state(after_name) != _scanner_node_state(before)
        ):
            _refuse("creation capture regular stability")
        result = CreatedNodeEvidence(
            declared_path,
            "regular",
            after_fd.st_dev,
            after_fd.st_ino,
            after_fd.st_uid,
            stat.S_IMODE(after_fd.st_mode),
            after_fd.st_nlink,
            after_fd.st_size,
            digest.hexdigest(),
        )
    except BaseException as error:
        active_error = error
    close_error = None
    if leaf_fd >= 0:
        try:
            _close_scanner_owned(leaf_fd, "capture-leaf")
        except BaseException as error:
            close_error = error
    _resolve_scanner_active_close(active_error, close_error)
    if result is None:
        _refuse("creation capture regular result")
    return result, b"".join(collected)


def _base_interpreter_runtime_projection(
    evidence: BaseInterpreterRuntimeEvidence,
) -> dict[str, object]:
    return {
        "invoke_ctime_ns": evidence.invoke_ctime_ns,
        "invoke_device": evidence.invoke_device,
        "invoke_gid": evidence.invoke_gid,
        "invoke_inode": evidence.invoke_inode,
        "invoke_mode": evidence.invoke_mode,
        "invoke_mtime_ns": evidence.invoke_mtime_ns,
        "invoke_nlink": evidence.invoke_nlink,
        "invoke_size": evidence.invoke_size,
        "invoke_target": evidence.invoke_target,
        "invoke_uid": evidence.invoke_uid,
        "resolved": _node_projection(evidence.resolved),
    }


def _base_interpreter_runtime_sha256(
    evidence: BaseInterpreterRuntimeEvidence,
) -> str:
    raw = json.dumps(
        _base_interpreter_runtime_projection(evidence),
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")
    return hashlib.sha256(raw).hexdigest()


@_guard_public("base interpreter runtime evidence untrusted shape")
def validate_base_interpreter_runtime_evidence(
    evidence: BaseInterpreterRuntimeEvidence,
) -> bool:
    if type(evidence) is not BaseInterpreterRuntimeEvidence:
        _refuse("base interpreter runtime type")
    _validate_created_node(
        evidence.resolved,
        BASE_INTERPRETER.resolved_path,
        "regular",
        VENV_AUTHORITY_DIRECTORY_UID,
        VENV_AUTHORITY_DIRECTORY_MODE,
    )
    if (
        evidence.invoke_target != "python3.11"
        or any(
            type(value) is not int or value < 0
            for value in (
                evidence.invoke_device,
                evidence.invoke_inode,
                evidence.invoke_uid,
                evidence.invoke_gid,
                evidence.invoke_mode,
                evidence.invoke_nlink,
                evidence.invoke_size,
                evidence.invoke_ctime_ns,
                evidence.invoke_mtime_ns,
            )
        )
        or evidence.invoke_uid != VENV_AUTHORITY_DIRECTORY_UID
        or evidence.invoke_mode != 0o777
        or evidence.invoke_nlink != 1
        or evidence.invoke_size != len(evidence.invoke_target)
        or evidence.resolved.size != BASE_INTERPRETER_SIZE
        or evidence.resolved.sha256 != BASE_INTERPRETER.sha256
        or type(evidence.evidence_sha256) is not str
        or evidence.evidence_sha256
        != _base_interpreter_runtime_sha256(evidence)
    ):
        _refuse("base interpreter runtime evidence")
    return True


@_guard_public("base interpreter fd verification untrusted shape")
def verify_base_interpreter_fd(
    bin_fd: int,
) -> BaseInterpreterRuntimeEvidence:
    if type(bin_fd) is not int or bin_fd < 0:
        _refuse("base interpreter descriptor")
    bin_before = os.fstat(bin_fd)
    if (
        not stat.S_ISDIR(bin_before.st_mode)
        or bin_before.st_uid != VENV_AUTHORITY_DIRECTORY_UID
        or stat.S_IMODE(bin_before.st_mode) != VENV_AUTHORITY_DIRECTORY_MODE
    ):
        _refuse("base interpreter bin")
    invoke_before = os.stat(
        "python",
        dir_fd=bin_fd,
        follow_symlinks=False,
    )
    if (
        not stat.S_ISLNK(invoke_before.st_mode)
        or invoke_before.st_uid != VENV_AUTHORITY_DIRECTORY_UID
        or stat.S_IMODE(invoke_before.st_mode) != 0o777
        or invoke_before.st_nlink != 1
    ):
        _refuse("base interpreter invoke")
    invoke_target = os.readlink("python", dir_fd=bin_fd)
    invoke_after = os.stat(
        "python",
        dir_fd=bin_fd,
        follow_symlinks=False,
    )
    if (
        invoke_target != "python3.11"
        or _scanner_node_state(invoke_after)
        != _scanner_node_state(invoke_before)
    ):
        _refuse("base interpreter invoke stability")
    resolved, _ = _capture_bound_regular_node(
        bin_fd,
        "python3.11",
        BASE_INTERPRETER.resolved_path,
        VENV_AUTHORITY_DIRECTORY_UID,
        VENV_AUTHORITY_DIRECTORY_MODE,
        MAX_SNAPSHOT_REGULAR_BYTES,
        False,
    )
    bin_after = os.fstat(bin_fd)
    if _scanner_node_state(bin_after) != _scanner_node_state(bin_before):
        _refuse("base interpreter bin stability")
    evidence = BaseInterpreterRuntimeEvidence(
        invoke_target,
        invoke_after.st_dev,
        invoke_after.st_ino,
        invoke_after.st_uid,
        invoke_after.st_gid,
        stat.S_IMODE(invoke_after.st_mode),
        invoke_after.st_nlink,
        invoke_after.st_size,
        invoke_after.st_ctime_ns,
        invoke_after.st_mtime_ns,
        resolved,
        "0" * 64,
    )
    sealed = replace(
        evidence,
        evidence_sha256=_base_interpreter_runtime_sha256(evidence),
    )
    validate_base_interpreter_runtime_evidence(sealed)
    return sealed


@_guard_public("interpreter config capture untrusted shape")
def capture_interpreter_config(
    plan: AttemptPlan,
    target_fd: int,
) -> InterpreterConfigCapture:
    validate_attempt_plan(plan)
    if type(target_fd) is not int or target_fd < 0:
        _refuse("interpreter config descriptor")
    target_before = os.fstat(target_fd)
    if (
        not stat.S_ISDIR(target_before.st_mode)
        or target_before.st_uid != plan.owner_uid
        or stat.S_IMODE(target_before.st_mode) != plan.target_mode
    ):
        _refuse("interpreter config target")
    bin_before = os.stat("bin", dir_fd=target_fd, follow_symlinks=False)
    if (
        not stat.S_ISDIR(bin_before.st_mode)
        or bin_before.st_uid != plan.owner_uid
        or stat.S_IMODE(bin_before.st_mode) != 0o755
    ):
        _refuse("interpreter config bin")
    bin_fd = -1
    result = None
    active_error = None
    try:
        bin_fd = os.open(
            "bin",
            os.O_RDONLY
            | os.O_DIRECTORY
            | os.O_CLOEXEC
            | os.O_NOFOLLOW,
            dir_fd=target_fd,
        )
        if _scanner_node_state(os.fstat(bin_fd)) != _scanner_node_state(
            bin_before
        ):
            _refuse("interpreter config bin identity")
        interpreter, _ = _capture_bound_regular_node(
            bin_fd,
            "python",
            plan.fresh_plan.python_path,
            plan.owner_uid,
            0o755,
            MAX_SNAPSHOT_REGULAR_BYTES,
            False,
        )
        cfg, cfg_raw = _capture_bound_regular_node(
            target_fd,
            "pyvenv.cfg",
            plan.fresh_plan.cfg_path,
            plan.owner_uid,
            0o644,
            MAX_PYVENV_CFG_BYTES,
            True,
        )
        facts = parse_captured_pyvenv_cfg(cfg_raw, plan)
        bin_after = os.fstat(bin_fd)
        bin_after_name = os.stat(
            "bin",
            dir_fd=target_fd,
            follow_symlinks=False,
        )
        target_after = os.fstat(target_fd)
        if (
            _scanner_node_state(bin_after) != _scanner_node_state(bin_before)
            or _scanner_node_state(bin_after_name)
            != _scanner_node_state(bin_before)
            or _scanner_node_state(target_after)
            != _scanner_node_state(target_before)
        ):
            _refuse("interpreter config stability")
        result = InterpreterConfigCapture(interpreter, cfg, facts)
    except BaseException as error:
        active_error = error
    close_error = None
    if bin_fd >= 0:
        try:
            _close_scanner_owned(bin_fd, "capture-bin")
        except BaseException as error:
            close_error = error
    _resolve_scanner_active_close(active_error, close_error)
    if result is None:
        _refuse("interpreter config result")
    return result


def _creation_projection(evidence: CreationEvidence) -> dict[str, object]:
    return {
        "adb_executed": evidence.adb_executed,
        "attempt_id": evidence.attempt_id,
        "attempt_plan_sha256": evidence.attempt_plan_sha256,
        "b1_production_sha256": evidence.b1_production_sha256,
        "b1_test_sha256": evidence.b1_test_sha256,
        "base_interpreter": {
            name: getattr(evidence.base_interpreter, name)
            for name in BaseInterpreterFacts.__slots__
        },
        "cfg": _node_projection(evidence.cfg),
        "contract_id": evidence.contract_id,
        "flags": {
            name: getattr(evidence.flags, name) for name in HonestFlags.__slots__
        },
        "fresh_plan_sha256": evidence.fresh_plan_sha256,
        "interpreter": _node_projection(evidence.interpreter),
        "network_access_used": evidence.network_access_used,
        "package_install_executed": evidence.package_install_executed,
        "pip_present": evidence.pip_present,
        "process_executed": evidence.process_executed,
        "pyvenv": {
            name: getattr(evidence.pyvenv, name) for name in PyVenvFacts.__slots__
        },
        "schema": evidence.schema,
        "site": _node_projection(evidence.site),
        "snapshot_artifact_sha256": evidence.snapshot_artifact_sha256,
        "site_snapshot": _snapshot_projection(
            evidence.site_snapshot,
            include_hash=True,
        ),
        "state": evidence.state.value,
        "system_site_packages": evidence.system_site_packages,
        "target": _node_projection(evidence.target),
        "target_snapshot": _snapshot_projection(
            evidence.target_snapshot,
            include_hash=True,
        ),
    }


def _validate_created_node(
    node: CreatedNodeEvidence,
    path: str,
    kind: str,
    uid: int,
    mode: int,
) -> None:
    if (
        type(node) is not CreatedNodeEvidence
        or node.path != path
        or node.kind != kind
        or not _safe_absolute_posix(node.path)
        or any(
            type(value) is not int or value < 0
            for value in (node.device, node.inode, node.uid, node.size)
        )
        or type(node.uid) is not int
        or node.uid != uid
        or type(node.mode) is not int
        or node.mode != mode
        or type(node.nlink) is not int
        or (kind == "directory" and node.nlink < 2)
        or (kind == "regular" and node.nlink != 1)
        or type(node.sha256) is not str
        or not _SHA256.fullmatch(node.sha256)
    ):
        _refuse("created node")


@_guard_public("creation evidence untrusted shape")
def validate_creation_evidence(
    evidence: CreationEvidence,
    plan: AttemptPlan,
) -> bool:
    validate_attempt_plan(plan)
    if type(evidence) is not CreationEvidence:
        _refuse("creation evidence type")
    validate_directory_snapshot(evidence.target_snapshot)
    validate_directory_snapshot(evidence.site_snapshot)
    if any(
        entry.uid != plan.owner_uid
        for snapshot in (evidence.target_snapshot, evidence.site_snapshot)
        for entry in snapshot.entries
    ):
        _refuse("creation snapshot owner")
    _validate_created_node(
        evidence.target,
        plan.target_root,
        "directory",
        plan.owner_uid,
        plan.target_mode,
    )
    _validate_created_node(
        evidence.interpreter,
        plan.fresh_plan.python_path,
        "regular",
        plan.owner_uid,
        0o755,
    )
    if (
        evidence.target.sha256 != evidence.target_snapshot.snapshot_sha256
        or evidence.site.sha256 != evidence.site_snapshot.snapshot_sha256
    ):
        _refuse("creation snapshot binding")
    _validate_created_node(
        evidence.cfg,
        plan.fresh_plan.cfg_path,
        "regular",
        plan.owner_uid,
        0o644,
    )
    site_path = f"{plan.target_root}/lib/python3.11/site-packages"
    _validate_created_node(
        evidence.site,
        site_path,
        "directory",
        plan.owner_uid,
        0o755,
    )
    artifact = CreationSnapshotArtifact(
        1,
        CONTRACT_ID,
        plan.plan_sha256,
        plan.snapshot_path,
        plan.snapshot_mode,
        evidence.target,
        evidence.site,
        evidence.target_snapshot,
        evidence.site_snapshot,
    )
    if (
        type(evidence.schema) is not int
        or evidence.schema != 1
        or evidence.contract_id != CONTRACT_ID
        or evidence.attempt_plan_sha256 != plan.plan_sha256
        or evidence.fresh_plan_sha256 != plan.fresh_plan_sha256
        or evidence.b1_production_sha256 != B1_PARENT_PRODUCTION_SHA256
        or evidence.b1_test_sha256 != B1_PARENT_TEST_SHA256
        or evidence.base_interpreter != BASE_INTERPRETER
        or type(evidence.attempt_id) is not int
        or evidence.attempt_id != 1
        or evidence.state is not QualificationState.CREATED
        or evidence.flags != honest_flags_for_state(QualificationState.CREATED)
        or type(evidence.pyvenv) is not PyVenvFacts
        or evidence.pyvenv.home != BASE_INTERPRETER.resolved_path.rsplit("/", 1)[0]
        or evidence.pyvenv.implementation != BASE_INTERPRETER.implementation
        or evidence.pyvenv.version != BASE_INTERPRETER.version
        or evidence.pyvenv.executable != BASE_INTERPRETER.resolved_path
        or evidence.pyvenv.include_system_site_packages is not False
        or evidence.pip_present is not False
        or evidence.system_site_packages is not False
        or evidence.package_install_executed is not False
        or evidence.network_access_used is not False
        or evidence.process_executed is not False
        or evidence.adb_executed is not False
        or type(evidence.snapshot_artifact_sha256) is not str
        or not _SHA256.fullmatch(evidence.snapshot_artifact_sha256)
        or evidence.snapshot_artifact_sha256
        != creation_snapshot_artifact_sha256(artifact, plan)
    ):
        _refuse("creation evidence")
    return True


@_guard_public("creation receipt untrusted shape")
def creation_receipt_bytes(
    evidence: CreationEvidence,
    plan: AttemptPlan,
) -> bytes:
    validate_creation_evidence(evidence, plan)
    return json.dumps(
        _creation_projection(evidence),
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii") + b"\n"


@_guard_public("creation receipt untrusted shape")
def validate_creation_receipt(
    raw: bytes,
    evidence: CreationEvidence,
    plan: AttemptPlan,
) -> bool:
    validate_creation_evidence(evidence, plan)
    if _load_canonical_json(raw) != _creation_projection(evidence):
        _refuse("creation receipt binding")
    return True


def _bind_created_regular_to_snapshot(
    node: CreatedNodeEvidence,
    absolute_path: str,
    relative_path: str,
    snapshot: DirectorySnapshot,
) -> None:
    matches = tuple(
        entry for entry in snapshot.entries if entry.path == relative_path
    )
    if len(matches) != 1:
        _refuse("creation bundle core snapshot entry")
    entry = matches[0]
    if (
        node.path != absolute_path
        or node.kind != "regular"
        or entry.kind != "regular"
        or entry.target != ""
        or entry.uid != node.uid
        or entry.mode != node.mode
        or entry.nlink != node.nlink
        or entry.size != node.size
        or entry.sha256 != node.sha256
    ):
        _refuse("creation bundle core snapshot binding")


@_guard_public("creation bundle claims untrusted shape")
def validate_creation_bundle_claims(
    evidence: CreationEvidence,
    artifact: CreationSnapshotArtifact,
    plan: AttemptPlan,
) -> bool:
    validate_attempt_plan(plan)
    if (
        type(evidence) is not CreationEvidence
        or type(artifact) is not CreationSnapshotArtifact
    ):
        _refuse("creation bundle claims type")
    expected_cfg_raw = _expected_pyvenv_cfg_bytes(plan)
    cfg_facts = parse_captured_pyvenv_cfg(expected_cfg_raw, plan)
    expected_pyvenv = PyVenvFacts(
        cfg_facts.home,
        BASE_INTERPRETER.implementation,
        cfg_facts.version,
        cfg_facts.executable,
        cfg_facts.include_system_site_packages,
    )
    pip_paths = ("bin/pip", "bin/pip3", "bin/pip3.11")
    if (
        artifact.site_snapshot != build_directory_snapshot(())
        or any(
            entry.path in pip_paths
            for entry in artifact.target_snapshot.entries
        )
        or evidence.interpreter.sha256 != BASE_INTERPRETER.sha256
        or evidence.cfg.size != len(expected_cfg_raw)
        or evidence.cfg.sha256
        != hashlib.sha256(expected_cfg_raw).hexdigest()
        or evidence.pyvenv != expected_pyvenv
        or evidence.pip_present is not False
        or evidence.system_site_packages is not False
        or plan.fresh_plan.system_site_packages is not False
        or plan.fresh_plan.clear is not False
        or plan.fresh_plan.symlinks is not False
        or plan.fresh_plan.upgrade is not False
        or plan.fresh_plan.with_pip is not False
        or plan.fresh_plan.upgrade_deps is not False
        or plan.fresh_plan.prompt is not None
    ):
        _refuse("creation bundle claims")
    return True


@_guard_public("creation evidence bundle untrusted shape")
def validate_creation_evidence_bundle(
    bundle: CreationEvidenceBundle,
    plan: AttemptPlan,
) -> bool:
    validate_attempt_plan(plan)
    if type(bundle) is not CreationEvidenceBundle:
        _refuse("creation evidence bundle type")
    validate_creation_snapshot_artifact(bundle.artifact, plan)
    validate_creation_snapshot_artifact_raw(
        bundle.artifact_raw,
        bundle.artifact,
        plan,
    )
    validate_creation_evidence(bundle.evidence, plan)
    _bind_created_regular_to_snapshot(
        bundle.evidence.interpreter,
        plan.fresh_plan.python_path,
        "bin/python",
        bundle.artifact.target_snapshot,
    )
    _bind_created_regular_to_snapshot(
        bundle.evidence.cfg,
        plan.fresh_plan.cfg_path,
        "pyvenv.cfg",
        bundle.artifact.target_snapshot,
    )
    validate_creation_bundle_claims(bundle.evidence, bundle.artifact, plan)
    validate_creation_receipt(bundle.receipt_raw, bundle.evidence, plan)
    if (
        bundle.evidence.target != bundle.artifact.target
        or bundle.evidence.site != bundle.artifact.site
        or bundle.evidence.target_snapshot != bundle.artifact.target_snapshot
        or bundle.evidence.site_snapshot != bundle.artifact.site_snapshot
        or bundle.evidence.snapshot_artifact_sha256
        != hashlib.sha256(bundle.artifact_raw).hexdigest()
        or bundle.artifact_raw
        != creation_snapshot_artifact_bytes(bundle.artifact, plan)
        or bundle.receipt_raw
        != creation_receipt_bytes(bundle.evidence, plan)
    ):
        _refuse("creation evidence bundle binding")
    return True


@_guard_public("creation evidence bundle builder untrusted shape")
def build_creation_evidence_bundle(
    plan: AttemptPlan,
    target_fd: int,
    site_fd: int,
) -> CreationEvidenceBundle:
    validate_attempt_plan(plan)
    if (
        type(target_fd) is not int
        or target_fd < 0
        or type(site_fd) is not int
        or site_fd < 0
    ):
        _refuse("creation evidence bundle descriptors")
    target_initial = os.fstat(target_fd)
    site_initial = os.fstat(site_fd)
    artifact_before = capture_creation_snapshot_artifact(
        plan,
        target_fd,
        site_fd,
    )
    raw_before = creation_snapshot_artifact_bytes(artifact_before, plan)
    core = capture_interpreter_config(plan, target_fd)
    artifact_after = capture_creation_snapshot_artifact(
        plan,
        target_fd,
        site_fd,
    )
    raw_after = creation_snapshot_artifact_bytes(artifact_after, plan)
    target_final = os.fstat(target_fd)
    site_final = os.fstat(site_fd)
    if (
        artifact_before != artifact_after
        or raw_before != raw_after
        or _scanner_node_state(target_final)
        != _scanner_node_state(target_initial)
        or _scanner_node_state(site_final) != _scanner_node_state(site_initial)
    ):
        _refuse("creation evidence bundle stability")
    _bind_created_regular_to_snapshot(
        core.interpreter,
        plan.fresh_plan.python_path,
        "bin/python",
        artifact_after.target_snapshot,
    )
    _bind_created_regular_to_snapshot(
        core.cfg,
        plan.fresh_plan.cfg_path,
        "pyvenv.cfg",
        artifact_after.target_snapshot,
    )
    # pyvenv.cfg has no implementation field; this value is from the sealed base.
    pyvenv = PyVenvFacts(
        core.pyvenv.home,
        BASE_INTERPRETER.implementation,
        core.pyvenv.version,
        core.pyvenv.executable,
        core.pyvenv.include_system_site_packages,
    )
    evidence = CreationEvidence(
        schema=1,
        contract_id=CONTRACT_ID,
        attempt_plan_sha256=plan.plan_sha256,
        fresh_plan_sha256=plan.fresh_plan_sha256,
        b1_production_sha256=B1_PARENT_PRODUCTION_SHA256,
        b1_test_sha256=B1_PARENT_TEST_SHA256,
        base_interpreter=BASE_INTERPRETER,
        attempt_id=plan.attempt_id,
        state=QualificationState.CREATED,
        flags=honest_flags_for_state(QualificationState.CREATED),
        target=artifact_after.target,
        interpreter=core.interpreter,
        cfg=core.cfg,
        site=artifact_after.site,
        target_snapshot=artifact_after.target_snapshot,
        site_snapshot=artifact_after.site_snapshot,
        snapshot_artifact_sha256=hashlib.sha256(raw_after).hexdigest(),
        pyvenv=pyvenv,
        pip_present=False,
        system_site_packages=False,
        package_install_executed=False,
        network_access_used=False,
        process_executed=False,
        adb_executed=False,
    )
    validate_creation_bundle_claims(evidence, artifact_after, plan)
    validate_creation_snapshot_artifact_raw(raw_after, artifact_after, plan)
    validate_creation_evidence(evidence, plan)
    receipt_raw = creation_receipt_bytes(evidence, plan)
    validate_creation_receipt(receipt_raw, evidence, plan)
    bundle = CreationEvidenceBundle(
        artifact_after,
        raw_after,
        evidence,
        receipt_raw,
    )
    validate_creation_evidence_bundle(bundle, plan)
    return bundle


def _path_is_absent(parent_fd: int, name: str) -> bool:
    try:
        os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    except FileNotFoundError:
        return True
    return False


def _reopen_exact_owned_directory(
    parent_fd: int,
    name: str,
    device: int,
    inode: int,
    owner_uid: int,
) -> int:
    fd = os.open(
        name,
        os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW,
        dir_fd=parent_fd,
    )
    value = os.fstat(fd)
    if (
        value.st_dev != device
        or value.st_ino != inode
        or value.st_uid != owner_uid
    ):
        os.close(fd)
        _refuse("creation reopen exact identity")
    return fd


def _cleanup_created_path(
    parent_fd: int,
    name: str,
    current_fd: int,
    device: int,
    inode: int,
    owner_uid: int,
) -> None:
    fd = current_fd
    if fd >= 0:
        try:
            value = os.fstat(fd)
            if value.st_dev != device or value.st_ino != inode:
                _refuse("creation cleanup open identity")
        except OSError as error:
            if error.errno != errno.EBADF:
                raise
            fd = -1
    if fd < 0:
        fd = _reopen_exact_owned_directory(
            parent_fd,
            name,
            device,
            inode,
            owner_uid,
        )
    remove_exact_owned_creation_target(
        parent_fd,
        name,
        fd,
        device,
        inode,
        owner_uid,
    )


def _execute_fresh_venv_creation(
    plan: AttemptPlan,
    parent_fd: int,
    authority_root_fd: int,
    base_bin_fd: int,
) -> FreshVenvCreationResult:
    validate_attempt_plan(plan)
    parent_before = os.fstat(parent_fd)
    if (
        not stat.S_ISDIR(parent_before.st_mode)
        or parent_before.st_uid != plan.owner_uid
        or stat.S_IMODE(parent_before.st_mode) != 0o700
    ):
        _refuse("creation parent")
    target_name = PurePosixPath(plan.target_root).name
    evidence_name = PurePosixPath(plan.evidence_root).name
    if (
        not _path_is_absent(parent_fd, target_name)
        or not _path_is_absent(parent_fd, evidence_name)
    ):
        _refuse("creation attempt requires absent")
    manifest = build_venv_authority_manifest()
    authority_before = capture_venv_authority_fd(manifest, authority_root_fd)
    base_before = verify_base_interpreter_fd(base_bin_fd)
    expected = build_expected_fresh_venv_tree(plan, authority_before)
    builder = build_sealed_venv_builder(authority_before)
    target_fd = -1
    site_fd = -1
    target_device = -1
    target_inode = -1
    persisted = None
    active_error = None
    result = None
    try:
        os.mkdir(target_name, plan.target_mode, dir_fd=parent_fd)
        os.fsync(parent_fd)
        reserved = os.stat(
            target_name,
            dir_fd=parent_fd,
            follow_symlinks=False,
        )
        if not stat.S_ISDIR(reserved.st_mode) or reserved.st_uid != plan.owner_uid:
            _refuse("creation target reservation")
        target_device = reserved.st_dev
        target_inode = reserved.st_ino
        target_fd = _reopen_exact_owned_directory(
            parent_fd,
            target_name,
            target_device,
            target_inode,
            plan.owner_uid,
        )
        os.fchmod(target_fd, plan.target_mode)
        os.fsync(target_fd)
        os.fsync(parent_fd)
        _run_with_creation_umask(lambda: builder.create(plan.target_root))
        os.fchmod(target_fd, plan.target_mode)
        _normalize_fresh_venv_files(target_fd, plan.owner_uid)
        _fsync_fresh_venv_tree(target_fd, plan.owner_uid, {"entries": 0})
        os.fsync(target_fd)
        os.fsync(parent_fd)
        authority_after = capture_venv_authority_fd(
            manifest,
            authority_root_fd,
        )
        base_after = verify_base_interpreter_fd(base_bin_fd)
        if authority_after != authority_before or base_after != base_before:
            _refuse("creation authority stability")
        site_fd = _open_fresh_site_fd(target_fd, plan.owner_uid)
        bundle = build_creation_evidence_bundle(plan, target_fd, site_fd)
        validate_fresh_venv_snapshot(
            bundle.artifact.target_snapshot,
            expected,
            plan,
            authority_before,
        )
        _close_scanner_owned(site_fd, "creation-child")
        site_fd = -1
        _close_scanner_owned(target_fd, "creation-target")
        target_fd = -1
        persisted = persist_creation_evidence(plan, parent_fd, bundle)
        parent_after = os.fstat(parent_fd)
        if _owned_directory_identity(parent_after) != (
            _owned_directory_identity(parent_before)
        ):
            _refuse("creation parent stability")
        result = FreshVenvCreationResult(
            plan.plan_sha256,
            authority_before.evidence.evidence_sha256,
            base_before.evidence_sha256,
            expected.tree_sha256,
            target_device,
            target_inode,
            bundle,
            persisted,
        )
    except BaseException as error:
        active_error = error
    if active_error is not None:
        cleanup_errors = []
        if site_fd >= 0:
            try:
                _close_scanner_owned(site_fd, "creation-child")
            except BaseException as error:
                cleanup_errors.append(error)
        if persisted is not None:
            try:
                _cleanup_created_path(
                    parent_fd,
                    evidence_name,
                    -1,
                    persisted.directory_device,
                    persisted.directory_inode,
                    plan.owner_uid,
                )
            except BaseException as error:
                cleanup_errors.append(error)
        if target_device >= 0:
            try:
                _cleanup_created_path(
                    parent_fd,
                    target_name,
                    target_fd,
                    target_device,
                    target_inode,
                    plan.owner_uid,
                )
                target_fd = -1
            except BaseException as error:
                cleanup_errors.append(error)
        if cleanup_errors:
            composite = I155ContractError(
                "i155 origin contract refused: creation rollback failed; "
                f"count={len(cleanup_errors)}"
            )
            raise composite from active_error
        if isinstance(active_error, (MemoryError, SystemExit, KeyboardInterrupt)):
            raise active_error
        target_absent = _path_is_absent(parent_fd, target_name)
        evidence_absent = _path_is_absent(parent_fd, evidence_name)
        identity = (
            f"{type(active_error).__module__}."
            f"{type(active_error).__qualname__}"
        ).encode("utf-8")
        failure = FailureEvidence(
            1,
            CONTRACT_ID,
            plan.plan_sha256,
            plan.fresh_plan_sha256,
            plan.attempt_id,
            "FAILED",
            True,
            True,
            target_device >= 0,
            target_device >= 0 and target_absent,
            target_absent,
            target_absent and evidence_absent,
            "creation_failed",
            hashlib.sha256(identity).hexdigest(),
            False,
            False,
            False,
            False,
        )
        validate_failure_acceptance(failure, plan)
        raise _CreationAttemptError(failure) from active_error
    if result is None:
        _refuse("creation result")
    return result


@_guard_public("fresh venv creation untrusted state")
def execute_b2_fresh_venv_creation() -> FreshVenvCreationResult:
    plan = build_attempt_plan()
    parent_fd = -1
    authority_fd = -1
    base_bin_fd = -1
    active_error = None
    result = None
    try:
        parent_fd = os.open(
            APPROVED_FRESH_VENV_ROOT,
            os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW,
        )
        authority_fd = os.open(
            VENV_AUTHORITY_ROOT,
            os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW,
        )
        base_bin_fd = os.open(
            BASE_INTERPRETER.resolved_path.rsplit("/", 1)[0],
            os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW,
        )
        result = _execute_fresh_venv_creation(
            plan,
            parent_fd,
            authority_fd,
            base_bin_fd,
        )
    except BaseException as error:
        active_error = error
        if isinstance(error, _CreationAttemptError) and parent_fd >= 0:
            try:
                persisted_failure = persist_failure_evidence(
                    plan,
                    parent_fd,
                    error.evidence,
                )
                error.add_note(
                    "failure receipt persisted "
                    f"inode={persisted_failure.directory_inode}"
                )
            except BaseException as persistence_error:
                composite = I155ContractError(
                    "i155 origin contract refused: failure receipt "
                    "persistence failed"
                )
                composite.__cause__ = error
                identity = (
                    f"{type(persistence_error).__module__}."
                    f"{type(persistence_error).__qualname__}"
                ).encode("utf-8")
                composite.add_note(
                    "persistence error class_sha256="
                    + hashlib.sha256(identity).hexdigest()
                )
                active_error = composite
    close_errors = []
    for fd, resource in (
        (base_bin_fd, "authority-parent"),
        (authority_fd, "authority-parent"),
        (parent_fd, "authority-parent"),
    ):
        if fd >= 0:
            try:
                _close_scanner_owned(fd, resource)
            except BaseException as error:
                close_errors.append(error)
    _resolve_authority_active_closes(active_error, close_errors)
    if result is None:
        _refuse("fresh venv creation result")
    return result


def _failure_projection(evidence: FailureEvidence) -> dict[str, object]:
    return {name: getattr(evidence, name) for name in FailureEvidence.__slots__}


@_guard_public("failure evidence untrusted shape")
def validate_failure_evidence(
    evidence: FailureEvidence,
    plan: AttemptPlan,
) -> bool:
    validate_attempt_plan(plan)
    if type(evidence) is not FailureEvidence:
        _refuse("failure evidence type")
    if (
        type(evidence.schema) is not int
        or evidence.schema != 1
        or evidence.contract_id != CONTRACT_ID
        or evidence.attempt_plan_sha256 != plan.plan_sha256
        or evidence.fresh_plan_sha256 != plan.fresh_plan_sha256
        or type(evidence.attempt_id) is not int
        or evidence.attempt_id != 1
        or type(evidence.state) is not str
        or evidence.state != "FAILED"
        or evidence.attempt_consumed is not True
        or evidence.no_retry is not True
        or any(
            type(value) is not bool
            for value in (
                evidence.target_created,
                evidence.target_removed,
                evidence.target_absent,
                evidence.cleanup_complete,
            )
        )
        or (not evidence.target_created and evidence.target_removed)
        or (evidence.target_removed and not evidence.target_created)
        or (evidence.cleanup_complete and not evidence.target_absent)
        or (
            evidence.target_created
            and evidence.target_absent
            and not evidence.target_removed
        )
        or type(evidence.reason_code) is not str
        or not _SAFE_ID.fullmatch(evidence.reason_code)
        or type(evidence.error_class_sha256) is not str
        or not _SHA256.fullmatch(evidence.error_class_sha256)
        or evidence.package_install_executed is not False
        or evidence.network_access_used is not False
        or evidence.process_executed is not False
        or evidence.adb_executed is not False
    ):
        _refuse("failure evidence")
    return True


@_guard_public("failure receipt untrusted shape")
def failure_receipt_bytes(
    evidence: FailureEvidence,
    plan: AttemptPlan,
) -> bytes:
    validate_failure_evidence(evidence, plan)
    return json.dumps(
        _failure_projection(evidence),
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii") + b"\n"


@_guard_public("failure receipt untrusted shape")
def validate_failure_receipt(
    raw: bytes,
    evidence: FailureEvidence,
    plan: AttemptPlan,
) -> bool:
    validate_failure_evidence(evidence, plan)
    if _load_canonical_json(raw) != _failure_projection(evidence):
        _refuse("failure receipt binding")
    return True


@_guard_public("failure acceptance untrusted shape")
def validate_failure_acceptance(
    evidence: FailureEvidence,
    plan: AttemptPlan,
) -> bool:
    validate_failure_evidence(evidence, plan)
    if evidence.cleanup_complete is not True or evidence.target_absent is not True:
        _refuse("failure cleanup incomplete")
    return True


@_guard_public("failure evidence persistence untrusted shape")
def persist_failure_evidence(
    plan: AttemptPlan,
    parent_fd: int,
    evidence: FailureEvidence,
) -> PersistedFailureEvidence:
    validate_attempt_plan(plan)
    validate_failure_acceptance(evidence, plan)
    if type(parent_fd) is not int or parent_fd < 0:
        _refuse("failure evidence parent descriptor")
    parent = os.fstat(parent_fd)
    if (
        not stat.S_ISDIR(parent.st_mode)
        or parent.st_uid != plan.owner_uid
        or stat.S_IMODE(parent.st_mode) != 0o700
    ):
        _refuse("failure evidence parent")
    name = PurePosixPath(plan.evidence_root).name
    if not _path_is_absent(parent_fd, name):
        _refuse("failure evidence requires absent")
    os.mkdir(name, plan.evidence_dir_mode, dir_fd=parent_fd)
    os.fsync(parent_fd)
    reserved = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    evidence_fd = -1
    receipt = None
    active_error = None
    try:
        evidence_fd = _reopen_exact_owned_directory(
            parent_fd,
            name,
            reserved.st_dev,
            reserved.st_ino,
            plan.owner_uid,
        )
        os.fchmod(evidence_fd, plan.evidence_dir_mode)
        raw = failure_receipt_bytes(evidence, plan)
        receipt = _write_creation_evidence_file(
            evidence_fd,
            PurePosixPath(plan.receipt_path).name,
            plan.receipt_path,
            raw,
            plan.receipt_mode,
            plan.owner_uid,
        )
        os.fsync(evidence_fd)
    except BaseException as error:
        active_error = error
    if active_error is not None:
        cleanup_error = None
        try:
            if evidence_fd < 0:
                evidence_fd = _reopen_exact_owned_directory(
                    parent_fd,
                    name,
                    reserved.st_dev,
                    reserved.st_ino,
                    plan.owner_uid,
                )
            remove_exact_owned_creation_target(
                parent_fd,
                name,
                evidence_fd,
                reserved.st_dev,
                reserved.st_ino,
                plan.owner_uid,
            )
            evidence_fd = -1
        except BaseException as error:
            cleanup_error = error
        if cleanup_error is not None:
            composite = I155ContractError(
                "i155 origin contract refused: failure evidence cleanup failed"
            )
            raise composite from active_error
        raise active_error
    directory = os.fstat(evidence_fd)
    _close_scanner_owned(evidence_fd, "creation-target")
    os.fsync(parent_fd)
    if receipt is None:
        _refuse("failure evidence receipt")
    return PersistedFailureEvidence(
        directory.st_dev,
        directory.st_ino,
        directory.st_uid,
        stat.S_IMODE(directory.st_mode),
        receipt,
    )
