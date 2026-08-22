"""Sealed persistence contract for the I166 off-board replay bundle."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import errno
import hashlib
import json
import os
from pathlib import Path
import stat
from typing import Callable, NoReturn

from test import qualcomm_e2e_m11_i166_offboard_replay_bundle as replay


CONTRACT_ID = "helion.qualcomm.e2e.m11.i167.offboard-persistence.v1"
SCHEMA = 1
HELION_ROOT = Path("/home/kevin/.helion")
REPO = Path("/home/kevin/helion-torch-e2e-m1")
OUTPUT_NAME = "i167-offboard-replay-bundle-1"
BUNDLE_NAME = "i166_offboard_replay_bundle.json"
RECEIPT_NAME = "i167_offboard_persistence_receipt.json"
CURRENT_PLAN_SHA256 = (
    "120523d6fd8473f8fc0b13a60746e9c1b58625dd8639f2d821f9f6bc74ae6b76"
)
CURRENT_BUNDLE_RAW_SHA256 = (
    "ac1acb1492501b341e22312659edb85fa9d9059512c1b09c6164a77092c5f17a"
)
CURRENT_RECEIPT_RAW_SHA256 = (
    "7ad2fca4c70a44aa5551cc910931f88b9b01ac123f42bc1201f8ee3e4eaeaf6a"
)
CURRENT_RECEIPT_SELF_SHA256 = (
    "83615aeeba75c476ad516cfa807c7efcfa1591c680e6c0b142de234f2a352adf"
)
SOURCE_FILES = (
    (
        "test/qualcomm_e2e_m11_i166_offboard_replay_bundle.py",
        "003b3a249579051f3d69c63a7c0f01fd2f5c0e36e9869041b37334b8c1b68efe",
        22137,
    ),
    (
        "test/test_qualcomm_hexagon_e2e_m11_i166_offboard_replay_bundle.py",
        "24ecfcac939068501e9497cdd2135277dc8e7ee842e13609a3de368e2238b27f",
        9860,
    ),
)


@dataclass(frozen=True, slots=True)
class PersistencePlan:
    schema: int
    contract_id: str
    approved_root: str
    output_name: str
    bundle_name: str
    receipt_name: str
    source_files: tuple[tuple[str, str, int], ...]
    bundle_sha256: str
    bundle_raw_sha256: str
    bundle_raw_size: int
    owner_uid: int
    directory_mode: int
    file_mode: int
    absence_first: bool
    no_overwrite: bool
    physical_subprocess_executed: bool
    board_contacted: bool
    acceptance_authorized: bool
    release_blocked: bool
    plan_sha256: str


@dataclass(frozen=True, slots=True)
class PersistenceReceipt:
    schema: int
    contract_id: str
    state: str
    plan_sha256: str
    bundle_sha256: str
    bundle_raw_sha256: str
    bundle_raw_size: int
    source_files: tuple[tuple[str, str, int], ...]
    source_evidence: tuple[replay.authority.RuntimeNode, ...]
    owner_uid: int
    directory_mode: int
    bundle_mode: int
    receipt_mode: int
    physical_subprocess_executed: bool
    board_contacted: bool
    acceptance_authorized: bool
    release_blocked: bool
    receipt_self_sha256: str


@dataclass(frozen=True, slots=True)
class _OwnedFile:
    name: str
    device: int
    inode: int


class I167PersistenceError(RuntimeError):
    """A fail-closed I167 persistence refusal."""

    def __init__(
        self,
        stage: str,
        rollback_complete: bool | None = None,
        committed: bool = False,
        unreleased_resources: int = 0,
    ):
        super().__init__(f"i167 persistence refused: {stage}")
        self.stage = stage
        self.rollback_complete = rollback_complete
        self.committed = committed
        self.unreleased_resources = unreleased_resources


def _fail(
    stage: str,
    rollback_complete: bool | None = None,
    committed: bool = False,
    unreleased_resources: int = 0,
) -> NoReturn:
    raise I167PersistenceError(
        stage,
        rollback_complete,
        committed,
        unreleased_resources,
    ) from None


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
    return (
        type(value) is str
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _plan_projection(value: PersistencePlan) -> dict[str, object]:
    result = asdict(value)
    result.pop("plan_sha256")
    return result


def _plan_sha256(value: PersistencePlan) -> str:
    return _sha256(
        b"helion.i167.offboard-persistence-plan.v1\0"
        + _canonical(_plan_projection(value))
    )


def canonical_plan_bytes(value: PersistencePlan) -> bytes:
    return _canonical(asdict(value)) + b"\n"


def _receipt_projection(value: PersistenceReceipt) -> dict[str, object]:
    result = asdict(value)
    result.pop("receipt_self_sha256")
    return result


def _receipt_self_sha256(value: PersistenceReceipt) -> str:
    return _sha256(
        b"helion.i167.offboard-persistence-receipt.v1\0"
        + _canonical(_receipt_projection(value))
    )


def canonical_receipt_bytes(value: PersistenceReceipt) -> bytes:
    return _canonical(asdict(value)) + b"\n"


def _strict_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    value: dict[str, object] = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("duplicate key")
        value[key] = item
    return value


def _valid_absolute_root(value: object) -> bool:
    if type(value) is not str or not value or "\x00" in value:
        return False
    if any(ord(character) < 32 for character in value):
        return False
    path = Path(value)
    return bool(path.is_absolute() and str(path) == value and path != Path("/"))


def _valid_leaf(value: object, expected: str) -> bool:
    return bool(
        type(value) is str
        and value == expected
        and value not in {"", ".", ".."}
        and "/" not in value
        and "\x00" not in value
    )


def validate_plan(
    value: object,
    bundle: replay.OffboardReplayBundle,
) -> bool:
    try:
        assert type(value) is PersistencePlan
        assert replay.validate_bundle(bundle)
        bundle_raw = replay.canonical_bundle_bytes(bundle)
        assert type(value.schema) is int and value.schema == SCHEMA
        assert value.contract_id == CONTRACT_ID
        assert _valid_absolute_root(value.approved_root)
        assert _valid_leaf(value.output_name, OUTPUT_NAME)
        assert _valid_leaf(value.bundle_name, BUNDLE_NAME)
        assert _valid_leaf(value.receipt_name, RECEIPT_NAME)
        assert value.bundle_name != value.receipt_name
        assert type(value.source_files) is tuple
        assert value.source_files == SOURCE_FILES
        for path, digest, size in value.source_files:
            assert type(path) is str and path.startswith("test/")
            assert _is_sha256(digest)
            assert type(size) is int and not isinstance(size, bool)
            assert 0 < size <= 1024 * 1024
        assert value.bundle_sha256 == bundle.bundle_sha256
        assert value.bundle_raw_sha256 == _sha256(bundle_raw)
        assert type(value.bundle_raw_size) is int
        assert not isinstance(value.bundle_raw_size, bool)
        assert value.bundle_raw_size == len(bundle_raw)
        assert type(value.owner_uid) is int and value.owner_uid == 1000
        assert not isinstance(value.owner_uid, bool)
        assert type(value.directory_mode) is int
        assert not isinstance(value.directory_mode, bool)
        assert value.directory_mode == 0o700
        assert type(value.file_mode) is int
        assert not isinstance(value.file_mode, bool)
        assert value.file_mode == 0o600
        assert value.absence_first is True
        assert value.no_overwrite is True
        assert value.physical_subprocess_executed is False
        assert value.board_contacted is False
        assert value.acceptance_authorized is False
        assert value.release_blocked is True
        assert _is_sha256(value.plan_sha256)
        assert value.plan_sha256 == _plan_sha256(value)
        return True
    except (AssertionError, TypeError, ValueError):
        return False


def validate_plan_raw(
    raw: object,
    value: PersistencePlan,
    bundle: replay.OffboardReplayBundle,
) -> bool:
    try:
        if (
            type(raw) is not bytes
            or not raw
            or len(raw) > 64 * 1024
            or not raw.endswith(b"\n")
            or raw.endswith(b"\n\n")
            or b"\r" in raw
            or b"\x00" in raw
            or raw.startswith(b"\xef\xbb\xbf")
        ):
            return False
        decoded = json.loads(
            raw[:-1].decode("utf-8"),
            object_pairs_hook=_strict_object,
            parse_constant=lambda _value: (_ for _ in ()).throw(
                ValueError("nonfinite")
            ),
        )
        expected = json.loads(_canonical(asdict(value)))
        return bool(
            type(decoded) is dict
            and decoded == expected
            and raw == canonical_plan_bytes(value)
            and validate_plan(value, bundle)
        )
    except (UnicodeError, ValueError, TypeError):
        return False


def validate_receipt(
    value: object,
    plan: PersistencePlan,
    bundle: replay.OffboardReplayBundle,
) -> bool:
    try:
        assert type(value) is PersistenceReceipt
        assert validate_plan(plan, bundle)
        bundle_raw = replay.canonical_bundle_bytes(bundle)
        assert type(value.schema) is int and value.schema == SCHEMA
        assert value.contract_id == CONTRACT_ID
        assert value.state == "PERSISTED_OFFBOARD_REPLAY"
        assert value.plan_sha256 == plan.plan_sha256
        assert value.bundle_sha256 == plan.bundle_sha256
        assert value.bundle_raw_sha256 == _sha256(bundle_raw)
        assert type(value.bundle_raw_size) is int
        assert not isinstance(value.bundle_raw_size, bool)
        assert value.bundle_raw_size == len(bundle_raw)
        assert value.source_files == SOURCE_FILES
        assert type(value.source_evidence) is tuple
        assert len(value.source_evidence) == len(SOURCE_FILES)
        for observed, (path, expected) in zip(
            value.source_evidence,
            _source_expectations(),
        ):
            assert replay.authority._validate_regular_node(
                observed,
                f"source:{path}",
                expected,
            )
        assert type(value.owner_uid) is int and value.owner_uid == 1000
        assert not isinstance(value.owner_uid, bool)
        assert type(value.directory_mode) is int
        assert not isinstance(value.directory_mode, bool)
        assert value.directory_mode == 0o700
        assert type(value.bundle_mode) is int
        assert not isinstance(value.bundle_mode, bool)
        assert value.bundle_mode == 0o600
        assert type(value.receipt_mode) is int
        assert not isinstance(value.receipt_mode, bool)
        assert value.receipt_mode == 0o600
        assert value.physical_subprocess_executed is False
        assert value.board_contacted is False
        assert value.acceptance_authorized is False
        assert value.release_blocked is True
        assert _is_sha256(value.receipt_self_sha256)
        assert value.receipt_self_sha256 == _receipt_self_sha256(value)
        return True
    except (AssertionError, TypeError, ValueError):
        return False


def validate_receipt_raw(
    raw: object,
    value: PersistenceReceipt,
    plan: PersistencePlan,
    bundle: replay.OffboardReplayBundle,
) -> bool:
    try:
        if (
            type(raw) is not bytes
            or not raw
            or len(raw) > 64 * 1024
            or not raw.endswith(b"\n")
            or raw.endswith(b"\n\n")
            or b"\r" in raw
            or b"\x00" in raw
            or raw.startswith(b"\xef\xbb\xbf")
        ):
            return False
        decoded = json.loads(
            raw[:-1].decode("utf-8"),
            object_pairs_hook=_strict_object,
            parse_constant=lambda _value: (_ for _ in ()).throw(
                ValueError("nonfinite")
            ),
        )
        expected = json.loads(_canonical(asdict(value)))
        return bool(
            type(decoded) is dict
            and decoded == expected
            and raw == canonical_receipt_bytes(value)
            and validate_receipt(value, plan, bundle)
        )
    except (UnicodeError, ValueError, TypeError):
        return False


def build_plan(
    bundle: replay.OffboardReplayBundle,
    approved_root: Path = HELION_ROOT,
) -> PersistencePlan:
    bundle_raw = replay.canonical_bundle_bytes(bundle)
    value = PersistencePlan(
        SCHEMA,
        CONTRACT_ID,
        str(approved_root),
        OUTPUT_NAME,
        BUNDLE_NAME,
        RECEIPT_NAME,
        SOURCE_FILES,
        bundle.bundle_sha256,
        _sha256(bundle_raw),
        len(bundle_raw),
        1000,
        0o700,
        0o600,
        True,
        True,
        False,
        False,
        False,
        True,
        "",
    )
    sealed = replace(value, plan_sha256=_plan_sha256(value))
    if not validate_plan(sealed, bundle):
        raise ValueError("invalid I167 persistence plan")
    return sealed


def build_receipt(
    plan: PersistencePlan,
    bundle: replay.OffboardReplayBundle,
    source_evidence: tuple[replay.authority.RuntimeNode, ...],
) -> PersistenceReceipt:
    bundle_raw = replay.canonical_bundle_bytes(bundle)
    value = PersistenceReceipt(
        SCHEMA,
        CONTRACT_ID,
        "PERSISTED_OFFBOARD_REPLAY",
        plan.plan_sha256,
        plan.bundle_sha256,
        _sha256(bundle_raw),
        len(bundle_raw),
        SOURCE_FILES,
        source_evidence,
        plan.owner_uid,
        plan.directory_mode,
        plan.file_mode,
        plan.file_mode,
        False,
        False,
        False,
        True,
        "",
    )
    sealed = replace(
        value,
        receipt_self_sha256=_receipt_self_sha256(value),
    )
    if not validate_receipt(sealed, plan, bundle):
        _fail("receipt construction")
    return sealed


def _source_expectations() -> tuple[
    tuple[str, replay.authority.RegularExpectation],
    ...,
]:
    return tuple(
        (
            path,
            replay.authority.RegularExpectation(
                Path(path).name,
                digest,
                size,
                0o664,
                1000,
                1000,
                1,
            ),
        )
        for path, digest, size in SOURCE_FILES
    )


def _verify_source_files() -> tuple[replay.authority.RuntimeNode, ...]:
    descriptors: list[int] = []
    bound: list[replay.authority._BoundNode] = []
    result: tuple[replay.authority.RuntimeNode, ...] | None = None
    active: BaseException | None = None
    try:
        nodes = []
        for path, expected in _source_expectations():
            parent, name = replay.authority._open_parent_chain(
                REPO / path,
                descriptors,
                bound,
            )
            nodes.append(
                replay.authority._read_regular(
                    f"source:{path}",
                    parent,
                    name,
                    expected,
                    descriptors,
                    bound,
                )
            )
        replay.authority._verify_bound_nodes(bound)
        result = tuple(nodes)
    except BaseException as error:
        active = error
    closed = replay.authority._close_all(descriptors)
    if isinstance(
        active,
        (MemoryError, SystemExit, KeyboardInterrupt, GeneratorExit),
    ):
        raise active
    if active is not None or not closed or result is None:
        _fail("source verification")
    return result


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


def _descriptor_closed(descriptor: int) -> bool:
    try:
        os.fstat(descriptor)
    except OSError as error:
        return error.errno == errno.EBADF
    return False


def _close_descriptor(descriptor: int) -> bool:
    for _attempt in range(2):
        try:
            os.close(descriptor)
        except OSError as error:
            if error.errno == errno.EBADF or _descriptor_closed(descriptor):
                return True
            continue
        return _descriptor_closed(descriptor)
    return _descriptor_closed(descriptor)


def _write_all(descriptor: int, raw: bytes) -> None:
    view = memoryview(raw)
    offset = 0
    while offset < len(view):
        try:
            written = os.write(descriptor, view[offset:])
        except InterruptedError:
            continue
        if written <= 0:
            _fail("write")
        offset += written


FaultHook = Callable[[str], None]


def _no_fault(_stage: str) -> None:
    return None


def _create_file(
    directory_fd: int,
    name: str,
    raw: bytes,
    mode: int,
    owned_files: list[_OwnedFile],
    hook: FaultHook,
    label: str,
) -> None:
    descriptor = os.open(
        name,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
        mode,
        dir_fd=directory_fd,
    )
    try:
        opened = os.fstat(descriptor)
    except BaseException:
        _close_descriptor(descriptor)
        raise
    owned_files.append(_OwnedFile(name, opened.st_dev, opened.st_ino))
    active: BaseException | None = None
    try:
        hook(f"{label}:after_open")
        os.fchmod(descriptor, mode)
        hook(f"{label}:after_chmod")
        _write_all(descriptor, raw)
        hook(f"{label}:after_write")
        os.fsync(descriptor)
        hook(f"{label}:after_file_fsync")
    except BaseException as error:
        active = error
    closed = _close_descriptor(descriptor)
    if isinstance(
        active,
        (MemoryError, SystemExit, KeyboardInterrupt, GeneratorExit),
    ):
        raise active
    if active is not None:
        raise active
    if not closed:
        _fail("file close", unreleased_resources=1)
    hook(f"{label}:after_close")
    os.fsync(directory_fd)
    hook(f"{label}:after_directory_fsync")


def _read_file(
    directory_fd: int,
    name: str,
    expected_mode: int,
    maximum_size: int,
) -> bytes:
    before_name = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
    if (
        not stat.S_ISREG(before_name.st_mode)
        or before_name.st_uid != 1000
        or stat.S_IMODE(before_name.st_mode) != expected_mode
        or before_name.st_nlink != 1
        or before_name.st_size > maximum_size
    ):
        _fail("file metadata")
    descriptor = os.open(
        name,
        os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC,
        dir_fd=directory_fd,
    )
    active: BaseException | None = None
    result: bytes | None = None
    try:
        before_fd = os.fstat(descriptor)
        if _state(before_fd) != _state(before_name):
            _fail("file identity")
        chunks: list[bytes] = []
        remaining = before_fd.st_size
        while remaining:
            try:
                chunk = os.read(descriptor, min(1024 * 1024, remaining))
            except InterruptedError:
                continue
            if not chunk:
                _fail("short read")
            chunks.append(chunk)
            remaining -= len(chunk)
        if os.read(descriptor, 1) != b"":
            _fail("oversized file")
        after_fd = os.fstat(descriptor)
        after_name = os.stat(
            name,
            dir_fd=directory_fd,
            follow_symlinks=False,
        )
        if _state(before_fd) != _state(after_fd):
            _fail("file drift")
        if _state(after_fd) != _state(after_name):
            _fail("file replacement")
        result = b"".join(chunks)
    except BaseException as error:
        active = error
    closed = _close_descriptor(descriptor)
    if isinstance(
        active,
        (MemoryError, SystemExit, KeyboardInterrupt, GeneratorExit),
    ):
        raise active
    if active is not None:
        raise active
    if not closed or result is None:
        _fail(
            "read close",
            unreleased_resources=0 if closed else 1,
        )
    return result


def _open_root(plan: PersistencePlan) -> tuple[int, os.stat_result]:
    descriptor = os.open(
        plan.approved_root,
        os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
    )
    try:
        root_state = os.fstat(descriptor)
    except BaseException:
        _close_descriptor(descriptor)
        raise
    if (
        not stat.S_ISDIR(root_state.st_mode)
        or root_state.st_uid != plan.owner_uid
        or stat.S_IMODE(root_state.st_mode) & 0o022
    ):
        _close_descriptor(descriptor)
        _fail("approved root")
    return descriptor, root_state


def _open_output(
    root_fd: int,
    plan: PersistencePlan,
) -> tuple[int, os.stat_result]:
    name_state = os.stat(
        plan.output_name,
        dir_fd=root_fd,
        follow_symlinks=False,
    )
    if (
        not stat.S_ISDIR(name_state.st_mode)
        or name_state.st_uid != plan.owner_uid
        or stat.S_IMODE(name_state.st_mode) != plan.directory_mode
    ):
        _fail("output directory")
    descriptor = os.open(
        plan.output_name,
        os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
        dir_fd=root_fd,
    )
    try:
        descriptor_state = os.fstat(descriptor)
    except BaseException:
        _close_descriptor(descriptor)
        raise
    if _state(descriptor_state) != _state(name_state):
        _close_descriptor(descriptor)
        _fail("output identity")
    return descriptor, descriptor_state


def _bounded_inventory(directory_fd: int) -> tuple[str, ...]:
    names: list[str] = []
    with os.scandir(directory_fd) as entries:
        for entry in entries:
            names.append(entry.name)
            if len(names) > 2:
                _fail("output inventory")
    return tuple(sorted(names))


def _rollback_created_output(
    root_fd: int,
    output_fd: int,
    plan: PersistencePlan,
    output_identity: tuple[int, int] | None,
    owned_files: list[_OwnedFile],
) -> bool:
    complete = True
    cleanup_fd = output_fd
    close_cleanup = False
    if cleanup_fd < 0:
        try:
            named = os.stat(
                plan.output_name,
                dir_fd=root_fd,
                follow_symlinks=False,
            )
            if (
                output_identity is None
                or not stat.S_ISDIR(named.st_mode)
                or named.st_uid != plan.owner_uid
                or (named.st_dev, named.st_ino) != output_identity
            ):
                return False
            cleanup_fd = os.open(
                plan.output_name,
                os.O_RDONLY
                | os.O_DIRECTORY
                | os.O_NOFOLLOW
                | os.O_CLOEXEC,
                dir_fd=root_fd,
            )
            close_cleanup = True
            opened = os.fstat(cleanup_fd)
            if (opened.st_dev, opened.st_ino) != output_identity:
                _close_descriptor(cleanup_fd)
                return False
        except FileNotFoundError:
            return output_identity is None and not owned_files
        except OSError:
            if cleanup_fd >= 0 and close_cleanup:
                _close_descriptor(cleanup_fd)
            return False
    for owned in reversed(owned_files):
        try:
            observed = os.stat(
                owned.name,
                dir_fd=cleanup_fd,
                follow_symlinks=False,
            )
        except FileNotFoundError:
            continue
        except OSError:
            complete = False
            continue
        if (
            not stat.S_ISREG(observed.st_mode)
            or observed.st_uid != plan.owner_uid
            or (observed.st_dev, observed.st_ino)
            != (owned.device, owned.inode)
        ):
            complete = False
            continue
        try:
            os.unlink(owned.name, dir_fd=cleanup_fd)
            os.fsync(cleanup_fd)
        except OSError:
            complete = False
    try:
        remaining = tuple(os.listdir(cleanup_fd))
    except OSError:
        if close_cleanup:
            _close_descriptor(cleanup_fd)
        return False
    if remaining:
        if close_cleanup:
            _close_descriptor(cleanup_fd)
        return False
    try:
        observed_output = os.stat(
            plan.output_name,
            dir_fd=root_fd,
            follow_symlinks=False,
        )
    except OSError:
        if close_cleanup:
            _close_descriptor(cleanup_fd)
        return False
    if (
        output_identity is None
        or not stat.S_ISDIR(observed_output.st_mode)
        or observed_output.st_uid != plan.owner_uid
        or (observed_output.st_dev, observed_output.st_ino)
        != output_identity
    ):
        if close_cleanup:
            _close_descriptor(cleanup_fd)
        return False
    try:
        os.rmdir(plan.output_name, dir_fd=root_fd)
        os.fsync(root_fd)
    except OSError:
        if close_cleanup:
            _close_descriptor(cleanup_fd)
        return False
    if close_cleanup and not _close_descriptor(cleanup_fd):
        return False
    return complete


def readback(
    plan: PersistencePlan,
    bundle: replay.OffboardReplayBundle,
) -> PersistenceReceipt:
    if not validate_plan(plan, bundle):
        _fail("plan")
    source_evidence = _verify_source_files()
    root_fd = -1
    output_fd = -1
    receipt: PersistenceReceipt | None = None
    active: BaseException | None = None
    try:
        root_fd, root_before = _open_root(plan)
        output_fd, output_before = _open_output(root_fd, plan)
        names = _bounded_inventory(output_fd)
        if names != tuple(sorted((plan.bundle_name, plan.receipt_name))):
            _fail("output inventory")
        bundle_raw = _read_file(
            output_fd,
            plan.bundle_name,
            plan.file_mode,
            32 * 1024 * 1024,
        )
        if bundle_raw != replay.canonical_bundle_bytes(bundle):
            _fail("bundle readback")
        receipt_raw = _read_file(
            output_fd,
            plan.receipt_name,
            plan.file_mode,
            64 * 1024,
        )
        receipt = build_receipt(plan, bundle, source_evidence)
        if not validate_receipt_raw(receipt_raw, receipt, plan, bundle):
            _fail("receipt readback")
        output_after = os.fstat(output_fd)
        output_name_after = os.stat(
            plan.output_name,
            dir_fd=root_fd,
            follow_symlinks=False,
        )
        root_after = os.fstat(root_fd)
        if _state(output_after) != _state(output_name_after):
            _fail("output replacement")
        if _state(output_before) != _state(output_after):
            _fail("output drift")
        if _state(root_before)[:6] != _state(root_after)[:6]:
            _fail("root drift")
    except BaseException as error:
        active = error
    output_closed = output_fd < 0 or _close_descriptor(output_fd)
    root_closed = root_fd < 0 or _close_descriptor(root_fd)
    unreleased = int(not output_closed) + int(not root_closed)
    if isinstance(
        active,
        (MemoryError, SystemExit, KeyboardInterrupt, GeneratorExit),
    ):
        raise active
    if active is not None:
        stage = active.stage if isinstance(active, I167PersistenceError) else (
            "readback"
        )
        prior_unreleased = (
            active.unreleased_resources
            if isinstance(active, I167PersistenceError)
            else 0
        )
        _fail(
            stage,
            unreleased_resources=prior_unreleased + unreleased,
        )
    if unreleased or receipt is None:
        _fail("readback close", unreleased_resources=unreleased)
    return receipt


def persist_bundle(
    plan: PersistencePlan,
    bundle: replay.OffboardReplayBundle,
    hook: FaultHook = _no_fault,
) -> PersistenceReceipt:
    if not validate_plan(plan, bundle):
        _fail("plan")
    source_before = _verify_source_files()
    root_fd, _root_before = _open_root(plan)
    output_fd = -1
    created = False
    output_identity: tuple[int, int] | None = None
    owned_files: list[_OwnedFile] = []
    try:
        try:
            os.stat(
                plan.output_name,
                dir_fd=root_fd,
                follow_symlinks=False,
            )
        except FileNotFoundError:
            pass
        else:
            _fail("output exists")
        created = True
        os.mkdir(plan.output_name, plan.directory_mode, dir_fd=root_fd)
        created_state = os.stat(
            plan.output_name,
            dir_fd=root_fd,
            follow_symlinks=False,
        )
        if (
            not stat.S_ISDIR(created_state.st_mode)
            or created_state.st_uid != plan.owner_uid
        ):
            _fail("created output")
        output_identity = (created_state.st_dev, created_state.st_ino)
        hook("directory:after_mkdir")
        output_fd, output_state = _open_output(root_fd, plan)
        if (output_state.st_dev, output_state.st_ino) != output_identity:
            _fail("created output identity")
        os.fchmod(output_fd, plan.directory_mode)
        hook("directory:after_chmod")
        os.fsync(output_fd)
        hook("directory:after_self_fsync")
        os.fsync(root_fd)
        hook("directory:after_root_fsync")
        bundle_raw = replay.canonical_bundle_bytes(bundle)
        receipt = build_receipt(plan, bundle, source_before)
        receipt_raw = canonical_receipt_bytes(receipt)
        _create_file(
            output_fd,
            plan.bundle_name,
            bundle_raw,
            plan.file_mode,
            owned_files,
            hook,
            "bundle",
        )
        _create_file(
            output_fd,
            plan.receipt_name,
            receipt_raw,
            plan.file_mode,
            owned_files,
            hook,
            "receipt",
        )
        hook("transaction:before_readback")
        observed = readback(plan, bundle)
        if observed != receipt:
            _fail("receipt mismatch")
        source_after = _verify_source_files()
        if source_after != source_before:
            _fail("source drift")
        hook("transaction:after_readback")
        if not _close_descriptor(output_fd):
            _fail("committed output close")
        output_fd = -1
        if not _close_descriptor(root_fd):
            _fail("committed root close")
        root_fd = -1
        return receipt
    except BaseException as error:
        rollback_complete = not created
        if created and root_fd >= 0:
            rollback_complete = _rollback_created_output(
                root_fd,
                output_fd,
                plan,
                output_identity,
                owned_files,
            )
        if output_fd >= 0:
            _close_descriptor(output_fd)
        if root_fd >= 0:
            _close_descriptor(root_fd)
        if isinstance(
            error,
            (MemoryError, SystemExit, KeyboardInterrupt, GeneratorExit),
        ):
            raise
        if isinstance(error, I167PersistenceError) and not created:
            raise
        if isinstance(error, I167PersistenceError) and error.committed:
            raise
        stage = error.stage if isinstance(error, I167PersistenceError) else (
            "transaction"
        )
        unreleased = (
            error.unreleased_resources
            if isinstance(error, I167PersistenceError)
            else 0
        )
        _fail(
            stage,
            rollback_complete,
            unreleased_resources=unreleased,
        )
