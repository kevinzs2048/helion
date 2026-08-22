"""Fail-closed stdlib wheel installer for the frozen I152 wheelhouse."""

from __future__ import annotations

import base64
import configparser
import csv
from dataclasses import dataclass, field, replace
from email.parser import BytesParser
import errno
import hashlib
import importlib.util
import io
import json
import os
import platform
from pathlib import Path, PurePosixPath
import re
import secrets
import stat
import struct
import sys
import time
from typing import Callable, Final, Literal, NoReturn
import zipfile

from packaging.tags import parse_tag, sys_tags, Tag
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import InvalidVersion, Version

from test import qualcomm_e2e_m11_i152_exact_wheelhouse_parent as i152
from test import qualcomm_e2e_m11_i153_revision_transition_contract as i153


CONTRACT_ID: Final = "helion.qualcomm.e2e.m11.i154.stdlib-wheel-installer.v1"
ALLOWED_DATA_SCHEMES: Final = frozenset(
    {"purelib", "platlib", "scripts", "data", "headers"}
)
DEFAULT_MAX_ENTRIES: Final = 100_000
DEFAULT_MAX_MEMBER_SIZE: Final = 2 * 1024**3
DEFAULT_MAX_TOTAL_SIZE: Final = 8 * 1024**3
DEFAULT_MAX_COMPRESSION_RATIO: Final = 1_000
MAX_METADATA_BYTES: Final = 16 * 1024**2
MAX_STAGE_RECOVERY_ENTRIES: Final = 4096
MAX_STAGE_CLEANUP_ENTRIES: Final = 100_000
MAX_STAGE_CLEANUP_DEPTH: Final = 64
MAX_STAGE_CLEANUP_BYTES: Final = 16 * 1024**3
MAX_STAGE_CLEANUP_ERRORS: Final = 32
MAX_STAGE_QUARANTINE_IDENTITIES: Final = 64
MAX_RESOURCE_CLOSE_ERRORS: Final = 32
MAX_INSTALLED_ROOT_ENTRIES: Final = 100_000
MAX_MANAGED_PROJECTION_PATH_BYTES: Final = 16 * 1024**2
INSTALLER_BYTES: Final = b"helion-i154-stdlib-wheel-installer\n"
DIRECT_URL_POLICY: Final = "forbid"
# I152 did not freeze the original HTTP basename for cache-body artifacts.  This
# explicit I154 map is their canonical logical wheel identity; it does not claim
# to reproduce an unfrozen original download basename.
I152_CACHE_LOGICAL_FILENAMES: Final = {
    "h11": "h11-0.16.0-py3-none-any.whl",
    "httpcore": "httpcore-1.0.9-py3-none-any.whl",
    "httpx": "httpx-0.28.1-py3-none-any.whl",
    "jinja2": "jinja2-3.1.6-py3-none-any.whl",
    "markdown-it-py": "markdown_it_py-4.2.0-py3-none-any.whl",
    "markupsafe": (
        "markupsafe-3.0.3-cp311-cp311-manylinux2014_x86_64."
        "manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl"
    ),
    "mdurl": "mdurl-0.1.2-py3-none-any.whl",
    "mpmath": "mpmath-1.3.0-py3-none-any.whl",
    "networkx": "networkx-3.6.1-py3-none-any.whl",
    "psutil": (
        "psutil-7.2.2-cp36-abi3-manylinux2010_x86_64."
        "manylinux_2_12_x86_64.manylinux_2_28_x86_64.whl"
    ),
    "pygments": "pygments-2.20.0-py3-none-any.whl",
    "pyyaml": (
        "pyyaml-6.0.3-cp311-cp311-manylinux2014_x86_64."
        "manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl"
    ),
    "rich": "rich-15.0.0-py3-none-any.whl",
    "scipy": (
        "scipy-1.17.1-cp311-cp311-manylinux_2_27_x86_64."
        "manylinux_2_28_x86_64.whl"
    ),
    "shellingham": "shellingham-1.5.4-py2.py3-none-any.whl",
    "sympy": "sympy-1.14.0-py3-none-any.whl",
    "typing-extensions": "typing_extensions-4.15.0-py3-none-any.whl",
}
ENTRY_POINT_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\Z")
ENTRY_POINT_TARGET = re.compile(
    r"(?P<module>[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*):"
    r"(?P<attrs>[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)\Z"
)
I152_NUMPY_WHEEL_SHA256: Final = (
    "df3775294accfdd75f32c74ae39fcba920c9a378a2fc18a12b6820aa8c1fb502"
)
I152_NUMPY_PYC_PATH: Final = (
    "numpy/distutils/__pycache__/conv_template.cpython-311.pyc"
)
I152_NUMPY_PYC_SHA256: Final = (
    "f5449f23d9ecbc7739c437677a1408f45a002c2d525766bd68492fe8c27df1a8"
)
I152_NUMPY_SOURCE_PATH: Final = "numpy/distutils/conv_template.py"
I152_NUMPY_SOURCE_SHA256: Final = (
    "17ee2f9247c08c26fe7cdefd598ad75f704c1cca2240ef96daed3dab5d8e3ee2"
)
I152_NUMPY_MAGIC: Final = bytes.fromhex("a70d0d0a")


class I154WheelInstallError(RuntimeError):
    pass


def _fail(reason: str) -> NoReturn:
    raise I154WheelInstallError(f"i154 wheel install refused: {reason}") from None


@dataclass(frozen=True, slots=True)
class ExpectedWheel:
    physical_path: Path
    logical_filename: str
    size: int
    sha256: str


@dataclass(frozen=True, slots=True)
class ArchiveLimits:
    max_entries: int = DEFAULT_MAX_ENTRIES
    max_member_size: int = DEFAULT_MAX_MEMBER_SIZE
    max_total_size: int = DEFAULT_MAX_TOTAL_SIZE
    max_compression_ratio: int = DEFAULT_MAX_COMPRESSION_RATIO


@dataclass(frozen=True, slots=True)
class FrozenPycAllowance:
    project: str
    version: str
    wheel_sha256: str
    pyc_path: str
    pyc_sha256: str
    pyc_size: int
    source_path: str
    source_sha256: str
    source_size: int
    magic: bytes


@dataclass(frozen=True, slots=True)
class TargetScheme:
    environment: Path
    interpreter: Path
    purelib: Path
    platlib: Path
    scripts: Path
    data: Path
    headers: Path


@dataclass(frozen=True, slots=True)
class PlannedFile:
    project: str
    archive_path: str
    destination: Path
    sha256: str
    size: int
    executable: bool
    rewrite_python_shebang: bool
    installed_sha256: str
    installed_size: int


@dataclass(frozen=True, slots=True)
class ConsoleScript:
    project: str
    name: str
    module: str
    attrs: tuple[str, ...]
    destination: Path
    payload: bytes


@dataclass(frozen=True, slots=True)
class GeneratedFilePlan:
    project: str
    kind: str
    destination: Path
    payload: bytes
    mode: int


@dataclass(frozen=True, slots=True)
class WheelPlan:
    expected: ExpectedWheel
    project: str
    version: str
    root_scheme: str
    dist_info: str
    record_path: str
    record_destination: Path
    files: tuple[PlannedFile, ...]
    console_scripts: tuple[ConsoleScript, ...]
    entry_point_groups: tuple[str, ...]
    preexisting_pyc_count: int
    generated_pyc_count: int


@dataclass(frozen=True, slots=True)
class InstallPlan:
    contract_id: str
    target: TargetScheme
    wheels: tuple[WheelPlan, ...]
    console_scripts: tuple[ConsoleScript, ...]
    generated_files: tuple[GeneratedFilePlan, ...]
    destination_count: int
    direct_url_policy: str
    preexisting_pyc_count: int
    generated_pyc_count: int
    target_tags: frozenset[Tag]
    limits: ArchiveLimits
    pyc_allowances: tuple[FrozenPycAllowance, ...]
    plan_sha256: str


@dataclass(frozen=True, slots=True)
class InstallResult:
    contract_id: str
    plan_sha256: str
    environment_device: int
    environment_inode: int
    environment_uid: int
    wheel_count: int
    console_count: int
    record_count: int
    installed_file_count: int
    installed_bytes: int
    relative_inventory_sha256: str
    installed_record_map_sha256: str
    managed_projection_sha256: str
    managed_tree_sha256: str
    managed_entry_count: int
    managed_file_bytes: int
    preexisting_pyc_count: int
    generated_pyc_count: int
    direct_url_created: bool
    rollback_performed: bool
    static_verified: bool
    durability_complete: bool


@dataclass(frozen=True, slots=True)
class _ExpectedInstalledFile:
    project: str
    kind: str
    relative: tuple[str, ...]
    sha256: str
    size: int
    mode: int
    payload: bytes | None


@dataclass(frozen=True, slots=True)
class ManagedLeafProjection:
    path: tuple[str, ...]
    sha256: str
    size: int
    mode: int
    kind: str


@dataclass(frozen=True, slots=True)
class ManagedRootProjection:
    environment_relative: tuple[str, ...]
    schemes: tuple[str, ...]
    directories: tuple[tuple[str, ...], ...]
    leaves: tuple[ManagedLeafProjection, ...]


@dataclass(frozen=True, slots=True)
class ManagedTreeProjection:
    roots: tuple[ManagedRootProjection, ...]
    canonical_path_bytes: int
    projection_sha256: str


@dataclass(frozen=True, slots=True)
class ManagedDirectoryEvidence:
    path: tuple[str, ...]
    state: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class ManagedLeafEvidence:
    path: tuple[str, ...]
    state: tuple[int, ...]
    sha256: str


@dataclass(frozen=True, slots=True)
class ManagedRootEvidence:
    aliases: tuple[tuple[str, ...], ...]
    schemes: tuple[str, ...]
    present: bool
    root_state: tuple[int, ...] | None
    directories: tuple[ManagedDirectoryEvidence, ...]
    leaves: tuple[ManagedLeafEvidence, ...]


@dataclass(frozen=True, slots=True)
class ManagedSiteScanEvidence:
    roots: tuple[ManagedRootEvidence, ...]
    projection_sha256: str
    entry_count: int
    file_bytes: int
    canonical_path_bytes: int
    evidence_sha256: str


@dataclass(frozen=True, slots=True)
class _StagedFile:
    project: str
    stage_relative: tuple[str, ...]
    destination_relative: tuple[str, ...]
    sha256: str
    size: int
    mode: int
    device: int
    inode: int


@dataclass(frozen=True, slots=True)
class _CreatedDirectory:
    relative: tuple[str, ...]
    device: int
    inode: int
    uid: int
    mode: int


@dataclass(frozen=True, slots=True)
class _PublishedFile:
    relative: tuple[str, ...]
    device: int
    inode: int
    ctime_ns: int
    mtime_ns: int


@dataclass(frozen=True, slots=True)
class _PendingPublication:
    relative: tuple[str, ...]
    source_device: int
    source_inode: int
    parent_device: int
    parent_inode: int


EffectHook = Callable[[str, Path], None]
RollbackOutcome = Literal[
    "absent",
    "exact_removed",
    "replacement_preserved",
]


@dataclass(slots=True)
class _StageReservation:
    name: str
    path: Path
    created: bool = False
    cleanup_probe: bool = False
    device: int = -1
    inode: int = -1
    stage_fd: int = -1
    quarantined: list[tuple[int, int]] = field(default_factory=list)
    quarantine_saturated: bool = False
    unreleased_child_fds: list[int] = field(default_factory=list)


@dataclass(slots=True)
class _CleanupDurabilityErrors:
    count: int = 0
    details: list[str] = field(default_factory=list)


I152_NUMPY_PYC_ALLOWANCE: Final = FrozenPycAllowance(
    "numpy",
    "2.4.4",
    I152_NUMPY_WHEEL_SHA256,
    I152_NUMPY_PYC_PATH,
    I152_NUMPY_PYC_SHA256,
    14_213,
    I152_NUMPY_SOURCE_PATH,
    I152_NUMPY_SOURCE_SHA256,
    9_536,
    I152_NUMPY_MAGIC,
)


def _sha256_source(source: io.BufferedReader) -> tuple[int, str]:
    size = 0
    digest = hashlib.sha256()
    while chunk := source.read(1024 * 1024):
        size += len(chunk)
        digest.update(chunk)
    source.seek(0)
    return size, digest.hexdigest()


def _safe_member(name: str) -> PurePosixPath:
    if (
        type(name) is not str
        or not name
        or "\x00" in name
        or "\\" in name
        or ":" in name
        or name.startswith("/")
        or name.endswith("/")
    ):
        _fail("wheel member path")
    path = PurePosixPath(name)
    if path.as_posix() != name or any(part in {"", ".", ".."} for part in path.parts):
        _fail("wheel member path")
    return path


def _safe_entry(info: zipfile.ZipInfo) -> PurePosixPath:
    name = info.filename[:-1] if info.is_dir() else info.filename
    if info.is_dir() and (not info.filename.endswith("/") or not name):
        _fail("wheel directory path")
    return _safe_member(name)


def _metadata_value(raw: bytes, field: str) -> str:
    try:
        values = BytesParser().parsebytes(raw).get_all(field, [])
    except BaseException:
        _fail("wheel metadata")
    if len(values) != 1 or type(values[0]) is not str or not values[0]:
        _fail("wheel metadata")
    return values[0]


def _record_digest(value: str) -> str:
    algorithm, separator, encoded = value.partition("=")
    if algorithm != "sha256" or separator != "=" or not encoded:
        _fail("RECORD digest algorithm")
    try:
        raw = base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4))
    except (ValueError, base64.binascii.Error):
        _fail("RECORD digest encoding")
    if len(raw) != hashlib.sha256().digest_size:
        _fail("RECORD digest encoding")
    return raw.hex()


def _hash_archive_member(
    archive: zipfile.ZipFile,
    info: zipfile.ZipInfo,
) -> tuple[int, str]:
    size = 0
    digest = hashlib.sha256()
    try:
        with archive.open(info) as source:
            while chunk := source.read(1024 * 1024):
                size += len(chunk)
                digest.update(chunk)
    except (OSError, RuntimeError, zipfile.BadZipFile):
        _fail("wheel member bytes")
    if size != info.file_size:
        _fail("wheel member declared size")
    return size, digest.hexdigest()


def _bounded_archive_member(
    archive: zipfile.ZipFile,
    name: str,
    limit: int = MAX_METADATA_BYTES,
) -> bytes:
    try:
        info = archive.getinfo(name)
    except KeyError:
        _fail("wheel member lookup")
    if info.file_size < 0 or info.file_size > limit:
        _fail("bounded wheel member size")
    result = bytearray()
    try:
        with archive.open(info) as source:
            while chunk := source.read(min(1024 * 1024, limit + 1 - len(result))):
                result.extend(chunk)
                if len(result) > limit:
                    _fail("bounded wheel member size")
    except (OSError, RuntimeError, zipfile.BadZipFile):
        _fail("bounded wheel member bytes")
    if len(result) != info.file_size:
        _fail("wheel member declared size")
    return bytes(result)


def _validate_preexisting_pyc(
    archive: zipfile.ZipFile,
    expected: ExpectedWheel,
    project: str,
    version: str,
    record: dict[str, tuple[str, str]],
    infos: dict[str, zipfile.ZipInfo],
    pyc_members: tuple[str, ...],
    allowance: FrozenPycAllowance | None,
) -> None:
    if not pyc_members and allowance is None:
        return
    if (
        type(allowance) is not FrozenPycAllowance
        or pyc_members != (allowance.pyc_path,)
        or project != allowance.project
        or version != allowance.version
        or expected.sha256 != allowance.wheel_sha256
        or allowance.pyc_path not in infos
        or allowance.source_path not in infos
        or allowance.pyc_path not in record
        or allowance.source_path not in record
        or not allowance.pyc_path.endswith(".cpython-311.pyc")
        or infos[allowance.pyc_path].external_attr >> 16 & stat.S_IXUSR
    ):
        _fail("frozen bytecode allowance")
    try:
        pyc = _bounded_archive_member(archive, allowance.pyc_path)
        source = _bounded_archive_member(archive, allowance.source_path)
    except (OSError, RuntimeError, zipfile.BadZipFile):
        _fail("frozen bytecode bytes")
    if len(pyc) < 16:
        _fail("frozen bytecode header")
    flags = struct.unpack("<I", pyc[4:8])[0]
    timestamp, source_size = struct.unpack("<II", pyc[8:16])
    if (
        sys.implementation.name != "cpython"
        or sys.version_info[:2] != (3, 11)
        or importlib.util.MAGIC_NUMBER != allowance.magic
        or pyc[:4] != allowance.magic
        or flags != 0
        or timestamp < 946_684_800
        or timestamp > int(time.time()) + 86_400
        or source_size != allowance.source_size
        or len(source) != allowance.source_size
        or len(pyc) != allowance.pyc_size
        or hashlib.sha256(pyc).hexdigest() != allowance.pyc_sha256
        or hashlib.sha256(source).hexdigest() != allowance.source_sha256
    ):
        _fail("frozen bytecode binding")


def _target_roots(scheme: TargetScheme) -> dict[str, Path]:
    roots = {
        "purelib": scheme.purelib,
        "platlib": scheme.platlib,
        "scripts": scheme.scripts,
        "data": scheme.data,
        "headers": scheme.headers,
    }
    all_paths = (scheme.environment, scheme.interpreter, *roots.values())
    if any(
        not path.is_absolute()
        or any(character in str(path) for character in ("\x00", "\n", "\r"))
        for path in all_paths
    ) or any(part in {"", ".", ".."} for part in scheme.environment.parts):
        _fail("target scheme path")
    for name, path in (*roots.items(), ("interpreter", scheme.interpreter)):
        if path == scheme.environment and name != "data":
            _fail("target scheme path")
        try:
            path.relative_to(scheme.environment)
        except ValueError:
            _fail("target scheme containment")
    return roots


def _console_payload(interpreter: Path, module: str, attrs: tuple[str, ...]) -> bytes:
    attributes = ", ".join(repr(value) for value in attrs)
    return (
        f"#!{interpreter}\n"
        "from importlib import import_module\n"
        "\n"
        "def _load():\n"
        f"    value = import_module({module!r})\n"
        f"    for attribute in ({attributes},):\n"
        "        value = getattr(value, attribute)\n"
        "    return value\n"
        "\n"
        "if __name__ == '__main__':\n"
        "    raise SystemExit(_load()())\n"
    ).encode("utf-8")


def _console_scripts(
    archive: zipfile.ZipFile,
    names: list[str],
    dist_info: str,
    project: str,
    roots: dict[str, Path],
    interpreter: Path,
) -> tuple[tuple[ConsoleScript, ...], tuple[str, ...]]:
    paths = [
        name
        for name in names
        if len(PurePosixPath(name).parts) == 2
        and name == f"{dist_info}/entry_points.txt"
    ]
    if len(paths) > 1:
        _fail("entry-points cardinality")
    if not paths:
        return (), ()
    parser = configparser.ConfigParser(
        interpolation=None,
        strict=True,
        delimiters=("=",),
    )
    parser.optionxform = str
    try:
        parser.read_string(_bounded_archive_member(archive, paths[0]).decode("utf-8"))
    except (UnicodeDecodeError, configparser.Error):
        _fail("entry-points syntax")
    if parser.has_section("gui_scripts") and parser.items("gui_scripts"):
        _fail("GUI entry point unsupported")
    result = []
    entries = (
        parser.items("console_scripts")
        if parser.has_section("console_scripts")
        else ()
    )
    for name, value in entries:
        match = ENTRY_POINT_TARGET.fullmatch(value)
        if ENTRY_POINT_NAME.fullmatch(name) is None or match is None:
            _fail("console entry point grammar")
        module = match.group("module")
        attrs = tuple(match.group("attrs").split("."))
        result.append(
            ConsoleScript(
                project,
                name,
                module,
                attrs,
                roots["scripts"] / name,
                _console_payload(interpreter, module, attrs),
            )
        )
    return (
        tuple(sorted(result, key=lambda item: item.name)),
        tuple(sorted(parser.sections())),
    )


def _destination(
    member: PurePosixPath,
    dist_info: str,
    root_scheme: str,
    roots: dict[str, Path],
) -> Path:
    data_prefix = f"{dist_info.removesuffix('.dist-info')}.data"
    if member.parts[0].endswith(".data"):
        if member.parts[0] != data_prefix or len(member.parts) < 3:
            _fail("wheel data directory")
        data_scheme = member.parts[1]
        if data_scheme not in ALLOWED_DATA_SCHEMES:
            _fail("wheel data scheme")
        relative = Path(*member.parts[2:])
        return roots[data_scheme] / relative
    return roots[root_scheme] / Path(*member.parts)


def _script_policy(
    archive: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    member: PurePosixPath,
) -> tuple[bool, bool]:
    is_data_script = len(member.parts) >= 3 and member.parts[1] == "scripts"
    if not is_data_script or not member.parts[0].endswith(".data"):
        return bool(info.external_attr >> 16 & stat.S_IXUSR), False
    try:
        with archive.open(info) as source:
            first_line = source.readline(4097)
    except (OSError, RuntimeError, zipfile.BadZipFile):
        _fail("wheel script bytes")
    if len(first_line) > 4096 and not first_line.endswith(b"\n"):
        _fail("wheel script first line")
    if first_line.rstrip(b"\r\n") == b"#!pythonw":
        _fail("pythonw script unsupported")
    rewrite = first_line.rstrip(b"\r\n") == b"#!python"
    return True, rewrite


def _installed_member_identity(
    archive: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    rewrite_python_shebang: bool,
    interpreter: Path,
    source_sha256: str,
    source_size: int,
) -> tuple[str, int]:
    if not rewrite_python_shebang:
        return source_sha256, source_size
    digest = hashlib.sha256()
    size = 0
    try:
        with archive.open(info) as source:
            first_line = source.readline(4097)
            if first_line.rstrip(b"\r\n") != b"#!python":
                _fail("python script placeholder")
            replacement = f"#!{interpreter}\n".encode("utf-8")
            digest.update(replacement)
            size += len(replacement)
            while chunk := source.read(1024 * 1024):
                digest.update(chunk)
                size += len(chunk)
    except (OSError, RuntimeError, zipfile.BadZipFile):
        _fail("wheel script bytes")
    return digest.hexdigest(), size


def preflight_wheel(
    expected: ExpectedWheel,
    target: TargetScheme,
    target_tags: frozenset[Tag],
    limits: ArchiveLimits = ArchiveLimits(),
    pyc_allowance: FrozenPycAllowance | None = None,
) -> WheelPlan:
    """Validate one wheel completely and return a mutation-free install plan."""
    if (
        not expected.physical_path.is_absolute()
        or type(expected.logical_filename) is not str
        or not expected.logical_filename.endswith(".whl")
        or type(expected.size) is not int
        or expected.size <= 0
        or type(expected.sha256) is not str
        or len(expected.sha256) != 64
    ):
        _fail("expected wheel identity")
    try:
        project, version, _build, filename_tags = parse_wheel_filename(
            expected.logical_filename
        )
    except (TypeError, ValueError):
        _fail("wheel filename")
    if not target_tags or filename_tags.isdisjoint(target_tags):
        _fail("wheel target tags")
    roots = _target_roots(target)
    try:
        descriptor = os.open(
            expected.physical_path,
            os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW,
        )
        source = os.fdopen(descriptor, "rb")
    except OSError:
        _fail("wheel source path")
    with source:
        source_stat = os.fstat(source.fileno())
        if not stat.S_ISREG(source_stat.st_mode):
            _fail("wheel source type")
        size, raw_sha256 = _sha256_source(source)
        if size != expected.size or raw_sha256 != expected.sha256:
            _fail("expected wheel bytes")
        try:
            archive = zipfile.ZipFile(source)
        except (OSError, zipfile.BadZipFile):
            _fail("wheel ZIP")
        with archive:
            return _preflight_archive(
                archive,
                expected,
                str(project),
                str(version),
                filename_tags,
                roots,
                target.interpreter,
                target_tags,
                limits,
                pyc_allowance,
            )


def _preflight_archive(
    archive: zipfile.ZipFile,
    expected: ExpectedWheel,
    project: str,
    version: str,
    filename_tags: frozenset[Tag],
    roots: dict[str, Path],
    interpreter: Path,
    target_tags: frozenset[Tag],
    limits: ArchiveLimits,
    pyc_allowance: FrozenPycAllowance | None,
) -> WheelPlan:
    try:
        infos = archive.infolist()
        if (
            type(limits) is not ArchiveLimits
            or limits.max_entries <= 0
            or limits.max_member_size <= 0
            or limits.max_total_size <= 0
            or limits.max_compression_ratio <= 0
            or len(infos) > limits.max_entries
        ):
            _fail("wheel archive limits")
        if len({item.filename for item in infos}) != len(infos):
            _fail("duplicate wheel member")
        entries = tuple(_safe_entry(item) for item in infos)
        aliases = {
            entry.as_posix().rstrip("/")
            for entry in entries
        }
        if len(aliases) != len(entries):
            _fail("duplicate wheel member alias")
        total_size = 0
        for info in infos:
            total_size += info.file_size
            if (
                info.file_size < 0
                or info.file_size > limits.max_member_size
                or total_size > limits.max_total_size
                or info.flag_bits & 1
                or (
                    info.file_size
                    and (
                        info.compress_size <= 0
                        or info.file_size
                        > info.compress_size * limits.max_compression_ratio
                    )
                )
            ):
                _fail("wheel archive expansion limits")
            mode = info.external_attr >> 16
            file_type = stat.S_IFMT(mode)
            if info.is_dir():
                if file_type not in {0, stat.S_IFDIR}:
                    _fail("non-directory wheel entry")
            elif file_type not in {0, stat.S_IFREG}:
                _fail("non-regular wheel entry")
            if mode & (stat.S_ISUID | stat.S_ISGID | stat.S_ISVTX):
                _fail("special wheel mode")
        file_infos = [item for item in infos if not item.is_dir()]
        names = [item.filename for item in file_infos]
        members = tuple(_safe_member(name) for name in names)
        pyc_members = tuple(
            item.as_posix()
            for item in members
            if "__pycache__" in item.parts or item.suffix in {".pyc", ".pyo"}
        )
        if pyc_members and pyc_allowance is None:
            _fail("bytecode member")
        metadata_paths = [
            name
            for name in names
            if len(PurePosixPath(name).parts) == 2
            and name.endswith(".dist-info/METADATA")
        ]
        wheel_paths = [
            name
            for name in names
            if len(PurePosixPath(name).parts) == 2
            and name.endswith(".dist-info/WHEEL")
        ]
        record_paths = [
            name
            for name in names
            if len(PurePosixPath(name).parts) == 2
            and name.endswith(".dist-info/RECORD")
        ]
        if not all(
            len(items) == 1
            for items in (metadata_paths, wheel_paths, record_paths)
        ):
            _fail("wheel metadata cardinality")
        dist_info = PurePosixPath(metadata_paths[0]).parts[0]
        if any(
            PurePosixPath(item).parts[0] != dist_info
            for item in (*wheel_paths, *record_paths)
        ):
            _fail("wheel metadata directory")
        if (
            f"{dist_info}/INSTALLER" in names
            or f"{dist_info}/direct_url.json" in names
        ):
            _fail("wheel installer-owned metadata")
        stem = dist_info.removesuffix(".dist-info")
        dist_name, separator, dist_version = stem.rpartition("-")
        try:
            dist_version_value = Version(dist_version)
        except InvalidVersion:
            _fail("dist-info identity")
        if (
            separator != "-"
            or canonicalize_name(dist_name) != project
            or dist_version_value != Version(version)
        ):
            _fail("dist-info identity")
        metadata = _bounded_archive_member(archive, metadata_paths[0])
        if (
            canonicalize_name(_metadata_value(metadata, "Name")) != project
            or _metadata_value(metadata, "Version") != str(version)
        ):
            _fail("wheel metadata identity")
        wheel_metadata = _bounded_archive_member(archive, wheel_paths[0]).decode(
            "utf-8"
        )
        wheel_versions = [
            line.partition(":")[2].strip()
            for line in wheel_metadata.splitlines()
            if line.lower().startswith("wheel-version:")
        ]
        root_values = [
            line.partition(":")[2].strip().lower()
            for line in wheel_metadata.splitlines()
            if line.lower().startswith("root-is-purelib:")
        ]
        tag_values = [
            line.partition(":")[2].strip()
            for line in wheel_metadata.splitlines()
            if line.lower().startswith("tag:")
        ]
        declared_tags = frozenset(
            tag for value in tag_values for tag in parse_tag(value)
        )
        if wheel_versions != ["1.0"]:
            _fail("Wheel-Version")
        if len(root_values) != 1 or root_values[0] not in {"true", "false"}:
            _fail("Root-Is-Purelib")
        if declared_tags != filename_tags or declared_tags.isdisjoint(target_tags):
            _fail("WHEEL tags")
        root_scheme = "purelib" if root_values[0] == "true" else "platlib"
        record_destination = _destination(
            PurePosixPath(record_paths[0]),
            dist_info,
            root_scheme,
            roots,
        )
        try:
            rows = list(
                csv.reader(
                    io.StringIO(
                        _bounded_archive_member(archive, record_paths[0]).decode(
                            "utf-8"
                        )
                    ),
                    strict=True,
                )
            )
        except (UnicodeDecodeError, csv.Error):
            _fail("RECORD CSV")
        if any(len(row) != 3 for row in rows):
            _fail("RECORD row")
        record = {row[0]: (row[1], row[2]) for row in rows}
        if len(record) != len(rows) or set(record) != set(names):
            _fail("RECORD inventory")
        if record[record_paths[0]] != ("", ""):
            _fail("RECORD self row")
        planned = []
        for info, member in zip(file_infos, members, strict=True):
            member_size, digest = _hash_archive_member(archive, info)
            if info.filename != record_paths[0] and record[info.filename] != (
                "sha256="
                + base64.urlsafe_b64encode(bytes.fromhex(digest))
                .rstrip(b"=")
                .decode("ascii"),
                str(member_size),
            ):
                _fail("RECORD member hash or size")
            destination = _destination(member, dist_info, root_scheme, roots)
            executable, rewrite_python_shebang = _script_policy(
                archive,
                info,
                member,
            )
            installed_sha256, installed_size = _installed_member_identity(
                archive,
                info,
                rewrite_python_shebang,
                interpreter,
                digest,
                member_size,
            )
            if info.filename == record_paths[0]:
                continue
            planned.append(
                PlannedFile(
                    str(project),
                    info.filename,
                    destination,
                    digest,
                    member_size,
                    executable,
                    rewrite_python_shebang,
                    installed_sha256,
                    installed_size,
                )
            )
        _validate_preexisting_pyc(
            archive,
            expected,
            project,
            version,
            record,
            {item.filename: item for item in file_infos},
            pyc_members,
            pyc_allowance,
        )
        destinations = [item.destination for item in planned]
        if len(destinations) != len(set(destinations)):
            _fail("mapped destination collision")
        console_scripts, entry_point_groups = _console_scripts(
            archive,
            names,
            dist_info,
            project,
            roots,
            interpreter,
        )
        return WheelPlan(
            expected,
            project,
            version,
            root_scheme,
            dist_info,
            record_paths[0],
            record_destination,
            tuple(sorted(planned, key=lambda item: str(item.destination))),
            console_scripts,
            entry_point_groups,
            len(pyc_members),
            0,
        )
    except (UnicodeDecodeError, ValueError, zipfile.BadZipFile):
        _fail("malformed wheel metadata")


def _assert_destinations(
    files: tuple[PlannedFile, ...],
    consoles: tuple[ConsoleScript, ...],
    environment: Path,
    additional: tuple[Path, ...] = (),
) -> None:
    destinations = (
        *(item.destination for item in (*files, *consoles)),
        *additional,
    )
    if len(destinations) != len(set(destinations)):
        _fail("cross-wheel destination collision")
    destination_set = set(destinations)
    for path in destinations:
        try:
            path.relative_to(environment)
        except ValueError:
            _fail("destination containment")
        parent = path.parent
        while parent != environment:
            if parent in destination_set:
                _fail("destination file-directory collision")
            parent = parent.parent
        try:
            os.lstat(path)
        except FileNotFoundError:
            continue
        except OSError:
            _fail("destination preflight")
        _fail("preexisting destination")


def _installed_record_path(
    base: Path,
    destination: Path,
    target: TargetScheme,
) -> str:
    roots = _target_roots(target)
    if not any(
        destination == root or root in destination.parents for root in roots.values()
    ):
        _fail("installed RECORD target root")
    relative = os.path.relpath(destination, base).replace(os.sep, "/")
    observed = Path(os.path.abspath(base / Path(relative)))
    if observed != destination or relative.startswith("/"):
        _fail("installed RECORD path")
    return relative


def _generated_file_plans(
    wheels: tuple[WheelPlan, ...],
    target: TargetScheme,
) -> tuple[GeneratedFilePlan, ...]:
    generated = []
    for wheel in wheels:
        base = wheel.record_destination.parent.parent
        installer_destination = wheel.record_destination.parent / "INSTALLER"
        owned = [
            (
                item.destination,
                item.installed_sha256,
                item.installed_size,
            )
            for item in wheel.files
        ]
        for console in wheel.console_scripts:
            digest = hashlib.sha256(console.payload).hexdigest()
            generated.append(
                GeneratedFilePlan(
                    wheel.project,
                    "console",
                    console.destination,
                    console.payload,
                    0o755,
                )
            )
            owned.append((console.destination, digest, len(console.payload)))
        generated.append(
            GeneratedFilePlan(
                wheel.project,
                "installer",
                installer_destination,
                INSTALLER_BYTES,
                0o644,
            )
        )
        owned.append(
            (
                installer_destination,
                hashlib.sha256(INSTALLER_BYTES).hexdigest(),
                len(INSTALLER_BYTES),
            )
        )
        rows = []
        for destination, digest, size in owned:
            encoded = base64.urlsafe_b64encode(bytes.fromhex(digest)).rstrip(b"=")
            rows.append(
                (
                    _installed_record_path(base, destination, target),
                    f"sha256={encoded.decode('ascii')}",
                    str(size),
                )
            )
        rows.sort(key=lambda row: row[0])
        rows.append(
            (
                _installed_record_path(base, wheel.record_destination, target),
                "",
                "",
            )
        )
        output = io.StringIO()
        csv.writer(output, lineterminator="\n").writerows(rows)
        generated.append(
            GeneratedFilePlan(
                wheel.project,
                "record",
                wheel.record_destination,
                output.getvalue().encode("utf-8"),
                0o644,
            )
        )
    return tuple(sorted(generated, key=lambda item: str(item.destination)))


def _plan_projection(plan: InstallPlan) -> dict[str, object]:
    return {
        "contract_id": plan.contract_id,
        "target": [str(getattr(plan.target, name)) for name in plan.target.__slots__],
        "target_tags": sorted(str(tag) for tag in plan.target_tags),
        "limits": [getattr(plan.limits, name) for name in plan.limits.__slots__],
        "pyc_allowances": [
            [
                str(getattr(item, name))
                if type(getattr(item, name)) is not bytes
                else getattr(item, name).hex()
                for name in item.__slots__
            ]
            for item in plan.pyc_allowances
        ],
        "wheels": [
            {
                "expected": [
                    str(wheel.expected.physical_path),
                    wheel.expected.logical_filename,
                    wheel.expected.size,
                    wheel.expected.sha256,
                ],
                "identity": [
                    wheel.project,
                    wheel.version,
                    wheel.root_scheme,
                    wheel.dist_info,
                    wheel.record_path,
                    str(wheel.record_destination),
                    wheel.preexisting_pyc_count,
                    wheel.generated_pyc_count,
                ],
                "files": [
                    [
                        item.project,
                        item.archive_path,
                        str(item.destination),
                        item.sha256,
                        item.size,
                        item.executable,
                        item.rewrite_python_shebang,
                        item.installed_sha256,
                        item.installed_size,
                    ]
                    for item in wheel.files
                ],
                "consoles": [
                    [
                        item.project,
                        item.name,
                        item.module,
                        list(item.attrs),
                        str(item.destination),
                        item.payload.hex(),
                    ]
                    for item in wheel.console_scripts
                ],
                "groups": list(wheel.entry_point_groups),
            }
            for wheel in plan.wheels
        ],
        "destination_count": plan.destination_count,
        "generated_files": [
            [
                item.project,
                item.kind,
                str(item.destination),
                item.payload.hex(),
                item.mode,
            ]
            for item in plan.generated_files
        ],
        "direct_url_policy": plan.direct_url_policy,
        "preexisting_pyc_count": plan.preexisting_pyc_count,
        "generated_pyc_count": plan.generated_pyc_count,
    }


def _plan_sha256(plan: InstallPlan) -> str:
    raw = json.dumps(
        _plan_projection(plan),
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _relative_inventory_entries(
    plan: InstallPlan,
) -> tuple[_ExpectedInstalledFile, ...]:
    entries = []
    expected = [
        (
            item.project,
            "archive",
            item.destination,
            item.installed_sha256,
            item.installed_size,
            0o755 if item.executable else 0o644,
            None,
        )
        for wheel in plan.wheels
        for item in wheel.files
    ]
    expected.extend(
        (
            item.project,
            item.kind,
            item.destination,
            hashlib.sha256(item.payload).hexdigest(),
            len(item.payload),
            item.mode,
            item.payload,
        )
        for item in plan.generated_files
    )
    observed = set()
    for project, kind, destination, digest, size, mode, payload in expected:
        parts = _relative_parts(plan.target.environment, destination)
        key = PurePosixPath(*parts).as_posix()
        if (
            not parts
            or key.startswith("/")
            or any(part in {"", ".", ".."} for part in parts)
            or key in observed
        ):
            _fail("relative inventory identity")
        observed.add(key)
        entries.append(
            _ExpectedInstalledFile(
                project,
                kind,
                parts,
                digest,
                size,
                mode,
                payload,
            )
        )
    return tuple(sorted(entries, key=lambda item: item.relative))


def _relative_inventory_payload(
    plan: InstallPlan,
) -> dict[str, list[str | int]]:
    inventory = {}
    for item in _relative_inventory_entries(plan):
        key = PurePosixPath(*item.relative).as_posix()
        inventory[key] = [item.sha256, item.size, item.mode]
    return dict(sorted(inventory.items()))


def _relative_inventory_sha256(plan: InstallPlan) -> str:
    payload = _relative_inventory_payload(plan)
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def _managed_projection_payload(
    roots: tuple[ManagedRootProjection, ...],
    canonical_path_bytes: int,
) -> dict[str, object]:
    return {
        "canonical_path_bytes": canonical_path_bytes,
        "roots": [
            {
                "environment_relative": list(root.environment_relative),
                "schemes": list(root.schemes),
                "directories": [list(path) for path in root.directories],
                "leaves": [
                    [
                        list(leaf.path),
                        leaf.sha256,
                        leaf.size,
                        leaf.mode,
                        leaf.kind,
                    ]
                    for leaf in root.leaves
                ],
            }
            for root in roots
        ],
    }


def project_managed_site_roots(plan: InstallPlan) -> ManagedTreeProjection:
    """Pure projection of exact purelib/platlib directory and leaf ownership."""
    if (
        type(plan) is not InstallPlan
        or plan.contract_id != CONTRACT_ID
        or plan.plan_sha256 != _plan_sha256(plan)
    ):
        _fail("managed projection plan seal")
    grouped: dict[tuple[str, ...], set[str]] = {}
    for scheme in ("purelib", "platlib"):
        root = getattr(plan.target, scheme)
        relative = _relative_parts(plan.target.environment, root)
        if not relative:
            _fail("managed projection root")
        grouped.setdefault(relative, set()).add(scheme)
    root_paths = tuple(sorted(grouped))
    for index, left in enumerate(root_paths):
        for right in root_paths[index + 1 :]:
            if left == right[: len(left)] or right == left[: len(right)]:
                _fail("managed projection nested roots")
    leaves_by_root: dict[
        tuple[str, ...],
        list[ManagedLeafProjection],
    ] = {root: [] for root in root_paths}
    for item in _relative_inventory_entries(plan):
        matches = [
            root
            for root in root_paths
            if item.relative[: len(root)] == root
        ]
        if not matches:
            continue
        if len(matches) != 1:
            _fail("managed projection cross-root ambiguity")
        root = matches[0]
        relative = item.relative[len(root) :]
        if not relative:
            _fail("managed projection leaf path")
        leaves_by_root[root].append(
            ManagedLeafProjection(
                relative,
                item.sha256,
                item.size,
                item.mode,
                item.kind,
            )
        )
    projections = []
    canonical_paths = []
    for root in root_paths:
        leaves = tuple(sorted(leaves_by_root[root], key=lambda item: item.path))
        leaf_paths = [item.path for item in leaves]
        if len(leaf_paths) != len(set(leaf_paths)):
            _fail("managed projection destination alias")
        directories = {
            leaf.path[:depth]
            for leaf in leaves
            for depth in range(1, len(leaf.path))
        }
        if directories.intersection(leaf_paths):
            _fail("managed projection leaf-directory collision")
        ordered_directories = tuple(sorted(directories))
        projection = ManagedRootProjection(
            root,
            tuple(sorted(grouped[root])),
            ordered_directories,
            leaves,
        )
        projections.append(projection)
        canonical_paths.append(PurePosixPath(*root).as_posix())
        canonical_paths.extend(
            PurePosixPath(*root, *path).as_posix()
            for path in ordered_directories
        )
        canonical_paths.extend(
            PurePosixPath(*root, *leaf.path).as_posix() for leaf in leaves
        )
    path_bytes = 0
    try:
        path_bytes = sum(len(path.encode("utf-8")) for path in canonical_paths)
    except UnicodeEncodeError:
        _fail("managed projection path encoding")
    if path_bytes > MAX_MANAGED_PROJECTION_PATH_BYTES:
        _fail("managed projection path-byte limit")
    roots = tuple(projections)
    payload = _managed_projection_payload(roots, path_bytes)
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return ManagedTreeProjection(
        roots,
        path_bytes,
        hashlib.sha256(raw).hexdigest(),
    )


def _managed_node_state(value: os.stat_result) -> tuple[int, ...]:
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


def _open_managed_root(
    environment_fd: int,
    relative: tuple[str, ...],
) -> int | None:
    def is_closed(descriptor: int) -> bool:
        try:
            os.fstat(descriptor)
        except OSError as error:
            if error.errno == errno.EBADF:
                return True
            raise
        return False

    def cleanup_owned(
        descriptor: int,
        cause: BaseException,
        label: str,
    ) -> None:
        try:
            os.close(descriptor)
            return
        except BaseException:
            pass
        try:
            if is_closed(descriptor):
                return
            os.close(descriptor)
        except BaseException:
            try:
                if is_closed(descriptor):
                    return
            except BaseException:
                pass
            raise I154WheelInstallError(
                f"i154 managed root {label} descriptor unreleased"
            ) from cause

    current_fd = os.open(
        ".",
        os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW,
        dir_fd=environment_fd,
    )
    try:
        for part in relative:
            next_fd = -1
            try:
                next_fd = os.open(
                    part,
                    os.O_RDONLY
                    | os.O_DIRECTORY
                    | os.O_CLOEXEC
                    | os.O_NOFOLLOW,
                    dir_fd=current_fd,
                )
            except FileNotFoundError:
                os.close(current_fd)
                current_fd = -1
                return None
            try:
                observed = os.fstat(next_fd)
                if (
                    not stat.S_ISDIR(observed.st_mode)
                    or observed.st_uid != os.getuid()
                ):
                    _fail("managed scan root identity")
                try:
                    os.close(current_fd)
                except BaseException as close_error:
                    close_details = [
                        "parent:initial:"
                        f"{type(close_error).__name__}:{close_error}"
                    ]
                    parent_unreleased = False
                    if not is_closed(current_fd):
                        try:
                            os.close(current_fd)
                        except BaseException as retry_error:
                            close_details.append(
                                "parent:retry:"
                                f"{type(retry_error).__name__}:{retry_error}"
                            )
                            if not is_closed(current_fd):
                                close_details.append("parent:unreleased")
                                parent_unreleased = True
                    if parent_unreleased:
                        current_fd = -1
                    else:
                        current_fd = -1
                    next_error = None
                    try:
                        cleanup_owned(next_fd, close_error, "next")
                    except BaseException as cleanup_error:
                        next_error = cleanup_error
                        close_details.append(
                            "next:cleanup:"
                            f"{type(cleanup_error).__name__}:{cleanup_error}"
                        )
                    finally:
                        next_fd = -1
                    if parent_unreleased or next_error is not None:
                        details = " | ".join(close_details)
                        raise I154WheelInstallError(
                            "i154 managed root close failed "
                            f"count={len(close_details)}: {details}"
                        ) from close_error
                    raise
                current_fd = -1
                current_fd = next_fd
                next_fd = -1
            except BaseException as error:
                if next_fd >= 0:
                    cleanup_owned(next_fd, error, "next")
                raise
        result = current_fd
        current_fd = -1
        return result
    finally:
        if current_fd >= 0:
            os.close(current_fd)


def _scan_managed_directory(
    directory_fd: int,
    root: ManagedRootProjection,
    relative: tuple[str, ...],
    expected_directories: set[tuple[str, ...]],
    expected_leaves: dict[tuple[str, ...], ManagedLeafProjection],
    observed_directories: list[ManagedDirectoryEvidence],
    observed_leaves: list[ManagedLeafEvidence],
    budget: dict[str, int],
    depth: int,
) -> None:
    if depth > MAX_STAGE_CLEANUP_DEPTH:
        _fail("managed scan depth limit")
    try:
        entries_context = os.scandir(directory_fd)
    except OSError:
        _fail("managed scan directory")
    with entries_context as entries:
        for entry in entries:
            child = (*relative, entry.name)
            environment_path = (*root.environment_relative, *child)
            budget["entries"] += 1
            try:
                budget["path_bytes"] += len(
                    PurePosixPath(*environment_path).as_posix().encode("utf-8")
                )
            except UnicodeEncodeError:
                _fail("managed scan path encoding")
            if (
                budget["entries"] > MAX_INSTALLED_ROOT_ENTRIES
                or budget["path_bytes"] > MAX_MANAGED_PROJECTION_PATH_BYTES
            ):
                _fail("managed scan budget")
            try:
                before = os.stat(
                    entry.name,
                    dir_fd=directory_fd,
                    follow_symlinks=False,
                )
            except OSError:
                _fail("managed scan entry stat")
            before_state = _managed_node_state(before)
            if child in expected_directories:
                if (
                    not stat.S_ISDIR(before.st_mode)
                    or before.st_uid != os.getuid()
                ):
                    _fail("managed scan directory type")
                child_fd = os.open(
                    entry.name,
                    os.O_RDONLY
                    | os.O_DIRECTORY
                    | os.O_CLOEXEC
                    | os.O_NOFOLLOW,
                    dir_fd=directory_fd,
                )
                try:
                    if _managed_node_state(os.fstat(child_fd)) != before_state:
                        _fail("managed scan directory open identity")
                    _scan_managed_directory(
                        child_fd,
                        root,
                        child,
                        expected_directories,
                        expected_leaves,
                        observed_directories,
                        observed_leaves,
                        budget,
                        depth + 1,
                    )
                    if _managed_node_state(os.fstat(child_fd)) != before_state:
                        _fail("managed scan directory drift")
                finally:
                    os.close(child_fd)
                after = os.stat(
                    entry.name,
                    dir_fd=directory_fd,
                    follow_symlinks=False,
                )
                if _managed_node_state(after) != before_state:
                    _fail("managed scan directory replacement")
                observed_directories.append(
                    ManagedDirectoryEvidence(environment_path, before_state)
                )
                continue
            leaf = expected_leaves.get(child)
            if leaf is None:
                _fail("managed scan unexpected entry")
            if not stat.S_ISREG(before.st_mode):
                _fail("managed scan leaf type")
            observed = _verify_staged_file(
                directory_fd,
                entry.name,
                leaf.sha256,
                leaf.size,
                leaf.mode,
            )
            if _managed_node_state(observed) != before_state:
                _fail("managed scan leaf open identity")
            after = os.stat(
                entry.name,
                dir_fd=directory_fd,
                follow_symlinks=False,
            )
            if _managed_node_state(after) != before_state:
                _fail("managed scan leaf replacement")
            budget["file_bytes"] += leaf.size
            observed_leaves.append(
                ManagedLeafEvidence(
                    environment_path,
                    before_state,
                    leaf.sha256,
                )
            )


def _managed_evidence_payload(
    roots: tuple[ManagedRootEvidence, ...],
    projection_sha256: str,
    budget: dict[str, int],
) -> dict[str, object]:
    return {
        "projection_sha256": projection_sha256,
        "entry_count": budget["entries"],
        "file_bytes": budget["file_bytes"],
        "canonical_path_bytes": budget["path_bytes"],
        "roots": [
            {
                "aliases": [list(path) for path in root.aliases],
                "schemes": list(root.schemes),
                "present": root.present,
                "root_state": root.root_state,
                "directories": [
                    [list(item.path), item.state] for item in root.directories
                ],
                "leaves": [
                    [list(item.path), item.state, item.sha256]
                    for item in root.leaves
                ],
            }
            for root in roots
        ],
    }


def scan_managed_site_roots(
    plan: InstallPlan,
    environment_fd: int,
) -> ManagedSiteScanEvidence:
    projection = project_managed_site_roots(plan)
    environment = os.fstat(environment_fd)
    if (
        not stat.S_ISDIR(environment.st_mode)
        or environment.st_uid != os.getuid()
    ):
        _fail("managed scan environment")
    evidence = []
    seen_roots: dict[tuple[int, int], tuple[str, ...]] = {}
    budget = {"entries": 0, "file_bytes": 0, "path_bytes": 0}
    for root in projection.roots:
        budget["path_bytes"] += len(
            PurePosixPath(*root.environment_relative).as_posix().encode("utf-8")
        )
        root_fd = _open_managed_root(environment_fd, root.environment_relative)
        if root_fd is None:
            if root.directories or root.leaves:
                _fail("managed scan required root missing")
            evidence.append(
                ManagedRootEvidence(
                    (root.environment_relative,),
                    root.schemes,
                    False,
                    None,
                    (),
                    (),
                )
            )
            continue
        try:
            before = os.fstat(root_fd)
            before_state = _managed_node_state(before)
            if (
                not stat.S_ISDIR(before.st_mode)
                or before.st_uid != os.getuid()
            ):
                _fail("managed scan root")
            identity = before.st_dev, before.st_ino
            first_root = seen_roots.get(identity)
            if first_root is not None:
                _fail("managed scan distinct root alias")
            seen_roots[identity] = root.environment_relative
            directories = []
            leaves = []
            _scan_managed_directory(
                root_fd,
                root,
                (),
                set(root.directories),
                {item.path: item for item in root.leaves},
                directories,
                leaves,
                budget,
                0,
            )
            if (
                {item.path[len(root.environment_relative) :] for item in directories}
                != set(root.directories)
                or {item.path[len(root.environment_relative) :] for item in leaves}
                != {item.path for item in root.leaves}
                or _managed_node_state(os.fstat(root_fd)) != before_state
            ):
                _fail("managed scan exact inventory")
            evidence.append(
                ManagedRootEvidence(
                    (root.environment_relative,),
                    root.schemes,
                    True,
                    before_state,
                    tuple(sorted(directories, key=lambda item: item.path)),
                    tuple(sorted(leaves, key=lambda item: item.path)),
                )
            )
        finally:
            os.close(root_fd)
    expected_bytes = sum(
        leaf.size for root in projection.roots for leaf in root.leaves
    )
    if (
        budget["file_bytes"] != expected_bytes
        or budget["entries"] > MAX_INSTALLED_ROOT_ENTRIES
        or budget["path_bytes"] > MAX_MANAGED_PROJECTION_PATH_BYTES
    ):
        _fail("managed scan final budget")
    roots = tuple(sorted(evidence, key=lambda item: item.aliases))
    payload = _managed_evidence_payload(
        roots,
        projection.projection_sha256,
        budget,
    )
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return ManagedSiteScanEvidence(
        roots,
        projection.projection_sha256,
        budget["entries"],
        budget["file_bytes"],
        budget["path_bytes"],
        hashlib.sha256(raw).hexdigest(),
    )


def _read_verified_leaf(
    parent_fd: int,
    basename: str,
    expected_sha256: str,
    expected_size: int,
    expected_mode: int,
) -> bytes:
    try:
        descriptor = os.open(
            basename,
            os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW,
            dir_fd=parent_fd,
        )
    except OSError:
        _fail("installed RECORD reopen")
    try:
        before = os.fstat(descriptor)
        identity = (
            before.st_dev,
            before.st_ino,
            before.st_uid,
            before.st_nlink,
            stat.S_IMODE(before.st_mode),
            before.st_size,
            before.st_ctime_ns,
            before.st_mtime_ns,
        )
        if (
            not stat.S_ISREG(before.st_mode)
            or before.st_uid != os.getuid()
            or before.st_nlink != 1
            or stat.S_IMODE(before.st_mode) != expected_mode
            or before.st_size != expected_size
        ):
            _fail("installed RECORD pre-read verification")
        digest = hashlib.sha256()
        raw = bytearray()
        while chunk := os.read(
            descriptor,
            min(1024 * 1024, expected_size + 1 - len(raw)),
        ):
            raw.extend(chunk)
            digest.update(chunk)
            if len(raw) > expected_size:
                _fail("installed RECORD read bound")
        after = os.fstat(descriptor)
        final_identity = (
            after.st_dev,
            after.st_ino,
            after.st_uid,
            after.st_nlink,
            stat.S_IMODE(after.st_mode),
            after.st_size,
            after.st_ctime_ns,
            after.st_mtime_ns,
        )
        if (
            identity != final_identity
            or len(raw) != expected_size
            or digest.hexdigest() != expected_sha256
        ):
            _fail("installed RECORD verification")
        return bytes(raw)
    finally:
        os.close(descriptor)


def _strict_record_rows(payload: bytes) -> tuple[tuple[str, str, str], ...]:
    if (
        len(payload) > MAX_METADATA_BYTES
        or not payload.endswith(b"\n")
        or b"\r" in payload
    ):
        _fail("installed RECORD canonical bytes")
    try:
        text = payload.decode("utf-8")
        rows = tuple(
            tuple(row)
            for row in csv.reader(io.StringIO(text, newline=""), strict=True)
        )
    except (UnicodeDecodeError, csv.Error):
        _fail("installed RECORD CSV")
    if any(len(row) != 3 for row in rows):
        _fail("installed RECORD row")
    paths = [row[0] for row in rows]
    for path in paths:
        member = PurePosixPath(path)
        if (
            not path
            or path.startswith("/")
            or "\\" in path
            or "\x00" in path
            or member.as_posix() != path
            or any(part in {"", "."} for part in member.parts)
        ):
            _fail("installed RECORD path")
    if len(paths) != len(set(paths)):
        _fail("installed RECORD duplicate path")
    return rows


def _validate_installed_record(
    plan: InstallPlan,
    entry: _ExpectedInstalledFile,
    actual: bytes,
) -> None:
    if entry.payload is None:
        _fail("installed RECORD frozen payload")
    wheel = next(
        (item for item in plan.wheels if item.project == entry.project),
        None,
    )
    if wheel is None:
        _fail("installed RECORD project")
    frozen_rows = _strict_record_rows(entry.payload)
    actual_rows = _strict_record_rows(actual)
    installer = [
        item
        for item in plan.generated_files
        if item.project == wheel.project and item.kind == "installer"
    ]
    if len(installer) != 1:
        _fail("installed RECORD INSTALLER plan")
    owned = [
        (item.destination, item.installed_sha256, item.installed_size)
        for item in wheel.files
    ]
    owned.extend(
        (
            item.destination,
            hashlib.sha256(item.payload).hexdigest(),
            len(item.payload),
        )
        for item in wheel.console_scripts
    )
    owned.append(
        (
            installer[0].destination,
            hashlib.sha256(installer[0].payload).hexdigest(),
            len(installer[0].payload),
        )
    )
    base = wheel.record_destination.parent.parent
    expected_rows = []
    for destination, digest, size in owned:
        encoded = base64.urlsafe_b64encode(bytes.fromhex(digest)).rstrip(b"=")
        expected_rows.append(
            (
                _installed_record_path(base, destination, plan.target),
                f"sha256={encoded.decode('ascii')}",
                str(size),
            )
        )
    expected_rows.sort(key=lambda row: row[0])
    self_path = _installed_record_path(base, wheel.record_destination, plan.target)
    expected_rows.append((self_path, "", ""))
    blanks = [row for row in actual_rows if row[1:] == ("", "")]
    for path, digest, size in actual_rows:
        if path == self_path:
            continue
        if (
            re.fullmatch(r"sha256=[A-Za-z0-9_-]{43}", digest) is None
            or re.fullmatch(r"0|[1-9][0-9]*", size) is None
            or "=" in digest.removeprefix("sha256=")
        ):
            _fail("installed RECORD digest or size")
    if (
        len(blanks) != 1
        or blanks[0] != (self_path, "", "")
        or actual_rows != frozen_rows
        or actual_rows != tuple(expected_rows)
    ):
        _fail("installed RECORD frozen inventory")


def _verify_exact_dist_info_set(
    plan: InstallPlan,
    environment_fd: int,
) -> tuple[tuple[tuple[int, ...], tuple[str, ...]], ...]:
    target_roots = _target_roots(plan.target)
    grouped: dict[
        tuple[int, int],
        tuple[int, set[str], tuple[int, ...]],
    ] = {}
    retained = []
    try:
        for wheel in plan.wheels:
            dist_info = wheel.dist_info
            member = PurePosixPath(dist_info)
            if (
                not dist_info.endswith(".dist-info")
                or member.parts != (dist_info,)
                or dist_info in {".", ".."}
                or "\\" in dist_info
                or "\x00" in dist_info
                or wheel.root_scheme not in {"purelib", "platlib"}
            ):
                _fail("installed dist-info frozen basename")
            root = target_roots[wheel.root_scheme]
            if (
                wheel.record_path != f"{dist_info}/RECORD"
                or wheel.record_destination != root / dist_info / "RECORD"
            ):
                _fail("installed dist-info frozen record root")
            relative = _relative_parts(plan.target.environment, root)
            root_fd = _open_rooted_directory(environment_fd, relative)
            try:
                observed = os.fstat(root_fd)
                if (
                    not stat.S_ISDIR(observed.st_mode)
                    or observed.st_uid != os.getuid()
                ):
                    _fail("installed dist-info root identity")
                root_state = (
                    observed.st_dev,
                    observed.st_ino,
                    observed.st_uid,
                    stat.S_IMODE(observed.st_mode),
                    observed.st_ctime_ns,
                    observed.st_mtime_ns,
                )
                identity = observed.st_dev, observed.st_ino
                if identity in grouped:
                    os.close(root_fd)
                    root_fd = -1
                    expected = grouped[identity][1]
                    if root_state != grouped[identity][2]:
                        _fail("installed dist-info aliased root drift")
                else:
                    expected = set()
                    grouped[identity] = root_fd, expected, root_state
                    retained.append(root_fd)
                    root_fd = -1
            except BaseException:
                if root_fd >= 0:
                    os.close(root_fd)
                raise
            if dist_info in expected:
                _fail("installed dist-info duplicate expected name")
            expected.add(dist_info)
        evidence = []
        for _identity, (root_fd, expected, root_state) in grouped.items():
            observed_names = set()
            count = 0
            try:
                entries_context = os.scandir(root_fd)
            except OSError:
                _fail("installed dist-info root scan")
            with entries_context as entries:
                for entry in entries:
                    count += 1
                    if count > MAX_INSTALLED_ROOT_ENTRIES:
                        _fail("installed dist-info root entry limit")
                    if not entry.name.endswith(".dist-info"):
                        continue
                    if entry.name in observed_names:
                        _fail("installed dist-info duplicate observed name")
                    observed_names.add(entry.name)
                    try:
                        item_stat = os.stat(
                            entry.name,
                            dir_fd=root_fd,
                            follow_symlinks=False,
                        )
                    except OSError:
                        _fail("installed dist-info entry stat")
                    if (
                        not stat.S_ISDIR(item_stat.st_mode)
                        or item_stat.st_uid != os.getuid()
                    ):
                        _fail("installed dist-info entry identity")
            if observed_names != expected:
                _fail("installed dist-info exact set")
            final = os.fstat(root_fd)
            final_state = (
                final.st_dev,
                final.st_ino,
                final.st_uid,
                stat.S_IMODE(final.st_mode),
                final.st_ctime_ns,
                final.st_mtime_ns,
            )
            if (
                not stat.S_ISDIR(final.st_mode)
                or final.st_uid != os.getuid()
                or final_state != root_state
            ):
                _fail("installed dist-info root drift")
            evidence.append((root_state, tuple(sorted(observed_names))))
        return tuple(sorted(evidence))
    finally:
        for descriptor in retained:
            os.close(descriptor)


def _verify_direct_urls_absent(
    plan: InstallPlan,
    environment_fd: int,
) -> tuple[tuple[str, ...], ...]:
    direct_urls = []
    for wheel in plan.wheels:
        destination = wheel.record_destination.parent / "direct_url.json"
        direct_urls.append(
            _relative_parts(plan.target.environment, destination)
        )
    if (
        len(direct_urls) != len(plan.wheels)
        or len(set(direct_urls)) != len(direct_urls)
        or any(not item for item in direct_urls)
    ):
        _fail("installed direct_url inventory")
    for relative in direct_urls:
        parent_fd = _open_rooted_directory(environment_fd, relative[:-1])
        try:
            try:
                os.stat(
                    relative[-1],
                    dir_fd=parent_fd,
                    follow_symlinks=False,
                )
            except FileNotFoundError:
                pass
            except OSError:
                _fail("installed direct_url absence probe")
            else:
                _fail("installed direct_url forbidden")
        finally:
            os.close(parent_fd)
    return tuple(sorted(direct_urls))


def _directory_verification_state(
    value: os.stat_result,
) -> tuple[int, ...]:
    return (
        value.st_dev,
        value.st_ino,
        value.st_uid,
        stat.S_IMODE(value.st_mode),
        value.st_ctime_ns,
        value.st_mtime_ns,
    )


def verify_installed_environment(
    plan: InstallPlan,
    environment_fd: int,
) -> InstallResult:
    """Verify plan-owned static leaves, policy, and managed import trees.

    This excludes runtime origin proof and non-managed content in the prefix.
    """
    if (
        type(plan) is not InstallPlan
        or plan.contract_id != CONTRACT_ID
        or plan.plan_sha256 != _plan_sha256(plan)
        or plan.direct_url_policy != DIRECT_URL_POLICY
    ):
        _fail("installed verification plan seal")
    try:
        environment_stat = os.fstat(environment_fd)
    except OSError:
        _fail("installed verification environment fd")
    if (
        not stat.S_ISDIR(environment_stat.st_mode)
        or environment_stat.st_uid != os.getuid()
    ):
        _fail("installed verification environment identity")
    environment_state = _directory_verification_state(environment_stat)
    initial_roots = _verify_exact_dist_info_set(plan, environment_fd)
    initial_direct_urls = _verify_direct_urls_absent(plan, environment_fd)
    initial_managed = scan_managed_site_roots(plan, environment_fd)
    expected = _relative_inventory_entries(plan)
    actual: dict[str, list[str | int]] = {}
    record_map = {}
    for item in expected:
        relative = PurePosixPath(*item.relative).as_posix()
        parent_fd = _open_rooted_directory(environment_fd, item.relative[:-1])
        try:
            if item.kind == "record":
                payload = _read_verified_leaf(
                    parent_fd,
                    item.relative[-1],
                    item.sha256,
                    item.size,
                    item.mode,
                )
                _validate_installed_record(plan, item, payload)
                record_map[relative] = hashlib.sha256(payload).hexdigest()
            else:
                _verify_staged_file(
                    parent_fd,
                    item.relative[-1],
                    item.sha256,
                    item.size,
                    item.mode,
                )
        finally:
            os.close(parent_fd)
        actual[relative] = [item.sha256, item.size, item.mode]
    if len(record_map) != len(plan.wheels):
        _fail("installed RECORD map count")
    final_managed = scan_managed_site_roots(plan, environment_fd)
    final_roots = _verify_exact_dist_info_set(plan, environment_fd)
    final_direct_urls = _verify_direct_urls_absent(plan, environment_fd)
    try:
        final_environment_stat = os.fstat(environment_fd)
    except OSError:
        _fail("installed verification final environment fd")
    if (
        not stat.S_ISDIR(final_environment_stat.st_mode)
        or final_environment_stat.st_uid != os.getuid()
        or _directory_verification_state(final_environment_stat)
        != environment_state
        or final_roots != initial_roots
        or final_direct_urls != initial_direct_urls
        or final_managed != initial_managed
    ):
        _fail("installed verification policy drift")
    raw = json.dumps(
        actual,
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    record_raw = json.dumps(
        record_map,
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return InstallResult(
        contract_id=CONTRACT_ID,
        plan_sha256=plan.plan_sha256,
        environment_device=environment_stat.st_dev,
        environment_inode=environment_stat.st_ino,
        environment_uid=environment_stat.st_uid,
        wheel_count=len(plan.wheels),
        console_count=len(plan.console_scripts),
        record_count=len(record_map),
        installed_file_count=len(actual),
        installed_bytes=sum(int(item[1]) for item in actual.values()),
        relative_inventory_sha256=hashlib.sha256(raw).hexdigest(),
        installed_record_map_sha256=hashlib.sha256(record_raw).hexdigest(),
        managed_projection_sha256=final_managed.projection_sha256,
        managed_tree_sha256=final_managed.evidence_sha256,
        managed_entry_count=final_managed.entry_count,
        managed_file_bytes=final_managed.file_bytes,
        preexisting_pyc_count=plan.preexisting_pyc_count,
        generated_pyc_count=plan.generated_pyc_count,
        direct_url_created=False,
        rollback_performed=False,
        static_verified=True,
        durability_complete=False,
    )


def preflight_install(
    expected_wheels: tuple[ExpectedWheel, ...],
    target: TargetScheme,
    target_tags: frozenset[Tag],
    limits: ArchiveLimits = ArchiveLimits(),
    pyc_allowances: tuple[FrozenPycAllowance, ...] = (),
) -> InstallPlan:
    """Preflight every wheel and every destination before any mutation."""
    _target_roots(target)
    if not expected_wheels or len(expected_wheels) != len(
        {item.physical_path for item in expected_wheels}
    ):
        _fail("wheel inventory")
    allowance_map = {item.project: item for item in pyc_allowances}
    if len(allowance_map) != len(pyc_allowances):
        _fail("bytecode allowance inventory")
    wheels = tuple(
        preflight_wheel(
            expected,
            target,
            target_tags,
            limits,
            allowance_map.get(
                str(parse_wheel_filename(expected.logical_filename)[0])
            ),
        )
        for expected in expected_wheels
    )
    if len({item.project for item in wheels}) != len(wheels):
        _fail("duplicate project")
    if {item.project for item in wheels if item.preexisting_pyc_count} != set(
        allowance_map
    ):
        _fail("bytecode allowance use")
    files = tuple(file for wheel in wheels for file in wheel.files)
    consoles = tuple(
        console for wheel in wheels for console in wheel.console_scripts
    )
    generated = _generated_file_plans(wheels, target)
    direct_urls = tuple(
        wheel.record_destination.parent / "direct_url.json" for wheel in wheels
    )
    _assert_destinations(
        files,
        (),
        target.environment,
        (*(item.destination for item in generated), *direct_urls),
    )
    plan = InstallPlan(
        CONTRACT_ID,
        target,
        wheels,
        tuple(sorted(consoles, key=lambda item: str(item.destination))),
        generated,
        len(files) + len(generated),
        DIRECT_URL_POLICY,
        sum(item.preexisting_pyc_count for item in wheels),
        0,
        target_tags,
        limits,
        pyc_allowances,
        "",
    )
    return replace(plan, plan_sha256=_plan_sha256(plan))


def revalidate_plan(plan: InstallPlan) -> InstallPlan:
    """Re-read every source and reconstruct the plan without target mutation."""
    if type(plan) is not InstallPlan or plan.plan_sha256 != _plan_sha256(plan):
        _fail("install plan seal")
    fresh = preflight_install(
        tuple(wheel.expected for wheel in plan.wheels),
        plan.target,
        plan.target_tags,
        plan.limits,
        plan.pyc_allowances,
    )
    if fresh != plan:
        _fail("stale install plan")
    return fresh


def _manifest_tags(value: object) -> frozenset[Tag]:
    if (
        type(value) is not list
        or not value
        or any(type(item) is not str for item in value)
    ):
        _fail("I152 artifact tags")
    try:
        return frozenset(tag for item in value for tag in parse_tag(item))
    except ValueError:
        _fail("I152 artifact tags")


def frozen_i152_expected_wheels(repo: Path) -> tuple[ExpectedWheel, ...]:
    """Bind the frozen I152 manifest to explicit I154 logical identities."""
    i153.validate_current_receipt(repo)
    historical = i153.validate_frozen_receipt(i153.I152_ANCHOR)
    manifest_raw, manifest = i152.load_manifest(repo)
    binding = historical["manifest_binding"]
    artifacts = manifest["artifacts"]
    cache_projects = {
        name
        for name, artifact in artifacts.items()
        if Path(artifact["path"]).suffix == ".body"
    }
    if (
        len(artifacts) != 46
        or cache_projects != set(I152_CACHE_LOGICAL_FILENAMES)
        or binding["raw_sha256"] != hashlib.sha256(manifest_raw).hexdigest()
        or binding["artifact_map_sha256"] != manifest["artifact_map_sha256"]
        or binding["active_edge_map_sha256"]
        != manifest["active_edge_map_sha256"]
        or binding["selected_versions_sha256"]
        != manifest["selected_versions_sha256"]
    ):
        _fail("frozen I152 manifest binding")
    result = []
    for name, artifact in sorted(artifacts.items()):
        physical = Path(artifact["path"])
        logical = I152_CACHE_LOGICAL_FILENAMES.get(name, physical.name)
        try:
            logical_name, logical_version, _build, logical_tags = (
                parse_wheel_filename(logical)
            )
        except (TypeError, ValueError):
            _fail("I152 logical wheel filename")
        if (
            canonicalize_name(name) != logical_name
            or str(logical_version) != artifact["version"]
            or logical_tags != _manifest_tags(artifact["tags"])
        ):
            _fail("I152 logical wheel identity")
        result.append(
            ExpectedWheel(
                physical,
                logical,
                artifact["size"],
                artifact["sha256"],
            )
        )
    return tuple(result)


def frozen_i152_target_tags(repo: Path) -> frozenset[Tag]:
    """Derive tags only after binding this interpreter to I152's target."""
    _raw, manifest = i152.load_manifest(repo)
    target = manifest["target_environment"]
    observed = {
        "implementation_name": sys.implementation.name,
        "implementation_version": platform.python_version(),
        "os_name": os.name,
        "platform_machine": platform.machine(),
        "platform_python_implementation": platform.python_implementation(),
        "platform_system": platform.system(),
        "python_full_version": platform.python_version(),
        "python_version": platform.python_version()[:4],
        "sys_platform": sys.platform,
    }
    if (
        any(target.get(name) != value for name, value in observed.items())
        or sys.version_info[:2] != (3, 11)
        or importlib.util.MAGIC_NUMBER != I152_NUMPY_MAGIC
    ):
        _fail("I152 frozen target identity")
    tags = frozenset(sys_tags())
    if not tags:
        _fail("I152 frozen target tags")
    return tags


def preflight_frozen_i152(
    repo: Path,
    target: TargetScheme,
    limits: ArchiveLimits = ArchiveLimits(),
) -> InstallPlan:
    return preflight_install(
        frozen_i152_expected_wheels(repo),
        target,
        frozen_i152_target_tags(repo),
        limits,
        (I152_NUMPY_PYC_ALLOWANCE,),
    )


def _effect(hook: EffectHook | None, seam: str, path: Path) -> None:
    if hook is not None:
        hook(seam, path)


def _validate_apply_target(target: TargetScheme) -> None:
    _target_roots(target)
    try:
        environment_stat = os.lstat(target.environment)
    except OSError:
        _fail("target environment")
    if (
        not stat.S_ISDIR(environment_stat.st_mode)
        or stat.S_ISLNK(environment_stat.st_mode)
        or environment_stat.st_uid != os.getuid()
    ):
        _fail("target environment")
    for endpoint in (
        target.interpreter,
        target.purelib,
        target.platlib,
        target.scripts,
        target.headers,
    ):
        relative = endpoint.relative_to(target.environment)
        current = target.environment
        for part in relative.parts:
            current /= part
            try:
                observed = os.lstat(current)
            except FileNotFoundError:
                break
            except OSError:
                _fail("target component")
            if stat.S_ISLNK(observed.st_mode):
                _fail("target component symlink")
            if current != target.interpreter and not stat.S_ISDIR(observed.st_mode):
                _fail("target component type")
    try:
        interpreter_stat = os.lstat(target.interpreter)
    except OSError:
        _fail("target interpreter")
    if (
        not stat.S_ISREG(interpreter_stat.st_mode)
        or stat.S_ISLNK(interpreter_stat.st_mode)
        or interpreter_stat.st_uid != os.getuid()
    ):
        _fail("target interpreter")


def _verify_staged_file(
    parent_fd: int,
    basename: str,
    expected_sha256: str,
    expected_size: int,
    expected_mode: int,
    expected_identity: tuple[int, int, int, int] | None = None,
) -> os.stat_result:
    try:
        descriptor = os.open(
            basename,
            os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW,
            dir_fd=parent_fd,
        )
    except OSError:
        _fail("staged file reopen")
    try:
        observed = os.fstat(descriptor)
        observed_identity = (
            observed.st_dev,
            observed.st_ino,
            observed.st_uid,
            observed.st_nlink,
            stat.S_IMODE(observed.st_mode),
            observed.st_size,
            observed.st_ctime_ns,
            observed.st_mtime_ns,
        )
        if (
            not stat.S_ISREG(observed.st_mode)
            or observed.st_uid != os.getuid()
            or observed.st_nlink != 1
            or stat.S_IMODE(observed.st_mode) != expected_mode
            or observed.st_size != expected_size
            or (
                expected_identity is not None
                and (
                    observed.st_dev,
                    observed.st_ino,
                    observed.st_ctime_ns,
                    observed.st_mtime_ns,
                )
                != expected_identity
            )
        ):
            _fail("staged file pre-read verification")
        digest = hashlib.sha256()
        size = 0
        while chunk := os.read(
            descriptor,
            min(1024 * 1024, expected_size + 1 - size),
        ):
            digest.update(chunk)
            size += len(chunk)
            if size > expected_size:
                _fail("staged file verification bound")
        final_stat = os.fstat(descriptor)
        final_identity = (
            final_stat.st_dev,
            final_stat.st_ino,
            final_stat.st_uid,
            final_stat.st_nlink,
            stat.S_IMODE(final_stat.st_mode),
            final_stat.st_size,
            final_stat.st_ctime_ns,
            final_stat.st_mtime_ns,
        )
        if (
            observed_identity != final_identity
            or size != expected_size
            or digest.hexdigest() != expected_sha256
        ):
            _fail("staged file verification")
        return observed
    finally:
        os.close(descriptor)


def _stage_bytes(
    stage_fd: int,
    created_stage_dirs: list[_CreatedDirectory],
    target: TargetScheme,
    project: str,
    destination: Path,
    payload: bytes,
    mode: int,
) -> _StagedFile:
    relative = _relative_parts(target.environment, destination)
    if not relative:
        _fail("stage file basename")
    parent_fd = _open_rooted_directory(
        stage_fd,
        relative[:-1],
        created_stage_dirs,
    )
    try:
        descriptor = -1
        try:
            descriptor = os.open(
                relative[-1],
                os.O_WRONLY
                | os.O_CREAT
                | os.O_EXCL
                | os.O_CLOEXEC
                | os.O_NOFOLLOW,
                mode,
                dir_fd=parent_fd,
            )
            view = memoryview(payload)
            while view:
                written = os.write(descriptor, view)
                if written <= 0:
                    _fail("stage write")
                view = view[written:]
            os.fchmod(descriptor, mode)
            os.fsync(descriptor)
        finally:
            if descriptor >= 0:
                os.close(descriptor)
        os.fsync(parent_fd)
        digest = hashlib.sha256(payload).hexdigest()
        observed = _verify_staged_file(
            parent_fd,
            relative[-1],
            digest,
            len(payload),
            mode,
        )
        return _StagedFile(
            project,
            relative,
            relative,
            digest,
            len(payload),
            mode,
            observed.st_dev,
            observed.st_ino,
        )
    finally:
        os.close(parent_fd)


def _stage_archive_file(
    stage_fd: int,
    created_stage_dirs: list[_CreatedDirectory],
    target: TargetScheme,
    wheel: WheelPlan,
    archive: zipfile.ZipFile,
    planned: PlannedFile,
) -> _StagedFile:
    relative = _relative_parts(target.environment, planned.destination)
    if not relative:
        _fail("stage file basename")
    parent_fd = _open_rooted_directory(
        stage_fd,
        relative[:-1],
        created_stage_dirs,
    )
    mode = 0o755 if planned.executable else 0o644
    descriptor = -1
    input_digest = hashlib.sha256()
    output_digest = hashlib.sha256()
    input_size = 0
    output_size = 0

    def write(payload: bytes) -> None:
        nonlocal output_size
        output_digest.update(payload)
        output_size += len(payload)
        view = memoryview(payload)
        while view:
            written = os.write(descriptor, view)
            if written <= 0:
                _fail("stage write")
            view = view[written:]

    try:
        try:
            descriptor = os.open(
                relative[-1],
                os.O_WRONLY
                | os.O_CREAT
                | os.O_EXCL
                | os.O_CLOEXEC
                | os.O_NOFOLLOW,
                mode,
                dir_fd=parent_fd,
            )
            with archive.open(planned.archive_path) as source:
                if planned.rewrite_python_shebang:
                    first_line = source.readline(4097)
                    input_digest.update(first_line)
                    input_size += len(first_line)
                    if first_line.rstrip(b"\r\n") != b"#!python":
                        _fail("stale python script placeholder")
                    write(f"#!{target.interpreter}\n".encode("utf-8"))
                while chunk := source.read(1024 * 1024):
                    input_digest.update(chunk)
                    input_size += len(chunk)
                    write(chunk)
            if (
                input_size != planned.size
                or input_digest.hexdigest() != planned.sha256
            ):
                _fail("staged archive source")
            os.fchmod(descriptor, mode)
            os.fsync(descriptor)
        finally:
            if descriptor >= 0:
                os.close(descriptor)
        os.fsync(parent_fd)
        digest = output_digest.hexdigest()
        observed = _verify_staged_file(
            parent_fd,
            relative[-1],
            digest,
            output_size,
            mode,
        )
        return _StagedFile(
            wheel.project,
            relative,
            relative,
            digest,
            output_size,
            mode,
            observed.st_dev,
            observed.st_ino,
        )
    finally:
        os.close(parent_fd)


def _relative_parts(root: Path, path: Path) -> tuple[str, ...]:
    try:
        relative = path.relative_to(root)
    except ValueError:
        _fail("rooted path containment")
    if any(
        type(part) is not str
        or not part
        or part in {".", ".."}
        or "/" in part
        or "\\" in part
        or "\x00" in part
        for part in relative.parts
    ):
        _fail("rooted path component")
    return relative.parts


def _open_rooted_directory(
    root_fd: int,
    parts: tuple[str, ...],
    created: list[_CreatedDirectory] | None = None,
    effect_hook: EffectHook | None = None,
    effect_root: Path | None = None,
) -> int:
    root_stat = os.fstat(root_fd)
    try:
        current_fd = os.open(
            ".",
            os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW,
            dir_fd=root_fd,
        )
    except OSError:
        _fail("rooted directory open")
    traversed: list[str] = []

    def record_owned(part: str) -> _CreatedDirectory:
        made_stat = os.stat(
            part,
            dir_fd=current_fd,
            follow_symlinks=False,
        )
        if (
            not stat.S_ISDIR(made_stat.st_mode)
            or made_stat.st_uid != os.getuid()
            or made_stat.st_dev != root_stat.st_dev
        ):
            _fail("rooted created directory identity")
        item = _CreatedDirectory(
            tuple(traversed),
            made_stat.st_dev,
            made_stat.st_ino,
            made_stat.st_uid,
            stat.S_IMODE(made_stat.st_mode),
        )
        if item not in created:
            created.append(item)
        return item

    try:
        for part in parts:
            traversed.append(part)
            owned: _CreatedDirectory | None = None
            next_fd = -1
            try:
                next_fd = os.open(
                    part,
                    os.O_RDONLY
                    | os.O_DIRECTORY
                    | os.O_CLOEXEC
                    | os.O_NOFOLLOW,
                    dir_fd=current_fd,
                )
            except FileNotFoundError:
                if created is None:
                    _fail("rooted directory missing")
                try:
                    os.mkdir(part, 0o755, dir_fd=current_fd)
                except FileExistsError:
                    _fail("rooted directory create race")
                except BaseException:
                    try:
                        record_owned(part)
                    except BaseException:
                        pass
                    raise
                else:
                    try:
                        owned = record_owned(part)
                    except BaseException:
                        try:
                            record_owned(part)
                        except BaseException:
                            pass
                        raise
                try:
                    next_fd = os.open(
                        part,
                        os.O_RDONLY
                        | os.O_DIRECTORY
                        | os.O_CLOEXEC
                        | os.O_NOFOLLOW,
                        dir_fd=current_fd,
                    )
                except OSError:
                    _fail("rooted directory create")
            except OSError:
                _fail("rooted directory open")
            try:
                if effect_hook is not None and effect_root is not None:
                    relative = "/".join(traversed)
                    _effect(
                        effect_hook,
                        f"after_destination_parent_open:{relative}",
                        effect_root.joinpath(*traversed),
                    )
                observed = os.fstat(next_fd)
            except BaseException:
                if next_fd >= 0:
                    os.close(next_fd)
                    next_fd = -1
                raise
            if (
                not stat.S_ISDIR(observed.st_mode)
                or observed.st_uid != os.getuid()
                or observed.st_dev != root_stat.st_dev
                or (
                    owned is not None
                    and (observed.st_dev, observed.st_ino)
                    != (owned.device, owned.inode)
                )
            ):
                os.close(next_fd)
                next_fd = -1
                _fail("rooted directory identity")
            if owned is not None:
                try:
                    os.fchmod(next_fd, 0o755)
                except BaseException:
                    try:
                        after_fchmod = os.fstat(next_fd)
                    except BaseException:
                        after_fchmod = None
                    if (
                        after_fchmod is not None
                        and (after_fchmod.st_dev, after_fchmod.st_ino)
                        == (owned.device, owned.inode)
                        and after_fchmod.st_uid == owned.uid
                        and stat.S_IMODE(after_fchmod.st_mode)
                        in {owned.mode, 0o755}
                    ):
                        refreshed_mode = stat.S_IMODE(after_fchmod.st_mode)
                        updated = _CreatedDirectory(
                            owned.relative,
                            owned.device,
                            owned.inode,
                            owned.uid,
                            refreshed_mode,
                        )
                        created[created.index(owned)] = updated
                    os.close(next_fd)
                    next_fd = -1
                    raise
                try:
                    final_stat = os.fstat(next_fd)
                except BaseException:
                    os.close(next_fd)
                    next_fd = -1
                    raise
                if (
                    (final_stat.st_dev, final_stat.st_ino)
                    != (owned.device, owned.inode)
                    or final_stat.st_uid != owned.uid
                    or stat.S_IMODE(final_stat.st_mode) != 0o755
                ):
                    os.close(next_fd)
                    next_fd = -1
                    _fail("rooted created directory mode")
                updated = _CreatedDirectory(
                    owned.relative,
                    owned.device,
                    owned.inode,
                    owned.uid,
                    0o755,
                )
                created[created.index(owned)] = updated
                owned = updated
                try:
                    os.fsync(next_fd)
                    os.fsync(current_fd)
                except BaseException:
                    os.close(next_fd)
                    next_fd = -1
                    raise
            os.close(current_fd)
            current_fd = next_fd
            next_fd = -1
        return current_fd
    except BaseException:
        os.close(current_fd)
        raise


def _ensure_destination_parents(
    destination_relative: tuple[str, ...],
    environment: Path,
    environment_fd: int,
    created: list[_CreatedDirectory],
    effect_hook: EffectHook | None,
) -> None:
    if not destination_relative:
        _fail("destination basename")
    descriptor = _open_rooted_directory(
        environment_fd,
        destination_relative[:-1],
        created,
        effect_hook,
        environment,
    )
    os.close(descriptor)


def _publish_staged_file(
    item: _StagedFile,
    stage_fd: int,
    environment_fd: int,
    pending: list[_PendingPublication],
    effect_hook: EffectHook | None,
    destination: Path,
) -> tuple[_PublishedFile, _PendingPublication]:
    source_parts = item.stage_relative
    target_parts = item.destination_relative
    if not source_parts or not target_parts:
        _fail("publish basename")
    source_parent_fd = _open_rooted_directory(stage_fd, source_parts[:-1])
    try:
        source_stat = os.stat(
            source_parts[-1],
            dir_fd=source_parent_fd,
            follow_symlinks=False,
        )
        if (source_stat.st_dev, source_stat.st_ino) != (item.device, item.inode):
            _fail("staged publish identity")
        target_parent_fd = _open_rooted_directory(
            environment_fd,
            target_parts[:-1],
        )
        try:
            target_parent_stat = os.fstat(target_parent_fd)
            try:
                os.stat(
                    target_parts[-1],
                    dir_fd=target_parent_fd,
                    follow_symlinks=False,
                )
            except FileNotFoundError:
                pass
            except OSError:
                _fail("publish target absence")
            else:
                _fail("publish target preexisting")
            reservation = _PendingPublication(
                target_parts,
                source_stat.st_dev,
                source_stat.st_ino,
                target_parent_stat.st_dev,
                target_parent_stat.st_ino,
            )
            pending.append(reservation)
            os.link(
                source_parts[-1],
                target_parts[-1],
                src_dir_fd=source_parent_fd,
                dst_dir_fd=target_parent_fd,
                follow_symlinks=False,
            )
            _effect(effect_hook, "after_link_before_return", destination)
            observed = os.stat(
                target_parts[-1],
                dir_fd=target_parent_fd,
                follow_symlinks=False,
            )
            if (
                not stat.S_ISREG(observed.st_mode)
                or (observed.st_dev, observed.st_ino)
                != (item.device, item.inode)
            ):
                _fail("published file identity")
            os.fsync(target_parent_fd)
            _effect(effect_hook, "after_target_parent_fsync", destination)
        finally:
            os.close(target_parent_fd)
    finally:
        os.close(source_parent_fd)
    return (
        _PublishedFile(
            target_parts,
            observed.st_dev,
            observed.st_ino,
            observed.st_ctime_ns,
            observed.st_mtime_ns,
        ),
        reservation,
    )


def _rollback_pending(
    item: _PendingPublication,
    environment_fd: int,
) -> RollbackOutcome:
    parent_fd = _open_rooted_directory(environment_fd, item.relative[:-1])
    try:
        parent_stat = os.fstat(parent_fd)
        if (parent_stat.st_dev, parent_stat.st_ino) != (
            item.parent_device,
            item.parent_inode,
        ):
            _fail("pending target parent identity")
        try:
            candidate = os.stat(
                item.relative[-1],
                dir_fd=parent_fd,
                follow_symlinks=False,
            )
        except FileNotFoundError:
            return "absent"
        if (candidate.st_dev, candidate.st_ino) == (
            item.source_device,
            item.source_inode,
        ):
            try:
                os.unlink(item.relative[-1], dir_fd=parent_fd)
            except BaseException as unlink_error:
                try:
                    after = os.stat(
                        item.relative[-1],
                        dir_fd=parent_fd,
                        follow_symlinks=False,
                    )
                except FileNotFoundError:
                    try:
                        os.fsync(parent_fd)
                    except BaseException as fsync_error:
                        raise I154WheelInstallError(
                            "i154 pending unlink after-effect fsync failed: "
                            f"{fsync_error}"
                        ) from unlink_error
                    raise unlink_error
                except BaseException as probe_error:
                    raise I154WheelInstallError(
                        "i154 pending unlink failure probe failed: "
                        f"{probe_error}"
                    ) from unlink_error
                if (after.st_dev, after.st_ino) != (
                    item.source_device,
                    item.source_inode,
                ):
                    raise I154WheelInstallError(
                        "i154 pending unlink replacement preserved"
                    ) from unlink_error
                raise unlink_error
            os.fsync(parent_fd)
            return "exact_removed"
        return "replacement_preserved"
    finally:
        os.close(parent_fd)


def _freeze_published_file(
    item: _StagedFile,
    published: _PublishedFile,
    environment_fd: int,
) -> _PublishedFile:
    parent_fd = _open_rooted_directory(
        environment_fd,
        published.relative[:-1],
    )
    try:
        observed = os.stat(
            published.relative[-1],
            dir_fd=parent_fd,
            follow_symlinks=False,
        )
    finally:
        os.close(parent_fd)
    if (
        not stat.S_ISREG(observed.st_mode)
        or observed.st_uid != os.getuid()
        or observed.st_nlink != 1
        or stat.S_IMODE(observed.st_mode) != item.mode
        or observed.st_size != item.size
        or (observed.st_dev, observed.st_ino) != (item.device, item.inode)
    ):
        _fail("published post-unlink identity")
    return _PublishedFile(
        published.relative,
        observed.st_dev,
        observed.st_ino,
        observed.st_ctime_ns,
        observed.st_mtime_ns,
    )


def _verify_published_file(
    item: _StagedFile,
    published: _PublishedFile,
    environment_fd: int,
) -> None:
    if item.destination_relative != published.relative:
        _fail("published relative identity")
    parent_fd = _open_rooted_directory(
        environment_fd,
        item.destination_relative[:-1],
    )
    try:
        observed = _verify_staged_file(
            parent_fd,
            item.destination_relative[-1],
            item.sha256,
            item.size,
            item.mode,
            (
                published.device,
                published.inode,
                published.ctime_ns,
                published.mtime_ns,
            ),
        )
        if (observed.st_dev, observed.st_ino) != (item.device, item.inode):
            _fail("published staged identity")
    finally:
        os.close(parent_fd)


def _rollback_published(
    item: _PublishedFile,
    environment_fd: int,
) -> RollbackOutcome:
    parent_fd = _open_rooted_directory(
        environment_fd,
        item.relative[:-1],
    )
    try:
        try:
            observed = os.stat(
                item.relative[-1],
                dir_fd=parent_fd,
                follow_symlinks=False,
            )
        except FileNotFoundError:
            return "absent"
        if (
            observed.st_dev,
            observed.st_ino,
            observed.st_ctime_ns,
            observed.st_mtime_ns,
        ) == (
            item.device,
            item.inode,
            item.ctime_ns,
            item.mtime_ns,
        ):
            try:
                os.unlink(item.relative[-1], dir_fd=parent_fd)
            except BaseException as unlink_error:
                try:
                    after = os.stat(
                        item.relative[-1],
                        dir_fd=parent_fd,
                        follow_symlinks=False,
                    )
                except FileNotFoundError:
                    try:
                        os.fsync(parent_fd)
                    except BaseException as fsync_error:
                        raise I154WheelInstallError(
                            "i154 published unlink after-effect fsync failed: "
                            f"{fsync_error}"
                        ) from unlink_error
                    raise unlink_error
                except BaseException as probe_error:
                    raise I154WheelInstallError(
                        "i154 published unlink failure probe failed: "
                        f"{probe_error}"
                    ) from unlink_error
                if (
                    after.st_dev,
                    after.st_ino,
                    after.st_ctime_ns,
                    after.st_mtime_ns,
                ) != (
                    item.device,
                    item.inode,
                    item.ctime_ns,
                    item.mtime_ns,
                ):
                    raise I154WheelInstallError(
                        "i154 published unlink replacement preserved"
                    ) from unlink_error
                raise unlink_error
            os.fsync(parent_fd)
            return "exact_removed"
        return "replacement_preserved"
    finally:
        os.close(parent_fd)


def _rollback_created_directory(
    item: _CreatedDirectory,
    environment_fd: int,
) -> RollbackOutcome:
    parent_fd = _open_rooted_directory(environment_fd, item.relative[:-1])
    child_fd = -1
    try:
        try:
            observed = os.stat(
                item.relative[-1],
                dir_fd=parent_fd,
                follow_symlinks=False,
            )
        except FileNotFoundError:
            return "absent"
        if not (
            stat.S_ISDIR(observed.st_mode)
            and (observed.st_dev, observed.st_ino) == (item.device, item.inode)
            and observed.st_uid == item.uid
            and stat.S_IMODE(observed.st_mode) == item.mode
        ):
            return "replacement_preserved"
        try:
            child_fd = os.open(
                item.relative[-1],
                os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW,
                dir_fd=parent_fd,
            )
        except OSError:
            return "replacement_preserved"
        bound = os.fstat(child_fd)
        if not (
            stat.S_ISDIR(bound.st_mode)
            and (bound.st_dev, bound.st_ino) == (item.device, item.inode)
            and bound.st_uid == item.uid
            and stat.S_IMODE(bound.st_mode) == item.mode
        ):
            return "replacement_preserved"
        try:
            with os.scandir(child_fd) as entries:
                if next(entries, None) is not None:
                    return "replacement_preserved"
        except OSError:
            return "replacement_preserved"
        stable = os.fstat(child_fd)
        if (
            stable.st_dev,
            stable.st_ino,
            stable.st_uid,
            stat.S_IMODE(stable.st_mode),
        ) != (
            item.device,
            item.inode,
            item.uid,
            item.mode,
        ):
            return "replacement_preserved"
        final = os.stat(
            item.relative[-1],
            dir_fd=parent_fd,
            follow_symlinks=False,
        )
        if (
            final.st_dev,
            final.st_ino,
            final.st_uid,
            stat.S_IMODE(final.st_mode),
            final.st_ctime_ns,
            final.st_mtime_ns,
        ) != (
            stable.st_dev,
            stable.st_ino,
            stable.st_uid,
            stat.S_IMODE(stable.st_mode),
            stable.st_ctime_ns,
            stable.st_mtime_ns,
        ):
            return "replacement_preserved"
        try:
            os.rmdir(item.relative[-1], dir_fd=parent_fd)
        except BaseException as rmdir_error:
            try:
                after = os.stat(
                    item.relative[-1],
                    dir_fd=parent_fd,
                    follow_symlinks=False,
                )
            except FileNotFoundError:
                try:
                    os.fsync(parent_fd)
                except BaseException as fsync_error:
                    raise I154WheelInstallError(
                        "i154 directory rmdir after-effect fsync failed: "
                        f"{fsync_error}"
                    ) from rmdir_error
                raise rmdir_error
            except BaseException as probe_error:
                raise I154WheelInstallError(
                    "i154 directory rmdir failure probe failed: "
                    f"{probe_error}"
                ) from rmdir_error
            if (
                not stat.S_ISDIR(after.st_mode)
                or (after.st_dev, after.st_ino)
                != (item.device, item.inode)
                or after.st_uid != item.uid
                or stat.S_IMODE(after.st_mode) != item.mode
            ):
                raise I154WheelInstallError(
                    "i154 directory rmdir replacement preserved"
                ) from rmdir_error
            raise rmdir_error
        os.fsync(parent_fd)
        return "exact_removed"
    finally:
        if child_fd >= 0:
            os.close(child_fd)
        os.close(parent_fd)


def _open_environment_fd(target: TargetScheme) -> int:
    try:
        descriptor = os.open(
            target.environment,
            os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW,
        )
    except OSError:
        _fail("target environment fd")
    observed = os.fstat(descriptor)
    if not stat.S_ISDIR(observed.st_mode) or observed.st_uid != os.getuid():
        os.close(descriptor)
        _fail("target environment fd")
    return descriptor


def _new_stage_reservation(environment: Path) -> _StageReservation:
    name = f".i154-stage-{secrets.token_hex(16)}"
    return _StageReservation(name, environment / name)


def _reserve_stage(
    reservation: _StageReservation,
    environment_fd: int,
) -> int:
    name = reservation.name
    try:
        os.stat(name, dir_fd=environment_fd, follow_symlinks=False)
    except FileNotFoundError:
        pass
    except OSError:
        _fail("stage name preflight")
    else:
        _fail("stage name collision")
    try:
        os.mkdir(name, 0o700, dir_fd=environment_fd)
    except BaseException as error:
        if not isinstance(error, FileExistsError):
            reservation.cleanup_probe = True
            try:
                observed = os.stat(
                    name,
                    dir_fd=environment_fd,
                    follow_symlinks=False,
                )
            except OSError:
                pass
            else:
                if (
                    stat.S_ISDIR(observed.st_mode)
                    and observed.st_uid == os.getuid()
                ):
                    reservation.created = True
                    reservation.device = observed.st_dev
                    reservation.inode = observed.st_ino
        raise
    reservation.created = True
    reservation.cleanup_probe = True
    try:
        stage_fd = os.open(
            name,
            os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW,
            dir_fd=environment_fd,
        )
    except BaseException:
        observed = os.stat(name, dir_fd=environment_fd, follow_symlinks=False)
        reservation.device = observed.st_dev
        reservation.inode = observed.st_ino
        raise
    reservation.stage_fd = stage_fd
    try:
        observed = os.fstat(stage_fd)
        if (
            not stat.S_ISDIR(observed.st_mode)
            or observed.st_uid != os.getuid()
            or observed.st_dev != os.fstat(environment_fd).st_dev
        ):
            _fail("stage directory identity")
        reservation.device = observed.st_dev
        reservation.inode = observed.st_ino
        os.fchmod(stage_fd, 0o700)
        final_stat = os.fstat(stage_fd)
        if (
            (final_stat.st_dev, final_stat.st_ino)
            != (reservation.device, reservation.inode)
            or stat.S_IMODE(final_stat.st_mode) != 0o700
        ):
            _fail("stage directory final identity")
        os.fsync(stage_fd)
        os.fsync(environment_fd)
    except BaseException:
        raise
    return stage_fd


def _cleanup_stage_reservation(
    reservation: _StageReservation | None,
    environment_fd: int,
) -> None:
    if reservation is None or not reservation.cleanup_probe:
        return
    observed = None
    try:
        observed = os.stat(
            reservation.name,
            dir_fd=environment_fd,
            follow_symlinks=False,
        )
    except FileNotFoundError:
        pass
    if observed is None and reservation.device < 0:
        reservation.created = False
        reservation.cleanup_probe = False
        return
    expected_at_name = bool(
        observed is not None
        and stat.S_ISDIR(observed.st_mode)
        and observed.st_uid == os.getuid()
        and (
            reservation.device < 0
            or (
                observed.st_dev == reservation.device
                and observed.st_ino == reservation.inode
            )
        )
    )
    if not expected_at_name and reservation.device >= 0:
        matches = []
        count = 0
        with os.scandir(environment_fd) as entries:
            for entry in entries:
                count += 1
                if count > MAX_STAGE_RECOVERY_ENTRIES:
                    _fail("stage rollback scan limit")
                try:
                    candidate = entry.stat(follow_symlinks=False)
                except FileNotFoundError:
                    continue
                if (
                    stat.S_ISDIR(candidate.st_mode)
                    and candidate.st_dev == reservation.device
                    and candidate.st_ino == reservation.inode
                ):
                    matches.append(entry.name)
                    if len(matches) > 1:
                        _fail("stage rollback multiple inode matches")
        if len(matches) != 1 or reservation.stage_fd < 0:
            _fail("stage rollback inode recovery")
        durability = _CleanupDurabilityErrors()
        try:
            _cleanup_stage_tree(
                reservation.stage_fd,
                errors=durability,
                reservation=reservation,
            )
        finally:
            _close_stage_fd(reservation)
        _remove_stage_root(
            reservation,
            environment_fd,
            matches[0],
            durability,
        )
        _raise_cleanup_durability(durability)
        return
    if not expected_at_name:
        _fail("stage cleanup ownership")
    if reservation.device < 0:
        reservation.device = observed.st_dev
        reservation.inode = observed.st_ino
    if reservation.stage_fd < 0:
        reservation.stage_fd = os.open(
            reservation.name,
            os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW,
            dir_fd=environment_fd,
        )
    durability = _CleanupDurabilityErrors()
    try:
        bound = os.fstat(reservation.stage_fd)
        if (bound.st_dev, bound.st_ino) != (
            reservation.device,
            reservation.inode,
        ):
            _fail("stage cleanup fd identity")
        _cleanup_stage_tree(
            reservation.stage_fd,
            errors=durability,
            reservation=reservation,
        )
    finally:
        _close_stage_fd(reservation)
    _remove_stage_root(
        reservation,
        environment_fd,
        reservation.name,
        durability,
    )
    _raise_cleanup_durability(durability)


def _close_stage_fd(reservation: _StageReservation | None) -> None:
    if reservation is not None and reservation.stage_fd >= 0:
        descriptor = reservation.stage_fd
        try:
            os.close(descriptor)
        except BaseException:
            try:
                os.fstat(descriptor)
            except OSError as probe_error:
                if probe_error.errno == errno.EBADF:
                    reservation.stage_fd = -1
            raise
        reservation.stage_fd = -1


def _close_resources(
    source_files: dict[str, io.BufferedReader],
    reservation: _StageReservation | None,
    environment_fd: int,
) -> tuple[int, tuple[str, ...]]:
    errors = []
    count = 0

    def record(label: str, error: BaseException) -> None:
        nonlocal count
        count += 1
        if len(errors) < MAX_RESOURCE_CLOSE_ERRORS:
            errors.append(f"{label}:{type(error).__name__}:{error}"[:240])

    def record_unreleased(label: str) -> None:
        nonlocal count
        count += 1
        if len(errors) < MAX_RESOURCE_CLOSE_ERRORS:
            errors.append(f"{label}:unreleased")

    def probe_closed(label: str, descriptor: int) -> bool | None:
        try:
            os.fstat(descriptor)
        except OSError as probe_error:
            if probe_error.errno == errno.EBADF:
                return True
            record(f"{label}:probe", probe_error)
            return None
        return False

    def close_descriptor(label: str, descriptor: int) -> bool:
        try:
            os.close(descriptor)
            return True
        except BaseException as error:
            record(label, error)
        closed = probe_closed(label, descriptor)
        if closed is True:
            return True
        if closed is None:
            record_unreleased(label)
            return False
        try:
            os.close(descriptor)
            return True
        except BaseException as retry_error:
            record(f"{label}:retry", retry_error)
        if probe_closed(f"{label}:retry", descriptor) is True:
            return True
        record_unreleased(label)
        return False

    for project, source in source_files.items():
        try:
            source.close()
        except BaseException as error:
            record(f"source:{project}", error)
            if not source.closed:
                try:
                    source.close()
                except BaseException as retry_error:
                    record(f"source:{project}:retry", retry_error)
                if not source.closed:
                    record_unreleased(f"source:{project}")
    if reservation is not None:
        remaining_child_fds = []
        for child_fd in reservation.unreleased_child_fds:
            if not close_descriptor("stage-child", child_fd):
                remaining_child_fds.append(child_fd)
        reservation.unreleased_child_fds = remaining_child_fds
    if reservation is not None and reservation.stage_fd >= 0:
        stage_fd = reservation.stage_fd
        if close_descriptor("stage", stage_fd):
            reservation.stage_fd = -1
    if environment_fd >= 0:
        close_descriptor("environment", environment_fd)
    return count, tuple(errors)


def _record_cleanup_error(
    errors: _CleanupDurabilityErrors,
    operation: str,
    error: BaseException,
) -> None:
    errors.count += 1
    if len(errors.details) < MAX_STAGE_CLEANUP_ERRORS:
        detail = f"{operation}:{type(error).__name__}:{error}"
        errors.details.append(detail[:240])


def _raise_cleanup_durability(errors: _CleanupDurabilityErrors) -> None:
    if errors.count:
        details = " | ".join(errors.details)
        _fail(f"stage cleanup durability count={errors.count}: {details}")


def _remove_stage_root(
    reservation: _StageReservation,
    environment_fd: int,
    name: str,
    errors: _CleanupDurabilityErrors,
) -> None:
    try:
        os.rmdir(name, dir_fd=environment_fd)
    except BaseException as error:
        _record_cleanup_error(errors, f"stage-root-rmdir:{name}", error)
        return
    reservation.created = False
    reservation.cleanup_probe = False
    try:
        os.fsync(environment_fd)
    except BaseException as error:
        _record_cleanup_error(errors, "stage-root-parent-fsync", error)


def _directory_cleanup_state(value: os.stat_result) -> tuple[int, ...]:
    return (
        value.st_dev,
        value.st_ino,
        value.st_uid,
        value.st_mode,
        value.st_ctime_ns,
        value.st_mtime_ns,
    )


def _quarantine_stage_identity(
    reservation: _StageReservation | None,
    value: os.stat_result,
) -> None:
    if reservation is None:
        return
    identity = value.st_dev, value.st_ino
    if identity in reservation.quarantined:
        return
    if len(reservation.quarantined) >= MAX_STAGE_QUARANTINE_IDENTITIES:
        reservation.quarantine_saturated = True
        return
    reservation.quarantined.append(identity)


def _close_stage_child_fd(
    descriptor: int,
    name: str,
    errors: _CleanupDurabilityErrors,
    reservation: _StageReservation | None,
) -> None:
    try:
        os.close(descriptor)
        return
    except BaseException as close_error:
        _record_cleanup_error(
            errors,
            f"stage-child-close:{name}",
            close_error,
        )
    try:
        os.fstat(descriptor)
    except OSError as probe_error:
        if probe_error.errno == errno.EBADF:
            return
        _record_cleanup_error(
            errors,
            f"stage-child-close-probe:{name}",
            probe_error,
        )
    if (
        reservation is not None
        and descriptor not in reservation.unreleased_child_fds
    ):
        reservation.unreleased_child_fds.append(descriptor)


def _cleanup_stage_tree(
    directory_fd: int,
    depth: int = 0,
    budget: dict[str, int] | None = None,
    errors: _CleanupDurabilityErrors | None = None,
    reservation: _StageReservation | None = None,
) -> None:
    if errors is None:
        errors = _CleanupDurabilityErrors()
    if depth > MAX_STAGE_CLEANUP_DEPTH:
        _record_cleanup_error(
            errors,
            "stage-depth-limit",
            I154WheelInstallError("stage cleanup depth limit"),
        )
        return
    if budget is None:
        budget = {"entries": 0, "bytes": 0}
    try:
        entries_context = os.scandir(directory_fd)
    except BaseException as error:
        _record_cleanup_error(errors, "stage-scandir", error)
        return
    with entries_context as entries:
        for entry in entries:
            budget["entries"] += 1
            if budget["entries"] > MAX_STAGE_CLEANUP_ENTRIES:
                _record_cleanup_error(
                    errors,
                    "stage-entry-limit",
                    I154WheelInstallError("stage cleanup entry limit"),
                )
                return
            try:
                observed = entry.stat(follow_symlinks=False)
            except BaseException as error:
                _record_cleanup_error(
                    errors,
                    f"stage-entry-stat:{entry.name}",
                    error,
                )
                continue
            identity = observed.st_dev, observed.st_ino
            if reservation is not None and (
                reservation.quarantine_saturated
                or identity in reservation.quarantined
            ):
                _record_cleanup_error(
                    errors,
                    f"stage-quarantine-preserved:{entry.name}",
                    I154WheelInstallError("quarantined stage identity"),
                )
                continue
            budget["bytes"] += observed.st_size
            if budget["bytes"] > MAX_STAGE_CLEANUP_BYTES:
                _record_cleanup_error(
                    errors,
                    "stage-byte-limit",
                    I154WheelInstallError("stage cleanup byte limit"),
                )
                return
            if stat.S_ISDIR(observed.st_mode):
                child_fd = -1
                try:
                    child_fd = os.open(
                        entry.name,
                        os.O_RDONLY
                        | os.O_DIRECTORY
                        | os.O_CLOEXEC
                        | os.O_NOFOLLOW,
                        dir_fd=directory_fd,
                    )
                except BaseException as error:
                    _record_cleanup_error(
                        errors,
                        f"stage-child-open:{entry.name}",
                        error,
                    )
                    continue
                try:
                    child_stat = os.fstat(child_fd)
                    if (
                        not stat.S_ISDIR(child_stat.st_mode)
                        or (child_stat.st_dev, child_stat.st_ino)
                        != (observed.st_dev, observed.st_ino)
                    ):
                        _record_cleanup_error(
                            errors,
                            f"stage-child-identity:{entry.name}",
                            I154WheelInstallError("directory identity"),
                        )
                        continue
                    _cleanup_stage_tree(
                        child_fd,
                        depth + 1,
                        budget,
                        errors,
                        reservation,
                    )
                    try:
                        stable = os.fstat(child_fd)
                        final_stat = os.stat(
                            entry.name,
                            dir_fd=directory_fd,
                            follow_symlinks=False,
                        )
                    except BaseException as error:
                        _record_cleanup_error(
                            errors,
                            f"stage-child-final-stat:{entry.name}",
                            error,
                        )
                        continue
                    if (
                        not stat.S_ISDIR(stable.st_mode)
                        or _directory_cleanup_state(stable)
                        != _directory_cleanup_state(final_stat)
                    ):
                        _record_cleanup_error(
                            errors,
                            f"stage-child-swap:{entry.name}",
                            I154WheelInstallError("directory swap"),
                        )
                        continue
                    try:
                        os.rmdir(entry.name, dir_fd=directory_fd)
                    except BaseException as rmdir_error:
                        try:
                            after = os.stat(
                                entry.name,
                                dir_fd=directory_fd,
                                follow_symlinks=False,
                            )
                        except FileNotFoundError:
                            _record_cleanup_error(
                                errors,
                                f"stage-child-rmdir:{entry.name}",
                                rmdir_error,
                            )
                            try:
                                os.fsync(directory_fd)
                            except BaseException as fsync_error:
                                _record_cleanup_error(
                                    errors,
                                    "stage-child-parent-fsync:"
                                    f"{entry.name}",
                                    fsync_error,
                                )
                            continue
                        except BaseException as probe_error:
                            _record_cleanup_error(
                                errors,
                                f"stage-child-rmdir-probe:{entry.name}",
                                probe_error,
                            )
                            continue
                        if (
                            stat.S_ISDIR(after.st_mode)
                            and _directory_cleanup_state(after)
                            == _directory_cleanup_state(stable)
                        ):
                            _record_cleanup_error(
                                errors,
                                f"stage-child-rmdir:{entry.name}",
                                rmdir_error,
                            )
                            continue
                        _quarantine_stage_identity(reservation, stable)
                        _quarantine_stage_identity(reservation, after)
                        _record_cleanup_error(
                            errors,
                            "stage-child-rmdir-replacement:"
                            f"{entry.name}",
                            I154WheelInstallError(
                                "replacement preserved after "
                                f"{rmdir_error}"
                            ),
                        )
                        continue
                    try:
                        os.fsync(directory_fd)
                    except BaseException as error:
                        _record_cleanup_error(
                            errors,
                            f"stage-child-parent-fsync:{entry.name}",
                            error,
                        )
                finally:
                    _close_stage_child_fd(
                        child_fd,
                        entry.name,
                        errors,
                        reservation,
                    )
            elif stat.S_ISREG(observed.st_mode) or stat.S_ISLNK(
                observed.st_mode
            ):
                try:
                    os.unlink(entry.name, dir_fd=directory_fd)
                except BaseException as error:
                    _record_cleanup_error(
                        errors,
                        f"stage-entry-unlink:{entry.name}",
                        error,
                    )
                    continue
                try:
                    os.fsync(directory_fd)
                except BaseException as error:
                    _record_cleanup_error(
                        errors,
                        f"stage-entry-parent-fsync:{entry.name}",
                        error,
                    )
            else:
                _record_cleanup_error(
                    errors,
                    f"stage-special-entry:{entry.name}",
                    I154WheelInstallError("special entry"),
                )


def apply_install_plan(
    plan: InstallPlan,
    effect_hook: EffectHook | None = None,
) -> InstallResult:
    """Apply a preflighted plan; intended for synthetic transaction tests only."""
    fresh = revalidate_plan(plan)
    _validate_apply_target(fresh.target)
    source_files: dict[str, io.BufferedReader] = {}
    environment_fd = -1
    reservation: _StageReservation | None = None
    stage = fresh.target.environment / ".i154-stage-unreserved"
    staged: list[_StagedFile] = []
    created_stage_directories: list[_CreatedDirectory] = []
    published: list[_PublishedFile] = []
    pending_publications: list[_PendingPublication] = []
    created_directories: list[_CreatedDirectory] = []
    try:
        environment_fd = _open_environment_fd(fresh.target)
        for index, wheel in enumerate(fresh.wheels):
            _effect(
                effect_hook,
                f"before_source_open:{index}",
                wheel.expected.physical_path,
            )
            descriptor = os.open(
                wheel.expected.physical_path,
                os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW,
            )
            try:
                source = os.fdopen(descriptor, "rb")
            except BaseException:
                os.close(descriptor)
                raise
            source_files[wheel.project] = source
            size, digest = _sha256_source(source)
            if size != wheel.expected.size or digest != wheel.expected.sha256:
                _fail("apply wheel bytes")
            _effect(
                effect_hook,
                f"after_source_open:{index}",
                wheel.expected.physical_path,
            )
        _effect(effect_hook, "before_stage_directory", fresh.target.environment)
        reservation = _new_stage_reservation(fresh.target.environment)
        stage = reservation.path
        _reserve_stage(reservation, environment_fd)
        _effect(effect_hook, "after_stage_directory", stage)
        for wheel in fresh.wheels:
            source = source_files[wheel.project]
            source.seek(0)
            with zipfile.ZipFile(source) as archive:
                for planned in wheel.files:
                    if planned.archive_path == wheel.record_path:
                        continue
                    _effect(effect_hook, "before_stage_archive", planned.destination)
                    staged.append(
                        _stage_archive_file(
                            reservation.stage_fd,
                            created_stage_directories,
                            fresh.target,
                            wheel,
                            archive,
                            planned,
                        )
                    )
                    _effect(effect_hook, "after_stage_archive", planned.destination)
        for generated in fresh.generated_files:
            _effect(effect_hook, "before_stage_generated", generated.destination)
            staged.append(
                _stage_bytes(
                    reservation.stage_fd,
                    created_stage_directories,
                    fresh.target,
                    generated.project,
                    generated.destination,
                    generated.payload,
                    generated.mode,
                )
            )
            _effect(effect_hook, "after_stage_generated", generated.destination)
        for index, item in enumerate(
            sorted(staged, key=lambda entry: entry.destination_relative)
        ):
            destination = fresh.target.environment.joinpath(
                *item.destination_relative
            )
            _ensure_destination_parents(
                item.destination_relative,
                fresh.target.environment,
                environment_fd,
                created_directories,
                effect_hook,
            )
            _effect(effect_hook, f"before_publish:{index}", destination)
            published_candidate, pending_item = _publish_staged_file(
                item,
                reservation.stage_fd,
                environment_fd,
                pending_publications,
                effect_hook,
                destination,
            )
            _effect(effect_hook, "after_return_before_append", destination)
            published.append(published_candidate)
            _effect(effect_hook, f"after_publish:{index}", destination)
            staged_parts = item.stage_relative
            staged_parent_fd = _open_rooted_directory(
                reservation.stage_fd,
                staged_parts[:-1],
            )
            try:
                staged_stat = os.stat(
                    staged_parts[-1],
                    dir_fd=staged_parent_fd,
                    follow_symlinks=False,
                )
                if (staged_stat.st_dev, staged_stat.st_ino) != (
                    item.device,
                    item.inode,
                ):
                    _fail("staged unlink identity")
                os.unlink(staged_parts[-1], dir_fd=staged_parent_fd)
                os.fsync(staged_parent_fd)
                _effect(effect_hook, "after_stage_parent_fsync", destination)
            finally:
                os.close(staged_parent_fd)
            _effect(
                effect_hook,
                "after_stage_unlink_before_freeze",
                destination,
            )
            published[-1] = _freeze_published_file(
                item,
                published[-1],
                environment_fd,
            )
            _effect(
                effect_hook,
                "after_freeze_before_pending_commit",
                destination,
            )
            pending_publications.remove(pending_item)
        _effect(effect_hook, "before_finalize", stage)
        published_by_relative = {item.relative: item for item in published}
        for index, item in enumerate(staged):
            destination = fresh.target.environment.joinpath(
                *item.destination_relative
            )
            _verify_published_file(
                item,
                published_by_relative[item.destination_relative],
                environment_fd,
            )
            _effect(
                effect_hook,
                f"after_finalize_item:{index}",
                destination,
            )
        _effect(effect_hook, "before_stage_cleanup", stage)
        _cleanup_stage_reservation(reservation, environment_fd)
        _effect(effect_hook, "after_stage_cleanup", fresh.target.environment)
        result = verify_installed_environment(fresh, environment_fd)
        if (
            type(result) is not InstallResult
            or result.static_verified is not True
            or result.durability_complete is not False
        ):
            _fail("installed verification result")
        return replace(result, durability_complete=True)
    except BaseException as original_error:
        rollback_errors = []
        preserved = []
        for pending_item in reversed(pending_publications):
            try:
                outcome = _rollback_pending(pending_item, environment_fd)
            except BaseException as rollback_error:
                rollback_errors.append(
                    f"pending:{'/'.join(pending_item.relative)}:{rollback_error}"
                )
            else:
                if outcome == "replacement_preserved":
                    preserved.append(
                        f"pending:{'/'.join(pending_item.relative)}"
                    )
        pending_publications.clear()
        for published_file in reversed(published):
            try:
                outcome = _rollback_published(published_file, environment_fd)
            except BaseException as rollback_error:
                rollback_errors.append(
                    "published:"
                    f"{'/'.join(published_file.relative)}:{rollback_error}"
                )
            else:
                if outcome == "replacement_preserved":
                    preserved.append(
                        f"published:{'/'.join(published_file.relative)}"
                    )
        for directory in reversed(created_directories):
            try:
                outcome = _rollback_created_directory(
                    directory,
                    environment_fd,
                )
            except BaseException as rollback_error:
                rollback_errors.append(
                    f"directory:{'/'.join(directory.relative)}:{rollback_error}"
                )
            else:
                if outcome == "replacement_preserved":
                    preserved.append(
                        f"directory:{'/'.join(directory.relative)}"
                    )
        if environment_fd >= 0:
            try:
                _cleanup_stage_reservation(reservation, environment_fd)
            except BaseException as rollback_error:
                rollback_errors.append(f"stage:{rollback_error}")
        if rollback_errors:
            detail = " | ".join(rollback_errors)
            raise I154WheelInstallError(
                f"i154 composite rollback failed: {detail}"
            ) from original_error
        if preserved:
            original_error.add_note(
                "i154 rollback preserved replacements: "
                + ",".join(sorted(preserved))
            )
        raise
    finally:
        active_error = sys.exception()
        close_count, close_details = _close_resources(
            source_files,
            reservation,
            environment_fd,
        )
        if close_count:
            detail = " | ".join(close_details)
            if active_error is not None:
                raise I154WheelInstallError(
                    "i154 resource close failed during active failure "
                    f"count={close_count}: {detail}"
                ) from active_error
            raise I154WheelInstallError(
                "i154 committed install resource close failed "
                f"count={close_count}: {detail}"
            )
