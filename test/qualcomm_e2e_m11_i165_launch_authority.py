"""Sealed launch authority for the completed GPT-2 physical endpoint."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import errno
import hashlib
import json
import os
from pathlib import Path
import stat
from typing import NoReturn

from test import qualcomm_e2e_m11_i163_generation_orchestration as orchestration


CONTRACT_ID = "helion.qualcomm.e2e.m11.i165.launch-authority.v1"
SCHEMA = 1
CONSOLE = Path("/home/kevin/.helion/i159-fresh-venv-1/bin/helion-qualcomm-gpt2")
SNAPSHOT = Path(
    "/home/kevin/.cache/huggingface/hub/"
    "models--openai-community--gpt2/snapshots/"
    "607a30d783dfa663caf39e06633721c8d4cfcd7e"
)
SNAPSHOT_HUB = Path(
    "/home/kevin/.cache/huggingface/hub/models--openai-community--gpt2"
)
CWD = Path("/home/kevin/.helion/i159-physical-evidence-1/run-cwd")
REPO = Path("/home/kevin/helion-torch-e2e-m1")
I160_RECEIPT = Path(
    "/home/kevin/.helion/i159-physical-evidence-1/"
    "i160_i159_physical_success_receipt.json"
)
I161_SEAL = Path(
    "/home/kevin/.helion/i161-offboard-completion-seal-1/"
    "i161_e2e_m1_3_completion_seal.json"
)
I160_RECEIPT_RAW_SHA256 = (
    "c0a95ba831a9d3a1ce6506a3fe1edbd615d5672a287ee85e4618cd06da7e1c97"
)
I160_RECEIPT_SELF_SHA256 = (
    "694c790201064a098f9bbf03dc66bb155c69c1d5f6ebcf42c03af610a0b0049a"
)
I161_SEAL_RAW_SHA256 = (
    "083d8c0f61f52dbb1db9664fa7fdf524f1dab59eaeeedad66e3ded1d37b0e8c9"
)
I161_SEAL_SELF_SHA256 = (
    "c509871dc10a786cb569bc84dd971ef699ec741f8253c2bab135e24606447afd"
)
SOURCE_FILES = (
    (
        "test/qualcomm_e2e_m11_i163_generation_orchestration.py",
        "63fd6369d4941243a4ffaf1381d2196d898d9519283ffa62c83a30c11e1448ea",
    ),
    (
        "test/test_qualcomm_hexagon_e2e_m11_i163_generation_orchestration.py",
        "5333674c65c03ae71d797ebe83099beeaffbe10a5c8b89736861840ca7ce6497",
    ),
    (
        "test/qualcomm_e2e_m11_i164_bounded_subprocess_runner.py",
        "529a2f0dcf7b2adf51b5f9852f16c550d4a811879b08d40ee1963f2208802367",
    ),
    (
        "test/test_qualcomm_hexagon_e2e_m11_i164_bounded_subprocess_runner.py",
        "e66047418c0f8dabf05de15d05042d04d91d7d4f93eff352f0231430ac7998be",
    ),
)
SOURCE_FILE_SIZES = (22834, 14662, 11225, 15984)


class I165AuthorityError(RuntimeError):
    """A fail-closed launch-authority refusal."""


def _fail(reason: str) -> NoReturn:
    raise I165AuthorityError(f"i165 launch authority refused: {reason}") from None


def _canonical(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _is_sha256(value: object) -> bool:
    return (
        type(value) is str
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


@dataclass(frozen=True, slots=True)
class RegularExpectation:
    name: str
    sha256: str
    size: int
    mode: int
    uid: int
    gid: int
    nlink: int


@dataclass(frozen=True, slots=True)
class SnapshotAsset:
    name: str
    link_target: str
    regular: RegularExpectation


SNAPSHOT_ASSETS = (
    SnapshotAsset(
        "config.json",
        "../../blobs/10c66461e4c109db5a2196bff4bb59be30396ed8",
        RegularExpectation(
            "10c66461e4c109db5a2196bff4bb59be30396ed8",
            "0daed7749b4f02b8f76240d5444551d7b08712dab4d0adb8239c56ba823bb7b4",
            665,
            0o664,
            1000,
            1000,
            1,
        ),
    ),
    SnapshotAsset(
        "generation_config.json",
        "../../blobs/3dc481ecc3b2c47a06ab4e20dba9d7f4b447bdf3",
        RegularExpectation(
            "3dc481ecc3b2c47a06ab4e20dba9d7f4b447bdf3",
            "ed0b32ac72c0f5f44a719abb2d7786ea5146c871f83717b7f2018065954de02b",
            124,
            0o664,
            1000,
            1000,
            1,
        ),
    ),
    SnapshotAsset(
        "merges.txt",
        "../../blobs/226b0752cac7789c48f0cb3ec53eda48b7be36cc",
        RegularExpectation(
            "226b0752cac7789c48f0cb3ec53eda48b7be36cc",
            "1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5",
            456318,
            0o664,
            1000,
            1000,
            1,
        ),
    ),
    SnapshotAsset(
        "model.safetensors",
        "../../blobs/248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707",
        RegularExpectation(
            "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707",
            "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707",
            548105171,
            0o664,
            1000,
            1000,
            1,
        ),
    ),
    SnapshotAsset(
        "tokenizer.json",
        "../../blobs/4b988bccc9dc5adacd403c00b4704976196548f8",
        RegularExpectation(
            "4b988bccc9dc5adacd403c00b4704976196548f8",
            "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6",
            1355256,
            0o664,
            1000,
            1000,
            1,
        ),
    ),
    SnapshotAsset(
        "tokenizer_config.json",
        "../../blobs/be4d21d94f3b4687e5a54d84bf6ab46ed0f8defd",
        RegularExpectation(
            "be4d21d94f3b4687e5a54d84bf6ab46ed0f8defd",
            "5e04eb606e3a1583530a42e36c2a6b6615c86f34fe77e44d9ddeb43ff940931f",
            26,
            0o664,
            1000,
            1000,
            1,
        ),
    ),
    SnapshotAsset(
        "vocab.json",
        "../../blobs/1f1d9aaca301414e7f6c9396df506798ff4eb9a6",
        RegularExpectation(
            "1f1d9aaca301414e7f6c9396df506798ff4eb9a6",
            "196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783",
            1042301,
            0o664,
            1000,
            1000,
            1,
        ),
    ),
)


@dataclass(frozen=True, slots=True)
class LaunchAuthorityManifest:
    schema: int
    contract_id: str
    plan_sha256: str
    console: RegularExpectation
    console_path: str
    cwd_path: str
    cwd_mode: int
    cwd_uid: int
    cwd_gid: int
    cwd_nlink: int
    snapshot_path: str
    snapshot_hub: str
    snapshot_mode: int
    snapshot_uid: int
    snapshot_gid: int
    snapshot_nlink: int
    snapshot_assets: tuple[SnapshotAsset, ...]
    source_files: tuple[tuple[str, str], ...]
    i160_receipt_raw_sha256: str
    i160_receipt_self_sha256: str
    i161_seal_raw_sha256: str
    i161_seal_self_sha256: str
    manifest_sha256: str


def current_environment() -> dict[str, str]:
    return {
        **orchestration.SUBPROCESS_REQUIRED_ENVIRONMENT,
        "PATH": f"{CONSOLE.parent}:/usr/bin:/bin",
        "VIRTUAL_ENV": str(CONSOLE.parent.parent),
    }


def build_current_plan() -> orchestration.GenerationPlan:
    return orchestration.build_plan(
        CONSOLE,
        SNAPSHOT,
        CWD,
        (),
        current_environment(),
        "SUBPROCESS",
    )


def _manifest_projection(
    value: LaunchAuthorityManifest,
) -> dict[str, object]:
    result = asdict(value)
    result.pop("manifest_sha256")
    return result


def _manifest_sha256(value: LaunchAuthorityManifest) -> str:
    return _sha256(
        b"helion.i165.launch-authority-manifest.v1\0"
        + _canonical(_manifest_projection(value))
    )


def _expected_console() -> RegularExpectation:
    return RegularExpectation(
        CONSOLE.name,
        "8625e790386a6773b9619bc03e48c2fd0ba53fb885dff2fb8d88bcd9174cef2c",
        306,
        0o755,
        1000,
        1000,
        1,
    )


def _validate_manifest(
    value: object,
    plan: orchestration.GenerationPlan,
) -> bool:
    if type(value) is not LaunchAuthorityManifest:
        _fail("manifest type")
    if (
        orchestration.validate_plan(plan) is not True
        or plan.runner_kind != "SUBPROCESS"
        or plan.console != str(CONSOLE)
        or plan.snapshot != str(SNAPSHOT)
        or plan.cwd != str(CWD)
        or plan.expected_roots != ()
        or plan.environment != tuple(sorted(current_environment().items()))
        or type(value.schema) is not int
        or value.schema != SCHEMA
        or value.contract_id != CONTRACT_ID
        or value.plan_sha256 != plan.plan_sha256
        or value.console != _expected_console()
        or value.console_path != str(CONSOLE)
        or value.cwd_path != str(CWD)
        or (value.cwd_mode, value.cwd_uid, value.cwd_gid, value.cwd_nlink)
        != (0o700, 1000, 1000, 2)
        or value.snapshot_path != str(SNAPSHOT)
        or value.snapshot_hub != str(SNAPSHOT_HUB)
        or (
            value.snapshot_mode,
            value.snapshot_uid,
            value.snapshot_gid,
            value.snapshot_nlink,
        )
        != (0o775, 1000, 1000, 2)
        or value.snapshot_assets != SNAPSHOT_ASSETS
        or value.source_files != SOURCE_FILES
        or value.i160_receipt_raw_sha256 != I160_RECEIPT_RAW_SHA256
        or value.i160_receipt_self_sha256 != I160_RECEIPT_SELF_SHA256
        or value.i161_seal_raw_sha256 != I161_SEAL_RAW_SHA256
        or value.i161_seal_self_sha256 != I161_SEAL_SELF_SHA256
        or not _is_sha256(value.manifest_sha256)
        or value.manifest_sha256 != _manifest_sha256(value)
    ):
        _fail("manifest binding")
    return True


def validate_manifest(
    value: object,
    plan: orchestration.GenerationPlan,
) -> bool:
    try:
        return _validate_manifest(value, plan)
    except (I165AuthorityError, orchestration.I163OrchestrationError):
        raise
    except (MemoryError, SystemExit, KeyboardInterrupt, GeneratorExit):
        raise
    except Exception:
        _fail("manifest shape")


def build_manifest(
    plan: orchestration.GenerationPlan,
) -> LaunchAuthorityManifest:
    manifest = LaunchAuthorityManifest(
        SCHEMA,
        CONTRACT_ID,
        plan.plan_sha256,
        _expected_console(),
        str(CONSOLE),
        str(CWD),
        0o700,
        1000,
        1000,
        2,
        str(SNAPSHOT),
        str(SNAPSHOT_HUB),
        0o775,
        1000,
        1000,
        2,
        SNAPSHOT_ASSETS,
        SOURCE_FILES,
        I160_RECEIPT_RAW_SHA256,
        I160_RECEIPT_SELF_SHA256,
        I161_SEAL_RAW_SHA256,
        I161_SEAL_SELF_SHA256,
        "",
    )
    sealed = replace(manifest, manifest_sha256=_manifest_sha256(manifest))
    validate_manifest(sealed, plan)
    return sealed


@dataclass(frozen=True, slots=True)
class RuntimeNode:
    role: str
    kind: str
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
    link_target: str
    entries: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class LaunchAuthorityEvidence:
    schema: int
    contract_id: str
    manifest_sha256: str
    plan_sha256: str
    console: RuntimeNode
    cwd: RuntimeNode
    snapshot: RuntimeNode
    snapshot_links: tuple[RuntimeNode, ...]
    snapshot_assets: tuple[RuntimeNode, ...]
    source_files: tuple[RuntimeNode, ...]
    receipts: tuple[RuntimeNode, ...]
    evidence_sha256: str


@dataclass(slots=True)
class _BoundNode:
    descriptor: int
    parent_descriptor: int | None
    name: str
    state: tuple[int, ...]


def _state(value: os.stat_result) -> tuple[int, ...]:
    return (
        value.st_dev,
        value.st_ino,
        value.st_uid,
        value.st_gid,
        value.st_mode,
        value.st_nlink,
        value.st_size,
        value.st_ctime_ns,
        value.st_mtime_ns,
    )


def _node(
    role: str,
    kind: str,
    value: os.stat_result,
    *,
    sha256: str = "",
    link_target: str = "",
    entries: tuple[str, ...] = (),
) -> RuntimeNode:
    return RuntimeNode(
        role,
        kind,
        value.st_dev,
        value.st_ino,
        value.st_uid,
        value.st_gid,
        stat.S_IMODE(value.st_mode),
        value.st_nlink,
        value.st_size,
        value.st_ctime_ns,
        value.st_mtime_ns,
        sha256,
        link_target,
        entries,
    )


def _close_descriptor(descriptor: int) -> bool:
    for _attempt in range(2):
        try:
            os.close(descriptor)
        except OSError as error:
            if error.errno == errno.EBADF:
                return True
            try:
                os.fstat(descriptor)
            except OSError as probe:
                if probe.errno == errno.EBADF:
                    return True
            continue
        try:
            os.fstat(descriptor)
        except OSError as probe:
            return probe.errno == errno.EBADF
        return False
    return False


def _close_all(descriptors: list[int]) -> bool:
    complete = True
    for descriptor in reversed(descriptors):
        if not _close_descriptor(descriptor):
            complete = False
    return complete


def _nofollow_stat(parent: int, name: str) -> os.stat_result:
    return os.stat(name, dir_fd=parent, follow_symlinks=False)


def _open_parent_chain(
    path: Path,
    descriptors: list[int],
    bound: list[_BoundNode],
) -> tuple[int, str]:
    if not path.is_absolute() or ".." in path.parts or len(path.parts) > 32:
        _fail("absolute path")
    root = os.open(
        "/",
        os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
    )
    descriptors.append(root)
    root_state = os.fstat(root)
    if not stat.S_ISDIR(root_state.st_mode):
        _fail("root directory")
    bound.append(_BoundNode(root, None, "/", _state(root_state)))
    current = root
    for component in path.parts[1:-1]:
        named = _nofollow_stat(current, component)
        if not stat.S_ISDIR(named.st_mode):
            _fail("path component")
        child = os.open(
            component,
            os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
            dir_fd=current,
        )
        descriptors.append(child)
        opened = os.fstat(child)
        if _state(opened) != _state(named):
            _fail("path component identity")
        bound.append(_BoundNode(child, current, component, _state(opened)))
        current = child
    return current, path.name


def _verify_bound_nodes(bound: list[_BoundNode]) -> None:
    for item in bound:
        if _state(os.fstat(item.descriptor)) != item.state:
            _fail("bound descriptor drift")
        if item.parent_descriptor is not None:
            named = _nofollow_stat(item.parent_descriptor, item.name)
            if _state(named) != item.state:
                _fail("bound name drift")


def _expected_regular(
    value: os.stat_result,
    expected: RegularExpectation,
) -> bool:
    return bool(
        stat.S_ISREG(value.st_mode)
        and value.st_uid == expected.uid
        and value.st_gid == expected.gid
        and stat.S_IMODE(value.st_mode) == expected.mode
        and value.st_nlink == expected.nlink
        and value.st_size == expected.size
    )


def _stream_digest(descriptor: int, size: int) -> str:
    digest = hashlib.sha256()
    remaining = size
    while remaining:
        try:
            raw = os.read(descriptor, min(1024 * 1024, remaining))
        except OSError as error:
            if error.errno == errno.EINTR:
                continue
            raise
        if not raw:
            _fail("short regular")
        digest.update(raw)
        remaining -= len(raw)
    while True:
        try:
            suffix = os.read(descriptor, 1)
            break
        except OSError as error:
            if error.errno != errno.EINTR:
                raise
    if suffix != b"":
        _fail("long regular")
    return digest.hexdigest()


def _read_regular(
    role: str,
    parent: int,
    name: str,
    expected: RegularExpectation,
    descriptors: list[int],
    bound: list[_BoundNode],
) -> RuntimeNode:
    if name != expected.name:
        _fail("regular name")
    named = _nofollow_stat(parent, name)
    if not _expected_regular(named, expected):
        _fail("regular metadata")
    descriptor = os.open(
        name,
        os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC,
        dir_fd=parent,
    )
    descriptors.append(descriptor)
    opened = os.fstat(descriptor)
    if _state(opened) != _state(named):
        _fail("regular identity")
    digest = _stream_digest(descriptor, expected.size)
    after = os.fstat(descriptor)
    named_after = _nofollow_stat(parent, name)
    if (
        digest != expected.sha256
        or _state(after) != _state(opened)
        or _state(named_after) != _state(opened)
    ):
        _fail("regular content drift")
    bound.append(_BoundNode(descriptor, parent, name, _state(opened)))
    return _node(role, "regular", opened, sha256=digest)


def _open_directory_leaf(
    role: str,
    path: Path,
    expected: tuple[int, int, int, int],
    descriptors: list[int],
    bound: list[_BoundNode],
) -> tuple[int, RuntimeNode, int, str]:
    parent, name = _open_parent_chain(path, descriptors, bound)
    named = _nofollow_stat(parent, name)
    if (
        not stat.S_ISDIR(named.st_mode)
        or (
            stat.S_IMODE(named.st_mode),
            named.st_uid,
            named.st_gid,
            named.st_nlink,
        )
        != expected
    ):
        _fail("directory metadata")
    descriptor = os.open(
        name,
        os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
        dir_fd=parent,
    )
    descriptors.append(descriptor)
    opened = os.fstat(descriptor)
    if _state(opened) != _state(named):
        _fail("directory identity")
    bound.append(_BoundNode(descriptor, parent, name, _state(opened)))
    return descriptor, _node(role, "directory", opened), parent, name


def _directory_entries(descriptor: int, cap: int) -> tuple[str, ...]:
    names: list[str] = []
    with os.scandir(descriptor) as iterator:
        for item in iterator:
            if type(item.name) is not str or not item.name:
                _fail("directory entry")
            names.append(item.name)
            if len(names) > cap:
                _fail("directory cap")
    if len(names) != len(set(names)):
        _fail("duplicate directory entry")
    return tuple(sorted(names))


def _evidence_projection(value: LaunchAuthorityEvidence) -> dict[str, object]:
    result = asdict(value)
    result.pop("evidence_sha256")
    return result


def _evidence_sha256(value: LaunchAuthorityEvidence) -> str:
    return _sha256(
        b"helion.i165.launch-authority-evidence.v1\0"
        + _canonical(_evidence_projection(value))
    )


def _validate_regular_node(
    value: RuntimeNode,
    role: str,
    expected: RegularExpectation,
) -> bool:
    return bool(
        _validate_node_shape(value)
        and
        value.role == role
        and value.kind == "regular"
        and value.uid == expected.uid
        and value.gid == expected.gid
        and value.mode == expected.mode
        and value.nlink == expected.nlink
        and value.size == expected.size
        and value.sha256 == expected.sha256
        and value.link_target == ""
        and value.entries == ()
    )


def _validate_node_shape(value: object) -> bool:
    return bool(
        type(value) is RuntimeNode
        and type(value.role) is str
        and bool(value.role)
        and type(value.kind) is str
        and value.kind in {"regular", "directory", "symlink"}
        and all(
            type(item) is int
            for item in (
                value.device,
                value.inode,
                value.uid,
                value.gid,
                value.mode,
                value.nlink,
                value.size,
                value.ctime_ns,
                value.mtime_ns,
            )
        )
        and value.device > 0
        and value.inode > 0
        and value.uid >= 0
        and value.gid >= 0
        and 0 <= value.mode <= 0o7777
        and value.nlink > 0
        and value.size >= 0
        and value.ctime_ns > 0
        and value.mtime_ns > 0
        and type(value.sha256) is str
        and type(value.link_target) is str
        and type(value.entries) is tuple
        and all(type(item) is str and item for item in value.entries)
        and value.entries == tuple(sorted(set(value.entries)))
    )


def _source_expectations() -> tuple[tuple[str, RegularExpectation], ...]:
    return tuple(
        (
            path,
            RegularExpectation(
                Path(path).name,
                digest,
                size,
                0o664,
                1000,
                1000,
                1,
            ),
        )
        for (path, digest), size in zip(SOURCE_FILES, SOURCE_FILE_SIZES)
    )


def _receipt_expectations() -> tuple[
    tuple[str, Path, RegularExpectation],
    ...,
]:
    return (
        (
            "i160-receipt",
            I160_RECEIPT,
            RegularExpectation(
                I160_RECEIPT.name,
                I160_RECEIPT_RAW_SHA256,
                7182,
                0o600,
                1000,
                1000,
                1,
            ),
        ),
        (
            "i161-seal",
            I161_SEAL,
            RegularExpectation(
                I161_SEAL.name,
                I161_SEAL_RAW_SHA256,
                5062,
                0o600,
                1000,
                1000,
                1,
            ),
        ),
    )


def validate_runtime_evidence(
    value: object,
    manifest: LaunchAuthorityManifest,
    plan: orchestration.GenerationPlan,
) -> bool:
    try:
        assert validate_manifest(manifest, plan)
        assert type(value) is LaunchAuthorityEvidence
        assert type(value.schema) is int and value.schema == SCHEMA
        assert value.contract_id == CONTRACT_ID
        assert value.manifest_sha256 == manifest.manifest_sha256
        assert value.plan_sha256 == plan.plan_sha256
        assert type(value.console) is RuntimeNode
        assert type(value.cwd) is RuntimeNode
        assert type(value.snapshot) is RuntimeNode
        assert type(value.snapshot_links) is tuple
        assert type(value.snapshot_assets) is tuple
        assert type(value.source_files) is tuple
        assert type(value.receipts) is tuple
        assert _validate_regular_node(
            value.console,
            "console",
            manifest.console,
        )
        assert _validate_node_shape(value.cwd)
        assert value.cwd.role == "cwd" and value.cwd.kind == "directory"
        assert (value.cwd.mode, value.cwd.uid, value.cwd.gid, value.cwd.nlink) == (
            manifest.cwd_mode,
            manifest.cwd_uid,
            manifest.cwd_gid,
            manifest.cwd_nlink,
        )
        assert value.cwd.entries == ()
        assert value.cwd.sha256 == value.cwd.link_target == ""
        assert _validate_node_shape(value.snapshot)
        assert value.snapshot.role == "snapshot"
        assert value.snapshot.kind == "directory"
        assert (
            value.snapshot.mode,
            value.snapshot.uid,
            value.snapshot.gid,
            value.snapshot.nlink,
        ) == (
            manifest.snapshot_mode,
            manifest.snapshot_uid,
            manifest.snapshot_gid,
            manifest.snapshot_nlink,
        )
        expected_names = tuple(asset.name for asset in manifest.snapshot_assets)
        assert value.snapshot.entries == expected_names
        assert value.snapshot.sha256 == value.snapshot.link_target == ""
        assert len(value.snapshot_links) == len(manifest.snapshot_assets)
        assert len(value.snapshot_assets) == len(manifest.snapshot_assets)
        assert len(value.source_files) == len(SOURCE_FILES)
        assert len(value.receipts) == 2
        regular_identities: set[tuple[int, int]] = set()
        symlink_identities: set[tuple[int, int]] = set()
        for link, regular, expected in zip(
            value.snapshot_links,
            value.snapshot_assets,
            manifest.snapshot_assets,
        ):
            assert _validate_node_shape(link)
            assert link.role == f"link:{expected.name}"
            assert link.kind == "symlink"
            assert (link.uid, link.gid, link.mode, link.nlink) == (
                1000,
                1000,
                0o777,
                1,
            )
            assert link.link_target == expected.link_target
            assert link.size == len(expected.link_target.encode("utf-8"))
            assert link.sha256 == "" and link.entries == ()
            link_identity = link.device, link.inode
            assert link_identity not in symlink_identities
            symlink_identities.add(link_identity)
            assert _validate_regular_node(
                regular,
                f"asset:{expected.name}",
                expected.regular,
            )
            identity = regular.device, regular.inode
            assert identity not in regular_identities
            regular_identities.add(identity)
        for observed, (path, expected) in zip(
            value.source_files,
            _source_expectations(),
        ):
            assert _validate_regular_node(
                observed,
                f"source:{path}",
                expected,
            )
            identity = observed.device, observed.inode
            assert identity not in regular_identities
            regular_identities.add(identity)
        for observed, (role, _path, expected) in zip(
            value.receipts,
            _receipt_expectations(),
        ):
            assert _validate_regular_node(observed, role, expected)
            identity = observed.device, observed.inode
            assert identity not in regular_identities
            regular_identities.add(identity)
        console_identity = value.console.device, value.console.inode
        assert console_identity not in regular_identities
        regular_identities.add(console_identity)
        assert (value.cwd.device, value.cwd.inode) != (
            value.snapshot.device,
            value.snapshot.inode,
        )
        assert _is_sha256(value.evidence_sha256)
        assert value.evidence_sha256 == _evidence_sha256(value)
        return True
    except (
        AssertionError,
        I165AuthorityError,
        orchestration.I163OrchestrationError,
        TypeError,
        ValueError,
    ):
        return False


def _capture_runtime_evidence(
    manifest: LaunchAuthorityManifest,
    plan: orchestration.GenerationPlan,
) -> LaunchAuthorityEvidence:
    descriptors: list[int] = []
    bound: list[_BoundNode] = []
    try:
        console_parent, console_name = _open_parent_chain(
            CONSOLE,
            descriptors,
            bound,
        )
        console = _read_regular(
            "console",
            console_parent,
            console_name,
            manifest.console,
            descriptors,
            bound,
        )
        source_nodes: list[RuntimeNode] = []
        for path, expected in _source_expectations():
            source_path = REPO / path
            source_parent, source_name = _open_parent_chain(
                source_path,
                descriptors,
                bound,
            )
            source_nodes.append(
                _read_regular(
                    f"source:{path}",
                    source_parent,
                    source_name,
                    expected,
                    descriptors,
                    bound,
                )
            )
        receipt_nodes: list[RuntimeNode] = []
        for role, receipt_path, expected in _receipt_expectations():
            receipt_parent, receipt_name = _open_parent_chain(
                receipt_path,
                descriptors,
                bound,
            )
            receipt_nodes.append(
                _read_regular(
                    role,
                    receipt_parent,
                    receipt_name,
                    expected,
                    descriptors,
                    bound,
                )
            )
        cwd_fd, cwd, _cwd_parent, _cwd_name = _open_directory_leaf(
            "cwd",
            CWD,
            (
                manifest.cwd_mode,
                manifest.cwd_uid,
                manifest.cwd_gid,
                manifest.cwd_nlink,
            ),
            descriptors,
            bound,
        )
        cwd_entries = _directory_entries(cwd_fd, 1)
        if cwd_entries:
            _fail("cwd not empty")
        cwd = replace(cwd, entries=cwd_entries)
        snapshot_fd, snapshot, snapshot_parent, snapshot_name = (
            _open_directory_leaf(
                "snapshot",
                SNAPSHOT,
                (
                    manifest.snapshot_mode,
                    manifest.snapshot_uid,
                    manifest.snapshot_gid,
                    manifest.snapshot_nlink,
                ),
                descriptors,
                bound,
            )
        )
        snapshot_entries = _directory_entries(snapshot_fd, 8)
        expected_names = tuple(asset.name for asset in manifest.snapshot_assets)
        if snapshot_entries != expected_names:
            _fail("snapshot entries")
        snapshot = replace(snapshot, entries=snapshot_entries)
        blobs_path = SNAPSHOT_HUB / "blobs" / "placeholder"
        blobs_fd, _placeholder = _open_parent_chain(
            blobs_path,
            descriptors,
            bound,
        )
        links: list[RuntimeNode] = []
        assets: list[RuntimeNode] = []
        for expected in manifest.snapshot_assets:
            before = _nofollow_stat(snapshot_fd, expected.name)
            if (
                not stat.S_ISLNK(before.st_mode)
                or before.st_uid != 1000
                or before.st_gid != 1000
                or stat.S_IMODE(before.st_mode) != 0o777
                or before.st_nlink != 1
            ):
                _fail("snapshot link metadata")
            target = os.readlink(expected.name, dir_fd=snapshot_fd)
            after = _nofollow_stat(snapshot_fd, expected.name)
            if target != expected.link_target or _state(after) != _state(before):
                _fail("snapshot link drift")
            links.append(
                _node(
                    f"link:{expected.name}",
                    "symlink",
                    before,
                    link_target=target,
                )
            )
            assets.append(
                _read_regular(
                    f"asset:{expected.name}",
                    blobs_fd,
                    expected.regular.name,
                    expected.regular,
                    descriptors,
                    bound,
                )
            )
        if _state(_nofollow_stat(snapshot_parent, snapshot_name)) != _state(
            os.fstat(snapshot_fd)
        ):
            _fail("snapshot final name")
        _verify_bound_nodes(bound)
        evidence = LaunchAuthorityEvidence(
            SCHEMA,
            CONTRACT_ID,
            manifest.manifest_sha256,
            plan.plan_sha256,
            console,
            cwd,
            snapshot,
            tuple(links),
            tuple(assets),
            tuple(source_nodes),
            tuple(receipt_nodes),
            "",
        )
        sealed = replace(
            evidence,
            evidence_sha256=_evidence_sha256(evidence),
        )
        if not validate_runtime_evidence(sealed, manifest, plan):
            _fail("runtime evidence")
        result: LaunchAuthorityEvidence | None = sealed
        active: BaseException | None = None
    except BaseException as error:
        result = None
        active = error
    closed = _close_all(descriptors)
    if isinstance(active, (MemoryError, SystemExit, KeyboardInterrupt, GeneratorExit)):
        raise active
    if active is not None:
        if isinstance(active, I165AuthorityError):
            raise active
        _fail("runtime boundary")
    if not closed or result is None:
        _fail("runtime descriptor cleanup")
    return result


def verify_current_authority(
    manifest: LaunchAuthorityManifest,
    plan: orchestration.GenerationPlan,
) -> LaunchAuthorityEvidence:
    validate_manifest(manifest, plan)
    return _capture_runtime_evidence(manifest, plan)
