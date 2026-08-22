"""Off-board replay bundle bounded by current launch authority."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
import json
from pathlib import Path
import subprocess
from typing import Callable, NoReturn

from test import qualcomm_e2e_m11_i150_installed_utf8_matrix_contract as matrix
from test import qualcomm_e2e_m11_i161_e2e_m1_3_completion_seal as completion
from test import qualcomm_e2e_m11_i163_generation_orchestration as orchestration
from test import qualcomm_e2e_m11_i165_launch_authority as authority


CONTRACT_ID = "helion.qualcomm.e2e.m11.i166.offboard-replay-bundle.v1"
SCHEMA = 1
OUTPUT = Path("/home/kevin/.helion/i159-physical-evidence-1")
REPO = Path("/home/kevin/helion-torch-e2e-m1")
SOURCE_FILES = (
    (
        "test/qualcomm_e2e_m11_i165_launch_authority.py",
        "0f3cd521811a928e405fb1e496809f32f50d2129639384be7522137992b1fd12",
    ),
    (
        "test/test_qualcomm_hexagon_e2e_m11_i165_launch_authority.py",
        "d07f4143132acef20bbdc81dced6e6ebceff5f63b208f0ca8a932399538f4b70",
    ),
)
SOURCE_FILE_SIZES = (32395, 12461)


@dataclass(frozen=True, slots=True)
class ReplayFailureEvidence:
    schema: int
    contract_id: str
    stage: str
    replay_started: bool
    replay_succeeded: bool
    completion_after_attempted: bool
    authority_after_attempted: bool
    source_after_attempted: bool
    completion_after_verified: bool
    authority_after_verified: bool
    source_after_verified: bool
    no_retry: bool
    error_class_sha256: str
    failure_sha256: str


class I166ReplayError(RuntimeError):
    """A fail-closed off-board replay refusal."""

    def __init__(
        self,
        stage: str,
        failure: ReplayFailureEvidence | None = None,
    ):
        super().__init__(f"i166 offboard replay refused: {stage}")
        self.stage = stage
        self.failure = failure


def _fail(
    stage: str,
    failure: ReplayFailureEvidence | None = None,
) -> NoReturn:
    raise I166ReplayError(stage, failure) from None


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


def _failure_projection(value: ReplayFailureEvidence) -> dict[str, object]:
    result = asdict(value)
    result.pop("failure_sha256")
    return result


def _failure_sha256(value: ReplayFailureEvidence) -> str:
    return _sha256(
        b"helion.i166.offboard-replay-failure.v1\0"
        + _canonical(_failure_projection(value))
    )


def canonical_failure_bytes(value: ReplayFailureEvidence) -> bytes:
    return _canonical(asdict(value)) + b"\n"


def validate_failure_evidence(value: object) -> bool:
    try:
        assert type(value) is ReplayFailureEvidence
        assert type(value.schema) is int and value.schema == SCHEMA
        assert value.contract_id == CONTRACT_ID
        assert value.stage in {
            "composition",
            "post replay verification",
            "post replay evidence",
            "post replay drift",
        }
        for field in (
            value.replay_started,
            value.replay_succeeded,
            value.completion_after_attempted,
            value.authority_after_attempted,
            value.source_after_attempted,
            value.completion_after_verified,
            value.authority_after_verified,
            value.source_after_verified,
            value.no_retry,
        ):
            assert type(field) is bool
        assert value.replay_started is True
        assert value.replay_succeeded is (value.stage != "composition")
        assert value.completion_after_attempted is True
        assert value.authority_after_attempted is True
        assert value.source_after_attempted is True
        assert value.no_retry is True
        if value.stage != "composition":
            assert not all(
                (
                    value.completion_after_verified,
                    value.authority_after_verified,
                    value.source_after_verified,
                )
            )
        assert _is_sha256(value.error_class_sha256)
        assert _is_sha256(value.failure_sha256)
        assert value.failure_sha256 == _failure_sha256(value)
        return True
    except (AssertionError, TypeError, ValueError):
        return False


def validate_failure_raw(
    raw: object,
    value: ReplayFailureEvidence,
) -> bool:
    try:
        if (
            type(raw) is not bytes
            or not raw
            or len(raw) > 16 * 1024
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
            and raw == canonical_failure_bytes(value)
            and validate_failure_evidence(value)
        )
    except (UnicodeError, ValueError, TypeError):
        return False


@dataclass(frozen=True, slots=True)
class CompletionState:
    seal_raw_sha256: str
    seal_self_sha256: str
    output_inventory_sha256: str


@dataclass(frozen=True, slots=True)
class OffboardReplayBundle:
    schema: int
    contract_id: str
    execution_mode: str
    authority_plan_sha256: str
    authority_manifest_sha256: str
    authority_before: authority.LaunchAuthorityEvidence
    authority_after: authority.LaunchAuthorityEvidence
    completion_before: CompletionState
    completion_after: CompletionState
    source_before: tuple[authority.RuntimeNode, ...]
    source_after: tuple[authority.RuntimeNode, ...]
    replay_plan_sha256: str
    replay_receipt: dict[str, object]
    replay_receipt_raw_sha256: str
    source_files: tuple[tuple[str, str], ...]
    physical_subprocess_executed: bool
    board_contacted: bool
    acceptance_authorized: bool
    release_blocked: bool
    bundle_sha256: str


def _read_completion_state() -> CompletionState:
    raw = completion.RECEIPT.read_bytes()
    try:
        value = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError):
        _fail("completion receipt")
    if (
        _sha256(raw) != authority.I161_SEAL_RAW_SHA256
        or raw != completion._canonical(value) + b"\n"
        or value.get("receipt_self_sha256")
        != authority.I161_SEAL_SELF_SHA256
        or value.get("completion_state") != "PHYSICAL_PASS"
        or value.get("qualification_authorized") is not False
        or value.get("release_blocked") is not True
    ):
        _fail("completion binding")
    _inventory, inventory_sha256 = completion._output_inventory()
    if inventory_sha256 != value.get("output_inventory_sha256"):
        _fail("completion inventory")
    return CompletionState(
        _sha256(raw),
        value["receipt_self_sha256"],
        inventory_sha256,
    )


def _source_expectations() -> tuple[
    tuple[str, authority.RegularExpectation],
    ...,
]:
    return tuple(
        (
            path,
            authority.RegularExpectation(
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


def _verify_source_files() -> tuple[authority.RuntimeNode, ...]:
    descriptors: list[int] = []
    bound: list[authority._BoundNode] = []
    try:
        nodes = []
        for path, expected in _source_expectations():
            parent, name = authority._open_parent_chain(
                REPO / path,
                descriptors,
                bound,
            )
            nodes.append(
                authority._read_regular(
                    f"source:{path}",
                    parent,
                    name,
                    expected,
                    descriptors,
                    bound,
                )
            )
        authority._verify_bound_nodes(bound)
        result: tuple[authority.RuntimeNode, ...] | None = tuple(nodes)
        active: BaseException | None = None
    except BaseException as error:
        result = None
        active = error
    closed = authority._close_all(descriptors)
    if isinstance(active, (MemoryError, SystemExit, KeyboardInterrupt, GeneratorExit)):
        raise active
    if active is not None or not closed or result is None:
        _fail("source verification")
    return result


def _replay_environment() -> dict[str, str]:
    return {
        **orchestration.REQUIRED_ENVIRONMENT,
        "PATH": f"{authority.CONSOLE.parent}:/usr/bin:/bin",
        "VIRTUAL_ENV": str(authority.CONSOLE.parent.parent),
    }


def build_replay_plan() -> orchestration.GenerationPlan:
    return orchestration.build_plan(
        authority.CONSOLE,
        authority.SNAPSHOT,
        authority.CWD,
        (),
        _replay_environment(),
        "REPLAY",
    )


def _replay_runner(
    command: tuple[str, ...],
    _cwd: Path,
    _environment: dict[str, str],
    _timeout: int,
) -> subprocess.CompletedProcess[bytes]:
    plan = build_replay_plan()
    if command not in plan.commands:
        _fail("replay command")
    index = plan.commands.index(command)
    case = matrix.CASES[index]
    stdout = (OUTPUT / f"{index}-{case.name}.stdout").read_bytes()
    stderr = (OUTPUT / f"{index}-{case.name}.stderr").read_bytes()
    return subprocess.CompletedProcess(command, 0, stdout, stderr)


def _bundle_projection(value: OffboardReplayBundle) -> dict[str, object]:
    result = asdict(value)
    result.pop("bundle_sha256")
    return result


def _bundle_sha256(value: OffboardReplayBundle) -> str:
    return _sha256(
        b"helion.i166.offboard-replay-bundle.v1\0"
        + _canonical(_bundle_projection(value))
    )


def canonical_bundle_bytes(value: OffboardReplayBundle) -> bytes:
    return _canonical(asdict(value)) + b"\n"


def _strict_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    value: dict[str, object] = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("duplicate key")
        value[key] = item
    return value


def validate_bundle_raw(
    raw: object,
    value: OffboardReplayBundle,
) -> bool:
    try:
        if (
            type(raw) is not bytes
            or not raw
            or len(raw) > 32 * 1024 * 1024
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
            and raw == canonical_bundle_bytes(value)
            and validate_bundle(value)
        )
    except (UnicodeError, ValueError, TypeError):
        return False


def validate_bundle(value: object) -> bool:
    try:
        assert type(value) is OffboardReplayBundle
        live_plan = authority.build_current_plan()
        manifest = authority.build_manifest(live_plan)
        replay_plan = build_replay_plan()
        assert type(value.schema) is int and value.schema == SCHEMA
        assert value.contract_id == CONTRACT_ID
        assert value.execution_mode == "OFFBOARD_REPLAY"
        assert value.authority_plan_sha256 == live_plan.plan_sha256
        assert value.authority_manifest_sha256 == manifest.manifest_sha256
        assert authority.validate_runtime_evidence(
            value.authority_before,
            manifest,
            live_plan,
        )
        assert authority.validate_runtime_evidence(
            value.authority_after,
            manifest,
            live_plan,
        )
        assert value.authority_before == value.authority_after
        assert type(value.completion_before) is CompletionState
        assert type(value.completion_after) is CompletionState
        assert value.completion_before == value.completion_after
        assert value.completion_before == CompletionState(
            authority.I161_SEAL_RAW_SHA256,
            authority.I161_SEAL_SELF_SHA256,
            "509d976c7d40eef10e2573df01383d296026f2fd253e3fd58710cb7a5ffa7cb2",
        )
        assert type(value.source_before) is tuple
        assert type(value.source_after) is tuple
        assert value.source_before == value.source_after
        assert len(value.source_before) == len(SOURCE_FILES)
        for observed, (path, expected) in zip(
            value.source_before,
            _source_expectations(),
        ):
            assert authority._validate_regular_node(
                observed,
                f"source:{path}",
                expected,
            )
        assert value.replay_plan_sha256 == replay_plan.plan_sha256
        assert orchestration.validate_receipt(
            value.replay_receipt,
            replay_plan,
        )
        replay_raw = orchestration.canonical_receipt_bytes(
            value.replay_receipt
        )
        assert orchestration.validate_receipt_raw(replay_raw, replay_plan)
        assert value.replay_receipt_raw_sha256 == _sha256(replay_raw)
        assert value.source_files == SOURCE_FILES
        assert value.physical_subprocess_executed is False
        assert value.board_contacted is False
        assert value.acceptance_authorized is False
        assert value.release_blocked is True
        assert _is_sha256(value.bundle_sha256)
        assert value.bundle_sha256 == _bundle_sha256(value)
        return True
    except (
        AssertionError,
        I166ReplayError,
        authority.I165AuthorityError,
        orchestration.I163OrchestrationError,
        TypeError,
        ValueError,
    ):
        return False


AuthorityVerifier = Callable[
    [authority.LaunchAuthorityManifest, orchestration.GenerationPlan],
    authority.LaunchAuthorityEvidence,
]
CompletionReader = Callable[[], CompletionState]
SourceVerifier = Callable[[], tuple[authority.RuntimeNode, ...]]
ReplayRunner = orchestration.Runner


def _error_classes_sha256(
    stage: str,
    errors: tuple[BaseException | None, ...],
) -> str:
    classes = tuple(
        f"{type(error).__module__}.{type(error).__qualname__}"
        for error in errors
        if error is not None
    )
    if not classes:
        classes = (f"helion.i166.{stage}",)
    return _sha256(_canonical(classes))


def _build_failure_evidence(
    stage: str,
    replay_error: BaseException | None,
    completion_error: BaseException | None,
    authority_error: BaseException | None,
    source_error: BaseException | None,
    completion_verified: bool,
    authority_verified: bool,
    source_verified: bool,
) -> ReplayFailureEvidence:
    value = ReplayFailureEvidence(
        SCHEMA,
        CONTRACT_ID,
        stage,
        True,
        replay_error is None,
        True,
        True,
        True,
        completion_verified,
        authority_verified,
        source_verified,
        True,
        _error_classes_sha256(
            stage,
            (
                replay_error,
                completion_error,
                authority_error,
                source_error,
            ),
        ),
        "",
    )
    sealed = replace(value, failure_sha256=_failure_sha256(value))
    raw = canonical_failure_bytes(sealed)
    if not validate_failure_evidence(sealed) or not validate_failure_raw(
        raw,
        sealed,
    ):
        _fail("failure evidence")
    return sealed


def build_current_offboard_replay_bundle(
    *,
    authority_verifier: AuthorityVerifier = authority.verify_current_authority,
    completion_reader: CompletionReader = _read_completion_state,
    source_verifier: SourceVerifier = _verify_source_files,
    replay_runner: ReplayRunner = _replay_runner,
) -> OffboardReplayBundle:
    try:
        live_plan = authority.build_current_plan()
        manifest = authority.build_manifest(live_plan)
        before = authority_verifier(manifest, live_plan)
        if not authority.validate_runtime_evidence(before, manifest, live_plan):
            _fail("authority before")
        completion_before = completion_reader()
        source_before = source_verifier()
        replay_plan = build_replay_plan()
    except (MemoryError, SystemExit, KeyboardInterrupt, GeneratorExit):
        raise
    except I166ReplayError:
        raise
    except BaseException:
        _fail("preflight")
    replay_receipt: dict[str, object] | None = None
    replay_error: BaseException | None = None
    try:
        replay_receipt = orchestration.orchestrate(
            replay_plan,
            replay_runner,
            lambda: (),
            lambda: ((), ()),
        )
    except BaseException as error:
        replay_error = error
    completion_after: CompletionState | None = None
    completion_error: BaseException | None = None
    try:
        completion_after = completion_reader()
    except BaseException as error:
        completion_error = error
    after: authority.LaunchAuthorityEvidence | None = None
    authority_error: BaseException | None = None
    try:
        after = authority_verifier(manifest, live_plan)
    except BaseException as error:
        authority_error = error
    source_after: tuple[authority.RuntimeNode, ...] | None = None
    source_error: BaseException | None = None
    try:
        source_after = source_verifier()
    except BaseException as error:
        source_error = error
    for error in (
        replay_error,
        completion_error,
        authority_error,
        source_error,
    ):
        if isinstance(
            error,
            (MemoryError, SystemExit, KeyboardInterrupt, GeneratorExit),
        ):
            raise error
    completion_verified = bool(
        completion_error is None
        and completion_after is not None
        and completion_before == completion_after
    )
    authority_verified = bool(
        authority_error is None
        and after is not None
        and authority.validate_runtime_evidence(after, manifest, live_plan)
        and before == after
    )
    source_verified = bool(
        source_error is None
        and source_after is not None
        and source_before == source_after
    )
    if replay_error is not None:
        failure = _build_failure_evidence(
            "composition",
            replay_error,
            completion_error,
            authority_error,
            source_error,
            completion_verified,
            authority_verified,
            source_verified,
        )
        _fail("composition", failure)
    if any(
        error is not None
        for error in (completion_error, authority_error, source_error)
    ):
        failure = _build_failure_evidence(
            "post replay verification",
            replay_error,
            completion_error,
            authority_error,
            source_error,
            completion_verified,
            authority_verified,
            source_verified,
        )
        _fail("post replay verification", failure)
    if (
        replay_receipt is None
        or completion_after is None
        or after is None
        or source_after is None
    ):
        failure = _build_failure_evidence(
            "post replay evidence",
            replay_error,
            completion_error,
            authority_error,
            source_error,
            completion_verified,
            authority_verified,
            source_verified,
        )
        _fail("post replay evidence", failure)
    if (
        not authority.validate_runtime_evidence(after, manifest, live_plan)
        or before != after
        or completion_before != completion_after
        or source_before != source_after
    ):
        failure = _build_failure_evidence(
            "post replay drift",
            replay_error,
            completion_error,
            authority_error,
            source_error,
            completion_verified,
            authority_verified,
            source_verified,
        )
        _fail("post replay drift", failure)
    try:
        replay_raw = orchestration.canonical_receipt_bytes(replay_receipt)
        bundle = OffboardReplayBundle(
            SCHEMA,
            CONTRACT_ID,
            "OFFBOARD_REPLAY",
            live_plan.plan_sha256,
            manifest.manifest_sha256,
            before,
            after,
            completion_before,
            completion_after,
            source_before,
            source_after,
            replay_plan.plan_sha256,
            replay_receipt,
            _sha256(replay_raw),
            SOURCE_FILES,
            False,
            False,
            False,
            True,
            "",
        )
        sealed = replace(bundle, bundle_sha256=_bundle_sha256(bundle))
        raw = canonical_bundle_bytes(sealed)
        if not validate_bundle(sealed) or not validate_bundle_raw(raw, sealed):
            _fail("bundle validation")
        return sealed
    except (MemoryError, SystemExit, KeyboardInterrupt, GeneratorExit):
        raise
    except I166ReplayError:
        raise
    except BaseException:
        _fail("composition")
