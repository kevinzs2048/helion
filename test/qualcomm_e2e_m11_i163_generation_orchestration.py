"""Reusable off-board host-boundary generation orchestration."""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
import subprocess
from typing import Callable, NoReturn

from test import qualcomm_e2e_m11_i150_installed_utf8_matrix_contract as matrix
from test import qualcomm_e2e_m11_i162_physical_case_validator as validator


CONTRACT_ID = "helion.qualcomm.e2e.m11.i163.generation-orchestration.v1"
SCHEMA = 1
CHILD_TIMEOUT_SECONDS = 1_800
RUNNER_KINDS = frozenset({"REPLAY", "SUBPROCESS"})
REQUIRED_ENVIRONMENT = {
    "HF_HUB_OFFLINE": "1",
    "PYTHONDONTWRITEBYTECODE": "1",
    "PYTHONNOUSERSITE": "1",
    "TRANSFORMERS_OFFLINE": "1",
}
SUBPROCESS_REQUIRED_ENVIRONMENT = {
    **REQUIRED_ENVIRONMENT,
    "DO_NOT_TRACK": "1",
    "HELION_HEXAGON_ADB": "/home/kevin/aosp/prebuilts/runtime/adb",
    "HELION_HEXAGON_DEVICE": "192.168.31.249:5555",
    "HELION_HEXAGON_DSP_ARCH": "v73",
    "HELION_HEXAGON_NDK": "/home/kevin/android-ndk-r27c",
    "HELION_HEXAGON_REMOTE_DIR": "/data/local/tmp/helion",
    "HELION_HEXAGON_WEIGHT_CACHE_BYTES": "134217728",
    "HEXAGON_SDK_ROOT": (
        "/home/kevin/hexagon/HEXAGON_SDK/Hexagon_SDK/6.5.0.0"
    ),
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "HOME": "/home/kevin",
    "LANG": "C.UTF-8",
    "LC_ALL": "C.UTF-8",
    "OMP_NUM_THREADS": "1",
    "PYTHONHASHSEED": "0",
}
REPLAY_ENVIRONMENT_KEYS = frozenset(
    {*REQUIRED_ENVIRONMENT, "PATH", "VIRTUAL_ENV"}
)
SUBPROCESS_ENVIRONMENT_KEYS = frozenset(
    {*SUBPROCESS_REQUIRED_ENVIRONMENT, "PATH", "VIRTUAL_ENV"}
)
STATE_TRACE = (
    "PLANNED",
    "BASELINE_VERIFIED",
    "CASE_0_VERIFIED",
    "CASE_1_VERIFIED",
    "CASE_2_VERIFIED",
    "SEALED",
)
FAILURE_STAGES = frozenset({"PREFLIGHT", "CASE", "FINALIZE", "SEAL"})
RECEIPT_FIELDS = {
    "baseline_root_count",
    "baseline_roots_sha256",
    "case_results",
    "child_count",
    "contract_id",
    "final_state",
    "no_retry",
    "plan_sha256",
    "receipt_domain_sha256",
    "receipt_self_sha256",
    "runner_invocation_count",
    "runner_kind",
    "schema",
    "state_trace",
}


class I163OrchestrationError(RuntimeError):
    """A fail-closed generation orchestration refusal."""

    def __init__(self, reason: str, failure: FailureEvidence | None = None):
        super().__init__(f"i163 orchestration refused: {reason}")
        self.failure = failure


def _fail(reason: str) -> NoReturn:
    raise I163OrchestrationError(reason) from None


def _canonical(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True, slots=True)
class GenerationPlan:
    schema: int
    contract_id: str
    runner_kind: str
    console: str
    snapshot: str
    cwd: str
    expected_roots: tuple[str, ...]
    environment: tuple[tuple[str, str], ...]
    commands: tuple[tuple[str, ...], ...]
    timeout_seconds: int
    plan_sha256: str


@dataclass(frozen=True, slots=True)
class FailureEvidence:
    schema: int
    contract_id: str
    plan_sha256: str
    stage: str
    failed_index: int
    completed_count: int
    runner_invocation_count: int
    cleanup_roots_verified: bool
    cleanup_processes_verified: bool
    cleanup_complete: bool
    no_retry: bool
    error_class_sha256: str


Runner = Callable[
    [tuple[str, ...], Path, dict[str, str], int],
    subprocess.CompletedProcess[bytes],
]
RootsProbe = Callable[[], tuple[str, ...]]
ProcessProbe = Callable[
    [],
    tuple[tuple[tuple[int, str], ...], tuple[tuple[int, str], ...]],
]


def _plan_projection(plan: GenerationPlan) -> dict[str, object]:
    return {
        "commands": [list(command) for command in plan.commands],
        "console": plan.console,
        "contract_id": plan.contract_id,
        "cwd": plan.cwd,
        "expected_roots": list(plan.expected_roots),
        "environment": [list(item) for item in plan.environment],
        "runner_kind": plan.runner_kind,
        "schema": plan.schema,
        "snapshot": plan.snapshot,
        "timeout_seconds": plan.timeout_seconds,
    }


def _plan_sha256(plan: GenerationPlan) -> str:
    return _sha256(
        b"helion.i163.generation-plan.v1\0" + _canonical(_plan_projection(plan))
    )


def _is_text(value: object) -> bool:
    if type(value) is not str or not value:
        return False
    if any(ord(character) < 32 or ord(character) == 127 for character in value):
        return False
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _is_sha256(value: object) -> bool:
    return (
        type(value) is str
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _expected_commands(
    console: str,
    snapshot: str,
) -> tuple[tuple[str, ...], ...]:
    return tuple(
        (
            console,
            "--snapshot",
            snapshot,
            "--prompt",
            case.prompt,
            "--max-new-tokens",
            str(matrix.MAX_NEW_TOKENS),
        )
        for case in matrix.CASES
    )


def _validate_plan(plan: object) -> bool:
    if type(plan) is not GenerationPlan:
        _fail("plan type")
    if (
        type(plan.environment) is not tuple
        or any(
            type(item) is not tuple
            or len(item) != 2
            or not _is_text(item[0])
            or not _is_text(item[1])
            for item in plan.environment
        )
        or type(plan.commands) is not tuple
        or any(
            type(command) is not tuple
            or any(not _is_text(argument) for argument in command)
            for command in plan.commands
        )
        or not _is_text(plan.console)
        or not _is_text(plan.snapshot)
        or not _is_text(plan.cwd)
        or type(plan.expected_roots) is not tuple
    ):
        _fail("plan shape")
    console = Path(plan.console)
    snapshot = Path(plan.snapshot)
    cwd = Path(plan.cwd)
    environment = dict(plan.environment)
    expected_roots = _validate_roots(plan.expected_roots)
    venv = console.parent.parent
    required_environment = (
        REQUIRED_ENVIRONMENT
        if plan.runner_kind == "REPLAY"
        else SUBPROCESS_REQUIRED_ENVIRONMENT
    )
    allowed_environment_keys = (
        REPLAY_ENVIRONMENT_KEYS
        if plan.runner_kind == "REPLAY"
        else SUBPROCESS_ENVIRONMENT_KEYS
    )
    if (
        type(plan.schema) is not int
        or plan.schema != SCHEMA
        or plan.contract_id != CONTRACT_ID
        or type(plan.runner_kind) is not str
        or plan.runner_kind not in RUNNER_KINDS
        or not console.is_absolute()
        or not snapshot.is_absolute()
        or not cwd.is_absolute()
        or str(console) != plan.console
        or str(snapshot) != plan.snapshot
        or str(cwd) != plan.cwd
        or tuple(sorted(plan.environment)) != plan.environment
        or len(environment) != len(plan.environment)
        or set(environment) != allowed_environment_keys
        or any(
            environment.get(key) != value
            for key, value in required_environment.items()
        )
        or environment.get("VIRTUAL_ENV") != str(venv)
        or environment.get("PATH") != f"{venv}/bin:/usr/bin:/bin"
        or expected_roots != plan.expected_roots
        or plan.commands != _expected_commands(plan.console, plan.snapshot)
        or type(plan.timeout_seconds) is not int
        or plan.timeout_seconds != CHILD_TIMEOUT_SECONDS
        or not _is_sha256(plan.plan_sha256)
        or plan.plan_sha256 != _plan_sha256(plan)
    ):
        _fail("plan binding")
    return True


def validate_plan(plan: object) -> bool:
    try:
        return _validate_plan(plan)
    except I163OrchestrationError:
        raise
    except (MemoryError, SystemExit, KeyboardInterrupt, GeneratorExit):
        raise
    except Exception:
        _fail("plan shape")


def build_plan(
    console: Path,
    snapshot: Path,
    cwd: Path,
    expected_roots: tuple[str, ...],
    environment: dict[str, str],
    runner_kind: str,
) -> GenerationPlan:
    try:
        if (
            not isinstance(console, Path)
            or not isinstance(snapshot, Path)
            or not isinstance(cwd, Path)
            or type(environment) is not dict
            or any(
                not _is_text(key) or not _is_text(value)
                for key, value in environment.items()
            )
        ):
            _fail("plan input")
        plan = GenerationPlan(
            SCHEMA,
            CONTRACT_ID,
            runner_kind,
            str(console),
            str(snapshot),
            str(cwd),
            expected_roots,
            tuple(sorted(environment.items())),
            _expected_commands(str(console), str(snapshot)),
            CHILD_TIMEOUT_SECONDS,
            "",
        )
        sealed = replace(plan, plan_sha256=_plan_sha256(plan))
        validate_plan(sealed)
        return sealed
    except I163OrchestrationError:
        raise
    except (MemoryError, SystemExit, KeyboardInterrupt, GeneratorExit):
        raise
    except Exception:
        _fail("plan input")


def _validate_roots(value: object) -> tuple[str, ...]:
    if (
        type(value) is not tuple
        or any(not _is_text(item) for item in value)
    ):
        _fail("root probe")
    if tuple(sorted(value)) != value or len(value) != len(set(value)):
        _fail("root probe")
    return value


def _validate_processes(
    value: object,
) -> tuple[tuple[tuple[int, str], ...], tuple[tuple[int, str], ...]]:
    if (
        type(value) is not tuple
        or len(value) != 2
        or type(value[0]) is not tuple
        or type(value[1]) is not tuple
        or any(
            type(entry) is not tuple
            or len(entry) != 2
            or type(entry[0]) is not int
            or entry[0] <= 0
            or not _is_text(entry[1])
            for group in value
            for entry in group
        )
        or any(tuple(sorted(group)) != group for group in value)
        or any(len(group) != len(set(group)) for group in value)
    ):
        _fail("process probe")
    return value


def _error_class_sha256(error: BaseException) -> str:
    identity = (
        f"{type(error).__module__}.{type(error).__qualname__}"
    ).encode("utf-8")
    return _sha256(identity)


def _failure(
    plan: GenerationPlan,
    stage: str,
    failed_index: int,
    completed_count: int,
    runner_count: int,
    cleanup_roots_verified: bool,
    cleanup_processes_verified: bool,
    error: BaseException,
) -> FailureEvidence:
    return FailureEvidence(
        SCHEMA,
        CONTRACT_ID,
        plan.plan_sha256,
        stage,
        failed_index,
        completed_count,
        runner_count,
        cleanup_roots_verified,
        cleanup_processes_verified,
        cleanup_roots_verified and cleanup_processes_verified,
        True,
        _error_class_sha256(error),
    )


def validate_failure_evidence(value: object, plan: GenerationPlan) -> bool:
    try:
        validate_plan(plan)
        assert type(value) is FailureEvidence
        assert type(value.schema) is int and value.schema == SCHEMA
        assert value.contract_id == CONTRACT_ID
        assert value.plan_sha256 == plan.plan_sha256
        assert value.stage in FAILURE_STAGES
        assert type(value.failed_index) is int
        assert -1 <= value.failed_index <= len(matrix.CASES)
        assert type(value.completed_count) is int
        assert 0 <= value.completed_count <= len(matrix.CASES)
        assert type(value.runner_invocation_count) is int
        assert 0 <= value.runner_invocation_count <= len(matrix.CASES)
        assert value.completed_count <= value.runner_invocation_count
        assert value.runner_invocation_count <= value.completed_count + 1
        assert value.cleanup_roots_verified is not None
        assert type(value.cleanup_roots_verified) is bool
        assert type(value.cleanup_processes_verified) is bool
        assert type(value.cleanup_complete) is bool
        assert value.cleanup_complete is (
            value.cleanup_roots_verified and value.cleanup_processes_verified
        )
        assert value.no_retry is True
        assert _is_sha256(value.error_class_sha256)
        if value.stage == "PREFLIGHT":
            assert value.failed_index == -1
            assert value.completed_count == value.runner_invocation_count == 0
        elif value.stage == "CASE":
            assert 0 <= value.failed_index < len(matrix.CASES)
            assert value.completed_count == value.failed_index
        else:
            assert value.failed_index == len(matrix.CASES)
            assert value.completed_count == len(matrix.CASES)
            assert value.runner_invocation_count == len(matrix.CASES)
        return True
    except (AssertionError, I163OrchestrationError, TypeError, ValueError):
        return False


def _seal_receipt(value: dict[str, object]) -> dict[str, object]:
    domain = _sha256(
        b"helion.i163.generation-receipt.domain.v1\0" + _canonical(value)
    )
    with_domain = {**value, "receipt_domain_sha256": domain}
    self_digest = _sha256(
        b"helion.i163.generation-receipt.self.v1\0"
        + _canonical(with_domain)
    )
    return {**with_domain, "receipt_self_sha256": self_digest}


def _roots_sha256(roots: tuple[str, ...]) -> str:
    return _sha256(
        b"helion.i163.baseline-roots.v1\0" + _canonical(list(roots))
    )


def canonical_receipt_bytes(value: dict[str, object]) -> bytes:
    return _canonical(value) + b"\n"


def _strict_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    value: dict[str, object] = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("duplicate key")
        value[key] = item
    return value


def validate_receipt_raw(raw: object, plan: GenerationPlan) -> bool:
    try:
        if (
            type(raw) is not bytes
            or not raw
            or len(raw) > 16 * 1024 * 1024
            or not raw.endswith(b"\n")
            or raw.endswith(b"\n\n")
            or b"\r" in raw
            or b"\x00" in raw
            or raw.startswith(b"\xef\xbb\xbf")
        ):
            return False
        value = json.loads(
            raw[:-1].decode("utf-8"),
            object_pairs_hook=_strict_object,
            parse_constant=lambda _value: (_ for _ in ()).throw(
                ValueError("nonfinite")
            ),
        )
        return (
            type(value) is dict
            and raw == canonical_receipt_bytes(value)
            and validate_receipt(value, plan)
        )
    except (I163OrchestrationError, UnicodeError, ValueError, TypeError):
        return False


def validate_receipt(value: object, plan: GenerationPlan) -> bool:
    try:
        assert validate_plan(plan)
        assert type(value) is dict and set(value) == RECEIPT_FIELDS
        results = value["case_results"]
        assert type(results) is list and len(results) == len(matrix.CASES)
        assert all(type(result) is dict for result in results)
        assert all(
            validator.validate_case_evidence(
                result,
                case,
                plan.commands[index],
                index,
            )
            for index, (result, case) in enumerate(zip(results, matrix.CASES))
        )
        assert type(value["schema"]) is int and value["schema"] == SCHEMA
        assert value["contract_id"] == CONTRACT_ID
        assert value["plan_sha256"] == plan.plan_sha256
        assert value["runner_kind"] == plan.runner_kind
        assert type(value["runner_invocation_count"]) is int
        assert value["runner_invocation_count"] == len(matrix.CASES)
        assert type(value["child_count"]) is int
        assert value["child_count"] == len(matrix.CASES)
        assert type(value["baseline_root_count"]) is int
        assert value["baseline_root_count"] == len(plan.expected_roots)
        assert value["baseline_roots_sha256"] == _roots_sha256(
            plan.expected_roots
        )
        assert value["final_state"] == "SEALED"
        assert value["state_trace"] == list(STATE_TRACE)
        assert value["no_retry"] is True
        assert _is_sha256(value["receipt_domain_sha256"])
        assert _is_sha256(value["receipt_self_sha256"])
        unsigned = dict(value)
        self_digest = unsigned.pop("receipt_self_sha256")
        domain = unsigned.pop("receipt_domain_sha256")
        expected_domain = _sha256(
            b"helion.i163.generation-receipt.domain.v1\0"
            + _canonical(unsigned)
        )
        with_domain = {**unsigned, "receipt_domain_sha256": expected_domain}
        expected_self = _sha256(
            b"helion.i163.generation-receipt.self.v1\0"
            + _canonical(with_domain)
        )
        return domain == expected_domain and self_digest == expected_self
    except (MemoryError, SystemExit, KeyboardInterrupt, GeneratorExit):
        raise
    except Exception:
        return False


def _cleanup_status(
    baseline: tuple[str, ...] | None,
    roots_probe: RootsProbe,
    process_probe: ProcessProbe,
) -> tuple[bool, bool]:
    roots_verified = False
    processes_verified = False
    try:
        observed_roots = _validate_roots(roots_probe())
        roots_verified = baseline is not None and observed_roots == baseline
    except (MemoryError, SystemExit, KeyboardInterrupt, GeneratorExit):
        raise
    except BaseException:
        roots_verified = False
    try:
        processes_verified = not any(_validate_processes(process_probe()))
    except (MemoryError, SystemExit, KeyboardInterrupt, GeneratorExit):
        raise
    except BaseException:
        processes_verified = False
    return roots_verified, processes_verified


def _raise_failure(
    plan: GenerationPlan,
    stage: str,
    failed_index: int,
    completed_count: int,
    runner_count: int,
    baseline: tuple[str, ...] | None,
    roots_probe: RootsProbe,
    process_probe: ProcessProbe,
    error: BaseException,
) -> NoReturn:
    roots_verified, processes_verified = _cleanup_status(
        baseline,
        roots_probe,
        process_probe,
    )
    failure = _failure(
        plan,
        stage,
        failed_index,
        completed_count,
        runner_count,
        roots_verified,
        processes_verified,
        error,
    )
    if not validate_failure_evidence(failure, plan):
        _fail("failure evidence")
    raise I163OrchestrationError("generation failure", failure) from error


def orchestrate(
    plan: GenerationPlan,
    runner: Runner,
    roots_probe: RootsProbe,
    process_probe: ProcessProbe,
) -> dict[str, object]:
    validate_plan(plan)
    baseline = plan.expected_roots
    results: list[dict[str, object]] = []
    runner_count = 0
    try:
        observed_baseline = _validate_roots(roots_probe())
        if observed_baseline != baseline:
            _fail("baseline roots")
        if any(_validate_processes(process_probe())):
            _fail("preexisting process")
    except (MemoryError, SystemExit, KeyboardInterrupt, GeneratorExit):
        raise
    except BaseException as error:
        _raise_failure(
            plan,
            "PREFLIGHT",
            -1,
            0,
            0,
            baseline,
            roots_probe,
            process_probe,
            error,
        )
    for index, case in enumerate(matrix.CASES):
        try:
            roots_before = _validate_roots(roots_probe())
            processes_before = _validate_processes(process_probe())
            if roots_before != baseline or any(processes_before):
                _fail("pre-child resource drift")
            runner_count += 1
            completed = runner(
                plan.commands[index],
                Path(plan.cwd),
                dict(plan.environment),
                plan.timeout_seconds,
            )
            roots_after = _validate_roots(roots_probe())
            processes_after = _validate_processes(process_probe())
            results.append(
                validator.build_case_evidence(
                    case,
                    plan.commands[index],
                    completed,
                    roots_before,
                    roots_after,
                    processes_after[0],
                    processes_after[1],
                    index,
                )
            )
        except (MemoryError, SystemExit, KeyboardInterrupt, GeneratorExit):
            raise
        except BaseException as error:
            _raise_failure(
                plan,
                "CASE",
                index,
                len(results),
                runner_count,
                baseline,
                roots_probe,
                process_probe,
                error,
            )
    try:
        final_roots = _validate_roots(roots_probe())
        final_processes = _validate_processes(process_probe())
        if final_roots != baseline or any(final_processes):
            _fail("final resource drift")
    except (MemoryError, SystemExit, KeyboardInterrupt, GeneratorExit):
        raise
    except BaseException as error:
        _raise_failure(
            plan,
            "FINALIZE",
            len(matrix.CASES),
            len(results),
            runner_count,
            baseline,
            roots_probe,
            process_probe,
            error,
        )
    receipt = _seal_receipt(
        {
            "baseline_root_count": len(baseline),
            "baseline_roots_sha256": _roots_sha256(baseline),
            "case_results": results,
            "child_count": len(results),
            "contract_id": CONTRACT_ID,
            "final_state": "SEALED",
            "no_retry": True,
            "plan_sha256": plan.plan_sha256,
            "runner_invocation_count": runner_count,
            "runner_kind": plan.runner_kind,
            "schema": SCHEMA,
            "state_trace": list(STATE_TRACE),
        }
    )
    try:
        if not validate_receipt(receipt, plan):
            _fail("receipt")
        raw = canonical_receipt_bytes(receipt)
        if not validate_receipt_raw(raw, plan):
            _fail("receipt raw")
    except (MemoryError, SystemExit, KeyboardInterrupt, GeneratorExit):
        raise
    except BaseException as error:
        _raise_failure(
            plan,
            "SEAL",
            len(matrix.CASES),
            len(results),
            runner_count,
            baseline,
            roots_probe,
            process_probe,
            error,
        )
    return receipt
