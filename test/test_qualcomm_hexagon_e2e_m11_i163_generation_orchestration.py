"""Off-board integration and failure gates for I163 orchestration."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import subprocess

import pytest

from test import qualcomm_e2e_m11_i150_installed_utf8_matrix_contract as matrix
from test import (
    qualcomm_e2e_m11_i159_fresh_exact46_connected_physical_board_once as physical,
)
from test import qualcomm_e2e_m11_i163_generation_orchestration as orchestration


SNAPSHOT = Path(
    "/home/kevin/.cache/huggingface/hub/"
    "models--openai-community--gpt2/snapshots/"
    "607a30d783dfa663caf39e06633721c8d4cfcd7e"
)
CONSOLE = physical.FRESH_TARGET / "bin/helion-qualcomm-gpt2"
CWD = physical.DEFAULT_OUTPUT / "run-cwd"


def _environment() -> dict[str, str]:
    return {
        "HF_HUB_OFFLINE": "1",
        "PATH": f"{physical.FRESH_TARGET}/bin:/usr/bin:/bin",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "VIRTUAL_ENV": str(physical.FRESH_TARGET),
    }


def _plan() -> orchestration.GenerationPlan:
    return orchestration.build_plan(
        CONSOLE,
        SNAPSHOT,
        CWD,
        _clean_roots(),
        _environment(),
        "REPLAY",
    )


def _replay_runner(
    command: tuple[str, ...],
    _cwd: Path,
    _environment_value: dict[str, str],
    _timeout: int,
) -> subprocess.CompletedProcess[bytes]:
    index = _plan().commands.index(command)
    case = matrix.CASES[index]
    stdout = (physical.DEFAULT_OUTPUT / f"{index}-{case.name}.stdout").read_bytes()
    stderr = (physical.DEFAULT_OUTPUT / f"{index}-{case.name}.stderr").read_bytes()
    return subprocess.CompletedProcess(command, 0, stdout, stderr)


def _clean_roots() -> tuple[str, ...]:
    return ("owned-cache-a", "owned-cache-b")


def _clean_processes() -> tuple[
    tuple[tuple[int, str], ...],
    tuple[tuple[int, str], ...],
]:
    return (), ()


def test_plan_is_canonical_and_environment_is_fail_closed() -> None:
    plan = _plan()
    assert orchestration.validate_plan(plan)
    assert plan.commands == tuple(
        physical.console_argv(SNAPSHOT, case) for case in matrix.CASES
    )
    assert len(plan.plan_sha256) == 64
    for key in ("PYTHONPATH", "PYTHONHOME"):
        environment = dict(plan.environment)
        environment[key] = "/attacker"
        drifted = replace(plan, environment=tuple(sorted(environment.items())))
        resealed = replace(
            drifted,
            plan_sha256=orchestration._plan_sha256(drifted),
        )
        with pytest.raises(orchestration.I163OrchestrationError):
            orchestration.validate_plan(resealed)


def test_subprocess_environment_is_exact_and_fully_sealed() -> None:
    environment = {
        **orchestration.SUBPROCESS_REQUIRED_ENVIRONMENT,
        "PATH": f"{physical.FRESH_TARGET}/bin:/usr/bin:/bin",
        "VIRTUAL_ENV": str(physical.FRESH_TARGET),
    }
    plan = orchestration.build_plan(
        CONSOLE,
        SNAPSHOT,
        CWD,
        _clean_roots(),
        environment,
        "SUBPROCESS",
    )
    assert orchestration.validate_plan(plan)
    for key in (*orchestration.SUBPROCESS_REQUIRED_ENVIRONMENT, "PATH"):
        drifted_environment = dict(plan.environment)
        drifted_environment[key] += ":attacker"
        drifted = replace(
            plan,
            environment=tuple(sorted(drifted_environment.items())),
        )
        resealed = replace(
            drifted,
            plan_sha256=orchestration._plan_sha256(drifted),
        )
        with pytest.raises(orchestration.I163OrchestrationError):
            orchestration.validate_plan(resealed)


def test_current_physical_logs_replay_to_canonical_receipt() -> None:
    plan = _plan()
    calls: list[tuple[str, ...]] = []

    def runner(
        command: tuple[str, ...],
        cwd: Path,
        environment: dict[str, str],
        timeout: int,
    ) -> subprocess.CompletedProcess[bytes]:
        calls.append(command)
        assert cwd == CWD
        assert environment == _environment()
        assert timeout == orchestration.CHILD_TIMEOUT_SECONDS
        return _replay_runner(command, cwd, environment, timeout)

    receipt = orchestration.orchestrate(
        plan,
        runner,
        _clean_roots,
        _clean_processes,
    )
    assert orchestration.validate_receipt(receipt, plan)
    assert calls == list(plan.commands)
    assert receipt["child_count"] == 3
    assert receipt["runner_invocation_count"] == 3
    assert all(result["stderr_nonempty"] for result in receipt["case_results"])


@pytest.mark.parametrize("failed_index", range(3))
def test_runner_failure_stops_once_and_records_no_retry(failed_index: int) -> None:
    plan = _plan()
    calls = 0

    def runner(
        command: tuple[str, ...],
        cwd: Path,
        environment: dict[str, str],
        timeout: int,
    ) -> subprocess.CompletedProcess[bytes]:
        nonlocal calls
        index = calls
        calls += 1
        if index == failed_index:
            raise RuntimeError("attacker controlled detail")
        return _replay_runner(command, cwd, environment, timeout)

    with pytest.raises(orchestration.I163OrchestrationError) as captured:
        orchestration.orchestrate(
            plan,
            runner,
            _clean_roots,
            _clean_processes,
        )
    failure = captured.value.failure
    assert failure is not None
    assert failure.failed_index == failed_index
    assert failure.completed_count == failed_index
    assert failure.runner_invocation_count == failed_index + 1
    assert failure.cleanup_complete is True
    assert failure.no_retry is True
    assert calls == failed_index + 1
    assert "attacker controlled detail" not in str(captured.value)


@pytest.mark.parametrize("kind", ("roots", "cli", "runner"))
def test_post_child_resource_drift_is_failure_evidence(kind: str) -> None:
    plan = _plan()
    root_calls = 0
    process_calls = 0

    def roots() -> tuple[str, ...]:
        nonlocal root_calls
        root_calls += 1
        if kind == "roots" and root_calls == 3:
            return (*_clean_roots(), "leak")
        return _clean_roots()

    def processes() -> tuple[tuple[tuple[int, str], ...], tuple[tuple[int, str], ...]]:
        nonlocal process_calls
        process_calls += 1
        if process_calls == 3 and kind == "cli":
            return ((123, "cli"),), ()
        if process_calls == 3 and kind == "runner":
            return (), ((456, "runner"),)
        return _clean_processes()

    with pytest.raises(orchestration.I163OrchestrationError) as captured:
        orchestration.orchestrate(plan, _replay_runner, roots, processes)
    assert captured.value.failure is not None
    assert captured.value.failure.failed_index == 0
    assert captured.value.failure.completed_count == 0
    assert captured.value.failure.no_retry is True


@pytest.mark.parametrize(
    "field",
    ("plan_sha256", "runner_kind", "runner_invocation_count", "case_results"),
)
def test_receipt_tamper_is_rejected(field: str) -> None:
    plan = _plan()
    receipt = orchestration.orchestrate(
        plan,
        _replay_runner,
        _clean_roots,
        _clean_processes,
    )
    if field == "case_results":
        tampered = {**receipt, field: receipt[field][:-1]}
    elif field == "runner_invocation_count":
        tampered = {**receipt, field: 2}
    else:
        tampered = {**receipt, field: "0" * 64}
    assert not orchestration.validate_receipt(tampered, plan)


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("console", None),
        ("snapshot", "\ud800"),
        ("expected_roots", (1,)),
        ("environment", (("PATH",),)),
        ("commands", (None,)),
        ("timeout_seconds", True),
        ("plan_sha256", "\ud800" * 64),
    ),
)
def test_malformed_plan_is_normalized_to_i163(
    field: str,
    value: object,
) -> None:
    malformed = replace(_plan(), **{field: value})
    with pytest.raises(orchestration.I163OrchestrationError) as captured:
        orchestration.validate_plan(malformed)
    assert type(captured.value) is orchestration.I163OrchestrationError


def test_preflight_root_mismatch_has_structured_failure() -> None:
    plan = _plan()
    root_calls = 0
    process_calls = 0
    runner_calls = 0

    def roots() -> tuple[str, ...]:
        nonlocal root_calls
        root_calls += 1
        if root_calls == 1:
            return ("unexpected-root",)
        return _clean_roots()

    def processes() -> tuple[
        tuple[tuple[int, str], ...],
        tuple[tuple[int, str], ...],
    ]:
        nonlocal process_calls
        process_calls += 1
        return _clean_processes()

    def runner(*_args: object) -> subprocess.CompletedProcess[bytes]:
        nonlocal runner_calls
        runner_calls += 1
        raise AssertionError("runner must not start")

    with pytest.raises(orchestration.I163OrchestrationError) as captured:
        orchestration.orchestrate(plan, runner, roots, processes)
    failure = captured.value.failure
    assert failure is not None
    assert orchestration.validate_failure_evidence(failure, plan)
    assert failure.stage == "PREFLIGHT"
    assert failure.failed_index == -1
    assert failure.cleanup_roots_verified is True
    assert failure.cleanup_processes_verified is True
    assert root_calls == 2
    assert process_calls == 1
    assert runner_calls == 0


def test_failure_cleanup_probes_are_independently_attempted() -> None:
    plan = _plan()
    root_calls = 0
    process_calls = 0
    original = RuntimeError("runner attacker detail")

    def roots() -> tuple[str, ...]:
        nonlocal root_calls
        root_calls += 1
        if root_calls == 3:
            raise RuntimeError("root probe attacker detail")
        return _clean_roots()

    def processes() -> tuple[
        tuple[tuple[int, str], ...],
        tuple[tuple[int, str], ...],
    ]:
        nonlocal process_calls
        process_calls += 1
        return _clean_processes()

    def runner(*_args: object) -> subprocess.CompletedProcess[bytes]:
        raise original

    with pytest.raises(orchestration.I163OrchestrationError) as captured:
        orchestration.orchestrate(plan, runner, roots, processes)
    failure = captured.value.failure
    assert failure is not None
    assert orchestration.validate_failure_evidence(failure, plan)
    assert failure.stage == "CASE"
    assert failure.cleanup_roots_verified is False
    assert failure.cleanup_processes_verified is True
    assert failure.cleanup_complete is False
    assert captured.value.__cause__ is original
    assert root_calls == 3
    assert process_calls == 3
    assert "attacker detail" not in str(captured.value)


def test_final_resource_drift_has_finalize_failure() -> None:
    plan = _plan()
    root_calls = 0
    process_calls = 0

    def roots() -> tuple[str, ...]:
        nonlocal root_calls
        root_calls += 1
        if root_calls == 8:
            return tuple(sorted((*_clean_roots(), "late-root")))
        return _clean_roots()

    def processes() -> tuple[
        tuple[tuple[int, str], ...],
        tuple[tuple[int, str], ...],
    ]:
        nonlocal process_calls
        process_calls += 1
        return _clean_processes()

    with pytest.raises(orchestration.I163OrchestrationError) as captured:
        orchestration.orchestrate(plan, _replay_runner, roots, processes)
    failure = captured.value.failure
    assert failure is not None
    assert orchestration.validate_failure_evidence(failure, plan)
    assert failure.stage == "FINALIZE"
    assert failure.failed_index == 3
    assert failure.completed_count == 3
    assert failure.runner_invocation_count == 3
    assert failure.cleanup_complete is True
    assert root_calls == 9
    assert process_calls == 9


def _reseal_receipt(
    receipt: dict[str, object],
    field: str,
    value: object,
) -> dict[str, object]:
    unsigned = {
        key: item
        for key, item in receipt.items()
        if key not in {"receipt_domain_sha256", "receipt_self_sha256"}
    }
    unsigned[field] = value
    return orchestration._seal_receipt(unsigned)


def test_receipt_raw_is_canonical_and_strict() -> None:
    plan = _plan()
    receipt = orchestration.orchestrate(
        plan,
        _replay_runner,
        _clean_roots,
        _clean_processes,
    )
    raw = orchestration.canonical_receipt_bytes(receipt)
    assert raw.endswith(b"\n") and not raw.endswith(b"\n\n")
    assert orchestration.validate_receipt_raw(raw, plan)
    for malformed in (
        raw[:-1],
        raw + b"\n",
        b"\xef\xbb\xbf" + raw,
        raw.replace(b"{", b"{ ", 1),
        b'{"duplicate":1,"duplicate":1}\n',
        b'{"value":NaN}\n',
        b"\xff\n",
    ):
        assert not orchestration.validate_receipt_raw(malformed, plan)


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("baseline_root_count", True),
        ("baseline_roots_sha256", "0" * 64),
        ("child_count", True),
        ("runner_invocation_count", True),
        ("state_trace", list(reversed(orchestration.STATE_TRACE))),
    ),
)
def test_semantically_tampered_resealed_receipt_is_rejected(
    field: str,
    value: object,
) -> None:
    plan = _plan()
    receipt = orchestration.orchestrate(
        plan,
        _replay_runner,
        _clean_roots,
        _clean_processes,
    )
    resealed = _reseal_receipt(receipt, field, value)
    assert not orchestration.validate_receipt(resealed, plan)
    assert not orchestration.validate_receipt_raw(
        orchestration.canonical_receipt_bytes(resealed),
        plan,
    )


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("stage", "UNKNOWN"),
        ("failed_index", True),
        ("runner_invocation_count", True),
        ("cleanup_roots_verified", 1),
        ("cleanup_complete", False),
        ("error_class_sha256", "z" * 64),
    ),
)
def test_failure_evidence_type_and_truth_table_is_strict(
    field: str,
    value: object,
) -> None:
    plan = _plan()

    def runner(*_args: object) -> subprocess.CompletedProcess[bytes]:
        raise RuntimeError("expected")

    with pytest.raises(orchestration.I163OrchestrationError) as captured:
        orchestration.orchestrate(
            plan,
            runner,
            _clean_roots,
            _clean_processes,
        )
    failure = captured.value.failure
    assert failure is not None
    assert orchestration.validate_failure_evidence(failure, plan)
    assert not orchestration.validate_failure_evidence(
        replace(failure, **{field: value}),
        plan,
    )
