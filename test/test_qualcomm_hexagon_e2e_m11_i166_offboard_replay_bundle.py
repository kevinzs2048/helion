"""Off-board integration gates for the I166 replay bundle."""

from __future__ import annotations

from dataclasses import replace
import subprocess

import pytest

from test import qualcomm_e2e_m11_i166_offboard_replay_bundle as replay


@pytest.fixture(scope="module")
def current_bundle() -> replay.OffboardReplayBundle:
    return replay.build_current_offboard_replay_bundle()


def test_current_bundle_replays_all_cases_without_physical_execution(
    current_bundle: replay.OffboardReplayBundle,
) -> None:
    assert replay.validate_bundle(current_bundle)
    assert current_bundle.authority_before == current_bundle.authority_after
    assert current_bundle.completion_before == current_bundle.completion_after
    assert current_bundle.source_before == current_bundle.source_after
    assert current_bundle.execution_mode == "OFFBOARD_REPLAY"
    assert current_bundle.physical_subprocess_executed is False
    assert current_bundle.board_contacted is False
    assert current_bundle.acceptance_authorized is False
    assert current_bundle.release_blocked is True
    assert current_bundle.replay_receipt["child_count"] == 3
    assert all(
        item["stderr_nonempty"] is True
        for item in current_bundle.replay_receipt["case_results"]
    )
    raw = replay.canonical_bundle_bytes(current_bundle)
    assert replay.validate_bundle_raw(raw, current_bundle)
    assert raw.endswith(b"\n") and not raw.endswith(b"\n\n")


@pytest.mark.parametrize(
    "field",
    (
        "execution_mode",
        "authority_plan_sha256",
        "completion_after",
        "source_after",
        "replay_receipt_raw_sha256",
        "source_files",
        "physical_subprocess_executed",
        "board_contacted",
        "acceptance_authorized",
        "release_blocked",
    ),
)
def test_bundle_semantic_tamper_and_reseal_are_rejected(
    current_bundle: replay.OffboardReplayBundle,
    field: str,
) -> None:
    if field == "execution_mode":
        value: object = "LIVE"
    elif field == "completion_after":
        value = replace(
            current_bundle.completion_after,
            output_inventory_sha256="0" * 64,
        )
    elif field == "source_files":
        value = current_bundle.source_files[:-1]
    elif field == "source_after":
        value = current_bundle.source_after[:-1]
    elif field in {
        "physical_subprocess_executed",
        "board_contacted",
        "acceptance_authorized",
    }:
        value = True
    elif field == "release_blocked":
        value = False
    else:
        value = "0" * 64
    drifted = replace(current_bundle, **{field: value})
    resealed = replace(
        drifted,
        bundle_sha256=replay._bundle_sha256(drifted),
    )
    assert not replay.validate_bundle(drifted)
    assert not replay.validate_bundle(resealed)


def test_runner_failure_still_runs_both_post_replay_probes(
    current_bundle: replay.OffboardReplayBundle,
) -> None:
    runner_calls = 0
    authority_calls = 0
    completion_calls = 0
    source_calls = 0

    def runner(*_args: object, **_kwargs: object) -> object:
        nonlocal runner_calls
        runner_calls += 1
        raise RuntimeError("attacker replay detail")

    def verifier(*_args: object) -> object:
        nonlocal authority_calls
        authority_calls += 1
        return current_bundle.authority_before

    def completion() -> replay.CompletionState:
        nonlocal completion_calls
        completion_calls += 1
        return current_bundle.completion_before

    def sources() -> tuple[replay.authority.RuntimeNode, ...]:
        nonlocal source_calls
        source_calls += 1
        return current_bundle.source_before

    with pytest.raises(replay.I166ReplayError) as captured:
        replay.build_current_offboard_replay_bundle(
            authority_verifier=verifier,
            completion_reader=completion,
            source_verifier=sources,
            replay_runner=runner,
        )
    assert runner_calls == 1
    assert authority_calls == completion_calls == source_calls == 2
    assert captured.value.stage == "composition"
    assert "attacker" not in str(captured.value)
    assert captured.value.__context__ is None
    failure = captured.value.failure
    assert failure is not None
    assert replay.validate_failure_evidence(failure)
    assert failure.replay_started is True
    assert failure.replay_succeeded is False
    assert failure.completion_after_attempted is True
    assert failure.authority_after_attempted is True
    assert failure.source_after_attempted is True
    assert failure.completion_after_verified is True
    assert failure.authority_after_verified is True
    assert failure.source_after_verified is True
    assert failure.no_retry is True
    raw = replay.canonical_failure_bytes(failure)
    assert replay.validate_failure_raw(raw, failure)
    for malformed in (
        raw[:-1],
        raw + b"\n",
        raw.replace(b"{", b"{ ", 1),
        b'{"duplicate":1,"duplicate":1}\n',
        b'\xff\n',
    ):
        assert not replay.validate_failure_raw(malformed, failure)
    drifted = replace(failure, no_retry=False)
    resealed = replace(
        drifted,
        failure_sha256=replay._failure_sha256(drifted),
    )
    assert not replay.validate_failure_evidence(drifted)
    assert not replay.validate_failure_evidence(resealed)


@pytest.mark.parametrize(
    "failed_probe",
    ("authority", "completion", "source"),
)
def test_one_post_probe_failure_does_not_skip_the_other(
    current_bundle: replay.OffboardReplayBundle,
    failed_probe: str,
) -> None:
    authority_calls = 0
    completion_calls = 0
    source_calls = 0

    def verifier(*_args: object) -> object:
        nonlocal authority_calls
        authority_calls += 1
        if failed_probe == "authority" and authority_calls == 2:
            raise RuntimeError("attacker authority detail")
        return current_bundle.authority_before

    def completion() -> replay.CompletionState:
        nonlocal completion_calls
        completion_calls += 1
        if failed_probe == "completion" and completion_calls == 2:
            raise RuntimeError("attacker completion detail")
        return current_bundle.completion_before

    def sources() -> tuple[replay.authority.RuntimeNode, ...]:
        nonlocal source_calls
        source_calls += 1
        if failed_probe == "source" and source_calls == 2:
            raise RuntimeError("attacker source detail")
        return current_bundle.source_before

    with pytest.raises(
        replay.I166ReplayError,
        match="post replay verification",
    ) as captured:
        replay.build_current_offboard_replay_bundle(
            authority_verifier=verifier,
            completion_reader=completion,
            source_verifier=sources,
        )
    assert authority_calls == completion_calls == source_calls == 2
    assert "attacker" not in str(captured.value)
    assert captured.value.__context__ is None
    failure = captured.value.failure
    assert failure is not None
    assert replay.validate_failure_evidence(failure)
    assert failure.replay_succeeded is True
    assert failure.completion_after_attempted is True
    assert failure.authority_after_attempted is True
    assert failure.source_after_attempted is True
    verified = {
        "authority": failure.authority_after_verified,
        "completion": failure.completion_after_verified,
        "source": failure.source_after_verified,
    }
    assert verified[failed_probe] is False
    assert all(
        value is True
        for probe, value in verified.items()
        if probe != failed_probe
    )


def test_post_replay_authority_drift_is_refused(
    current_bundle: replay.OffboardReplayBundle,
) -> None:
    calls = 0

    def verifier(*_args: object) -> object:
        nonlocal calls
        calls += 1
        if calls == 1:
            return current_bundle.authority_before
        changed = replace(
            current_bundle.authority_after,
            console=replace(
                current_bundle.authority_after.console,
                ctime_ns=current_bundle.authority_after.console.ctime_ns + 1,
            ),
        )
        return replace(
            changed,
            evidence_sha256=replay.authority._evidence_sha256(changed),
        )

    with pytest.raises(
        replay.I166ReplayError,
        match="post replay drift",
    ) as captured:
        replay.build_current_offboard_replay_bundle(
            authority_verifier=verifier,
        )
    assert calls == 2
    failure = captured.value.failure
    assert failure is not None
    assert replay.validate_failure_evidence(failure)
    assert failure.replay_succeeded is True
    assert failure.authority_after_verified is False
    assert failure.completion_after_verified is True
    assert failure.source_after_verified is True


def test_current_builder_never_invokes_subprocess(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    def reject(*_args: object, **_kwargs: object) -> object:
        calls.append("process")
        raise AssertionError("subprocess must remain unused")

    monkeypatch.setattr(subprocess, "Popen", reject)
    monkeypatch.setattr(subprocess, "run", reject)
    value = replay.build_current_offboard_replay_bundle()
    assert replay.validate_bundle(value)
    assert calls == []


def test_bundle_raw_framing_and_canonical_json_are_strict(
    current_bundle: replay.OffboardReplayBundle,
) -> None:
    raw = replay.canonical_bundle_bytes(current_bundle)
    for malformed in (
        raw[:-1],
        raw + b"\n",
        b"\xef\xbb\xbf" + raw,
        raw.replace(b"{", b"{ ", 1),
        b'{"duplicate":1,"duplicate":1}\n',
        b'{"value":NaN}\n',
        b"\xff\n",
    ):
        assert not replay.validate_bundle_raw(malformed, current_bundle)
