"""Board-free gates for the I157 one-shot physical parent."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from test import qualcomm_e2e_m11_i150_installed_utf8_matrix_contract as matrix
from test import qualcomm_e2e_m11_i157_fresh_exact46_physical_board_once as parent


SNAPSHOT = Path(
    "/home/kevin/.cache/huggingface/hub/"
    "models--openai-community--gpt2/snapshots/"
    "607a30d783dfa663caf39e06633721c8d4cfcd7e"
)


def _physical_environment() -> tuple[object, dict[str, object]]:
    return object(), {
        "device": parent.BOARD_DEVICE,
        "ndk_root": "/fixed/android-ndk-r27c",
    }


def _physical_tooling() -> tuple[tuple[str, object], ...]:
    return (("ndk_version", "fixed-r27c"),)


def _file_binding(name: str, raw: bytes) -> dict[str, object]:
    return {
        "name": name,
        "sha256": parent.hashlib.sha256(raw).hexdigest(),
        "size": len(raw),
    }


def test_preboard_evidence_is_exact_and_board_free(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        parent,
        "_validated_physical_environment",
        lambda _snapshot: _physical_environment(),
    )
    monkeypatch.setattr(parent, "_physical_tooling", _physical_tooling)
    value = parent.build_preboard_evidence(Path.cwd(), SNAPSHOT)
    assert value.device == parent.BOARD_DEVICE
    assert value.board_contacted is False
    assert value.physical_board_executed is False
    assert value.explicit_go_required is True
    assert value.host_receipt_raw_sha256 == parent.HOST_RECEIPT_RAW_SHA256
    assert dict(value.physical_environment)["device"] == parent.BOARD_DEVICE
    assert len(value.commands) == len(matrix.CASES) == 3
    assert tuple(command[4] for command in value.commands) == tuple(
        case.prompt for case in matrix.CASES
    )


def test_main_requires_explicit_arm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(parent.ARM_ENV, raising=False)
    with pytest.raises(parent.I157PhysicalError, match="arm environment"):
        parent.main()


def test_main_passes_exact_three_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    output = "/home/kevin/.helion/i157-test-output"
    calls: list[tuple[Path, Path, Path]] = []

    def execute(repo: Path, selected: Path, snapshot: Path) -> Path:
        calls.append((repo, selected, snapshot))
        return selected / parent.RECEIPT_NAME

    monkeypatch.setenv(parent.ARM_ENV, "1")
    monkeypatch.setenv(parent.OUTPUT_ENV, output)
    monkeypatch.setenv(parent.SNAPSHOT_ENV, str(SNAPSHOT))
    monkeypatch.setattr(parent, "execute_physical_once", execute)
    assert parent.main() == 0
    assert calls == [
        (
            Path(parent.__file__).resolve().parents[1],
            Path(output),
            SNAPSHOT,
        )
    ]


def test_physical_environment_failure_is_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def reject(_snapshot: Path) -> tuple[object, dict[str, object]]:
        raise RuntimeError("attacker controlled detail")

    monkeypatch.setattr(parent.old, "_physical_environment", reject)
    with pytest.raises(parent.I157PhysicalError, match="physical environment"):
        parent._validated_physical_environment(SNAPSHOT)


def test_tool_file_evidence_binds_link_and_resolved_bytes(tmp_path: Path) -> None:
    target = tmp_path / "tool-v1"
    target.write_bytes(b"tool payload\n")
    target.chmod(0o755)
    logical = tmp_path / "tool"
    logical.symlink_to(target.name)
    value = parent._tool_file_evidence("compiler", logical)
    assert value["compiler_path"] == str(logical)
    assert value["compiler_link_target"] == target.name
    assert value["compiler_resolved_path"] == str(target)
    assert value["compiler_sha256"] == parent.hashlib.sha256(
        b"tool payload\n"
    ).hexdigest()
    target.write_bytes(b"drift payload")
    target.chmod(0o755)
    assert parent._tool_file_evidence("compiler", logical) != value


def test_create_output_closes_parent_once_and_returns_owned_fd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = tmp_path / "state"
    repo = tmp_path / "repo"
    state.mkdir()
    repo.mkdir()
    monkeypatch.setattr(parent.host, "TARGET", state / "target")
    monkeypatch.setattr(parent.host, "EVIDENCE", state / "creation")
    monkeypatch.setattr(parent.host, "HOST_EVIDENCE", state / "host")
    output = state / "physical"
    monkeypatch.setattr(parent, "DEFAULT_OUTPUT", output)
    descriptor, device, inode = parent._create_output(output, repo)
    try:
        observed = os.fstat(descriptor)
        assert (observed.st_dev, observed.st_ino) == (device, inode)
        assert output.is_dir()
    finally:
        os.close(descriptor)


def test_environment_drift_refuses_before_output_creation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    preboard = parent.PreboardEvidence(
        parent.CONTRACT_ID,
        parent.BOARD_DEVICE,
        parent.HOST_RECEIPT_RAW_SHA256,
        parent.HOST_RECEIPT_SELF_SHA256,
        parent.host.INSTALL_PLAN_SHA256,
        "0" * 64,
        (),
        (),
        (),
        (("device", parent.BOARD_DEVICE), ("ndk_version", "r27c-a")),
        _physical_tooling(),
        False,
        False,
        True,
    )
    created: list[Path] = []
    monkeypatch.setattr(parent, "build_preboard_evidence", lambda *_: preboard)
    monkeypatch.setattr(
        parent,
        "_validated_physical_environment",
        lambda _snapshot: (
            object(),
            {"device": parent.BOARD_DEVICE, "ndk_version": "r27c-b"},
        ),
    )
    monkeypatch.setattr(parent, "_physical_tooling", _physical_tooling)
    monkeypatch.setattr(
        parent,
        "_create_output",
        lambda output, _repo: created.append(output),
    )
    with pytest.raises(parent.I157PhysicalError, match="environment drift"):
        parent.execute_physical_once(Path.cwd(), parent.DEFAULT_OUTPUT, SNAPSHOT)
    assert created == []


def test_case_result_rejects_wrong_bytes() -> None:
    case = matrix.CASES[0]
    completed = parent.subprocess.CompletedProcess(
        parent.console_argv(SNAPSHOT, case),
        0,
        b"wrong",
        b"",
    )
    with pytest.raises(parent.I157PhysicalError, match="ascii child result"):
        parent._case_result(
            case,
            parent.console_argv(SNAPSHOT, case),
            completed,
            (),
            (),
            (),
            (),
            {"name": "stdout", "sha256": "0" * 64, "size": 5},
            {"name": "stderr", "sha256": "0" * 64, "size": 0},
        )


def test_case_receipt_binding_is_exact() -> None:
    case = matrix.CASES[1]
    command = parent.console_argv(SNAPSHOT, case)
    value = parent._case_result(
        case,
        command,
        parent.subprocess.CompletedProcess(command, 0, case.expected_stdout, b""),
        (),
        (),
        (),
        (),
        _file_binding("1-cjk.stdout", case.expected_stdout),
        _file_binding("1-cjk.stderr", b""),
    )
    assert parent._valid_case_result(value, 1, case, SNAPSHOT)
    bad_stdout = {**value["stdout"], "sha256": "0" * 64}
    assert not parent._valid_case_result(
        {**value, "stdout": bad_stdout},
        1,
        case,
        SNAPSHOT,
    )
