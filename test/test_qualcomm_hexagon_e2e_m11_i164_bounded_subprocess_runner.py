"""Host-only gates for the I164 bounded subprocess runner."""

from __future__ import annotations

import errno
import os
from pathlib import Path
import subprocess
import time

import pytest

from test import qualcomm_e2e_m11_i150_installed_utf8_matrix_contract as matrix
from test import qualcomm_e2e_m11_i163_generation_orchestration as orchestration
from test import qualcomm_e2e_m11_i164_bounded_subprocess_runner as runner


PYTHON = Path("/home/kevin/miniconda3/envs/main/bin/python")


def _environment() -> dict[str, str]:
    return {
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "PATH": "/usr/bin:/bin",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
    }


class RecordingPopen:
    def __init__(self) -> None:
        self.calls: list[tuple[tuple[object, ...], dict[str, object]]] = []
        self.processes: list[subprocess.Popen[bytes]] = []

    def __call__(self, *args: object, **kwargs: object) -> object:
        self.calls.append((args, kwargs))
        process = subprocess.Popen(*args, **kwargs)
        self.processes.append(process)
        return process


class CloseAfterEffect:
    def __init__(self, stream: object) -> None:
        self.stream = stream
        self.close_calls = 0

    @property
    def closed(self) -> bool:
        return self.stream.closed

    def fileno(self) -> int:
        return self.stream.fileno()

    def close(self) -> None:
        self.close_calls += 1
        self.stream.close()
        raise RuntimeError("attacker close detail")


def _command(source: str) -> tuple[str, ...]:
    return (str(PYTHON), "-I", "-S", "-B", "-c", source)


def test_success_is_exact_and_launch_contract_is_restricted(
    tmp_path: Path,
) -> None:
    recording = RecordingPopen()
    command = _command(
        "import os;os.write(1,b'hello');os.write(2,b'compiler log')"
    )
    completed = runner.run_bounded_child(
        command,
        tmp_path,
        _environment(),
        10,
        popen_factory=recording,
    )
    assert type(completed) is subprocess.CompletedProcess
    assert completed.args == command
    assert completed.returncode == 0
    assert completed.stdout == b"hello"
    assert completed.stderr == b"compiler log"
    assert len(recording.calls) == len(recording.processes) == 1
    positional, keywords = recording.calls[0]
    assert positional == (command,)
    assert keywords == {
        "close_fds": True,
        "cwd": tmp_path,
        "env": _environment(),
        "shell": False,
        "start_new_session": True,
        "stderr": subprocess.PIPE,
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.PIPE,
    }
    process = recording.processes[0]
    assert process.poll() == 0
    assert process.stdout is not None and process.stdout.closed
    assert process.stderr is not None and process.stderr.closed


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("command", ("relative",)),
        ("command", (str(PYTHON), "bad\x00argument")),
        ("cwd", Path("relative")),
        ("environment", {"PYTHONPATH": "/attacker"}),
        ("environment", {"BAD=KEY": "value"}),
        ("environment", {"BAD": "\ud800"}),
        ("timeout", True),
        ("timeout", 0),
        ("timeout", runner.MAX_TIMEOUT_SECONDS + 1),
    ),
)
def test_invalid_request_refuses_before_spawn(
    tmp_path: Path,
    field: str,
    value: object,
) -> None:
    request: dict[str, object] = {
        "command": _command("pass"),
        "cwd": tmp_path,
        "environment": _environment(),
        "timeout": 10,
    }
    request[field] = value
    recording = RecordingPopen()
    with pytest.raises(runner.I164RunnerError) as captured:
        runner.run_bounded_child(
            request["command"],
            request["cwd"],
            request["environment"],
            request["timeout"],
            popen_factory=recording,
        )
    assert captured.value.cleanup_complete is True
    assert recording.calls == recording.processes == []


def test_timeout_kills_owned_session_and_closes_pipes(tmp_path: Path) -> None:
    recording = RecordingPopen()
    started = time.monotonic()
    with pytest.raises(runner.I164RunnerError, match="timeout") as captured:
        runner.run_bounded_child(
            _command("import time;time.sleep(30)"),
            tmp_path,
            _environment(),
            1,
            popen_factory=recording,
        )
    assert time.monotonic() - started < 5
    assert captured.value.cleanup_complete is True
    assert len(recording.processes) == 1
    process = recording.processes[0]
    assert process.poll() is not None
    with pytest.raises(ProcessLookupError):
        os.kill(process.pid, 0)
    assert process.stdout is not None and process.stdout.closed
    assert process.stderr is not None and process.stderr.closed


def test_stdout_limit_kills_child_without_returning_partial_data(
    tmp_path: Path,
) -> None:
    recording = RecordingPopen()
    source = (
        "import os,time;"
        f"os.write(1,b'x'*{runner.MAX_STDOUT_BYTES + 1});"
        "time.sleep(30)"
    )
    with pytest.raises(runner.I164RunnerError, match="stdout limit") as captured:
        runner.run_bounded_child(
            _command(source),
            tmp_path,
            _environment(),
            10,
            popen_factory=recording,
        )
    assert captured.value.cleanup_complete is True
    process = recording.processes[0]
    assert process.poll() is not None
    with pytest.raises(ProcessLookupError):
        os.kill(process.pid, 0)
    assert process.stdout is not None and process.stdout.closed
    assert process.stderr is not None and process.stderr.closed


def test_normal_parent_exit_with_background_descendant_is_refused(
    tmp_path: Path,
) -> None:
    recording = RecordingPopen()
    pid_file = tmp_path / "descendant.pid"
    child = "import time;time.sleep(30)"
    source = (
        "import pathlib,subprocess,sys;"
        "p=subprocess.Popen([sys.executable,'-I','-S','-B','-c',"
        f"{child!r}],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL);"
        f"pathlib.Path({str(pid_file)!r}).write_text(str(p.pid))"
    )
    with pytest.raises(
        runner.I164RunnerError,
        match="descendant process",
    ) as captured:
        runner.run_bounded_child(
            _command(source),
            tmp_path,
            _environment(),
            10,
            popen_factory=recording,
        )
    descendant_pid = int(pid_file.read_text())
    assert captured.value.cleanup_complete is True
    assert recording.processes[0].poll() == 0
    with pytest.raises(ProcessLookupError):
        os.kill(descendant_pid, 0)


def test_stdout_and_stderr_are_drained_without_pipe_deadlock(
    tmp_path: Path,
) -> None:
    size = 512 * 1024
    source = (
        "import os;"
        f"os.write(1,b'o'*{size});"
        f"os.write(2,b'e'*{size})"
    )
    completed = runner.run_bounded_child(
        _command(source),
        tmp_path,
        _environment(),
        10,
    )
    assert completed.returncode == 0
    assert completed.stdout == b"o" * size
    assert completed.stderr == b"e" * size


def test_stderr_limit_is_independent_and_kills_child(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(runner, "MAX_STDERR_BYTES", 32)
    recording = RecordingPopen()
    source = "import os,time;os.write(2,b'e'*33);time.sleep(30)"
    with pytest.raises(runner.I164RunnerError, match="stderr limit") as captured:
        runner.run_bounded_child(
            _command(source),
            tmp_path,
            _environment(),
            10,
            popen_factory=recording,
        )
    assert captured.value.cleanup_complete is True
    process = recording.processes[0]
    assert process.poll() is not None
    assert process.stdout is not None and process.stdout.closed
    assert process.stderr is not None and process.stderr.closed


def test_both_output_limits_are_inclusive(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(runner, "MAX_STDOUT_BYTES", 64)
    monkeypatch.setattr(runner, "MAX_STDERR_BYTES", 64)
    source = "import os;os.write(1,b'o'*64);os.write(2,b'e'*64)"
    completed = runner.run_bounded_child(
        _command(source),
        tmp_path,
        _environment(),
        10,
    )
    assert completed.stdout == b"o" * 64
    assert completed.stderr == b"e" * 64


@pytest.mark.parametrize(
    "injected",
    (BlockingIOError(), OSError(errno.EINTR, "x")),
)
def test_transient_pipe_read_error_is_retried(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    injected: BaseException,
) -> None:
    original_read = runner.os.read
    calls = 0

    def read(descriptor: int, size: int) -> bytes:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise injected
        return original_read(descriptor, size)

    recording = RecordingPopen()

    def factory(*args: object, **kwargs: object) -> object:
        process = recording(*args, **kwargs)
        monkeypatch.setattr(runner.os, "read", read)
        return process

    completed = runner.run_bounded_child(
        _command("import os;os.write(1,b'ok')"),
        tmp_path,
        _environment(),
        10,
        popen_factory=factory,
    )
    assert completed.stdout == b"ok"
    assert calls >= 2


def test_launch_failure_is_normalized_without_attacker_text(
    tmp_path: Path,
) -> None:
    calls = 0

    def reject(*_args: object, **_kwargs: object) -> object:
        nonlocal calls
        calls += 1
        raise RuntimeError("attacker launch detail")

    with pytest.raises(runner.I164RunnerError) as captured:
        runner.run_bounded_child(
            _command("pass"),
            tmp_path,
            _environment(),
            10,
            popen_factory=reject,
        )
    assert calls == 1
    assert captured.value.reason == "child execution"
    assert captured.value.cleanup_complete is True
    assert "attacker" not in str(captured.value)
    assert captured.value.__cause__ is None
    assert captured.value.__context__ is None


def test_pipe_close_after_effect_is_proven_closed(
    tmp_path: Path,
) -> None:
    recording = RecordingPopen()
    wrappers: list[CloseAfterEffect] = []

    def factory(*args: object, **kwargs: object) -> object:
        process = recording(*args, **kwargs)
        for name in ("stdout", "stderr"):
            wrapped = CloseAfterEffect(getattr(process, name))
            setattr(process, name, wrapped)
            wrappers.append(wrapped)
        return process

    completed = runner.run_bounded_child(
        _command("import os;os.write(1,b'ok')"),
        tmp_path,
        _environment(),
        10,
        popen_factory=factory,
    )
    assert completed.stdout == b"ok"
    assert [wrapper.close_calls for wrapper in wrappers] == [1, 1]
    assert all(wrapper.closed for wrapper in wrappers)


def test_fatal_body_error_still_reaps_child_and_then_propagates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recording = RecordingPopen()

    def interrupt(*_args: object, **_kwargs: object) -> object:
        raise KeyboardInterrupt

    monkeypatch.setattr(runner, "_drain_pipes", interrupt)
    with pytest.raises(KeyboardInterrupt):
        runner.run_bounded_child(
            _command("import time;time.sleep(30)"),
            tmp_path,
            _environment(),
            10,
            popen_factory=recording,
        )
    process = recording.processes[0]
    assert process.poll() is not None
    assert process.stdout is not None and process.stdout.closed
    assert process.stderr is not None and process.stderr.closed


def test_ownership_probe_failure_closes_pipes_and_refuses_unproven_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recording = RecordingPopen()

    def reject_getpgid(_pid: int) -> int:
        raise RuntimeError("attacker identity detail")

    def factory(*args: object, **kwargs: object) -> object:
        process = recording(*args, **kwargs)
        monkeypatch.setattr(runner.os, "getpgid", reject_getpgid)
        return process

    with pytest.raises(runner.I164RunnerError) as captured:
        runner.run_bounded_child(
            _command("import time;time.sleep(30)"),
            tmp_path,
            _environment(),
            10,
            popen_factory=factory,
        )
    process = recording.processes[0]
    assert captured.value.cleanup_complete is False
    assert "attacker" not in str(captured.value)
    assert process.poll() is not None
    assert process.stdout is not None and process.stdout.closed
    assert process.stderr is not None and process.stderr.closed


@pytest.mark.parametrize("fault", ("selector", "read"))
def test_post_ownership_io_failure_kills_group_and_closes_pipes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fault: str,
) -> None:
    recording = RecordingPopen()
    reject_calls = 0

    def reject(*_args: object, **_kwargs: object) -> object:
        nonlocal reject_calls
        reject_calls += 1
        raise RuntimeError("attacker io detail")

    def factory(*args: object, **kwargs: object) -> object:
        process = recording(*args, **kwargs)
        if fault == "selector":
            monkeypatch.setattr(runner.selectors, "DefaultSelector", reject)
        else:
            monkeypatch.setattr(runner.os, "read", reject)
        return process

    with pytest.raises(runner.I164RunnerError) as captured:
        source = "import os,time;os.write(1,b'x');time.sleep(30)"
        runner.run_bounded_child(
            _command(source),
            tmp_path,
            _environment(),
            10,
            popen_factory=factory,
        )
    process = recording.processes[0]
    assert reject_calls == 1
    assert captured.value.cleanup_complete is True
    assert "attacker" not in str(captured.value)
    assert process.poll() is not None
    assert process.stdout is not None and process.stdout.closed
    assert process.stderr is not None and process.stderr.closed


def test_i163_composes_three_real_bounded_synthetic_children(
    tmp_path: Path,
) -> None:
    environment_root = tmp_path / "synthetic-venv"
    console = environment_root / "bin" / "helion-qualcomm-gpt2"
    console.parent.mkdir(parents=True)
    outputs = {
        case.prompt.encode("utf-8").hex(): case.expected_stdout.hex()
        for case in matrix.CASES
    }
    source = (
        f"#!{PYTHON}\n"
        "import sys\n"
        f"outputs={outputs!r}\n"
        "prompt=sys.argv[sys.argv.index('--prompt')+1]\n"
        "sys.stdout.buffer.write(bytes.fromhex(outputs[prompt.encode().hex()]))\n"
        "sys.stderr.buffer.write(b'synthetic compiler log\\n')\n"
    )
    console.write_text(source, encoding="ascii")
    console.chmod(0o755)
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    environment = {
        **orchestration.SUBPROCESS_REQUIRED_ENVIRONMENT,
        "PATH": f"{environment_root}/bin:/usr/bin:/bin",
        "VIRTUAL_ENV": str(environment_root),
    }
    expected_roots = ("synthetic-owned-root",)
    plan = orchestration.build_plan(
        console,
        snapshot,
        cwd,
        expected_roots,
        environment,
        "SUBPROCESS",
    )
    receipt = orchestration.orchestrate(
        plan,
        runner.run_bounded_child,
        lambda: expected_roots,
        lambda: ((), ()),
    )
    assert orchestration.validate_receipt(receipt, plan)
    assert orchestration.validate_receipt_raw(
        orchestration.canonical_receipt_bytes(receipt),
        plan,
    )
    assert receipt["runner_kind"] == "SUBPROCESS"
    assert receipt["runner_invocation_count"] == len(matrix.CASES)
    assert all(
        item["stderr_nonempty"] is True
        for item in receipt["case_results"]
    )
