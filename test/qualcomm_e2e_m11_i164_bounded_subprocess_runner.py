"""Bounded, process-group-owned subprocess runner for I163."""

from __future__ import annotations

import errno
import os
from pathlib import Path
import selectors
import signal
import subprocess
import time
from typing import Callable, NoReturn


CONTRACT_ID = "helion.qualcomm.e2e.m11.i164.bounded-subprocess-runner.v1"
MAX_ARGUMENTS = 64
MAX_ARGUMENT_BYTES = 64 * 1024
MAX_ENVIRONMENT_ITEMS = 64
MAX_ENVIRONMENT_BYTES = 64 * 1024
MAX_STDOUT_BYTES = 1024 * 1024
MAX_STDERR_BYTES = 16 * 1024 * 1024
MAX_TIMEOUT_SECONDS = 1_800
READ_CHUNK_BYTES = 64 * 1024
TERMINATE_GRACE_SECONDS = 1


class I164RunnerError(RuntimeError):
    """A fail-closed bounded-runner refusal."""

    def __init__(self, reason: str, cleanup_complete: bool):
        super().__init__(f"i164 bounded runner refused: {reason}")
        self.reason = reason
        self.cleanup_complete = cleanup_complete


def _fail(reason: str) -> NoReturn:
    raise I164RunnerError(reason, True) from None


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


def _validate_request_fields(
    command: object,
    cwd: object,
    environment: object,
    timeout: object,
) -> tuple[tuple[str, ...], Path, dict[str, str], int]:
    if (
        type(command) is not tuple
        or not command
        or len(command) > MAX_ARGUMENTS
        or any(not _is_text(argument) for argument in command)
        or sum(len(argument.encode("utf-8")) for argument in command)
        > MAX_ARGUMENT_BYTES
        or not isinstance(cwd, Path)
        or not cwd.is_absolute()
        or str(Path(str(cwd))) != str(cwd)
        or type(environment) is not dict
        or len(environment) > MAX_ENVIRONMENT_ITEMS
        or any(
            not _is_text(key) or not _is_text(value)
            or "=" in key
            for key, value in environment.items()
        )
        or sum(
            len(key.encode("utf-8")) + len(value.encode("utf-8"))
            for key, value in environment.items()
        )
        > MAX_ENVIRONMENT_BYTES
        or "PYTHONPATH" in environment
        or "PYTHONHOME" in environment
        or type(timeout) is not int
        or not 1 <= timeout <= MAX_TIMEOUT_SECONDS
    ):
        _fail("request")
    executable = Path(command[0])
    if (
        not executable.is_absolute()
        or ".." in executable.parts
        or ".." in cwd.parts
        or str(executable) != command[0]
    ):
        _fail("executable")
    return command, cwd, dict(environment), timeout


def _validate_request(
    command: object,
    cwd: object,
    environment: object,
    timeout: object,
) -> tuple[tuple[str, ...], Path, dict[str, str], int]:
    try:
        return _validate_request_fields(command, cwd, environment, timeout)
    except I164RunnerError:
        raise
    except (MemoryError, SystemExit, KeyboardInterrupt, GeneratorExit):
        raise
    except Exception:
        _fail("request")


def _close_resources(
    selector: selectors.BaseSelector | None,
    streams: tuple[object | None, object | None],
) -> bool:
    complete = True
    if selector is not None:
        try:
            selector.close()
        except BaseException:
            complete = False
    for stream in streams:
        if not _close_stream(stream):
            complete = False
    return complete


def _descriptor_closed(descriptor: int) -> bool:
    try:
        os.fstat(descriptor)
    except OSError as error:
        return error.errno == errno.EBADF
    return False


def _close_stream(stream: object | None) -> bool:
    if stream is None or getattr(stream, "closed", None) is True:
        return True
    try:
        descriptor = stream.fileno()
        if type(descriptor) is not int or descriptor < 0:
            return False
    except BaseException:
        return False
    for _attempt in range(2):
        try:
            stream.close()
        except BaseException:
            if _descriptor_closed(descriptor):
                return True
            continue
        return _descriptor_closed(descriptor)
    return _descriptor_closed(descriptor)


def _wait_process(process: object, timeout: int) -> bool:
    try:
        result = process.wait(timeout=timeout)
        return type(result) is int
    except BaseException:
        return False


def _group_absent(group: int) -> bool:
    try:
        os.killpg(group, 0)
    except ProcessLookupError:
        return True
    except BaseException:
        return False
    return False


def _kill_owned_group(group: int, requested_signal: signal.Signals) -> bool:
    try:
        os.killpg(group, requested_signal)
    except ProcessLookupError:
        return True
    except BaseException:
        return False
    return True


def _await_group_absence(group: int) -> bool:
    deadline = time.monotonic() + TERMINATE_GRACE_SECONDS
    while time.monotonic() < deadline:
        if _group_absent(group):
            return True
        time.sleep(0.01)
    return _group_absent(group)


def _terminate_process(
    process: object | None,
    owned_group: int | None,
) -> bool:
    if process is None:
        return True
    try:
        returncode = process.poll()
    except BaseException:
        return False
    process_running = returncode is None
    if owned_group is not None and not _group_absent(owned_group):
        if not _kill_owned_group(owned_group, signal.SIGTERM):
            return False
    elif process_running:
        try:
            process.kill()
        except ProcessLookupError:
            pass
        except BaseException:
            return False
    if process_running:
        _wait_process(process, TERMINATE_GRACE_SECONDS)
    if owned_group is not None and not _group_absent(owned_group):
        if not _kill_owned_group(owned_group, signal.SIGKILL):
            return False
    else:
        try:
            still_running = process.poll() is None
            if still_running:
                process.kill()
        except ProcessLookupError:
            pass
        except BaseException:
            return False
    try:
        if process.poll() is None and not _wait_process(
            process,
            TERMINATE_GRACE_SECONDS,
        ):
            return False
    except BaseException:
        return False
    try:
        process_reaped = type(process.poll()) is int
    except BaseException:
        return False
    return (
        process_reaped
        and owned_group is not None
        and _await_group_absence(owned_group)
    )


def _append_bounded(
    buffers: dict[str, bytearray],
    name: str,
    raw: bytes,
) -> None:
    limit = MAX_STDOUT_BYTES if name == "stdout" else MAX_STDERR_BYTES
    if len(buffers[name]) + len(raw) > limit:
        _fail(f"{name} limit")
    buffers[name].extend(raw)


def _drain_pipes(
    process: object,
    selector: selectors.BaseSelector,
    timeout: int,
) -> tuple[bytes, bytes]:
    streams = {"stdout": process.stdout, "stderr": process.stderr}
    buffers = {"stdout": bytearray(), "stderr": bytearray()}
    for name, stream in streams.items():
        descriptor = stream.fileno()
        os.set_blocking(descriptor, False)
        selector.register(descriptor, selectors.EVENT_READ, name)
    deadline = time.monotonic() + timeout
    active = set(streams)
    while active:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            _fail("timeout")
        events = selector.select(remaining)
        if not events:
            if time.monotonic() >= deadline:
                _fail("timeout")
            continue
        for key, _mask in events:
            name = key.data
            try:
                raw = os.read(key.fd, READ_CHUNK_BYTES)
            except BlockingIOError:
                continue
            except OSError as error:
                if error.errno == errno.EINTR:
                    continue
                raise
            if raw:
                _append_bounded(buffers, name, raw)
            else:
                selector.unregister(key.fd)
                active.remove(name)
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        _fail("timeout")
    try:
        returncode = process.wait(timeout=remaining)
    except subprocess.TimeoutExpired:
        _fail("timeout")
    if type(returncode) is not int:
        _fail("return code")
    return bytes(buffers["stdout"]), bytes(buffers["stderr"])


PopenFactory = Callable[..., object]


def run_bounded_child(
    command: tuple[str, ...],
    cwd: Path,
    environment: dict[str, str],
    timeout: int,
    *,
    popen_factory: PopenFactory = subprocess.Popen,
) -> subprocess.CompletedProcess[bytes]:
    command, cwd, environment, timeout = _validate_request(
        command,
        cwd,
        environment,
        timeout,
    )
    process: object | None = None
    owned_group: int | None = None
    selector: selectors.BaseSelector | None = None
    streams: tuple[object | None, object | None] = (None, None)
    try:
        process = popen_factory(
            command,
            cwd=cwd,
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            shell=False,
            close_fds=True,
            start_new_session=True,
        )
        streams = process.stdout, process.stderr
        if (
            process.stdout is None
            or process.stderr is None
            or type(process.pid) is not int
            or process.pid <= 0
            or os.getpgid(process.pid) != process.pid
        ):
            _fail("process ownership")
        owned_group = process.pid
        selector = selectors.DefaultSelector()
        stdout, stderr = _drain_pipes(process, selector, timeout)
        returncode = process.poll()
        if type(returncode) is not int:
            _fail("return code")
        if not _group_absent(owned_group):
            cleanup_complete = _terminate_process(process, owned_group)
            raise I164RunnerError("descendant process", cleanup_complete)
        closed = _close_resources(selector, streams)
        selector = None
        streams = (None, None)
        if not closed:
            raise I164RunnerError("resource close", True)
        return subprocess.CompletedProcess(
            command,
            returncode,
            stdout,
            stderr,
        )
    except (MemoryError, SystemExit, KeyboardInterrupt, GeneratorExit):
        _terminate_process(process, owned_group)
        _close_resources(selector, streams)
        raise
    except BaseException as error:
        cleanup_complete = _terminate_process(process, owned_group)
        cleanup_complete = _close_resources(selector, streams) and cleanup_complete
        if isinstance(error, I164RunnerError):
            reason = error.reason
        else:
            reason = "child execution"
        failure = I164RunnerError(reason, cleanup_complete)
    raise failure from None
