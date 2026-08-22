"""Actual-binder composition for the I114 same-run FULL16 protocol."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib
import os
import stat
import sys
import types
from typing import Any, Callable, Final, NoReturn


REFUSAL: Final = "i115 r1e actual same-run binder refused"
PRIVATE_DIRECTORY: Final = (
    "/home/kevin/.helion/qualcomm-e2e-m11-i86-r0y-full16"
)
LEDGER_PATH: Final = (
    "/home/kevin/helion-int8-relay/team2/.board_lock_ledger.jsonl"
)
DIAGNOSTIC_ROOT: Final = "/home/kevin"
PARENT_DIAGNOSTIC: Final = "m11_i106_parent_stage_diagnostic.json"
CHILD_DIAGNOSTIC: Final = "m11_i106_profiled_child_exit_diagnostic.json"
MAX_DIAGNOSTIC_BYTES: Final = 32_768
REPO_ROOT: Final = "/home/kevin/helion-torch-e2e-m1"
SITE_PACKAGES: Final = (
    "/home/kevin/miniconda3/envs/main/lib/python3.11/site-packages"
)
I114_SOURCE_SHA256: Final = (
    "d6801692feb093583121e7dc3376046468dd1ddb80c306e3005bf4a021276685"
)
I86_SOURCE_SHA256: Final = (
    "ab41155c5c180535b74dd6c2a34a591f438bc29c177823826c242776fae45856"
)
I112_SOURCE_SHA256: Final = (
    "2a72f899ce7b271c9f81d12023b701d9aa02a54075fd3dfa645ac7c1fc75ad63"
)
I113_SOURCE_SHA256: Final = (
    "8c707d2d604c7af075be377a7c4b4be8cc85261a14ad43154b44eacc7572fc39"
)
DRIVER_SOURCE_SHA256: Final = (
    "3f3480e6f3e7ac39355a125a6566fa59e3c01ed03bd30918e05c5c98c299efd4"
)


class ActualSameRunBinderError(RuntimeError):
    """The I115 actual binder contract was violated."""


@dataclass(frozen=True)
class LedgerSnapshot:
    fd: int
    path: str
    device: int
    inode: int
    offset: int


def _fail() -> NoReturn:
    raise ActualSameRunBinderError(REFUSAL) from None


def build_actual_ledger_snapshot(path: Any = LEDGER_PATH) -> LedgerSnapshot:
    """Retain a nofollow descriptor and exact pre-parent append offset."""

    try:
        if type(path) is not str or path != LEDGER_PATH:
            _fail()
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
        try:
            value = os.fstat(fd)
            if (
                not stat.S_ISREG(value.st_mode) or value.st_uid != os.getuid()
                or value.st_nlink != 1 or value.st_size < 0
            ):
                _fail()
            return LedgerSnapshot(
                fd, path, value.st_dev, value.st_ino, value.st_size
            )
        except BaseException:
            os.close(fd)
            raise
    except ActualSameRunBinderError:
        raise
    except BaseException:
        _fail()


def read_exact_ledger_append(snapshot: Any) -> tuple[bytes, bytes]:
    """Read exactly two complete lines appended to the retained ledger inode."""

    try:
        if type(snapshot) is not LedgerSnapshot:
            _fail()
        value = os.fstat(snapshot.fd)
        if (
            (value.st_dev, value.st_ino) != (snapshot.device, snapshot.inode)
            or value.st_size <= snapshot.offset
        ):
            _fail()
        remaining = value.st_size - snapshot.offset
        chunks: list[bytes] = []
        offset = snapshot.offset
        while remaining:
            chunk = os.pread(snapshot.fd, remaining, offset)
            if not chunk:
                _fail()
            chunks.append(chunk)
            offset += len(chunk)
            remaining -= len(chunk)
        payload = b"".join(chunks)
        after = os.fstat(snapshot.fd)
        path_after = os.stat(snapshot.path, follow_symlinks=False)
        before_signature = (
            value.st_dev, value.st_ino, value.st_size,
            value.st_mtime_ns, value.st_ctime_ns,
        )
        if (
            before_signature
            != (
                after.st_dev, after.st_ino, after.st_size,
                after.st_mtime_ns, after.st_ctime_ns,
            )
            or (path_after.st_dev, path_after.st_ino)
            != (snapshot.device, snapshot.inode)
        ):
            _fail()
        lines = payload.splitlines(keepends=True)
        if len(lines) != 2 or any(not line.endswith(b"\n") for line in lines):
            _fail()
        return lines[0], lines[1]
    except ActualSameRunBinderError:
        raise
    except BaseException:
        _fail()


def close_ledger_snapshot(snapshot: Any) -> None:
    try:
        if type(snapshot) is not LedgerSnapshot:
            _fail()
        os.close(snapshot.fd)
    except ActualSameRunBinderError:
        raise
    except BaseException:
        _fail()


def build_injected_actual_run(
    *, i114_module: Any, private_boundary: Any,
    diagnostics_absent: Callable[[], bool],
    capture_ledger: Callable[[], Any], run_parent: Callable[[], int],
    read_diagnostics: Callable[[], tuple[bytes, bytes]],
    read_ledger_append: Callable[[Any], tuple[bytes, bytes]],
    close_ledger: Callable[[Any], None],
    lazy_reference: Callable[[], Any],
    compare: Callable[[Any, bytes], dict[str, Any]],
    validate_comparator: Callable[[Any], bool],
) -> Callable[[], dict[str, Any]]:
    """Compose I114 while preserving the parent-before-reference boundary."""

    snapshot: Any = None
    ledger_closed = False

    def prove_absent() -> bool:
        nonlocal snapshot
        if diagnostics_absent() is not True:
            return False
        snapshot = capture_ledger()
        return private_boundary.prove_absent() is True

    def read_binding() -> Any:
        parent_raw, child_raw = read_diagnostics()
        acquire_raw, release_raw = read_ledger_append(snapshot)
        return i114_module.build_run_binding_from_diagnostics(
            ledger_acquire_raw=acquire_raw,
            ledger_release_raw=release_raw,
            expected_pid=os.getpid(),
            parent_diagnostic_raw=parent_raw,
            child_diagnostic_raw=child_raw,
        )

    def finalize() -> None:
        nonlocal ledger_closed
        private_failure: BaseException | None = None
        try:
            private_boundary.finalize()
        except BaseException as error:
            private_failure = error
        if snapshot is not None and not ledger_closed:
            close_ledger(snapshot)
            ledger_closed = True
        if private_failure is not None:
            raise private_failure

    try:
        return i114_module.build_injected_same_run_postverify(
            prove_absent=prove_absent, run_parent=run_parent,
            read_artifact=private_boundary.read_artifact,
            read_run_binding=read_binding, build_reference=lazy_reference,
            compare=compare, validate_comparator=validate_comparator,
            publish=private_boundary.publish,
            cleanup_partial_receipt=private_boundary.cleanup_partial_receipt,
            finalize=finalize,
        )
    except BaseException:
        _fail()


def _fixed_file_bytes(root: str, basename: str, maximum: int) -> bytes:
    root_fd: int | None = None
    file_fd: int | None = None
    try:
        root_fd = os.open(
            root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
        )
        root_stat = os.fstat(root_fd)
        if (
            not stat.S_ISDIR(root_stat.st_mode) or root_stat.st_uid != os.getuid()
            or stat.S_IMODE(root_stat.st_mode) & 0o022
        ):
            _fail()
        file_fd = os.open(
            basename, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC,
            dir_fd=root_fd,
        )
        before = os.fstat(file_fd)
        if (
            not stat.S_ISREG(before.st_mode) or before.st_uid != os.getuid()
            or before.st_nlink != 1 or stat.S_IMODE(before.st_mode) != 0o600
            or not 0 < before.st_size <= maximum
        ):
            _fail()
        chunks: list[bytes] = []
        remaining = before.st_size
        while remaining:
            chunk = os.read(file_fd, remaining)
            if not chunk:
                _fail()
            chunks.append(chunk)
            remaining -= len(chunk)
        if os.read(file_fd, 1) != b"":
            _fail()
        after = os.fstat(file_fd)
        if (
            (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
            != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
        ):
            _fail()
        return b"".join(chunks)
    except ActualSameRunBinderError:
        raise
    except BaseException:
        _fail()
    finally:
        if file_fd is not None:
            os.close(file_fd)
        if root_fd is not None:
            os.close(root_fd)


def actual_diagnostics_absent() -> bool:
    try:
        root_fd = os.open(
            DIAGNOSTIC_ROOT,
            os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
        )
        try:
            results: list[bool] = []
            for name in (PARENT_DIAGNOSTIC, CHILD_DIAGNOSTIC):
                try:
                    os.stat(name, dir_fd=root_fd, follow_symlinks=False)
                except FileNotFoundError:
                    results.append(True)
                else:
                    results.append(False)
            return results == [True, True]
        finally:
            os.close(root_fd)
    except BaseException:
        return False


def read_actual_diagnostics() -> tuple[bytes, bytes]:
    return (
        _fixed_file_bytes(
            DIAGNOSTIC_ROOT, PARENT_DIAGNOSTIC, MAX_DIAGNOSTIC_BYTES
        ),
        _fixed_file_bytes(
            DIAGNOSTIC_ROOT, CHILD_DIAGNOSTIC, MAX_DIAGNOSTIC_BYTES
        ),
    )


def _verified_source(relative: str, expected: str) -> tuple[str, bytes]:
    root_fd: int | None = None
    file_fd: int | None = None
    try:
        if (
            type(relative) is not str or relative.startswith("/")
            or ".." in relative.split("/") or not relative.endswith(".py")
        ):
            _fail()
        root_fd = os.open(
            REPO_ROOT,
            os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
        )
        file_fd = os.open(
            relative, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC,
            dir_fd=root_fd,
        )
        before = os.fstat(file_fd)
        if (
            not stat.S_ISREG(before.st_mode) or before.st_uid != os.getuid()
            or before.st_nlink != 1 or not 0 < before.st_size <= 512 * 1024
        ):
            _fail()
        chunks: list[bytes] = []
        remaining = before.st_size
        while remaining:
            chunk = os.read(file_fd, remaining)
            if not chunk:
                _fail()
            chunks.append(chunk)
            remaining -= len(chunk)
        raw = b"".join(chunks)
        after = os.fstat(file_fd)
        if (
            (before.st_dev, before.st_ino, before.st_size,
             before.st_mtime_ns, before.st_ctime_ns)
            != (after.st_dev, after.st_ino, after.st_size,
                after.st_mtime_ns, after.st_ctime_ns)
            or hashlib.sha256(raw).hexdigest() != expected
        ):
            _fail()
        return REPO_ROOT + "/" + relative, raw
    except ActualSameRunBinderError:
        raise
    except BaseException:
        _fail()
    finally:
        if file_fd is not None:
            os.close(file_fd)
        if root_fd is not None:
            os.close(root_fd)


def _synthetic_verified_module(
    *, name: str, relative: str, expected: str,
) -> types.ModuleType:
    path, raw = _verified_source(relative, expected)
    module = types.ModuleType(name)
    module.__file__ = path
    module.__package__ = ""
    if name in sys.modules:
        _fail()
    sys.modules[name] = module
    try:
        code = compile(raw, path, "exec", dont_inherit=True)
        exec(code, module.__dict__)
        return module
    except BaseException:
        sys.modules.pop(name, None)
        _fail()


def build_actual_run() -> tuple[Callable[[], dict[str, Any]], Callable[[Any], bool]]:
    """Bind fixed production paths; reference imports occur only post-parent."""

    i114 = _synthetic_verified_module(
        name="_i115_verified_i114",
        relative=(
            "test/qualcomm_e2e_m11_i114_r1d_same_run_full16_content_postverify.py"
        ),
        expected=I114_SOURCE_SHA256,
    )
    i86 = _synthetic_verified_module(
        name="_i115_verified_i86",
        relative="test/qualcomm_e2e_m11_i86_r0y_profiled_static_trust.py",
        expected=I86_SOURCE_SHA256,
    )
    boundary = i114.build_actual_private_boundary(PRIVATE_DIRECTORY)

    def lazy_reference() -> Any:
        sys.path[:0] = [REPO_ROOT, SITE_PACKAGES]
        _verified_source(
            "test/qualcomm_e2e_m11_r0_canonical_prefix_board_driver.py",
            DRIVER_SOURCE_SHA256,
        )
        _verified_source(
            "test/qualcomm_e2e_m11_i112_r1b_dual_full16_reference_oracle_capture.py",
            I112_SOURCE_SHA256,
        )
        _verified_source(
            "test/qualcomm_e2e_m11_i113_r1c_full16_reference_board_comparator.py",
            I113_SOURCE_SHA256,
        )
        driver = importlib.import_module(
            "test.qualcomm_e2e_m11_r0_canonical_prefix_board_driver"
        )
        i112 = importlib.import_module(
            "test.qualcomm_e2e_m11_i112_r1b_dual_full16_reference_oracle_capture"
        )
        _verified_source(
            "test/qualcomm_e2e_m11_r0_canonical_prefix_board_driver.py",
            DRIVER_SOURCE_SHA256,
        )
        _verified_source(
            "test/qualcomm_e2e_m11_i112_r1b_dual_full16_reference_oracle_capture.py",
            I112_SOURCE_SHA256,
        )
        prepared = driver.rebuild_m10_prelock()
        driver.verify_prepared_unchanged(prepared)
        result = i112.capture_dual_full16_reference_oracle(
            prepared.bound_model, prepared.prefix_result.state
        )
        driver.verify_prepared_unchanged(prepared)
        return result

    i113_holder: dict[str, Any] = {}

    def compare(reference: Any, raw: bytes) -> dict[str, Any]:
        _verified_source(
            "test/qualcomm_e2e_m11_i113_r1c_full16_reference_board_comparator.py",
            I113_SOURCE_SHA256,
        )
        i113 = importlib.import_module(
            "test.qualcomm_e2e_m11_i113_r1c_full16_reference_board_comparator"
        )
        _verified_source(
            "test/qualcomm_e2e_m11_i113_r1c_full16_reference_board_comparator.py",
            I113_SOURCE_SHA256,
        )
        i113_holder["module"] = i113
        return i113.compare_full16_reference_to_board_artifact(reference, raw)

    def validate(receipt: Any) -> bool:
        module = i113_holder.get("module")
        return bool(
            module is not None
            and module.validate_full16_reference_board_receipt(receipt) is True
        )

    run = build_injected_actual_run(
        i114_module=i114, private_boundary=boundary,
        diagnostics_absent=actual_diagnostics_absent,
        capture_ledger=build_actual_ledger_snapshot,
        run_parent=i86.main, read_diagnostics=read_actual_diagnostics,
        read_ledger_append=read_exact_ledger_append,
        close_ledger=close_ledger_snapshot, lazy_reference=lazy_reference,
        compare=compare, validate_comparator=validate,
    )
    return run, i114.validate_same_run_receipt


def main(run: Any = None, validate_receipt: Any = None) -> int:
    """Return zero only for one exact valid I114 receipt."""

    try:
        if run is None and validate_receipt is None:
            run, validate_receipt = build_actual_run()
        if not callable(run) or not callable(validate_receipt):
            return 2
        receipt = run()
        return 0 if validate_receipt(receipt) is True else 2
    except BaseException:
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
