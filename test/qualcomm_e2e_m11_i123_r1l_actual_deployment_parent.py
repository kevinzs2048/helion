"""Dormant physical deployment entrypoint for the reviewed I123 parent."""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import tempfile
from typing import Any, Final, NoReturn

from test import qualcomm_e2e_m11_i115_r1e_actual_same_run_binder as i115
from test import qualcomm_e2e_m11_i121_r1j_actual_binder as identity_binder
from test import qualcomm_e2e_m11_i121_r1j_ready_fd_baseline_recovery as recovery
from test import qualcomm_e2e_m11_i121_r1j_formal_full15_numeric_board_driver as lock_contract
from test import qualcomm_e2e_m11_i123_r1l_actual_parent as actual
from test import qualcomm_e2e_m11_i123_r1l_formal_resident_embedding_board_driver as formal
from test import qualcomm_e2e_m11_r0_canonical_prefix_board_driver as r0


LIVE_ENV: Final = "HELION_I123_FORMAL_BOARD"
PRIVATE_DIRECTORY_ENV: Final = "HELION_I123_PRIVATE_DIRECTORY"
SOURCE_SEAL_DIGEST_ENV: Final = "HELION_I123_SOURCE_SEAL_SHA256"
ADB_PATH: Final = "/home/kevin/aosp/prebuilts/runtime/adb"
SDK_PATH: Final = "/home/kevin/hexagon/HEXAGON_SDK/Hexagon_SDK/6.5.0.0"
NDK_PATH: Final = "/home/kevin/android-ndk-r27c"
REMOTE_DIRECTORY: Final = "/data/local/tmp/helion"
WEIGHT_CACHE_BYTES: Final = 134_217_728
ARCHIVE_BASENAME: Final = "m11_i123_r1l_resident_embedding_board_archive.json"
RECEIPT_BASENAME: Final = "m11_i123_r1l_formal_board_receipt.json"
FAILURE_BASENAME: Final = "m11_i123_r1l_consumed_failure_receipt.json"
REFUSAL: Final = "i123 r1l actual deployment parent refused"


class ActualI123DeploymentError(RuntimeError):
    """The physical deployment admission or lifecycle failed closed."""


def _fail() -> NoReturn:
    raise ActualI123DeploymentError(REFUSAL) from None


def _sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _runtime_identity_sha256(value: dict[str, object]) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode(
            "ascii"
        )
    ).hexdigest()


def _preflight_private_directory(directory: object) -> str:
    directory_fd: int | None = None
    try:
        if (
            type(directory) is not str
            or not os.path.isabs(directory)
            or os.path.normpath(directory) != directory
            or os.path.realpath(directory) != directory
            or directory == os.path.sep
        ):
            _fail()
        directory_fd = os.open(
            directory,
            os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
        )
        info = os.fstat(directory_fd)
        if (
            not stat.S_ISDIR(info.st_mode)
            or stat.S_IMODE(info.st_mode) != 0o700
            or info.st_uid != os.getuid()
            or os.listdir(directory_fd)
        ):
            _fail()
        return directory
    except ActualI123DeploymentError:
        raise
    except BaseException:
        _fail()
    finally:
        if directory_fd is not None:
            os.close(directory_fd)


def _atomic_publish_single(directory: str, basename: str, raw: bytes) -> None:
    directory_fd: int | None = None
    temporary = f".{basename}.tmp.{os.getpid()}"
    try:
        directory_fd = os.open(
            directory,
            os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
        )
        if basename in os.listdir(directory_fd):
            _fail()
        fd = os.open(
            temporary,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
            0o600,
            dir_fd=directory_fd,
        )
        try:
            offset = 0
            while offset < len(raw):
                written = os.write(fd, raw[offset:])
                if written <= 0:
                    _fail()
                offset += written
            os.fsync(fd)
        finally:
            os.close(fd)
        os.rename(
            temporary,
            basename,
            src_dir_fd=directory_fd,
            dst_dir_fd=directory_fd,
        )
        os.fsync(directory_fd)
    except ActualI123DeploymentError:
        raise
    except BaseException:
        _fail()
    finally:
        if directory_fd is not None:
            try:
                os.unlink(temporary, dir_fd=directory_fd)
            except FileNotFoundError:
                pass
            os.close(directory_fd)


def _atomic_publish_success(
    directory: str,
    archive: bytearray,
    receipt: actual.SanitizedI123Receipt,
) -> actual.PublishedI123Artifacts:
    if (
        actual.validate_sanitized_archive(archive) is not True
        or actual.validate_sanitized_receipt(receipt, archive) is not True
        or hashlib.sha256(archive).hexdigest() != receipt.archive_sha256
    ):
        _fail()
    receipt_raw = json.dumps(
        asdict(receipt), separators=(",", ":")
    ).encode("ascii") + b"\n"
    _atomic_publish_single(directory, ARCHIVE_BASENAME, bytes(archive))
    _atomic_publish_single(directory, RECEIPT_BASENAME, receipt_raw)
    for basename in (ARCHIVE_BASENAME, RECEIPT_BASENAME):
        path = Path(directory, basename)
        info = path.stat()
        if stat.S_IMODE(info.st_mode) != 0o600 or info.st_uid != os.getuid():
            _fail()
    return actual.PublishedI123Artifacts(
        receipt.archive_sha256, receipt.receipt_sha256
    )


def execute_actual(private_directory: str) -> actual.PublishedI123Artifacts:
    """Execute the sole seal-bound physical attempt for I123's unique purpose."""

    expected_seal_sha256 = os.environ.get(SOURCE_SEAL_DIGEST_ENV)
    seal, seal_sha256 = actual.verify_launch_seal(
        require_authorized=True,
        expected_digest=expected_seal_sha256,
    )
    private_directory = _preflight_private_directory(private_directory)
    prepared = r0.rebuild_m10_prelock()
    r0.verify_prepared_unchanged(prepared)
    lock_module = r0._load_lock_module()
    if lock_module.LOCK_PATH.exists():
        _fail()
    if lock_module.LEDGER_PATH.exists():
        for line in lock_module.LEDGER_PATH.read_text().splitlines():
            if line and json.loads(line).get("purpose") == actual.PURPOSE:
                _fail()

    from helion._compiler.qualcomm.device import abi as resident_abi
    from helion._compiler.qualcomm.device import hexagon_cross as hx
    from helion._compiler.qualcomm.device import hexagon_runner as hr
    from helion._compiler.qualcomm.device.hexagon_device_tensor import (
        RESIDENT_TENSOR_ABI_VERSION,
    )
    from helion._compiler.qualcomm.device_runner import HexagonDeviceRunner
    from helion._compiler.qualcomm.hexagon_device import DeviceConfig

    cfg = DeviceConfig.from_env()
    cross_toolchain = hx.CrossToolchain.from_env()
    ndk_toolchain = hr.NdkToolchain.from_env()
    git_head = subprocess.run(
        ["git", "-C", str(Path(__file__).resolve().parents[1]), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    adb_executable = shutil.which(cfg.adb)
    if adb_executable is None:
        adb_path = Path(cfg.adb)
        if not adb_path.is_file() or not os.access(adb_path, os.X_OK):
            _fail()
    if (
        git_head != r0.GIT_TIP
        or cfg.device != lock_contract.BOARD_DEVICE
        or cfg.device != lock_module.BOARD_DEVICE
        or cfg.adb != ADB_PATH
        or cfg.sdk_root != SDK_PATH
        or cfg.remote_dir != REMOTE_DIRECTORY
        or str(cross_toolchain.sdk_root) != SDK_PATH
        or str(ndk_toolchain.root) != NDK_PATH
        or int(
            os.environ.get(
                "HELION_HEXAGON_WEIGHT_CACHE_BYTES",
                hr.DEFAULT_WEIGHT_CACHE_BYTES,
            )
        )
        != WEIGHT_CACHE_BYTES
        or os.environ.get("LC_ALL") != "C.UTF-8"
        or Path(cfg.sdk_root).resolve() != cross_toolchain.sdk_root.resolve()
        or cross_toolchain.sdk_root.name != r0.SDK_BASENAME
        or cross_toolchain.version != r0.HEXAGON_COMPILER_VERSION
        or cross_toolchain.dsp_arch != r0.HEXAGON_DSP_ARCH
        or ndk_toolchain.root.name != r0.NDK_BASENAME
        or ndk_toolchain.version != r0.NDK_COMPILER_VERSION
        or resident_abi.ABI_VERSION != 2
        or hr.RUNNER_PROTOCOL_VERSION != 5
        or resident_abi.RESIDENT_ENTRY_ABI_VERSION != 3
        or RESIDENT_TENSOR_ABI_VERSION != 2
    ):
        _fail()
    host = r0.HostEnvironment(
        cfg=cfg,
        cross_toolchain=cross_toolchain,
        ndk_toolchain=ndk_toolchain,
        runtime_identity={
            **r0.RUNTIME_VERSIONS,
            "hexagon_compiler_version": cross_toolchain.version,
            "hexagon_dsp_arch": cross_toolchain.dsp_arch,
            "hexagon_codegen_flags": list(hx.CODEGEN_FLAGS),
            "ndk_compiler_version": ndk_toolchain.version,
            "ndk_runner_cflags": list(hr.RUNNER_CFLAGS),
            "ndk_runner_ldflags": list(hr.RUNNER_LDFLAGS),
            "host_abi_version": resident_abi.ABI_VERSION,
            "runner_protocol_version": hr.RUNNER_PROTOCOL_VERSION,
            "resident_entry_abi_version": resident_abi.RESIDENT_ENTRY_ABI_VERSION,
            "resident_tensor_abi_version": RESIDENT_TENSOR_ABI_VERSION,
            "lc_all": os.environ["LC_ALL"],
        },
    )
    temp_root = Path(tempfile.mkdtemp(prefix="helion_i123_"))
    temp_root.chmod(0o700)
    try:
        build, runner_build, artifact_identity = r0._build_fresh_artifacts(
            hx, hr, host, temp_root
        )
    except BaseException:
        shutil.rmtree(temp_root)
        raise
    try:
        r0.verify_prepared_unchanged(prepared)
        if actual.verify_launch_seal(
            require_authorized=True, expected_digest=expected_seal_sha256
        ) != (seal, seal_sha256):
            _fail()
    except BaseException:
        shutil.rmtree(temp_root)
        raise

    ledger_snapshot: object = None
    ledger_closed = False
    lease: dict[str, object] | None = None
    ownership: dict[str, object] = {}
    released_once = False
    session_closed = False

    def verify_seal() -> tuple[dict[str, Any], str]:
        return actual.verify_launch_seal(
            require_authorized=True, expected_digest=expected_seal_sha256
        )

    def prepare_reference() -> formal.PreparedReference:
        r0.verify_prepared_unchanged(prepared)
        result = formal.prepare_independent_reference(prepared.bound_model)
        r0.verify_prepared_unchanged(prepared)
        return result

    def acquire() -> dict[str, object]:
        nonlocal ledger_snapshot, lease
        ledger_snapshot = i115.build_actual_ledger_snapshot()
        lease = lock_module.acquire(
            holder="A",
            purpose=actual.PURPOSE,
            measurement_kind="correctness",
            git_tip=r0.GIT_TIP,
        )
        return lease

    def validate_lease() -> object:
        if (
            type(lease) is not dict
            or lease.get("holder") != "A"
            or lease.get("purpose") != actual.PURPOSE
            or lease.get("measurement_kind") != "correctness"
            or lease.get("git_tip") != r0.GIT_TIP
            or lease.get("board_device") != lock_contract.BOARD_DEVICE
            or lease.get("pid") != os.getpid()
            or type(lease.get("token")) is not str
        ):
            _fail()
        return lease

    def open_stack() -> actual.OpenedI123Stack:
        recorder = recovery.SessionStageRecorder()

        def build_identity(
            ready: dict[str, object],
            telemetry: recovery.RedactedSessionStageTelemetry,
        ) -> dict[str, object]:
            return identity_binder.build_i121_execution_identity(
                source_seal_sha256=seal_sha256,
                resident_so_sha256=artifact_identity["resident_so_sha256"],
                resident_build_id=build.build_id,
                runner_bin_sha256=artifact_identity["runner_bin_sha256"],
                ready=ready,
                runtime_identity_sha256=_runtime_identity_sha256(
                    host.runtime_identity
                ),
                session_stage_telemetry=telemetry,
            )

        return actual.open_i123_public_stack(
            build_execution_identity=build_identity,
            source_seal_manifest=seal,
            runtime_identity=host.runtime_identity,
            validate_lease=validate_lease,
            recorder=recorder,
            hexagon_runner_module=hr,
            session_type=hr.ResidentSession,
            context_type=prepared.m11.MeasuredHexagonDeviceContext,
            delegate_type=HexagonDeviceRunner,
            measured_runner_type=prepared.m11.MeasuredHexagonDeviceRunner,
            cfg=cfg,
            skel_so=build.so_path,
            runner_bin=runner_build.path,
            build_id=build.build_id,
            device_runner_workdir=temp_root / "device_runner",
            ownership=ownership,
        )

    def capture(opened: actual.OpenedI123Stack) -> formal.LockedCapture:
        r0.verify_prepared_unchanged(prepared)
        result = formal.capture_locked_once(
            prepared.bound_model, opened.measured_runner
        )
        r0.verify_prepared_unchanged(prepared)
        return result

    def release(token: object) -> lock_contract.BoardLockBinding:
        nonlocal ledger_closed, released_once
        if not released_once:
            if type(token) is not dict or type(token.get("token")) is not str:
                _fail()
            lock_module.release(holder="A", token=token["token"])
            if lock_module.LOCK_PATH.exists():
                _fail()
            released_once = True
        acquire_raw, release_raw = i115.read_exact_ledger_append(ledger_snapshot)
        binding = actual.bind_i123_board_lock_lines(
            acquire_raw,
            release_raw,
            expected_pid=os.getpid(),
            expected_git_tip=r0.GIT_TIP,
        )
        if ledger_snapshot is not None and not ledger_closed:
            i115.close_ledger_snapshot(ledger_snapshot)
            ledger_closed = True
        return binding

    def cleanup() -> None:
        nonlocal ledger_closed, session_closed
        failures = 0
        context = ownership.get("context")
        session = ownership.get("session")
        try:
            if context is not None and context.live_allocation_ids():
                context.context_reset()
        except BaseException:
            failures += 1
        try:
            if session is not None and not session_closed:
                session.__exit__(None, None, None)
                session_closed = True
        except BaseException:
            failures += 1
        try:
            if ledger_snapshot is not None and not ledger_closed:
                i115.close_ledger_snapshot(ledger_snapshot)
                ledger_closed = True
        except BaseException:
            failures += 1
        try:
            if lock_module.LOCK_PATH.exists():
                live = lock_module.read_live()
                if (
                    type(live) is dict
                    and live.get("holder") == "A"
                    and live.get("purpose") == actual.PURPOSE
                    and type(live.get("token")) is str
                ):
                    lock_module.release(holder="A", token=live["token"])
            if lock_module.LOCK_PATH.exists():
                failures += 1
        except BaseException:
            failures += 1
        try:
            r0.verify_prepared_unchanged(prepared)
            if verify_seal() != (seal, seal_sha256):
                failures += 1
        except BaseException:
            failures += 1
        try:
            if temp_root.exists():
                shutil.rmtree(temp_root)
        except BaseException:
            failures += 1
        if failures:
            _fail()

    def publish_failure(
        phase: str,
        lock: lock_contract.BoardLockBinding | None,
        cleanup_exact: bool,
    ) -> None:
        raw = actual.build_consumed_failure_receipt(
            phase=phase,
            lock=lock,
            cleanup_exact=cleanup_exact,
            source_seal_sha256=seal_sha256,
        )
        _atomic_publish_single(
            private_directory, FAILURE_BASENAME, raw
        )

    def mark_session_closed() -> None:
        nonlocal session_closed
        session_closed = True

    def publish_success(
        archive: bytearray,
        receipt: actual.SanitizedI123Receipt,
    ) -> actual.PublishedI123Artifacts:
        r0.verify_prepared_unchanged(prepared)
        if verify_seal() != (seal, seal_sha256):
            _fail()
        return _atomic_publish_success(
            private_directory, archive, receipt
        )

    run = actual.build_actual_run(
        verify_seal=verify_seal,
        prepare_reference=prepare_reference,
        acquire_lock=acquire,
        open_stack=open_stack,
        capture_once=capture,
        release_lock=release,
        publish=publish_success,
        cleanup=cleanup,
        publish_consumed_failure=publish_failure,
        session_closed=mark_session_closed,
    )
    try:
        return run()
    finally:
        if ledger_snapshot is not None and not ledger_closed:
            try:
                i115.close_ledger_snapshot(ledger_snapshot)
            except BaseException:
                pass
        if temp_root.exists():
            shutil.rmtree(temp_root)


def main(
    *,
    environ: object = None,
    emit: Any = print,
    execute: Any = execute_actual,
) -> int:
    active = os.environ if environ is None else environ
    if active.get(LIVE_ENV) != "1":
        emit(json.dumps({"schema": actual.SCHEMA, "classification": "DORMANT"}))
        return 0
    try:
        directory = active.get(PRIVATE_DIRECTORY_ENV, "")
        expected = active.get(SOURCE_SEAL_DIGEST_ENV, "")
        if (
            type(directory) is not str
            or not directory
            or type(expected) is not str
            or len(expected) != 64
            or any(character not in "0123456789abcdef" for character in expected)
        ):
            _fail()
        result = execute(directory)
        emit(
            json.dumps(
                {
                    "schema": actual.SCHEMA,
                    "classification": "PUBLISHED",
                    "archive_sha256": result.archive_sha256,
                    "receipt_sha256": result.receipt_sha256,
                },
                separators=(",", ":"),
            )
        )
        return 0
    except BaseException:
        emit(
            json.dumps(
                {
                    "schema": actual.SCHEMA,
                    "classification": "REFUSED_OR_FAILED",
                    "release_blocked": True,
                },
                separators=(",", ":"),
            )
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
