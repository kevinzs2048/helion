"""Direct I121 parent; dormant until an independently reviewed seal is armed."""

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
from test import qualcomm_e2e_m11_i121_r1j_actual_formal_binder as actual
from test import qualcomm_e2e_m11_i121_r1j_actual_session_adapter as adapter
from test import qualcomm_e2e_m11_i121_r1j_formal_full15_numeric_board_driver as formal
from test import qualcomm_e2e_m11_i121_r1j_ready_fd_baseline_recovery as recovery
from test import qualcomm_e2e_m11_r0_canonical_prefix_board_driver as r0


LIVE_ENV: Final = "HELION_I121_FORMAL_BOARD"
PRIVATE_DIRECTORY_ENV: Final = "HELION_I121_PRIVATE_DIRECTORY"
SOURCE_SEAL_DIGEST_ENV: Final = "HELION_I121_SOURCE_SEAL_SHA256"
SEAL_PATH: Final = Path(__file__).with_name(
    "qualcomm_e2e_m11_i121_r1j_source_seal.json"
)
REFUSAL: Final = "i121 r1j actual parent refused"
LOCK_LOGICAL_PATH: Final = (
    "sibling:test/qualcomm_phase_d/phase_f_b9_freeze/"
    "phase_f_b9_1_board_lock.py"
)
LOCK_SHA256: Final = (
    "9b1271492d9c51fda84697f8a6e2822caea73c9651bf23404a4f24fc35709c42"
)
FAILURE_SCHEMA: Final = "qualcomm-e2e-m11-i121-r1j-consumed-failure-v1"
ADB_PATH: Final = "/home/kevin/aosp/prebuilts/runtime/adb"
SDK_PATH: Final = "/home/kevin/hexagon/HEXAGON_SDK/Hexagon_SDK/6.5.0.0"
NDK_PATH: Final = "/home/kevin/android-ndk-r27c"
REMOTE_DIRECTORY: Final = "/data/local/tmp/helion"
WEIGHT_CACHE_BYTES: Final = 134_217_728
REQUIRED_LOGICAL_PATHS: Final = frozenset(r0.REQUIRED_SEAL_PATHS) | frozenset({
    "repo:test/qualcomm_e2e_m11_i115_r1e_actual_same_run_binder.py",
    "repo:test/qualcomm_e2e_m11_i116_r1f_full16_numeric_reference_inventory.py",
    "repo:test/qualcomm_e2e_m11_i119_r1h_full15_numeric_batch_orchestration.py",
    "repo:test/qualcomm_e2e_m11_i120_r1i_formal_full15_numeric_board_driver.py",
    "repo:test/qualcomm_e2e_m11_i120_r1i_actual_formal_binder.py",
    "repo:test/qualcomm_e2e_m11_i121_r1j_ready_fd_baseline_recovery.py",
    "repo:test/qualcomm_e2e_m11_i121_r1j_actual_session_adapter.py",
    "repo:test/qualcomm_e2e_m11_i121_r1j_actual_binder.py",
    "repo:test/qualcomm_e2e_m11_i121_r1j_formal_full15_numeric_board_driver.py",
    "repo:test/qualcomm_e2e_m11_i121_r1j_actual_formal_binder.py",
    "repo:test/qualcomm_e2e_m11_i121_r1j_actual_parent.py",
    "repo:test/qualcomm_e2e_m2_reference_runner.py",
    (
        "repo:test/test_qualcomm_hexagon_e2e_m11_i116_r1f_"
        "full16_numeric_reference_inventory.py"
    ),
    (
        "repo:test/test_qualcomm_hexagon_e2e_m11_i119_r1h_"
        "full15_numeric_batch_orchestration.py"
    ),
    (
        "repo:test/test_qualcomm_hexagon_e2e_m11_i120_r1i_"
        "measured_numeric_batch_forwarding.py"
    ),
    (
        "repo:test/test_qualcomm_hexagon_e2e_m11_i121_r1j_"
        "ready_fd_baseline_recovery.py"
    ),
    (
        "repo:test/test_qualcomm_hexagon_e2e_m11_i121_r1j_"
        "actual_session_adapter.py"
    ),
    "repo:test/test_qualcomm_hexagon_e2e_m11_i121_r1j_actual_binder.py",
    (
        "repo:test/test_qualcomm_hexagon_e2e_m11_i121_r1j_"
        "formal_full15_numeric_board_driver.py"
    ),
    (
        "repo:test/test_qualcomm_hexagon_e2e_m11_i121_r1j_"
        "actual_formal_binder.py"
    ),
    "repo:test/test_qualcomm_hexagon_e2e_m11_i121_r1j_actual_parent.py",
})


class ActualI121ParentError(RuntimeError):
    """The direct I121 formal parent failed closed."""


def _fail() -> NoReturn:
    raise ActualI121ParentError(REFUSAL) from None


def _sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_launch_seal(
    *,
    require_authorized: bool,
    expected_digest: object = None,
) -> tuple[dict[str, Any], str]:
    try:
        raw = SEAL_PATH.read_bytes()
        seal = json.loads(raw)
        if (
            type(seal) is not dict
            or json.dumps(seal, separators=(",", ":")).encode("ascii") + b"\n"
            != raw
            or seal.get("schema")
            != "helion.qualcomm.e2e_m11.i121.r1j_source_seal.v1"
            or seal.get("purpose") != formal.PURPOSE
            or seal.get("reference_joined_batches_sha256")
            != formal.REFERENCE_JOINED_BATCHES_SHA256
            or seal.get("expected_ready_fd_semantics")
            != "NONNEGATIVE_BASELINE_CLOSE_EQUAL_DELTA_ZERO"
            or seal.get("seal_self_excluded") is not True
            or seal.get("release_blocked") is not True
            or type(seal.get("files")) is not dict
            or not REQUIRED_LOGICAL_PATHS <= set(seal["files"])
            or (require_authorized and seal.get("board_run_authorized") is not True)
        ):
            _fail()
        raw_digest = hashlib.sha256(raw).hexdigest()
        if require_authorized and expected_digest != raw_digest:
            _fail()
        repo_root = Path(__file__).resolve().parents[1]
        sibling_root = Path("/home/kevin/helion-torch-gapb-verify")
        for logical, expected in seal["files"].items():
            if type(logical) is not str or ":" not in logical:
                _fail()
            namespace, relative = logical.split(":", 1)
            root = repo_root if namespace == "repo" else sibling_root
            path = Path(relative)
            if (
                namespace not in ("repo", "sibling")
                or path.is_absolute()
                or ".." in path.parts
                or type(expected) is not str
                or _sha_file(root / path) != expected
            ):
                _fail()
        if seal["files"].get(LOCK_LOGICAL_PATH) != LOCK_SHA256:
            _fail()
        return seal, raw_digest
    except ActualI121ParentError:
        raise
    except BaseException:
        _fail()


def _runtime_identity_sha256(value: dict[str, object]) -> str:
    raw = json.dumps(
        value, sort_keys=True, separators=(",", ":")
    ).encode("ascii")
    return hashlib.sha256(raw).hexdigest()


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
        value = os.fstat(directory_fd)
        if (
            not stat.S_ISDIR(value.st_mode)
            or stat.S_IMODE(value.st_mode) != 0o700
            or value.st_uid != os.getuid()
            or os.listdir(directory_fd)
        ):
            _fail()
        return directory
    except ActualI121ParentError:
        raise
    except BaseException:
        _fail()
    finally:
        if directory_fd is not None:
            os.close(directory_fd)


def _recover_failure_telemetry(
    completed: recovery.RedactedSessionStageTelemetry | None,
    recorder: recovery.SessionStageRecorder | None,
) -> recovery.RedactedSessionStageTelemetry | None:
    """Retain completed open telemetry even if later identity binding fails."""

    if completed is not None:
        if recovery.validate_session_stage_telemetry(completed) is not True:
            _fail()
        return completed
    if recorder is None:
        return None
    try:
        return recorder.failed()
    except BaseException:
        return None


def _publish_consumed_failure(
    directory: str,
    *,
    source_seal_sha256: str,
    phase: str,
    lock: formal.BoardLockBinding | None,
    cleanup_exact: bool,
    telemetry: recovery.RedactedSessionStageTelemetry | None,
) -> None:
    allowed = {
        "ACQUIRE", "SESSION", "SAMPLE", "CLOSE", "RELEASE", "COMPARE",
        "PUBLISH",
    }
    if (
        phase not in allowed
        or type(cleanup_exact) is not bool
        or (
            telemetry is not None
            and recovery.validate_session_stage_telemetry(telemetry) is not True
        )
        or (phase != "ACQUIRE" and telemetry is None)
    ):
        _fail()
    telemetry_value = None if telemetry is None else asdict(telemetry)
    telemetry_sha256 = (
        None if telemetry is None else identity_binder.telemetry_sha256(telemetry)
    )
    payload: dict[str, object] = {
        "schema": FAILURE_SCHEMA,
        "status": f"ATTEMPT_CONSUMED_{phase}_FAILURE",
        "purpose": formal.PURPOSE,
        "board_device": formal.BOARD_DEVICE,
        "source_seal_sha256": source_seal_sha256,
        "phase": phase,
        "cleanup_exact": cleanup_exact,
        "session_stage_telemetry": telemetry_value,
        "session_stage_telemetry_sha256": telemetry_sha256,
        "ledger_token_sha256": None if lock is None else lock.ledger_token_sha256,
        "ledger_acquire_line_sha256": (
            None if lock is None else lock.acquire_line_sha256
        ),
        "ledger_release_line_sha256": (
            None if lock is None else lock.release_line_sha256
        ),
        "raw_capture_persisted": False,
        "exception_text_persisted": False,
        "command_persisted": False,
        "stderr_persisted": False,
        "path_persisted": False,
        "release_blocked": True,
        "receipt_sha256": "",
    }
    unsigned = json.dumps(payload, separators=(",", ":")).encode("ascii") + b"\n"
    payload["receipt_sha256"] = hashlib.sha256(
        b"helion.qualcomm.e2e.m11.i121.failure.v1\x00" + unsigned
    ).hexdigest()
    raw = json.dumps(payload, separators=(",", ":")).encode("ascii") + b"\n"
    directory_fd: int | None = None
    temporary = f".{formal.RECEIPT_BASENAME}.tmp.{os.getpid()}"
    try:
        directory_fd = os.open(
            directory,
            os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
        )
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
            formal.RECEIPT_BASENAME,
            src_dir_fd=directory_fd,
            dst_dir_fd=directory_fd,
        )
        os.fsync(directory_fd)
    except ActualI121ParentError:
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


def execute_actual(private_directory: str) -> formal.PublishedFormalArtifacts:
    """Execute the single reviewed I121 attempt; only this path touches board."""

    expected_seal_sha256 = os.environ.get(SOURCE_SEAL_DIGEST_ENV)
    seal, seal_sha256 = verify_launch_seal(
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
            if line and json.loads(line).get("purpose") == formal.PURPOSE:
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
    adb_executable = shutil.which(cfg.adb)
    if adb_executable is None:
        adb_path = Path(cfg.adb)
        if not adb_path.is_file() or not os.access(adb_path, os.X_OK):
            _fail()
    git_head = subprocess.run(
        ["git", "-C", str(Path(__file__).resolve().parents[1]), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if (
        git_head != r0.GIT_TIP
        or cfg.device != formal.BOARD_DEVICE
        or cfg.device != lock_module.BOARD_DEVICE
        or cfg.adb != ADB_PATH
        or cfg.sdk_root != SDK_PATH
        or cfg.remote_dir != REMOTE_DIRECTORY
        or str(cross_toolchain.sdk_root) != SDK_PATH
        or str(ndk_toolchain.root) != NDK_PATH
        or int(os.environ.get(
            "HELION_HEXAGON_WEIGHT_CACHE_BYTES",
            hr.DEFAULT_WEIGHT_CACHE_BYTES,
        ))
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
    temp_root = Path(tempfile.mkdtemp(prefix="helion_i121_"))
    temp_root.chmod(0o700)
    ledger_snapshot: object = None
    ledger_closed = False
    lease: dict[str, object] | None = None
    ownership: dict[str, object] = {}
    session_closed = False
    released_once = False
    active_recorder: recovery.SessionStageRecorder | None = None
    active_session_telemetry: recovery.RedactedSessionStageTelemetry | None = None
    try:
        build, runner_build, artifact_identity = r0._build_fresh_artifacts(
            hx, hr, host, temp_root
        )
        r0.verify_prepared_unchanged(prepared)
        verify_launch_seal(
            require_authorized=True,
            expected_digest=expected_seal_sha256,
        )
        if lock_module.LOCK_PATH.exists():
            _fail()
    except BaseException:
        shutil.rmtree(temp_root)
        raise

    def cleanup() -> None:
        nonlocal ledger_closed, session_closed
        failures = 0
        context = ownership.get("context")
        session = ownership.get("session")
        if context is not None and session is not None:
            try:
                if context.live_allocation_ids():
                    context.context_reset()
            except BaseException:
                failures += 1
        if session is not None and not session_closed:
            try:
                session.__exit__(None, None, None)
                session_closed = True
            except BaseException:
                failures += 1
        if ledger_snapshot is not None and not ledger_closed:
            try:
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
                    and live.get("purpose") == formal.PURPOSE
                    and live.get("pid") == os.getpid()
                    and type(live.get("token")) is str
                ):
                    lock_module.release(holder="A", token=live["token"])
                if lock_module.LOCK_PATH.exists():
                    failures += 1
        except BaseException:
            failures += 1
        try:
            r0.verify_prepared_unchanged(prepared)
            current_seal, current_sha256 = verify_launch_seal(
                require_authorized=True,
                expected_digest=expected_seal_sha256,
            )
            if current_seal != seal or current_sha256 != seal_sha256:
                failures += 1
        except BaseException:
            failures += 1
        if temp_root.exists():
            try:
                shutil.rmtree(temp_root)
            except BaseException:
                failures += 1
        if failures:
            _fail()

    def acquire() -> dict[str, object]:
        nonlocal ledger_closed, ledger_snapshot, lease
        ledger_snapshot = i115.build_actual_ledger_snapshot()
        try:
            lease = lock_module.acquire(
                holder="A",
                purpose=formal.PURPOSE,
                measurement_kind="correctness",
                git_tip=r0.GIT_TIP,
            )
            return lease
        except BaseException:
            acquired_our_lock = False
            acquire_failure_lock: formal.BoardLockBinding | None = None
            try:
                live = lock_module.read_live()
                if (
                    type(live) is dict
                    and live.get("holder") == "A"
                    and live.get("purpose") == formal.PURPOSE
                    and live.get("pid") == os.getpid()
                    and type(live.get("token")) is str
                ):
                    acquired_our_lock = True
                    lock_module.release(holder="A", token=live["token"])
                    acquire_raw, release_raw = i115.read_exact_ledger_append(
                        ledger_snapshot
                    )
                    acquire_failure_lock = formal.bind_board_lock_lines(
                        acquire_raw, release_raw, expected_pid=os.getpid()
                    )
            except BaseException:
                pass
            finally:
                if ledger_snapshot is not None and not ledger_closed:
                    i115.close_ledger_snapshot(ledger_snapshot)
                    ledger_closed = True
            if acquired_our_lock:
                cleanup_exact = True
                try:
                    cleanup()
                except BaseException:
                    cleanup_exact = False
                _publish_consumed_failure(
                    private_directory,
                    source_seal_sha256=seal_sha256,
                    phase="ACQUIRE",
                    lock=acquire_failure_lock,
                    cleanup_exact=cleanup_exact,
                    telemetry=None,
                )
            raise

    def release(token: object) -> formal.BoardLockBinding:
        nonlocal ledger_closed, released_once
        if not released_once:
            if type(token) is not dict or type(token.get("token")) is not str:
                _fail()
            released = lock_module.release(holder="A", token=token["token"])
            if type(released) is not dict or lock_module.LOCK_PATH.exists():
                _fail()
            released_once = True
        acquire_raw, release_raw = i115.read_exact_ledger_append(ledger_snapshot)
        binding = formal.bind_board_lock_lines(
            acquire_raw, release_raw, expected_pid=os.getpid()
        )
        if ledger_snapshot is not None and not ledger_closed:
            i115.close_ledger_snapshot(ledger_snapshot)
            ledger_closed = True
        return binding

    def validate_lease() -> object:
        if (
            type(lease) is not dict
            or type(lease.get("token")) is not str
            or lease.get("holder") != "A"
            or lease.get("purpose") != formal.PURPOSE
            or lease.get("measurement_kind") != "correctness"
            or lease.get("git_tip") != r0.GIT_TIP
            or lease.get("board_device") != formal.BOARD_DEVICE
            or lease.get("pid") != os.getpid()
        ):
            _fail()
        return lease

    def open_stack() -> actual.OpenedI121Stack:
        nonlocal active_recorder, active_session_telemetry
        active_recorder = recovery.SessionStageRecorder()
        active_session_telemetry = None
        opened = adapter.open_i121_public_stack(
            validate_lease=validate_lease,
            recorder=active_recorder,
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
        active_session_telemetry = opened.telemetry
        identity = identity_binder.build_i121_execution_identity(
            source_seal_sha256=seal_sha256,
            resident_so_sha256=artifact_identity["resident_so_sha256"],
            resident_build_id=build.build_id,
            runner_bin_sha256=artifact_identity["runner_bin_sha256"],
            ready=opened.ready,
            runtime_identity_sha256=_runtime_identity_sha256(
                host.runtime_identity
            ),
            session_stage_telemetry=opened.telemetry,
        )
        return actual.OpenedI121Stack(
            measured_runner=opened.measured_runner,
            session=opened.session,
            ready=opened.ready,
            execution_identity=identity,
            session_stage_telemetry=opened.telemetry,
        )

    def failed_telemetry() -> recovery.RedactedSessionStageTelemetry | None:
        return _recover_failure_telemetry(
            active_session_telemetry, active_recorder
        )

    def publish(
        archive: bytearray,
        receipt: formal.FormalI121Receipt,
    ) -> formal.PublishedFormalArtifacts:
        current_seal, current_sha256 = verify_launch_seal(
            require_authorized=True,
            expected_digest=expected_seal_sha256,
        )
        if current_seal != seal or current_sha256 != seal_sha256:
            _fail()
        return formal.publish_formal_artifacts(
            private_directory, archive, receipt
        )

    run = actual.build_actual_formal_run(
        prepared=prepared,
        verify_prepared=r0.verify_prepared_unchanged,
        acquire_lock=acquire,
        open_fresh_stack=open_stack,
        release_lock=release,
        publish=publish,
        cleanup=cleanup,
        source_seal_manifest=seal,
        failure_telemetry=failed_telemetry,
        publish_consumed_failure=lambda phase, lock, exact, telemetry: (
            _publish_consumed_failure(
                private_directory,
                source_seal_sha256=seal_sha256,
                phase=phase,
                lock=lock,
                cleanup_exact=exact,
                telemetry=telemetry,
            )
        ),
    )
    try:
        result = run()
        session_closed = True
        return result
    finally:
        if ledger_snapshot is not None and not ledger_closed:
            try:
                i115.close_ledger_snapshot(ledger_snapshot)
                ledger_closed = True
            except BaseException:
                pass
        if ownership.get("session") is not None and not session_closed:
            try:
                ownership["session"].__exit__(None, None, None)
                session_closed = True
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
        emit(json.dumps({"schema": formal.SCHEMA, "classification": "DORMANT"}))
        return 0
    try:
        directory = active.get(PRIVATE_DIRECTORY_ENV, "")
        if type(directory) is not str or not directory:
            _fail()
        result = execute(directory)
        emit(json.dumps({
            "schema": formal.SCHEMA,
            "classification": "PUBLISHED",
            "archive_sha256": result.archive_sha256,
            "receipt_sha256": result.receipt_sha256,
        }, separators=(",", ":")))
        return 0
    except BaseException:
        emit(json.dumps({
            "schema": formal.SCHEMA,
            "classification": "REFUSED_OR_FAILED",
            "release_blocked": True,
        }, separators=(",", ":")))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
