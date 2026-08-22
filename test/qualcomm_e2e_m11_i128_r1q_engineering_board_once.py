"""One-shot I128 engineering board run, before formal release sealing.

The output is physical engineering evidence only.  It deliberately reuses the
reviewed fresh-build, board-lock and public-stack seams, while avoiding the old
I126/I127 sealed receipt domains.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path
import shutil
import stat
import subprocess
import tempfile
from typing import Any, Final, NoReturn

from test import qualcomm_e2e_m11_i121_r1j_ready_fd_baseline_recovery as recovery
from test import qualcomm_e2e_m11_i124_r1m_actual_session_adapter as session_adapter
from test import qualcomm_e2e_m11_i126_r1o_actual_deployment_parent as i126_actual
from test import qualcomm_e2e_m11_i128_r1q_formal_fused_block_board_driver as formal
from test import qualcomm_e2e_m11_r0_canonical_prefix_board_driver as r0


SCHEMA: Final = "qualcomm-e2e-m11-i128-r1q-engineering-board-once-v1"
STATUS: Final = "I128_ENGINEERING_W1_PHYSICAL_PASS_RELEASE_BLOCKED"
PURPOSE: Final = formal.PURPOSE
ARM_ENV: Final = "HELION_I128_ENGINEERING_BOARD"
OUTPUT_ENV: Final = "HELION_I128_ENGINEERING_OUTPUT"
RECEIPT_BASENAME: Final = "i128_r1q_engineering_board_receipt.json"
ADB_PATH: Final = "/home/kevin/aosp/prebuilts/runtime/adb"
SDK_PATH: Final = "/home/kevin/hexagon/HEXAGON_SDK/Hexagon_SDK/6.5.0.0"
NDK_PATH: Final = "/home/kevin/android-ndk-r27c"
REMOTE_DIRECTORY: Final = "/data/local/tmp/helion"
WEIGHT_CACHE_BYTES: Final = 134_217_728
SOURCE_FILES: Final = (
    "helion/_compiler/qualcomm/device/abi.py",
    "helion/_compiler/qualcomm/device/helion_hexagon_abi.h",
    "helion/_compiler/qualcomm/device/i128_block_plan.py",
    "helion/_compiler/qualcomm/device/helion_i128_block_plan.h",
    "helion/_compiler/qualcomm/device/helion_resident_i128_block_native.c",
    "helion/_compiler/qualcomm/device/helion_resident_kernels.c",
    "helion/_compiler/qualcomm/device/hexagon_cross.py",
    "helion/_compiler/qualcomm/device/hexagon_device_tensor.py",
    "helion/_compiler/qualcomm/device/runner.cpp",
    "helion/_compiler/qualcomm/device/skel_wrapper.c",
    "helion/_compiler/qualcomm/device_runner.py",
    "helion/_compiler/qualcomm/resident_gpt2.py",
    "helion/_compiler/qualcomm/resident_gpt2_generation.py",
    "helion/_compiler/qualcomm/resident_gpt2_model.py",
    "test/qualcomm_e2e_m11_i128_r1q_formal_fused_block_board_driver.py",
    "test/qualcomm_e2e_m11_i128_r1q_engineering_board_once.py",
)


class EngineeringI128Error(RuntimeError):
    pass


def _fail() -> NoReturn:
    raise EngineeringI128Error("i128 engineering board run refused") from None


def _canonical(value: object) -> bytes:
    try:
        return json.dumps(
            value,
            sort_keys=True,
            ensure_ascii=True,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("ascii") + b"\n"
    except BaseException:
        _fail()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _source_hashes(repo: Path) -> dict[str, str]:
    result = {}
    for relative in SOURCE_FILES:
        path = repo / relative
        if not path.is_file() or path.is_symlink():
            _fail()
        result[relative] = _file_sha256(path)
    return result


def _preflight_output(directory: str) -> Path:
    path = Path(directory)
    if (
        not path.is_absolute()
        or not path.is_dir()
        or path.is_symlink()
        or path.stat().st_uid != os.getuid()
        or stat.S_IMODE(path.stat().st_mode) != 0o700
        or (path / RECEIPT_BASENAME).exists()
    ):
        _fail()
    return path


def _publish(path: Path, payload: bytes) -> None:
    fd, temporary = tempfile.mkstemp(prefix=".i128_receipt_", dir=path)
    try:
        os.fchmod(fd, 0o600)
        view = memoryview(payload)
        while view:
            written = os.write(fd, view)
            if written <= 0:
                _fail()
            view = view[written:]
        os.fsync(fd)
        os.close(fd)
        fd = -1
        os.replace(temporary, path / RECEIPT_BASENAME)
        directory_fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if fd >= 0:
            os.close(fd)
        try:
            Path(temporary).unlink()
        except FileNotFoundError:
            pass


def _close_exact(session: Any, ready: dict[str, object]) -> dict[str, object]:
    before = session._request_id
    raw = session.close()
    request_id = session._request_id
    if (
        type(before) is not int
        or request_id != before + 1
        or type(raw) is not dict
        or raw.get("domain_open") != 1
        or raw.get("domain_close") != 1
        or raw.get("invoke_ok") != formal.TOTAL_INVOKES
        or raw.get("invoke_fail") != 0
    ):
        _fail()
    binding = recovery.bind_ready_close_fd_baseline(
        ready,
        raw,
        expected_session_id=ready["session_id"],
        expected_request_id=request_id,
    )
    return {
        "invoke_ok": raw["invoke_ok"],
        "invoke_fail": raw["invoke_fail"],
        "rpcmem_alloc": binding.rpcmem_alloc,
        "rpcmem_free": binding.rpcmem_free,
        "ready_fd_baseline": binding.ready_fd_baseline,
        "close_fd_count": binding.close_fd_count,
        "verified_fd_leak_delta": binding.verified_fd_leak_delta,
    }


def execute_engineering_once(output_directory: str) -> Path:
    """Build fresh, acquire the board, run W1, close, and publish one receipt."""

    output = _preflight_output(output_directory)
    repo = Path(__file__).resolve().parents[1]
    source_hashes = _source_hashes(repo)
    git_tip = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    prepared = r0.rebuild_m10_prelock()
    r0.verify_prepared_unchanged(prepared)

    from helion._compiler.qualcomm.device import abi as resident_abi
    from helion._compiler.qualcomm.device import hexagon_cross as hx
    from helion._compiler.qualcomm.device import hexagon_runner as hr
    from helion._compiler.qualcomm.device.hexagon_device_tensor import (
        RESIDENT_TENSOR_ABI_VERSION,
    )
    from helion._compiler.qualcomm.device_runner import HexagonDeviceRunner
    from helion._compiler.qualcomm.hexagon_device import DeviceConfig

    cfg = DeviceConfig.from_env()
    cross = hx.CrossToolchain.from_env()
    ndk = hr.NdkToolchain.from_env()
    if (
        cfg.device != r0._load_lock_module().BOARD_DEVICE
        or cfg.adb != ADB_PATH
        or cfg.sdk_root != SDK_PATH
        or cfg.remote_dir != REMOTE_DIRECTORY
        or str(cross.sdk_root) != SDK_PATH
        or str(ndk.root) != NDK_PATH
        or cross.dsp_arch != r0.HEXAGON_DSP_ARCH
        or resident_abi.ABI_VERSION != 2
        or resident_abi.RESIDENT_ENTRY_ABI_VERSION != 3
        or hr.RUNNER_PROTOCOL_VERSION != 5
        or RESIDENT_TENSOR_ABI_VERSION != 2
        or int(os.environ.get(
            "HELION_HEXAGON_WEIGHT_CACHE_BYTES", hr.DEFAULT_WEIGHT_CACHE_BYTES
        )) != WEIGHT_CACHE_BYTES
    ):
        _fail()
    runtime = {
        **r0.RUNTIME_VERSIONS,
        "hexagon_compiler_version": cross.version,
        "hexagon_dsp_arch": cross.dsp_arch,
        "hexagon_codegen_flags": list(hx.CODEGEN_FLAGS),
        "ndk_compiler_version": ndk.version,
        "ndk_runner_cflags": list(hr.RUNNER_CFLAGS),
        "ndk_runner_ldflags": list(hr.RUNNER_LDFLAGS),
        "host_abi_version": resident_abi.ABI_VERSION,
        "runner_protocol_version": hr.RUNNER_PROTOCOL_VERSION,
        "resident_entry_abi_version": resident_abi.RESIDENT_ENTRY_ABI_VERSION,
        "resident_tensor_abi_version": RESIDENT_TENSOR_ABI_VERSION,
    }
    host = r0.HostEnvironment(cfg, cross, ndk, runtime)
    temp_root = Path(tempfile.mkdtemp(prefix="helion_i128_engineering_"))
    temp_root.chmod(0o700)
    lock_module = r0._load_lock_module()
    lease: dict[str, object] | None = None
    opened: Any | None = None
    session_closed = False
    try:
        build, runner_build, artifact = r0._build_fresh_artifacts(
            hx, hr, host, temp_root
        )
        if _source_hashes(repo) != source_hashes:
            _fail()
        if lock_module.LOCK_PATH.exists():
            _fail()
        lease = lock_module.acquire(
            holder="A",
            purpose=PURPOSE,
            measurement_kind="correctness",
            git_tip=git_tip,
        )

        def validate_lease() -> object:
            if (
                type(lease) is not dict
                or lease.get("holder") != "A"
                or lease.get("purpose") != PURPOSE
                or lease.get("measurement_kind") != "correctness"
                or lease.get("git_tip") != git_tip
                or lease.get("pid") != os.getpid()
                or type(lease.get("token")) is not str
            ):
                _fail()
            return lease

        validate_lease()
        # The three identity probes are physical ADB traffic and therefore
        # belong strictly inside the acquired board-lock interval.
        board_identity_sha256 = i126_actual._read_board_identity(cfg)
        ownership: dict[str, object] = {}
        opened = session_adapter.open_i124_public_stack(
            validate_lease=validate_lease,
            recorder=recovery.SessionStageRecorder(),
            hexagon_runner_module=hr,
            session_type=hr.ResidentSession,
            context_type=prepared.m11.MeasuredHexagonDeviceContext,
            delegate_type=HexagonDeviceRunner,
            measured_runner_type=formal.I128MeasuredRunner,
            cfg=cfg,
            skel_so=build.so_path,
            runner_bin=runner_build.path,
            build_id=build.build_id,
            device_runner_workdir=temp_root / "device_runner",
            ownership=ownership,
        )
        capture = formal.capture_locked_once(
            prepared.bound_model, opened.measured_runner
        )
        if not formal.validate_measured_i128(capture):
            _fail()
        close = _close_exact(opened.session, opened.ready)
        session_closed = True
        lock_module.release(holder="A", token=lease["token"])
        token_sha256 = hashlib.sha256(lease["token"].encode()).hexdigest()
        lease = None
        if _source_hashes(repo) != source_hashes:
            _fail()
        receipt = {
            "schema": SCHEMA,
            "status": STATUS,
            "purpose": PURPOSE,
            "release_blocked": True,
            "formal_source_seal_complete": False,
            "git_tip": git_tip,
            "source_files": source_hashes,
            "board_identity_sha256": board_identity_sha256,
            "resident_so_sha256": artifact["resident_so_sha256"],
            "resident_build_id": build.build_id,
            "runner_bin_sha256": artifact["runner_bin_sha256"],
            "ready_fd_baseline": opened.ready_fd_baseline,
            "session_stage_telemetry_sha256": hashlib.sha256(
                _canonical(asdict(opened.telemetry))
            ).hexdigest(),
            "generated_token_ids": list(capture.result.generated_token_ids),
            "transformer_step_count": capture.result.transformer_step_count,
            "invoke_inventory": [list(item) for item in formal.EXPECTED_INVENTORY],
            "total_invoke_count": len(capture.execution.invocations),
            "mode533_invoke_count": formal.MODE533_INVOKES,
            "token_d2h_event_count": capture.token.token_d2h_event_count,
            "token_d2h_byte_count": capture.token.token_d2h_byte_count,
            "hot_h2d_event_count": capture.execution.hot_h2d_event_count,
            "terminal_hidden_materialization_count": (
                capture.result.terminal_hidden_materialization_count
            ),
            "full_logits_materialization_count": (
                capture.result.full_logits_materialization_count
            ),
            "final_committed_lengths": list(
                capture.execution.final_committed_lengths
            ),
            "all_tracked_resources_released": (
                capture.execution.all_tracked_resources_released
            ),
            "context_live_allocations_after_request": (
                capture.execution.context_live_allocations_after_request
            ),
            "close": close,
            "board_lock_token_sha256": token_sha256,
            "receipt_self_sha256": "",
        }
        receipt["receipt_self_sha256"] = hashlib.sha256(
            b"helion.qualcomm.e2e.m11.i128.engineering.v1\x00"
            + _canonical(receipt)
        ).hexdigest()
        _publish(output, _canonical(receipt))
        return output / RECEIPT_BASENAME
    finally:
        if opened is not None and not session_closed:
            try:
                if opened.context.live_allocation_ids():
                    opened.context.context_reset()
                opened.session.__exit__(None, None, None)
            except BaseException:
                pass
        if lease is not None and type(lease.get("token")) is str:
            try:
                lock_module.release(holder="A", token=lease["token"])
            except BaseException:
                pass
        shutil.rmtree(temp_root, ignore_errors=True)


def main() -> int:
    if os.environ.get(ARM_ENV) != "1":
        _fail()
    output = os.environ.get(OUTPUT_ENV)
    if type(output) is not str or not output:
        _fail()
    path = execute_engineering_once(output)
    print(json.dumps({"status": STATUS, "receipt": str(path)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
