"""One-shot physical W1+N5 engineering deployment for I129-R1R."""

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

from test import qualcomm_e2e_m11_i121_r1j_ready_fd_baseline_recovery as recovery
from test import qualcomm_e2e_m11_i124_r1m_actual_session_adapter as session_adapter
from test import qualcomm_e2e_m11_i126_r1o_actual_deployment_parent as i126_actual
from test import qualcomm_e2e_m11_i128_r1q_engineering_board_once as engineering
from test import qualcomm_e2e_m11_i129_r1r_session_residency_driver as residency
from test import qualcomm_e2e_m11_r0_canonical_prefix_board_driver as r0


SCHEMA: Final = "qualcomm-e2e-m11-i129-r1r-session-residency-board-once-v1"
STATUS: Final = "I129_SESSION_RESIDENCY_W1_N5_PHYSICAL_ENGINEERING_PASS_RELEASE_BLOCKED"
PURPOSE: Final = residency.PURPOSE
ARM_ENV: Final = "HELION_I129_SESSION_RESIDENCY_BOARD"
OUTPUT_ENV: Final = "HELION_I129_SESSION_RESIDENCY_OUTPUT"
RECEIPT_BASENAME: Final = "i129_r1r_session_residency_board_receipt.json"
TOTAL_SESSION_INVOKES: Final = 1_944
TOTAL_RPCMEM_ALLOCS: Final = 1_954
SOURCE_FILES: Final = tuple(
    item for item in engineering.SOURCE_FILES
    if item != "test/qualcomm_e2e_m11_i128_r1q_engineering_board_once.py"
) + (
    "helion/_compiler/qualcomm/resident_gpt2_experimental_canonical_prefix_measured_q8.py",
    "test/qualcomm_e2e_m11_i128_r1q_request_perf_driver.py",
    "test/qualcomm_e2e_m11_i129_r1r_session_residency_driver.py",
    "test/qualcomm_e2e_m11_i129_r1r_session_residency_board_once.py",
)


class I129ResidencyDeploymentError(RuntimeError):
    pass


def _fail() -> NoReturn:
    raise I129ResidencyDeploymentError(
        "i129 session residency board run refused"
    ) from None


def _canonical(value: object) -> bytes:
    try:
        return json.dumps(
            value, sort_keys=True, ensure_ascii=True, allow_nan=False,
            separators=(",", ":"),
        ).encode("ascii") + b"\n"
    except BaseException:
        _fail()


def _source_hashes(repo: Path) -> dict[str, str]:
    result = {}
    for relative in SOURCE_FILES:
        path = repo / relative
        if not path.is_file() or path.is_symlink():
            _fail()
        result[relative] = engineering._file_sha256(path)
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


def _publish(directory: Path, payload: bytes) -> None:
    fd, temporary = tempfile.mkstemp(prefix=".i129_residency_", dir=directory)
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
        os.replace(temporary, directory / RECEIPT_BASENAME)
        directory_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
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


def _seal_receipt(value: dict[str, object]) -> dict[str, object]:
    if (
        value.get("receipt_domain_sha256") != ""
        or value.get("receipt_self_sha256") != ""
    ):
        _fail()
    sealed = dict(value)
    sealed["receipt_domain_sha256"] = hashlib.sha256(
        b"helion.qualcomm.e2e.m11.i129.residency.receipt.domain.v1\0"
        + _canonical(value)
    ).hexdigest()
    sealed["receipt_self_sha256"] = hashlib.sha256(
        b"helion.qualcomm.e2e.m11.i129.residency.receipt.self.v1\0"
        + _canonical(sealed)
    ).hexdigest()
    return sealed


def validate_receipt(value: object) -> bool:
    try:
        if type(value) is not dict:
            return False
        supplied_domain = value.get("receipt_domain_sha256")
        supplied_self = value.get("receipt_self_sha256")
        if (
            type(supplied_domain) is not str or len(supplied_domain) != 64
            or type(supplied_self) is not str or len(supplied_self) != 64
        ):
            return False
        unsigned = dict(value)
        unsigned["receipt_domain_sha256"] = ""
        unsigned["receipt_self_sha256"] = ""
        expected_domain = hashlib.sha256(
            b"helion.qualcomm.e2e.m11.i129.residency.receipt.domain.v1\0"
            + _canonical(unsigned)
        ).hexdigest()
        with_domain = dict(unsigned)
        with_domain["receipt_domain_sha256"] = expected_domain
        expected_self = hashlib.sha256(
            b"helion.qualcomm.e2e.m11.i129.residency.receipt.self.v1\0"
            + _canonical(with_domain)
        ).hexdigest()
        return supplied_domain == expected_domain and supplied_self == expected_self
    except BaseException:
        return False


def _close_exact(session: Any, ready: dict[str, object]) -> dict[str, object]:
    try:
        before = session._request_id
        raw = session.close()
        request_id = session._request_id
        if (
            type(before) is not int
            or request_id != before + 1
            or type(raw) is not dict
            or raw.get("domain_open") != 1
            or raw.get("domain_close") != 1
            or raw.get("invoke_ok") != TOTAL_SESSION_INVOKES
            or raw.get("invoke_fail") != 0
        ):
            _fail()
        binding = recovery.bind_ready_close_fd_baseline(
            ready, raw,
            expected_session_id=ready["session_id"],
            expected_request_id=request_id,
        )
        if (
            binding.rpcmem_alloc != TOTAL_RPCMEM_ALLOCS
            or binding.rpcmem_free != TOTAL_RPCMEM_ALLOCS
        ):
            _fail()
        return {
            "invoke_ok": raw["invoke_ok"],
            "invoke_fail": raw["invoke_fail"],
            "rpcmem_alloc": binding.rpcmem_alloc,
            "rpcmem_free": binding.rpcmem_free,
            "ready_fd_baseline": binding.ready_fd_baseline,
            "close_fd_count": binding.close_fd_count,
            "verified_fd_leak_delta": binding.verified_fd_leak_delta,
        }
    except I129ResidencyDeploymentError:
        raise
    except BaseException:
        _fail()


def _validate_campaign(campaign: residency.I129ResidencyCampaign) -> None:
    requests = (campaign.warmup, *campaign.samples)
    if (
        type(campaign) is not residency.I129ResidencyCampaign
        or campaign.schema != residency.SCHEMA
        or campaign.status != residency.STATUS
        or campaign.purpose != residency.PURPOSE
        or len(campaign.samples) != 5
        or campaign.complete_board_e2e is not True
        or campaign.qualification_authorized is not False
        or campaign.performance_threshold_defined is not False
        or campaign.performance_gate_met is not False
        or campaign.release_blocked is not True
        or campaign.live_allocations_after_owner_close != 0
        or campaign.persistent_identities_stable is not True
        or campaign.request_state_identities_distinct is not True
        or len({item.state_allocation_label for item in requests}) != 6
        or len({item.session_label for item in requests}) != 1
        or len({item.persistent_identity_sha256 for item in requests}) != 1
        or any(not item.topology_verified for item in requests)
    ):
        _fail()


def execute_residency_once(output_directory: str) -> Path:
    output = _preflight_output(output_directory)
    repo = Path(__file__).resolve().parents[1]
    source_hashes = _source_hashes(repo)
    git_tip = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True,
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
    lock_module = r0._load_lock_module()
    if (
        cfg.device != lock_module.BOARD_DEVICE
        or cfg.adb != engineering.ADB_PATH
        or cfg.sdk_root != engineering.SDK_PATH
        or cfg.remote_dir != engineering.REMOTE_DIRECTORY
        or str(cross.sdk_root) != engineering.SDK_PATH
        or str(ndk.root) != engineering.NDK_PATH
        or cross.dsp_arch != r0.HEXAGON_DSP_ARCH
        or resident_abi.ABI_VERSION != 2
        or resident_abi.RESIDENT_ENTRY_ABI_VERSION != 3
        or hr.RUNNER_PROTOCOL_VERSION != 5
        or RESIDENT_TENSOR_ABI_VERSION != 2
        or int(os.environ.get(
            "HELION_HEXAGON_WEIGHT_CACHE_BYTES", hr.DEFAULT_WEIGHT_CACHE_BYTES
        )) != engineering.WEIGHT_CACHE_BYTES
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
    temp_root = Path(tempfile.mkdtemp(prefix="helion_i129_residency_"))
    temp_root.chmod(0o700)
    lease: dict[str, object] | None = None
    opened: Any | None = None
    session_closed = False
    try:
        build, runner_build, artifact = r0._build_fresh_artifacts(
            hx, hr, host, temp_root
        )
        if _source_hashes(repo) != source_hashes or lock_module.LOCK_PATH.exists():
            _fail()
        lease = lock_module.acquire(
            holder="A", purpose=PURPOSE,
            measurement_kind="performance", git_tip=git_tip,
        )

        def validate_lease() -> object:
            if (
                type(lease) is not dict
                or lease.get("holder") != "A"
                or lease.get("purpose") != PURPOSE
                or lease.get("measurement_kind") != "performance"
                or lease.get("git_tip") != git_tip
                or lease.get("pid") != os.getpid()
                or type(lease.get("token")) is not str
            ):
                _fail()
            return lease

        validate_lease()
        board_identity_sha256 = i126_actual._read_board_identity(cfg)
        ownership: dict[str, object] = {}
        opened = session_adapter.open_i124_public_stack(
            validate_lease=validate_lease,
            recorder=recovery.SessionStageRecorder(),
            hexagon_runner_module=hr,
            session_type=hr.ResidentSession,
            context_type=prepared.m11.MeasuredHexagonDeviceContext,
            delegate_type=HexagonDeviceRunner,
            measured_runner_type=residency.I129TimedMeasuredRunner,
            cfg=cfg,
            skel_so=build.so_path,
            runner_bin=runner_build.path,
            build_id=build.build_id,
            device_runner_workdir=temp_root / "device_runner",
            ownership=ownership,
        )
        if type(opened.measured_runner) is not residency.I129TimedMeasuredRunner:
            _fail()
        campaign = residency.run_session_residency_campaign(
            prepared.bound_model, opened.measured_runner
        )
        _validate_campaign(campaign)
        close = _close_exact(opened.session, opened.ready)
        session_closed = True
        lock_module.release(holder="A", token=lease["token"])
        token_sha256 = hashlib.sha256(lease["token"].encode()).hexdigest()
        lease = None
        if _source_hashes(repo) != source_hashes:
            _fail()
        receipt = _seal_receipt({
            "schema": SCHEMA,
            "status": STATUS,
            "purpose": PURPOSE,
            "engineering_evidence": True,
            "release_blocked": True,
            "qualification_authorized": False,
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
            "campaign": asdict(campaign),
            "total_session_invokes": TOTAL_SESSION_INVOKES,
            "close": close,
            "board_lock_token_sha256": token_sha256,
            "receipt_domain_sha256": "",
            "receipt_self_sha256": "",
        })
        if not validate_receipt(receipt):
            _fail()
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
    path = execute_residency_once(output)
    print(json.dumps({"status": STATUS, "receipt": str(path)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
