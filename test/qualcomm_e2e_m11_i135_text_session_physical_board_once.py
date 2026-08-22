"""Sealed one-shot parent for two I135 text requests in one physical session."""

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

from helion._compiler.qualcomm import resident_gpt2_text as text_api
from test import qualcomm_e2e_m11_i121_r1j_ready_fd_baseline_recovery as recovery
from test import qualcomm_e2e_m11_i124_r1m_actual_session_adapter as session_adapter
from test import qualcomm_e2e_m11_i126_r1o_actual_deployment_parent as i126_actual
from test import qualcomm_e2e_m11_i128_r1q_engineering_board_once as engineering
from test import qualcomm_e2e_m11_i130_r1s_streaming_driver as i130
from test import qualcomm_e2e_m11_i133_text_physical_board_once as i133_parent
from test import qualcomm_e2e_m11_i135_text_session_physical_driver as driver
from test import qualcomm_e2e_m11_r0_canonical_prefix_board_driver as r0


SCHEMA: Final = "qualcomm-e2e-m11-i135-text-session-board-once-v1"
STATUS: Final = driver.STATUS
PURPOSE: Final = driver.PURPOSE
ARM_ENV: Final = "HELION_I135_TEXT_SESSION_BOARD"
OUTPUT_ENV: Final = "HELION_I135_TEXT_SESSION_OUTPUT"
TOKENIZER_SNAPSHOT_ENV: Final = i133_parent.TOKENIZER_SNAPSHOT_ENV
RECEIPT_BASENAME: Final = "i135_text_session_board_receipt.json"
TOTAL_SESSION_INVOKES: Final = 648
TOTAL_RPCMEM_ALLOCS: Final = 654
SOURCE_FILES: Final = i133_parent.SOURCE_FILES + (
    "test/test_qualcomm_hexagon_e2e_m11_i135_text_session.py",
    "test/qualcomm_e2e_m11_i135_text_session_physical_driver.py",
    "test/qualcomm_e2e_m11_i135_text_session_physical_board_once.py",
    "test/test_qualcomm_hexagon_e2e_m11_i135_text_session_physical_board_once.py",
)


class I135TextSessionDeploymentError(RuntimeError):
    pass


def _fail() -> NoReturn:
    raise I135TextSessionDeploymentError(
        "i135 physical text session board run refused"
    ) from None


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
    fd, temporary = tempfile.mkstemp(prefix=".i135_text_", dir=directory)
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
    if value.get("receipt_domain_sha256") != "" or value.get(
        "receipt_self_sha256"
    ) != "":
        _fail()
    sealed = dict(value)
    sealed["receipt_domain_sha256"] = hashlib.sha256(
        b"helion.qualcomm.e2e.m11.i135.text.session.receipt.domain.v1\0"
        + i133_parent._canonical(value)
    ).hexdigest()
    sealed["receipt_self_sha256"] = hashlib.sha256(
        b"helion.qualcomm.e2e.m11.i135.text.session.receipt.self.v1\0"
        + i133_parent._canonical(sealed)
    ).hexdigest()
    return sealed


def _validate_payload(value: dict[str, object]) -> bool:
    try:
        close = value["close"]
        requests = value["text_requests"]
        samples = value["samples"]
        fingerprint = value["build_fingerprint"]
        tokenizer = value["tokenizer"]
        return bool(
            value["schema"] == SCHEMA
            and value["status"] == STATUS
            and value["purpose"] == PURPOSE
            and value["physical_board_executed"] is True
            and value["complete_board_text_e2e"] is True
            and value["session_owned_i129_resources"] is True
            and value["runner_adb_resident_session_borrowed"] is True
            and value["request_count"] == 2
            and type(requests) is list
            and len(requests) == 2
            and all(i133_parent._validate_text_projection(item) for item in requests)
            and type(samples) in (list, tuple)
            and len(samples) == 2
            and all(sample["total_invoke_count"] == 324 for sample in samples)
            and tuple(sample["request_ordinal"] for sample in samples) == (0, 1)
            and tuple(sample["warmup"] for sample in samples) == (True, False)
            and all(
                tuple(sample["generated_token_ids"])
                == driver.i133.i111.EXPECTED_TOKENS
                for sample in samples
            )
            and len({sample["state_allocation_label"] for sample in samples}) == 2
            and all(
                type(sample["state_allocation_label"]) is str
                and len(sample["state_allocation_label"]) == 64
                for sample in samples
            )
            and len({sample["persistent_identity_sha256"] for sample in samples}) == 1
            and len({sample["session_label"] for sample in samples}) == 1
            and all(
                type(sample["persistent_identity_sha256"]) is str
                and len(sample["persistent_identity_sha256"]) == 64
                for sample in samples
            )
            and all(
                type(sample["session_label"]) is str and bool(sample["session_label"])
                for sample in samples
            )
            and all(sample["topology_verified"] is True for sample in samples)
            and all(sample["state_released"] is True for sample in samples)
            and all(sample["state_allocation_count"] == 1 for sample in samples)
            and all(sample["state_h2d_event_count"] == 12 for sample in samples)
            and all(sample["hot_h2d_event_count"] == 0 for sample in samples)
            and all(sample["token_d2h_event_count"] == 16 for sample in samples)
            and all(sample["token_d2h_byte_count"] == 64 for sample in samples)
            and all(sample["persistent_resources_live"] is True for sample in samples)
            and tuple(sample["first_resident_invoke"] for sample in samples)
            == (1, 325)
            and tuple(sample["last_resident_invoke"] for sample in samples)
            == (324, 648)
            and value["persistent_identity_reused"] is True
            and value["request_state_identities_distinct"] is True
            and value["text_session_closed"] is True
            and value["live_allocations_after_owner_close"] == 0
            and value["artifact_seal_before_after_exact"] is True
            and value["prepared_unchanged_check_count"] == 3
            and value["board_lock_acquire_count"] == 1
            and value["board_lock_released"] is True
            and value["release_blocked"] is True
            and value["qualification_authorized"] is False
            and value["model_anchors"]
            == {
                "binding_sha256": r0.ASSET_BINDING_SHA256,
                "model_state_sha256": r0.MODEL_STATE_SHA256,
                "manifest_sha256": r0.MANIFEST_SHA256,
                "quantization_contract_id": r0.Q8_CONTRACT_ID,
            }
            and tokenizer["model_id"] == text_api.GPT2_TEXT_MODEL_ID
            and tokenizer["revision"] == text_api.GPT2_TEXT_MODEL_REVISION
            and tokenizer["asset_sha256"] == text_api.GPT2_TEXT_ASSET_SHA256
            and type(fingerprint) is dict
            and fingerprint["resident_only"] is True
            and fingerprint["compiler_version"] == r0.HEXAGON_COMPILER_VERSION
            and fingerprint["dsp_arch"] == r0.HEXAGON_DSP_ARCH
            and fingerprint["abi_version"] == 2
            and fingerprint["codegen_flags"]
            == ["-mhvx", "-mhvx-length=128B", "-O2", "-ffp-contract=off"]
            and fingerprint["so_sha256"] == value["resident_so_sha256"]
            and fingerprint["abi_header_sha256"]
            == value["source_files"][
                "helion/_compiler/qualcomm/device/helion_hexagon_abi.h"
            ]
            and fingerprint["resident_i128_block_native_sha256"]
            == value["source_files"][
                "helion/_compiler/qualcomm/device/helion_resident_i128_block_native.c"
            ]
            and value["total_session_invokes"] == TOTAL_SESSION_INVOKES
            and value["expected_rpcmem_allocations"] == TOTAL_RPCMEM_ALLOCS
            and close["invoke_ok"] == TOTAL_SESSION_INVOKES
            and close["invoke_fail"] == 0
            and close["rpcmem_alloc"] == TOTAL_RPCMEM_ALLOCS
            and close["rpcmem_free"] == TOTAL_RPCMEM_ALLOCS
            and close["verified_fd_leak_delta"] == 0
            and set(value["source_files"]) == set(SOURCE_FILES)
            and all(
                type(digest) is str and len(digest) == 64
                for digest in value["source_files"].values()
            )
            and type(value["resident_so_sha256"]) is str
            and len(value["resident_so_sha256"]) == 64
            and type(value["runner_bin_sha256"]) is str
            and len(value["runner_bin_sha256"]) == 64
            and type(value["board_identity_sha256"]) is str
            and len(value["board_identity_sha256"]) == 64
        )
    except BaseException:
        return False


def validate_receipt(value: object) -> bool:
    try:
        if type(value) is not dict or not _validate_payload(value):
            return False
        supplied_domain = value.get("receipt_domain_sha256")
        supplied_self = value.get("receipt_self_sha256")
        if (
            type(supplied_domain) is not str
            or len(supplied_domain) != 64
            or type(supplied_self) is not str
            or len(supplied_self) != 64
        ):
            return False
        unsigned = dict(value)
        unsigned["receipt_domain_sha256"] = ""
        unsigned["receipt_self_sha256"] = ""
        expected_domain = hashlib.sha256(
            b"helion.qualcomm.e2e.m11.i135.text.session.receipt.domain.v1\0"
            + i133_parent._canonical(unsigned)
        ).hexdigest()
        with_domain = dict(unsigned)
        with_domain["receipt_domain_sha256"] = expected_domain
        expected_self = hashlib.sha256(
            b"helion.qualcomm.e2e.m11.i135.text.session.receipt.self.v1\0"
            + i133_parent._canonical(with_domain)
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
            or type(raw) is not dict
            or request_id != before + 1
            or raw.get("domain_open") != 1
            or raw.get("domain_close") != 1
            or raw.get("invoke_ok") != TOTAL_SESSION_INVOKES
            or raw.get("invoke_fail") != 0
        ):
            _fail()
        binding = recovery.bind_ready_close_fd_baseline(
            ready,
            raw,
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
    except I135TextSessionDeploymentError:
        raise
    except BaseException:
        _fail()


def execute_session_once(output_directory: str, snapshot_directory: str) -> Path:
    output = _preflight_output(output_directory)
    snapshot = Path(snapshot_directory)
    tokenizer_hashes = i133_parent._tokenizer_hashes(snapshot)
    tokenizer = text_api.load_pinned_local_gpt2_tokenizer(snapshot)
    repo = Path(__file__).resolve().parents[1]
    source_hashes = _source_hashes(repo)
    git_tip = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    prepared = r0.rebuild_m10_prelock()
    asset = prepared.prefix_result.asset_receipt
    anchors = {
        "binding_sha256": asset.binding_sha256,
        "model_state_sha256": asset.model_state_sha256,
        "manifest_sha256": asset.manifest_sha256,
        "quantization_contract_id": asset.quantization_contract_id,
    }
    if anchors != {
        "binding_sha256": r0.ASSET_BINDING_SHA256,
        "model_state_sha256": r0.MODEL_STATE_SHA256,
        "manifest_sha256": r0.MANIFEST_SHA256,
        "quantization_contract_id": r0.Q8_CONTRACT_ID,
    }:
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
        or int(
            os.environ.get(
                "HELION_HEXAGON_WEIGHT_CACHE_BYTES",
                hr.DEFAULT_WEIGHT_CACHE_BYTES,
            )
        )
        != engineering.WEIGHT_CACHE_BYTES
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
        "host_abi_version": 2,
        "runner_protocol_version": 5,
        "resident_entry_abi_version": 3,
        "resident_tensor_abi_version": 2,
    }
    host = r0.HostEnvironment(cfg, cross, ndk, runtime)
    temp_root = Path(tempfile.mkdtemp(prefix="helion_i135_text_"))
    temp_root.chmod(0o700)
    lease: dict[str, object] | None = None
    opened: Any | None = None
    session_closed = False
    try:
        build, runner_build, artifact = r0._build_fresh_artifacts(
            hx, hr, host, temp_root
        )
        frozen = {
            "so": engineering._file_sha256(build.so_path),
            "runner": engineering._file_sha256(runner_build.path),
        }
        r0.verify_prepared_unchanged(prepared)
        if (
            _source_hashes(repo) != source_hashes
            or i133_parent._tokenizer_hashes(snapshot) != tokenizer_hashes
            or frozen
            != {
                "so": artifact["resident_so_sha256"],
                "runner": artifact["runner_bin_sha256"],
            }
            or lock_module.LOCK_PATH.exists()
        ):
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
        board_identity = i126_actual._read_board_identity(cfg)
        opened = session_adapter.open_i124_public_stack(
            validate_lease=validate_lease,
            recorder=recovery.SessionStageRecorder(),
            hexagon_runner_module=hr,
            session_type=hr.ResidentSession,
            context_type=prepared.m11.MeasuredHexagonDeviceContext,
            delegate_type=HexagonDeviceRunner,
            measured_runner_type=i130.I130StreamingTimedRunner,
            cfg=cfg,
            skel_so=build.so_path,
            runner_bin=runner_build.path,
            build_id=build.build_id,
            device_runner_workdir=temp_root / "device_runner",
            ownership={},
        )
        result = driver.run_text_session_pair(
            prepared.bound_model, opened.measured_runner, tokenizer
        )
        validate_lease()
        close = _close_exact(opened.session, opened.ready)
        session_closed = True
        r0.verify_prepared_unchanged(prepared)
        if (
            _source_hashes(repo) != source_hashes
            or i133_parent._tokenizer_hashes(snapshot) != tokenizer_hashes
            or {
                "so": engineering._file_sha256(build.so_path),
                "runner": engineering._file_sha256(runner_build.path),
            }
            != frozen
        ):
            _fail()
        token_sha = hashlib.sha256(lease["token"].encode()).hexdigest()
        lock_module.release(holder="A", token=lease["token"])
        lease = None
        r0.verify_prepared_unchanged(prepared)
        if (
            lock_module.LOCK_PATH.exists()
            or _source_hashes(repo) != source_hashes
            or i133_parent._tokenizer_hashes(snapshot) != tokenizer_hashes
            or {
                "so": engineering._file_sha256(build.so_path),
                "runner": engineering._file_sha256(runner_build.path),
            }
            != frozen
        ):
            _fail()
        receipt = _seal_receipt(
            {
                "schema": SCHEMA,
                "status": STATUS,
                "purpose": PURPOSE,
                "physical_board_executed": True,
                "complete_board_text_e2e": result.complete_board_text_e2e,
                "session_owned_i129_resources": True,
                "runner_adb_resident_session_borrowed": True,
                "request_count": 2,
                "text_requests": [
                    i133_parent._text_projection(item)
                    for item in result.text_results
                ],
                "timings": [asdict(item) for item in result.timings],
                "samples": [asdict(item) for item in result.samples],
                "cold_stage": asdict(result.cold_stage),
                "persistent_identity_reused": result.persistent_identity_reused,
                "request_state_identities_distinct": (
                    result.request_state_identities_distinct
                ),
                "text_session_closed": result.text_session_closed,
                "live_allocations_after_owner_close": (
                    result.live_allocations_after_owner_close
                ),
                "artifact_seal_before_after_exact": True,
                "prepared_unchanged_check_count": 3,
                "board_lock_acquire_count": 1,
                "board_lock_released": True,
                "release_blocked": result.release_blocked,
                "qualification_authorized": False,
                "model_anchors": anchors,
                "git_tip": git_tip,
                "source_files": source_hashes,
                "tokenizer": {
                    "model_id": text_api.GPT2_TEXT_MODEL_ID,
                    "revision": text_api.GPT2_TEXT_MODEL_REVISION,
                    "asset_sha256": tokenizer_hashes,
                },
                "board_identity_sha256": board_identity,
                "resident_build_id": build.build_id,
                "resident_so_sha256": frozen["so"],
                "runner_bin_sha256": frozen["runner"],
                "build_fingerprint": build.fingerprint,
                "ready_fd_baseline": opened.ready_fd_baseline,
                "total_session_invokes": TOTAL_SESSION_INVOKES,
                "expected_rpcmem_allocations": TOTAL_RPCMEM_ALLOCS,
                "close": close,
                "board_lock_token_sha256": token_sha,
                "receipt_domain_sha256": "",
                "receipt_self_sha256": "",
            }
        )
        if not validate_receipt(receipt):
            _fail()
        _publish(output, i133_parent._canonical(receipt))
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
    snapshot = os.environ.get(TOKENIZER_SNAPSHOT_ENV)
    if (
        type(output) is not str
        or not output
        or type(snapshot) is not str
        or not snapshot
    ):
        _fail()
    path = execute_session_once(output, snapshot)
    print(json.dumps({"status": STATUS, "receipt": str(path)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
