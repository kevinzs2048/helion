"""Sealed one-shot real-board parent for I133 text end to end."""

from __future__ import annotations

import codecs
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
from test import qualcomm_e2e_m11_i130_r1s_streaming_board_once as i130_parent
from test import qualcomm_e2e_m11_i130_r1s_streaming_driver as i130
from test import qualcomm_e2e_m11_i133_text_physical_driver as driver
from test import qualcomm_e2e_m11_r0_canonical_prefix_board_driver as r0


SCHEMA: Final = "qualcomm-e2e-m11-i133-text-physical-board-once-v1"
STATUS: Final = driver.STATUS
PURPOSE: Final = driver.PURPOSE
ARM_ENV: Final = "HELION_I133_TEXT_PHYSICAL_BOARD"
OUTPUT_ENV: Final = "HELION_I133_TEXT_PHYSICAL_OUTPUT"
TOKENIZER_SNAPSHOT_ENV: Final = "HELION_I133_GPT2_SNAPSHOT"
RECEIPT_BASENAME: Final = "i133_text_physical_board_receipt.json"
TOTAL_SESSION_INVOKES: Final = 324
TOTAL_RPCMEM_ALLOCS: Final = 329
SOURCE_FILES: Final = i130_parent.SOURCE_FILES + (
    "helion/_compiler/qualcomm/resident_gpt2_text.py",
    "test/qualcomm_e2e_m11_i133_text_physical_driver.py",
    "test/qualcomm_e2e_m11_i133_text_physical_board_once.py",
    "test/test_qualcomm_hexagon_e2e_m11_i133_text.py",
    "test/test_qualcomm_hexagon_e2e_m11_i133_text_physical_board_once.py",
)


class I133TextPhysicalDeploymentError(RuntimeError):
    pass


def _fail() -> NoReturn:
    raise I133TextPhysicalDeploymentError(
        "i133 physical text board run refused"
    ) from None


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


def _source_hashes(repo: Path) -> dict[str, str]:
    result = {}
    for relative in SOURCE_FILES:
        path = repo / relative
        if not path.is_file() or path.is_symlink():
            _fail()
        result[relative] = engineering._file_sha256(path)
    return result


def _tokenizer_hashes(snapshot: Path) -> dict[str, str]:
    if snapshot.name != text_api.GPT2_TEXT_MODEL_REVISION:
        _fail()
    result = {}
    for name, expected in text_api.GPT2_TEXT_ASSET_SHA256.items():
        path = snapshot / name
        if not path.is_file():
            _fail()
        actual = engineering._file_sha256(path)
        if actual != expected:
            _fail()
        result[name] = actual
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
    fd, temporary = tempfile.mkstemp(prefix=".i133_text_", dir=directory)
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
        b"helion.qualcomm.e2e.m11.i133.text.receipt.domain.v1\0"
        + _canonical(value)
    ).hexdigest()
    sealed["receipt_self_sha256"] = hashlib.sha256(
        b"helion.qualcomm.e2e.m11.i133.text.receipt.self.v1\0"
        + _canonical(sealed)
    ).hexdigest()
    return sealed


def _event_projection(event: text_api.ResidentGPT2TextStreamEvent) -> dict[str, object]:
    return {
        "token_index": event.token_index,
        "token_id": event.token_id,
        "ingress_position": event.ingress_position,
        "raw_bytes_hex": event.raw_bytes.hex(),
        "raw_byte_count": len(event.raw_bytes),
        "raw_bytes_sha256": event.raw_bytes_sha256,
        "text_delta": event.text_delta,
        "utf8_replacement_emitted": event.utf8_replacement_emitted,
        "eos_text_suppressed": event.eos_text_suppressed,
        "final": event.final,
    }


def _text_projection(
    result: text_api.ResidentGPT2TextGenerationResult,
) -> dict[str, object]:
    return {
        "prompt_text": result.prompt_text,
        "prompt_text_sha256": result.prompt_text_sha256,
        "prompt_token_ids": list(result.prompt_token_ids),
        "token_result": asdict(result.token_result),
        "events": [_event_projection(event) for event in result.events],
        "generated_text": result.generated_text,
        "generated_text_sha256": result.generated_text_sha256,
        "utf8_replacement_count": result.utf8_replacement_count,
        "utf8_replacement_emitted": result.utf8_replacement_emitted,
        "contract_id": result.contract_id,
    }


def _validate_text_projection(value: object) -> bool:
    try:
        if type(value) is not dict:
            return False
        events = value["events"]
        token_result = value["token_result"]
        if (
            value["prompt_text"] != driver.CANONICAL_PROMPT
            or value["prompt_text_sha256"]
            != hashlib.sha256(driver.CANONICAL_PROMPT.encode("utf-8")).hexdigest()
            or value["prompt_token_ids"] != list(driver.i111.EXPECTED_PROMPT)
            or value["generated_text"] != driver.EXPECTED_GENERATED_TEXT
            or value["generated_text_sha256"]
            != driver.EXPECTED_GENERATED_TEXT_SHA256
            or value["utf8_replacement_count"] != 0
            or value["utf8_replacement_emitted"] is not False
            or value["contract_id"] != text_api.GPT2_TEXT_CONTRACT_ID
            or type(token_result) is not dict
            or tuple(token_result["prompt_token_ids"])
            != driver.i111.EXPECTED_PROMPT
            or tuple(token_result["generated_token_ids"])
            != driver.i111.EXPECTED_TOKENS
            or tuple(token_result["all_token_ids"])
            != driver.i111.EXPECTED_PROMPT + driver.i111.EXPECTED_TOKENS
            or token_result["max_new_tokens"] != 16
            or token_result["eos_token_id"] is not None
            or token_result["finish_reason"] != "max_new_tokens"
            or token_result["transformer_step_count"] != 22
            or token_result["token_only_selection_count"] != 16
            or token_result["token_d2h_byte_count"] != 64
            or type(events) is not list
            or len(events) != 16
        ):
            return False
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        deltas = []
        for index, (event, expected_token) in enumerate(
            zip(events, driver.i111.EXPECTED_TOKENS, strict=True)
        ):
            if type(event) is not dict:
                return False
            raw = bytes.fromhex(event["raw_bytes_hex"])
            expected_delta = decoder.decode(raw, final=index == 15)
            if (
                event["token_index"] != index
                or event["token_id"] != expected_token
                or event["ingress_position"] != 6 + index
                or event["raw_byte_count"] != len(raw)
                or event["raw_bytes_sha256"]
                != hashlib.sha256(raw).hexdigest()
                or event["text_delta"] != expected_delta
                or event["utf8_replacement_emitted"] is not False
                or event["eos_text_suppressed"] is not False
                or event["final"] is not (index == 15)
            ):
                return False
            deltas.append(event["text_delta"])
        return "".join(deltas) == driver.EXPECTED_GENERATED_TEXT
    except BaseException:
        return False


def _validate_payload(value: dict[str, object]) -> bool:
    try:
        close = value["close"]
        sample = value["sample"]
        tokenizer = value["tokenizer"]
        return bool(
            value["schema"] == SCHEMA
            and value["status"] == STATUS
            and value["purpose"] == PURPOSE
            and value["engineering_evidence"] is True
            and value["physical_board_executed"] is True
            and value["text_input_tokenization_included"] is True
            and value["incremental_text_detokenization_included"] is True
            and value["complete_board_text_e2e"] is True
            and value["release_blocked"] is True
            and value["qualification_authorized"] is False
            and value["artifact_seal_before_after_exact"] is True
            and type(value["build_fingerprint"]) is dict
            and bool(value["build_fingerprint"])
            and value["build_fingerprint"]["resident_only"] is True
            and value["build_fingerprint"]["compiler_version"]
            == r0.HEXAGON_COMPILER_VERSION
            and value["build_fingerprint"]["dsp_arch"] == r0.HEXAGON_DSP_ARCH
            and value["build_fingerprint"]["abi_version"] == 2
            and value["build_fingerprint"]["codegen_flags"]
            == ["-mhvx", "-mhvx-length=128B", "-O2", "-ffp-contract=off"]
            and value["build_fingerprint"]["so_sha256"]
            == value["resident_so_sha256"]
            and value["build_fingerprint"]["abi_header_sha256"]
            == value["source_files"][
                "helion/_compiler/qualcomm/device/helion_hexagon_abi.h"
            ]
            and value["build_fingerprint"][
                "resident_i128_block_native_sha256"
            ]
            == value["source_files"][
                "helion/_compiler/qualcomm/device/helion_resident_i128_block_native.c"
            ]
            and value["prepared_unchanged_check_count"] == 3
            and value["model_anchors"]
            == {
                "binding_sha256": r0.ASSET_BINDING_SHA256,
                "model_state_sha256": r0.MODEL_STATE_SHA256,
                "manifest_sha256": r0.MANIFEST_SHA256,
                "quantization_contract_id": r0.Q8_CONTRACT_ID,
            }
            and value["board_lock_acquire_count"] == 1
            and value["board_lock_released"] is True
            and _validate_text_projection(value["text_request"])
            and tokenizer["model_id"] == text_api.GPT2_TEXT_MODEL_ID
            and tokenizer["revision"] == text_api.GPT2_TEXT_MODEL_REVISION
            and tokenizer["asset_sha256"] == text_api.GPT2_TEXT_ASSET_SHA256
            and sample["total_invoke_count"] == TOTAL_SESSION_INVOKES
            and tuple(sample["generated_token_ids"])
            == driver.i111.EXPECTED_TOKENS
            and sample["state_released"] is True
            and sample["token_d2h_event_count"] == 16
            and sample["token_d2h_byte_count"] == 64
            and value["live_allocations_after_owner_close"] == 0
            and value["total_session_invokes"] == TOTAL_SESSION_INVOKES
            and value["expected_rpcmem_allocations"] == TOTAL_RPCMEM_ALLOCS
            and close["invoke_ok"] == TOTAL_SESSION_INVOKES
            and close["invoke_fail"] == 0
            and close["rpcmem_alloc"] == TOTAL_RPCMEM_ALLOCS
            and close["rpcmem_free"] == TOTAL_RPCMEM_ALLOCS
            and close["verified_fd_leak_delta"] == 0
            and type(value["source_files"]) is dict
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
            b"helion.qualcomm.e2e.m11.i133.text.receipt.domain.v1\0"
            + _canonical(unsigned)
        ).hexdigest()
        with_domain = dict(unsigned)
        with_domain["receipt_domain_sha256"] = expected_domain
        expected_self = hashlib.sha256(
            b"helion.qualcomm.e2e.m11.i133.text.receipt.self.v1\0"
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
    except I133TextPhysicalDeploymentError:
        raise
    except BaseException:
        _fail()


def execute_text_once(output_directory: str, snapshot_directory: str) -> Path:
    output = _preflight_output(output_directory)
    snapshot = Path(snapshot_directory)
    tokenizer_hashes = _tokenizer_hashes(snapshot)
    tokenizer = text_api.load_pinned_local_gpt2_tokenizer(snapshot)
    repo = Path(__file__).resolve().parents[1]
    source_hashes = _source_hashes(repo)
    git_tip = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    prepared = r0.rebuild_m10_prelock()
    asset_receipt = prepared.prefix_result.asset_receipt
    model_anchors = {
        "binding_sha256": asset_receipt.binding_sha256,
        "model_state_sha256": asset_receipt.model_state_sha256,
        "manifest_sha256": asset_receipt.manifest_sha256,
        "quantization_contract_id": asset_receipt.quantization_contract_id,
    }
    if model_anchors != {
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
        "host_abi_version": resident_abi.ABI_VERSION,
        "runner_protocol_version": hr.RUNNER_PROTOCOL_VERSION,
        "resident_entry_abi_version": resident_abi.RESIDENT_ENTRY_ABI_VERSION,
        "resident_tensor_abi_version": RESIDENT_TENSOR_ABI_VERSION,
    }
    host = r0.HostEnvironment(cfg, cross, ndk, runtime)
    temp_root = Path(tempfile.mkdtemp(prefix="helion_i133_text_"))
    temp_root.chmod(0o700)
    lease: dict[str, object] | None = None
    opened: Any | None = None
    session_closed = False
    try:
        build, runner_build, artifact = r0._build_fresh_artifacts(
            hx, hr, host, temp_root
        )
        frozen_artifacts = {
            "resident_so_sha256": engineering._file_sha256(build.so_path),
            "runner_bin_sha256": engineering._file_sha256(runner_build.path),
        }
        r0.verify_prepared_unchanged(prepared)
        if (
            _source_hashes(repo) != source_hashes
            or _tokenizer_hashes(snapshot) != tokenizer_hashes
            or frozen_artifacts
            != {
                "resident_so_sha256": artifact["resident_so_sha256"],
                "runner_bin_sha256": artifact["runner_bin_sha256"],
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
        board_identity_sha256 = i126_actual._read_board_identity(cfg)
        ownership: dict[str, object] = {}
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
            ownership=ownership,
        )
        if type(opened.measured_runner) is not i130.I130StreamingTimedRunner:
            _fail()
        result = driver.run_text_request(
            prepared.bound_model,
            opened.measured_runner,
            tokenizer,
        )
        validate_lease()
        close = _close_exact(opened.session, opened.ready)
        session_closed = True
        r0.verify_prepared_unchanged(prepared)
        if (
            _source_hashes(repo) != source_hashes
            or _tokenizer_hashes(snapshot) != tokenizer_hashes
            or {
                "resident_so_sha256": engineering._file_sha256(build.so_path),
                "runner_bin_sha256": engineering._file_sha256(runner_build.path),
            }
            != frozen_artifacts
        ):
            _fail()
        lock_module.release(holder="A", token=lease["token"])
        token_sha256 = hashlib.sha256(lease["token"].encode()).hexdigest()
        lease = None
        r0.verify_prepared_unchanged(prepared)
        if (
            _source_hashes(repo) != source_hashes
            or _tokenizer_hashes(snapshot) != tokenizer_hashes
            or {
                "resident_so_sha256": engineering._file_sha256(build.so_path),
                "runner_bin_sha256": engineering._file_sha256(runner_build.path),
            }
            != frozen_artifacts
            or lock_module.LOCK_PATH.exists()
        ):
            _fail()
        receipt = _seal_receipt(
            {
                "schema": SCHEMA,
                "status": STATUS,
                "purpose": PURPOSE,
                "engineering_evidence": True,
                "physical_board_executed": True,
                "text_input_tokenization_included": True,
                "incremental_text_detokenization_included": True,
                "complete_board_text_e2e": result.complete_board_text_e2e,
                "release_blocked": result.release_blocked,
                "qualification_authorized": False,
                "artifact_seal_before_after_exact": True,
                "build_fingerprint": build.fingerprint,
                "prepared_unchanged_check_count": 3,
                "model_anchors": model_anchors,
                "git_tip": git_tip,
                "source_files": source_hashes,
                "tokenizer": {
                    "model_id": text_api.GPT2_TEXT_MODEL_ID,
                    "revision": text_api.GPT2_TEXT_MODEL_REVISION,
                    "asset_sha256": tokenizer_hashes,
                },
                "board_identity_sha256": board_identity_sha256,
                "resident_so_sha256": artifact["resident_so_sha256"],
                "resident_build_id": build.build_id,
                "runner_bin_sha256": artifact["runner_bin_sha256"],
                "ready_fd_baseline": opened.ready_fd_baseline,
                "session_stage_telemetry_sha256": hashlib.sha256(
                    _canonical(asdict(opened.telemetry))
                ).hexdigest(),
                "text_request": _text_projection(result.text_result),
                "timing": asdict(result.timing),
                "sample": asdict(result.sample),
                "cold_stage": asdict(result.cold_stage),
                "live_allocations_after_owner_close": (
                    result.live_allocations_after_owner_close
                ),
                "total_session_invokes": TOTAL_SESSION_INVOKES,
                "expected_rpcmem_allocations": TOTAL_RPCMEM_ALLOCS,
                "close": close,
                "board_lock_token_sha256": token_sha256,
                "board_lock_acquire_count": 1,
                "board_lock_released": True,
                "receipt_domain_sha256": "",
                "receipt_self_sha256": "",
            }
        )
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
    snapshot = os.environ.get(TOKENIZER_SNAPSHOT_ENV)
    if (
        type(output) is not str
        or not output
        or type(snapshot) is not str
        or not snapshot
    ):
        _fail()
    path = execute_text_once(output, snapshot)
    print(json.dumps({"status": STATUS, "receipt": str(path)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
