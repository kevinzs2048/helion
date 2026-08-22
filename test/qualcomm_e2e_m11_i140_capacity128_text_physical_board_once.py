"""Fail-closed one-shot physical parent for I140 capacity-128 text."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import tempfile
from typing import Final, NoReturn

from helion._compiler.qualcomm import resident_gpt2_text as text
from helion._compiler.qualcomm.device import i128_block_plan as plan
from test import qualcomm_e2e_m11_i137_capacity64_text_physical_board_once as base
from test import qualcomm_e2e_m11_i139_rejection_recovery_physical_board_once as i139
from test import qualcomm_e2e_m11_i140_capacity128_q8_oracle as oracle
from test import qualcomm_e2e_m11_i140_capacity128_text_contract as contract
from test import qualcomm_e2e_m11_i140_capacity128_text_driver as driver


SCHEMA: Final = "qualcomm-e2e-m11-i140-capacity128-text-board-once-v1"
STATUS: Final = "I140_CAPACITY128_TEXT_PHYSICAL_PASS_RELEASE_BLOCKED"
PURPOSE: Final = "M11-I140-CAPACITY128-TEXT-PHYSICAL-W1"
ARM_ENV: Final = "HELION_I140_CAPACITY128_TEXT_BOARD"
OUTPUT_ENV: Final = "HELION_I140_CAPACITY128_TEXT_OUTPUT"
TOKENIZER_SNAPSHOT_ENV: Final = base.TOKENIZER_SNAPSHOT_ENV
RECEIPT_BASENAME: Final = "i140_capacity128_text_board_receipt.json"
TOTAL_SESSION_INVOKES: Final = contract.EXPECTED_SESSION_INVOKES
TOTAL_RPCMEM_ALLOCS: Final = contract.EXPECTED_TOTAL_RPCMEM_ALLOCS
BOARD_EXECUTION_IMPLEMENTED: Final = True
SOURCE_FILES: Final = tuple(dict.fromkeys(i139.SOURCE_FILES + (
    "helion/_compiler/qualcomm/device/i128_block_plan.py",
    "helion/_compiler/qualcomm/device/helion_i128_block_plan.h",
    "helion/_compiler/qualcomm/device/helion_resident_i128_block_native.c",
    "helion/_compiler/qualcomm/device/skel_wrapper.c",
    "helion/_compiler/qualcomm/device/hexagon_device_tensor.py",
    "helion/_compiler/qualcomm/resident_gpt2_generation.py",
    "helion/_compiler/qualcomm/resident_gpt2_text.py",
    "test/qualcomm_e2e_m11_i140_capacity128_text_contract.py",
    "test/qualcomm_e2e_m11_i140_capacity128_q8_oracle.py",
    "test/qualcomm_e2e_m11_i140_capacity128_text_driver.py",
    "test/qualcomm_e2e_m11_i140_capacity128_text_physical_board_once.py",
    "test/test_qualcomm_hexagon_e2e_m11_i140_capacity128_contract.py",
    "test/test_qualcomm_hexagon_e2e_m11_i140_capacity128_q8_oracle.py",
    "test/test_qualcomm_hexagon_e2e_m11_i140_capacity128_text_driver.py",
    "test/test_qualcomm_hexagon_e2e_m11_i140_capacity128_text_physical_board_once.py",
)))


class I140PhysicalParentError(RuntimeError):
    pass


def _fail(reason: str) -> NoReturn:
    raise I140PhysicalParentError(
        f"i140 capacity128 physical parent refused: {reason}"
    ) from None


@dataclass(frozen=True, slots=True)
class I140PhysicalParentSkeleton:
    schema: str
    prompt_token_count: int
    generated_token_count: int
    transformer_step_count: int
    expected_session_invokes: int
    expected_session_allocations: int
    source_sha256s: tuple[tuple[str, str], ...]
    physical_board_executed: bool
    review_required_before_arm: bool


def _canonical(value: object) -> bytes:
    return i139._canonical(value)


def _source_hashes(repo: Path) -> dict[str, str]:
    result = {}
    for relative in SOURCE_FILES:
        path = repo / relative
        if not path.is_file() or path.is_symlink():
            _fail(f"source path is not regular: {relative}")
        result[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def build_parent_skeleton(repo: Path) -> I140PhysicalParentSkeleton:
    if not repo.is_absolute() or not repo.is_dir() or repo.is_symlink():
        _fail("repository path")
    oracle.verify_i140_source_seal()
    case = contract.I140_CAPACITY128_TEXT_CASE
    value = I140PhysicalParentSkeleton(
        SCHEMA,
        len(case.prompt_token_ids),
        case.max_new_tokens,
        case.transformer_step_count,
        TOTAL_SESSION_INVOKES,
        TOTAL_RPCMEM_ALLOCS,
        tuple(_source_hashes(repo).items()),
        False,
        True,
    )
    if not validate_parent_skeleton(value):
        _fail("skeleton validation")
    return value


def validate_parent_skeleton(value: object) -> bool:
    try:
        return bool(
            BOARD_EXECUTION_IMPLEMENTED is True
            and type(value) is I140PhysicalParentSkeleton
            and value.schema == SCHEMA
            and value.prompt_token_count == 7
            and value.generated_token_count == 122
            and value.transformer_step_count == 128
            and value.expected_session_invokes == 1_914
            and value.expected_session_allocations == 1_919
            and tuple(name for name, _digest in value.source_sha256s)
            == SOURCE_FILES
            and all(len(digest) == 64 for _name, digest in value.source_sha256s)
            and value.physical_board_executed is False
            and value.review_required_before_arm is True
        )
    except BaseException:
        return False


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
        _fail("output directory")
    return path


def _publish(directory: Path, payload: bytes) -> None:
    fd, temporary = tempfile.mkstemp(prefix=".i140_capacity128_", dir=directory)
    try:
        os.fchmod(fd, 0o600)
        view = memoryview(payload)
        while view:
            written = os.write(fd, view)
            if written <= 0:
                _fail("receipt write")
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
    if value.get("receipt_domain_sha256") or value.get("receipt_self_sha256"):
        _fail("nonempty receipt seal")
    sealed = dict(value)
    sealed["receipt_domain_sha256"] = hashlib.sha256(
        b"helion.qualcomm.e2e.m11.i140.capacity128.receipt.domain.v1\0"
        + _canonical(value)
    ).hexdigest()
    sealed["receipt_self_sha256"] = hashlib.sha256(
        b"helion.qualcomm.e2e.m11.i140.capacity128.receipt.self.v1\0"
        + _canonical(sealed)
    ).hexdigest()
    return sealed


def _sample_projection(
    raw: driver.I140Capacity128RawRequest,
    *,
    topology_verified: bool,
) -> dict[str, object]:
    execution = raw.execution
    invocations = execution.invocations
    inventory = Counter(item.kernel_id for item in invocations)
    return {
        "request_ordinal": 0,
        "case_name": raw.case.name,
        "first_resident_invoke": invocations[0].resident_invokes,
        "last_resident_invoke": invocations[-1].resident_invokes,
        "total_invoke_count": len(invocations),
        "state_allocation_count": execution.state_allocation_count,
        "state_h2d_event_count": execution.state_h2d_event_count,
        "state_released": execution.state_released,
        "final_committed_lengths": list(execution.final_committed_lengths),
        "hot_h2d_event_count": execution.hot_h2d_event_count,
        "token_d2h_event_count": execution.token.token_d2h_event_count,
        "token_d2h_byte_count": execution.token.token_d2h_byte_count,
        "persistent_live_allocations_after_request": (
            execution.persistent_live_allocations_after_request
        ),
        "persistent_resources_live": execution.persistent_resources_live,
        "state_allocation_label": execution.state_allocation_label,
        "session_label": execution.session_label,
        "persistent_identity_sha256": (
            base.i129._persistent_identity_sha256(invocations)
        ),
        "topology_verified": topology_verified,
        "kernel_inventory": {
            "f_i123_embedding_lookup_add_f32": inventory[
                "f_i123_embedding_lookup_add_f32"
            ],
            plan.I128_KERNEL_ID: inventory[plan.I128_KERNEL_ID],
            "f_a6_layernorm_f32": inventory["f_a6_layernorm_f32"],
            "f_i126_tied_wte_token_argmax_i32": inventory[
                "f_i126_tied_wte_token_argmax_i32"
            ],
        },
    }


def _campaign_projections(
    campaign: driver.I140Capacity128Campaign,
) -> tuple[dict[str, object], dict[str, object], dict[str, object]]:
    raw = campaign.request
    return (
        base.i135_parent.i133_parent._text_projection(raw.result),
        asdict(raw.timing),
        _sample_projection(
            raw,
            topology_verified=driver.validate_i140_topology(raw),
        ),
    )


def _validate_payload(value: dict[str, object]) -> bool:
    try:
        case = contract.I140_CAPACITY128_TEXT_CASE
        request = value["text_request"]
        timing = value["timing"]
        sample = value["sample"]
        close = value["close"]
        cold = value["cold_stage"]
        fingerprint = value["build_fingerprint"]
        return bool(
            value["schema"] == SCHEMA
            and value["status"] == STATUS
            and value["purpose"] == PURPOSE
            and value["physical_board_executed"] is True
            and value["complete_board_text_e2e"] is True
            and value["release_blocked"] is True
            and value["qualification_authorized"] is False
            and value["request_count"] == 1
            and base.i136_parent._validate_text_projection(request, case)
            and base.i136_parent._validate_timing_projection(timing, case)
            and type(sample) is dict
            and sample["request_ordinal"] == 0
            and sample["case_name"] == "canonical_capacity128"
            and sample["first_resident_invoke"] == 1
            and sample["last_resident_invoke"] == 1_914
            and sample["total_invoke_count"] == 1_914
            and sample["topology_verified"] is True
            and sample["kernel_inventory"] == {
                "f_i123_embedding_lookup_add_f32": 128,
                plan.I128_KERNEL_ID: 1_536,
                "f_a6_layernorm_f32": 128,
                "f_i126_tied_wte_token_argmax_i32": 122,
            }
            and sample["state_allocation_count"] == 1
            and sample["state_h2d_event_count"] == 12
            and sample["state_released"] is True
            and tuple(sample["final_committed_lengths"]) == (128,) * 12
            and sample["hot_h2d_event_count"] == 0
            and sample["token_d2h_event_count"] == 122
            and sample["token_d2h_byte_count"] == 488
            and sample["persistent_live_allocations_after_request"] == 4
            and sample["persistent_resources_live"] is True
            and type(sample["state_allocation_label"]) is str
            and len(sample["state_allocation_label"]) == 64
            and type(sample["session_label"]) is str
            and bool(sample["session_label"])
            and type(sample["persistent_identity_sha256"]) is str
            and len(sample["persistent_identity_sha256"]) == 64
            and type(cold) is dict
            and cold == {
                "wall_ns": cold["wall_ns"],
                "embedding_allocations": 2,
                "embedding_h2d_events": 38,
                "immutable_allocations": 1,
                "immutable_h2d_events": 24,
                "final_ln_allocations": 1,
                "final_ln_h2d_events": 1,
                "live_allocations": 4,
            }
            and type(cold["wall_ns"]) is int
            and cold["wall_ns"] > 0
            and value["text_session_closed"] is True
            and value["live_allocations_after_owner_close"] == 0
            and value["q8_oracle_replayed_prelock"] is True
            and _canonical(value["q8_oracle_record"])
            == _canonical(asdict(oracle.I140_CAPACITY128_Q8_ORACLE))
            and value["artifact_seal_three_checkpoints_exact"] is True
            and value["prepared_unchanged_check_count"] == 5
            and value["board_lock_acquire_count"] == 1
            and value["board_lock_released"] is True
            and value["runner_process_absent_after_close"] is True
            and value["total_session_invokes"] == 1_914
            and value["expected_rpcmem_allocations"] == 1_919
            and close["invoke_ok"] == 1_914
            and close["invoke_fail"] == 0
            and close["rpcmem_alloc"] == close["rpcmem_free"] == 1_919
            and close["ready_fd_baseline"] == 7
            and close["close_fd_count"] == 7
            and close["verified_fd_leak_delta"] == 0
            and close["runner_process_absent_after_close"] is True
            and value["model_anchors"] == {
                "binding_sha256": base.i135_parent.r0.ASSET_BINDING_SHA256,
                "model_state_sha256": base.i135_parent.r0.MODEL_STATE_SHA256,
                "manifest_sha256": base.i135_parent.r0.MANIFEST_SHA256,
                "quantization_contract_id": base.i135_parent.r0.Q8_CONTRACT_ID,
            }
            and value["tokenizer"]["model_id"] == text.GPT2_TEXT_MODEL_ID
            and value["tokenizer"]["revision"]
            == text.GPT2_TEXT_MODEL_REVISION
            and value["tokenizer"]["asset_sha256"]
            == text.GPT2_TEXT_ASSET_SHA256
            and set(value["source_files"]) == set(SOURCE_FILES)
            and all(
                type(digest) is str and len(digest) == 64
                for digest in value["source_files"].values()
            )
            and type(value["git_tip"]) is str
            and len(value["git_tip"]) == 40
            and type(value["resident_build_id"]) is str
            and bool(value["resident_build_id"])
            and type(fingerprint) is dict
            and fingerprint["resident_only"] is True
            and fingerprint["compiler_version"]
            == base.i135_parent.r0.HEXAGON_COMPILER_VERSION
            and fingerprint["dsp_arch"]
            == base.i135_parent.r0.HEXAGON_DSP_ARCH
            and fingerprint["abi_version"] == 2
            and fingerprint["codegen_flags"]
            == ["-mhvx", "-mhvx-length=128B", "-O2", "-ffp-contract=off"]
            and fingerprint["so_sha256"] == value["resident_so_sha256"]
            and fingerprint["i128_block_plan_header_sha256"]
            == value["source_files"][
                "helion/_compiler/qualcomm/device/helion_i128_block_plan.h"
            ]
            and fingerprint["resident_i128_block_native_sha256"]
            == value["source_files"][
                "helion/_compiler/qualcomm/device/"
                "helion_resident_i128_block_native.c"
            ]
            and len(value["resident_so_sha256"]) == 64
            and len(value["runner_bin_sha256"]) == 64
            and len(value["board_identity_sha256"]) == 64
            and len(value["board_lock_token_sha256"]) == 64
            and value["ready_fd_baseline"] == 7
        )
    except BaseException:
        return False


def validate_receipt(value: object) -> bool:
    try:
        if type(value) is not dict or not _validate_payload(value):
            return False
        unsigned = dict(value)
        domain = unsigned["receipt_domain_sha256"]
        self_digest = unsigned["receipt_self_sha256"]
        unsigned["receipt_domain_sha256"] = ""
        unsigned["receipt_self_sha256"] = ""
        expected_domain = hashlib.sha256(
            b"helion.qualcomm.e2e.m11.i140.capacity128.receipt.domain.v1\0"
            + _canonical(unsigned)
        ).hexdigest()
        with_domain = dict(unsigned)
        with_domain["receipt_domain_sha256"] = expected_domain
        expected_self = hashlib.sha256(
            b"helion.qualcomm.e2e.m11.i140.capacity128.receipt.self.v1\0"
            + _canonical(with_domain)
        ).hexdigest()
        return domain == expected_domain and self_digest == expected_self
    except BaseException:
        return False


def _close_exact(session: object, ready: dict[str, object]) -> dict[str, object]:
    try:
        before = session._request_id
        raw = session.close()
        request_id = session._request_id
        proc = session._proc
        runner_absent = bool(
            session.state.value == "closed"
            and proc is not None
            and proc.poll() is not None
            and session.ready.get("pid") == 0
        )
        if (
            type(before) is not int
            or type(raw) is not dict
            or request_id != before + 1
            or raw.get("domain_open") != 1
            or raw.get("domain_close") != 1
            or raw.get("invoke_ok") != 1_914
            or raw.get("invoke_fail") != 0
            or not runner_absent
        ):
            _fail("close counters/runner")
        binding = base.i135_parent.recovery.bind_ready_close_fd_baseline(
            ready,
            raw,
            expected_session_id=ready["session_id"],
            expected_request_id=request_id,
        )
        if binding.rpcmem_alloc != 1_919 or binding.rpcmem_free != 1_919:
            _fail("close allocation counters")
        return {
            "invoke_ok": raw["invoke_ok"],
            "invoke_fail": raw["invoke_fail"],
            "rpcmem_alloc": binding.rpcmem_alloc,
            "rpcmem_free": binding.rpcmem_free,
            "ready_fd_baseline": binding.ready_fd_baseline,
            "close_fd_count": binding.close_fd_count,
            "verified_fd_leak_delta": binding.verified_fd_leak_delta,
            "runner_process_absent_after_close": runner_absent,
        }
    except I140PhysicalParentError:
        raise
    except BaseException:
        _fail("close evidence")


def execute_physical_once(output_directory: str, snapshot_directory: str) -> Path:
    output = _preflight_output(output_directory)
    snapshot = Path(snapshot_directory)
    host_base = base.i135_parent
    tokenizer_hashes = host_base.i133_parent._tokenizer_hashes(snapshot)
    tokenizer = text.load_pinned_local_gpt2_tokenizer(snapshot)
    repo = Path(__file__).resolve().parents[1]
    source_hashes = _source_hashes(repo)
    git_tip = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    prepared = host_base.r0.rebuild_m10_prelock()
    admitted = oracle.validate_i140_q8_oracle(prepared, tokenizer)
    if admitted != oracle.I140_CAPACITY128_Q8_ORACLE:
        _fail("Q8 oracle replay")
    asset = prepared.prefix_result.asset_receipt
    anchors = {
        "binding_sha256": asset.binding_sha256,
        "model_state_sha256": asset.model_state_sha256,
        "manifest_sha256": asset.manifest_sha256,
        "quantization_contract_id": asset.quantization_contract_id,
    }
    if anchors != {
        "binding_sha256": host_base.r0.ASSET_BINDING_SHA256,
        "model_state_sha256": host_base.r0.MODEL_STATE_SHA256,
        "manifest_sha256": host_base.r0.MANIFEST_SHA256,
        "quantization_contract_id": host_base.r0.Q8_CONTRACT_ID,
    }:
        _fail("model anchors")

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
    lock_module = host_base.r0._load_lock_module()
    if (
        cfg.device != lock_module.BOARD_DEVICE
        or cfg.adb != host_base.engineering.ADB_PATH
        or cfg.sdk_root != host_base.engineering.SDK_PATH
        or cfg.remote_dir != host_base.engineering.REMOTE_DIRECTORY
        or str(cross.sdk_root) != host_base.engineering.SDK_PATH
        or str(ndk.root) != host_base.engineering.NDK_PATH
        or cross.dsp_arch != host_base.r0.HEXAGON_DSP_ARCH
        or resident_abi.ABI_VERSION != 2
        or resident_abi.RESIDENT_ENTRY_ABI_VERSION != 3
        or hr.RUNNER_PROTOCOL_VERSION != 5
        or RESIDENT_TENSOR_ABI_VERSION != 2
        or int(os.environ.get(
            "HELION_HEXAGON_WEIGHT_CACHE_BYTES",
            hr.DEFAULT_WEIGHT_CACHE_BYTES,
        )) != host_base.engineering.WEIGHT_CACHE_BYTES
    ):
        _fail("physical toolchain preflight")
    runtime = {
        **host_base.r0.RUNTIME_VERSIONS,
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
    host = host_base.r0.HostEnvironment(cfg, cross, ndk, runtime)
    temp_root = Path(tempfile.mkdtemp(prefix="helion_i140_capacity128_"))
    temp_root.chmod(0o700)
    lease = None
    opened = None
    session_closed = False
    try:
        build, runner_build, artifact = host_base.r0._build_fresh_artifacts(
            hx,
            hr,
            host,
            temp_root,
        )
        frozen = {
            "so": host_base.engineering._file_sha256(build.so_path),
            "runner": host_base.engineering._file_sha256(runner_build.path),
        }
        if frozen != {
            "so": artifact["resident_so_sha256"],
            "runner": artifact["runner_bin_sha256"],
        }:
            _fail("fresh artifacts")

        def verify_checkpoint() -> None:
            host_base.r0.verify_prepared_unchanged(prepared)
            if (
                _source_hashes(repo) != source_hashes
                or host_base.i133_parent._tokenizer_hashes(snapshot)
                != tokenizer_hashes
                or frozen != {
                    "so": host_base.engineering._file_sha256(build.so_path),
                    "runner": host_base.engineering._file_sha256(
                        runner_build.path
                    ),
                }
            ):
                _fail("artifact checkpoint")

        verify_checkpoint()
        if lock_module.LOCK_PATH.exists():
            _fail("preexisting lock")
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
                _fail("board lease")
            return lease

        validate_lease()
        board_identity = host_base.i126_actual._read_board_identity(cfg)
        opened = host_base.session_adapter.open_i124_public_stack(
            validate_lease=validate_lease,
            recorder=host_base.recovery.SessionStageRecorder(),
            hexagon_runner_module=hr,
            session_type=hr.ResidentSession,
            context_type=prepared.m11.MeasuredHexagonDeviceContext,
            delegate_type=HexagonDeviceRunner,
            measured_runner_type=driver.I140Capacity128TimedRunner,
            cfg=cfg,
            skel_so=build.so_path,
            runner_bin=runner_build.path,
            build_id=build.build_id,
            device_runner_workdir=temp_root / "device_runner",
            ownership={},
        )
        if type(opened.measured_runner) is not driver.I140Capacity128TimedRunner:
            _fail("measured runner type")
        campaign = driver.run_i140_capacity128_campaign(
            prepared.bound_model,
            opened.measured_runner,
            tokenizer,
        )
        if (
            campaign.distinct_request_state_count != 1
            or campaign.physical_execution_required is not True
        ):
            _fail("campaign evidence strength")
        validate_lease()
        close = _close_exact(opened.session, opened.ready)
        session_closed = True
        verify_checkpoint()
        token_sha = hashlib.sha256(lease["token"].encode()).hexdigest()
        lock_module.release(holder="A", token=lease["token"])
        lease = None
        verify_checkpoint()
        if lock_module.LOCK_PATH.exists():
            _fail("board lock release")
        request, timing, sample = _campaign_projections(campaign)
        receipt = _seal_receipt({
            "schema": SCHEMA,
            "status": STATUS,
            "purpose": PURPOSE,
            "physical_board_executed": True,
            "complete_board_text_e2e": campaign.topology_verified,
            "release_blocked": True,
            "qualification_authorized": False,
            "request_count": 1,
            "text_request": request,
            "timing": timing,
            "sample": sample,
            "cold_stage": asdict(campaign.cold_stage),
            "text_session_closed": campaign.text_session_closed,
            "live_allocations_after_owner_close": (
                campaign.live_allocations_after_close
            ),
            "q8_oracle_replayed_prelock": True,
            "q8_oracle_record": asdict(admitted),
            "artifact_seal_three_checkpoints_exact": True,
            "prepared_unchanged_check_count": 5,
            "board_lock_acquire_count": 1,
            "board_lock_released": True,
            "runner_process_absent_after_close": close[
                "runner_process_absent_after_close"
            ],
            "model_anchors": anchors,
            "git_tip": git_tip,
            "source_files": source_hashes,
            "tokenizer": {
                "model_id": text.GPT2_TEXT_MODEL_ID,
                "revision": text.GPT2_TEXT_MODEL_REVISION,
                "asset_sha256": tokenizer_hashes,
            },
            "board_identity_sha256": board_identity,
            "resident_build_id": build.build_id,
            "resident_so_sha256": frozen["so"],
            "runner_bin_sha256": frozen["runner"],
            "build_fingerprint": build.fingerprint,
            "ready_fd_baseline": opened.ready_fd_baseline,
            "total_session_invokes": campaign.observed_total_invokes,
            "expected_rpcmem_allocations": TOTAL_RPCMEM_ALLOCS,
            "close": close,
            "board_lock_token_sha256": token_sha,
            "receipt_domain_sha256": "",
            "receipt_self_sha256": "",
        })
        if not validate_receipt(receipt):
            _fail("receipt validation")
        serialized = _canonical(receipt)
        if not validate_receipt(json.loads(serialized)):
            _fail("receipt reload")
        _publish(output, serialized)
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
        _fail("arm environment")
    output = os.environ.get(OUTPUT_ENV)
    snapshot = os.environ.get(TOKENIZER_SNAPSHOT_ENV)
    if not (
        type(output) is str
        and output
        and type(snapshot) is str
        and snapshot
    ):
        _fail("required environment")
    print(execute_physical_once(output, snapshot))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
