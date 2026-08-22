"""Fail-closed one-shot parent for the I137 64-step text campaign."""

from __future__ import annotations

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
from test import qualcomm_e2e_m11_i129_r1r_session_residency_driver as i129
from test import qualcomm_e2e_m11_i135_text_session_physical_board_once as i135_parent
from test import (
    qualcomm_e2e_m11_i136_heterogeneous_text_physical_board_once as i136_parent,
)
from test import qualcomm_e2e_m11_i137_capacity64_q8_oracle as oracle
from test import qualcomm_e2e_m11_i137_capacity64_text_contract as contract
from test import qualcomm_e2e_m11_i137_capacity64_text_driver as driver


SCHEMA: Final = "qualcomm-e2e-m11-i137-capacity64-text-board-once-v1"
STATUS: Final = "I137_CAPACITY64_TEXT_PHYSICAL_PASS_RELEASE_BLOCKED"
PURPOSE: Final = "M11-I137-CAPACITY64-TEXT-PHYSICAL-W1"
ARM_ENV: Final = "HELION_I137_CAPACITY64_TEXT_BOARD"
OUTPUT_ENV: Final = "HELION_I137_CAPACITY64_TEXT_OUTPUT"
TOKENIZER_SNAPSHOT_ENV: Final = i135_parent.TOKENIZER_SNAPSHOT_ENV
RECEIPT_BASENAME: Final = "i137_capacity64_text_board_receipt.json"
TOTAL_SESSION_INVOKES: Final = contract.EXPECTED_SESSION_INVOKES
TOTAL_RPCMEM_ALLOCS: Final = contract.EXPECTED_TOTAL_RPCMEM_ALLOCS
BOARD_EXECUTION_IMPLEMENTED: Final = True
SOURCE_FILES: Final = tuple(dict.fromkeys(i135_parent.SOURCE_FILES + (
    "helion/_compiler/qualcomm/device/i128_block_plan.py",
    "helion/_compiler/qualcomm/device/helion_i128_block_plan.h",
    "test/qualcomm_e2e_m11_i129_r1r_session_residency_driver.py",
    "test/qualcomm_e2e_m2_reference_runner.py",
    "helion/_compiler/qualcomm/device/resident_q8_ref.py",
    "helion/_compiler/qualcomm/device/resident_attention_ref.py",
    "helion/_compiler/qualcomm/device/resident_layernorm_ref.py",
    "helion/_compiler/qualcomm/device/resident_mlp_ref.py",
    "helion/_compiler/qualcomm/pack_format.py",
    "helion/_compiler/qualcomm/weight_pack.py",
    "helion/_compiler/qualcomm/f32_epilogue.py",
    "helion/_compiler/qualcomm/matmul_graph_transform.py",
    "test/qualcomm_e2e_m11_i137_capacity64_text_contract.py",
    "test/qualcomm_e2e_m11_i137_capacity64_q8_oracle.py",
    "test/qualcomm_e2e_m11_i137_capacity64_text_driver.py",
    "test/qualcomm_e2e_m11_i136_heterogeneous_text_physical_board_once.py",
    "test/qualcomm_e2e_m11_i137_capacity64_text_physical_board_once.py",
    "test/test_qualcomm_hexagon_e2e_m11_i137_capacity64_contract.py",
    "test/test_qualcomm_hexagon_e2e_m11_i137_capacity64_q8_oracle.py",
    "test/test_qualcomm_hexagon_e2e_m11_i137_capacity64_text_driver.py",
    "test/test_qualcomm_hexagon_e2e_m11_i137_capacity64_text_physical_board_once.py",
)))


class I137PhysicalParentError(RuntimeError):
    pass


def _fail(reason: str) -> NoReturn:
    raise I137PhysicalParentError(
        f"i137 capacity64 physical parent refused: {reason}"
    ) from None


@dataclass(frozen=True, slots=True)
class I137PhysicalParentSkeleton:
    schema: str
    prompt_token_count: int
    generated_token_count: int
    transformer_step_count: int
    expected_session_invokes: int
    expected_session_allocations: int
    source_sha256s: tuple[tuple[str, str], ...]
    tokenizer_revision: str
    physical_board_executed: bool
    review_required_before_arm: bool


def _source_hashes(repo: Path) -> dict[str, str]:
    values = {}
    for relative in SOURCE_FILES:
        path = repo / relative
        if not path.is_file() or path.is_symlink():
            _fail(f"source path is not a regular file: {relative}")
        values[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    return values


def build_parent_skeleton(
    repo: Path, tokenizer_snapshot: Path
) -> I137PhysicalParentSkeleton:
    if not repo.is_absolute() or not repo.is_dir() or repo.is_symlink():
        _fail("repository path")
    oracle.verify_i137_source_seal()
    tokenizer = text.load_pinned_local_gpt2_tokenizer(tokenizer_snapshot)
    case = contract.I137_CAPACITY64_TEXT_CASE
    value = I137PhysicalParentSkeleton(
        SCHEMA,
        len(case.prompt_token_ids),
        case.max_new_tokens,
        case.transformer_step_count,
        TOTAL_SESSION_INVOKES,
        TOTAL_RPCMEM_ALLOCS,
        tuple(_source_hashes(repo).items()),
        tokenizer.seal.revision,
        False,
        True,
    )
    if not validate_parent_skeleton(value):
        _fail("skeleton validation")
    return value


def validate_parent_skeleton(value: object) -> bool:
    try:
        return bool(
            type(value) is I137PhysicalParentSkeleton
            and value.schema == SCHEMA
            and value.prompt_token_count == 7
            and value.generated_token_count == 58
            and value.transformer_step_count == 64
            and value.expected_session_invokes == 954
            and value.expected_session_allocations == 959
            and len(value.source_sha256s) == len(SOURCE_FILES)
            and tuple(name for name, _digest in value.source_sha256s)
            == SOURCE_FILES
            and all(len(digest) == 64
                    for _name, digest in value.source_sha256s)
            and value.tokenizer_revision == oracle.TOKENIZER_REVISION
            and value.physical_board_executed is False
            and value.review_required_before_arm is True
            and BOARD_EXECUTION_IMPLEMENTED is True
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
    fd, temporary = tempfile.mkstemp(prefix=".i137_capacity64_", dir=directory)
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
    if (
        value.get("receipt_domain_sha256") != ""
        or value.get("receipt_self_sha256") != ""
    ):
        _fail("nonempty receipt seal")
    sealed = dict(value)
    sealed["receipt_domain_sha256"] = hashlib.sha256(
        b"helion.qualcomm.e2e.m11.i137.capacity64.text.receipt.domain.v1\0"
        + i135_parent.i133_parent._canonical(value)
    ).hexdigest()
    sealed["receipt_self_sha256"] = hashlib.sha256(
        b"helion.qualcomm.e2e.m11.i137.capacity64.text.receipt.self.v1\0"
        + i135_parent.i133_parent._canonical(sealed)
    ).hexdigest()
    return sealed


def _validate_text_projection(value: object) -> bool:
    return i136_parent._validate_text_projection(
        value, contract.I137_CAPACITY64_TEXT_CASE
    )


def _validate_timing_projection(value: object) -> bool:
    return i136_parent._validate_timing_projection(
        value, contract.I137_CAPACITY64_TEXT_CASE
    )


def _sample_projection(
    raw: driver.I137Capacity64RawRequest,
    *,
    topology_verified: bool,
) -> dict[str, object]:
    execution = raw.execution
    invocations = execution.invocations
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
        "persistent_identity_sha256": i129._persistent_identity_sha256(
            invocations
        ),
        "topology_verified": topology_verified,
    }


def _campaign_projections(
    campaign: driver.I137Capacity64Campaign,
) -> tuple[dict[str, object], dict[str, object], dict[str, object]]:
    raw = campaign.request
    topology = driver.validate_i137_topology(raw)
    return (
        i135_parent.i133_parent._text_projection(raw.result),
        asdict(raw.timing),
        _sample_projection(raw, topology_verified=topology),
    )


def _validate_payload(value: dict[str, object]) -> bool:
    try:
        case = contract.I137_CAPACITY64_TEXT_CASE
        request = value["text_request"]
        sample = value["sample"]
        timing = value["timing"]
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
            and _validate_text_projection(request)
            and _validate_timing_projection(timing)
            and type(sample) is dict
            and sample["request_ordinal"] == 0
            and sample["case_name"] == case.name
            and sample["first_resident_invoke"] == 1
            and sample["last_resident_invoke"] == 954
            and sample["total_invoke_count"] == 954
            and sample["topology_verified"] is True
            and sample["state_allocation_count"] == 1
            and sample["state_h2d_event_count"] == 12
            and sample["state_released"] is True
            and tuple(sample["final_committed_lengths"]) == (64,) * 12
            and sample["hot_h2d_event_count"] == 0
            and sample["token_d2h_event_count"] == 58
            and sample["token_d2h_byte_count"] == 232
            and sample["persistent_live_allocations_after_request"] == 4
            and sample["persistent_resources_live"] is True
            and len(sample["state_allocation_label"]) == 64
            and bool(sample["session_label"])
            and len(sample["persistent_identity_sha256"]) == 64
            and type(cold) is dict
            and type(cold["wall_ns"]) is int
            and cold["wall_ns"] > 0
            and cold["embedding_allocations"] == 2
            and cold["embedding_h2d_events"] == 38
            and cold["immutable_allocations"] == 1
            and cold["immutable_h2d_events"] == 24
            and cold["final_ln_allocations"] == 1
            and cold["final_ln_h2d_events"] == 1
            and cold["live_allocations"] == 4
            and value["text_session_closed"] is True
            and value["live_allocations_after_owner_close"] == 0
            and value["q8_oracle_replayed_prelock"] is True
            and i135_parent.i133_parent._canonical(
                value["q8_oracle_record"]
            )
            == i135_parent.i133_parent._canonical(
                asdict(oracle.I137_CAPACITY64_Q8_ORACLE)
            )
            and value["artifact_seal_three_checkpoints_exact"] is True
            and value["prepared_unchanged_check_count"] == 5
            and value["board_lock_acquire_count"] == 1
            and value["board_lock_released"] is True
            and value["total_session_invokes"] == 954
            and value["expected_rpcmem_allocations"] == 959
            and close["invoke_ok"] == 954
            and close["invoke_fail"] == 0
            and close["rpcmem_alloc"] == close["rpcmem_free"] == 959
            and close["verified_fd_leak_delta"] == 0
            and value["model_anchors"] == {
                "binding_sha256": i135_parent.r0.ASSET_BINDING_SHA256,
                "model_state_sha256": i135_parent.r0.MODEL_STATE_SHA256,
                "manifest_sha256": i135_parent.r0.MANIFEST_SHA256,
                "quantization_contract_id": i135_parent.r0.Q8_CONTRACT_ID,
            }
            and value["tokenizer"]["model_id"] == text.GPT2_TEXT_MODEL_ID
            and value["tokenizer"]["revision"]
            == text.GPT2_TEXT_MODEL_REVISION
            and value["tokenizer"]["asset_sha256"]
            == text.GPT2_TEXT_ASSET_SHA256
            and set(value["source_files"]) == set(SOURCE_FILES)
            and all(len(digest) == 64
                    for digest in value["source_files"].values())
            and type(fingerprint) is dict
            and fingerprint["resident_only"] is True
            and fingerprint["compiler_version"]
            == i135_parent.r0.HEXAGON_COMPILER_VERSION
            and fingerprint["dsp_arch"] == i135_parent.r0.HEXAGON_DSP_ARCH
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
                "helion/_compiler/qualcomm/device/"
                "helion_resident_i128_block_native.c"
            ]
            and len(value["resident_so_sha256"]) == 64
            and len(value["runner_bin_sha256"]) == 64
            and len(value["board_identity_sha256"]) == 64
            and len(value["board_lock_token_sha256"]) == 64
            and type(value["git_tip"]) is str
            and len(value["git_tip"]) == 40
            and type(value["resident_build_id"]) is str
            and bool(value["resident_build_id"])
            and type(value["ready_fd_baseline"]) is int
            and value["ready_fd_baseline"] >= 0
            and close["ready_fd_baseline"] == value["ready_fd_baseline"]
            and close["close_fd_count"] == value["ready_fd_baseline"]
        )
    except BaseException:
        return False


def validate_receipt(value: object) -> bool:
    try:
        if type(value) is not dict or not _validate_payload(value):
            return False
        domain = value.get("receipt_domain_sha256")
        self_digest = value.get("receipt_self_sha256")
        if not (
            type(domain) is str
            and len(domain) == 64
            and type(self_digest) is str
            and len(self_digest) == 64
        ):
            return False
        unsigned = dict(value)
        unsigned["receipt_domain_sha256"] = ""
        unsigned["receipt_self_sha256"] = ""
        expected_domain = hashlib.sha256(
            b"helion.qualcomm.e2e.m11.i137.capacity64.text.receipt.domain.v1\0"
            + i135_parent.i133_parent._canonical(unsigned)
        ).hexdigest()
        with_domain = dict(unsigned)
        with_domain["receipt_domain_sha256"] = expected_domain
        expected_self = hashlib.sha256(
            b"helion.qualcomm.e2e.m11.i137.capacity64.text.receipt.self.v1\0"
            + i135_parent.i133_parent._canonical(with_domain)
        ).hexdigest()
        return domain == expected_domain and self_digest == expected_self
    except BaseException:
        return False


def _close_exact(session: object, ready: dict[str, object]) -> dict[str, object]:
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
            _fail("close counters")
        binding = i135_parent.recovery.bind_ready_close_fd_baseline(
            ready,
            raw,
            expected_session_id=ready["session_id"],
            expected_request_id=request_id,
        )
        if (
            binding.rpcmem_alloc != TOTAL_RPCMEM_ALLOCS
            or binding.rpcmem_free != TOTAL_RPCMEM_ALLOCS
        ):
            _fail("close allocation counters")
        return {
            "invoke_ok": raw["invoke_ok"],
            "invoke_fail": raw["invoke_fail"],
            "rpcmem_alloc": binding.rpcmem_alloc,
            "rpcmem_free": binding.rpcmem_free,
            "ready_fd_baseline": binding.ready_fd_baseline,
            "close_fd_count": binding.close_fd_count,
            "verified_fd_leak_delta": binding.verified_fd_leak_delta,
        }
    except I137PhysicalParentError:
        raise
    except BaseException:
        _fail("close evidence")


def execute_physical_once(output_directory: str, snapshot_directory: str) -> Path:
    output = _preflight_output(output_directory)
    snapshot = Path(snapshot_directory)
    tokenizer_hashes = i135_parent.i133_parent._tokenizer_hashes(snapshot)
    tokenizer = text.load_pinned_local_gpt2_tokenizer(snapshot)
    repo = Path(__file__).resolve().parents[1]
    source_hashes = _source_hashes(repo)
    git_tip = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    prepared = i135_parent.r0.rebuild_m10_prelock()
    admitted = oracle.validate_i137_q8_oracle(prepared, tokenizer)
    if admitted != oracle.I137_CAPACITY64_Q8_ORACLE:
        _fail("Q8 oracle replay")
    asset = prepared.prefix_result.asset_receipt
    anchors = {
        "binding_sha256": asset.binding_sha256,
        "model_state_sha256": asset.model_state_sha256,
        "manifest_sha256": asset.manifest_sha256,
        "quantization_contract_id": asset.quantization_contract_id,
    }
    expected_anchors = {
        "binding_sha256": i135_parent.r0.ASSET_BINDING_SHA256,
        "model_state_sha256": i135_parent.r0.MODEL_STATE_SHA256,
        "manifest_sha256": i135_parent.r0.MANIFEST_SHA256,
        "quantization_contract_id": i135_parent.r0.Q8_CONTRACT_ID,
    }
    if anchors != expected_anchors:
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
    lock_module = i135_parent.r0._load_lock_module()
    if (
        cfg.device != lock_module.BOARD_DEVICE
        or cfg.adb != i135_parent.engineering.ADB_PATH
        or cfg.sdk_root != i135_parent.engineering.SDK_PATH
        or cfg.remote_dir != i135_parent.engineering.REMOTE_DIRECTORY
        or str(cross.sdk_root) != i135_parent.engineering.SDK_PATH
        or str(ndk.root) != i135_parent.engineering.NDK_PATH
        or cross.dsp_arch != i135_parent.r0.HEXAGON_DSP_ARCH
        or resident_abi.ABI_VERSION != 2
        or resident_abi.RESIDENT_ENTRY_ABI_VERSION != 3
        or hr.RUNNER_PROTOCOL_VERSION != 5
        or RESIDENT_TENSOR_ABI_VERSION != 2
        or int(os.environ.get(
            "HELION_HEXAGON_WEIGHT_CACHE_BYTES",
            hr.DEFAULT_WEIGHT_CACHE_BYTES,
        )) != i135_parent.engineering.WEIGHT_CACHE_BYTES
    ):
        _fail("physical toolchain preflight")
    runtime = {
        **i135_parent.r0.RUNTIME_VERSIONS,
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
    host = i135_parent.r0.HostEnvironment(cfg, cross, ndk, runtime)
    temp_root = Path(tempfile.mkdtemp(prefix="helion_i137_capacity64_"))
    temp_root.chmod(0o700)
    lease: dict[str, object] | None = None
    opened: object | None = None
    session_closed = False
    try:
        build, runner_build, artifact = i135_parent.r0._build_fresh_artifacts(
            hx, hr, host, temp_root
        )
        frozen = {
            "so": i135_parent.engineering._file_sha256(build.so_path),
            "runner": i135_parent.engineering._file_sha256(runner_build.path),
        }
        if frozen != {
            "so": artifact["resident_so_sha256"],
            "runner": artifact["runner_bin_sha256"],
        }:
            _fail("fresh build artifact authority")

        def verify_checkpoint() -> None:
            i135_parent.r0.verify_prepared_unchanged(prepared)
            if (
                _source_hashes(repo) != source_hashes
                or i135_parent.i133_parent._tokenizer_hashes(snapshot)
                != tokenizer_hashes
                or frozen != {
                    "so": i135_parent.engineering._file_sha256(build.so_path),
                    "runner": i135_parent.engineering._file_sha256(
                        runner_build.path
                    ),
                }
            ):
                _fail("three-checkpoint artifact seal")

        verify_checkpoint()
        if lock_module.LOCK_PATH.exists():
            _fail("preexisting board lock")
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
        board_identity = i135_parent.i126_actual._read_board_identity(cfg)
        opened = i135_parent.session_adapter.open_i124_public_stack(
            validate_lease=validate_lease,
            recorder=i135_parent.recovery.SessionStageRecorder(),
            hexagon_runner_module=hr,
            session_type=hr.ResidentSession,
            context_type=prepared.m11.MeasuredHexagonDeviceContext,
            delegate_type=HexagonDeviceRunner,
            measured_runner_type=driver.I137Capacity64TimedRunner,
            cfg=cfg,
            skel_so=build.so_path,
            runner_bin=runner_build.path,
            build_id=build.build_id,
            device_runner_workdir=temp_root / "device_runner",
            ownership={},
        )
        if type(opened.measured_runner) is not driver.I137Capacity64TimedRunner:
            _fail("measured runner type")
        campaign = driver.run_i137_capacity64_campaign(
            prepared.bound_model,
            opened.measured_runner,
            tokenizer,
        )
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
        text_request, timing, sample = _campaign_projections(campaign)
        receipt = _seal_receipt({
            "schema": SCHEMA,
            "status": STATUS,
            "purpose": PURPOSE,
            "physical_board_executed": True,
            "complete_board_text_e2e": campaign.topology_verified,
            "release_blocked": True,
            "qualification_authorized": False,
            "request_count": 1,
            "text_request": text_request,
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
        serialized = i135_parent.i133_parent._canonical(receipt)
        reloaded = json.loads(serialized)
        if not validate_receipt(reloaded):
            _fail("receipt JSON reload validation")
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
    path = execute_physical_once(output, snapshot)
    print(json.dumps({"status": STATUS, "receipt": str(path)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
