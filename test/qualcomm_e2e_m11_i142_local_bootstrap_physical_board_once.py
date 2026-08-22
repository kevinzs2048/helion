"""Fail-closed one-shot physical parent for the I142 local bootstrap."""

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
from test import qualcomm_e2e_m11_i141_public_text_physical_board_once as i141
from test import qualcomm_e2e_m11_i142_local_bootstrap_contract as contract
from test import qualcomm_e2e_m11_i142_local_bootstrap_driver as driver


SCHEMA: Final = "qualcomm-e2e-m11-i142-local-bootstrap-board-once-v1"
STATUS: Final = "I142_LOCAL_BOOTSTRAP_PHYSICAL_PASS_RELEASE_BLOCKED"
PURPOSE: Final = "M11-I142-LOCAL-BOOTSTRAP-PHYSICAL-W1"
ARM_ENV: Final = "HELION_I142_LOCAL_BOOTSTRAP_BOARD"
OUTPUT_ENV: Final = "HELION_I142_LOCAL_BOOTSTRAP_OUTPUT"
TOKENIZER_SNAPSHOT_ENV: Final = i141.TOKENIZER_SNAPSHOT_ENV
RECEIPT_BASENAME: Final = "i142_local_bootstrap_board_receipt.json"
BOARD_EXECUTION_IMPLEMENTED: Final = True
SOURCE_FILES: Final = tuple(dict.fromkeys(i141.SOURCE_FILES + (
    "helion/_compiler/qualcomm/resident_gpt2_bootstrap.py",
    (
        "helion/_compiler/qualcomm/phase_d_model_manifests/"
        "Q8_model_manifest.json"
    ),
    "test/qualcomm_e2e_m11_i142_local_bootstrap_contract.py",
    "test/qualcomm_e2e_m11_i142_local_bootstrap_driver.py",
    "test/qualcomm_e2e_m11_i142_local_bootstrap_physical_board_once.py",
    "test/test_qualcomm_hexagon_e2e_m11_i142_local_bootstrap_api.py",
    "test/test_qualcomm_hexagon_e2e_m11_i142_local_bootstrap_contract.py",
    "test/test_qualcomm_hexagon_e2e_m11_i142_local_bootstrap_driver.py",
    (
        "test/test_qualcomm_hexagon_e2e_m11_i142_local_bootstrap_"
        "physical_board_once.py"
    ),
)))


class I142PhysicalParentError(RuntimeError):
    pass


def _fail(reason: str) -> NoReturn:
    raise I142PhysicalParentError(
        f"i142 local bootstrap physical parent refused: {reason}"
    ) from None


@dataclass(frozen=True, slots=True)
class I142PhysicalParentSkeleton:
    schema: str
    bootstrap_module: str
    bootstrap_factory_symbol: str
    bootstrap_contract_id: str
    transformer_step_count: int
    generated_token_count: int
    expected_session_invokes: int
    expected_session_allocations: int
    source_sha256s: tuple[tuple[str, str], ...]
    physical_board_executed: bool
    review_required_before_arm: bool


def _canonical(value: object) -> bytes:
    return i141._canonical(value)


def _source_hashes(repo: Path) -> dict[str, str]:
    result = {}
    for relative in SOURCE_FILES:
        path = repo / relative
        if not path.is_file() or path.is_symlink():
            _fail(f"source path is not regular: {relative}")
        result[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def build_parent_skeleton(repo: Path) -> I142PhysicalParentSkeleton:
    if not repo.is_absolute() or not repo.is_dir() or repo.is_symlink():
        _fail("repository path")
    i141.i140.oracle.verify_i140_source_seal()
    value = I142PhysicalParentSkeleton(
        SCHEMA,
        contract.BOOTSTRAP_MODULE,
        contract.BOOTSTRAP_FACTORY_SYMBOL,
        contract.BOOTSTRAP_CONTRACT_ID,
        contract.CASE.transformer_step_count,
        contract.CASE.max_new_tokens,
        contract.EXPECTED_SESSION_INVOKES,
        contract.EXPECTED_TOTAL_RPCMEM_ALLOCS,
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
            and type(value) is I142PhysicalParentSkeleton
            and value.schema == SCHEMA
            and value.bootstrap_module == contract.BOOTSTRAP_MODULE
            and value.bootstrap_factory_symbol
            == contract.BOOTSTRAP_FACTORY_SYMBOL
            and value.bootstrap_contract_id == contract.BOOTSTRAP_CONTRACT_ID
            and value.transformer_step_count == 128
            and value.generated_token_count == 122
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
    fd, temporary = tempfile.mkstemp(prefix=".i142_bootstrap_", dir=directory)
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
        b"helion.qualcomm.e2e.m11.i142.bootstrap.receipt.domain.v1\0"
        + _canonical(value)
    ).hexdigest()
    sealed["receipt_self_sha256"] = hashlib.sha256(
        b"helion.qualcomm.e2e.m11.i142.bootstrap.receipt.self.v1\0"
        + _canonical(sealed)
    ).hexdigest()
    return sealed


def _campaign_projections(
    campaign: driver.I142LocalBootstrapCampaign,
) -> tuple[dict[str, object], dict[str, object], dict[str, object]]:
    return i141._campaign_projections(campaign)


def _validate_payload(value: dict[str, object]) -> bool:
    try:
        compatible = dict(value)
        compatible["schema"] = i141.SCHEMA
        compatible["status"] = i141.STATUS
        compatible["purpose"] = i141.PURPOSE
        compatible["source_files"] = {
            name: value["source_files"][name] for name in i141.SOURCE_FILES
        }
        return bool(
            i141._validate_payload(compatible)
            and value["schema"] == SCHEMA
            and value["status"] == STATUS
            and value["purpose"] == PURPOSE
            and value["bootstrap_module"] == contract.BOOTSTRAP_MODULE
            and value["bootstrap_factory_symbol"]
            == contract.BOOTSTRAP_FACTORY_SYMBOL
            and value["bootstrap_contract_id"]
            == contract.BOOTSTRAP_CONTRACT_ID
            and value["bootstrap_factory_used"] is True
            and value["bootstrap_local_files_only"] is True
            and value["bootstrap_use_safetensors"] is True
            and value["bootstrap_trust_remote_code"] is False
            and value["bootstrap_dtype"] == "torch.float32"
            and value["bootstrap_manifest_sha256"]
            == contract.MANIFEST_SHA256
            and value["bootstrap_model_state_sha256"]
            == contract.MODEL_STATE_SHA256
            and value["bootstrap_quantization_contract_id"]
            == contract.Q8_CONTRACT_ID
            and value["bootstrap_snapshot_revision"]
            == text.GPT2_TEXT_MODEL_REVISION
            and set(value["source_files"]) == set(SOURCE_FILES)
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
            b"helion.qualcomm.e2e.m11.i142.bootstrap.receipt.domain.v1\0"
            + _canonical(unsigned)
        ).hexdigest()
        with_domain = dict(unsigned)
        with_domain["receipt_domain_sha256"] = expected_domain
        expected_self = hashlib.sha256(
            b"helion.qualcomm.e2e.m11.i142.bootstrap.receipt.self.v1\0"
            + _canonical(with_domain)
        ).hexdigest()
        return domain == expected_domain and self_digest == expected_self
    except BaseException:
        return False


def execute_physical_once(output_directory: str, snapshot_directory: str) -> Path:
    output = _preflight_output(output_directory)
    snapshot = Path(snapshot_directory)
    host_base = i141.i140.base.i135_parent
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
    admitted = i141.i140.oracle.validate_i140_q8_oracle(prepared, tokenizer)
    if admitted != i141.i140.oracle.I140_CAPACITY128_Q8_ORACLE:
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
    temp_root = Path(tempfile.mkdtemp(prefix="helion_i142_bootstrap_"))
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
            measured_runner_type=i141.i140.driver.I140Capacity128TimedRunner,
            cfg=cfg,
            skel_so=build.so_path,
            runner_bin=runner_build.path,
            build_id=build.build_id,
            device_runner_workdir=temp_root / "device_runner",
            ownership={},
        )
        if (
            type(opened.measured_runner)
            is not i141.i140.driver.I140Capacity128TimedRunner
        ):
            _fail("measured runner type")
        campaign = driver.run_i142_local_bootstrap_campaign(
            snapshot,
            opened.measured_runner,
        )
        transport_open = i141._transport_open(opened.session)
        if (
            campaign.bootstrap_factory_used is not True
            or campaign.bootstrap_contract_id != contract.BOOTSTRAP_CONTRACT_ID
            or campaign.engine_closed is not True
            or campaign.engine_runner_ownership != "borrowed"
            or campaign.transport_runner_remained_borrowed is not True
            or campaign.distinct_request_state_count != 1
            or campaign.physical_execution_required is not True
            or not transport_open
        ):
            _fail("bootstrap lifecycle")
        validate_lease()
        close = i141._close_exact(opened.session, opened.ready)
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
            "text_session_closed": campaign.engine_closed,
            "live_allocations_after_owner_close": (
                campaign.live_allocations_after_engine_close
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
            "public_entry_module": i141.contract.PUBLIC_ENTRY_MODULE,
            "public_entry_symbol": i141.contract.PUBLIC_ENTRY_SYMBOL,
            "public_factory_symbol": i141.contract.PUBLIC_FACTORY_SYMBOL,
            "public_contract_id": i141.contract.PUBLIC_CONTRACT_ID,
            "public_facade_used": True,
            "engine_runner_ownership": campaign.engine_runner_ownership,
            "engine_closed_before_transport_close": campaign.engine_closed,
            "transport_runner_open_after_engine_close": transport_open,
            "transport_runner_closed_by_parent": close[
                "runner_process_absent_after_close"
            ],
            "bootstrap_module": contract.BOOTSTRAP_MODULE,
            "bootstrap_factory_symbol": contract.BOOTSTRAP_FACTORY_SYMBOL,
            "bootstrap_contract_id": contract.BOOTSTRAP_CONTRACT_ID,
            "bootstrap_factory_used": campaign.bootstrap_factory_used,
            "bootstrap_local_files_only": True,
            "bootstrap_use_safetensors": True,
            "bootstrap_trust_remote_code": False,
            "bootstrap_dtype": "torch.float32",
            "bootstrap_manifest_sha256": contract.MANIFEST_SHA256,
            "bootstrap_model_state_sha256": contract.MODEL_STATE_SHA256,
            "bootstrap_quantization_contract_id": contract.Q8_CONTRACT_ID,
            "bootstrap_snapshot_revision": text.GPT2_TEXT_MODEL_REVISION,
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
            "expected_rpcmem_allocations": 1_919,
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
