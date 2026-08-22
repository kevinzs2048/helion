"""Fail-closed one-shot parent for the I138 dual-request campaign."""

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
from test import (
    qualcomm_e2e_m11_i136_heterogeneous_text_physical_board_once as i136_parent,
)
from test import (
    qualcomm_e2e_m11_i137_capacity64_text_physical_board_once as i137_parent,
)
from test import qualcomm_e2e_m11_i138_dual_request_contract as contract
from test import qualcomm_e2e_m11_i138_dual_request_q8_oracle as oracle
from test import qualcomm_e2e_m11_i138_dual_request_session_driver as driver


SCHEMA: Final = "qualcomm-e2e-m11-i138-dual-request-board-once-v1"
STATUS: Final = "I138_DUAL_REQUEST_PHYSICAL_PASS_RELEASE_BLOCKED"
PURPOSE: Final = "M11-I138-DUAL-REQUEST-PHYSICAL-W1"
ARM_ENV: Final = "HELION_I138_DUAL_REQUEST_BOARD"
OUTPUT_ENV: Final = "HELION_I138_DUAL_REQUEST_OUTPUT"
TOKENIZER_SNAPSHOT_ENV: Final = i137_parent.TOKENIZER_SNAPSHOT_ENV
RECEIPT_BASENAME: Final = "i138_dual_request_board_receipt.json"
TOTAL_SESSION_INVOKES: Final = contract.EXPECTED_SESSION_INVOKES
TOTAL_RPCMEM_ALLOCS: Final = contract.EXPECTED_TOTAL_RPCMEM_ALLOCATIONS
BOARD_EXECUTION_IMPLEMENTED: Final = True
SOURCE_FILES: Final = tuple(dict.fromkeys(i137_parent.SOURCE_FILES + (
    "test/qualcomm_e2e_m11_i138_dual_request_contract.py",
    "test/qualcomm_e2e_m11_i138_dual_request_q8_oracle.py",
    "test/qualcomm_e2e_m11_i138_dual_request_session_driver.py",
    "test/qualcomm_e2e_m11_i138_dual_request_physical_board_once.py",
    "test/test_qualcomm_hexagon_e2e_m11_i138_dual_request_contract.py",
    "test/test_qualcomm_hexagon_e2e_m11_i138_dual_request_q8_oracle.py",
    "test/test_qualcomm_hexagon_e2e_m11_i138_dual_request_session_driver.py",
    "test/test_qualcomm_hexagon_e2e_m11_i138_dual_request_physical_board_once.py",
)))


class I138PhysicalParentError(RuntimeError):
    pass


def _fail(reason: str) -> NoReturn:
    raise I138PhysicalParentError(
        f"i138 dual-request physical parent refused: {reason}"
    ) from None


@dataclass(frozen=True, slots=True)
class I138PhysicalParentSkeleton:
    schema: str
    request_names: tuple[str, str]
    transformer_steps: tuple[int, int]
    generated_token_counts: tuple[int, int]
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
    repo: Path,
    tokenizer_snapshot: Path,
) -> I138PhysicalParentSkeleton:
    if not repo.is_absolute() or not repo.is_dir() or repo.is_symlink():
        _fail("repository path")
    oracle.verify_i138_source_seal()
    tokenizer = text.load_pinned_local_gpt2_tokenizer(tokenizer_snapshot)
    value = I138PhysicalParentSkeleton(
        SCHEMA,
        (contract.REQUEST_1_CASE.name, contract.REQUEST_2_CASE.name),
        (64, 4),
        (58, 4),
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
            type(value) is I138PhysicalParentSkeleton
            and value.schema == SCHEMA
            and value.request_names == ("canonical_capacity64", "ascii_short")
            and value.transformer_steps == (64, 4)
            and value.generated_token_counts == (58, 4)
            and value.expected_session_invokes == 1014
            and value.expected_session_allocations == 1020
            and tuple(name for name, _digest in value.source_sha256s)
            == SOURCE_FILES
            and all(
                len(digest) == 64 for _name, digest in value.source_sha256s
            )
            and value.tokenizer_revision == oracle.i137.TOKENIZER_REVISION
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
    fd, temporary = tempfile.mkstemp(prefix=".i138_dual_", dir=directory)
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
    canonical = i137_parent.i135_parent.i133_parent._canonical
    sealed = dict(value)
    sealed["receipt_domain_sha256"] = hashlib.sha256(
        b"helion.qualcomm.e2e.m11.i138.dual.receipt.domain.v1\0"
        + canonical(value)
    ).hexdigest()
    sealed["receipt_self_sha256"] = hashlib.sha256(
        b"helion.qualcomm.e2e.m11.i138.dual.receipt.self.v1\0"
        + canonical(sealed)
    ).hexdigest()
    return sealed


def _sample_projection(
    ordinal: int,
    raw: object,
    *,
    topology_verified: bool,
) -> dict[str, object]:
    return i136_parent._sample_projection(
        ordinal,
        raw,
        topology_verified=topology_verified,
    )


def _campaign_projections(campaign: driver.I138DualRequestCampaign):
    raw_1, raw_2 = campaign.requests
    canonical = i137_parent.i135_parent.i133_parent
    return (
        (
            canonical._text_projection(raw_1.result),
            canonical._text_projection(raw_2.result),
        ),
        (asdict(raw_1.timing), asdict(raw_2.timing)),
        (
            _sample_projection(
                0,
                raw_1,
                topology_verified=i137_parent.driver.validate_i137_topology(
                    raw_1
                ),
            ),
            _sample_projection(
                1,
                raw_2,
                topology_verified=i136_parent.driver.validate_variable_topology(
                    raw_2,
                    expected_first_invoke=955,
                ),
            ),
        ),
    )


def _sample_exact(value: object, ordinal: int) -> bool:
    try:
        ledger = contract.REQUEST_LEDGERS[ordinal]
        generated = (58, 4)[ordinal]
        return bool(
            type(value) is dict
            and value["request_ordinal"] == ordinal
            and value["case_name"] == ledger.case_name
            and value["first_resident_invoke"]
            == ledger.first_resident_invoke
            and value["last_resident_invoke"] == ledger.last_resident_invoke
            and value["total_invoke_count"] == ledger.invoke_count
            and value["state_allocation_count"] == 1
            and value["state_h2d_event_count"] == 12
            and value["state_released"] is True
            and tuple(value["final_committed_lengths"])
            == (ledger.final_committed_length,) * 12
            and value["hot_h2d_event_count"] == 0
            and value["token_d2h_event_count"] == generated
            and value["token_d2h_byte_count"] == generated * 4
            and value["persistent_live_allocations_after_request"] == 4
            and value["persistent_resources_live"] is True
            and len(value["state_allocation_label"]) == 64
            and bool(value["session_label"])
            and len(value["persistent_identity_sha256"]) == 64
            and value["topology_verified"] is True
        )
    except BaseException:
        return False


def _validate_payload(value: dict[str, object]) -> bool:
    try:
        requests = value["text_requests"]
        timings = value["timings"]
        samples = value["samples"]
        close = value["close"]
        cold = value["cold_stage"]
        fingerprint = value["build_fingerprint"]
        canonical = i137_parent.i135_parent.i133_parent._canonical
        return bool(
            value["schema"] == SCHEMA
            and value["status"] == STATUS
            and value["purpose"] == PURPOSE
            and value["physical_board_executed"] is True
            and value["complete_board_text_e2e"] is True
            and value["release_blocked"] is True
            and value["qualification_authorized"] is False
            and value["request_count"] == 2
            and len(requests) == len(timings) == len(samples) == 2
            and i137_parent._validate_text_projection(requests[0])
            and i137_parent._validate_timing_projection(timings[0])
            and i136_parent._validate_text_projection(
                requests[1], contract.REQUEST_2_CASE
            )
            and i136_parent._validate_timing_projection(
                timings[1], contract.REQUEST_2_CASE
            )
            and _sample_exact(samples[0], 0)
            and _sample_exact(samples[1], 1)
            and samples[0]["persistent_identity_sha256"]
            == samples[1]["persistent_identity_sha256"]
            and samples[0]["session_label"] == samples[1]["session_label"]
            and samples[0]["state_allocation_label"]
            != samples[1]["state_allocation_label"]
            and value["persistent_identity_reused"] is True
            and value["request_state_identities_distinct"] is True
            and value["text_session_closed"] is True
            and value["live_allocations_after_owner_close"] == 0
            and value["q8_oracle_replayed_prelock"] is True
            and canonical(value["q8_oracle_record"])
            == canonical(asdict(oracle.I138_DUAL_REQUEST_Q8_ORACLE))
            and value["artifact_seal_three_checkpoints_exact"] is True
            and value["prepared_unchanged_check_count"] == 7
            and value["board_lock_acquire_count"] == 1
            and value["board_lock_released"] is True
            and value["total_session_invokes"] == 1014
            and value["derived_request_rpcmem_allocations"] == [955, 61]
            and value["expected_rpcmem_allocations"] == 1020
            and close["invoke_ok"] == 1014
            and close["invoke_fail"] == 0
            and close["rpcmem_alloc"] == close["rpcmem_free"] == 1020
            and close["verified_fd_leak_delta"] == 0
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
            and value["model_anchors"] == {
                "binding_sha256": i137_parent.i135_parent.r0.ASSET_BINDING_SHA256,
                "model_state_sha256": i137_parent.i135_parent.r0.MODEL_STATE_SHA256,
                "manifest_sha256": i137_parent.i135_parent.r0.MANIFEST_SHA256,
                "quantization_contract_id": i137_parent.i135_parent.r0.Q8_CONTRACT_ID,
            }
            and value["tokenizer"]["model_id"] == text.GPT2_TEXT_MODEL_ID
            and value["tokenizer"]["revision"]
            == text.GPT2_TEXT_MODEL_REVISION
            and value["tokenizer"]["asset_sha256"]
            == text.GPT2_TEXT_ASSET_SHA256
            and set(value["source_files"]) == set(SOURCE_FILES)
            and all(len(item) == 64 for item in value["source_files"].values())
            and type(fingerprint) is dict
            and fingerprint["resident_only"] is True
            and fingerprint["compiler_version"]
            == i137_parent.i135_parent.r0.HEXAGON_COMPILER_VERSION
            and fingerprint["dsp_arch"]
            == i137_parent.i135_parent.r0.HEXAGON_DSP_ARCH
            and fingerprint["abi_version"] == 2
            and fingerprint["codegen_flags"]
            == ["-mhvx", "-mhvx-length=128B", "-O2", "-ffp-contract=off"]
            and fingerprint["so_sha256"] == value["resident_so_sha256"]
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
        canonical = i137_parent.i135_parent.i133_parent._canonical
        unsigned = dict(value)
        unsigned["receipt_domain_sha256"] = ""
        unsigned["receipt_self_sha256"] = ""
        expected_domain = hashlib.sha256(
            b"helion.qualcomm.e2e.m11.i138.dual.receipt.domain.v1\0"
            + canonical(unsigned)
        ).hexdigest()
        with_domain = dict(unsigned)
        with_domain["receipt_domain_sha256"] = expected_domain
        expected_self = hashlib.sha256(
            b"helion.qualcomm.e2e.m11.i138.dual.receipt.self.v1\0"
            + canonical(with_domain)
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
        binding = i137_parent.i135_parent.recovery.bind_ready_close_fd_baseline(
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
    except I138PhysicalParentError:
        raise
    except BaseException:
        _fail("close evidence")


def execute_physical_once(output_directory: str, snapshot_directory: str) -> Path:
    output = _preflight_output(output_directory)
    snapshot = Path(snapshot_directory)
    base = i137_parent.i135_parent
    tokenizer_hashes = base.i133_parent._tokenizer_hashes(snapshot)
    tokenizer = text.load_pinned_local_gpt2_tokenizer(snapshot)
    repo = Path(__file__).resolve().parents[1]
    source_hashes = _source_hashes(repo)
    git_tip = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    prepared = base.r0.rebuild_m10_prelock()
    admitted = oracle.validate_i138_dual_request_q8_oracle(
        prepared,
        tokenizer,
    )
    if admitted != oracle.I138_DUAL_REQUEST_Q8_ORACLE:
        _fail("Q8 oracle replay")
    asset = prepared.prefix_result.asset_receipt
    anchors = {
        "binding_sha256": asset.binding_sha256,
        "model_state_sha256": asset.model_state_sha256,
        "manifest_sha256": asset.manifest_sha256,
        "quantization_contract_id": asset.quantization_contract_id,
    }
    expected_anchors = {
        "binding_sha256": base.r0.ASSET_BINDING_SHA256,
        "model_state_sha256": base.r0.MODEL_STATE_SHA256,
        "manifest_sha256": base.r0.MANIFEST_SHA256,
        "quantization_contract_id": base.r0.Q8_CONTRACT_ID,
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
    lock_module = base.r0._load_lock_module()
    if (
        cfg.device != lock_module.BOARD_DEVICE
        or cfg.adb != base.engineering.ADB_PATH
        or cfg.sdk_root != base.engineering.SDK_PATH
        or cfg.remote_dir != base.engineering.REMOTE_DIRECTORY
        or str(cross.sdk_root) != base.engineering.SDK_PATH
        or str(ndk.root) != base.engineering.NDK_PATH
        or cross.dsp_arch != base.r0.HEXAGON_DSP_ARCH
        or resident_abi.ABI_VERSION != 2
        or resident_abi.RESIDENT_ENTRY_ABI_VERSION != 3
        or hr.RUNNER_PROTOCOL_VERSION != 5
        or RESIDENT_TENSOR_ABI_VERSION != 2
        or int(os.environ.get(
            "HELION_HEXAGON_WEIGHT_CACHE_BYTES",
            hr.DEFAULT_WEIGHT_CACHE_BYTES,
        )) != base.engineering.WEIGHT_CACHE_BYTES
    ):
        _fail("physical toolchain preflight")
    runtime = {
        **base.r0.RUNTIME_VERSIONS,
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
    host = base.r0.HostEnvironment(cfg, cross, ndk, runtime)
    temp_root = Path(tempfile.mkdtemp(prefix="helion_i138_dual_"))
    temp_root.chmod(0o700)
    lease: dict[str, object] | None = None
    opened: object | None = None
    session_closed = False
    try:
        build, runner_build, artifact = base.r0._build_fresh_artifacts(
            hx,
            hr,
            host,
            temp_root,
        )
        frozen = {
            "so": base.engineering._file_sha256(build.so_path),
            "runner": base.engineering._file_sha256(runner_build.path),
        }
        if frozen != {
            "so": artifact["resident_so_sha256"],
            "runner": artifact["runner_bin_sha256"],
        }:
            _fail("fresh build artifact authority")

        def verify_checkpoint() -> None:
            base.r0.verify_prepared_unchanged(prepared)
            if (
                _source_hashes(repo) != source_hashes
                or base.i133_parent._tokenizer_hashes(snapshot)
                != tokenizer_hashes
                or frozen != {
                    "so": base.engineering._file_sha256(build.so_path),
                    "runner": base.engineering._file_sha256(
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
        board_identity = base.i126_actual._read_board_identity(cfg)
        opened = base.session_adapter.open_i124_public_stack(
            validate_lease=validate_lease,
            recorder=base.recovery.SessionStageRecorder(),
            hexagon_runner_module=hr,
            session_type=hr.ResidentSession,
            context_type=prepared.m11.MeasuredHexagonDeviceContext,
            delegate_type=HexagonDeviceRunner,
            measured_runner_type=driver.I138DualRequestTimedRunner,
            cfg=cfg,
            skel_so=build.so_path,
            runner_bin=runner_build.path,
            build_id=build.build_id,
            device_runner_workdir=temp_root / "device_runner",
            ownership={},
        )
        if type(opened.measured_runner) is not driver.I138DualRequestTimedRunner:
            _fail("measured runner type")
        campaign = driver.run_i138_dual_request_campaign(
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
        requests, timings, samples = _campaign_projections(campaign)
        persistent_identity_reused = (
            samples[0]["persistent_identity_sha256"]
            == samples[1]["persistent_identity_sha256"]
        )
        request_state_identities_distinct = (
            samples[0]["state_allocation_label"]
            != samples[1]["state_allocation_label"]
        )
        receipt = _seal_receipt({
            "schema": SCHEMA,
            "status": STATUS,
            "purpose": PURPOSE,
            "physical_board_executed": True,
            "complete_board_text_e2e": campaign.topology_verified,
            "release_blocked": True,
            "qualification_authorized": False,
            "request_count": 2,
            "text_requests": requests,
            "timings": timings,
            "samples": samples,
            "cold_stage": asdict(campaign.cold_stage),
            "persistent_identity_reused": persistent_identity_reused,
            "request_state_identities_distinct": (
                request_state_identities_distinct
            ),
            "text_session_closed": campaign.text_session_closed,
            "live_allocations_after_owner_close": (
                campaign.live_allocations_after_close
            ),
            "q8_oracle_replayed_prelock": True,
            "q8_oracle_record": asdict(admitted),
            "artifact_seal_three_checkpoints_exact": True,
            "prepared_unchanged_check_count": 7,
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
            "derived_request_rpcmem_allocations": list(
                campaign.derived_request_rpcmem_allocation_counts
            ),
            "expected_rpcmem_allocations": TOTAL_RPCMEM_ALLOCS,
            "close": close,
            "board_lock_token_sha256": token_sha,
            "receipt_domain_sha256": "",
            "receipt_self_sha256": "",
        })
        if not validate_receipt(receipt):
            _fail("receipt validation")
        serialized = base.i133_parent._canonical(receipt)
        if not validate_receipt(json.loads(serialized)):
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
