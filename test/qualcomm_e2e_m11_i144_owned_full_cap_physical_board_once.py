"""Fail-closed one-shot physical parent for I144 current-source full-cap."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import tempfile
from typing import Final, NoReturn

from helion._compiler.qualcomm import resident_gpt2_text as text
from test import qualcomm_e2e_m11_i142_local_bootstrap_contract as bootstrap_contract
from test import qualcomm_e2e_m11_i143_owned_bootstrap_physical_board_once as i143
from test import qualcomm_e2e_m11_i144_owned_full_cap_contract as contract
from test import qualcomm_e2e_m11_i144_owned_full_cap_driver as driver


SCHEMA: Final = "qualcomm-e2e-m11-i144-owned-full-cap-board-once-v1"
STATUS: Final = "I144_OWNED_FULL_CAP_CURRENT_SOURCE_PHYSICAL_PASS_RELEASE_BLOCKED"
PURPOSE: Final = "M11-I144-OWNED-FULL-CAP-CURRENT-W1"
ARM_ENV: Final = "HELION_I144_OWNED_FULL_CAP_BOARD"
OUTPUT_ENV: Final = "HELION_I144_OWNED_FULL_CAP_OUTPUT"
SNAPSHOT_ENV: Final = i143.SNAPSHOT_ENV
RECEIPT_BASENAME: Final = "i144_owned_full_cap_board_receipt.json"
BOARD_EXECUTION_IMPLEMENTED: Final = True
RECEIPT_FIELDS: Final = {
    "schema", "status", "purpose", "contract_id", "qualification_scope",
    "physical_board_executed", "complete_board_text_e2e", "release_blocked",
    "qualification_authorized", "historical_acceptance_used",
    "runner_argument_omitted", "exact_default_runner_type",
    "counters_disabled", "runner_owned_by_engine", "board_resident_session",
    "engine_closed", "bootstrap_module", "bootstrap_factory_symbol",
    "bootstrap_contract_id", "bootstrap_factory_used",
    "bootstrap_local_files_only", "bootstrap_use_safetensors",
    "bootstrap_trust_remote_code", "bootstrap_dtype",
    "bootstrap_manifest_sha256", "bootstrap_model_state_sha256",
    "bootstrap_quantization_contract_id", "bootstrap_snapshot_revision",
    "text_request", "request_event_counts", "live_allocations_after_request",
    "request_owner_active_after_generate", "engine_active_after_generate",
    "ready_fd_baseline", "close", "repeated_close_same_receipt",
    "post_close_use_rejected", "remote_session_directory_cleanup_claimed",
    "q8_oracle_replayed_prelock", "q8_oracle_record", "model_anchors",
    "source_checkpoint_count", "source_files", "git_tip", "tokenizer",
    "board_identity_sha256", "resident_build_id", "resident_so_sha256",
    "runner_bin_sha256", "board_lock_acquire_count", "board_lock_released",
    "board_lock_token_sha256", "receipt_domain_sha256", "receipt_self_sha256",
}
TEXT_REQUEST_FIELDS: Final = {
    "prompt", "prompt_token_ids", "max_new_tokens", "eos_token_id",
    "finish_reason", "generated_token_ids", "raw_byte_hex", "text_deltas",
    "generated_text", "generated_text_sha256", "utf8_replacement_count",
    "utf8_replacement_emitted", "transformer_step_count",
    "token_only_selection_count", "token_d2h_byte_count",
    "host_hidden_ingress_count", "terminal_hidden_materialization_count",
    "full_logits_materialization_count",
}
CLOSE_FIELDS: Final = {
    "schema", "closed", "cleanup_succeeded", "workdir", "workdir_owned",
    "workdir_existed_before_close", "workdir_removed",
    "workdir_exists_after_close", "live_allocations_before_reset",
    "live_allocations_after_reset", "resident_session_present",
    "resident_session_close_stats", "resident_session_state",
    "resident_process_absent", "resident_ready_pid",
    "legacy_session_close_stats", "remote_cleanup_claimed", "failures",
}
RESIDENT_CLOSE_STATS_FIELDS: Final = {
    "cache_bytes", "cache_capacity", "cache_entries", "cache_evictions",
    "cache_hits", "cache_misses", "cache_puts", "cache_rejects",
    "domain_close", "domain_open", "fd_count", "invoke_fail", "invoke_ok",
    "op", "request_id", "rpcmem_alloc", "rpcmem_free", "session_id", "status",
}
SOURCE_FILES: Final = tuple(dict.fromkeys(i143.SOURCE_FILES + (
    "test/qualcomm_e2e_m11_i144_owned_full_cap_contract.py",
    "test/qualcomm_e2e_m11_i144_owned_full_cap_driver.py",
    "test/qualcomm_e2e_m11_i144_owned_full_cap_physical_board_once.py",
    "test/test_qualcomm_hexagon_e2e_m11_i144_owned_full_cap_contract.py",
    "test/test_qualcomm_hexagon_e2e_m11_i144_owned_full_cap_driver.py",
    (
        "test/test_qualcomm_hexagon_e2e_m11_i144_owned_full_cap_"
        "physical_board_once.py"
    ),
    "test/test_qualcomm_hexagon_e2e_m11_i144_source_seal.py",
)))


class I144PhysicalParentError(RuntimeError):
    pass


def _fail(reason: str) -> NoReturn:
    raise I144PhysicalParentError(
        f"i144 owned full-cap physical parent refused: {reason}"
    ) from None


@dataclass(frozen=True, slots=True)
class I144PhysicalParentSkeleton:
    schema: str
    contract_id: str
    qualification_scope: str
    runner_injection: bool
    transformer_step_count: int
    generated_token_count: int
    expected_session_invokes: int
    expected_session_allocations: int
    source_sha256s: tuple[tuple[str, str], ...]
    physical_board_executed: bool
    review_required_before_arm: bool


def _canonical(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


def _source_hashes(repo: Path) -> dict[str, str]:
    result = {}
    for relative in SOURCE_FILES:
        path = repo / relative
        if not path.is_file() or path.is_symlink():
            _fail(f"source path is not regular: {relative}")
        result[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def build_parent_skeleton(repo: Path) -> I144PhysicalParentSkeleton:
    if not repo.is_absolute() or not repo.is_dir() or repo.is_symlink():
        _fail("repository path")
    value = I144PhysicalParentSkeleton(
        schema=SCHEMA,
        contract_id=contract.CONTRACT_ID,
        qualification_scope=contract.QUALIFICATION_SCOPE,
        runner_injection=False,
        transformer_step_count=contract.TRANSFORMER_STEP_COUNT,
        generated_token_count=contract.GENERATED_TOKEN_COUNT,
        expected_session_invokes=contract.EXPECTED_INVOKE_COUNT,
        expected_session_allocations=contract.EXPECTED_TOTAL_ALLOCATION_COUNT,
        source_sha256s=tuple(_source_hashes(repo).items()),
        physical_board_executed=False,
        review_required_before_arm=True,
    )
    if not validate_parent_skeleton(value):
        _fail("skeleton validation")
    return value


def validate_parent_skeleton(value: object) -> bool:
    try:
        return bool(
            BOARD_EXECUTION_IMPLEMENTED is True
            and type(value) is I144PhysicalParentSkeleton
            and value.schema == SCHEMA
            and value.contract_id == contract.CONTRACT_ID
            and value.qualification_scope == "FRESH_FULL_CAP_CURRENT_SOURCE"
            and value.runner_injection is False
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
    fd, temporary = tempfile.mkstemp(prefix=".i144_full_cap_", dir=directory)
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
        b"helion.qualcomm.e2e.m11.i144.full-cap.receipt.domain.v1\0"
        + _canonical(value)
    ).hexdigest()
    sealed["receipt_self_sha256"] = hashlib.sha256(
        b"helion.qualcomm.e2e.m11.i144.full-cap.receipt.self.v1\0"
        + _canonical(sealed)
    ).hexdigest()
    return sealed


def _is_sha256(value: object) -> bool:
    return bool(
        type(value) is str
        and len(value) == 64
        and set(value) <= set("0123456789abcdef")
    )


def _validate_payload(value: dict[str, object]) -> bool:
    try:
        close = value["close"]
        stats = close["resident_session_close_stats"]
        request = value["text_request"]
        case = contract.CASE
        return bool(
            set(value) == RECEIPT_FIELDS
            and value["schema"] == SCHEMA
            and value["status"] == STATUS
            and value["purpose"] == PURPOSE
            and value["contract_id"] == contract.CONTRACT_ID
            and value["qualification_scope"] == "FRESH_FULL_CAP_CURRENT_SOURCE"
            and value["physical_board_executed"] is True
            and value["complete_board_text_e2e"] is True
            and value["release_blocked"] is True
            and value["qualification_authorized"] is False
            and value["historical_acceptance_used"] is False
            and value["runner_argument_omitted"] is True
            and value["exact_default_runner_type"] is True
            and value["counters_disabled"] is True
            and value["runner_owned_by_engine"] is True
            and value["board_resident_session"] is True
            and value["engine_closed"] is True
            and value["bootstrap_module"] == contract.BOOTSTRAP_MODULE
            and value["bootstrap_factory_symbol"]
            == contract.BOOTSTRAP_FACTORY_SYMBOL
            and value["bootstrap_contract_id"] == contract.BOOTSTRAP_CONTRACT_ID
            and value["bootstrap_factory_used"] is True
            and value["bootstrap_local_files_only"] is True
            and value["bootstrap_use_safetensors"] is True
            and value["bootstrap_trust_remote_code"] is False
            and value["bootstrap_dtype"] == "torch.float32"
            and value["bootstrap_manifest_sha256"]
            == bootstrap_contract.MANIFEST_SHA256
            and value["bootstrap_model_state_sha256"]
            == bootstrap_contract.MODEL_STATE_SHA256
            and value["bootstrap_quantization_contract_id"]
            == bootstrap_contract.Q8_CONTRACT_ID
            and value["bootstrap_snapshot_revision"]
            == text.GPT2_TEXT_MODEL_REVISION
            and request["prompt"] == case.prompt
            and request["prompt_token_ids"] == list(case.prompt_token_ids)
            and request["max_new_tokens"] == 122
            and request["eos_token_id"] is None
            and request["finish_reason"] == "max_new_tokens"
            and request["generated_token_ids"]
            == list(case.expected_generated_token_ids)
            and request["raw_byte_hex"]
            == list(case.expected_generated_raw_byte_hex)
            and request["text_deltas"] == list(case.expected_text_deltas)
            and request["generated_text"] == case.expected_generated_text
            and request["generated_text_sha256"]
            == hashlib.sha256(case.expected_generated_text.encode()).hexdigest()
            and request["utf8_replacement_count"] == 0
            and request["utf8_replacement_emitted"] is False
            and set(request) == TEXT_REQUEST_FIELDS
            and request["transformer_step_count"] == 128
            and request["token_only_selection_count"] == 122
            and request["token_d2h_byte_count"] == 488
            and request["host_hidden_ingress_count"] == 0
            and request["terminal_hidden_materialization_count"] == 0
            and request["full_logits_materialization_count"] == 0
            and value["request_event_counts"]["invoke_resident"] == 1_914
            and value["request_event_counts"]["buffer_alloc"] == 1_915
            and value["request_event_counts"]["buffer_release"] == 1_915
            and value["request_event_counts"]["buffer_copy_h2d"] == 12
            and value["request_event_counts"]["buffer_copy_d2h"] == 122
            and set(value["request_event_counts"]) == {
                "buffer_alloc",
                "buffer_copy_d2h",
                "buffer_copy_h2d",
                "buffer_release",
                "invoke_resident",
            }
            and value["live_allocations_after_request"] == 4
            and value["request_owner_active_after_generate"] is False
            and value["engine_active_after_generate"] is False
            and stats["invoke_ok"] == 1_914
            and stats["invoke_fail"] == 0
            and set(stats) == RESIDENT_CLOSE_STATS_FIELDS
            and stats["op"] == "close"
            and stats["status"] == "closed"
            and stats["request_id"] == contract.EXPECTED_CLOSE_REQUEST_ID
            and type(stats["session_id"]) is str
            and len(stats["session_id"]) == 13
            and stats["session_id"].startswith("s")
            and stats["cache_bytes"] == 0
            and stats["cache_capacity"] == 128 * 1024 * 1024
            and stats["cache_entries"] == 0
            and stats["cache_evictions"] == 0
            and stats["cache_hits"] == 0
            and stats["cache_misses"] == 0
            and stats["cache_puts"] == 0
            and stats["cache_rejects"] == 0
            and stats["rpcmem_alloc"] == stats["rpcmem_free"] == 1_919
            and stats["domain_open"] == stats["domain_close"] == 1
            and stats["fd_count"] == value["ready_fd_baseline"] == 7
            and close["cleanup_succeeded"] is True
            and set(close) == CLOSE_FIELDS
            and close["schema"] == "helion.qualcomm.device_runner.close.v1"
            and close["closed"] is True
            and close["workdir_owned"] is True
            and close["workdir_existed_before_close"] is True
            and close["workdir_removed"] is True
            and close["workdir_exists_after_close"] is False
            and close["live_allocations_before_reset"] == []
            and close["live_allocations_after_reset"] == []
            and close["resident_session_present"] is True
            and close["resident_session_state"] == "closed"
            and close["resident_process_absent"] is True
            and close["resident_ready_pid"] == 0
            and close["remote_cleanup_claimed"] is False
            and close["failures"] == []
            and close["legacy_session_close_stats"] == {}
            and Path(close["workdir"]).is_absolute()
            and Path(close["workdir"]).name.startswith("helion_qapi_")
            and value["repeated_close_same_receipt"] is True
            and value["post_close_use_rejected"] is True
            and value["remote_session_directory_cleanup_claimed"] is False
            and value["q8_oracle_replayed_prelock"] is True
            and _canonical(value["q8_oracle_record"]) == _canonical(asdict(
                i143.i141.i140.oracle.I140_CAPACITY128_Q8_ORACLE
            ))
            and value["model_anchors"] == {
                "binding_sha256": (
                    i143.i141.i140.base.i135_parent.r0.ASSET_BINDING_SHA256
                ),
                "model_state_sha256": bootstrap_contract.MODEL_STATE_SHA256,
                "manifest_sha256": bootstrap_contract.MANIFEST_SHA256,
                "quantization_contract_id": bootstrap_contract.Q8_CONTRACT_ID,
            }
            and value["source_checkpoint_count"] == 3
            and value["board_lock_acquire_count"] == 1
            and value["board_lock_released"] is True
            and set(value["source_files"]) == set(SOURCE_FILES)
            and len(value["source_files"]) == 101
            and all(_is_sha256(digest) for digest in value["source_files"].values())
            and type(value["resident_build_id"]) is str
            and bool(value["resident_build_id"])
            and _is_sha256(value["board_identity_sha256"])
            and _is_sha256(value["resident_so_sha256"])
            and _is_sha256(value["runner_bin_sha256"])
            and _is_sha256(value["board_lock_token_sha256"])
            and type(value["git_tip"]) is str
            and len(value["git_tip"]) == 40
            and set(value["git_tip"]) <= set("0123456789abcdef")
            and value["tokenizer"] == {
                "model_id": text.GPT2_TEXT_MODEL_ID,
                "revision": text.GPT2_TEXT_MODEL_REVISION,
                "asset_sha256": dict(text.GPT2_TEXT_ASSET_SHA256),
            }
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
            b"helion.qualcomm.e2e.m11.i144.full-cap.receipt.domain.v1\0"
            + _canonical(unsigned)
        ).hexdigest()
        with_domain = dict(unsigned)
        with_domain["receipt_domain_sha256"] = expected_domain
        expected_self = hashlib.sha256(
            b"helion.qualcomm.e2e.m11.i144.full-cap.receipt.self.v1\0"
            + _canonical(with_domain)
        ).hexdigest()
        return domain == expected_domain and self_digest == expected_self
    except BaseException:
        return False


def execute_physical_once(output_directory: str, snapshot_directory: str) -> Path:
    output = _preflight_output(output_directory)
    snapshot = Path(snapshot_directory)
    repo = Path(__file__).resolve().parents[1]
    source_hashes = _source_hashes(repo)
    host_base = i143.i141.i140.base.i135_parent
    tokenizer_hashes = host_base.i133_parent._tokenizer_hashes(snapshot)
    tokenizer = text.load_pinned_local_gpt2_tokenizer(snapshot)
    prepared = host_base.r0.rebuild_m10_prelock()
    admitted = i143.i141.i140.oracle.validate_i140_q8_oracle(prepared, tokenizer)
    if admitted != i143.i141.i140.oracle.I140_CAPACITY128_Q8_ORACLE:
        _fail("full-cap Q8 oracle admission")
    asset = prepared.prefix_result.asset_receipt
    model_anchors = {
        "binding_sha256": asset.binding_sha256,
        "model_state_sha256": asset.model_state_sha256,
        "manifest_sha256": asset.manifest_sha256,
        "quantization_contract_id": asset.quantization_contract_id,
    }
    if model_anchors != {
        "binding_sha256": host_base.r0.ASSET_BINDING_SHA256,
        "model_state_sha256": host_base.r0.MODEL_STATE_SHA256,
        "manifest_sha256": host_base.r0.MANIFEST_SHA256,
        "quantization_contract_id": host_base.r0.Q8_CONTRACT_ID,
    }:
        _fail("model anchors")
    git_tip = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

    from helion._compiler.qualcomm.device import abi as resident_abi
    from helion._compiler.qualcomm.device import hexagon_cross as hx
    from helion._compiler.qualcomm.device import hexagon_runner as hr
    from helion._compiler.qualcomm.device.hexagon_device_tensor import (
        RESIDENT_TENSOR_ABI_VERSION,
    )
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

    def verify_checkpoint() -> None:
        host_base.r0.verify_prepared_unchanged(prepared)
        if (
            _source_hashes(repo) != source_hashes
            or host_base.i133_parent._tokenizer_hashes(snapshot)
            != tokenizer_hashes
        ):
            _fail("source/tokenizer checkpoint")

    lease = None
    try:
        verify_checkpoint()
        if lock_module.LOCK_PATH.exists():
            _fail("preexisting lock")
        lease = lock_module.acquire(
            holder="A",
            purpose=PURPOSE,
            measurement_kind="correctness",
            git_tip=git_tip,
        )

        def validate_lease() -> dict[str, object]:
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
        campaign = driver.run_i144_owned_full_cap_campaign(snapshot)
        validate_lease()
        verify_checkpoint()
        token_sha = hashlib.sha256(lease["token"].encode()).hexdigest()
        lock_module.release(holder="A", token=lease["token"])
        lease = None
        verify_checkpoint()
        if lock_module.LOCK_PATH.exists():
            _fail("board lock release")

        result = campaign.result
        token = result.token_result
        receipt = _seal_receipt({
            "schema": SCHEMA,
            "status": STATUS,
            "purpose": PURPOSE,
            "contract_id": contract.CONTRACT_ID,
            "qualification_scope": contract.QUALIFICATION_SCOPE,
            "physical_board_executed": True,
            "complete_board_text_e2e": True,
            "release_blocked": True,
            "qualification_authorized": False,
            "historical_acceptance_used": False,
            "runner_argument_omitted": True,
            "exact_default_runner_type": campaign.exact_default_runner_type,
            "counters_disabled": campaign.counters_disabled,
            "runner_owned_by_engine": campaign.runner_owned_by_engine,
            "board_resident_session": campaign.board_resident_session,
            "engine_closed": campaign.engine_closed,
            "bootstrap_module": contract.BOOTSTRAP_MODULE,
            "bootstrap_factory_symbol": contract.BOOTSTRAP_FACTORY_SYMBOL,
            "bootstrap_contract_id": contract.BOOTSTRAP_CONTRACT_ID,
            "bootstrap_factory_used": True,
            "bootstrap_local_files_only": True,
            "bootstrap_use_safetensors": True,
            "bootstrap_trust_remote_code": False,
            "bootstrap_dtype": "torch.float32",
            "bootstrap_manifest_sha256": bootstrap_contract.MANIFEST_SHA256,
            "bootstrap_model_state_sha256": bootstrap_contract.MODEL_STATE_SHA256,
            "bootstrap_quantization_contract_id": bootstrap_contract.Q8_CONTRACT_ID,
            "bootstrap_snapshot_revision": text.GPT2_TEXT_MODEL_REVISION,
            "text_request": {
                "prompt": result.prompt_text,
                "prompt_token_ids": list(result.prompt_token_ids),
                "max_new_tokens": token.max_new_tokens,
                "eos_token_id": token.eos_token_id,
                "finish_reason": token.finish_reason,
                "generated_token_ids": list(token.generated_token_ids),
                "raw_byte_hex": [event.raw_bytes.hex() for event in result.events],
                "text_deltas": [event.text_delta for event in result.events],
                "generated_text": result.generated_text,
                "generated_text_sha256": result.generated_text_sha256,
                "utf8_replacement_count": result.utf8_replacement_count,
                "utf8_replacement_emitted": result.utf8_replacement_emitted,
                "transformer_step_count": token.transformer_step_count,
                "token_only_selection_count": token.token_only_selection_count,
                "token_d2h_byte_count": token.token_d2h_byte_count,
                "host_hidden_ingress_count": token.host_hidden_ingress_count,
                "terminal_hidden_materialization_count": (
                    token.terminal_hidden_materialization_count
                ),
                "full_logits_materialization_count": (
                    token.full_logits_materialization_count
                ),
            },
            "request_event_counts": dict(campaign.request_event_counts),
            "live_allocations_after_request": (
                campaign.live_allocations_after_request
            ),
            "request_owner_active_after_generate": (
                campaign.request_owner_active_after_generate
            ),
            "engine_active_after_generate": campaign.engine_active_after_generate,
            "ready_fd_baseline": campaign.ready_fd_baseline,
            "close": campaign.close_receipt.as_dict(),
            "repeated_close_same_receipt": campaign.repeated_close_same_receipt,
            "post_close_use_rejected": campaign.post_close_rejected,
            "remote_session_directory_cleanup_claimed": False,
            "q8_oracle_replayed_prelock": True,
            "q8_oracle_record": asdict(admitted),
            "model_anchors": model_anchors,
            "source_checkpoint_count": 3,
            "source_files": source_hashes,
            "git_tip": git_tip,
            "tokenizer": {
                "model_id": text.GPT2_TEXT_MODEL_ID,
                "revision": text.GPT2_TEXT_MODEL_REVISION,
                "asset_sha256": tokenizer_hashes,
            },
            "board_identity_sha256": board_identity,
            "resident_build_id": campaign.resident_build_id,
            "resident_so_sha256": campaign.resident_so_sha256,
            "runner_bin_sha256": campaign.runner_bin_sha256,
            "board_lock_acquire_count": 1,
            "board_lock_released": True,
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
        if lease is not None and type(lease.get("token")) is str:
            try:
                lock_module.release(holder="A", token=lease["token"])
            except BaseException:
                pass


def main() -> int:
    if os.environ.get(ARM_ENV) != "1":
        _fail("arm environment")
    output = os.environ.get(OUTPUT_ENV)
    snapshot = os.environ.get(SNAPSHOT_ENV)
    if not all(type(value) is str and value for value in (output, snapshot)):
        _fail("required environment")
    print(execute_physical_once(output, snapshot))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
