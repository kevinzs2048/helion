"""Fail-closed one-shot physical parent for the I143 owned bootstrap delta."""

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
from test import qualcomm_e2e_m11_i141_public_text_physical_board_once as i141
from test import qualcomm_e2e_m11_i142_local_bootstrap_physical_board_once as i142
from test import qualcomm_e2e_m11_i143_owned_bootstrap_contract as contract
from test import qualcomm_e2e_m11_i143_owned_bootstrap_driver as driver


SCHEMA: Final = "qualcomm-e2e-m11-i143-owned-bootstrap-board-once-v1"
STATUS: Final = "I143_OWNED_BOOTSTRAP_DELTA_PHYSICAL_PASS_RELEASE_BLOCKED"
PURPOSE: Final = "M11-I143-OWNED-BOOTSTRAP-DELTA-W1"
ARM_ENV: Final = "HELION_I143_OWNED_BOOTSTRAP_BOARD"
OUTPUT_ENV: Final = "HELION_I143_OWNED_BOOTSTRAP_OUTPUT"
SNAPSHOT_ENV: Final = i141.TOKENIZER_SNAPSHOT_ENV
M51_RECEIPT_ENV: Final = "HELION_I143_M51_RECEIPT"
RECEIPT_BASENAME: Final = "i143_owned_bootstrap_board_receipt.json"
BOARD_EXECUTION_IMPLEMENTED: Final = True
SOURCE_FILES: Final = tuple(dict.fromkeys(i142.SOURCE_FILES + (
    "test/qualcomm_e2e_m11_i143_owned_bootstrap_contract.py",
    "test/qualcomm_e2e_m11_i143_owned_bootstrap_driver.py",
    "test/qualcomm_e2e_m11_i143_owned_bootstrap_physical_board_once.py",
    "test/test_qualcomm_hexagon_e2e_m11_i143_owned_runner_lifecycle.py",
    "test/test_qualcomm_hexagon_e2e_m11_i143_owned_bootstrap_contract.py",
    "test/test_qualcomm_hexagon_e2e_m11_i143_owned_bootstrap_driver.py",
    (
        "test/test_qualcomm_hexagon_e2e_m11_i143_owned_bootstrap_"
        "physical_board_once.py"
    ),
)))


class I143PhysicalParentError(RuntimeError):
    pass


def _fail(reason: str) -> NoReturn:
    raise I143PhysicalParentError(
        f"i143 owned bootstrap physical parent refused: {reason}"
    ) from None


@dataclass(frozen=True, slots=True)
class I143PhysicalParentSkeleton:
    schema: str
    contract_id: str
    runner_injection: bool
    transformer_step_count: int
    generated_token_count: int
    expected_session_invokes: int
    expected_session_allocations: int
    historical_m51_raw_sha256: str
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
    fd, temporary = tempfile.mkstemp(prefix=".i143_owned_", dir=directory)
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


def build_parent_skeleton(repo: Path) -> I143PhysicalParentSkeleton:
    if not repo.is_absolute() or not repo.is_dir() or repo.is_symlink():
        _fail("repository path")
    case = contract.CASE
    value = I143PhysicalParentSkeleton(
        SCHEMA,
        contract.CONTRACT_ID,
        False,
        case.transformer_step_count,
        case.max_new_tokens,
        case.expected_invoke_count,
        case.expected_total_allocation_count,
        contract.M51_RECEIPT_SHA256,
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
            and type(value) is I143PhysicalParentSkeleton
            and value.schema == SCHEMA
            and value.contract_id == contract.CONTRACT_ID
            and value.runner_injection is False
            and value.transformer_step_count == 7
            and value.generated_token_count == 1
            and value.expected_session_invokes == 99
            and value.expected_session_allocations == 104
            and value.historical_m51_raw_sha256
            == contract.M51_RECEIPT_SHA256
            and tuple(name for name, _digest in value.source_sha256s)
            == SOURCE_FILES
            and all(len(digest) == 64 for _name, digest in value.source_sha256s)
            and value.physical_board_executed is False
            and value.review_required_before_arm is True
        )
    except BaseException:
        return False


def validate_historical_m51(path: Path) -> dict[str, object]:
    if not path.is_absolute() or not path.is_file() or path.is_symlink():
        _fail("historical M51 receipt path")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != contract.M51_RECEIPT_SHA256:
        _fail("historical M51 raw SHA-256")
    try:
        value = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError):
        _fail("historical M51 JSON")
    if (
        not i142.validate_receipt(value)
        or value.get("receipt_self_sha256")
        != contract.M51_RECEIPT_SELF_SHA256
        or value.get("physical_board_executed") is not True
        or value.get("total_session_invokes")
        != contract.M51_EXPECTED_SESSION_INVOKES
        or value.get("expected_rpcmem_allocations")
        != contract.M51_EXPECTED_RPCMEM_ALLOCATIONS
        or value.get("close", {}).get("rpcmem_alloc")
        != contract.M51_EXPECTED_RPCMEM_ALLOCATIONS
        or value.get("close", {}).get("rpcmem_free")
        != contract.M51_EXPECTED_RPCMEM_ALLOCATIONS
    ):
        _fail("historical M51 receipt validation")
    return value


def _seal_receipt(value: dict[str, object]) -> dict[str, object]:
    if value.get("receipt_domain_sha256") or value.get("receipt_self_sha256"):
        _fail("nonempty receipt seal")
    sealed = dict(value)
    sealed["receipt_domain_sha256"] = hashlib.sha256(
        b"helion.qualcomm.e2e.m11.i143.owned.receipt.domain.v1\0"
        + _canonical(value)
    ).hexdigest()
    sealed["receipt_self_sha256"] = hashlib.sha256(
        b"helion.qualcomm.e2e.m11.i143.owned.receipt.self.v1\0"
        + _canonical(sealed)
    ).hexdigest()
    return sealed


def _validate_payload(value: dict[str, object]) -> bool:
    try:
        close = value["close"]
        stats = close["resident_session_close_stats"]
        request = value["text_request"]
        transitive = value["historical_full_cap_binding"]
        return bool(
            value["schema"] == SCHEMA
            and value["status"] == STATUS
            and value["purpose"] == PURPOSE
            and value["contract_id"] == contract.CONTRACT_ID
            and value["physical_board_executed"] is True
            and value["release_blocked"] is True
            and value["qualification_authorized"] is False
            and value["runner_argument_omitted"] is True
            and value["exact_default_runner_type"] is True
            and value["counters_disabled"] is True
            and value["runner_owned_by_engine"] is True
            and value["board_resident_session"] is True
            and value["engine_closed"] is True
            and value["fresh_full_cap_current_source_rerun"] is False
            and value["qualification_scope"]
            == "DELTA_TRANSITIVE_DEFAULT_OWNED_LIFECYCLE"
            and request["prompt"] == contract.CASE.prompt
            and request["prompt_token_ids"]
            == list(contract.CASE.prompt_token_ids)
            and request["max_new_tokens"] == 1
            and request["generated_token_ids"] == [198]
            and request["raw_byte_hex"] == ["0a"]
            and request["text_deltas"] == ["\n"]
            and request["generated_text"] == "\n"
            and value["transformer_step_count"] == 7
            and value["request_event_counts"]["invoke_resident"] == 99
            and value["request_event_counts"]["buffer_alloc"] == 100
            and stats["invoke_ok"] == 99
            and stats["invoke_fail"] == 0
            and stats["rpcmem_alloc"] == stats["rpcmem_free"] == 104
            and stats["domain_open"] == stats["domain_close"] == 1
            and stats["fd_count"] == value["ready_fd_baseline"]
            and close["cleanup_succeeded"] is True
            and close["closed"] is True
            and close["workdir_owned"] is True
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
            and value["repeated_close_same_receipt"] is True
            and value["post_close_use_rejected"] is True
            and value["remote_session_directory_cleanup_claimed"] is False
            and transitive["role"] == "HISTORICAL_FULL_CAP_PRIOR_BYTES"
            and transitive["raw_sha256"] == contract.M51_RECEIPT_SHA256
            and transitive["receipt_self_sha256"]
            == contract.M51_RECEIPT_SELF_SHA256
            and transitive["validated"] is True
            and transitive["session_invokes"] == 1_914
            and transitive["rpcmem_allocations"] == 1_919
            and transitive["current_source_equality_claimed"] is False
            and value["q8_oracle_replayed_prelock"] is True
            and value["board_lock_acquire_count"] == 1
            and value["board_lock_released"] is True
            and set(value["source_files"]) == set(SOURCE_FILES)
            and len(value["source_files"]) == 94
            and all(
                type(digest) is str
                and len(digest) == 64
                and set(digest) <= set("0123456789abcdef")
                for digest in value["source_files"].values()
            )
            and type(value["resident_build_id"]) is str
            and bool(value["resident_build_id"])
            and all(
                type(value[field]) is str
                and len(value[field]) == 64
                and set(value[field]) <= set("0123456789abcdef")
                for field in (
                    "board_identity_sha256",
                    "resident_so_sha256",
                    "runner_bin_sha256",
                )
            )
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
            b"helion.qualcomm.e2e.m11.i143.owned.receipt.domain.v1\0"
            + _canonical(unsigned)
        ).hexdigest()
        with_domain = dict(unsigned)
        with_domain["receipt_domain_sha256"] = expected_domain
        expected_self = hashlib.sha256(
            b"helion.qualcomm.e2e.m11.i143.owned.receipt.self.v1\0"
            + _canonical(with_domain)
        ).hexdigest()
        return domain == expected_domain and self_digest == expected_self
    except BaseException:
        return False


def execute_physical_once(
    output_directory: str,
    snapshot_directory: str,
    m51_receipt_path: str,
) -> Path:
    output = _preflight_output(output_directory)
    snapshot = Path(snapshot_directory)
    historical_path = Path(m51_receipt_path)
    historical = validate_historical_m51(historical_path)
    repo = Path(__file__).resolve().parents[1]
    source_hashes = _source_hashes(repo)
    tokenizer_hashes = i141.i140.base.i135_parent.i133_parent._tokenizer_hashes(
        snapshot
    )
    tokenizer = text.load_pinned_local_gpt2_tokenizer(snapshot)
    prepared = i141.i140.base.i135_parent.r0.rebuild_m10_prelock()
    admitted = i141.i140.oracle.validate_i140_q8_oracle(prepared, tokenizer)
    if admitted != i141.i140.oracle.I140_CAPACITY128_Q8_ORACLE:
        _fail("one-token prefix oracle admission")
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
    host_base = i141.i140.base.i135_parent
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
            or hashlib.sha256(historical_path.read_bytes()).hexdigest()
            != contract.M51_RECEIPT_SHA256
        ):
            _fail("source/tokenizer/historical checkpoint")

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
        campaign = driver.run_i143_owned_bootstrap_campaign(snapshot)
        validate_lease()
        verify_checkpoint()
        token_sha = hashlib.sha256(lease["token"].encode()).hexdigest()
        lock_module.release(holder="A", token=lease["token"])
        lease = None
        verify_checkpoint()
        if lock_module.LOCK_PATH.exists():
            _fail("board lock release")

        result = campaign.result
        receipt = _seal_receipt({
            "schema": SCHEMA,
            "status": STATUS,
            "purpose": PURPOSE,
            "contract_id": contract.CONTRACT_ID,
            "physical_board_executed": True,
            "release_blocked": True,
            "qualification_authorized": False,
            "qualification_scope": "DELTA_TRANSITIVE_DEFAULT_OWNED_LIFECYCLE",
            "fresh_full_cap_current_source_rerun": False,
            "runner_argument_omitted": True,
            "exact_default_runner_type": campaign.exact_default_runner_type,
            "counters_disabled": campaign.counters_disabled,
            "runner_owned_by_engine": campaign.runner_owned_by_engine,
            "board_resident_session": campaign.board_resident_session,
            "engine_closed": campaign.engine_closed,
            "transformer_step_count": contract.CASE.transformer_step_count,
            "text_request": {
                "prompt": result.prompt_text,
                "prompt_token_ids": list(result.prompt_token_ids),
                "max_new_tokens": contract.CASE.max_new_tokens,
                "generated_token_ids": list(
                    result.token_result.generated_token_ids
                ),
                "raw_byte_hex": [event.raw_bytes.hex() for event in result.events],
                "text_deltas": [event.text_delta for event in result.events],
                "generated_text": result.generated_text,
            },
            "request_event_counts": dict(campaign.request_event_counts),
            "ready_fd_baseline": campaign.ready_fd_baseline,
            "close": campaign.close_receipt.as_dict(),
            "repeated_close_same_receipt": campaign.repeated_close_same_receipt,
            "post_close_use_rejected": campaign.post_close_rejected,
            "historical_full_cap_binding": {
                "role": "HISTORICAL_FULL_CAP_PRIOR_BYTES",
                "raw_sha256": contract.M51_RECEIPT_SHA256,
                "receipt_self_sha256": historical["receipt_self_sha256"],
                "validated": True,
                "session_invokes": historical["total_session_invokes"],
                "rpcmem_allocations": historical["expected_rpcmem_allocations"],
                "current_source_equality_claimed": False,
            },
            "q8_oracle_replayed_prelock": True,
            "q8_oracle_record": asdict(admitted),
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
            "remote_session_directory_cleanup_claimed": False,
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
    historical = os.environ.get(M51_RECEIPT_ENV)
    if not all(type(value) is str and value for value in (
        output,
        snapshot,
        historical,
    )):
        _fail("required environment")
    print(execute_physical_once(output, snapshot, historical))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
