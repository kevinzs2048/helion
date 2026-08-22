"""One-shot physical parent for the packaged I145 application facade."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import tempfile
from typing import Final, NoReturn

from helion._compiler.qualcomm import resident_gpt2_text as text
from test import qualcomm_e2e_m11_i143_owned_bootstrap_physical_board_once as i143
from test import qualcomm_e2e_m11_i144_owned_full_cap_physical_board_once as i144
from test import qualcomm_e2e_m11_i145_application_entry_contract as contract
from test import qualcomm_e2e_m11_i145_application_entry_driver as driver


SCHEMA: Final = "qualcomm-e2e-m11-i145-application-entry-board-once-v1"
STATUS: Final = "I145_APPLICATION_ENTRY_PHYSICAL_PASS_RELEASE_BLOCKED"
PURPOSE: Final = "M11-I145-APPLICATION-ENTRY-W1"
ARM_ENV: Final = "HELION_I145_APPLICATION_ENTRY_BOARD"
OUTPUT_ENV: Final = "HELION_I145_APPLICATION_ENTRY_OUTPUT"
SNAPSHOT_ENV: Final = i143.SNAPSHOT_ENV
M56_RECEIPT_ENV: Final = "HELION_I145_M56_RECEIPT"
RECEIPT_BASENAME: Final = "i145_application_entry_board_receipt.json"
EVENT_COUNTS: Final = {
    "buffer_alloc": 100,
    "buffer_copy_d2h": 1,
    "buffer_copy_h2d": 12,
    "buffer_release": 100,
    "invoke_resident": 99,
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
RESIDENT_CLOSE_STATS_FIELDS: Final = i144.RESIDENT_CLOSE_STATS_FIELDS
M56_BINDING_FIELDS: Final = {
    "raw_sha256", "receipt_self_sha256", "current_source_equality_validated",
    "fresh_full_cap_current_source", "session_invokes", "rpcmem_allocations",
}
RECEIPT_FIELDS: Final = {
    "schema", "status", "purpose", "contract_id", "qualification_scope",
    "physical_board_executed", "release_blocked", "qualification_authorized",
    "public_facade_physical_executed", "cli_physical_executed",
    "cli_contract_source_sealed", "remote_session_directory_cleanup_claimed",
    "public_module", "public_factory", "application_contract_id",
    "underlying_bootstrap_module", "underlying_bootstrap_factory",
    "runner_argument_omitted", "exact_default_runner_type",
    "counters_disabled", "runner_owned_by_engine", "board_resident_session",
    "engine_closed", "text_request", "request_event_counts",
    "ready_fd_baseline", "close", "repeated_close_same_receipt",
    "post_close_use_rejected", "m56_full_cap_binding",
    "source_checkpoint_count", "source_files", "tokenizer", "git_tip",
    "board_identity_sha256", "resident_build_id", "resident_so_sha256",
    "runner_bin_sha256", "board_lock_acquire_count", "board_lock_released",
    "board_lock_token_sha256", "receipt_domain_sha256",
    "receipt_self_sha256",
}
SOURCE_FILES: Final = tuple(dict.fromkeys(i144.SOURCE_FILES + (
    "helion/qualcomm_gpt2.py",
    "helion/qualcomm_gpt2_cli.py",
    "test/qualcomm_e2e_m11_i145_application_entry_contract.py",
    "test/qualcomm_e2e_m11_i145_application_entry_driver.py",
    "test/qualcomm_e2e_m11_i145_application_entry_physical_board_once.py",
    "test/test_qualcomm_hexagon_e2e_m11_i145_public_application_api.py",
    "test/test_qualcomm_hexagon_e2e_m11_i145_application_cli.py",
    "test/test_qualcomm_hexagon_e2e_m11_i145_application_entry_driver.py",
    (
        "test/test_qualcomm_hexagon_e2e_m11_i145_application_entry_"
        "physical_board_once.py"
    ),
    "test/test_qualcomm_hexagon_e2e_m11_i145_source_seal.py",
)))


class I145PhysicalParentError(RuntimeError):
    pass


def _fail(reason: str) -> NoReturn:
    raise I145PhysicalParentError(
        f"i145 application entry physical parent refused: {reason}"
    ) from None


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


def validate_m56_receipt(path: Path, repo: Path) -> dict[str, object]:
    if not path.is_absolute() or not path.is_file() or path.is_symlink():
        _fail("M56 receipt path")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != contract.M56_RECEIPT_SHA256:
        _fail("M56 raw SHA-256")
    value = json.loads(raw)
    current = {
        name: hashlib.sha256((repo / name).read_bytes()).hexdigest()
        for name in i144.SOURCE_FILES
    }
    if (
        not i144.validate_receipt(value)
        or value["receipt_self_sha256"] != contract.M56_RECEIPT_SELF_SHA256
        or value["qualification_scope"] != "FRESH_FULL_CAP_CURRENT_SOURCE"
        or value["complete_board_text_e2e"] is not True
        or value["text_request"]["generated_token_ids"][:1] != [198]
        or value["text_request"]["raw_byte_hex"][:1] != ["0a"]
        or value["source_files"] != current
    ):
        _fail("M56 current-source validation")
    return value


@dataclass(frozen=True, slots=True)
class I145PhysicalParentSkeleton:
    schema: str
    contract_id: str
    public_module: str
    public_factory: str
    source_sha256s: tuple[tuple[str, str], ...]
    physical_board_executed: bool
    review_required_before_arm: bool


def build_parent_skeleton(repo: Path) -> I145PhysicalParentSkeleton:
    if not repo.is_absolute() or not repo.is_dir() or repo.is_symlink():
        _fail("repository path")
    value = I145PhysicalParentSkeleton(
        schema=SCHEMA,
        contract_id=contract.CONTRACT_ID,
        public_module=contract.PUBLIC_MODULE,
        public_factory=contract.PUBLIC_FACTORY,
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
            type(value) is I145PhysicalParentSkeleton
            and value.schema == SCHEMA
            and value.contract_id == contract.CONTRACT_ID
            and value.public_module == "helion.qualcomm_gpt2"
            and value.public_factory == contract.PUBLIC_FACTORY
            and tuple(name for name, _digest in value.source_sha256s)
            == SOURCE_FILES
            and len(value.source_sha256s) == 111
            and all(_is_sha256(digest) for _name, digest in value.source_sha256s)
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
    fd, temporary = tempfile.mkstemp(prefix=".i145_app_", dir=directory)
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
        Path(temporary).unlink(missing_ok=True)


def _seal_receipt(value: dict[str, object]) -> dict[str, object]:
    if value.get("receipt_domain_sha256") or value.get("receipt_self_sha256"):
        _fail("nonempty receipt seal")
    sealed = dict(value)
    sealed["receipt_domain_sha256"] = hashlib.sha256(
        b"helion.qualcomm.e2e.m11.i145.app.receipt.domain.v1\0"
        + _canonical(value)
    ).hexdigest()
    sealed["receipt_self_sha256"] = hashlib.sha256(
        b"helion.qualcomm.e2e.m11.i145.app.receipt.self.v1\0"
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
        request = value["text_request"]
        close = value["close"]
        stats = close["resident_session_close_stats"]
        m56 = value["m56_full_cap_binding"]
        return bool(
            set(value) == RECEIPT_FIELDS
            and value["schema"] == SCHEMA
            and value["status"] == STATUS
            and value["purpose"] == PURPOSE
            and value["contract_id"] == contract.CONTRACT_ID
            and value["qualification_scope"] == contract.QUALIFICATION_SCOPE
            and value["physical_board_executed"] is True
            and value["release_blocked"] is True
            and value["qualification_authorized"] is False
            and value["public_facade_physical_executed"] is True
            and value["cli_physical_executed"] is False
            and value["cli_contract_source_sealed"] is True
            and value["remote_session_directory_cleanup_claimed"] is False
            and value["public_module"] == contract.PUBLIC_MODULE
            and value["public_factory"] == contract.PUBLIC_FACTORY
            and value["application_contract_id"]
            == "helion.qualcomm.gpt2_application_api.v1"
            and value["underlying_bootstrap_module"]
            == contract.i143.BOOTSTRAP_MODULE
            and value["underlying_bootstrap_factory"]
            == contract.i143.BOOTSTRAP_FACTORY_SYMBOL
            and value["runner_argument_omitted"] is True
            and value["exact_default_runner_type"] is True
            and value["counters_disabled"] is True
            and value["runner_owned_by_engine"] is True
            and value["board_resident_session"] is True
            and value["engine_closed"] is True
            and request == {
                "prompt": contract.CASE.prompt,
                "prompt_token_ids": list(contract.CASE.prompt_token_ids),
                "max_new_tokens": 1,
                "generated_token_ids": [198],
                "raw_byte_hex": ["0a"],
                "text_deltas": ["\n"],
                "generated_text": "\n",
            }
            and value["request_event_counts"] == EVENT_COUNTS
            and set(close) == CLOSE_FIELDS
            and set(stats) == RESIDENT_CLOSE_STATS_FIELDS
            and stats["op"] == "close"
            and stats["status"] == "closed"
            and stats["request_id"] == 385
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
            and stats["invoke_ok"] == 99
            and stats["invoke_fail"] == 0
            and stats["rpcmem_alloc"] == stats["rpcmem_free"] == 104
            and stats["domain_open"] == stats["domain_close"] == 1
            and stats["fd_count"] == value["ready_fd_baseline"] == 7
            and close["cleanup_succeeded"] is True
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
            and set(m56) == M56_BINDING_FIELDS
            and m56["raw_sha256"] == contract.M56_RECEIPT_SHA256
            and m56["receipt_self_sha256"] == contract.M56_RECEIPT_SELF_SHA256
            and m56["current_source_equality_validated"] is True
            and m56["fresh_full_cap_current_source"] is True
            and m56["session_invokes"] == 1_914
            and m56["rpcmem_allocations"] == 1_919
            and value["source_checkpoint_count"] == 3
            and set(value["source_files"]) == set(SOURCE_FILES)
            and len(value["source_files"]) == 111
            and all(_is_sha256(item) for item in value["source_files"].values())
            and value["board_lock_acquire_count"] == 1
            and value["board_lock_released"] is True
            and _is_sha256(value["board_lock_token_sha256"])
            and _is_sha256(value["board_identity_sha256"])
            and _is_sha256(value["resident_so_sha256"])
            and _is_sha256(value["runner_bin_sha256"])
            and value["tokenizer"] == {
                "model_id": text.GPT2_TEXT_MODEL_ID,
                "revision": text.GPT2_TEXT_MODEL_REVISION,
                "asset_sha256": dict(text.GPT2_TEXT_ASSET_SHA256),
            }
            and type(value["resident_build_id"]) is str
            and bool(value["resident_build_id"])
            and type(value["git_tip"]) is str
            and len(value["git_tip"]) == 40
            and set(value["git_tip"]) <= set("0123456789abcdef")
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
            b"helion.qualcomm.e2e.m11.i145.app.receipt.domain.v1\0"
            + _canonical(unsigned)
        ).hexdigest()
        with_domain = dict(unsigned)
        with_domain["receipt_domain_sha256"] = expected_domain
        expected_self = hashlib.sha256(
            b"helion.qualcomm.e2e.m11.i145.app.receipt.self.v1\0"
            + _canonical(with_domain)
        ).hexdigest()
        return domain == expected_domain and self_digest == expected_self
    except BaseException:
        return False


def execute_physical_once(
    output_directory: str,
    snapshot_directory: str,
    m56_receipt_path: str,
) -> Path:
    output = _preflight_output(output_directory)
    snapshot = Path(snapshot_directory)
    repo = Path(__file__).resolve().parents[1]
    source_hashes = _source_hashes(repo)
    m56_path = Path(m56_receipt_path)
    m56 = validate_m56_receipt(m56_path, repo)
    tokenizer_hashes = i143.i141.i140.base.i135_parent.i133_parent._tokenizer_hashes(
        snapshot
    )
    if tokenizer_hashes != dict(text.GPT2_TEXT_ASSET_SHA256):
        _fail("tokenizer assets")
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

    host_base = i143.i141.i140.base.i135_parent
    cfg = DeviceConfig.from_env()
    cross = hx.CrossToolchain.from_env()
    ndk = hr.NdkToolchain.from_env()
    lock_module = host_base.r0._load_lock_module()
    cache_capacity = os.environ.get("HELION_HEXAGON_WEIGHT_CACHE_BYTES")
    try:
        cache_capacity_value = int(cache_capacity or "")
    except ValueError:
        _fail("weight-cache environment")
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
        or cache_capacity_value != host_base.engineering.WEIGHT_CACHE_BYTES
    ):
        _fail("physical toolchain preflight")

    def checkpoint() -> None:
        if (
            _source_hashes(repo) != source_hashes
            or host_base.i133_parent._tokenizer_hashes(snapshot)
            != tokenizer_hashes
            or hashlib.sha256(m56_path.read_bytes()).hexdigest()
            != contract.M56_RECEIPT_SHA256
        ):
            _fail("source/tokenizer/M56 checkpoint")

    lease = None
    try:
        checkpoint()
        if lock_module.LOCK_PATH.exists():
            _fail("preexisting lock")
        lease = lock_module.acquire(
            holder="A",
            purpose=PURPOSE,
            measurement_kind="correctness",
            git_tip=git_tip,
        )

        def validate_lease() -> None:
            if (
                type(lease) is not dict
                or lease.get("holder") != "A"
                or lease.get("purpose") != PURPOSE
                or lease.get("measurement_kind") != "correctness"
                or lease.get("git_tip") != git_tip
                or lease.get("pid") != os.getpid()
                or type(lease.get("token")) is not str
                or not lease["token"]
            ):
                _fail("board lease")

        validate_lease()
        board_identity = host_base.i126_actual._read_board_identity(cfg)
        campaign = driver.run_i145_application_entry_campaign(snapshot)
        validate_lease()
        checkpoint()
        token_sha = hashlib.sha256(lease["token"].encode()).hexdigest()
        lock_module.release(holder="A", token=lease["token"])
        lease = None
        checkpoint()
        if lock_module.LOCK_PATH.exists():
            _fail("board lock release")
        result = campaign.result
        receipt = _seal_receipt({
            "schema": SCHEMA,
            "status": STATUS,
            "purpose": PURPOSE,
            "contract_id": contract.CONTRACT_ID,
            "qualification_scope": contract.QUALIFICATION_SCOPE,
            "physical_board_executed": True,
            "release_blocked": True,
            "qualification_authorized": False,
            "public_facade_physical_executed": True,
            "cli_physical_executed": False,
            "cli_contract_source_sealed": True,
            "remote_session_directory_cleanup_claimed": False,
            "public_module": campaign.public_module,
            "public_factory": campaign.public_factory,
            "application_contract_id": campaign.application_contract_id,
            "underlying_bootstrap_module": contract.i143.BOOTSTRAP_MODULE,
            "underlying_bootstrap_factory": contract.i143.BOOTSTRAP_FACTORY_SYMBOL,
            "runner_argument_omitted": True,
            "exact_default_runner_type": campaign.exact_default_runner_type,
            "counters_disabled": campaign.counters_disabled,
            "runner_owned_by_engine": campaign.runner_owned_by_engine,
            "board_resident_session": campaign.board_resident_session,
            "engine_closed": campaign.engine_closed,
            "text_request": {
                "prompt": result.prompt_text,
                "prompt_token_ids": list(result.prompt_token_ids),
                "max_new_tokens": 1,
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
            "m56_full_cap_binding": {
                "raw_sha256": contract.M56_RECEIPT_SHA256,
                "receipt_self_sha256": contract.M56_RECEIPT_SELF_SHA256,
                "current_source_equality_validated": True,
                "fresh_full_cap_current_source": True,
                "session_invokes": m56["request_event_counts"]["invoke_resident"],
                "rpcmem_allocations": m56["close"][
                    "resident_session_close_stats"
                ]["rpcmem_alloc"],
            },
            "source_checkpoint_count": 3,
            "source_files": source_hashes,
            "tokenizer": {
                "model_id": text.GPT2_TEXT_MODEL_ID,
                "revision": text.GPT2_TEXT_MODEL_REVISION,
                "asset_sha256": tokenizer_hashes,
            },
            "git_tip": git_tip,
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
    m56 = os.environ.get(M56_RECEIPT_ENV)
    if not all(type(value) is str and value for value in (output, snapshot, m56)):
        _fail("required environment")
    print(execute_physical_once(output, snapshot, m56))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
