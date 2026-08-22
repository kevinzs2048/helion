"""Dormant one-shot I126-R1O physical correctness deployment parent."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import tempfile
from typing import Any, Final, NoReturn

from test import qualcomm_e2e_m11_i115_r1e_actual_same_run_binder as i115
from test import qualcomm_e2e_m11_i121_r1j_actual_binder as identity_binder
from test import (
    qualcomm_e2e_m11_i121_r1j_formal_full15_numeric_board_driver as lock_contract,
)
from test import qualcomm_e2e_m11_i121_r1j_ready_fd_baseline_recovery as recovery
from test import qualcomm_e2e_m11_i123_r1l_actual_deployment_parent as i123_deploy
from test import qualcomm_e2e_m11_i124_r1m_actual_parent as i124_actual
from test import (
    qualcomm_e2e_m11_i126_r1o_formal_token_only_board_driver as formal,
)
from test import qualcomm_e2e_m11_r0_canonical_prefix_board_driver as r0


SCHEMA: Final = "qualcomm-e2e-m11-i126-r1o-actual-deployment-v1"
PURPOSE: Final = formal.PURPOSE
LIVE_ENV: Final = "HELION_I126_FORMAL_BOARD"
PRIVATE_DIRECTORY_ENV: Final = "HELION_I126_PRIVATE_DIRECTORY"
SOURCE_SEAL_DIGEST_ENV: Final = "HELION_I126_SOURCE_SEAL_SHA256"
ADB_PATH: Final = "/home/kevin/aosp/prebuilts/runtime/adb"
SDK_PATH: Final = "/home/kevin/hexagon/HEXAGON_SDK/Hexagon_SDK/6.5.0.0"
NDK_PATH: Final = "/home/kevin/android-ndk-r27c"
REMOTE_DIRECTORY: Final = "/data/local/tmp/helion"
WEIGHT_CACHE_BYTES: Final = 134_217_728
ARCHIVE_BASENAME: Final = "m11_i126_r1o_token_only_board_archive.json"
RECEIPT_BASENAME: Final = "m11_i126_r1o_token_only_board_receipt.json"
FAILURE_BASENAME: Final = "m11_i126_r1o_consumed_failure_receipt.json"
SEAL_PATH: Final = Path(__file__).with_name(
    "qualcomm_e2e_m11_i126_r1o_source_seal.json"
)

I124_DIRECTORY: Final = Path(
    "/home/kevin/.helion/qualcomm-e2e-m11-i124-r1m-resident-lm-head"
)
I124_ARCHIVE_PATH: Final = I124_DIRECTORY / (
    "m11_i124_r1m_resident_lm_head_board_archive.json"
)
I124_RECEIPT_PATH: Final = I124_DIRECTORY / (
    "m11_i124_r1m_formal_board_receipt.json"
)
I125_DIRECTORY: Final = Path(
    "/home/kevin/.helion/"
    "qualcomm-e2e-m11-i125-r1n-fb10-74-current-i124-n5-infrafix3"
)
I125_CAMPAIGN_PATH: Final = I125_DIRECTORY / "i125_fb10_74_n5_campaign.json"
I125_RECEIPT_PATH: Final = I125_DIRECTORY / "i125_fb10_74_n5_final_receipt.json"
I124_UNARMED_SEAL_PATH: Final = Path(__file__).with_name(
    "qualcomm_e2e_m11_i124_r1m_source_seal.json"
)
I125_UNARMED_SEAL_PATH: Final = Path(__file__).with_name(
    "qualcomm_e2e_m11_i125_r1n_source_seal.json"
)

I124_ARCHIVE_SHA256: Final = (
    "e75a58a02ad32285900cf59d35d89ac4393917518ae09e781282af06bcea3a82"
)
I124_RECEIPT_FILE_SHA256: Final = (
    "acd24cf582b188a0e605dc93dd8fecd7c389fd6f06dc28d9aa3f6321682f5bd5"
)
I124_RECEIPT_SELF_SHA256: Final = (
    "d380ebb2895d5d6dce8f5f8d61dcb98f4cabb09006dc85d32b168835eaf1a332"
)
I125_CAMPAIGN_SHA256: Final = (
    "2102c1352015a604357b2ef2705f31a3490a12f784092ac1826dce3c0ca4e951"
)
I125_RECEIPT_FILE_SHA256: Final = (
    "93fae35b39a6cc239b0f2b9b0f8ef301cef63b9dc3cf20b5135494816a7d5ea8"
)
I125_RECEIPT_SELF_SHA256: Final = (
    "cce84dae36f1c83c72c38190e8c346a31dc88be645ab59dd36000431cae722d8"
)
I125_RECEIPT_DOMAIN_SHA256: Final = (
    "682ff014d3c4bd9c074345d7ba8514f942513cffaab22e37bed2a87804d9e24c"
)
I124_UNARMED_SEAL_SHA256: Final = (
    "a845881237fd06ea973df21f3b730909bc9447fb9cc2309e3f346d926d9a5e51"
)
I125_UNARMED_SEAL_SHA256: Final = (
    "8450a72f9506b9f70fd73b5778bd9070560ac489bee2aa4174a5c0935c7062d1"
)
REFUSAL: Final = "i126 r1o actual deployment refused"


class ActualI126DeploymentError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class BoardLockBinding:
    ledger_token_sha256: str
    started_utc: str
    ended_utc: str
    acquire_line_sha256: str
    release_line_sha256: str


@dataclass(frozen=True, slots=True)
class SanitizedI126Receipt:
    schema: str
    status: str
    purpose: str
    source_seal_sha256: str
    board_identity_sha256: str
    resident_so_sha256: str
    resident_build_id: str
    runner_bin_sha256: str
    runtime_identity_sha256: str
    execution_identity_sha256: str
    ledger_token_sha256: str
    ledger_acquire_line_sha256: str
    ledger_release_line_sha256: str
    i124_archive_sha256: str
    i124_receipt_file_sha256: str
    i125_campaign_sha256: str
    i125_receipt_file_sha256: str
    invoke_ok: int
    invoke_fail: int
    rpcmem_alloc: int
    rpcmem_free: int
    ready_fd_count: int
    close_fd_count: int
    fd_leak_delta: int
    transformer_step_count: int
    total_invoke_count: int
    mode530_invoke_count: int
    mode531_invoke_count: int
    mode532_invoke_count: int
    resident_append_count: int
    token_materialization_count: int
    token_d2h_event_count: int
    token_d2h_byte_count: int
    terminal_hidden_materialization_count: int
    full_logits_materialization_count: int
    host_hidden_ingress_count: int
    generated_tokens_exact: bool
    measured_route_verified: bool
    complete_board_e2e: bool
    performance_gate_met: bool
    release_authorized: bool
    release_blocked: bool
    archive_sha256: str
    receipt_domain_sha256: str
    receipt_self_sha256: str


@dataclass(frozen=True, slots=True)
class PublishedI126Artifacts:
    archive_sha256: str
    receipt_file_sha256: str
    receipt_self_sha256: str
    receipt_domain_sha256: str


def _fail() -> NoReturn:
    raise ActualI126DeploymentError(REFUSAL) from None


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


def _is_sha(value: object) -> bool:
    return bool(
        type(value) is str
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_frozen_authorities() -> dict[str, str]:
    """Bind exact I124 correctness and I125 PASS artifacts without mutation."""

    try:
        expected = {
            I124_ARCHIVE_PATH: I124_ARCHIVE_SHA256,
            I124_RECEIPT_PATH: I124_RECEIPT_FILE_SHA256,
            I125_CAMPAIGN_PATH: I125_CAMPAIGN_SHA256,
            I125_RECEIPT_PATH: I125_RECEIPT_FILE_SHA256,
            I124_UNARMED_SEAL_PATH: I124_UNARMED_SEAL_SHA256,
            I125_UNARMED_SEAL_PATH: I125_UNARMED_SEAL_SHA256,
        }
        if any(
            not path.is_file() or _sha_file(path) != digest
            for path, digest in expected.items()
        ):
            _fail()
        i124 = json.loads(I124_RECEIPT_PATH.read_bytes())
        campaign = json.loads(I125_CAMPAIGN_PATH.read_bytes())
        i125 = json.loads(I125_RECEIPT_PATH.read_bytes())
        if (
            i124.get("status")
            != "RESIDENT_LM_HEAD_593_WITHIN_F_B7_RELEASE_BLOCKED"
            or i124.get("complete_board_e2e") is not True
            or i124.get("release_blocked") is not True
            or i124.get("receipt_sha256") != I124_RECEIPT_SELF_SHA256
            or campaign.get("status") != "FB10_74_CURRENT_I124_N5_PASS"
            or campaign.get("performance_gate_met") is not True
            or i125.get("status") != "FB10_74_CURRENT_I124_N5_PASS"
            or i125.get("performance_gate_met") is not True
            or i125.get("qualification_authorized") is not True
            or i125.get("complete_board_e2e") is not True
            or i125.get("receipt_self_sha256") != I125_RECEIPT_SELF_SHA256
            or i125.get("domain_sha256") != I125_RECEIPT_DOMAIN_SHA256
        ):
            _fail()
        return {
            "i124_archive_sha256": I124_ARCHIVE_SHA256,
            "i124_receipt_file_sha256": I124_RECEIPT_FILE_SHA256,
            "i125_campaign_sha256": I125_CAMPAIGN_SHA256,
            "i125_receipt_file_sha256": I125_RECEIPT_FILE_SHA256,
            "i124_unarmed_source_seal_sha256": I124_UNARMED_SEAL_SHA256,
            "i125_unarmed_source_seal_sha256": I125_UNARMED_SEAL_SHA256,
        }
    except ActualI126DeploymentError:
        raise
    except BaseException:
        _fail()


def verify_source_seal(
    *, require_authorized: bool, expected_digest: object = None
) -> tuple[dict[str, object], str]:
    try:
        raw = SEAL_PATH.read_bytes()
        seal = json.loads(raw)
        digest = hashlib.sha256(raw).hexdigest()
        from test import qualcomm_e2e_m11_i126_r1o_source_seal_generator as generator

        audit = generator.audit_local_import_closure()
        expected_keys = {
            "schema",
            "purpose",
            "board_run_authorized",
            "expected_total_invokes",
            "expected_mode530_invokes",
            "expected_mode531_invokes",
            "expected_mode532_invokes",
            "expected_resident_appends",
            "expected_token_materializations",
            "expected_token_d2h_events",
            "expected_token_d2h_bytes",
            "expected_terminal_hidden_materializations",
            "expected_full_logits_materializations",
            "expected_host_hidden_ingress_count",
            "i124_unarmed_source_seal_sha256",
            "i125_unarmed_source_seal_sha256",
            "i124_physical_archive_sha256",
            "i124_physical_receipt_file_sha256",
            "i125_campaign_sha256",
            "i125_receipt_file_sha256",
            "i125_receipt_self_sha256",
            "i125_receipt_domain_sha256",
            "complete_board_e2e_target",
            "performance_gate_met",
            "release_blocked",
            "seal_self_excluded",
            "source_set_policy",
            "local_import_reachable_count",
            "local_import_edge_count",
            "local_import_missing_count",
            "credential_scan_forbidden_hits",
            "files",
        }
        if (
            type(seal) is not dict
            or _canonical(seal) != raw
            or set(seal) != expected_keys
            or seal.get("schema")
            != "helion.qualcomm.e2e_m11.i126.r1o_source_seal.v1"
            or seal.get("purpose") != PURPOSE
            or seal.get("expected_total_invokes") != 5_868
            or seal.get("expected_mode530_invokes") != 22
            or seal.get("expected_mode531_invokes") != 0
            or seal.get("expected_mode532_invokes") != 16
            or seal.get("expected_resident_appends") != 528
            or seal.get("expected_token_materializations") != 16
            or seal.get("expected_token_d2h_events") != 16
            or seal.get("expected_token_d2h_bytes") != 64
            or seal.get("expected_terminal_hidden_materializations") != 0
            or seal.get("expected_full_logits_materializations") != 0
            or seal.get("expected_host_hidden_ingress_count") != 0
            or seal.get("complete_board_e2e_target") is not True
            or seal.get("performance_gate_met") is not True
            or seal.get("release_blocked") is not True
            or seal.get("seal_self_excluded") is not True
            or seal.get("i124_unarmed_source_seal_sha256")
            != I124_UNARMED_SEAL_SHA256
            or seal.get("i125_unarmed_source_seal_sha256")
            != I125_UNARMED_SEAL_SHA256
            or seal.get("i124_physical_archive_sha256") != I124_ARCHIVE_SHA256
            or seal.get("i124_physical_receipt_file_sha256")
            != I124_RECEIPT_FILE_SHA256
            or seal.get("i125_campaign_sha256") != I125_CAMPAIGN_SHA256
            or seal.get("i125_receipt_file_sha256")
            != I125_RECEIPT_FILE_SHA256
            or seal.get("i125_receipt_self_sha256")
            != I125_RECEIPT_SELF_SHA256
            or seal.get("i125_receipt_domain_sha256")
            != I125_RECEIPT_DOMAIN_SHA256
            or seal.get("source_set_policy")
            != "I126_ROOTS_TRANSITIVE_LOCAL_IMPORT_AST_BFS_PLUS_EXACT_RUNTIME_FILES"
            or seal.get("local_import_reachable_count")
            != len(audit["reachable"])
            or seal.get("local_import_edge_count") != audit["edges"]
            or seal.get("local_import_missing_count") != 0
            or seal.get("credential_scan_forbidden_hits") != 0
            or audit["missing"]
            or type(seal.get("files")) is not dict
            or set(seal["files"]) != generator.required_logical_paths()
            or (
                require_authorized
                and (
                    seal.get("board_run_authorized") is not True
                    or expected_digest != digest
                )
            )
            or (
                not require_authorized
                and seal.get("board_run_authorized") is not False
            )
        ):
            _fail()
        root = Path(__file__).resolve().parents[1]
        for logical, expected in seal["files"].items():
            namespace, relative = logical.split(":", 1)
            path = Path(relative)
            if (
                namespace != "repo"
                or path.is_absolute()
                or ".." in path.parts
                or not _is_sha(expected)
                or _sha_file(root / path) != expected
            ):
                _fail()
        return seal, digest
    except ActualI126DeploymentError:
        raise
    except BaseException:
        _fail()


def _preflight_private_directory(value: str) -> Path:
    path = Path(value)
    if (
        not path.is_absolute()
        or not path.is_dir()
        or path.is_symlink()
        or path.stat().st_uid != os.getuid()
        or stat.S_IMODE(path.stat().st_mode) != 0o700
        or any(path.iterdir())
    ):
        _fail()
    return path


def _validate_board_identity_values(
    product_model: str, board_platform: str, machine: str
) -> str:
    identity = {
        "product_model": product_model.strip(),
        "board_platform": board_platform.strip(),
        "machine": machine.strip(),
    }
    if identity != {
        "product_model": "RhinoPi-X1",
        "board_platform": "kalama",
        "machine": "aarch64",
    }:
        _fail()
    return hashlib.sha256(_canonical(identity)).hexdigest()


def _read_board_identity(cfg: object) -> str:
    values = []
    for command in (
        ("getprop", "ro.product.model"),
        ("getprop", "ro.board.platform"),
        ("uname", "-m"),
    ):
        completed = subprocess.run(
            [cfg.adb, "-s", cfg.device, "shell", *command],
            capture_output=True,
            text=True,
            check=True,
        )
        values.append(completed.stdout.strip())
    return _validate_board_identity_values(*values)


def _bind_board_lock_lines(
    acquire_raw: bytes,
    release_raw: bytes,
    *,
    expected_pid: int,
    expected_git_tip: str,
) -> BoardLockBinding:
    try:
        acquire = json.loads(acquire_raw)
        release = json.loads(release_raw)
        acquire_canonical = json.dumps(
            acquire, ensure_ascii=True, allow_nan=False, separators=(",", ":")
        ).encode("ascii") + b"\n"
        release_canonical = json.dumps(
            release, ensure_ascii=True, allow_nan=False, separators=(",", ":")
        ).encode("ascii") + b"\n"
        if (
            acquire_canonical != acquire_raw
            or release_canonical != release_raw
            or tuple(acquire) != lock_contract.LEDGER_FIELDS
            or tuple(release) != lock_contract.LEDGER_FIELDS
            or acquire["event"] != "ACQUIRE"
            or release["event"] != "RELEASE"
            or acquire["end_ts"] is not None
            or type(release["end_ts"]) is not str
            or any(
                acquire[name] != release[name]
                for name in lock_contract.LEDGER_FIELDS
                if name not in ("event", "end_ts")
            )
            or acquire["board_device"] != lock_contract.BOARD_DEVICE
            or acquire["holder"] != "A"
            or acquire["purpose"] != PURPOSE
            or acquire["measurement_kind"] != "correctness"
            or acquire["pid"] != expected_pid
            or acquire["git_tip"] != expected_git_tip
            or type(acquire["token"]) is not str
            or not acquire["token"]
            or release["end_ts"] <= acquire["start_ts"]
        ):
            _fail()
        return BoardLockBinding(
            hashlib.sha256(acquire["token"].encode()).hexdigest(),
            acquire["start_ts"],
            release["end_ts"],
            hashlib.sha256(acquire_raw).hexdigest(),
            hashlib.sha256(release_raw).hexdigest(),
        )
    except ActualI126DeploymentError:
        raise
    except BaseException:
        _fail()


def _build_receipt(
    *,
    archive: bytearray,
    source_seal_sha256: str,
    board_identity_sha256: str,
    artifact_identity: dict[str, object],
    runtime_identity_sha256: str,
    execution_identity_sha256: str,
    lock: BoardLockBinding,
    close: i124_actual.I124CloseOutcome,
) -> SanitizedI126Receipt:
    binding = close.binding
    unsigned = SanitizedI126Receipt(
        schema=SCHEMA,
        status=formal.STATUS_PASS,
        purpose=PURPOSE,
        source_seal_sha256=source_seal_sha256,
        board_identity_sha256=board_identity_sha256,
        resident_so_sha256=artifact_identity["resident_so_sha256"],
        resident_build_id=artifact_identity["resident_build_id"],
        runner_bin_sha256=artifact_identity["runner_bin_sha256"],
        runtime_identity_sha256=runtime_identity_sha256,
        execution_identity_sha256=execution_identity_sha256,
        ledger_token_sha256=lock.ledger_token_sha256,
        ledger_acquire_line_sha256=lock.acquire_line_sha256,
        ledger_release_line_sha256=lock.release_line_sha256,
        i124_archive_sha256=I124_ARCHIVE_SHA256,
        i124_receipt_file_sha256=I124_RECEIPT_FILE_SHA256,
        i125_campaign_sha256=I125_CAMPAIGN_SHA256,
        i125_receipt_file_sha256=I125_RECEIPT_FILE_SHA256,
        invoke_ok=5_868,
        invoke_fail=0,
        rpcmem_alloc=binding.rpcmem_alloc,
        rpcmem_free=binding.rpcmem_free,
        ready_fd_count=binding.ready_fd_baseline,
        close_fd_count=binding.close_fd_count,
        fd_leak_delta=binding.verified_fd_leak_delta,
        transformer_step_count=22,
        total_invoke_count=5_868,
        mode530_invoke_count=22,
        mode531_invoke_count=0,
        mode532_invoke_count=16,
        resident_append_count=528,
        token_materialization_count=16,
        token_d2h_event_count=16,
        token_d2h_byte_count=64,
        terminal_hidden_materialization_count=0,
        full_logits_materialization_count=0,
        host_hidden_ingress_count=0,
        generated_tokens_exact=True,
        measured_route_verified=True,
        complete_board_e2e=True,
        performance_gate_met=True,
        release_authorized=False,
        release_blocked=True,
        archive_sha256=hashlib.sha256(archive).hexdigest(),
        receipt_domain_sha256="",
        receipt_self_sha256="",
    )
    domain = hashlib.sha256(
        b"helion.qualcomm.e2e.m11.i126.receipt.domain.v1\x00"
        + _canonical(asdict(unsigned))
    ).hexdigest()
    with_domain = replace(unsigned, receipt_domain_sha256=domain)
    self_sha = hashlib.sha256(
        b"helion.qualcomm.e2e.m11.i126.receipt.self.v1\x00"
        + _canonical(asdict(with_domain))
    ).hexdigest()
    return replace(with_domain, receipt_self_sha256=self_sha)


def validate_receipt(value: object, archive: object) -> bool:
    try:
        if type(value) is not SanitizedI126Receipt or type(archive) is not bytearray:
            return False
        unsigned = replace(
            value, receipt_domain_sha256="", receipt_self_sha256=""
        )
        domain = hashlib.sha256(
            b"helion.qualcomm.e2e.m11.i126.receipt.domain.v1\x00"
            + _canonical(asdict(unsigned))
        ).hexdigest()
        with_domain = replace(
            value, receipt_domain_sha256=domain, receipt_self_sha256=""
        )
        self_sha = hashlib.sha256(
            b"helion.qualcomm.e2e.m11.i126.receipt.self.v1\x00"
            + _canonical(asdict(with_domain))
        ).hexdigest()
        return bool(
            value.schema == SCHEMA
            and value.status == formal.STATUS_PASS
            and value.purpose == PURPOSE
            and all(
                _is_sha(getattr(value, name))
                for name in (
                    "source_seal_sha256",
                    "board_identity_sha256",
                    "resident_so_sha256",
                    "runner_bin_sha256",
                    "runtime_identity_sha256",
                    "execution_identity_sha256",
                    "ledger_token_sha256",
                    "ledger_acquire_line_sha256",
                    "ledger_release_line_sha256",
                    "archive_sha256",
                    "receipt_domain_sha256",
                    "receipt_self_sha256",
                )
            )
            and value.i124_archive_sha256 == I124_ARCHIVE_SHA256
            and value.i124_receipt_file_sha256 == I124_RECEIPT_FILE_SHA256
            and value.i125_campaign_sha256 == I125_CAMPAIGN_SHA256
            and value.i125_receipt_file_sha256 == I125_RECEIPT_FILE_SHA256
            and value.invoke_ok == value.total_invoke_count == 5_868
            and value.invoke_fail == 0
            and value.rpcmem_alloc == value.rpcmem_free
            and value.ready_fd_count == value.close_fd_count
            and value.fd_leak_delta == 0
            and value.transformer_step_count == 22
            and value.mode530_invoke_count == 22
            and value.mode531_invoke_count == 0
            and value.mode532_invoke_count == 16
            and value.resident_append_count == 528
            and value.token_materialization_count == 16
            and value.token_d2h_event_count == 16
            and value.token_d2h_byte_count == 64
            and value.terminal_hidden_materialization_count == 0
            and value.full_logits_materialization_count == 0
            and value.host_hidden_ingress_count == 0
            and value.generated_tokens_exact is True
            and value.measured_route_verified is True
            and value.complete_board_e2e is True
            and value.performance_gate_met is True
            and value.release_authorized is False
            and value.release_blocked is True
            and value.archive_sha256 == hashlib.sha256(archive).hexdigest()
            and value.receipt_domain_sha256 == domain
            and value.receipt_self_sha256 == self_sha
        )
    except BaseException:
        return False


def validate_archive(archive: object) -> bool:
    try:
        if type(archive) is not bytearray or not archive:
            return False
        value = json.loads(archive)
        if type(value) is not dict or _canonical(value) != bytes(archive):
            return False
        execution = value["capture"]["execution"]
        invocations = execution["invocations"]
        inventory = tuple(
            sorted(Counter(item["kernel_id"] for item in invocations).items())
        )
        forbidden_keys = {"fd", "path", "credential", "raw_token"}

        def keys(node: object) -> set[str]:
            if type(node) is dict:
                return set(node) | set().union(*(keys(item) for item in node.values()))
            if type(node) is list:
                return set().union(*(keys(item) for item in node))
            return set()

        return bool(
            value["schema"] == SCHEMA
            and value["status"] == formal.STATUS_PASS
            and value["purpose"] == PURPOSE
            and value["raw_fd_persisted"] is False
            and value["raw_lock_token_persisted"] is False
            and value["filesystem_path_persisted"] is False
            and value["credential_scan_forbidden_hits"] == 0
            and not forbidden_keys.intersection(keys(value))
            and value["release_blocked"] is True
            and value["capture"]["result"]["generated_token_ids"]
            == list(__import__(
                "test.qualcomm_e2e_m11_i111_r1a_"
                "full16_token_sequence_reference_admission",
                fromlist=["EXPECTED_TOKENS"],
            ).EXPECTED_TOKENS)
            and len(invocations) == 5_868
            and inventory == formal.EXPECTED_INVENTORY
            and execution["resident_append_count"] == 528
            and execution["total_materialization_count"] == 16
            and execution["host_hidden_ingress_call_count"] == 0
            and execution["context_live_allocations_after_request"] == 0
            and execution["adb_in_window"] == 0
            and value["capture"]["token"]
            == {
                "token_select_invoke_count": 16,
                "token_materialization_count": 16,
                "token_d2h_event_count": 16,
                "token_d2h_byte_count": 64,
            }
            and value["close"]["binding"]["verified_fd_leak_delta"] == 0
            and value["close"]["binding"]["rpcmem_alloc"]
            == value["close"]["binding"]["rpcmem_free"]
        )
    except BaseException:
        return False


def _atomic_publish_success(
    directory: Path,
    archive: bytearray,
    receipt: SanitizedI126Receipt,
) -> PublishedI126Artifacts:
    if (
        validate_archive(archive) is not True
        or validate_receipt(receipt, archive) is not True
    ):
        _fail()
    receipt_raw = _canonical(asdict(receipt))
    i123_deploy._atomic_publish_single(str(directory), ARCHIVE_BASENAME, bytes(archive))
    i123_deploy._atomic_publish_single(str(directory), RECEIPT_BASENAME, receipt_raw)
    for basename in (ARCHIVE_BASENAME, RECEIPT_BASENAME):
        info = (directory / basename).stat()
        if info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != 0o600:
            _fail()
    return PublishedI126Artifacts(
        hashlib.sha256(archive).hexdigest(),
        hashlib.sha256(receipt_raw).hexdigest(),
        receipt.receipt_self_sha256,
        receipt.receipt_domain_sha256,
    )


def _failure_receipt(
    *,
    phase: str,
    source_seal_sha256: str,
    lock: BoardLockBinding | None,
    cleanup_exact: bool,
) -> bytes:
    if phase not in {
        "AUTHORITY",
        "BUILD",
        "ACQUIRE",
        "IDENTITY",
        "SESSION",
        "SAMPLE",
        "CLOSE",
        "RELEASE",
        "PUBLISH",
    }:
        _fail()
    value = {
        "schema": "qualcomm-e2e-m11-i126-r1o-consumed-failure-v1",
        "status": f"ATTEMPT_CONSUMED_{phase}_FAILURE",
        "purpose": PURPOSE,
        "phase": phase,
        "source_seal_sha256": source_seal_sha256,
        "cleanup_exact": cleanup_exact,
        "ledger_token_sha256": None if lock is None else lock.ledger_token_sha256,
        "ledger_acquire_line_sha256": (
            None if lock is None else lock.acquire_line_sha256
        ),
        "ledger_release_line_sha256": (
            None if lock is None else lock.release_line_sha256
        ),
        "raw_fd_persisted": False,
        "raw_lock_token_persisted": False,
        "release_blocked": True,
        "receipt_self_sha256": "",
    }
    value["receipt_self_sha256"] = hashlib.sha256(
        b"helion.qualcomm.e2e.m11.i126.failure.v1\x00" + _canonical(value)
    ).hexdigest()
    return _canonical(value)


def execute_actual(private_directory: str) -> PublishedI126Artifacts:
    phase = "AUTHORITY"
    expected_seal = os.environ.get(SOURCE_SEAL_DIGEST_ENV)
    seal, seal_sha = verify_source_seal(
        require_authorized=True, expected_digest=expected_seal
    )
    authority = verify_frozen_authorities()
    private = _preflight_private_directory(private_directory)
    lock_module = r0._load_lock_module()
    if lock_module.LOCK_PATH.exists():
        _fail()
    if lock_module.LEDGER_PATH.exists() and any(
        line and json.loads(line).get("purpose") == PURPOSE
        for line in lock_module.LEDGER_PATH.read_text().splitlines()
    ):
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
    git_tip = subprocess.run(
        ["git", "-C", str(Path(__file__).resolve().parents[1]), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if (
        git_tip != r0.GIT_TIP
        or cfg.device != lock_contract.BOARD_DEVICE
        or cfg.adb != ADB_PATH
        or cfg.sdk_root != SDK_PATH
        or cfg.remote_dir != REMOTE_DIRECTORY
        or str(cross.sdk_root) != SDK_PATH
        or str(ndk.root) != NDK_PATH
        or cross.dsp_arch != r0.HEXAGON_DSP_ARCH
        or os.environ.get("LC_ALL") != "C.UTF-8"
        or resident_abi.ABI_VERSION != 2
        or hr.RUNNER_PROTOCOL_VERSION != 5
        or resident_abi.RESIDENT_ENTRY_ABI_VERSION != 3
        or RESIDENT_TENSOR_ABI_VERSION != 2
        or int(os.environ.get(
            "HELION_HEXAGON_WEIGHT_CACHE_BYTES", hr.DEFAULT_WEIGHT_CACHE_BYTES
        ))
        != WEIGHT_CACHE_BYTES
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
        "lc_all": "C.UTF-8",
    }
    runtime_sha = hashlib.sha256(
        json.dumps(runtime, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    prepared = r0.rebuild_m10_prelock()
    r0.verify_prepared_unchanged(prepared)
    temp_root = Path(tempfile.mkdtemp(prefix="helion_i126_"))
    temp_root.chmod(0o700)
    ledger_snapshot = None
    ledger_closed = False
    lease: dict[str, object] | None = None
    opened = None
    session_closed = False
    lock_binding = None
    ownership: dict[str, object] = {}
    cleanup_exact = False
    try:
        phase = "BUILD"
        host = r0.HostEnvironment(cfg, cross, ndk, runtime)
        build, runner_build, artifact = r0._build_fresh_artifacts(
            hx, hr, host, temp_root
        )
        if (
            artifact.get("resident_elf_machine") != "QUALCOMM DSP6 Processor"
            or artifact.get("runner_elf_machine") != "AArch64"
            or artifact.get("resident_only") is not True
        ):
            _fail()
        if verify_source_seal(
            require_authorized=True, expected_digest=seal_sha
        ) != (seal, seal_sha):
            _fail()
        phase = "ACQUIRE"
        ledger_snapshot = i115.build_actual_ledger_snapshot()
        lease = lock_module.acquire(
            holder="A",
            purpose=PURPOSE,
            measurement_kind="correctness",
            git_tip=git_tip,
        )
        phase = "IDENTITY"
        board_identity_sha = _read_board_identity(cfg)
        phase = "SESSION"
        recorder = recovery.SessionStageRecorder()

        def validate_lease() -> object:
            if (
                type(lease) is not dict
                or lease.get("purpose") != PURPOSE
                or lease.get("measurement_kind") != "correctness"
                or lease.get("pid") != os.getpid()
            ):
                _fail()
            return lease

        def build_identity(
            ready: dict[str, object],
            telemetry: recovery.RedactedSessionStageTelemetry,
        ) -> dict[str, object]:
            return identity_binder.build_i121_execution_identity(
                source_seal_sha256=seal_sha,
                resident_so_sha256=artifact["resident_so_sha256"],
                resident_build_id=artifact["resident_build_id"],
                runner_bin_sha256=artifact["runner_bin_sha256"],
                ready=ready,
                runtime_identity_sha256=runtime_sha,
                session_stage_telemetry=telemetry,
            )

        opened = i124_actual.open_i124_public_stack(
            build_execution_identity=build_identity,
            source_seal_manifest=seal,
            runtime_identity=runtime,
            validate_lease=validate_lease,
            recorder=recorder,
            hexagon_runner_module=hr,
            session_type=hr.ResidentSession,
            context_type=prepared.m11.MeasuredHexagonDeviceContext,
            delegate_type=HexagonDeviceRunner,
            measured_runner_type=prepared.m11.MeasuredHexagonDeviceRunner,
            cfg=cfg,
            skel_so=build.so_path,
            runner_bin=runner_build.path,
            build_id=build.build_id,
            device_runner_workdir=temp_root / "device_runner",
            ownership=ownership,
        )
        phase = "SAMPLE"
        captured = formal.capture_locked_once(
            prepared.bound_model, opened.measured_runner
        )
        if formal.validate_measured_i126(captured) is not True:
            _fail()
        phase = "CLOSE"
        close = i124_actual.close_and_bind_session(opened.session, opened.ready)
        session_closed = True
        phase = "RELEASE"
        lock_module.release(holder="A", token=lease["token"])
        acquire_raw, release_raw = i115.read_exact_ledger_append(ledger_snapshot)
        lock_binding = _bind_board_lock_lines(
            acquire_raw,
            release_raw,
            expected_pid=os.getpid(),
            expected_git_tip=git_tip,
        )
        i115.close_ledger_snapshot(ledger_snapshot)
        ledger_closed = True
        execution_sha = identity_binder.execution_identity_sha256(
            opened.execution_identity
        )
        archive = bytearray(_canonical({
            "schema": SCHEMA,
            "status": formal.STATUS_PASS,
            "purpose": PURPOSE,
            "source_seal_sha256": seal_sha,
            "authority": authority,
            "board_identity_sha256": board_identity_sha,
            "artifact_identity": artifact,
            "runtime_identity_sha256": runtime_sha,
            "execution_identity_sha256": execution_sha,
            "session_stage_telemetry": asdict(opened.session_stage_telemetry),
            "capture": asdict(captured),
            "close": {
                "binding": asdict(close.binding),
                "normalized": close.normalized_measured_close_stats,
            },
            "ledger": asdict(lock_binding),
            "raw_fd_persisted": False,
            "raw_lock_token_persisted": False,
            "filesystem_path_persisted": False,
            "credential_scan_forbidden_hits": 0,
            "complete_board_e2e": True,
            "performance_gate_met": True,
            "release_blocked": True,
        }))
        if validate_archive(archive) is not True:
            _fail()
        receipt = _build_receipt(
            archive=archive,
            source_seal_sha256=seal_sha,
            board_identity_sha256=board_identity_sha,
            artifact_identity=artifact,
            runtime_identity_sha256=runtime_sha,
            execution_identity_sha256=execution_sha,
            lock=lock_binding,
            close=close,
        )
        phase = "PUBLISH"
        if verify_source_seal(
            require_authorized=True, expected_digest=seal_sha
        ) != (seal, seal_sha):
            _fail()
        cleanup_exact = True
        shutil.rmtree(temp_root)
        return _atomic_publish_success(private, archive, receipt)
    except BaseException:
        failures = 0
        context = ownership.get("context")
        session = ownership.get("session")
        try:
            if context is not None and context.live_allocation_ids():
                context.context_reset()
        except BaseException:
            failures += 1
        try:
            if session is not None and not session_closed:
                session.__exit__(None, None, None)
                session_closed = True
        except BaseException:
            failures += 1
        try:
            if lock_module.LOCK_PATH.exists():
                live = lock_module.read_live()
                if (
                    type(live) is dict
                    and live.get("purpose") == PURPOSE
                    and type(live.get("token")) is str
                ):
                    lock_module.release(holder="A", token=live["token"])
        except BaseException:
            failures += 1
        try:
            if (
                ledger_snapshot is not None
                and lock_binding is None
                and not lock_module.LOCK_PATH.exists()
            ):
                acquire_raw, release_raw = i115.read_exact_ledger_append(
                    ledger_snapshot
                )
                lock_binding = _bind_board_lock_lines(
                    acquire_raw,
                    release_raw,
                    expected_pid=os.getpid(),
                    expected_git_tip=git_tip,
                )
        except BaseException:
            failures += 1
        try:
            if ledger_snapshot is not None and not ledger_closed:
                i115.close_ledger_snapshot(ledger_snapshot)
                ledger_closed = True
        except BaseException:
            failures += 1
        try:
            if temp_root.exists():
                shutil.rmtree(temp_root)
        except BaseException:
            failures += 1
        try:
            if verify_source_seal(
                require_authorized=True, expected_digest=seal_sha
            ) != (seal, seal_sha):
                failures += 1
        except BaseException:
            failures += 1
        cleanup_exact = failures == 0 and not lock_module.LOCK_PATH.exists()
        try:
            raw = _failure_receipt(
                phase=phase,
                source_seal_sha256=seal_sha,
                lock=lock_binding,
                cleanup_exact=cleanup_exact,
            )
            i123_deploy._atomic_publish_single(
                str(private), FAILURE_BASENAME, raw
            )
        except BaseException:
            pass
        raise


def main(
    *, environ: object = None, emit: Any = print, execute: Any = execute_actual
) -> int:
    active = os.environ if environ is None else environ
    if active.get(LIVE_ENV) != "1":
        emit(json.dumps({"schema": SCHEMA, "classification": "DORMANT"}))
        return 0
    try:
        directory = active.get(PRIVATE_DIRECTORY_ENV, "")
        digest = active.get(SOURCE_SEAL_DIGEST_ENV, "")
        if type(directory) is not str or not directory or not _is_sha(digest):
            _fail()
        result = execute(directory)
        emit(_canonical({
            "schema": SCHEMA,
            "classification": "PUBLISHED",
            "archive_sha256": result.archive_sha256,
            "receipt_file_sha256": result.receipt_file_sha256,
            "receipt_self_sha256": result.receipt_self_sha256,
            "receipt_domain_sha256": result.receipt_domain_sha256,
        }).decode().strip())
        return 0
    except BaseException:
        emit(json.dumps({
            "schema": SCHEMA,
            "classification": "REFUSED_OR_FAILED",
            "release_blocked": True,
        }, separators=(",", ":")))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
