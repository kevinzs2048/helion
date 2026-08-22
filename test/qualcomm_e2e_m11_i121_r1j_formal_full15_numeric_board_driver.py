"""Fail-closed I121 full15 formal receipt and publication contract."""

from __future__ import annotations

from dataclasses import asdict
from dataclasses import dataclass
from dataclasses import replace
import hashlib
import json
import os
import stat
from typing import Any, Final, NoReturn

from helion._compiler.qualcomm import (
    resident_gpt2_experimental_canonical_prefix_measured_q8 as measured,
)
from test import qualcomm_e2e_m11_i119_r1h_full15_numeric_batch_orchestration as i119
from test import qualcomm_e2e_m11_i120_r1i_formal_full15_numeric_board_driver as i120
from test import qualcomm_e2e_m11_i121_r1j_actual_binder as binder
from test import qualcomm_e2e_m11_i121_r1j_ready_fd_baseline_recovery as recovery


SCHEMA: Final = "qualcomm-e2e-m11-i121-r1j-formal-board-v1"
PASS_STATUS: Final = (
    "FULL15_BOARD_NUMERIC_WITHIN_F_B7_INITIAL_SELECTION_GAP_READY_FD_BOUND"
)
FAIL_STATUS: Final = "FULL15_BOARD_NUMERIC_NOT_WITHIN_F_B7_RELEASE_BLOCKED"
PURPOSE: Final = recovery.PURPOSE
BOARD_DEVICE: Final = i120.BOARD_DEVICE
REFERENCE_JOINED_BATCHES_SHA256: Final = i120.REFERENCE_JOINED_BATCHES_SHA256
EXPECTED_TOKENS: Final = i120.EXPECTED_TOKENS
EXPECTED_NUMERIC_INVOKES: Final = i120.EXPECTED_NUMERIC_INVOKES
EXPECTED_PHYSICAL_MATERIALIZATIONS: Final = (
    i120.EXPECTED_PHYSICAL_MATERIALIZATIONS
)
EXPECTED_INVOKE_INVENTORY: Final = i120.EXPECTED_INVOKE_INVENTORY
EXPECTED_DIAGNOSTIC_COUNTERS: Final = i120.EXPECTED_DIAGNOSTIC_COUNTERS
INITIAL_SELECTION_GAP: Final = i120.INITIAL_SELECTION_GAP
ARCHIVE_BASENAME: Final = "m11_i121_r1j_full15_numeric_board_archive.bin"
RECEIPT_BASENAME: Final = "m11_i121_r1j_formal_board_receipt.json"
MAX_ARCHIVE_BYTES: Final = i120.MAX_ARCHIVE_BYTES
MAX_RECEIPT_BYTES: Final = i120.MAX_RECEIPT_BYTES
LEDGER_FIELDS: Final = i120.LEDGER_FIELDS
REFUSAL: Final = "i121 r1j formal full15 numeric board driver refused"


class FormalI121BoardError(RuntimeError):
    """The I121 formal evidence, receipt, or publication failed closed."""


@dataclass(frozen=True, slots=True)
class BoardLockBinding:
    ledger_token_sha256: str
    started_utc: str
    ended_utc: str
    acquire_line_sha256: str
    release_line_sha256: str


@dataclass(frozen=True, slots=True)
class FormalBoardEvidence:
    comparison_receipt: i119.Full15NumericComparisonReceipt
    source_seal_sha256: str
    resident_so_sha256: str
    resident_build_id: str
    runner_bin_sha256: str
    runtime_identity_sha256: str
    execution_identity_sha256: str
    ready_fd_binding: recovery.ReadyFdBaselineBinding
    normalized_session_close_stats: tuple[tuple[str, int], ...]
    session_stage_telemetry_sha256: str
    kv_capacity: int
    seed_host_append_count: int
    resident_append_count: int
    kv_append_transition_count: int
    final_append_positions: tuple[int, ...]
    numeric_invoke_count: int
    invoke_inventory: tuple[tuple[str, int], ...]
    physical_materialize_count: int
    legacy_invoke_count: int
    diagnostic_counters: measured.MeasuredDiagnosticCounters
    guard_opened_at: int
    guard_closed_at: int
    verified_invocation_count: int
    generation_decode_step_count: int
    generation_terminal_materialization_count: int
    selection_logits_count: int


@dataclass(frozen=True, slots=True)
class FormalI121Receipt:
    schema: str
    status: str
    purpose: str
    board_device: str
    source_seal_sha256: str
    resident_so_sha256: str
    resident_build_id: str
    runner_bin_sha256: str
    runtime_identity_sha256: str
    execution_identity_sha256: str
    session_stage_telemetry_sha256: str
    ready_fd_baseline: int
    close_fd_count: int
    verified_fd_leak_delta: int
    rpcmem_alloc: int
    rpcmem_free: int
    reference_joined_batches_sha256: str
    reference_inventory_sha256: str
    generated_token_ids: tuple[int, ...]
    numeric_invoke_count: int
    invoke_inventory: tuple[tuple[str, int], ...]
    physical_materialize_count: int
    diagnostic_counters: measured.MeasuredDiagnosticCounters
    resident_step_count: int
    coordinate_count: int
    all_coordinates_within_f_b7: bool
    generated_tokens_exact: bool
    decode_ingress_digests_exact: bool
    selection_logits_digests_exact: bool
    full15_measured_semantics_verified: bool
    ready_close_baseline_verified: bool
    ledger_token_sha256: str
    ledger_started_utc: str
    ledger_ended_utc: str
    ledger_acquire_line_sha256: str
    ledger_release_line_sha256: str
    archive_sha256: str
    initial_selection_numeric_covered: bool
    initial_selection_numeric_gap: str
    resident_full15_numeric_equivalence_verified: bool
    full16_numeric_equivalence_verified: bool
    performance_gate_threshold: float
    performance_gate_met: bool
    release_authorized: bool
    release_blocked: bool
    receipt_sha256: str


@dataclass(frozen=True, slots=True)
class PublishedFormalArtifacts:
    directory: str
    archive_sha256: str
    receipt_sha256: str


def _fail() -> NoReturn:
    raise FormalI121BoardError(REFUSAL) from None


def _sha(value: object) -> bool:
    return (
        type(value) is str
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _canonical_dict(value: dict[str, Any]) -> bytes:
    try:
        raw = json.dumps(
            value,
            ensure_ascii=True,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("ascii") + b"\n"
    except BaseException:
        _fail()
    if not 0 < len(raw) <= MAX_RECEIPT_BYTES:
        _fail()
    return raw


def _valid_close_binding(value: object) -> bool:
    return bool(
        type(value) is recovery.ReadyFdBaselineBinding
        and type(value.ready_fd_baseline) is int
        and value.ready_fd_baseline >= 0
        and type(value.close_fd_count) is int
        and value.close_fd_count == value.ready_fd_baseline
        and type(value.verified_fd_leak_delta) is int
        and value.verified_fd_leak_delta == 0
        and type(value.rpcmem_alloc) is int
        and value.rpcmem_alloc >= 0
        and type(value.rpcmem_free) is int
        and value.rpcmem_free == value.rpcmem_alloc
    )


def _valid_evidence(value: object) -> bool:
    try:
        comparison = value.comparison_receipt
        binding = value.ready_fd_binding
        return bool(
            type(value) is FormalBoardEvidence
            and i119.validate_full15_numeric_comparison_receipt(comparison)
            is True
            and comparison.reference_generated_token_ids == EXPECTED_TOKENS
            and all(
                _sha(getattr(value, name))
                for name in (
                    "source_seal_sha256",
                    "resident_so_sha256",
                    "runner_bin_sha256",
                    "runtime_identity_sha256",
                    "execution_identity_sha256",
                    "session_stage_telemetry_sha256",
                )
            )
            and type(value.resident_build_id) is str
            and bool(value.resident_build_id)
            and _valid_close_binding(binding)
            and value.normalized_session_close_stats
            == (
                ("fd_count", 0),
                ("rpcmem_alloc", binding.rpcmem_alloc),
                ("rpcmem_free", binding.rpcmem_free),
            )
            and value.kv_capacity == 22
            and value.seed_host_append_count == 168
            and value.resident_append_count == 360
            and value.kv_append_transition_count == 528
            and value.final_append_positions == (22,) * 24
            and value.numeric_invoke_count == EXPECTED_NUMERIC_INVOKES
            and value.invoke_inventory == EXPECTED_INVOKE_INVENTORY
            and value.physical_materialize_count
            == EXPECTED_PHYSICAL_MATERIALIZATIONS
            and value.legacy_invoke_count == 0
            and value.diagnostic_counters == EXPECTED_DIAGNOSTIC_COUNTERS
            and type(value.guard_opened_at) is int
            and type(value.guard_closed_at) is int
            and value.guard_closed_at >= value.guard_opened_at
            and value.verified_invocation_count == EXPECTED_NUMERIC_INVOKES
            and value.generation_decode_step_count == 15
            and value.generation_terminal_materialization_count == 15
            and value.selection_logits_count == 16
        )
    except BaseException:
        return False


def build_formal_evidence_from_measured_receipt(
    comparison: object,
    receipt: object,
    counters: object,
    execution_identity: object,
    close_binding: object,
) -> FormalBoardEvidence:
    """Prove the frozen full15 semantics with a truthful READY baseline."""

    try:
        invocations = receipt.invocations
        transitions = receipt.kv_append_transitions
        close_stats = tuple(receipt.session_close_stats)
        verified_count = sum(
            type(item) is measured.MeasuredResidentInvocation
            and item.board_authoritative is True
            and item.dsp_evidence_verified is True
            and item.mode_binding_valid is True
            for item in invocations
        )
        exact = bool(
            type(receipt) is measured.MeasuredR0Receipt
            and i119.validate_full15_numeric_comparison_receipt(comparison)
            is True
            and counters == EXPECTED_DIAGNOSTIC_COUNTERS
            and binder.execution_identity_sha256(execution_identity)
            and execution_identity["ready_fd_baseline"]
            == close_binding.ready_fd_baseline
            and execution_identity["session_stage_telemetry_sha256"]
            and _valid_close_binding(close_binding)
            and close_stats
            == (
                ("fd_count", 0),
                ("rpcmem_alloc", close_binding.rpcmem_alloc),
                ("rpcmem_free", close_binding.rpcmem_free),
            )
            and receipt.board_authoritative is True
            and receipt.evidence_level == "MEASURED"
            and receipt.control is False
            and receipt.seed_host_append_count == 168
            and receipt.resident_append_count == 360
            and receipt.decode_ingress_count == 15
            and receipt.materialize_count == 30
            and receipt.legacy_invoke_count == 0
            and receipt.kv_capacity == 22
            and dict(receipt.stage_resource_ref_counts)
            == {"weights": 48, "layer_norms": 25, "key_slabs": 12,
                "value_slabs": 12}
            and dict(receipt.stage_arena_allocation_counts)
            == {"weights": 36, "layer_norms": 1, "key_slabs": 1,
                "value_slabs": 1}
            and len(transitions) == 528
            and sum(item.kind == "host" for item in transitions) == 168
            and sum(item.kind == "resident" for item in transitions) == 360
            and receipt.final_append_positions == (22,) * 24
            and len(invocations) == EXPECTED_NUMERIC_INVOKES
            and receipt.invoke_inventory == EXPECTED_INVOKE_INVENTORY
            and receipt.same_session is True
            and verified_count == EXPECTED_NUMERIC_INVOKES
            and tuple(item.resident_invokes for item in invocations)
            == tuple(range(1, EXPECTED_NUMERIC_INVOKES + 1))
            and receipt.generation_seeded is True
            and receipt.generation_seed_row_count == 168
            and receipt.generation_decode_step_count == 15
            and receipt.generation_materialization_count == 15
            and receipt.selection_logits_count == 16
            and receipt.all_tracked_resources_released is True
            and receipt.context_live_allocations_after_request == 0
            and type(receipt.guard_opened_at) is int
            and type(receipt.guard_closed_at) is int
            and receipt.guard_closed_at >= receipt.guard_opened_at
            and receipt.adb_in_window == 0
        )
    except BaseException:
        exact = False
    if not exact:
        _fail()
    evidence = FormalBoardEvidence(
        comparison_receipt=comparison,
        source_seal_sha256=execution_identity["source_seal_sha256"],
        resident_so_sha256=execution_identity["resident_so_sha256"],
        resident_build_id=execution_identity["resident_build_id"],
        runner_bin_sha256=execution_identity["runner_bin_sha256"],
        runtime_identity_sha256=execution_identity["runtime_identity_sha256"],
        execution_identity_sha256=binder.execution_identity_sha256(
            execution_identity
        ),
        ready_fd_binding=close_binding,
        normalized_session_close_stats=close_stats,
        session_stage_telemetry_sha256=(
            execution_identity["session_stage_telemetry_sha256"]
        ),
        kv_capacity=22,
        seed_host_append_count=168,
        resident_append_count=360,
        kv_append_transition_count=528,
        final_append_positions=(22,) * 24,
        numeric_invoke_count=EXPECTED_NUMERIC_INVOKES,
        invoke_inventory=EXPECTED_INVOKE_INVENTORY,
        physical_materialize_count=EXPECTED_PHYSICAL_MATERIALIZATIONS,
        legacy_invoke_count=0,
        diagnostic_counters=counters,
        guard_opened_at=receipt.guard_opened_at,
        guard_closed_at=receipt.guard_closed_at,
        verified_invocation_count=verified_count,
        generation_decode_step_count=15,
        generation_terminal_materialization_count=15,
        selection_logits_count=16,
    )
    if not _valid_evidence(evidence):
        _fail()
    return evidence


def bind_board_lock_lines(
    acquire_raw: object,
    release_raw: object,
    *,
    expected_pid: object,
) -> BoardLockBinding:
    """Bind exactly one I121 ACQUIRE/RELEASE ledger pair."""

    def parse(raw: object) -> dict[str, object]:
        try:
            if type(raw) is not bytes or not raw.endswith(b"\n") or not raw.isascii():
                _fail()
            pairs = json.loads(
                raw.decode("ascii"),
                object_pairs_hook=lambda value: value,
                parse_float=lambda value: _fail(),
                parse_constant=lambda value: _fail(),
            )
            result: dict[str, object] = {}
            for key, value in pairs:
                if type(key) is not str or key in result:
                    _fail()
                result[key] = value
            if tuple(result) != LEDGER_FIELDS or _canonical_dict(result) != raw:
                _fail()
            return result
        except FormalI121BoardError:
            raise
        except BaseException:
            _fail()

    acquire = parse(acquire_raw)
    release = parse(release_raw)
    if (
        type(expected_pid) is not int
        or expected_pid <= 0
        or acquire["event"] != "ACQUIRE"
        or acquire["end_ts"] is not None
        or release["event"] != "RELEASE"
        or type(release["end_ts"]) is not str
        or any(
            acquire[name] != release[name]
            for name in LEDGER_FIELDS
            if name not in ("event", "end_ts")
        )
        or acquire["schema"] != "phase_f.board_lock.v1"
        or acquire["board_device"] != BOARD_DEVICE
        or acquire["purpose"] != PURPOSE
        or acquire["measurement_kind"] != "correctness"
        or acquire["pid"] != expected_pid
        or type(acquire["token"]) is not str
        or not acquire["token"]
        or type(acquire["start_ts"]) is not str
        or not acquire["start_ts"]
        or release["end_ts"] <= acquire["start_ts"]
    ):
        _fail()
    return BoardLockBinding(
        ledger_token_sha256=hashlib.sha256(
            acquire["token"].encode("utf-8")
        ).hexdigest(),
        started_utc=acquire["start_ts"],
        ended_utc=release["end_ts"],
        acquire_line_sha256=hashlib.sha256(acquire_raw).hexdigest(),
        release_line_sha256=hashlib.sha256(release_raw).hexdigest(),
    )


def _receipt_digest(value: FormalI121Receipt) -> str:
    return hashlib.sha256(
        b"helion.qualcomm.e2e.m11.i121.r1j\x00"
        + _canonical_dict(asdict(replace(value, receipt_sha256="")))
    ).hexdigest()


def validate_formal_receipt(value: object) -> bool:
    try:
        return bool(
            type(value) is FormalI121Receipt
            and value.schema == SCHEMA
            and value.status in (PASS_STATUS, FAIL_STATUS)
            and value.purpose == PURPOSE
            and value.board_device == BOARD_DEVICE
            and all(
                _sha(getattr(value, name))
                for name in (
                    "source_seal_sha256", "resident_so_sha256",
                    "runner_bin_sha256", "runtime_identity_sha256",
                    "execution_identity_sha256",
                    "session_stage_telemetry_sha256",
                    "reference_inventory_sha256", "ledger_token_sha256",
                    "ledger_acquire_line_sha256",
                    "ledger_release_line_sha256", "archive_sha256",
                    "receipt_sha256",
                )
            )
            and type(value.resident_build_id) is str
            and bool(value.resident_build_id)
            and type(value.ready_fd_baseline) is int
            and value.ready_fd_baseline >= 0
            and type(value.close_fd_count) is int
            and value.close_fd_count == value.ready_fd_baseline
            and type(value.verified_fd_leak_delta) is int
            and value.verified_fd_leak_delta == 0
            and type(value.rpcmem_alloc) is int
            and value.rpcmem_alloc >= 0
            and type(value.rpcmem_free) is int
            and value.rpcmem_free == value.rpcmem_alloc
            and value.reference_joined_batches_sha256
            == REFERENCE_JOINED_BATCHES_SHA256
            and value.generated_token_ids == EXPECTED_TOKENS
            and value.numeric_invoke_count == EXPECTED_NUMERIC_INVOKES
            and value.invoke_inventory == EXPECTED_INVOKE_INVENTORY
            and value.physical_materialize_count
            == EXPECTED_PHYSICAL_MATERIALIZATIONS
            and value.diagnostic_counters == EXPECTED_DIAGNOSTIC_COUNTERS
            and value.resident_step_count == 15
            and value.coordinate_count == 540
            and all(
                type(getattr(value, name)) is bool
                for name in (
                    "all_coordinates_within_f_b7", "generated_tokens_exact",
                    "decode_ingress_digests_exact",
                    "selection_logits_digests_exact",
                    "full15_measured_semantics_verified",
                    "ready_close_baseline_verified",
                    "initial_selection_numeric_covered",
                    "resident_full15_numeric_equivalence_verified",
                    "full16_numeric_equivalence_verified", "performance_gate_met",
                    "release_authorized", "release_blocked",
                )
            )
            and value.full15_measured_semantics_verified is True
            and value.ready_close_baseline_verified is True
            and value.ledger_ended_utc > value.ledger_started_utc
            and value.initial_selection_numeric_covered is False
            and value.initial_selection_numeric_gap == INITIAL_SELECTION_GAP
            and value.resident_full15_numeric_equivalence_verified
            == value.all_coordinates_within_f_b7
            and value.full16_numeric_equivalence_verified is False
            and value.performance_gate_threshold == 0.20
            and value.performance_gate_met is False
            and value.release_authorized is False
            and value.release_blocked is True
            and value.status
            == (
                PASS_STATUS
                if (
                    value.all_coordinates_within_f_b7
                    and value.generated_tokens_exact
                    and value.decode_ingress_digests_exact
                    and value.selection_logits_digests_exact
                )
                else FAIL_STATUS
            )
            and value.receipt_sha256 == _receipt_digest(value)
        )
    except BaseException:
        return False


def build_formal_receipt(
    evidence: object,
    lock: object,
    archive_raw: object,
) -> FormalI121Receipt:
    if (
        not _valid_evidence(evidence)
        or type(lock) is not BoardLockBinding
        or not _sha(lock.ledger_token_sha256)
        or type(archive_raw) is not bytearray
        or not 0 < len(archive_raw) <= MAX_ARCHIVE_BYTES
    ):
        _fail()
    comparison = evidence.comparison_receipt
    binding = evidence.ready_fd_binding
    all_within = all(item.within_f_b7 for item in comparison.coordinates)
    pass_status = bool(
        all_within
        and comparison.generated_tokens_exact
        and comparison.decode_ingress_digests_exact
        and comparison.selection_logits_digests_exact
    )
    receipt = FormalI121Receipt(
        schema=SCHEMA,
        status=PASS_STATUS if pass_status else FAIL_STATUS,
        purpose=PURPOSE,
        board_device=BOARD_DEVICE,
        source_seal_sha256=evidence.source_seal_sha256,
        resident_so_sha256=evidence.resident_so_sha256,
        resident_build_id=evidence.resident_build_id,
        runner_bin_sha256=evidence.runner_bin_sha256,
        runtime_identity_sha256=evidence.runtime_identity_sha256,
        execution_identity_sha256=evidence.execution_identity_sha256,
        session_stage_telemetry_sha256=(
            evidence.session_stage_telemetry_sha256
        ),
        ready_fd_baseline=binding.ready_fd_baseline,
        close_fd_count=binding.close_fd_count,
        verified_fd_leak_delta=binding.verified_fd_leak_delta,
        rpcmem_alloc=binding.rpcmem_alloc,
        rpcmem_free=binding.rpcmem_free,
        reference_joined_batches_sha256=REFERENCE_JOINED_BATCHES_SHA256,
        reference_inventory_sha256=comparison.reference_inventory_sha256,
        generated_token_ids=comparison.observed_generated_token_ids,
        numeric_invoke_count=evidence.numeric_invoke_count,
        invoke_inventory=evidence.invoke_inventory,
        physical_materialize_count=evidence.physical_materialize_count,
        diagnostic_counters=evidence.diagnostic_counters,
        resident_step_count=15,
        coordinate_count=540,
        all_coordinates_within_f_b7=all_within,
        generated_tokens_exact=comparison.generated_tokens_exact,
        decode_ingress_digests_exact=comparison.decode_ingress_digests_exact,
        selection_logits_digests_exact=(
            comparison.selection_logits_digests_exact
        ),
        full15_measured_semantics_verified=True,
        ready_close_baseline_verified=True,
        ledger_token_sha256=lock.ledger_token_sha256,
        ledger_started_utc=lock.started_utc,
        ledger_ended_utc=lock.ended_utc,
        ledger_acquire_line_sha256=lock.acquire_line_sha256,
        ledger_release_line_sha256=lock.release_line_sha256,
        archive_sha256=hashlib.sha256(archive_raw).hexdigest(),
        initial_selection_numeric_covered=False,
        initial_selection_numeric_gap=INITIAL_SELECTION_GAP,
        resident_full15_numeric_equivalence_verified=all_within,
        full16_numeric_equivalence_verified=False,
        performance_gate_threshold=0.20,
        performance_gate_met=False,
        release_authorized=False,
        release_blocked=True,
        receipt_sha256="",
    )
    receipt = replace(receipt, receipt_sha256=_receipt_digest(receipt))
    if not validate_formal_receipt(receipt):
        _fail()
    return receipt


def canonical_formal_receipt(value: object) -> bytes:
    if not validate_formal_receipt(value):
        _fail()
    return _canonical_dict(asdict(value))


def publish_formal_artifacts(
    directory: object,
    archive_raw: object,
    receipt: object,
) -> PublishedFormalArtifacts:
    """Atomically publish I121 owner-only archive then receipt."""

    directory_fd: int | None = None
    owned_names: list[str] = []
    try:
        if (
            type(directory) is not str
            or not os.path.isabs(directory)
            or os.path.normpath(directory) != directory
            or os.path.realpath(directory) != directory
            or directory == os.path.sep
            or type(archive_raw) is not bytearray
            or not 0 < len(archive_raw) <= MAX_ARCHIVE_BYTES
        ):
            _fail()
        receipt_raw = canonical_formal_receipt(receipt)
        if receipt.archive_sha256 != hashlib.sha256(archive_raw).hexdigest():
            _fail()
        directory_fd = os.open(
            directory,
            os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
        )
        directory_stat = os.fstat(directory_fd)
        if (
            not stat.S_ISDIR(directory_stat.st_mode)
            or stat.S_IMODE(directory_stat.st_mode) != 0o700
            or directory_stat.st_uid != os.getuid()
        ):
            _fail()
        for name in (ARCHIVE_BASENAME, RECEIPT_BASENAME):
            try:
                os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
            except FileNotFoundError:
                continue
            _fail()
        for final_name, raw in (
            (ARCHIVE_BASENAME, archive_raw),
            (RECEIPT_BASENAME, receipt_raw),
        ):
            temporary = f".{final_name}.tmp.{os.getpid()}"
            fd = os.open(
                temporary,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
                | os.O_CLOEXEC,
                0o600,
                dir_fd=directory_fd,
            )
            owned_names.append(temporary)
            try:
                offset = 0
                while offset < len(raw):
                    written = os.write(fd, raw[offset:])
                    if written <= 0:
                        _fail()
                    offset += written
                os.fsync(fd)
                value = os.fstat(fd)
                if (
                    not stat.S_ISREG(value.st_mode)
                    or stat.S_IMODE(value.st_mode) != 0o600
                    or value.st_uid != os.getuid()
                    or value.st_nlink != 1
                    or value.st_size != len(raw)
                ):
                    _fail()
            finally:
                os.close(fd)
            os.rename(
                temporary,
                final_name,
                src_dir_fd=directory_fd,
                dst_dir_fd=directory_fd,
            )
            owned_names.remove(temporary)
            owned_names.append(final_name)
        os.fsync(directory_fd)
        result = PublishedFormalArtifacts(
            directory=directory,
            archive_sha256=receipt.archive_sha256,
            receipt_sha256=receipt.receipt_sha256,
        )
        owned_names.clear()
        return result
    except FormalI121BoardError:
        raise
    except BaseException:
        _fail()
    finally:
        if directory_fd is not None:
            for name in reversed(owned_names):
                try:
                    os.unlink(name, dir_fd=directory_fd)
                except BaseException:
                    pass
            os.close(directory_fd)
