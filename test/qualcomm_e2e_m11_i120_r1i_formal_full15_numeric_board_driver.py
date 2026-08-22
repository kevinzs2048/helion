"""Fail-closed I120 formal-board protocol skeleton; no implicit board access."""

from __future__ import annotations

from dataclasses import asdict
from dataclasses import dataclass
from dataclasses import replace
import hashlib
import json
import os
import stat
from typing import Any, Callable, Final, NoReturn

from helion._compiler.qualcomm import (
    resident_gpt2_experimental_canonical_prefix_measured_q8 as measured,
)
from test import qualcomm_e2e_m11_i119_r1h_full15_numeric_batch_orchestration as i119


SCHEMA: Final = "qualcomm-e2e-m11-i120-r1i-formal-board-v1"
PASS_STATUS: Final = "FULL15_BOARD_NUMERIC_WITHIN_F_B7_INITIAL_SELECTION_GAP"
FAIL_STATUS: Final = "FULL15_BOARD_NUMERIC_NOT_WITHIN_F_B7_RELEASE_BLOCKED"
PURPOSE: Final = "M11-R1I-FULL15-NUMERIC-BATCH-CORRECTNESS"
BOARD_DEVICE: Final = "192.168.31.249:5555"
REFERENCE_JOINED_BATCHES_SHA256: Final = (
    "da2a6d950f658cffd807e160cf4dd31186c16d3529208fc36c86c58dfd676d05"
)
EXPECTED_TOKENS: Final = (
    198, 198, 464, 360, 4303, 318, 257, 13905,
    2891, 326, 460, 307, 973, 284, 4331, 262,
)
EXPECTED_NUMERIC_INVOKES: Final = 4_143
EXPECTED_PHYSICAL_MATERIALIZATIONS: Final = 30
EXPECTED_INVOKE_INVENTORY: Final = (
    ("f_a3_bias_add_f32", 720),
    ("f_a3_q8_projection_m1", 180),
    ("f_a4_cproj_q8_projection_m1", 180),
    ("f_a4_gelu_new_f32", 180),
    ("f_a4_requant_u8", 180),
    ("f_a4_residual_add_f32", 360),
    ("f_a5_attn_cproj_q8_projection_m1", 180),
    ("f_a5_c_attn_q8_projection_m1", 180),
    ("f_a5_ctx_requant_u8", 180),
    ("f_a5_kv_append_read", 528),
    ("f_a5_qk_scaled", 180),
    ("f_a5_softmax_causal_f32", 180),
    ("f_a5_v_aggregate", 180),
    ("f_a6_layernorm_f32", 375),
    ("f_a6_ln_requant_u8", 360),
)
EXPECTED_DIAGNOSTIC_COUNTERS: Final = measured.MeasuredDiagnosticCounters(
    slab_allocation_count=1,
    step_begin_count=15,
    destination_reservation_count=540,
    direct_producer_write_count=540,
    host_materialization_count=15,
    slab_release_count=1,
)
INITIAL_SELECTION_GAP: Final = (
    "CANONICAL_PREFIX_FINAL_LN_LM_HEAD_NOT_YET_NUMERIC_CAPTURED"
)
ARCHIVE_BASENAME: Final = "m11_i120_r1i_full15_numeric_board_archive.bin"
RECEIPT_BASENAME: Final = "m11_i120_r1i_formal_board_receipt.json"
MAX_ARCHIVE_BYTES: Final = 4 * 1024 * 1024
MAX_RECEIPT_BYTES: Final = 256 * 1024
REFUSAL: Final = "i120 r1i formal full15 numeric board driver refused"
LEDGER_FIELDS: Final = (
    "board_device", "end_ts", "event", "git_tip", "holder", "hostname",
    "lock_sha256", "measurement_kind", "pid", "protocol_addendum_sha256",
    "protocol_sha256", "purpose", "schema", "start_ts", "token",
)


class FormalI120BoardError(RuntimeError):
    """The formal I120 admission, archive, or cleanup contract failed."""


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
    board_device: str
    purpose: str
    board_authoritative: bool
    executor_provenance_verified: bool
    source_seal_sha256: str
    resident_so_sha256: str
    resident_build_id: str
    runner_bin_sha256: str
    runtime_identity_sha256: str
    execution_identity_sha256: str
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
    adb_in_window: int
    same_session: bool
    verified_invocation_count: int
    fresh_resident_invoke_sequence: bool
    session_close_exact: bool
    generation_decode_step_count: int
    generation_terminal_materialization_count: int
    selection_logits_count: int
    context_live_allocations_after_request: int
    all_tracked_resources_released: bool


@dataclass(frozen=True, slots=True)
class FormalI120Receipt:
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
    reference_joined_batches_sha256: str
    reference_inventory_sha256: str
    generated_token_ids: tuple[int, ...]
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
    adb_in_window: int
    same_session: bool
    verified_invocation_count: int
    fresh_resident_invoke_sequence: bool
    session_close_exact: bool
    generation_decode_step_count: int
    generation_terminal_materialization_count: int
    selection_logits_count: int
    resident_step_count: int
    coordinate_count: int
    all_coordinates_within_f_b7: bool
    generated_tokens_exact: bool
    decode_ingress_digests_exact: bool
    selection_logits_digests_exact: bool
    board_capture_present: bool
    measured_capture_verified: bool
    executor_provenance_verified: bool
    context_live_allocations_after_request: int
    all_tracked_resources_released: bool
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
    release_claimed: bool
    release_blocked: bool
    receipt_sha256: str


@dataclass(frozen=True, slots=True)
class PublishedFormalArtifacts:
    directory: str
    archive_sha256: str
    receipt_sha256: str


def _fail() -> NoReturn:
    raise FormalI120BoardError(REFUSAL) from None


def _sha(value: Any) -> bool:
    return (
        type(value) is str
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _valid_diagnostic_counters(value: Any) -> bool:
    return bool(
        type(value) is measured.MeasuredDiagnosticCounters
        and all(
            type(getattr(value, name)) is int
            for name in (
                "slab_allocation_count",
                "step_begin_count",
                "destination_reservation_count",
                "direct_producer_write_count",
                "host_materialization_count",
                "slab_release_count",
            )
        )
        and value == EXPECTED_DIAGNOSTIC_COUNTERS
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


def execution_identity_sha256(value: Any) -> str:
    expected = (
        "source_seal_sha256",
        "resident_so_sha256",
        "resident_build_id",
        "runner_bin_sha256",
        "ready_abi_version",
        "ready_protocol_version",
        "ready_resident_tensor_abi",
        "ready_fd_count",
        "ready_canary_bytes",
        "runtime_identity_sha256",
    )
    try:
        if (
            type(value) is not dict
            or tuple(value) != expected
            or any(
                not _sha(value[name])
                for name in (
                    "source_seal_sha256",
                    "resident_so_sha256",
                    "runner_bin_sha256",
                    "runtime_identity_sha256",
                )
            )
            or type(value["resident_build_id"]) is not str
            or not value["resident_build_id"]
            or any(
                type(value[name]) is not int
                for name in (
                    "ready_abi_version",
                    "ready_protocol_version",
                    "ready_resident_tensor_abi",
                    "ready_fd_count",
                    "ready_canary_bytes",
                )
            )
            or (
                value["ready_abi_version"],
                value["ready_protocol_version"],
                value["ready_resident_tensor_abi"],
                value["ready_fd_count"],
                value["ready_canary_bytes"],
            )
            != (2, 5, 2, 0, 64)
        ):
            _fail()
        return hashlib.sha256(
            b"helion.qualcomm.e2e.m11.i120.execution.v1\x00"
            + _canonical_dict(value)
        ).hexdigest()
    except FormalI120BoardError:
        raise
    except BaseException:
        _fail()


def _receipt_digest(value: FormalI120Receipt) -> str:
    unsigned = asdict(replace(value, receipt_sha256=""))
    return hashlib.sha256(
        b"helion.qualcomm.e2e.m11.i120.r1i\x00" + _canonical_dict(unsigned)
    ).hexdigest()


def bind_board_lock_lines(
    acquire_raw: Any,
    release_raw: Any,
    *,
    expected_pid: Any,
) -> BoardLockBinding:
    """Bind exactly one new-purpose ACQUIRE/RELEASE ledger pair."""

    def parse(raw: Any) -> dict[str, Any]:
        try:
            if type(raw) is not bytes or not raw.endswith(b"\n") or not raw.isascii():
                _fail()
            pairs: list[tuple[str, Any]] = json.loads(
                raw.decode("ascii"),
                object_pairs_hook=lambda value: value,
                parse_float=lambda value: _fail(),
                parse_constant=lambda value: _fail(),
            )
            if (
                type(pairs) is not list
                or any(type(item) is not tuple or len(item) != 2 for item in pairs)
            ):
                _fail()
            result: dict[str, Any] = {}
            for key, value in pairs:
                if type(key) is not str or key in result:
                    _fail()
                result[key] = value
            if tuple(result) != LEDGER_FIELDS or _canonical_dict(result) != raw:
                _fail()
            return result
        except FormalI120BoardError:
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
        or not release["end_ts"]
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


def validate_formal_board_evidence(value: Any) -> bool:
    try:
        comparison = value.comparison_receipt
        return bool(
            type(value) is FormalBoardEvidence
            and i119.validate_full15_numeric_comparison_receipt(comparison)
            is True
            and value.board_device == BOARD_DEVICE
            and value.purpose == PURPOSE
            and type(value.board_authoritative) is bool
            and value.board_authoritative is True
            and type(value.executor_provenance_verified) is bool
            and value.executor_provenance_verified is True
            and all(
                _sha(getattr(value, name))
                for name in (
                    "source_seal_sha256",
                    "resident_so_sha256",
                    "runner_bin_sha256",
                    "runtime_identity_sha256",
                    "execution_identity_sha256",
                )
            )
            and type(value.resident_build_id) is str
            and bool(value.resident_build_id)
            and type(value.numeric_invoke_count) is int
            and type(value.kv_capacity) is int
            and value.kv_capacity == 22
            and type(value.seed_host_append_count) is int
            and value.seed_host_append_count == 168
            and type(value.resident_append_count) is int
            and value.resident_append_count == 360
            and type(value.kv_append_transition_count) is int
            and value.kv_append_transition_count == 528
            and type(value.final_append_positions) is tuple
            and len(value.final_append_positions) == 24
            and all(
                type(position) is int and position == 22
                for position in value.final_append_positions
            )
            and value.numeric_invoke_count == EXPECTED_NUMERIC_INVOKES
            and type(value.invoke_inventory) is tuple
            and value.invoke_inventory == EXPECTED_INVOKE_INVENTORY
            and sum(count for _kernel, count in value.invoke_inventory)
            == EXPECTED_NUMERIC_INVOKES
            and type(value.physical_materialize_count) is int
            and value.physical_materialize_count
            == EXPECTED_PHYSICAL_MATERIALIZATIONS
            and type(value.legacy_invoke_count) is int
            and value.legacy_invoke_count == 0
            and _valid_diagnostic_counters(value.diagnostic_counters)
            and type(value.guard_opened_at) is int
            and type(value.guard_closed_at) is int
            and value.guard_closed_at >= value.guard_opened_at
            and type(value.adb_in_window) is int
            and value.adb_in_window == 0
            and value.same_session is True
            and type(value.verified_invocation_count) is int
            and value.verified_invocation_count == EXPECTED_NUMERIC_INVOKES
            and value.fresh_resident_invoke_sequence is True
            and value.session_close_exact is True
            and type(value.generation_decode_step_count) is int
            and value.generation_decode_step_count == 15
            and type(value.generation_terminal_materialization_count) is int
            and value.generation_terminal_materialization_count == 15
            and type(value.selection_logits_count) is int
            and value.selection_logits_count == 16
            and type(value.context_live_allocations_after_request) is int
            and value.context_live_allocations_after_request == 0
            and type(value.all_tracked_resources_released) is bool
            and value.all_tracked_resources_released is True
            and comparison.reference_generated_token_ids == EXPECTED_TOKENS
        )
    except BaseException:
        return False


def build_formal_evidence_from_measured_receipt(
    comparison: Any,
    receipt: Any,
    counters: Any,
    execution_identity: Any,
) -> FormalBoardEvidence:
    """Derive provenance claims from one closed measured request receipt."""

    try:
        invocations = receipt.invocations
        close_stats = dict(receipt.session_close_stats)
        transitions = receipt.kv_append_transitions
        verified_count = sum(
            type(item) is measured.MeasuredResidentInvocation
            and item.board_authoritative is True
            and item.dsp_evidence_verified is True
            and item.mode_binding_valid is True
            for item in invocations
        )
        fresh = tuple(item.resident_invokes for item in invocations) == tuple(
            range(1, EXPECTED_NUMERIC_INVOKES + 1)
        )
        session_close_exact = bool(
            set(close_stats) == {"rpcmem_alloc", "rpcmem_free", "fd_count"}
            and close_stats["rpcmem_alloc"] == close_stats["rpcmem_free"]
            and close_stats["fd_count"] == 0
        )
        exact = bool(
            type(receipt) is measured.MeasuredR0Receipt
            and i119.validate_full15_numeric_comparison_receipt(comparison)
            is True
            and _valid_diagnostic_counters(counters)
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
            == {"weights": 48, "layer_norms": 25, "key_slabs": 12, "value_slabs": 12}
            and dict(receipt.stage_arena_allocation_counts)
            == {"weights": 36, "layer_norms": 1, "key_slabs": 1, "value_slabs": 1}
            and len(transitions) == 528
            and sum(item.kind == "host" for item in transitions) == 168
            and sum(item.kind == "resident" for item in transitions) == 360
            and receipt.final_append_positions == (22,) * 24
            and len(invocations) == EXPECTED_NUMERIC_INVOKES
            and receipt.invoke_inventory == EXPECTED_INVOKE_INVENTORY
            and receipt.same_session is True
            and verified_count == EXPECTED_NUMERIC_INVOKES
            and fresh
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
            and session_close_exact
        )
    except BaseException:
        exact = False
    if not exact:
        _fail()
    identity_sha256 = execution_identity_sha256(execution_identity)
    evidence = FormalBoardEvidence(
        comparison_receipt=comparison,
        board_device=BOARD_DEVICE,
        purpose=PURPOSE,
        board_authoritative=True,
        executor_provenance_verified=True,
        source_seal_sha256=execution_identity["source_seal_sha256"],
        resident_so_sha256=execution_identity["resident_so_sha256"],
        resident_build_id=execution_identity["resident_build_id"],
        runner_bin_sha256=execution_identity["runner_bin_sha256"],
        runtime_identity_sha256=execution_identity["runtime_identity_sha256"],
        execution_identity_sha256=identity_sha256,
        kv_capacity=22,
        seed_host_append_count=168,
        resident_append_count=360,
        kv_append_transition_count=528,
        final_append_positions=(22,) * 24,
        numeric_invoke_count=EXPECTED_NUMERIC_INVOKES,
        invoke_inventory=EXPECTED_INVOKE_INVENTORY,
        physical_materialize_count=30,
        legacy_invoke_count=0,
        diagnostic_counters=counters,
        guard_opened_at=receipt.guard_opened_at,
        guard_closed_at=receipt.guard_closed_at,
        adb_in_window=0,
        same_session=True,
        verified_invocation_count=verified_count,
        fresh_resident_invoke_sequence=True,
        session_close_exact=True,
        generation_decode_step_count=15,
        generation_terminal_materialization_count=15,
        selection_logits_count=16,
        context_live_allocations_after_request=0,
        all_tracked_resources_released=True,
    )
    if validate_formal_board_evidence(evidence) is not True:
        _fail()
    return evidence


def validate_formal_receipt(value: Any) -> bool:
    try:
        return bool(
            type(value) is FormalI120Receipt
            and value.schema == SCHEMA
            and value.status in (PASS_STATUS, FAIL_STATUS)
            and value.purpose == PURPOSE
            and value.board_device == BOARD_DEVICE
            and all(
                _sha(getattr(value, name))
                for name in (
                    "source_seal_sha256",
                    "resident_so_sha256",
                    "runner_bin_sha256",
                    "runtime_identity_sha256",
                    "execution_identity_sha256",
                )
            )
            and type(value.resident_build_id) is str
            and bool(value.resident_build_id)
            and value.reference_joined_batches_sha256
            == REFERENCE_JOINED_BATCHES_SHA256
            and _sha(value.reference_inventory_sha256)
            and type(value.generated_token_ids) is tuple
            and len(value.generated_token_ids) == 16
            and all(
                type(token) is int and 0 <= token < 50_257
                for token in value.generated_token_ids
            )
            and type(value.kv_capacity) is int
            and value.kv_capacity == 22
            and type(value.seed_host_append_count) is int
            and value.seed_host_append_count == 168
            and type(value.resident_append_count) is int
            and value.resident_append_count == 360
            and type(value.kv_append_transition_count) is int
            and value.kv_append_transition_count == 528
            and type(value.final_append_positions) is tuple
            and len(value.final_append_positions) == 24
            and all(
                type(position) is int and position == 22
                for position in value.final_append_positions
            )
            and type(value.numeric_invoke_count) is int
            and value.numeric_invoke_count == EXPECTED_NUMERIC_INVOKES
            and type(value.invoke_inventory) is tuple
            and value.invoke_inventory == EXPECTED_INVOKE_INVENTORY
            and type(value.physical_materialize_count) is int
            and value.physical_materialize_count
            == EXPECTED_PHYSICAL_MATERIALIZATIONS
            and type(value.legacy_invoke_count) is int
            and value.legacy_invoke_count == 0
            and _valid_diagnostic_counters(value.diagnostic_counters)
            and type(value.guard_opened_at) is int
            and type(value.guard_closed_at) is int
            and value.guard_closed_at >= value.guard_opened_at
            and type(value.adb_in_window) is int
            and value.adb_in_window == 0
            and all(
                type(getattr(value, name)) is bool
                for name in (
                    "same_session",
                    "fresh_resident_invoke_sequence",
                    "session_close_exact",
                )
            )
            and value.same_session is True
            and type(value.verified_invocation_count) is int
            and value.verified_invocation_count == EXPECTED_NUMERIC_INVOKES
            and value.fresh_resident_invoke_sequence is True
            and value.session_close_exact is True
            and type(value.generation_decode_step_count) is int
            and value.generation_decode_step_count == 15
            and type(value.generation_terminal_materialization_count) is int
            and value.generation_terminal_materialization_count == 15
            and type(value.selection_logits_count) is int
            and value.selection_logits_count == 16
            and type(value.resident_step_count) is int
            and value.resident_step_count == 15
            and type(value.coordinate_count) is int
            and value.coordinate_count == 540
            and all(
                type(getattr(value, name)) is bool
                for name in (
                    "all_coordinates_within_f_b7",
                    "generated_tokens_exact",
                    "decode_ingress_digests_exact",
                    "selection_logits_digests_exact",
                    "board_capture_present",
                    "measured_capture_verified",
                    "executor_provenance_verified",
                    "all_tracked_resources_released",
                    "initial_selection_numeric_covered",
                    "resident_full15_numeric_equivalence_verified",
                    "full16_numeric_equivalence_verified",
                    "performance_gate_met",
                    "release_authorized",
                    "release_claimed",
                    "release_blocked",
                )
            )
            and value.board_capture_present is True
            and value.measured_capture_verified is True
            and value.executor_provenance_verified is True
            and type(value.context_live_allocations_after_request) is int
            and value.context_live_allocations_after_request == 0
            and value.all_tracked_resources_released is True
            and all(
                _sha(getattr(value, name))
                for name in (
                    "ledger_token_sha256",
                    "ledger_acquire_line_sha256",
                    "ledger_release_line_sha256",
                    "archive_sha256",
                    "receipt_sha256",
                )
            )
            and type(value.ledger_started_utc) is str
            and type(value.ledger_ended_utc) is str
            and value.ledger_ended_utc > value.ledger_started_utc
            and value.initial_selection_numeric_covered is False
            and value.initial_selection_numeric_gap == INITIAL_SELECTION_GAP
            and value.full16_numeric_equivalence_verified is False
            and type(value.performance_gate_threshold) is float
            and value.performance_gate_threshold == 0.20
            and value.performance_gate_met is False
            and value.release_authorized is False
            and value.release_claimed is False
            and value.release_blocked is True
            and value.resident_full15_numeric_equivalence_verified
            == value.all_coordinates_within_f_b7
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
    evidence: Any,
    lock: Any,
    archive_raw: Any,
) -> FormalI120Receipt:
    if (
        validate_formal_board_evidence(evidence) is not True
        or type(lock) is not BoardLockBinding
        or not _sha(lock.ledger_token_sha256)
        or type(archive_raw) is not bytearray
        or not 0 < len(archive_raw) <= MAX_ARCHIVE_BYTES
    ):
        _fail()
    comparison = evidence.comparison_receipt
    all_within = all(item.within_f_b7 for item in comparison.coordinates)
    pass_status = bool(
        all_within
        and comparison.generated_tokens_exact
        and comparison.decode_ingress_digests_exact
        and comparison.selection_logits_digests_exact
    )
    receipt = FormalI120Receipt(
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
        reference_joined_batches_sha256=REFERENCE_JOINED_BATCHES_SHA256,
        reference_inventory_sha256=comparison.reference_inventory_sha256,
        generated_token_ids=comparison.observed_generated_token_ids,
        kv_capacity=evidence.kv_capacity,
        seed_host_append_count=evidence.seed_host_append_count,
        resident_append_count=evidence.resident_append_count,
        kv_append_transition_count=evidence.kv_append_transition_count,
        final_append_positions=evidence.final_append_positions,
        numeric_invoke_count=evidence.numeric_invoke_count,
        invoke_inventory=evidence.invoke_inventory,
        physical_materialize_count=evidence.physical_materialize_count,
        legacy_invoke_count=evidence.legacy_invoke_count,
        diagnostic_counters=evidence.diagnostic_counters,
        guard_opened_at=evidence.guard_opened_at,
        guard_closed_at=evidence.guard_closed_at,
        adb_in_window=evidence.adb_in_window,
        same_session=evidence.same_session,
        verified_invocation_count=evidence.verified_invocation_count,
        fresh_resident_invoke_sequence=(
            evidence.fresh_resident_invoke_sequence
        ),
        session_close_exact=evidence.session_close_exact,
        generation_decode_step_count=evidence.generation_decode_step_count,
        generation_terminal_materialization_count=(
            evidence.generation_terminal_materialization_count
        ),
        selection_logits_count=evidence.selection_logits_count,
        resident_step_count=15,
        coordinate_count=540,
        all_coordinates_within_f_b7=all_within,
        generated_tokens_exact=comparison.generated_tokens_exact,
        decode_ingress_digests_exact=(
            comparison.decode_ingress_digests_exact
        ),
        selection_logits_digests_exact=(
            comparison.selection_logits_digests_exact
        ),
        board_capture_present=True,
        measured_capture_verified=True,
        executor_provenance_verified=True,
        context_live_allocations_after_request=0,
        all_tracked_resources_released=True,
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
        release_claimed=False,
        release_blocked=True,
        receipt_sha256="",
    )
    receipt = replace(receipt, receipt_sha256=_receipt_digest(receipt))
    if validate_formal_receipt(receipt) is not True:
        _fail()
    return receipt


def canonical_formal_receipt(value: Any) -> bytes:
    if validate_formal_receipt(value) is not True:
        _fail()
    return _canonical_dict(asdict(value))


def publish_formal_artifacts(
    directory: Any,
    archive_raw: Any,
    receipt: Any,
) -> PublishedFormalArtifacts:
    """Atomically publish owner-only archive then receipt into one 0700 dir."""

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
            archive_sha256=hashlib.sha256(archive_raw).hexdigest(),
            receipt_sha256=receipt.receipt_sha256,
        )
        owned_names.clear()
        return result
    except FormalI120BoardError:
        raise
    except BaseException:
        _fail()
    finally:
        if directory_fd is not None:
            for name in reversed(owned_names):
                try:
                    os.unlink(name, dir_fd=directory_fd)
                except FileNotFoundError:
                    pass
                except BaseException:
                    pass
            os.close(directory_fd)


def build_injected_formal_board_run(
    *,
    acquire_lock: Callable[[], Any],
    run_board: Callable[[], Any],
    release_lock: Callable[[Any], BoardLockBinding],
    compare_after_release: Callable[
        [Any], tuple[FormalBoardEvidence, bytearray]
    ],
    publish: Callable[[bytearray, FormalI120Receipt], PublishedFormalArtifacts],
    cleanup: Callable[[], None],
    phase_changed: Callable[[str], None] | None = None,
    publish_consumed_failure: Callable[
        [str, BoardLockBinding | None, bool], None
    ] | None = None,
) -> Callable[[], PublishedFormalArtifacts]:
    """Compose a one-shot formal run without embedding any board transport."""

    used = False

    def run() -> PublishedFormalArtifacts:
        nonlocal used
        if used:
            _fail()
        used = True
        token: Any = None
        lock: BoardLockBinding | None = None
        archive_raw = bytearray()
        succeeded = False
        consumed = False
        phase = "ACQUIRE"
        try:
            if phase_changed is not None:
                phase_changed(phase)
            token = acquire_lock()
            consumed = True
            phase = "BOARD"
            if phase_changed is not None:
                phase_changed(phase)
            board_capture = run_board()
            phase = "RELEASE"
            if phase_changed is not None:
                phase_changed(phase)
            lock = release_lock(token)
            token = None
            phase = "COMPARE"
            if phase_changed is not None:
                phase_changed(phase)
            evidence, archive_raw = compare_after_release(board_capture)
            receipt = build_formal_receipt(evidence, lock, archive_raw)
            phase = "PUBLISH"
            if phase_changed is not None:
                phase_changed(phase)
            result = publish(archive_raw, receipt)
            if (
                type(result) is not PublishedFormalArtifacts
                or result.archive_sha256 != receipt.archive_sha256
                or result.receipt_sha256 != receipt.receipt_sha256
            ):
                _fail()
            succeeded = True
            return result
        except BaseException:
            pass
        finally:
            if token is not None:
                try:
                    lock = release_lock(token)
                    token = None
                except BaseException:
                    pass
            cleanup_exact = True
            if not succeeded:
                try:
                    cleanup()
                except BaseException:
                    cleanup_exact = False
                if consumed and publish_consumed_failure is not None:
                    try:
                        publish_consumed_failure(phase, lock, cleanup_exact)
                    except BaseException:
                        pass
            archive_raw[:] = bytes(len(archive_raw))
        if not succeeded:
            _fail()

    return run
