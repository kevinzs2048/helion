"""One-shot I124 physical parent for resident tied-WTE LM-head selection."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable, Final, NoReturn

from helion._compiler.qualcomm.device import abi
from helion._compiler.qualcomm.device.hexagon_device_tensor import ABI_PATH_BOARD
from test import qualcomm_e2e_m11_i121_r1j_actual_binder as identity_binder
from test import qualcomm_e2e_m11_i121_r1j_actual_parent as i121_parent
from test import qualcomm_e2e_m11_i121_r1j_formal_full15_numeric_board_driver as lock_contract
from test import qualcomm_e2e_m11_i121_r1j_ready_fd_baseline_recovery as recovery
from test import qualcomm_e2e_m11_i123_r1l_actual_parent as i123_parent
from test import qualcomm_e2e_m11_i124_r1m_actual_session_adapter as i124_session
from test import qualcomm_e2e_m11_i124_r1m_formal_resident_lm_head_board_driver as formal


SCHEMA: Final = "qualcomm-e2e-m11-i124-r1m-actual-parent-v1"
PURPOSE: Final = formal.PURPOSE
REFUSAL: Final = "i124 r1m actual parent refused"
SEAL_PATH: Final = Path(__file__).with_name(
    "qualcomm_e2e_m11_i124_r1m_source_seal.json"
)
REQUIRED_LOGICAL_PATHS: Final = frozenset(i123_parent.REQUIRED_LOGICAL_PATHS) | frozenset({
    "repo:test/qualcomm_e2e_m11_i111_r1a_full16_token_sequence_reference_admission.py",
    "repo:test/qualcomm_e2e_m11_i122_r1k_initial_selection_numeric_inventory.py",
    "repo:test/qualcomm_e2e_m11_i122_r1k_initial_selection_reference_oracle.py",
    "repo:test/qualcomm_e2e_m11_i59_r0h_resident_decode_coarse_boundary_diagnostic.py",
    "repo:test/qualcomm_e2e_m11_i60_r0h_resident_decode_capture_transport_boundary.py",
    "repo:test/qualcomm_e2e_m11_i61_r0h_resident_decode_streaming_materialization_collector.py",
    "repo:test/qualcomm_e2e_m11_i63_r0h_dual_reference_oracle_capture.py",
    "repo:test/qualcomm_e2e_m11_i65_r0h_measured_child_bridge.py",
    "repo:test/qualcomm_e2e_m11_i72_r0m_inert_contract.py",
    "repo:test/qualcomm_e2e_m11_i76_r0o_exact_generation_diagnostic_envelope.py",
    "repo:test/qualcomm_e2e_m11_i77_r0p_full_generation_request_result_receipt.py",
    "repo:test/qualcomm_e2e_m11_i79_r0r_full16_unverified_generation_witness.py",
    "repo:test/qualcomm_e2e_m11_i81_r0t_full16_live_in_memory_bridge.py",
    "repo:test/qualcomm_e2e_m11_i82_r0u_durable_full16_artifact.py",
    "repo:test/qualcomm_e2e_m11_i96_r0z_post_open_telemetry.py",
    "repo:test/test_qualcomm_hexagon_e2e_m1_generation.py",
    "repo:test/test_qualcomm_hexagon_e2e_m2_numeric_reference.py",
    "repo:helion/_compiler/qualcomm/device/abi.py",
    "repo:helion/_compiler/qualcomm/device/helion_hexagon_abi.h",
    "repo:helion/_compiler/qualcomm/device/helion_pack_format.h",
    "repo:helion/_compiler/qualcomm/device/hexagon_cross.py",
    "repo:helion/_compiler/qualcomm/device/hexagon_device_tensor.py",
    "repo:helion/_compiler/qualcomm/device/runner.cpp",
    "repo:helion/_compiler/qualcomm/device_runner.py",
    "repo:helion/_compiler/qualcomm/resident_gpt2.py",
    "repo:helion/_compiler/qualcomm/resident_gpt2_model.py",
    "repo:helion/_compiler/qualcomm/resident_gpt2_experimental_canonical_prefix_measured_q8.py",
    "repo:helion/_compiler/qualcomm/device/helion_resident_embedding_native.c",
    "repo:helion/_compiler/qualcomm/device/helion_resident_lm_head_native.c",
    "repo:helion/_compiler/qualcomm/device/helion_resident_kernels.c",
    "repo:test/qualcomm_e2e_m11_i123_r1l_actual_session_adapter.py",
    "repo:test/qualcomm_e2e_m11_i123_r1l_actual_deployment_parent.py",
    "repo:test/qualcomm_e2e_m11_i123_r1l_board_free_embedding_runner.py",
    "repo:test/qualcomm_e2e_m11_i123_r1l_same_request_full16_embedding_capture.py",
    "repo:test/qualcomm_e2e_m11_i124_r1m_board_free_lm_head_runner.py",
    "repo:test/qualcomm_e2e_m11_i124_r1m_full16_numpy_reference.py",
    "repo:test/qualcomm_e2e_m11_i124_r1m_same_request_full16_lm_head_capture.py",
    "repo:test/qualcomm_e2e_m11_i124_r1m_formal_resident_lm_head_board_driver.py",
    "repo:test/qualcomm_e2e_m11_i124_r1m_prelock.py",
    "repo:test/qualcomm_e2e_m11_i124_r1m_actual_session_adapter.py",
    "repo:test/qualcomm_e2e_m11_i124_r1m_actual_parent.py",
    "repo:test/qualcomm_e2e_m11_i124_r1m_actual_deployment_parent.py",
    "repo:test/test_qualcomm_hexagon_e2e_m11_i124_resident_lm_head.py",
    "repo:test/test_qualcomm_hexagon_e2e_m11_i124_lm_head_capture.py",
    "repo:test/test_qualcomm_hexagon_e2e_m11_i124_formal_resident_lm_head.py",
    "repo:test/test_qualcomm_hexagon_e2e_m11_i124_actual_session_adapter.py",
    "repo:test/test_qualcomm_hexagon_e2e_m11_i124_actual_parent.py",
    "repo:test/test_qualcomm_hexagon_e2e_m11_i124_actual_deployment_parent.py",
})


class ActualI124ParentError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class I124CloseOutcome:
    binding: recovery.ReadyFdBaselineBinding
    normalized_measured_close_stats: dict[str, object]
    ready_max_resident_buffer_bytes: int


@dataclass(frozen=True, slots=True)
class OpenedI124Stack:
    session: Any
    measured_runner: Any
    ready: dict[str, object]
    execution_identity: dict[str, object]
    session_stage_telemetry: recovery.RedactedSessionStageTelemetry
    source_seal_manifest: dict[str, object]
    runtime_identity: dict[str, object]


@dataclass(frozen=True, slots=True)
class SanitizedI124Receipt:
    schema: str
    status: str
    purpose: str
    source_seal_sha256: str
    runtime_identity_sha256: str
    execution_identity_sha256: str
    resident_so_sha256: str
    resident_build_id: str
    runner_bin_sha256: str
    session_stage_telemetry_sha256: str
    ledger_token_sha256: str
    ledger_acquire_line_sha256: str
    ledger_release_line_sha256: str
    ready_max_resident_buffer_bytes: int
    ready_fd_baseline: int
    close_fd_count: int
    verified_fd_leak_delta: int
    rpcmem_alloc: int
    rpcmem_free: int
    transformer_token_step_count: int
    numeric_invoke_count: int
    embedding_invoke_count: int
    lm_head_select_invoke_count: int
    resident_append_count: int
    terminal_materialization_count: int
    diagnostic_materialization_count: int
    selection_materialization_count: int
    total_materialization_count: int
    host_hidden_ingress_count: int
    embedding_stage_allocation_count: int
    embedding_stage_h2d_count: int
    coordinate_count: int
    within_f_b7_count: int
    digest_exact_count: int
    measured_route_verified: bool
    complete_board_e2e: bool
    embeddings_execution: str
    lm_head_execution: str
    performance_gate_met: bool
    release_authorized: bool
    release_blocked: bool
    archive_sha256: str
    receipt_sha256: str


@dataclass(frozen=True, slots=True)
class PublishedI124Artifacts:
    archive_sha256: str
    receipt_sha256: str


def _fail() -> NoReturn:
    raise ActualI124ParentError(REFUSAL) from None


def _is_sha(value: object) -> bool:
    return bool(type(value) is str and len(value) == 64 and all(
        character in "0123456789abcdef" for character in value
    ))


def _canonical(value: object) -> bytes:
    try:
        return json.dumps(
            value, ensure_ascii=True, allow_nan=False, separators=(",", ":")
        ).encode("ascii") + b"\n"
    except BaseException:
        _fail()


def _sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_launch_seal(
    *, require_authorized: bool, expected_digest: object = None
) -> tuple[dict[str, Any], str]:
    try:
        raw = SEAL_PATH.read_bytes()
        seal = json.loads(raw)
        digest = hashlib.sha256(raw).hexdigest()
        if (
            type(seal) is not dict
            or _canonical(seal) != raw
            or seal.get("schema")
            != "helion.qualcomm.e2e_m11.i124.r1m_source_seal.v1"
            or seal.get("purpose") != PURPOSE
            or seal.get("expected_transformer_steps") != 22
            or seal.get("expected_numeric_invokes") != 5_868
            or seal.get("expected_embedding_invokes") != 22
            or seal.get("expected_lm_head_select_invokes") != 16
            or seal.get("expected_resident_appends") != 528
            or seal.get("expected_physical_materializations") != 48
            or seal.get("expected_coordinate_count") != 593
            or seal.get("expected_host_hidden_ingress_count") != 0
            or seal.get("expected_embedding_stage_allocations") != 2
            or seal.get("expected_embedding_stage_h2d") != 38
            or seal.get("expected_max_resident_buffer_bytes") != 167_772_160
            or seal.get("embeddings_execution")
            != "DEVICE_RESIDENT_MODE_530_TARGET"
            or seal.get("lm_head_execution")
            != "DEVICE_RESIDENT_MODE_531_TARGET"
            or seal.get("complete_board_e2e_target") is not True
            or seal.get("performance_gate_met") is not False
            or seal.get("release_blocked") is not True
            or seal.get("seal_self_excluded") is not True
            or type(seal.get("files")) is not dict
            or not REQUIRED_LOGICAL_PATHS <= set(seal["files"])
            or (require_authorized and (
                seal.get("board_run_authorized") is not True
                or expected_digest != digest
            ))
        ):
            _fail()
        repo_root = Path(__file__).resolve().parents[1]
        sibling_root = Path("/home/kevin/helion-torch-gapb-verify")
        for logical, expected in seal["files"].items():
            namespace, relative = logical.split(":", 1)
            path = Path(relative)
            root = repo_root if namespace == "repo" else sibling_root
            if (
                namespace not in ("repo", "sibling")
                or path.is_absolute()
                or ".." in path.parts
                or not _is_sha(expected)
                or _sha_file(root / path) != expected
            ):
                _fail()
        if seal["files"].get(i121_parent.LOCK_LOGICAL_PATH) != i121_parent.LOCK_SHA256:
            _fail()
        return seal, digest
    except ActualI124ParentError:
        raise
    except BaseException:
        _fail()


def open_i124_public_stack(**kwargs: Any) -> OpenedI124Stack:
    arguments = dict(kwargs)
    build_identity = arguments.pop("build_execution_identity", None)
    manifest = arguments.pop("source_seal_manifest", None)
    runtime = arguments.pop("runtime_identity", None)
    if not callable(build_identity) or type(manifest) is not dict or type(runtime) is not dict:
        _fail()
    opened = i124_session.open_i124_public_stack(**arguments)
    identity = build_identity(opened.ready, opened.telemetry)
    runtime_raw = json.dumps(runtime, sort_keys=True, separators=(",", ":")).encode(
        "ascii"
    )
    if (
        type(identity) is not dict
        or identity_binder.execution_identity_sha256(identity) == ""
        or identity["session_stage_telemetry_sha256"]
        != identity_binder.telemetry_sha256(opened.telemetry)
        or identity["ready_fd_baseline"] != opened.ready["fd_count"]
        or opened.ready.get("max_resident_buffer_bytes") != 167_772_160
        or hashlib.sha256(_canonical(manifest)).hexdigest()
        != identity["source_seal_sha256"]
        or hashlib.sha256(runtime_raw).hexdigest()
        != identity["runtime_identity_sha256"]
    ):
        _fail()
    return OpenedI124Stack(
        opened.session,
        opened.measured_runner,
        opened.ready,
        identity,
        opened.telemetry,
        manifest,
        runtime,
    )


def close_and_bind_session(session: object, ready: object) -> I124CloseOutcome:
    try:
        if (
            type(ready) is not dict
            or type(ready.get("session_id")) is not str
            or session.session_id != ready["session_id"]
            or ready.get("max_resident_buffer_bytes") != 167_772_160
        ):
            _fail()
        before = session._request_id
        raw = session.close()
        request_id = session._request_id
        if (
            type(before) is not int
            or request_id != before + 1
            or type(raw) is not dict
            or raw.get("domain_open") != 1
            or raw.get("domain_close") != 1
            or raw.get("invoke_ok") != 5_868
            or raw.get("invoke_fail") != 0
        ):
            _fail()
        binding = recovery.bind_ready_close_fd_baseline(
            ready,
            raw,
            expected_session_id=ready["session_id"],
            expected_request_id=request_id,
        )
        return I124CloseOutcome(
            binding,
            recovery.normalized_measured_close_stats(binding),
            ready["max_resident_buffer_bytes"],
        )
    except ActualI124ParentError:
        raise
    except BaseException:
        _fail()


def _comparison_valid(value: object) -> bool:
    try:
        passed = bool(
            value.within_f_b7_count == 593
            and value.generated_tokens_exact is True
            and value.embedding_requests_exact is True
            and value.measured_route_verified is True
        )
        return bool(
            type(value) is formal.I124NumericComparison
            and value.schema == formal.SCHEMA
            and value.status == (formal.STATUS_PASS if passed else formal.STATUS_FAIL)
            and value.coordinate_count == 593
            and 0 <= value.digest_exact_count <= 593
            and 0 <= value.within_f_b7_count <= 593
            and math.isfinite(value.max_abs)
            and value.max_abs >= 0.0
            and math.isfinite(value.max_rel)
            and value.max_rel >= 0.0
            and type(value.bitwise_diff_count) is int
            and value.bitwise_diff_count >= 0
            and type(value.reference_zero_observed_nonzero_count) is int
            and value.reference_zero_observed_nonzero_count >= 0
            and _is_sha(value.reference_joined_coordinates_sha256)
            and _is_sha(value.observed_joined_coordinates_sha256)
            and type(value.generated_tokens_exact) is bool
            and type(value.selection_logits_exact) is bool
            and type(value.embedding_requests_exact) is bool
            and value.measured_route_verified is True
            and value.complete_board_e2e is passed
            and value.performance_gate_met is False
            and value.release_blocked is True
        )
    except BaseException:
        return False


def build_sanitized_archive(
    comparison: formal.I124NumericComparison,
    captured: formal.LockedCapture,
    close: I124CloseOutcome,
    lock: lock_contract.BoardLockBinding,
    execution_identity: dict[str, object],
    source_seal_manifest: dict[str, object],
    runtime_identity: dict[str, object],
    session_stage_telemetry: recovery.RedactedSessionStageTelemetry,
) -> bytearray:
    if (
        not _comparison_valid(comparison)
        or type(captured) is not formal.LockedCapture
        or formal.validate_measured_i124(
            captured.receipt,
            captured.counters,
            captured.embedding,
            captured.selection,
            captured.result,
        ) is not True
        or type(close) is not I124CloseOutcome
        or type(lock) is not lock_contract.BoardLockBinding
        or close.binding.verified_fd_leak_delta != 0
        or close.binding.close_fd_count != close.binding.ready_fd_baseline
        or close.binding.rpcmem_alloc != close.binding.rpcmem_free
        or identity_binder.execution_identity_sha256(execution_identity) == ""
        or hashlib.sha256(_canonical(source_seal_manifest)).hexdigest()
        != execution_identity["source_seal_sha256"]
        or hashlib.sha256(json.dumps(
            runtime_identity, sort_keys=True, separators=(",", ":")
        ).encode("ascii")).hexdigest()
        != execution_identity["runtime_identity_sha256"]
        or identity_binder.telemetry_sha256(session_stage_telemetry)
        != execution_identity["session_stage_telemetry_sha256"]
    ):
        _fail()
    receipt = captured.receipt.with_session_close_stats(
        close.normalized_measured_close_stats
    )
    return bytearray(_canonical({
        "schema": SCHEMA,
        "purpose": PURPOSE,
        "comparison": asdict(comparison),
        "measured_receipt": asdict(receipt),
        "diagnostic_counters": asdict(captured.counters),
        "embedding_measurements": asdict(captured.embedding),
        "selection_measurements": asdict(captured.selection),
        "normalized_session_close_stats": close.normalized_measured_close_stats,
        "ready_max_resident_buffer_bytes": close.ready_max_resident_buffer_bytes,
        "ready_close": asdict(close.binding),
        "ledger": asdict(lock),
        "execution_identity": execution_identity,
        "execution_identity_sha256": identity_binder.execution_identity_sha256(
            execution_identity
        ),
        "source_seal_manifest": source_seal_manifest,
        "runtime_identity": runtime_identity,
        "session_stage_telemetry": asdict(session_stage_telemetry),
        "raw_capture_persisted": False,
        "raw_fd_persisted": False,
        "complete_board_e2e": comparison.complete_board_e2e,
        "release_blocked": True,
    }))


def build_receipt(
    comparison: formal.I124NumericComparison,
    close: I124CloseOutcome,
    lock: lock_contract.BoardLockBinding,
    execution_identity: dict[str, object],
    archive: bytearray,
) -> SanitizedI124Receipt:
    if (
        not _comparison_valid(comparison)
        or type(close) is not I124CloseOutcome
        or type(lock) is not lock_contract.BoardLockBinding
        or identity_binder.execution_identity_sha256(execution_identity) == ""
        or type(archive) is not bytearray
        or not archive
    ):
        _fail()
    binding = close.binding
    passed = comparison.status == formal.STATUS_PASS
    unsigned = SanitizedI124Receipt(
        SCHEMA,
        formal.STATUS_PASS if passed else formal.STATUS_FAIL,
        PURPOSE,
        execution_identity["source_seal_sha256"],
        execution_identity["runtime_identity_sha256"],
        identity_binder.execution_identity_sha256(execution_identity),
        execution_identity["resident_so_sha256"],
        execution_identity["resident_build_id"],
        execution_identity["runner_bin_sha256"],
        execution_identity["session_stage_telemetry_sha256"],
        lock.ledger_token_sha256,
        lock.acquire_line_sha256,
        lock.release_line_sha256,
        close.ready_max_resident_buffer_bytes,
        binding.ready_fd_baseline,
        binding.close_fd_count,
        binding.verified_fd_leak_delta,
        binding.rpcmem_alloc,
        binding.rpcmem_free,
        22, 5_868, 22, 16, 528, 16, 16, 16, 48, 0, 2, 38, 593,
        comparison.within_f_b7_count,
        comparison.digest_exact_count,
        True,
        passed,
        "DEVICE_RESIDENT_MODE_530_TARGET",
        "DEVICE_RESIDENT_MODE_531_TARGET",
        False,
        False,
        True,
        hashlib.sha256(archive).hexdigest(),
        "",
    )
    digest = hashlib.sha256(
        b"helion.qualcomm.e2e.m11.i124.receipt.v1\x00"
        + _canonical(asdict(unsigned))
    ).hexdigest()
    return replace(unsigned, receipt_sha256=digest)


def validate_sanitized_receipt(value: object, archive: object) -> bool:
    try:
        if type(value) is not SanitizedI124Receipt or type(archive) is not bytearray:
            return False
        expected = hashlib.sha256(
            b"helion.qualcomm.e2e.m11.i124.receipt.v1\x00"
            + _canonical(asdict(replace(value, receipt_sha256="")))
        ).hexdigest()
        return bool(
            value.schema == SCHEMA
            and value.status in (formal.STATUS_PASS, formal.STATUS_FAIL)
            and value.purpose == PURPOSE
            and all(_is_sha(getattr(value, name)) for name in (
                "source_seal_sha256", "runtime_identity_sha256",
                "execution_identity_sha256", "resident_so_sha256",
                "runner_bin_sha256", "session_stage_telemetry_sha256",
                "ledger_token_sha256", "ledger_acquire_line_sha256",
                "ledger_release_line_sha256", "archive_sha256",
                "receipt_sha256",
            ))
            and value.ready_max_resident_buffer_bytes == 167_772_160
            and value.ready_fd_baseline == value.close_fd_count
            and value.verified_fd_leak_delta == 0
            and value.rpcmem_alloc == value.rpcmem_free
            and value.transformer_token_step_count == 22
            and value.numeric_invoke_count == 5_868
            and value.embedding_invoke_count == 22
            and value.lm_head_select_invoke_count == 16
            and value.resident_append_count == 528
            and value.terminal_materialization_count == 16
            and value.diagnostic_materialization_count == 16
            and value.selection_materialization_count == 16
            and value.total_materialization_count == 48
            and value.host_hidden_ingress_count == 0
            and value.embedding_stage_allocation_count == 2
            and value.embedding_stage_h2d_count == 38
            and value.coordinate_count == 593
            and 0 <= value.within_f_b7_count <= 593
            and 0 <= value.digest_exact_count <= 593
            and value.measured_route_verified is True
            and value.complete_board_e2e is (value.status == formal.STATUS_PASS)
            and value.embeddings_execution == "DEVICE_RESIDENT_MODE_530_TARGET"
            and value.lm_head_execution == "DEVICE_RESIDENT_MODE_531_TARGET"
            and value.performance_gate_met is False
            and value.release_authorized is False
            and value.release_blocked is True
            and value.archive_sha256 == hashlib.sha256(archive).hexdigest()
            and value.receipt_sha256 == expected
        )
    except BaseException:
        return False


def validate_sanitized_archive(archive: object) -> bool:
    try:
        if type(archive) is not bytearray or not archive:
            return False
        value = json.loads(archive)
        if type(value) is not dict or _canonical(value) != bytes(archive):
            return False
        measured = value["measured_receipt"]
        invocations = measured["invocations"]
        identity = value["execution_identity"]
        inventory = tuple(sorted(Counter(
            item["kernel_id"] for item in invocations
        ).items()))
        comparison = value["comparison"]
        passed = bool(
            comparison["within_f_b7_count"] == 593
            and comparison["generated_tokens_exact"] is True
            and comparison["embedding_requests_exact"] is True
            and comparison["measured_route_verified"] is True
        )
        lm_head = [item for item in invocations if item["kernel_id"]
                   == "f_i124_tied_wte_lm_head_argmax_f32"]
        embeddings = [item for item in invocations if item["kernel_id"]
                      == "f_i123_embedding_lookup_add_f32"]
        wte = embeddings[0]["inputs"][0]
        feed = measured["prompt_token_ids"] + measured["generated_token_ids"][:-1]
        selected_starts = [1_596 + step * 267 for step in range(16)]
        transitions_exact = True
        for kind in ("key", "value"):
            for layer in range(12):
                label = f"{kind}_{layer:02d}"
                got = [
                    (item["kind"], item["before"], item["after"])
                    for item in measured["kv_append_transitions"]
                    if item["slab_label"] == label
                ]
                transitions_exact = transitions_exact and got == [
                    ("resident", position, position + 1)
                    for position in range(22)
                ]
        return bool(
            value["schema"] == SCHEMA
            and value["purpose"] == PURPOSE
            and value["raw_capture_persisted"] is False
            and value["raw_fd_persisted"] is False
            and value["ready_max_resident_buffer_bytes"] == 167_772_160
            and value["complete_board_e2e"] is passed
            and value["release_blocked"] is True
            and comparison["status"]
            == (formal.STATUS_PASS if passed else formal.STATUS_FAIL)
            and comparison["coordinate_count"] == 593
            and 0 <= comparison["within_f_b7_count"] <= 593
            and 0 <= comparison["digest_exact_count"] <= 593
            and math.isfinite(comparison["max_abs"])
            and comparison["max_abs"] >= 0.0
            and math.isfinite(comparison["max_rel"])
            and comparison["max_rel"] >= 0.0
            and type(comparison["bitwise_diff_count"]) is int
            and comparison["bitwise_diff_count"] >= 0
            and type(comparison["reference_zero_observed_nonzero_count"]) is int
            and comparison["reference_zero_observed_nonzero_count"] >= 0
            and _is_sha(comparison["reference_joined_coordinates_sha256"])
            and _is_sha(comparison["observed_joined_coordinates_sha256"])
            and comparison["complete_board_e2e"] is passed
            and hashlib.sha256(
                _canonical(value["source_seal_manifest"])
            ).hexdigest() == identity["source_seal_sha256"]
            and hashlib.sha256(json.dumps(
                value["runtime_identity"],
                sort_keys=True,
                separators=(",", ":"),
            ).encode("ascii")).hexdigest()
            == identity["runtime_identity_sha256"]
            and hashlib.sha256(
                _canonical(value["session_stage_telemetry"])
            ).hexdigest() == identity["session_stage_telemetry_sha256"]
            and value["execution_identity_sha256"]
            == identity_binder.execution_identity_sha256(identity)
            and len(invocations) == 5_868
            and inventory == formal.EXPECTED_INVENTORY
            and measured["materialize_count"] == 48
            and measured["resident_append_count"] == 528
            and len(measured["kv_append_transitions"]) == 528
            and transitions_exact
            and measured["decode_ingress_count"] == 0
            and measured["board_authoritative"] is True
            and measured["evidence_level"] == "MEASURED"
            and measured["same_session"] is True
            and measured["adb_in_window"] == 0
            and measured["all_tracked_resources_released"] is True
            and measured["context_live_allocations_after_request"] == 0
            and measured["session_close_stats"] == [
                list(item)
                for item in sorted(
                    value["normalized_session_close_stats"].items()
                )
            ]
            and measured["stage_resource_ref_counts"] == [
                ["key_slabs", 12], ["layer_norms", 25],
                ["value_slabs", 12], ["weights", 48],
            ]
            and measured["stage_arena_allocation_counts"] == [
                ["key_slabs", 1], ["layer_norms", 1],
                ["value_slabs", 1], ["weights", 36],
            ]
            and measured["final_append_positions"] == [22] * 24
            and value["embedding_measurements"] == {
                "stage_arena_allocation_count": 2,
                "stage_buffer_alloc_event_count": 2,
                "stage_buffer_copy_h2d_event_count": 38,
                "embedding_lookup_call_count": 22,
                "host_hidden_ingress_call_count": 0,
                "staged_resource_count": 1,
                "all_staged_resources_released": True,
            }
            and value["diagnostic_counters"] == {
                "slab_allocation_count": 2,
                "step_begin_count": 16,
                "destination_reservation_count": 576,
                "direct_producer_write_count": 576,
                "host_materialization_count": 16,
                "slab_release_count": 2,
            }
            and value["selection_measurements"] == {
                "lm_head_select_call_count": 16,
                "selection_materialization_count": 16,
            }
            and len(embeddings) == 22
            and len(lm_head) == 16
            and all(item["inputs"][0] == wte for item in embeddings)
            and all(
                item["requested_mode"] == item["reply_mode"] == 530
                and item["requested_M"] == feed[position]
                and item["requested_N"] == position
                and item["requested_K"] == 768
                and item["n_inputs"] == 2
                and [operand["span"] for operand in item["inputs"]]
                == [154_389_504, 3_145_728]
                and item["output"]["span"] == 3_072
                for position, item in enumerate(embeddings)
            )
            and all(
                invocations[step * 266] == embeddings[step]
                and embeddings[step]["output"]
                == invocations[step * 266 + 1]["inputs"][0]
                for step in range(6)
            )
            and all(
                invocations[start] == embeddings[step + 6]
                and embeddings[step + 6]["output"]
                == invocations[start + 1]["inputs"][0]
                and invocations[start + 266] == lm_head[step]
                and invocations[start + 265]["kernel_id"]
                == "f_a6_layernorm_f32"
                and invocations[start + 265]["output"]
                == lm_head[step]["inputs"][0]
                for step, start in enumerate(selected_starts)
            )
            and all(
                item["requested_mode"] == item["reply_mode"] == 531
                and item["requested_M"] == 1
                and item["requested_N"] == 50_257
                and item["requested_K"] == 768
                and item["n_inputs"] == 2
                and [operand["span"] for operand in item["inputs"]]
                == [3_072, 154_389_504]
                and item["inputs"][1] == wte
                and item["output"]["span"] == 201_032
                for item in lm_head
            )
            and all(
                item["board_authoritative"] is True
                and item["dsp_evidence_verified"] is True
                and item["rpc_rc"] == 0
                and item["abi_path"] == ABI_PATH_BOARD
                and item["canary_ok"] == 1
                and item["mapping"] == "hit"
                and item["mapping_status"] == abi.HEX_OK
                and item["evidence_rc"] == 0
                and item["evidence_abi_version"]
                == abi.RESIDENT_ENTRY_ABI_VERSION
                and item["evidence_magic"] == abi.RESIDENT_EVIDENCE_ABI_TAG
                and item["mode_binding_valid"] is True
                and item["session_identity_present"] is True
                and item["evidence_level"] == "MEASURED"
                and item["n_inputs"] == len(item["inputs"])
                and item["n_operands"] == len(item["inputs"]) + 1
                and item["output"] is not None
                and item["resident_invokes"] == index
                for index, item in enumerate(invocations, start=1)
            )
            and len({item["session_label"] for item in invocations}) == 1
            and value["ready_close"]["ready_fd_baseline"]
            == value["ready_close"]["close_fd_count"]
            and value["ready_close"]["verified_fd_leak_delta"] == 0
            and value["ready_close"]["rpcmem_alloc"]
            == value["ready_close"]["rpcmem_free"]
        )
    except BaseException:
        return False


def build_consumed_failure_receipt(
    *, phase: str, lock: lock_contract.BoardLockBinding | None,
    cleanup_exact: bool, source_seal_sha256: str,
) -> bytes:
    if (
        phase not in {
            "ACQUIRE", "SESSION", "SAMPLE", "CLOSE", "RELEASE",
            "COMPARE", "PUBLISH_REVERIFY", "PUBLISH",
        }
        or type(cleanup_exact) is not bool
        or not _is_sha(source_seal_sha256)
    ):
        _fail()
    value = {
        "schema": "qualcomm-e2e-m11-i124-r1m-consumed-failure-v1",
        "status": f"ATTEMPT_CONSUMED_{phase}_FAILURE",
        "purpose": PURPOSE,
        "source_seal_sha256": source_seal_sha256,
        "phase": phase,
        "cleanup_exact": cleanup_exact,
        "ledger_token_sha256": None if lock is None else lock.ledger_token_sha256,
        "ledger_acquire_line_sha256": None if lock is None else lock.acquire_line_sha256,
        "ledger_release_line_sha256": None if lock is None else lock.release_line_sha256,
        "raw_capture_persisted": False,
        "raw_fd_persisted": False,
        "release_blocked": True,
        "receipt_sha256": "",
    }
    value["receipt_sha256"] = hashlib.sha256(
        b"helion.qualcomm.e2e.m11.i124.failure.v1\x00" + _canonical(value)
    ).hexdigest()
    return _canonical(value)


def bind_i124_board_lock_lines(
    acquire_raw: object,
    release_raw: object,
    *,
    expected_pid: object,
    expected_git_tip: object,
) -> lock_contract.BoardLockBinding:
    def parse(raw: object) -> dict[str, object]:
        if type(raw) is not bytes or not raw.endswith(b"\n") or not raw.isascii():
            _fail()
        try:
            pairs = json.loads(
                raw.decode("ascii"),
                object_pairs_hook=lambda items: items,
                parse_float=lambda _value: _fail(),
                parse_constant=lambda _value: _fail(),
            )
        except ActualI124ParentError:
            raise
        except BaseException:
            _fail()
        value: dict[str, object] = {}
        for key, item in pairs:
            if type(key) is not str or key in value:
                _fail()
            value[key] = item
        if tuple(value) != lock_contract.LEDGER_FIELDS or _canonical(value) != raw:
            _fail()
        return value

    acquire, release = parse(acquire_raw), parse(release_raw)
    if (
        type(expected_pid) is not int
        or expected_pid <= 0
        or acquire["event"] != "ACQUIRE"
        or acquire["end_ts"] is not None
        or release["event"] != "RELEASE"
        or type(release["end_ts"]) is not str
        or any(
            acquire[name] != release[name]
            for name in lock_contract.LEDGER_FIELDS
            if name not in ("event", "end_ts")
        )
        or acquire["schema"] != "phase_f.board_lock.v1"
        or acquire["board_device"] != lock_contract.BOARD_DEVICE
        or acquire["holder"] != "A"
        or acquire["purpose"] != PURPOSE
        or acquire["measurement_kind"] != "correctness"
        or acquire["pid"] != expected_pid
        or type(expected_git_tip) is not str
        or not expected_git_tip
        or acquire["git_tip"] != expected_git_tip
        or type(acquire["token"]) is not str
        or not acquire["token"]
        or type(acquire["start_ts"]) is not str
        or release["end_ts"] <= acquire["start_ts"]
    ):
        _fail()
    return lock_contract.BoardLockBinding(
        hashlib.sha256(acquire["token"].encode("utf-8")).hexdigest(),
        acquire["start_ts"],
        release["end_ts"],
        hashlib.sha256(acquire_raw).hexdigest(),
        hashlib.sha256(release_raw).hexdigest(),
    )


def build_actual_run(
    *, verify_seal: Callable[[], object],
    prepare_reference: Callable[[], formal.PreparedReference],
    acquire_lock: Callable[[], object],
    open_stack: Callable[[], OpenedI124Stack],
    capture_once: Callable[[OpenedI124Stack], formal.LockedCapture],
    release_lock: Callable[[object], lock_contract.BoardLockBinding],
    publish: Callable[[bytearray, SanitizedI124Receipt], PublishedI124Artifacts],
    cleanup: Callable[[], None],
    publish_consumed_failure: Callable[
        [str, lock_contract.BoardLockBinding | None, bool], None
    ] | None = None,
    session_closed: Callable[[], None] | None = None,
) -> Callable[[], PublishedI124Artifacts]:
    used = False

    def run() -> PublishedI124Artifacts:
        nonlocal used
        if used:
            _fail()
        used = True
        reference = captured = None
        token = None
        archive = bytearray()
        succeeded = consumed = False
        binding = None
        phase = "SEAL"
        try:
            seal_binding = verify_seal()
            phase = "REFERENCE"
            reference = prepare_reference()
            phase = "REVERIFY"
            if verify_seal() != seal_binding:
                _fail()
            phase = "ACQUIRE"
            token = acquire_lock()
            consumed = True
            phase = "SESSION"
            opened = open_stack()
            phase = "SAMPLE"
            captured = capture_once(opened)
            phase = "CLOSE"
            close = close_and_bind_session(opened.session, opened.ready)
            if session_closed is not None:
                session_closed()
            phase = "RELEASE"
            binding = release_lock(token)
            token = None
            completed = captured
            phase = "COMPARE"
            comparison = formal.compare_after_lock_release(reference, captured)
            reference = captured = None
            archive = build_sanitized_archive(
                comparison, completed, close, binding,
                opened.execution_identity, opened.source_seal_manifest,
                opened.runtime_identity, opened.session_stage_telemetry,
            )
            receipt = build_receipt(
                comparison, close, binding, opened.execution_identity, archive
            )
            phase = "PUBLISH_REVERIFY"
            if verify_seal() != seal_binding:
                _fail()
            phase = "PUBLISH"
            result = publish(archive, receipt)
            if (
                type(result) is not PublishedI124Artifacts
                or result.archive_sha256 != receipt.archive_sha256
                or result.receipt_sha256 != receipt.receipt_sha256
            ):
                _fail()
            succeeded = True
            return result
        finally:
            if token is not None:
                try:
                    binding = release_lock(token)
                except BaseException:
                    pass
            if captured is not None:
                captured.abort_wipe()
            if reference is not None:
                reference.abort_wipe()
            archive[:] = bytes(len(archive))
            if not succeeded:
                cleanup_exact = True
                try:
                    cleanup()
                except BaseException:
                    cleanup_exact = False
                if consumed and publish_consumed_failure is not None:
                    try:
                        publish_consumed_failure(phase, binding, cleanup_exact)
                    except BaseException:
                        pass

    return run
