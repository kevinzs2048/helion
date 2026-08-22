"""Redacted transactional telemetry for the post-open FULL16 lifecycle."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import re
from typing import Any, Final, NoReturn


SCHEMA: Final = "helion.qualcomm.e2e_m11.i96.r0z_post_open_telemetry.v1"
PURPOSE: Final = "M11-R0M-POST-OPEN-FAILURE-LOCALIZATION"
OUTPUT_PATH: Final = "/home/kevin/m11_r0m_i96_post_open_redacted_evidence.json"
ATTEMPT_BUDGET: Final = 1
MAX_BYTES: Final = 64 * 1024
EVENTS: Final = ("ENTERED", "PASSED", "FAILED")
STAGES: Final = (
    "measured_bridge",
    "generation",
    "guard_close",
    "live_input_stable",
    "receipt_build",
    "capture_package_validate",
    "collector_state_validate",
    "collector_count_validate",
    "collector_coordinate_validate",
    "generation_receipt_validate",
    "receipt_live_input_stable",
    "artifact_compose_validate",
    "witness_validate",
    "diagnostic_envelope_compose",
    "generation_receipt_compose",
    "bridge_result_validate",
    "live_result_type",
    "live_result_validate",
    "runner_close_count",
    "live_allocation_query",
    "live_allocation_validate",
    "session_close",
    "session_close_stats",
    "session_close_count",
    "resource_cleanup",
    "cleanup_evidence",
    "cleanup_count",
    "result_writer",
    "persist",
    "persist_type",
    "persist_validate",
    "fallback_live_allocation",
    "fallback_session_close",
    "fallback_cleanup",
    "resource_counts_exact",
    "finalize",
    "route_terminal",
)
FAILING_CHECKS: Final = (
    "exception",
    "wrong_type",
    "validator_false",
    "runner_close_count_nonzero",
    "live_allocation_nonzero",
    "call_count_mismatch",
    "close_stats_invalid",
    "cleanup_evidence_invalid",
    "capture_package_invalid",
    "collector_state_not_finalized",
    "collector_count_nonzero",
    "collector_coordinate_present",
    "generation_result_shape",
    "receipt_shape",
    "receipt_header",
    "materialize_count",
    "seed_host_append_count",
    "resident_append_count",
    "kv_capacity",
    "kv_transitions",
    "decode_ingress_count",
    "legacy_invoke_count",
    "resident_invoke_count",
    "invoke_inventory",
    "prompt_tokens",
    "generated_tokens",
    "generated_token_count",
    "selection_logits_count",
    "canonical_prefix_seeded",
    "decode_ingress_position",
    "decode_ingress_token",
    "generation_seeded",
    "generation_seed_rows",
    "generation_decode_steps",
    "resident_decode_steps",
    "generation_materializations",
    "terminal_materializations",
    "stage_resource_counts",
    "resources_released",
    "guard_bounds",
    "adb_in_window",
    "same_session",
    "session_close_exact",
    "classification",
    "live_input_drift",
    "artifact_invalid",
    "witness_invalid",
    "oracle_mismatch",
    "persist_invalid",
    "finalize_false",
    "recorder_failure",
)
DETAIL_KEYS: Final = (
    "actual",
    "expected",
    "attempted",
    "succeeded",
)
TELEMETRY_FIELDS: Final = (
    "schema",
    "purpose",
    "output_path",
    "attempt_budget",
    "events",
    "terminal",
    "success",
)
EVENT_FIELDS: Final = (
    "sequence",
    "stage",
    "event",
    "failing_check",
    "error_class_sha256",
    "details",
    "redacted",
)
RECORDER_FIELDS: Final = ("record", "finalize")
FULL16_BRIDGE_SUCCESS_STAGES: Final = (
    "generation",
    "bridge_result_validate",
)
I85_NORMAL_SUCCESS_STAGES: Final = tuple(
    stage
    for stage in STAGES[
        STAGES.index("live_result_type") : STAGES.index("finalize") + 1
    ]
    if not stage.startswith("fallback_")
)
REQUIRED_SUCCESS_STAGES: Final = (
    *FULL16_BRIDGE_SUCCESS_STAGES,
    *I85_NORMAL_SUCCESS_STAGES,
)
_SHA256_RE: Final = re.compile(r"[0-9a-f]{64}")
REFUSAL: Final = "i96 post-open telemetry refused"


class I96PostOpenTelemetryError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class RedactedPostOpenEvent:
    sequence: int
    stage: str
    event: str
    failing_check: str | None
    error_class_sha256: str | None
    details: tuple[tuple[str, bool | int], ...]
    redacted: bool


@dataclass(frozen=True, slots=True)
class RedactedPostOpenTelemetry:
    schema: str
    purpose: str
    output_path: str
    attempt_budget: int
    events: tuple[RedactedPostOpenEvent, ...]
    terminal: bool
    success: bool


@dataclass(frozen=True, slots=True)
class PostOpenStageRecorder:
    record: object
    finalize: object


def _fail() -> NoReturn:
    raise I96PostOpenTelemetryError(REFUSAL) from None


def exception_class_sha256(error: Any) -> str:
    try:
        if not isinstance(error, BaseException):
            raise TypeError
        error_type = type(error)
        identity = error_type.__module__ + "." + error_type.__qualname__
        if not identity or not identity.isascii():
            raise ValueError
        return hashlib.sha256(identity.encode("ascii")).hexdigest()
    except BaseException:
        _fail()


def _valid_details(value: object) -> bool:
    return bool(
        type(value) is tuple
        and len(value) <= len(DETAIL_KEYS)
        and tuple(key for key, _item in value)
        == tuple(sorted(key for key, _item in value))
        and len({key for key, _item in value}) == len(value)
        and all(
            type(pair) is tuple
            and len(pair) == 2
            and type(pair[0]) is str
            and pair[0] in DETAIL_KEYS
            and type(pair[1]) in (bool, int)
            for pair in value
        )
    )


def validate_post_open_event(value: object) -> bool:
    try:
        if (
            type(value) is not RedactedPostOpenEvent
            or tuple(type(value).__dataclass_fields__) != EVENT_FIELDS
            or type(value.sequence) is not int
            or value.sequence < 0
            or type(value.stage) is not str
            or value.stage not in STAGES
            or type(value.event) is not str
            or value.event not in EVENTS
            or value.redacted is not True
            or not _valid_details(value.details)
        ):
            return False
        if value.event == "FAILED":
            return bool(
                type(value.failing_check) is str
                and value.failing_check in FAILING_CHECKS
                and (
                    value.error_class_sha256 is None
                    or (
                        type(value.error_class_sha256) is str
                        and _SHA256_RE.fullmatch(value.error_class_sha256)
                        is not None
                    )
                )
            )
        return (
            value.failing_check is None
            and value.error_class_sha256 is None
        )
    except BaseException:
        return False


def validate_post_open_telemetry(value: object) -> bool:
    try:
        if not (
            type(value) is RedactedPostOpenTelemetry
            and tuple(type(value).__dataclass_fields__) == TELEMETRY_FIELDS
            and value.schema == SCHEMA
            and value.purpose == PURPOSE
            and value.output_path == OUTPUT_PATH
            and value.attempt_budget == ATTEMPT_BUDGET
            and type(value.events) is tuple
            and value.events
            and all(
                validate_post_open_event(event)
                and event.sequence == index
                for index, event in enumerate(value.events)
            )
            and type(value.terminal) is bool
            and type(value.success) is bool
        ):
            return False
        terminal_events = tuple(
            event for event in value.events if event.stage == "route_terminal"
        )
        if value.terminal:
            if (
                len(terminal_events) != 1
                or value.events[-1] is not terminal_events[0]
                or terminal_events[0].event
                != ("PASSED" if value.success else "FAILED")
            ):
                return False
        elif terminal_events or value.success is not False:
            return False
        open_stage: str | None = None
        completed: set[str] = set()
        last_order = -1
        failed = False
        child_failed = False
        outer_entered = False
        outer_closed = False
        cleanup_order = (
            "guard_close",
            "live_allocation_query",
            "live_allocation_validate",
            "session_close",
            "session_close_stats",
            "session_close_count",
            "resource_cleanup",
            "cleanup_evidence",
            "cleanup_count",
            "fallback_live_allocation",
            "fallback_session_close",
            "fallback_cleanup",
            "resource_counts_exact",
            "finalize",
            "route_terminal",
        )
        last_cleanup_order = -1
        for event in value.events:
            stage = event.stage
            if stage == "route_terminal":
                if open_stage is not None or outer_entered is not outer_closed:
                    return False
                if event.event == "FAILED":
                    failed = True
                continue
            if stage == "measured_bridge":
                if event.event == "ENTERED":
                    if outer_entered or outer_closed or failed:
                        return False
                    outer_entered = True
                else:
                    if not outer_entered or outer_closed or open_stage is not None:
                        return False
                    outer_closed = True
                    if event.event == "PASSED" and child_failed:
                        return False
                    if event.event == "FAILED":
                        failed = True
                continue
            if failed and stage not in cleanup_order:
                return False
            order = STAGES.index(stage)
            if stage not in cleanup_order and order < last_order:
                return False
            if stage in cleanup_order:
                cleanup_index = cleanup_order.index(stage)
                if cleanup_index < last_cleanup_order:
                    return False
                last_cleanup_order = cleanup_index
            if event.event == "ENTERED":
                if open_stage is not None or stage in completed:
                    return False
                open_stage = stage
                last_order = max(last_order, order)
            else:
                if open_stage != stage:
                    return False
                open_stage = None
                completed.add(stage)
                if event.event == "FAILED":
                    failed = True
                    if not outer_closed:
                        child_failed = True
        return bool(
            outer_entered
            and (not value.terminal or open_stage is None)
            and (not value.terminal or outer_closed)
            and (
                not value.terminal
                or value.success
                or completed.issuperset(
                    {"resource_counts_exact", "finalize"}
                )
            )
            and (
                not value.terminal
                or value.success
                is (
                    not failed
                    and value.events[-1].event == "PASSED"
                    and completed.issuperset(REQUIRED_SUCCESS_STAGES)
                )
            )
        )
    except BaseException:
        return False


def canonical_post_open_telemetry(value: Any) -> bytes:
    try:
        if validate_post_open_telemetry(value) is not True:
            raise TypeError
        payload = {
            "schema": value.schema,
            "purpose": value.purpose,
            "output_path": value.output_path,
            "attempt_budget": value.attempt_budget,
            "events": [
                {
                    "sequence": event.sequence,
                    "stage": event.stage,
                    "event": event.event,
                    "failing_check": event.failing_check,
                    "error_class_sha256": event.error_class_sha256,
                    "details": [list(pair) for pair in event.details],
                    "redacted": event.redacted,
                }
                for event in value.events
            ],
            "terminal": value.terminal,
            "success": value.success,
        }
        encoded = json.dumps(
            payload,
            ensure_ascii=True,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("ascii") + b"\n"
        if not 0 < len(encoded) <= MAX_BYTES:
            raise ValueError
        return encoded
    except BaseException:
        _fail()


def parse_post_open_telemetry(payload: Any) -> RedactedPostOpenTelemetry:
    try:
        if type(payload) is not bytes or not 0 < len(payload) <= MAX_BYTES:
            raise TypeError
        def reject_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
            result: dict[str, object] = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError
                result[key] = value
            return result

        def reject_constant(_value: str) -> NoReturn:
            raise ValueError

        decoded = json.loads(
            payload.decode("ascii"),
            object_pairs_hook=reject_pairs,
            parse_constant=reject_constant,
        )
        if type(decoded) is not dict or tuple(sorted(decoded)) != tuple(
            sorted(TELEMETRY_FIELDS)
        ):
            raise ValueError
        events = []
        for item in decoded["events"]:
            if type(item) is not dict or tuple(sorted(item)) != tuple(
                sorted(EVENT_FIELDS)
            ):
                raise ValueError
            details = tuple(
                (pair[0], pair[1])
                for pair in item["details"]
                if type(pair) is list and len(pair) == 2
            )
            if len(details) != len(item["details"]):
                raise ValueError
            events.append(
                RedactedPostOpenEvent(
                    item["sequence"],
                    item["stage"],
                    item["event"],
                    item["failing_check"],
                    item["error_class_sha256"],
                    details,
                    item["redacted"],
                )
            )
        result = RedactedPostOpenTelemetry(
            decoded["schema"],
            decoded["purpose"],
            decoded["output_path"],
            decoded["attempt_budget"],
            tuple(events),
            decoded["terminal"],
            decoded["success"],
        )
        if (
            validate_post_open_telemetry(result) is not True
            or canonical_post_open_telemetry(result) != payload
        ):
            raise ValueError
        return result
    except BaseException:
        _fail()


def build_injected_post_open_stage_recorder(*, write_telemetry: Any) -> object:
    try:
        if not callable(write_telemetry):
            raise TypeError
        events: list[RedactedPostOpenEvent] = []
        terminal = False

        def record(
            stage: Any,
            event: Any,
            *,
            failing_check: Any = None,
            error: Any = None,
            details: Any = (),
        ) -> bool:
            nonlocal terminal
            try:
                if terminal or type(stage) is not str or stage not in STAGES:
                    raise ValueError
                digest = (
                    exception_class_sha256(error)
                    if error is not None
                    else None
                )
                candidate = RedactedPostOpenEvent(
                    len(events),
                    stage,
                    event,
                    failing_check,
                    digest,
                    details,
                    True,
                )
                if validate_post_open_event(candidate) is not True:
                    raise ValueError
                candidate_events = (*events, candidate)
                snapshot = RedactedPostOpenTelemetry(
                    SCHEMA,
                    PURPOSE,
                    OUTPUT_PATH,
                    ATTEMPT_BUDGET,
                    candidate_events,
                    False,
                    False,
                )
                if (
                    validate_post_open_telemetry(snapshot) is not True
                    or write_telemetry(snapshot) is not True
                ):
                    raise ValueError
                events.append(candidate)
                return True
            except BaseException:
                _fail()

        def finalize(success: Any) -> bool:
            nonlocal terminal
            try:
                if terminal or type(success) is not bool:
                    raise ValueError
                terminal = True
                terminal_event = RedactedPostOpenEvent(
                    len(events),
                    "route_terminal",
                    "PASSED" if success else "FAILED",
                    None if success else "validator_false",
                    None,
                    (),
                    True,
                )
                if validate_post_open_event(terminal_event) is not True:
                    raise ValueError
                candidate_events = (*events, terminal_event)
                value = RedactedPostOpenTelemetry(
                    SCHEMA,
                    PURPOSE,
                    OUTPUT_PATH,
                    ATTEMPT_BUDGET,
                    candidate_events,
                    True,
                    success,
                )
                if validate_post_open_telemetry(value) is not True:
                    raise ValueError
                if write_telemetry(value) is not True:
                    raise ValueError
                events.append(terminal_event)
                return True
            except BaseException:
                _fail()

        result = PostOpenStageRecorder(record, finalize)
        if tuple(type(result).__dataclass_fields__) != RECORDER_FIELDS:
            raise TypeError
        return result
    except BaseException:
        _fail()
