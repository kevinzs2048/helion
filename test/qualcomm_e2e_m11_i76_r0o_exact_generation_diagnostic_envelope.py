"""Pure canonical R0O exact-generation diagnostic envelope codec."""

from __future__ import annotations

import hashlib
import json
from typing import Final

from test import (
    qualcomm_e2e_m11_i59_r0h_resident_decode_coarse_boundary_diagnostic as i59,
)
from test import qualcomm_e2e_m11_i63_r0h_dual_reference_oracle_capture as i63


SCHEMA: Final = (
    "helion.qualcomm.e2e_m11.i76.r0o_exact_generation_diagnostic_envelope.v1"
)
RECEIPT_SCHEMA: Final = (
    "helion.qualcomm.e2e_m11.i76.r0o_exact_generation_receipt.v1"
)
STATUS: Final = "DIAGNOSTIC_EXACT_RELEASE_BLOCKED"
REFUSAL: Final = "I76_R0O_EXACT_GENERATION_DIAGNOSTIC_ENVELOPE_REFUSED"
RECEIPT_DOMAIN: Final = b"I76_R0O_EXACT_GENERATION_RECEIPT_V1\x00"
MAX_ENVELOPE_BYTES: Final = 64 * 1024
EXPECTED_GENERATED_TOKEN_IDS: Final = (198, 198)
EXPECTED_SELECTION_LOGITS_SHA256S: Final = (
    "aa89394a7cdf163a9780be293d33f906863ef44549901d102846506a78193462",
    "ed4a476abf3522ad49dc1cf9b829f1abba432251a3ca2b5ecf4e4173d0d041b9",
)
EXPECTED_IMPORTED_FINAL_HIDDEN_SHA256: Final = (
    "c952aaf793ca30cd1c51c18dd3fe5ce9308925bee2b984f7e95ba0849c62a51c"
)
EXPECTED_DECODE_INGRESS_SHA256S: Final = (
    "44b55a6e09de6dc5228571db8c79a9e650f619140d1064035f04687b4345d1cd",
)
EXPECTED_TERMINAL_SHA256: Final = (
    "b46a4dd3393403a57b97a93a522d648a87d6e14266dd2816fd4bf3bb07b8f192"
)
ENVELOPE_FIELDS: Final = (
    "schema",
    "coarse_boundary_diagnostic",
    "generation_receipt",
)
RECEIPT_FIELDS: Final = (
    "schema",
    "status",
    "diagnostic_only",
    "release_authorized",
    "coarse_boundary_diagnostic_sha256",
    "oracle_a_generation_witness",
    "oracle_b_generation_witness",
    "measured_generation_witness",
    "generation_exact",
    "generated_token_count",
    "selection_logits_count",
    "board_authoritative",
    "evidence_level",
    "control",
    "measured_decode_step_count",
    "physical_materialize_count",
    "logical_terminal_count",
    "resident_invoke_count",
    "seed_host_append_count",
    "resident_append_count",
    "kv_capacity",
    "all_resources_released",
    "live_allocations_after_request",
    "guard_opened_at",
    "guard_closed_at",
    "adb_in_window",
    "same_session",
    "runner_close_count",
    "root_cause_claimed",
    "release_claimed",
    "board_claimed",
    "release_blocked",
    "receipt_sha256",
)


class R0OExactGenerationDiagnosticEnvelopeRefusedError(RuntimeError):
    pass


def _refuse() -> None:
    raise R0OExactGenerationDiagnosticEnvelopeRefusedError(REFUSAL) from None


def _exact_object(value: object, names: tuple[str, ...]) -> dict[str, object]:
    if type(value) is not dict or tuple(value) != names:
        raise ValueError
    return value


def _reject_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError
        result[key] = value
    return result


def _reject_constant(_value: str) -> object:
    raise ValueError


def _witness_object(value: object) -> dict[str, object]:
    if i63.validate_generation_witness(value) is not True:
        raise ValueError
    assert type(value) is i63.R0HGenerationWitness
    return {
        "generated_token_ids": list(value.generated_token_ids),
        "selection_logits_sha256s": list(value.selection_logits_sha256s),
        "imported_final_hidden_sha256": value.imported_final_hidden_sha256,
        "decode_ingress_sha256s": list(value.decode_ingress_sha256s),
        "terminal_sha256": value.terminal_sha256,
    }


def _validate_witness_object(value: object) -> bool:
    try:
        item = _exact_object(value, i63.WITNESS_FIELDS)
        tokens = item["generated_token_ids"]
        logits = item["selection_logits_sha256s"]
        ingresses = item["decode_ingress_sha256s"]
        return (
            type(tokens) is list
            and len(tokens) == 2
            and all(
                type(token) is int and 0 <= token < 50257 for token in tokens
            )
            and type(logits) is list
            and len(logits) == 2
            and all(
                type(digest) is str
                and i59.SHA256_RE.fullmatch(digest) is not None
                for digest in logits
            )
            and type(item["imported_final_hidden_sha256"]) is str
            and i59.SHA256_RE.fullmatch(
                item["imported_final_hidden_sha256"]
            )
            is not None
            and type(ingresses) is list
            and len(ingresses) == 1
            and type(ingresses[0]) is str
            and i59.SHA256_RE.fullmatch(ingresses[0]) is not None
            and type(item["terminal_sha256"]) is str
            and i59.SHA256_RE.fullmatch(item["terminal_sha256"]) is not None
        )
    except BaseException:
        return False


def _expected_witness_object() -> dict[str, object]:
    return {
        "generated_token_ids": list(EXPECTED_GENERATED_TOKEN_IDS),
        "selection_logits_sha256s": list(
            EXPECTED_SELECTION_LOGITS_SHA256S
        ),
        "imported_final_hidden_sha256": (
            EXPECTED_IMPORTED_FINAL_HIDDEN_SHA256
        ),
        "decode_ingress_sha256s": list(EXPECTED_DECODE_INGRESS_SHA256S),
        "terminal_sha256": EXPECTED_TERMINAL_SHA256,
    }


def _receipt_payload(value: dict[str, object]) -> bytes:
    return json.dumps(
        {name: value[name] for name in RECEIPT_FIELDS[:-1]},
        ensure_ascii=True,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("ascii")


def _receipt_sha256(value: dict[str, object]) -> str:
    return hashlib.sha256(RECEIPT_DOMAIN + _receipt_payload(value)).hexdigest()


def validate_r0o_exact_generation_diagnostic_envelope(value: object) -> bool:
    try:
        envelope = _exact_object(value, ENVELOPE_FIELDS)
        coarse = envelope["coarse_boundary_diagnostic"]
        receipt = _exact_object(envelope["generation_receipt"], RECEIPT_FIELDS)
        a = receipt["oracle_a_generation_witness"]
        b = receipt["oracle_b_generation_witness"]
        measured = receipt["measured_generation_witness"]
        if (
            envelope["schema"] != SCHEMA
            or i59.validate_r0h_coarse_boundary_diagnostic(coarse) is not True
            or _validate_witness_object(a) is not True
            or _validate_witness_object(b) is not True
            or _validate_witness_object(measured) is not True
            or a != b
            or a != measured
            or a != _expected_witness_object()
            or receipt["schema"] != RECEIPT_SCHEMA
            or receipt["status"] != STATUS
            or receipt["diagnostic_only"] is not True
            or receipt["release_authorized"] is not False
            or receipt["generation_exact"] is not True
            or receipt["board_authoritative"] is not True
            or receipt["evidence_level"] != "MEASURED"
            or receipt["control"] is not False
            or receipt["all_resources_released"] is not True
            or receipt["same_session"] is not True
            or receipt["root_cause_claimed"] is not False
            or receipt["release_claimed"] is not False
            or receipt["board_claimed"] is not False
            or receipt["release_blocked"] is not True
            or coarse["claims"]
            != {
                "root_cause_claimed": False,
                "release_claimed": False,
                "board_claimed": False,
            }
            or coarse["release_blocked"] is not True
        ):
            return False
        int_names = (
            "generated_token_count",
            "selection_logits_count",
            "measured_decode_step_count",
            "physical_materialize_count",
            "logical_terminal_count",
            "resident_invoke_count",
            "seed_host_append_count",
            "resident_append_count",
            "kv_capacity",
            "live_allocations_after_request",
            "guard_opened_at",
            "guard_closed_at",
            "adb_in_window",
            "runner_close_count",
        )
        return (
            all(type(receipt[name]) is int for name in int_names)
            and tuple(receipt[name] for name in int_names[:9])
            == (2, 2, 1, 40, 1, 433, 168, 24, 8)
            and receipt["live_allocations_after_request"] == 0
            and receipt["guard_opened_at"] >= 0
            and receipt["guard_closed_at"] > receipt["guard_opened_at"]
            and receipt["adb_in_window"] == 0
            and receipt["runner_close_count"] == 0
            and measured["decode_ingress_sha256s"]
            == [coarse["pre_ln_resident"]["ingress"]["measured_sha256"]]
            and measured["terminal_sha256"]
            == coarse["terminal_anchor"]["measured_sha256"]
            and receipt["coarse_boundary_diagnostic_sha256"]
            == i59.canonical_r0h_coarse_boundary_sha256(coarse)
            and type(receipt["receipt_sha256"]) is str
            and i59.SHA256_RE.fullmatch(receipt["receipt_sha256"]) is not None
            and receipt["receipt_sha256"] == _receipt_sha256(receipt)
        )
    except BaseException:
        return False


def compose_r0o_exact_generation_diagnostic_envelope(
    *,
    coarse_boundary_diagnostic: object,
    oracle_a_generation_witness: object,
    oracle_b_generation_witness: object,
    measured_generation_witness: object,
    board_authoritative: object,
    evidence_level: object,
    control: object,
    measured_decode_step_count: object,
    physical_materialize_count: object,
    logical_terminal_count: object,
    resident_invoke_count: object,
    seed_host_append_count: object,
    resident_append_count: object,
    kv_capacity: object,
    all_resources_released: object,
    live_allocations_after_request: object,
    guard_opened_at: object,
    guard_closed_at: object,
    adb_in_window: object,
    same_session: object,
    runner_close_count: object,
) -> dict[str, object]:
    try:
        coarse_snapshot = json.loads(
            i59.canonical_r0h_coarse_boundary_diagnostic(
                coarse_boundary_diagnostic
            ).decode("ascii")
        )
        receipt: dict[str, object] = {
            "schema": RECEIPT_SCHEMA,
            "status": STATUS,
            "diagnostic_only": True,
            "release_authorized": False,
            "coarse_boundary_diagnostic_sha256": (
                i59.canonical_r0h_coarse_boundary_sha256(
                    coarse_snapshot
                )
            ),
            "oracle_a_generation_witness": _witness_object(
                oracle_a_generation_witness
            ),
            "oracle_b_generation_witness": _witness_object(
                oracle_b_generation_witness
            ),
            "measured_generation_witness": _witness_object(
                measured_generation_witness
            ),
            "generation_exact": True,
            "generated_token_count": 2,
            "selection_logits_count": 2,
            "board_authoritative": board_authoritative,
            "evidence_level": evidence_level,
            "control": control,
            "measured_decode_step_count": measured_decode_step_count,
            "physical_materialize_count": physical_materialize_count,
            "logical_terminal_count": logical_terminal_count,
            "resident_invoke_count": resident_invoke_count,
            "seed_host_append_count": seed_host_append_count,
            "resident_append_count": resident_append_count,
            "kv_capacity": kv_capacity,
            "all_resources_released": all_resources_released,
            "live_allocations_after_request": live_allocations_after_request,
            "guard_opened_at": guard_opened_at,
            "guard_closed_at": guard_closed_at,
            "adb_in_window": adb_in_window,
            "same_session": same_session,
            "runner_close_count": runner_close_count,
            "root_cause_claimed": False,
            "release_claimed": False,
            "board_claimed": False,
            "release_blocked": True,
            "receipt_sha256": "0" * 64,
        }
        receipt["receipt_sha256"] = _receipt_sha256(receipt)
        result = {
            "schema": SCHEMA,
            "coarse_boundary_diagnostic": coarse_snapshot,
            "generation_receipt": receipt,
        }
        if validate_r0o_exact_generation_diagnostic_envelope(result) is not True:
            raise ValueError
        return result
    except BaseException:
        _refuse()


def canonical_r0o_exact_generation_diagnostic_envelope(value: object) -> bytes:
    try:
        if validate_r0o_exact_generation_diagnostic_envelope(value) is not True:
            raise ValueError
        payload = json.dumps(
            value,
            ensure_ascii=True,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("ascii") + b"\n"
        if len(payload) > MAX_ENVELOPE_BYTES:
            raise ValueError
        return payload
    except BaseException:
        _refuse()


def parse_r0o_exact_generation_diagnostic_envelope(
    value: object,
) -> dict[str, object]:
    try:
        if (
            type(value) is not bytes
            or not 0 < len(value) <= MAX_ENVELOPE_BYTES
            or not value.isascii()
        ):
            raise ValueError
        result = json.loads(
            value.decode("ascii"),
            object_pairs_hook=_reject_pairs,
            parse_constant=_reject_constant,
        )
        if (
            validate_r0o_exact_generation_diagnostic_envelope(result) is not True
            or canonical_r0o_exact_generation_diagnostic_envelope(result) != value
        ):
            raise ValueError
        return result
    except BaseException:
        _refuse()
