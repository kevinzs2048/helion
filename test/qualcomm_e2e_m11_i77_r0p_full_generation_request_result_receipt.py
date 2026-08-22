"""Pure full generation request/result receipt over the sealed I76 evidence."""

from __future__ import annotations

import hashlib
import json
from typing import Final

from test import (
    qualcomm_e2e_m11_i76_r0o_exact_generation_diagnostic_envelope as i76,
)


SCHEMA: Final = (
    "helion.qualcomm.e2e_m11.i77.r0p_full_generation_request_result_envelope.v1"
)
RECEIPT_SCHEMA: Final = (
    "helion.qualcomm.e2e_m11.i77.r0p_full_generation_request_result_receipt.v1"
)
STATUS: Final = "DIAGNOSTIC_FULL_GENERATION_REQUEST_RESULT_EXACT_RELEASE_BLOCKED"
REQUEST_SEMANTICS: Final = "DIAGNOSTIC_PUBLIC_STYLE_GENERATION_REQUEST_RESULT"
REFUSAL: Final = "I77_R0P_FULL_GENERATION_REQUEST_RESULT_RECEIPT_REFUSED"
RECEIPT_DOMAIN: Final = b"I77_R0P_FULL_GENERATION_REQUEST_RESULT_RECEIPT_V1\x00"
MAX_ENVELOPE_BYTES: Final = 256 * 1024
EXPECTED_PROMPT_TOKEN_IDS: Final = (464, 360, 4303, 4539, 262, 19887, 13)
EXPECTED_GENERATED_TOKEN_IDS: Final = i76.EXPECTED_GENERATED_TOKEN_IDS
EXPECTED_ALL_TOKEN_IDS: Final = (
    *EXPECTED_PROMPT_TOKEN_IDS,
    *EXPECTED_GENERATED_TOKEN_IDS,
)
EXPECTED_MAX_NEW_TOKENS: Final = 2
EXPECTED_EOS_TOKEN_ID: Final = None
EXPECTED_FINISH_REASON: Final = "max_new_tokens"
EXPECTED_SEED_ROW_COUNT: Final = 168
EXPECTED_ORCHESTRATION_SCOPE: Final = (
    "M8 explicit experimental canonical-prefix resume orchestration"
)
EXPECTED_ORCHESTRATION_CONTRACT_ID: Final = (
    "board_free_experimental_canonical_prefix_resume_only.v1"
)
ENVELOPE_FIELDS: Final = (
    "schema",
    "exact_generation_diagnostic_envelope",
    "full_generation_request_result_receipt",
)
RECEIPT_FIELDS: Final = (
    "schema",
    "status",
    "request_semantics",
    "diagnostic_only",
    "release_authorized",
    "prompt_token_ids",
    "max_new_tokens",
    "eos_token_id",
    "generated_token_ids",
    "all_token_ids",
    "finish_reason",
    "canonical_prefix_seeded",
    "canonical_prefix_host_to_resident_row_count",
    "resident_decode_token_step_count",
    "resident_decode_terminal_materialization_count",
    "decode_ingress_sha256s",
    "selection_logits_sha256s",
    "imported_final_hidden_sha256",
    "terminal_sha256",
    "high_performance",
    "product_route_eligible",
    "default_route_eligible",
    "device_execution_claimed",
    "m7_evidence_basis_only",
    "m7_current_run_reproduced",
    "executor_provenance_verified",
    "canonical_prefix_equivalence_claimed",
    "orchestration_scope",
    "orchestration_contract_id",
    "coarse_boundary_diagnostic_sha256",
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
    "exact_generation_diagnostic_envelope_sha256",
    "receipt_sha256",
)
RECEIPT_STRING_FIELDS: Final = (
    "schema",
    "status",
    "request_semantics",
    "finish_reason",
    "imported_final_hidden_sha256",
    "terminal_sha256",
    "orchestration_scope",
    "orchestration_contract_id",
    "coarse_boundary_diagnostic_sha256",
    "evidence_level",
    "exact_generation_diagnostic_envelope_sha256",
    "receipt_sha256",
)
RESULT_POLICY_BOOL_FIELDS: Final = (
    "high_performance",
    "product_route_eligible",
    "default_route_eligible",
    "device_execution_claimed",
    "m7_evidence_basis_only",
    "m7_current_run_reproduced",
    "executor_provenance_verified",
    "canonical_prefix_equivalence_claimed",
)
NESTED_MIRROR_FIELDS: Final = (
    "coarse_boundary_diagnostic_sha256",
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
)
MIRRORED_STRING_FIELDS: Final = (
    "coarse_boundary_diagnostic_sha256",
    "evidence_level",
)
MIRRORED_INT_FIELDS: Final = (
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
MIRRORED_BOOL_FIELDS: Final = (
    "board_authoritative",
    "control",
    "all_resources_released",
    "same_session",
    "root_cause_claimed",
    "release_claimed",
    "board_claimed",
    "release_blocked",
)


class R0PFullGenerationRequestResultReceiptRefusedError(RuntimeError):
    pass


def _refuse() -> None:
    raise R0PFullGenerationRequestResultReceiptRefusedError(REFUSAL) from None


def _exact_object(value: object, fields: tuple[str, ...]) -> dict[str, object]:
    if (
        type(value) is not dict
        or tuple(value) != fields
        or any(type(key) is not str for key in value)
    ):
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


def _copy_i76(value: object) -> tuple[dict[str, object], bytes]:
    if i76.validate_r0o_exact_generation_diagnostic_envelope(value) is not True:
        raise ValueError
    payload = i76.canonical_r0o_exact_generation_diagnostic_envelope(value)
    copied = json.loads(
        payload.decode("ascii"),
        object_pairs_hook=_reject_pairs,
        parse_constant=_reject_constant,
    )
    if (
        type(copied) is not dict
        or i76.validate_r0o_exact_generation_diagnostic_envelope(copied)
        is not True
        or i76.canonical_r0o_exact_generation_diagnostic_envelope(copied)
        != payload
    ):
        raise ValueError
    return copied, payload


def _receipt_payload(value: dict[str, object]) -> bytes:
    return json.dumps(
        {name: value[name] for name in RECEIPT_FIELDS[:-1]},
        ensure_ascii=True,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("ascii")


def _receipt_sha256(value: dict[str, object]) -> str:
    return hashlib.sha256(RECEIPT_DOMAIN + _receipt_payload(value)).hexdigest()


def validate_r0p_full_generation_request_result_receipt(value: object) -> bool:
    try:
        envelope = _exact_object(value, ENVELOPE_FIELDS)
        nested, nested_payload = _copy_i76(
            envelope["exact_generation_diagnostic_envelope"]
        )
        receipt = _exact_object(
            envelope["full_generation_request_result_receipt"],
            RECEIPT_FIELDS,
        )
        nested_receipt = _exact_object(
            nested["generation_receipt"],
            i76.RECEIPT_FIELDS,
        )
        witnesses = tuple(
            _exact_object(nested_receipt[name], i76.i63.WITNESS_FIELDS)
            for name in (
                "oracle_a_generation_witness",
                "oracle_b_generation_witness",
                "measured_generation_witness",
            )
        )
        prompt = receipt["prompt_token_ids"]
        generated = receipt["generated_token_ids"]
        all_tokens = receipt["all_token_ids"]
        ingress = receipt["decode_ingress_sha256s"]
        logits = receipt["selection_logits_sha256s"]
        if (
            type(envelope["schema"]) is not str
            or envelope["schema"] != SCHEMA
            or any(
                type(receipt[name]) is not str
                for name in RECEIPT_STRING_FIELDS
            )
            or receipt["schema"] != RECEIPT_SCHEMA
            or receipt["status"] != STATUS
            or receipt["request_semantics"] != REQUEST_SEMANTICS
            or receipt["diagnostic_only"] is not True
            or receipt["release_authorized"] is not False
            or type(prompt) is not list
            or tuple(prompt) != EXPECTED_PROMPT_TOKEN_IDS
            or any(type(token) is not int for token in prompt)
            or type(receipt["max_new_tokens"]) is not int
            or receipt["max_new_tokens"] != EXPECTED_MAX_NEW_TOKENS
            or receipt["eos_token_id"] is not EXPECTED_EOS_TOKEN_ID
            or type(generated) is not list
            or tuple(generated) != EXPECTED_GENERATED_TOKEN_IDS
            or any(type(token) is not int for token in generated)
            or type(all_tokens) is not list
            or tuple(all_tokens) != EXPECTED_ALL_TOKEN_IDS
            or any(type(token) is not int for token in all_tokens)
            or all_tokens != prompt + generated
            or receipt["finish_reason"] != EXPECTED_FINISH_REASON
            or receipt["canonical_prefix_seeded"] is not True
            or type(receipt["canonical_prefix_host_to_resident_row_count"])
            is not int
            or receipt["canonical_prefix_host_to_resident_row_count"]
            != EXPECTED_SEED_ROW_COUNT
            or type(receipt["resident_decode_token_step_count"]) is not int
            or receipt["resident_decode_token_step_count"] != 1
            or type(
                receipt["resident_decode_terminal_materialization_count"]
            )
            is not int
            or receipt["resident_decode_terminal_materialization_count"] != 1
            or type(ingress) is not list
            or tuple(ingress) != i76.EXPECTED_DECODE_INGRESS_SHA256S
            or any(type(digest) is not str for digest in ingress)
            or type(logits) is not list
            or tuple(logits) != i76.EXPECTED_SELECTION_LOGITS_SHA256S
            or any(type(digest) is not str for digest in logits)
            or receipt["imported_final_hidden_sha256"]
            != i76.EXPECTED_IMPORTED_FINAL_HIDDEN_SHA256
            or receipt["terminal_sha256"] != i76.EXPECTED_TERMINAL_SHA256
            or receipt["high_performance"] is not False
            or receipt["product_route_eligible"] is not False
            or receipt["default_route_eligible"] is not False
            or receipt["device_execution_claimed"] is not False
            or receipt["m7_evidence_basis_only"] is not True
            or receipt["m7_current_run_reproduced"] is not False
            or receipt["executor_provenance_verified"] is not False
            or receipt["canonical_prefix_equivalence_claimed"] is not False
            or receipt["orchestration_scope"] != EXPECTED_ORCHESTRATION_SCOPE
            or receipt["orchestration_contract_id"]
            != EXPECTED_ORCHESTRATION_CONTRACT_ID
            or witnesses[0] != witnesses[1]
            or witnesses[0] != witnesses[2]
            or witnesses[2]["generated_token_ids"] != generated
            or witnesses[2]["selection_logits_sha256s"] != logits
            or witnesses[2]["imported_final_hidden_sha256"]
            != receipt["imported_final_hidden_sha256"]
            or witnesses[2]["decode_ingress_sha256s"] != ingress
            or witnesses[2]["terminal_sha256"] != receipt["terminal_sha256"]
            or receipt["exact_generation_diagnostic_envelope_sha256"]
            != hashlib.sha256(nested_payload).hexdigest()
            or receipt["receipt_sha256"] != _receipt_sha256(receipt)
        ):
            return False
        return (
            all(
                type(receipt[name]) is str
                and receipt[name] == nested_receipt[name]
                for name in MIRRORED_STRING_FIELDS
            )
            and all(
                type(receipt[name]) is int
                and type(nested_receipt[name]) is int
                and receipt[name] == nested_receipt[name]
                for name in MIRRORED_INT_FIELDS
            )
            and all(
                type(receipt[name]) is bool
                and type(nested_receipt[name]) is bool
                and receipt[name] is nested_receipt[name]
                for name in MIRRORED_BOOL_FIELDS
            )
            and receipt["diagnostic_only"]
            is nested_receipt["diagnostic_only"]
            and receipt["release_authorized"]
            is nested_receipt["release_authorized"]
            and receipt["board_authoritative"] is True
            and receipt["evidence_level"] == "MEASURED"
            and receipt["control"] is False
            and receipt["generated_token_count"] == len(generated) == 2
            and receipt["selection_logits_count"] == len(logits) == 2
            and receipt["measured_decode_step_count"]
            == receipt["resident_decode_token_step_count"]
            and receipt["logical_terminal_count"]
            == receipt["resident_decode_terminal_materialization_count"]
            and receipt["seed_host_append_count"]
            == receipt["canonical_prefix_host_to_resident_row_count"]
            and receipt["all_resources_released"] is True
            and receipt["live_allocations_after_request"] == 0
            and receipt["guard_opened_at"] >= 0
            and receipt["guard_closed_at"] > receipt["guard_opened_at"]
            and receipt["adb_in_window"] == 0
            and receipt["same_session"] is True
            and receipt["runner_close_count"] == 0
            and receipt["root_cause_claimed"] is False
            and receipt["release_claimed"] is False
            and receipt["board_claimed"] is False
            and receipt["release_blocked"] is True
        )
    except BaseException:
        return False


def compose_r0p_full_generation_request_result_receipt(
    *,
    exact_generation_diagnostic_envelope: object,
    prompt_token_ids: object,
    generated_token_ids: object,
    all_token_ids: object,
    max_new_tokens: object,
    eos_token_id: object,
    finish_reason: object,
    canonical_prefix_seeded: object,
    canonical_prefix_host_to_resident_row_count: object,
    resident_decode_token_step_count: object,
    resident_decode_terminal_materialization_count: object,
    decode_ingress_sha256s: object,
    selection_logits_sha256s: object,
    imported_final_hidden_sha256: object,
    terminal_sha256: object,
    high_performance: object,
    product_route_eligible: object,
    default_route_eligible: object,
    device_execution_claimed: object,
    m7_evidence_basis_only: object,
    m7_current_run_reproduced: object,
    executor_provenance_verified: object,
    canonical_prefix_equivalence_claimed: object,
    orchestration_scope: object,
    orchestration_contract_id: object,
) -> dict[str, object]:
    try:
        nested, nested_payload = _copy_i76(
            exact_generation_diagnostic_envelope
        )
        nested_receipt = _exact_object(
            nested["generation_receipt"],
            i76.RECEIPT_FIELDS,
        )
        receipt: dict[str, object] = {
            "schema": RECEIPT_SCHEMA,
            "status": STATUS,
            "request_semantics": REQUEST_SEMANTICS,
            "diagnostic_only": nested_receipt["diagnostic_only"],
            "release_authorized": nested_receipt["release_authorized"],
            "prompt_token_ids": list(prompt_token_ids),  # type: ignore[arg-type]
            "max_new_tokens": max_new_tokens,
            "eos_token_id": eos_token_id,
            "generated_token_ids": list(generated_token_ids),  # type: ignore[arg-type]
            "all_token_ids": list(all_token_ids),  # type: ignore[arg-type]
            "finish_reason": finish_reason,
            "canonical_prefix_seeded": canonical_prefix_seeded,
            "canonical_prefix_host_to_resident_row_count": (
                canonical_prefix_host_to_resident_row_count
            ),
            "resident_decode_token_step_count": resident_decode_token_step_count,
            "resident_decode_terminal_materialization_count": (
                resident_decode_terminal_materialization_count
            ),
            "decode_ingress_sha256s": list(  # type: ignore[arg-type]
                decode_ingress_sha256s
            ),
            "selection_logits_sha256s": list(  # type: ignore[arg-type]
                selection_logits_sha256s
            ),
            "imported_final_hidden_sha256": imported_final_hidden_sha256,
            "terminal_sha256": terminal_sha256,
            "high_performance": high_performance,
            "product_route_eligible": product_route_eligible,
            "default_route_eligible": default_route_eligible,
            "device_execution_claimed": device_execution_claimed,
            "m7_evidence_basis_only": m7_evidence_basis_only,
            "m7_current_run_reproduced": m7_current_run_reproduced,
            "executor_provenance_verified": executor_provenance_verified,
            "canonical_prefix_equivalence_claimed": (
                canonical_prefix_equivalence_claimed
            ),
            "orchestration_scope": orchestration_scope,
            "orchestration_contract_id": orchestration_contract_id,
            **{
                name: nested_receipt[name]
                for name in NESTED_MIRROR_FIELDS
            },
            "exact_generation_diagnostic_envelope_sha256": hashlib.sha256(
                nested_payload
            ).hexdigest(),
            "receipt_sha256": "",
        }
        if tuple(receipt) != RECEIPT_FIELDS:
            raise ValueError
        receipt["receipt_sha256"] = _receipt_sha256(receipt)
        result = {
            "schema": SCHEMA,
            "exact_generation_diagnostic_envelope": nested,
            "full_generation_request_result_receipt": receipt,
        }
        if validate_r0p_full_generation_request_result_receipt(result) is not True:
            raise ValueError
        return result
    except BaseException:
        _refuse()


def canonical_r0p_full_generation_request_result_receipt(
    value: object,
) -> bytes:
    try:
        if validate_r0p_full_generation_request_result_receipt(value) is not True:
            raise ValueError
        payload = json.dumps(
            value,
            ensure_ascii=True,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("ascii") + b"\n"
        if not 0 < len(payload) <= MAX_ENVELOPE_BYTES or not payload.isascii():
            raise ValueError
        return payload
    except BaseException:
        _refuse()


def parse_r0p_full_generation_request_result_receipt(
    value: object,
) -> dict[str, object]:
    try:
        if (
            type(value) is not bytes
            or not 0 < len(value) <= MAX_ENVELOPE_BYTES
            or not value.isascii()
        ):
            raise ValueError
        decoded = json.loads(
            value.decode("ascii"),
            object_pairs_hook=_reject_pairs,
            parse_constant=_reject_constant,
        )
        if (
            type(decoded) is not dict
            or validate_r0p_full_generation_request_result_receipt(decoded)
            is not True
            or canonical_r0p_full_generation_request_result_receipt(decoded)
            != value
        ):
            raise ValueError
        return decoded
    except BaseException:
        _refuse()
