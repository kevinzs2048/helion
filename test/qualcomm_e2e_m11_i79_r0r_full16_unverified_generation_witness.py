"""Pure release-blocked witness for one unverified full-16 result."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any


SCHEMA = "qualcomm-e2e-m11-i79-r0r-full16-unverified-generation-witness-v1"
STATUS = "DIAGNOSTIC_FULL16_UNVERIFIED_CONTENT_RELEASE_BLOCKED"
SCOPE = "M8 explicit experimental canonical-prefix resume orchestration"
CONTRACT_ID = "board_free_experimental_canonical_prefix_resume_only.v1"
DOMAIN = b"helion.qualcomm.e2e.m11.i79.r0r.full16-unverified-witness.v1"
REFUSAL = "i79 full16 unverified generation witness refused"
MAX_CANONICAL_BYTES = 32768
GPT2_VOCAB_SIZE = 50257
PROMPT = (464, 360, 4303, 4539, 262, 19887, 13)
FIELD_ORDER = (
    "schema",
    "status",
    "diagnostic_only",
    "release_authorized",
    "prompt_token_ids",
    "generated_token_ids",
    "all_token_ids",
    "max_new_tokens",
    "eos_token_id",
    "finish_reason",
    "canonical_prefix_seeded",
    "canonical_prefix_host_to_resident_row_count",
    "resident_decode_token_step_count",
    "resident_decode_terminal_materialization_count",
    "decode_ingress_sha256s",
    "selection_logits_sha256s",
    "imported_final_hidden_sha256",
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
    "root_cause_claimed",
    "release_claimed",
    "board_claimed",
    "release_blocked",
    "witness_sha256",
)
_LOWER_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class Full16UnverifiedGenerationWitnessError(ValueError):
    """The pure i79 witness contract was violated."""


def _fail() -> None:
    raise Full16UnverifiedGenerationWitnessError(REFUSAL) from None


def _token_list(value: Any, *, length: int) -> bool:
    return (
        type(value) is list
        and len(value) == length
        and all(
            type(token_id) is int and 0 <= token_id < GPT2_VOCAB_SIZE
            for token_id in value
        )
    )


def _digest_list(value: Any, *, length: int) -> bool:
    return (
        type(value) is list
        and len(value) == length
        and all(
            type(digest) is str
            and _LOWER_SHA256.fullmatch(digest) is not None
            for digest in value
        )
    )


def _canonical_unchecked(value: dict[str, Any]) -> bytes:
    try:
        encoded = json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("ascii") + b"\n"
    except (TypeError, ValueError, UnicodeError):
        _fail()
    if len(encoded) > MAX_CANONICAL_BYTES:
        _fail()
    return encoded


def _expected_hash(value: dict[str, Any]) -> str:
    unsigned = {name: value[name] for name in FIELD_ORDER[:-1]}
    return hashlib.sha256(DOMAIN + b"\x00" + _canonical_unchecked(unsigned)).hexdigest()


def _validate_or_raise(value: Any) -> None:
    try:
        if type(value) is not dict:
            _fail()
        if not all(type(key) is str for key in value):
            _fail()
        if tuple(value) != FIELD_ORDER:
            _fail()
        prompt = value["prompt_token_ids"]
        generated = value["generated_token_ids"]
        all_tokens = value["all_token_ids"]
        scalar_checks = (
            value["schema"] == SCHEMA and type(value["schema"]) is str,
            value["status"] == STATUS and type(value["status"]) is str,
            value["diagnostic_only"] is True,
            value["release_authorized"] is False,
            value["max_new_tokens"] == 16
            and type(value["max_new_tokens"]) is int,
            value["eos_token_id"] is None,
            value["finish_reason"] == "max_new_tokens"
            and type(value["finish_reason"]) is str,
            value["canonical_prefix_seeded"] is True,
            value["canonical_prefix_host_to_resident_row_count"] == 168
            and type(
                value["canonical_prefix_host_to_resident_row_count"]
            ) is int,
            value["resident_decode_token_step_count"] == 15
            and type(value["resident_decode_token_step_count"]) is int,
            value["resident_decode_terminal_materialization_count"] == 15
            and type(
                value["resident_decode_terminal_materialization_count"]
            ) is int,
            value["orchestration_scope"] == SCOPE
            and type(value["orchestration_scope"]) is str,
            value["orchestration_contract_id"] == CONTRACT_ID
            and type(value["orchestration_contract_id"]) is str,
        )
        if not all(scalar_checks):
            _fail()
        if not _token_list(prompt, length=7) or tuple(prompt) != PROMPT:
            _fail()
        if not _token_list(generated, length=16):
            _fail()
        if not _token_list(all_tokens, length=23):
            _fail()
        if all_tokens != prompt + generated:
            _fail()
        if not _digest_list(value["decode_ingress_sha256s"], length=15):
            _fail()
        if not _digest_list(value["selection_logits_sha256s"], length=16):
            _fail()
        if (
            type(value["imported_final_hidden_sha256"]) is not str
            or _LOWER_SHA256.fullmatch(
                value["imported_final_hidden_sha256"]
            ) is None
        ):
            _fail()
        for name in (
            "high_performance",
            "product_route_eligible",
            "default_route_eligible",
            "device_execution_claimed",
            "m7_current_run_reproduced",
            "executor_provenance_verified",
            "canonical_prefix_equivalence_claimed",
            "root_cause_claimed",
            "release_claimed",
            "board_claimed",
        ):
            if value[name] is not False:
                _fail()
        if value["m7_evidence_basis_only"] is not True:
            _fail()
        if value["release_blocked"] is not True:
            _fail()
        if (
            type(value["witness_sha256"]) is not str
            or _LOWER_SHA256.fullmatch(value["witness_sha256"]) is None
            or value["witness_sha256"] != _expected_hash(value)
        ):
            _fail()
    except Full16UnverifiedGenerationWitnessError:
        raise
    except BaseException:
        _fail()


def validate_full16_unverified_generation_witness(value: Any) -> bool:
    try:
        _validate_or_raise(value)
    except BaseException:
        return False
    return True


def compose_full16_unverified_generation_witness(
    *,
    prompt_token_ids: Any,
    generated_token_ids: Any,
    all_token_ids: Any,
    max_new_tokens: Any,
    eos_token_id: Any,
    finish_reason: Any,
    canonical_prefix_seeded: Any,
    canonical_prefix_host_to_resident_row_count: Any,
    resident_decode_token_step_count: Any,
    resident_decode_terminal_materialization_count: Any,
    decode_ingress_sha256s: Any,
    selection_logits_sha256s: Any,
    imported_final_hidden_sha256: Any,
    high_performance: Any,
    product_route_eligible: Any,
    default_route_eligible: Any,
    device_execution_claimed: Any,
    m7_evidence_basis_only: Any,
    m7_current_run_reproduced: Any,
    executor_provenance_verified: Any,
    canonical_prefix_equivalence_claimed: Any,
    orchestration_scope: Any,
    orchestration_contract_id: Any,
) -> dict[str, Any]:
    try:
        if any(
            type(sequence) is not tuple
            for sequence in (
                prompt_token_ids,
                generated_token_ids,
                all_token_ids,
                decode_ingress_sha256s,
                selection_logits_sha256s,
            )
        ):
            _fail()
        value: dict[str, Any] = {
            "schema": SCHEMA,
            "status": STATUS,
            "diagnostic_only": True,
            "release_authorized": False,
            "prompt_token_ids": list(prompt_token_ids),
            "generated_token_ids": list(generated_token_ids),
            "all_token_ids": list(all_token_ids),
            "max_new_tokens": max_new_tokens,
            "eos_token_id": eos_token_id,
            "finish_reason": finish_reason,
            "canonical_prefix_seeded": canonical_prefix_seeded,
            "canonical_prefix_host_to_resident_row_count": (
                canonical_prefix_host_to_resident_row_count
            ),
            "resident_decode_token_step_count": (
                resident_decode_token_step_count
            ),
            "resident_decode_terminal_materialization_count": (
                resident_decode_terminal_materialization_count
            ),
            "decode_ingress_sha256s": list(decode_ingress_sha256s),
            "selection_logits_sha256s": list(selection_logits_sha256s),
            "imported_final_hidden_sha256": imported_final_hidden_sha256,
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
            "root_cause_claimed": False,
            "release_claimed": False,
            "board_claimed": False,
            "release_blocked": True,
            "witness_sha256": "",
        }
    except BaseException:
        _fail()
    value["witness_sha256"] = _expected_hash(value)
    if validate_full16_unverified_generation_witness(value) is not True:
        _fail()
    return value


def canonical_full16_unverified_generation_witness(value: Any) -> bytes:
    if validate_full16_unverified_generation_witness(value) is not True:
        _fail()
    return _canonical_unchecked(value)


def parse_full16_unverified_generation_witness(raw: Any) -> dict[str, Any]:
    if type(raw) is not bytes or len(raw) > MAX_CANONICAL_BYTES:
        _fail()

    def pairs_hook(pairs: list[tuple[Any, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, item in pairs:
            if type(key) is not str or key in result:
                _fail()
            result[key] = item
        return result

    def reject_number(_value: str) -> Any:
        _fail()

    try:
        parsed = json.loads(
            raw.decode("ascii"),
            object_pairs_hook=pairs_hook,
            parse_float=reject_number,
            parse_constant=reject_number,
        )
    except Full16UnverifiedGenerationWitnessError:
        raise
    except BaseException:
        _fail()
    if validate_full16_unverified_generation_witness(parsed) is not True:
        _fail()
    if _canonical_unchecked(parsed) != raw:
        _fail()
    return parsed
