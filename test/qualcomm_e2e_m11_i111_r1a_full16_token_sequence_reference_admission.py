"""Fail-closed off-board admission for the I110 full-16 token sequence."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Final, NoReturn

from test import qualcomm_e2e_m11_i82_r0u_durable_full16_artifact as i82


SCHEMA: Final = "qualcomm-e2e-m11-i111-r1a-full16-token-sequence-admission-v1"
DOMAIN: Final = b"helion.qualcomm.e2e.m11.i111.r1a.token-sequence-admission.v1"
ORACLE_SCHEMA: Final = (
    "qualcomm-e2e-m11-i111-r1a-independent-full16-token-sequence-oracle-v1"
)
ORACLE_DOMAIN: Final = b"helion.qualcomm.e2e.m11.i111.r1a.token-sequence-oracle.v1"
REFUSAL: Final = "i111 r1a full16 token sequence admission refused"
MAX_CANONICAL_BYTES: Final = 16_384
M2_SOURCE_SHA256: Final = (
    "2ae93c13ae7409ce9fb70a69f437111190e419ecd330f8472f0990e8698a7577"
)
REPRESENTATION_LABEL: Final = "REPRESENTATION_MISMATCH_DISCLOSED"
GOAL_LABEL: Final = (
    "board_free_q8_short_sequential_m1_numeric_reference_reproduction_only"
)
EXECUTION_LABEL: Final = "OBTAINED_UNDER_SEQUENTIAL_PREFILL"
EXPECTED_I110_FILE_SHA256: Final = (
    "8f28007c27c7b655786fef448c8795ec6f35cf71cff0ff96a7afc87bef010e7b"
)
EXPECTED_I110_ARTIFACT_SHA256: Final = (
    "d942aa42283a8f07dbc895e716b169a054752081e4b1f05e7585df83091781f3"
)
EXPECTED_I110_WITNESS_SHA256: Final = (
    "71a8780124d33b112dfbf519e4697dc70471b00e3d11b209e0459082eb7af889"
)
EXPECTED_PROMPT: Final = (464, 360, 4303, 4539, 262, 19887, 13)
EXPECTED_TOKENS: Final = (
    198,
    198,
    464,
    360,
    4303,
    318,
    257,
    13905,
    2891,
    326,
    460,
    307,
    973,
    284,
    4331,
    262,
)
ORACLE_FIELD_ORDER: Final = (
    "schema",
    "source_sha256",
    "goal_label",
    "execution_label",
    "representation_label",
    "prompt_token_ids",
    "max_new_tokens",
    "eos_token_id",
    "finish_reason",
    "generated_token_ids",
    "oracle_sha256",
)
FIELD_ORDER: Final = (
    "schema",
    "status",
    "classification",
    "diagnostic_only",
    "oracle_sha256",
    "i110_file_sha256",
    "i110_artifact_sha256",
    "i110_witness_sha256",
    "prompt_token_ids",
    "max_new_tokens",
    "eos_token_id",
    "finish_reason",
    "generated_token_ids",
    "all_token_ids",
    "selection_logits_count",
    "token_sequence_reference_admitted",
    "full16_logits_independently_verified",
    "full16_numeric_equivalence_verified",
    "full16_content_verified",
    "product_route_eligible",
    "default_route_eligible",
    "device_execution_claimed",
    "executor_provenance_verified",
    "canonical_prefix_equivalence_claimed",
    "release_authorized",
    "release_claimed",
    "root_cause_claimed",
    "release_blocked",
    "receipt_sha256",
)
_LOWER_SHA256: Final = re.compile(r"^[0-9a-f]{64}$")


class Full16TokenSequenceAdmissionError(ValueError):
    """The I111 R1A admission contract was violated."""


def _fail() -> NoReturn:
    raise Full16TokenSequenceAdmissionError(REFUSAL) from None


def _canonical_unchecked(value: dict[str, Any]) -> bytes:
    try:
        encoded = json.dumps(
            value,
            ensure_ascii=True,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("ascii") + b"\n"
    except BaseException:
        _fail()
    if not 0 < len(encoded) <= MAX_CANONICAL_BYTES:
        _fail()
    return encoded


def _exact_string(value: Any, expected: str) -> bool:
    return type(value) is str and value == expected


def _exact_int(value: Any, expected: int) -> bool:
    return type(value) is int and value == expected


def _exact_tokens(value: Any, expected: tuple[int, ...]) -> bool:
    return (
        type(value) is list
        and len(value) == len(expected)
        and all(type(item) is int for item in value)
        and tuple(value) == expected
    )


def _oracle_sha256(value: dict[str, Any]) -> str:
    unsigned = {name: value[name] for name in ORACLE_FIELD_ORDER[:-1]}
    return hashlib.sha256(
        ORACLE_DOMAIN + b"\x00" + _canonical_unchecked(unsigned)
    ).hexdigest()


def _validate_oracle_or_raise(value: Any) -> None:
    try:
        if type(value) is not dict or tuple(value) != ORACLE_FIELD_ORDER:
            _fail()
        if not all(type(key) is str for key in value):
            _fail()
        if not all(
            (
                _exact_string(value["schema"], ORACLE_SCHEMA),
                _exact_string(value["source_sha256"], M2_SOURCE_SHA256),
                _exact_string(value["goal_label"], GOAL_LABEL),
                _exact_string(value["execution_label"], EXECUTION_LABEL),
                _exact_string(
                    value["representation_label"], REPRESENTATION_LABEL
                ),
                _exact_tokens(value["prompt_token_ids"], EXPECTED_PROMPT),
                _exact_int(value["max_new_tokens"], 16),
                value["eos_token_id"] is None,
                _exact_string(value["finish_reason"], "max_new_tokens"),
                _exact_tokens(value["generated_token_ids"], EXPECTED_TOKENS),
            )
        ):
            _fail()
        if (
            type(value["oracle_sha256"]) is not str
            or _LOWER_SHA256.fullmatch(value["oracle_sha256"]) is None
            or value["oracle_sha256"] != _oracle_sha256(value)
        ):
            _fail()
    except Full16TokenSequenceAdmissionError:
        raise
    except BaseException:
        _fail()


def build_full16_token_sequence_reference_oracle() -> dict[str, Any]:
    value: dict[str, Any] = {
        "schema": ORACLE_SCHEMA,
        "source_sha256": M2_SOURCE_SHA256,
        "goal_label": GOAL_LABEL,
        "execution_label": EXECUTION_LABEL,
        "representation_label": REPRESENTATION_LABEL,
        "prompt_token_ids": list(EXPECTED_PROMPT),
        "max_new_tokens": 16,
        "eos_token_id": None,
        "finish_reason": "max_new_tokens",
        "generated_token_ids": list(EXPECTED_TOKENS),
        "oracle_sha256": "",
    }
    value["oracle_sha256"] = _oracle_sha256(value)
    _validate_oracle_or_raise(value)
    return value


def canonical_full16_token_sequence_reference_oracle(value: Any) -> bytes:
    _validate_oracle_or_raise(value)
    return _canonical_unchecked(value)


def parse_full16_token_sequence_reference_oracle(raw: Any) -> dict[str, Any]:
    value = _parse_canonical_object(raw)
    _validate_oracle_or_raise(value)
    return value


def _receipt_sha256(value: dict[str, Any]) -> str:
    unsigned = {name: value[name] for name in FIELD_ORDER[:-1]}
    return hashlib.sha256(DOMAIN + b"\x00" + _canonical_unchecked(unsigned)).hexdigest()


def _validate_receipt_or_raise(value: Any) -> None:
    try:
        if type(value) is not dict or tuple(value) != FIELD_ORDER:
            _fail()
        if not all(type(key) is str for key in value):
            _fail()
        oracle = build_full16_token_sequence_reference_oracle()
        exact = (
            _exact_string(value["schema"], SCHEMA),
            _exact_string(
                value["status"],
                "TOKEN_SEQUENCE_REFERENCE_ADMITTED_CONTENT_RELEASE_BLOCKED",
            ),
            _exact_string(
                value["classification"],
                "OFFBOARD_INDEPENDENT_FULL16_TOKEN_SEQUENCE_REFERENCE_ONLY",
            ),
            value["diagnostic_only"] is True,
            _exact_string(value["oracle_sha256"], oracle["oracle_sha256"]),
            _exact_string(
                value["i110_file_sha256"], EXPECTED_I110_FILE_SHA256
            ),
            _exact_string(
                value["i110_artifact_sha256"],
                EXPECTED_I110_ARTIFACT_SHA256,
            ),
            _exact_string(
                value["i110_witness_sha256"],
                EXPECTED_I110_WITNESS_SHA256,
            ),
            _exact_tokens(value["prompt_token_ids"], EXPECTED_PROMPT),
            _exact_int(value["max_new_tokens"], 16),
            value["eos_token_id"] is None,
            _exact_string(value["finish_reason"], "max_new_tokens"),
            _exact_tokens(value["generated_token_ids"], EXPECTED_TOKENS),
            _exact_tokens(
                value["all_token_ids"], EXPECTED_PROMPT + EXPECTED_TOKENS
            ),
            _exact_int(value["selection_logits_count"], 16),
            value["token_sequence_reference_admitted"] is True,
            value["full16_logits_independently_verified"] is False,
            value["full16_numeric_equivalence_verified"] is False,
            value["full16_content_verified"] is False,
            value["product_route_eligible"] is False,
            value["default_route_eligible"] is False,
            value["device_execution_claimed"] is False,
            value["executor_provenance_verified"] is False,
            value["canonical_prefix_equivalence_claimed"] is False,
            value["release_authorized"] is False,
            value["release_claimed"] is False,
            value["root_cause_claimed"] is False,
            value["release_blocked"] is True,
        )
        if not all(exact):
            _fail()
        for name in (
            "oracle_sha256",
            "i110_file_sha256",
            "i110_artifact_sha256",
            "i110_witness_sha256",
            "receipt_sha256",
        ):
            if (
                type(value[name]) is not str
                or _LOWER_SHA256.fullmatch(value[name]) is None
            ):
                _fail()
        if value["receipt_sha256"] != _receipt_sha256(value):
            _fail()
    except Full16TokenSequenceAdmissionError:
        raise
    except BaseException:
        _fail()


def validate_full16_token_sequence_admission(value: Any) -> bool:
    try:
        _validate_receipt_or_raise(value)
    except BaseException:
        return False
    return True


def admit_i110_full16_token_sequence(artifact_raw: Any) -> dict[str, Any]:
    """Admit only the archived I110 token sequence, never full content."""
    try:
        if type(artifact_raw) is not bytes:
            _fail()
        file_sha256 = hashlib.sha256(artifact_raw).hexdigest()
        if file_sha256 != EXPECTED_I110_FILE_SHA256:
            _fail()
        artifact = i82.parse_durable_full16_artifact(artifact_raw)
        if i82.canonical_durable_full16_artifact(artifact) != artifact_raw:
            _fail()
        oracle = build_full16_token_sequence_reference_oracle()
        witness = artifact["full16_unverified_generation_witness"]
        generated = witness["generated_token_ids"]
        prompt = witness["prompt_token_ids"]
        if (
            artifact["artifact_sha256"] != EXPECTED_I110_ARTIFACT_SHA256
            or artifact["board_authoritative"] is not True
            or artifact["full16_content_verified"] is not False
            or artifact["release_authorized"] is not False
            or artifact["release_claimed"] is not False
            or artifact["release_blocked"] is not True
            or witness["witness_sha256"] != EXPECTED_I110_WITNESS_SHA256
            or prompt != list(EXPECTED_PROMPT)
            or witness["max_new_tokens"] != 16
            or witness["eos_token_id"] is not None
            or witness["finish_reason"] != "max_new_tokens"
            or generated != list(EXPECTED_TOKENS)
            or witness["all_token_ids"] != list(EXPECTED_PROMPT + EXPECTED_TOKENS)
            or len(witness["selection_logits_sha256s"]) != 16
            or witness["device_execution_claimed"] is not False
            or witness["executor_provenance_verified"] is not False
            or witness["canonical_prefix_equivalence_claimed"] is not False
            or witness["release_authorized"] is not False
            or witness["release_claimed"] is not False
            or witness["release_blocked"] is not True
        ):
            _fail()
        receipt: dict[str, Any] = {
            "schema": SCHEMA,
            "status": (
                "TOKEN_SEQUENCE_REFERENCE_ADMITTED_CONTENT_RELEASE_BLOCKED"
            ),
            "classification": (
                "OFFBOARD_INDEPENDENT_FULL16_TOKEN_SEQUENCE_REFERENCE_ONLY"
            ),
            "diagnostic_only": True,
            "oracle_sha256": oracle["oracle_sha256"],
            "i110_file_sha256": file_sha256,
            "i110_artifact_sha256": artifact["artifact_sha256"],
            "i110_witness_sha256": witness["witness_sha256"],
            "prompt_token_ids": list(prompt),
            "max_new_tokens": witness["max_new_tokens"],
            "eos_token_id": witness["eos_token_id"],
            "finish_reason": witness["finish_reason"],
            "generated_token_ids": list(generated),
            "all_token_ids": list(witness["all_token_ids"]),
            "selection_logits_count": len(witness["selection_logits_sha256s"]),
            "token_sequence_reference_admitted": True,
            "full16_logits_independently_verified": False,
            "full16_numeric_equivalence_verified": False,
            "full16_content_verified": False,
            "product_route_eligible": False,
            "default_route_eligible": False,
            "device_execution_claimed": False,
            "executor_provenance_verified": False,
            "canonical_prefix_equivalence_claimed": False,
            "release_authorized": False,
            "release_claimed": False,
            "root_cause_claimed": False,
            "release_blocked": True,
            "receipt_sha256": "",
        }
        receipt["receipt_sha256"] = _receipt_sha256(receipt)
        _validate_receipt_or_raise(receipt)
        return receipt
    except Full16TokenSequenceAdmissionError:
        raise
    except BaseException:
        _fail()


def canonical_full16_token_sequence_admission(value: Any) -> bytes:
    if validate_full16_token_sequence_admission(value) is not True:
        _fail()
    return _canonical_unchecked(value)


def _parse_canonical_object(raw: Any) -> dict[str, Any]:
    def pairs_hook(pairs: list[tuple[Any, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, item in pairs:
            if type(key) is not str or key in result:
                _fail()
            result[key] = item
        return result

    try:
        if (
            type(raw) is not bytes
            or not 0 < len(raw) <= MAX_CANONICAL_BYTES
            or not raw.isascii()
        ):
            _fail()
        value = json.loads(
            raw.decode("ascii"),
            object_pairs_hook=pairs_hook,
            parse_float=lambda _value: _fail(),
            parse_constant=lambda _value: _fail(),
        )
        if type(value) is not dict or _canonical_unchecked(value) != raw:
            _fail()
        return value
    except Full16TokenSequenceAdmissionError:
        raise
    except BaseException:
        _fail()


def parse_full16_token_sequence_admission(raw: Any) -> dict[str, Any]:
    value = _parse_canonical_object(raw)
    _validate_receipt_or_raise(value)
    return value
