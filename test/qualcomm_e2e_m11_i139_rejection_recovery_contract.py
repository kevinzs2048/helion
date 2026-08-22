"""Frozen success-rejection-rejection-success contract for I139."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

from test import qualcomm_e2e_m11_i136_heterogeneous_text_contract as i136


PERSISTENT_ALLOCATION_COUNT: Final = 4
EMPTY_PROMPT: Final = ""
EMPTY_MAX_NEW_TOKENS: Final = 4
EMPTY_ERROR: Final = "prompt must be a nonempty exact str"
_OVER_CAPACITY_SOURCE_CASE: Final = i136.I136_TEXT_CASES[4]
OVER_CAPACITY_PROMPT: Final = _OVER_CAPACITY_SOURCE_CASE.prompt
OVER_CAPACITY_PROMPT_TOKEN_IDS: Final = (
    _OVER_CAPACITY_SOURCE_CASE.prompt_token_ids
)
OVER_CAPACITY_MAX_NEW_TOKENS: Final = 123
OVER_CAPACITY_REQUIRED_STEPS: Final = (
    len(OVER_CAPACITY_PROMPT_TOKEN_IDS) + OVER_CAPACITY_MAX_NEW_TOKENS - 1
)
OVER_CAPACITY_ERROR: Final = (
    "resident text generation supports at most 128 transformer steps, got "
    f"{OVER_CAPACITY_REQUIRED_STEPS}"
)


@dataclass(frozen=True, slots=True)
class I139ValidRequestLedger:
    ordinal: int
    case_name: str
    first_resident_invoke: int
    last_resident_invoke: int
    invoke_count: int
    request_rpcmem_allocation_count: int
    committed_length: int


REQUEST_1_CASE: Final = i136.I136_TEXT_CASES[0]
REQUEST_4_CASE: Final = i136.I136_TEXT_CASES[2]
_VALID_CASES: Final = (REQUEST_1_CASE, REQUEST_4_CASE)
_VALID_INVOKES: Final = tuple(
    case.expected_invoke_count for case in _VALID_CASES
)
_VALID_ALLOCATIONS: Final = tuple(
    case.expected_request_allocation_count for case in _VALID_CASES
)
VALID_REQUEST_LEDGERS: Final = (
    I139ValidRequestLedger(
        0,
        REQUEST_1_CASE.name,
        1,
        _VALID_INVOKES[0],
        _VALID_INVOKES[0],
        _VALID_ALLOCATIONS[0],
        REQUEST_1_CASE.expected_transformer_steps,
    ),
    I139ValidRequestLedger(
        3,
        REQUEST_4_CASE.name,
        _VALID_INVOKES[0] + 1,
        sum(_VALID_INVOKES),
        _VALID_INVOKES[1],
        _VALID_ALLOCATIONS[1],
        REQUEST_4_CASE.expected_transformer_steps,
    ),
)
EXPECTED_SESSION_INVOKES: Final = sum(_VALID_INVOKES)
EXPECTED_VALID_REQUEST_ALLOCATIONS: Final = _VALID_ALLOCATIONS
EXPECTED_TOTAL_RPCMEM_ALLOCATIONS: Final = (
    PERSISTENT_ALLOCATION_COUNT + sum(_VALID_ALLOCATIONS)
)


if (
    REQUEST_1_CASE.name != "ascii_short"
    or REQUEST_4_CASE.name != "emoji_prompt"
    or _OVER_CAPACITY_SOURCE_CASE.name != "boundary_22_steps"
    or OVER_CAPACITY_PROMPT != "The DSP runs the projections."
    or OVER_CAPACITY_PROMPT_TOKEN_IDS
    != (464, 360, 4303, 4539, 262, 19887, 13)
    or len(OVER_CAPACITY_PROMPT_TOKEN_IDS) != 7
    or OVER_CAPACITY_REQUIRED_STEPS != 129
    or OVER_CAPACITY_ERROR
    != "resident text generation supports at most 128 transformer steps, got 129"
    or _VALID_INVOKES != (60, 74)
    or _VALID_ALLOCATIONS != (61, 75)
    or tuple(
        (item.first_resident_invoke, item.last_resident_invoke)
        for item in VALID_REQUEST_LEDGERS
    )
    != ((1, 60), (61, 134))
    or tuple(item.committed_length for item in VALID_REQUEST_LEDGERS) != (4, 5)
    or EXPECTED_SESSION_INVOKES != 134
    or EXPECTED_TOTAL_RPCMEM_ALLOCATIONS != 140
):
    raise ValueError("I139 rejection-recovery ledger drifted")
