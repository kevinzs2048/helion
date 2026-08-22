"""Derived two-request contract for I138 persistent-session reuse."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

from test import qualcomm_e2e_m11_i136_heterogeneous_text_contract as i136
from test import qualcomm_e2e_m11_i137_capacity64_text_contract as i137


PERSISTENT_ALLOCATION_COUNT: Final = 4


@dataclass(frozen=True, slots=True)
class I138RequestLedger:
    ordinal: int
    case_name: str
    first_resident_invoke: int
    last_resident_invoke: int
    invoke_count: int
    request_state_allocation_count: int
    request_rpcmem_allocation_count: int
    final_committed_length: int


REQUEST_1_CASE: Final = i137.I137_CAPACITY64_TEXT_CASE
REQUEST_2_CASE: Final = i136.I136_TEXT_CASES[0]

_REQUEST_CASES: Final = (REQUEST_1_CASE, REQUEST_2_CASE)
_REQUEST_INVOKES: Final = tuple(
    case.expected_invoke_count for case in _REQUEST_CASES
)
_REQUEST_ALLOCATIONS: Final = tuple(
    case.expected_request_allocation_count for case in _REQUEST_CASES
)

REQUEST_LEDGERS: Final = (
    I138RequestLedger(
        0,
        REQUEST_1_CASE.name,
        1,
        _REQUEST_INVOKES[0],
        _REQUEST_INVOKES[0],
        i137.REQUEST_STATE_ALLOCATION_COUNT,
        _REQUEST_ALLOCATIONS[0],
        REQUEST_1_CASE.expected_transformer_steps,
    ),
    I138RequestLedger(
        1,
        REQUEST_2_CASE.name,
        _REQUEST_INVOKES[0] + 1,
        sum(_REQUEST_INVOKES),
        _REQUEST_INVOKES[1],
        i136.REQUEST_STATE_ALLOCATION_COUNT,
        _REQUEST_ALLOCATIONS[1],
        REQUEST_2_CASE.expected_transformer_steps,
    ),
)

EXPECTED_SESSION_INVOKES: Final = sum(_REQUEST_INVOKES)
EXPECTED_REQUEST_RPCMEM_ALLOCATIONS: Final = _REQUEST_ALLOCATIONS
EXPECTED_TOTAL_RPCMEM_ALLOCATIONS: Final = (
    PERSISTENT_ALLOCATION_COUNT + sum(_REQUEST_ALLOCATIONS)
)


if (
    REQUEST_1_CASE.name != "canonical_capacity64"
    or REQUEST_2_CASE.name != "ascii_short"
    or _REQUEST_INVOKES != (954, 60)
    or EXPECTED_REQUEST_RPCMEM_ALLOCATIONS != (955, 61)
    or tuple(
        (item.first_resident_invoke, item.last_resident_invoke)
        for item in REQUEST_LEDGERS
    )
    != ((1, 954), (955, 1014))
    or EXPECTED_SESSION_INVOKES != 1014
    or EXPECTED_TOTAL_RPCMEM_ALLOCATIONS != 1020
    or tuple(item.final_committed_length for item in REQUEST_LEDGERS)
    != (64, 4)
):
    raise ValueError("I138 derived dual-request ledger drifted")
