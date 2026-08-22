"""Frozen current-source full-cap contract for the no-injection user path."""

from __future__ import annotations

from typing import Final

from test import qualcomm_e2e_m11_i140_capacity128_text_contract as i140
from test import qualcomm_e2e_m11_i143_owned_bootstrap_contract as i143


CONTRACT_ID: Final = "helion.qualcomm.e2e.m11.i144.owned_full_cap.v1"
QUALIFICATION_SCOPE: Final = "FRESH_FULL_CAP_CURRENT_SOURCE"
BOOTSTRAP_MODULE: Final = i143.BOOTSTRAP_MODULE
BOOTSTRAP_FACTORY_SYMBOL: Final = i143.BOOTSTRAP_FACTORY_SYMBOL
BOOTSTRAP_CONTRACT_ID: Final = i143.BOOTSTRAP_CONTRACT_ID
CASE: Final = i140.I140_CAPACITY128_TEXT_CASE
TRANSFORMER_STEP_COUNT: Final = 128
GENERATED_TOKEN_COUNT: Final = 122
EXPECTED_INVOKE_COUNT: Final = 1_914
EXPECTED_REQUEST_ALLOCATION_COUNT: Final = 1_915
EXPECTED_REQUEST_RELEASE_COUNT: Final = 1_915
EXPECTED_REQUEST_H2D_COUNT: Final = 12
EXPECTED_TOKEN_D2H_COUNT: Final = 122
PERSISTENT_ALLOCATION_COUNT: Final = 4
EXPECTED_TOTAL_ALLOCATION_COUNT: Final = 1_919
EXPECTED_TOKEN_D2H_BYTES: Final = 488
EXPECTED_READY_FD_BASELINE: Final = 7
EXPECTED_CLOSE_REQUEST_ID: Final = 5_951


if (
    CASE.prompt != "The DSP runs the projections."
    or CASE.prompt_token_ids != (464, 360, 4303, 4539, 262, 19887, 13)
    or CASE.max_new_tokens != GENERATED_TOKEN_COUNT
    or CASE.eos_token_id is not None
    or CASE.transformer_step_count != TRANSFORMER_STEP_COUNT
    or len(CASE.expected_generated_token_ids) != GENERATED_TOKEN_COUNT
    or len(CASE.expected_generated_raw_byte_hex) != GENERATED_TOKEN_COUNT
    or len(CASE.expected_text_deltas) != GENERATED_TOKEN_COUNT
    or CASE.expected_invoke_count != EXPECTED_INVOKE_COUNT
    or CASE.expected_request_allocation_count
    != EXPECTED_REQUEST_ALLOCATION_COUNT
    or EXPECTED_REQUEST_RELEASE_COUNT != EXPECTED_REQUEST_ALLOCATION_COUNT
    or EXPECTED_REQUEST_H2D_COUNT != 12
    or EXPECTED_TOKEN_D2H_COUNT != GENERATED_TOKEN_COUNT
    or EXPECTED_REQUEST_ALLOCATION_COUNT + PERSISTENT_ALLOCATION_COUNT
    != EXPECTED_TOTAL_ALLOCATION_COUNT
    or EXPECTED_TOKEN_D2H_BYTES != GENERATED_TOKEN_COUNT * 4
    or EXPECTED_READY_FD_BASELINE != 7
    or EXPECTED_CLOSE_REQUEST_ID
    != (
        72
        + EXPECTED_REQUEST_ALLOCATION_COUNT
        + EXPECTED_REQUEST_RELEASE_COUNT
        + EXPECTED_REQUEST_H2D_COUNT
        + EXPECTED_TOKEN_D2H_COUNT
        + EXPECTED_INVOKE_COUNT
        + 1
    )
):
    raise ValueError("I144 owned full-cap contract drifted")
