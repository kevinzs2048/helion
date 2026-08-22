"""Frozen contract for the packaged I145 application entry."""

from __future__ import annotations

from typing import Final

from helion import qualcomm_gpt2
from test import qualcomm_e2e_m11_i143_owned_bootstrap_contract as i143


CONTRACT_ID: Final = "helion.qualcomm.e2e.m11.i145.application_entry.v1"
PUBLIC_MODULE: Final = "helion.qualcomm_gpt2"
PUBLIC_FACTORY: Final = (
    "create_resident_gpt2_text_engine_from_local_snapshot"
)
CLI_MODULE: Final = "helion.qualcomm_gpt2_cli"
M56_RECEIPT_SHA256: Final = (
    "ccde92e16b89bb0b9f6a5e89bee7908b344032bf33b4dd80c508d4b8343c554d"
)
M56_RECEIPT_SELF_SHA256: Final = (
    "68ca05461d34af133e13b4f146ae6899146b97814ab23daf0457fbc147e390f4"
)
QUALIFICATION_SCOPE: Final = "PUBLIC_FACADE_DELTA_WITH_CURRENT_FULL_CAP_M56"
CASE: Final = i143.CASE
EXPECTED_INVOKE_COUNT: Final = 99
EXPECTED_REQUEST_ALLOCATION_COUNT: Final = 100
EXPECTED_TOTAL_ALLOCATION_COUNT: Final = 104


if (
    qualcomm_gpt2.__name__ != PUBLIC_MODULE
    or qualcomm_gpt2.create_resident_gpt2_text_engine_from_local_snapshot.__name__
    != PUBLIC_FACTORY
    or qualcomm_gpt2.QUALCOMM_GPT2_APPLICATION_API_CONTRACT_ID
    != "helion.qualcomm.gpt2_application_api.v1"
    or CASE.transformer_step_count != 7
    or CASE.expected_generated_token_ids != (198,)
    or EXPECTED_INVOKE_COUNT != 99
    or EXPECTED_REQUEST_ALLOCATION_COUNT != 100
    or EXPECTED_TOTAL_ALLOCATION_COUNT != 104
):
    raise ValueError("I145 application entry contract drifted")
