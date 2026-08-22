"""Frozen public-facade identity and campaign contract for I141."""

from __future__ import annotations

from typing import Final

from helion._compiler.qualcomm import resident_gpt2_api as public_api
from test import qualcomm_e2e_m11_i140_capacity128_text_contract as i140


PUBLIC_ENTRY_MODULE: Final = (
    "helion._compiler.qualcomm.resident_gpt2_api"
)
PUBLIC_ENTRY_SYMBOL: Final = "ResidentGPT2TextEngine"
PUBLIC_FACTORY_SYMBOL: Final = "create_resident_gpt2_text_engine"
PUBLIC_CONTRACT_ID: Final = public_api.RESIDENT_GPT2_TEXT_ENGINE_CONTRACT_ID
ENGINE_RUNNER_OWNERSHIP: Final = "borrowed"
CAPACITY: Final = 128
CASE: Final = i140.I140_CAPACITY128_TEXT_CASE
EXPECTED_SESSION_INVOKES: Final = i140.EXPECTED_SESSION_INVOKES
EXPECTED_TOTAL_RPCMEM_ALLOCS: Final = i140.EXPECTED_TOTAL_RPCMEM_ALLOCS


if (
    public_api.ResidentGPT2TextEngine.__module__ != PUBLIC_ENTRY_MODULE
    or public_api.ResidentGPT2TextEngine.__name__ != PUBLIC_ENTRY_SYMBOL
    or public_api.create_resident_gpt2_text_engine.__name__
    != PUBLIC_FACTORY_SYMBOL
    or CASE.transformer_step_count != CAPACITY
    or CASE.max_new_tokens != 122
    or EXPECTED_SESSION_INVOKES != 1_914
    or EXPECTED_TOTAL_RPCMEM_ALLOCS != 1_919
):
    raise ValueError("I141 public text facade contract drifted")
