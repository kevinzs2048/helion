"""Frozen production bootstrap identity and physical campaign contract."""

from __future__ import annotations

from typing import Final

from helion._compiler.qualcomm import resident_gpt2_bootstrap as bootstrap
from test import qualcomm_e2e_m11_i141_public_text_contract as i141


BOOTSTRAP_MODULE: Final = (
    "helion._compiler.qualcomm.resident_gpt2_bootstrap"
)
BOOTSTRAP_FACTORY_SYMBOL: Final = (
    "create_resident_gpt2_text_engine_from_local_snapshot"
)
BOOTSTRAP_CONTRACT_ID: Final = (
    bootstrap.RESIDENT_GPT2_LOCAL_BOOTSTRAP_CONTRACT_ID
)
MANIFEST_SHA256: Final = bootstrap.Q8_MODEL_MANIFEST_SHA256
MODEL_STATE_SHA256: Final = (
    "dba84d2c855de566de82c528dfbb95cca860ca1e9fe345cfc0abbb53fb7460af"
)
Q8_CONTRACT_ID: Final = (
    "torchao.int8_dynamic_activation.int8_weight.per_group_256."
    "symmetric_weight.asymmetric_activation.v1"
)
ENGINE_RUNNER_OWNERSHIP: Final = "borrowed"
CASE: Final = i141.CASE
EXPECTED_SESSION_INVOKES: Final = i141.EXPECTED_SESSION_INVOKES
EXPECTED_TOTAL_RPCMEM_ALLOCS: Final = i141.EXPECTED_TOTAL_RPCMEM_ALLOCS


if (
    bootstrap.__name__ != BOOTSTRAP_MODULE
    or bootstrap.create_resident_gpt2_text_engine_from_local_snapshot.__name__
    != BOOTSTRAP_FACTORY_SYMBOL
    or MANIFEST_SHA256
    != "4ae4e58bcd19085ad738f38af476014e4d8e66b15a706ca5f76b7b73962ea8a0"
    or CASE.transformer_step_count != 128
    or CASE.max_new_tokens != 122
    or EXPECTED_SESSION_INVOKES != 1_914
    or EXPECTED_TOTAL_RPCMEM_ALLOCS != 1_919
):
    raise ValueError("I142 local bootstrap contract drifted")
