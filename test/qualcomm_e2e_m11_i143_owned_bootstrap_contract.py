"""Frozen delta contract for the no-injection production-owned board route."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

from test import qualcomm_e2e_m11_i140_capacity128_text_contract as i140
from test import qualcomm_e2e_m11_i142_local_bootstrap_contract as i142


CONTRACT_ID: Final = "helion.qualcomm.e2e.m11.i143.owned_bootstrap.v1"
BOOTSTRAP_MODULE: Final = i142.BOOTSTRAP_MODULE
BOOTSTRAP_FACTORY_SYMBOL: Final = i142.BOOTSTRAP_FACTORY_SYMBOL
BOOTSTRAP_CONTRACT_ID: Final = i142.BOOTSTRAP_CONTRACT_ID
M51_RECEIPT_SHA256: Final = (
    "84f0f97cbfa85d08363f3b61fedb43c88ec6d44eccb53d8a6e9be8ce7fb4a933"
)
M51_RECEIPT_SELF_SHA256: Final = (
    "a1e572cc260cdf96bfe427408be42d9bdfee05bd64db4e8160303340562d99c3"
)
M51_EXPECTED_SESSION_INVOKES: Final = 1_914
M51_EXPECTED_RPCMEM_ALLOCATIONS: Final = 1_919
TRANSFORMER_INVOKES_PER_STEP: Final = 14
PERSISTENT_ALLOCATION_COUNT: Final = 4
REQUEST_STATE_ALLOCATION_COUNT: Final = 1


@dataclass(frozen=True, slots=True)
class I143OwnedBootstrapCase:
    prompt: str
    prompt_token_ids: tuple[int, ...]
    max_new_tokens: int
    eos_token_id: int | None
    expected_generated_token_ids: tuple[int, ...]
    expected_raw_byte_hex: tuple[str, ...]
    expected_text_deltas: tuple[str, ...]
    expected_generated_text: str

    @property
    def transformer_step_count(self) -> int:
        return len(self.prompt_token_ids) + self.max_new_tokens - 1

    @property
    def expected_invoke_count(self) -> int:
        return (
            TRANSFORMER_INVOKES_PER_STEP * self.transformer_step_count
            + self.max_new_tokens
        )

    @property
    def expected_request_allocation_count(self) -> int:
        return self.expected_invoke_count + REQUEST_STATE_ALLOCATION_COUNT

    @property
    def expected_total_allocation_count(self) -> int:
        return (
            PERSISTENT_ALLOCATION_COUNT
            + self.expected_request_allocation_count
        )


CASE: Final = I143OwnedBootstrapCase(
    prompt=i140.I140_CAPACITY128_TEXT_CASE.prompt,
    prompt_token_ids=i140.I140_CAPACITY128_TEXT_CASE.prompt_token_ids,
    max_new_tokens=1,
    eos_token_id=None,
    expected_generated_token_ids=(
        i140.I140_CAPACITY128_TEXT_CASE.expected_generated_token_ids[0],
    ),
    expected_raw_byte_hex=(
        i140.I140_CAPACITY128_TEXT_CASE.expected_generated_raw_byte_hex[0],
    ),
    expected_text_deltas=(
        i140.I140_CAPACITY128_TEXT_CASE.expected_text_deltas[0],
    ),
    expected_generated_text=i140.I140_CAPACITY128_TEXT_CASE.expected_text_deltas[0],
)


if (
    CASE.prompt != "The DSP runs the projections."
    or CASE.prompt_token_ids != (464, 360, 4303, 4539, 262, 19887, 13)
    or CASE.transformer_step_count != 7
    or CASE.expected_generated_token_ids != (198,)
    or CASE.expected_raw_byte_hex != ("0a",)
    or CASE.expected_text_deltas != ("\n",)
    or CASE.expected_generated_text != "\n"
    or CASE.expected_invoke_count != 99
    or CASE.expected_request_allocation_count != 100
    or CASE.expected_total_allocation_count != 104
):
    raise ValueError("I143 owned bootstrap delta contract drifted")
