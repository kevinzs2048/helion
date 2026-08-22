"""Frozen one-request contract for the I140 128-step text campaign."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

from helion._compiler.qualcomm.device import i128_block_plan as plan
from test import qualcomm_e2e_m11_i136_heterogeneous_text_contract as i136


TRANSFORMER_INVOKES_PER_STEP: Final = 14
PERSISTENT_ALLOCATION_COUNT: Final = 4
REQUEST_STATE_ALLOCATION_COUNT: Final = 1
MAX_TRANSFORMER_STEPS: Final = plan.I128_KV_CAPACITY
EXPECTED_SESSION_INVOKES: Final = 1_914
EXPECTED_REQUEST_RPCMEM_ALLOCS: Final = 1_915
EXPECTED_TOTAL_RPCMEM_ALLOCS: Final = 1_919
_CANONICAL_SOURCE: Final = i136.I136_TEXT_CASES[4]


@dataclass(frozen=True, slots=True)
class I140Capacity128TextCase:
    name: str
    prompt: str
    prompt_token_ids: tuple[int, ...]
    max_new_tokens: int
    eos_token_id: int | None
    expected_generated_token_ids: tuple[int, ...]
    expected_generated_raw_byte_hex: tuple[str, ...]
    expected_text_deltas: tuple[str, ...]
    expected_generated_text: str

    def __post_init__(self) -> None:
        generated = len(self.expected_generated_token_ids)
        if (
            self.name != "canonical_capacity128"
            or self.prompt != _CANONICAL_SOURCE.prompt
            or self.prompt != "The DSP runs the projections."
            or self.prompt_token_ids != _CANONICAL_SOURCE.prompt_token_ids
            or self.prompt_token_ids
            != (464, 360, 4303, 4539, 262, 19887, 13)
            or self.max_new_tokens != 122
            or self.eos_token_id is not None
            or generated != self.max_new_tokens
            or self.transformer_step_count != MAX_TRANSFORMER_STEPS
            or len(self.expected_generated_raw_byte_hex) != generated
            or len(self.expected_text_deltas) != generated
            or "".join(self.expected_text_deltas)
            != self.expected_generated_text
            or "\ufffd" in self.expected_generated_text
        ):
            raise ValueError("I140 capacity-128 text case refused")

    @property
    def transformer_step_count(self) -> int:
        return len(self.prompt_token_ids) + self.max_new_tokens - 1

    @property
    def expected_generated_count(self) -> int:
        return len(self.expected_generated_token_ids)

    @property
    def expected_transformer_steps(self) -> int:
        return self.transformer_step_count

    @property
    def expected_invoke_count(self) -> int:
        return (
            TRANSFORMER_INVOKES_PER_STEP * self.transformer_step_count
            + self.max_new_tokens
        )

    @property
    def expected_request_allocation_count(self) -> int:
        return self.expected_invoke_count + REQUEST_STATE_ALLOCATION_COUNT


I140_CAPACITY128_TEXT_CASE: Final = I140Capacity128TextCase(
    name="canonical_capacity128",
    prompt=_CANONICAL_SOURCE.prompt,
    prompt_token_ids=_CANONICAL_SOURCE.prompt_token_ids,
    max_new_tokens=122,
    eos_token_id=None,
    expected_generated_token_ids=(
        198, 198, 464, 360, 4303, 318, 257, 13905, 2891, 326, 460, 307,
        973, 284, 4331, 262, 2003, 13, 632, 318, 973, 284, 4331, 262,
        2003, 286, 262, 360, 4303, 13, 198, 198, 464, 360, 4303, 318,
        257, 13905, 2891, 326, 460, 307, 973, 284, 4331, 262, 2003, 286,
        262, 360, 4303, 13, 198, 198, 464, 360, 4303, 318, 257, 13905,
        2891, 326, 460, 307, 973, 284, 4331, 262, 2003, 286, 262, 360,
        4303, 13, 198, 198, 464, 360, 4303, 318, 257, 13905, 2891, 326,
        460, 307, 973, 284, 4331, 262, 2003, 286, 262, 360, 4303, 13,
        198, 198, 464, 360, 4303, 318, 257, 13905, 2891, 326, 460, 307,
        973, 284, 4331, 262, 2003, 286, 262, 360, 4303, 13, 198, 198,
        464, 360,
    ),
    expected_generated_raw_byte_hex=(
        "0a", "0a", "546865", "2044", "5350", "206973", "2061",
        "20737461746973746963616c", "20746f6f6c", "2074686174", "2063616e",
        "206265", "2075736564", "20746f", "2070726564696374", "20746865",
        "20667574757265", "2e", "204974", "206973", "2075736564",
        "20746f", "2070726564696374", "20746865", "20667574757265",
        "206f66", "20746865", "2044", "5350", "2e", "0a", "0a",
        "546865", "2044", "5350", "206973", "2061",
        "20737461746973746963616c", "20746f6f6c", "2074686174", "2063616e",
        "206265", "2075736564", "20746f", "2070726564696374", "20746865",
        "20667574757265", "206f66", "20746865", "2044", "5350", "2e",
        "0a", "0a", "546865", "2044", "5350", "206973", "2061",
        "20737461746973746963616c", "20746f6f6c", "2074686174", "2063616e",
        "206265", "2075736564", "20746f", "2070726564696374", "20746865",
        "20667574757265", "206f66", "20746865", "2044", "5350", "2e",
        "0a", "0a", "546865", "2044", "5350", "206973", "2061",
        "20737461746973746963616c", "20746f6f6c", "2074686174", "2063616e",
        "206265", "2075736564", "20746f", "2070726564696374", "20746865",
        "20667574757265", "206f66", "20746865", "2044", "5350", "2e",
        "0a", "0a", "546865", "2044", "5350", "206973", "2061",
        "20737461746973746963616c", "20746f6f6c", "2074686174", "2063616e",
        "206265", "2075736564", "20746f", "2070726564696374", "20746865",
        "20667574757265", "206f66", "20746865", "2044", "5350", "2e",
        "0a", "0a", "546865", "2044",
    ),
    expected_text_deltas=(
        "\n", "\n", "The", " D", "SP", " is", " a", " statistical",
        " tool", " that", " can", " be", " used", " to", " predict",
        " the", " future", ".", " It", " is", " used", " to", " predict",
        " the", " future", " of", " the", " D", "SP", ".", "\n", "\n",
        "The", " D", "SP", " is", " a", " statistical", " tool", " that",
        " can", " be", " used", " to", " predict", " the", " future",
        " of", " the", " D", "SP", ".", "\n", "\n", "The", " D", "SP",
        " is", " a", " statistical", " tool", " that", " can", " be",
        " used", " to", " predict", " the", " future", " of", " the", " D",
        "SP", ".", "\n", "\n", "The", " D", "SP", " is", " a",
        " statistical", " tool", " that", " can", " be", " used", " to",
        " predict", " the", " future", " of", " the", " D", "SP", ".",
        "\n", "\n", "The", " D", "SP", " is", " a", " statistical",
        " tool", " that", " can", " be", " used", " to", " predict",
        " the", " future", " of", " the", " D", "SP", ".", "\n", "\n",
        "The", " D",
    ),
    expected_generated_text=(
        "\n\nThe DSP is a statistical tool that can be used to predict the future. "
        "It is used to predict the future of the DSP.\n\nThe DSP is a "
        "statistical tool that can be used to predict the future of the DSP."
        "\n\nThe DSP is a statistical tool that can be used to predict the "
        "future of the DSP.\n\nThe DSP is a statistical tool that can be used "
        "to predict the future of the DSP.\n\nThe DSP is a statistical tool "
        "that can be used to predict the future of the DSP.\n\nThe D"
    ),
)


if (
    plan.I128_PLAN_VERSION != 3
    or plan.I128_KV_CAPACITY != 128
    or MAX_TRANSFORMER_STEPS != 128
    or I140_CAPACITY128_TEXT_CASE.expected_invoke_count
    != EXPECTED_SESSION_INVOKES
    or EXPECTED_SESSION_INVOKES != 14 * 128 + 122
    or I140_CAPACITY128_TEXT_CASE.expected_request_allocation_count
    != EXPECTED_REQUEST_RPCMEM_ALLOCS
    or EXPECTED_REQUEST_RPCMEM_ALLOCS + PERSISTENT_ALLOCATION_COUNT
    != EXPECTED_TOTAL_RPCMEM_ALLOCS
):
    raise ValueError("I140 capacity-128 ledger drifted")
