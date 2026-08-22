"""Board-free admission contract for an I136 heterogeneous text campaign."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final


TRANSFORMER_INVOKES_PER_STEP: Final = 14
REQUEST_STATE_ALLOCATION_COUNT: Final = 1
PERSISTENT_ALLOCATION_COUNT: Final = 4
MAX_TRANSFORMER_STEPS: Final = 22


@dataclass(frozen=True, slots=True)
class I136TextCase:
    name: str
    prompt: str
    prompt_token_ids: tuple[int, ...]
    max_new_tokens: int
    eos_token_id: int | None
    expected_generated_token_ids: tuple[int, ...] | None
    expected_generated_text: str | None
    expected_generated_raw_byte_hex: tuple[str, ...] | None
    expected_text_deltas: tuple[str, ...] | None
    independent_output_oracle_admitted: bool
    semantic_oracle: str
    fp32_contrast: str

    def __post_init__(self) -> None:
        if not self.name or not self.prompt or not self.prompt_token_ids:
            raise ValueError("I136 text case identity and prompt must be nonempty")
        if self.max_new_tokens <= 0 or self.reserved_transformer_steps > 22:
            raise ValueError("I136 text case exceeds the frozen step envelope")
        if self.independent_output_oracle_admitted is not (
            self.expected_generated_token_ids is not None
            and self.expected_generated_text is not None
            and self.expected_generated_raw_byte_hex is not None
            and self.expected_text_deltas is not None
        ):
            raise ValueError("I136 output-oracle admission fields disagree")
        if self.semantic_oracle not in {
            "accepted_q8_host_numeric", "accepted_existing_q8_physical"
        }:
            raise ValueError("I136 semantic oracle is not accepted")
        if self.fp32_contrast not in {
            "TOKEN_EXACT", "DIFF_DISCLOSED", "NOT_RELEVANT"
        }:
            raise ValueError("I136 fp32 contrast label is invalid")
        if self.expected_generated_token_ids is not None and (
            not self.expected_generated_token_ids
            or len(self.expected_generated_token_ids) > self.max_new_tokens
        ):
            raise ValueError("I136 admitted generated IDs are invalid")
        if self.expected_generated_token_ids is not None and (
            len(self.expected_generated_raw_byte_hex)
            != len(self.expected_generated_token_ids)
            or len(self.expected_text_deltas) != len(self.expected_generated_token_ids)
            or "".join(self.expected_text_deltas) != self.expected_generated_text
            or any("\ufffd" in delta for delta in self.expected_text_deltas)
        ):
            raise ValueError("I136 admitted byte/text event evidence is invalid")

    @property
    def reserved_transformer_steps(self) -> int:
        return len(self.prompt_token_ids) + self.max_new_tokens - 1

    @property
    def expected_generated_count(self) -> int:
        if self.expected_generated_token_ids is None:
            return self.max_new_tokens
        return len(self.expected_generated_token_ids)

    @property
    def expected_transformer_steps(self) -> int:
        return len(self.prompt_token_ids) + self.expected_generated_count - 1

    @property
    def expected_invoke_count(self) -> int:
        return (
            TRANSFORMER_INVOKES_PER_STEP * self.expected_transformer_steps
            + self.expected_generated_count
        )

    @property
    def expected_request_allocation_count(self) -> int:
        return self.expected_invoke_count + REQUEST_STATE_ALLOCATION_COUNT


I136_TEXT_CASES: Final = (
    I136TextCase(
        name="ascii_short",
        prompt="Hello",
        prompt_token_ids=(15496,),
        max_new_tokens=4,
        eos_token_id=None,
        expected_generated_token_ids=(11, 314, 1101, 7926),
        expected_generated_text=", I'm sorry",
        expected_generated_raw_byte_hex=("2c", "2049", "276d", "20736f727279"),
        expected_text_deltas=(",", " I", "'m", " sorry"),
        independent_output_oracle_admitted=True,
        semantic_oracle="accepted_q8_host_numeric",
        fp32_contrast="TOKEN_EXACT",
    ),
    I136TextCase(
        name="cjk_prompt",
        prompt="你好",
        prompt_token_ids=(19526, 254, 25001, 121),
        max_new_tokens=4,
        eos_token_id=None,
        expected_generated_token_ids=(164, 108, 255, 7),
        expected_generated_text="谭(",
        expected_generated_raw_byte_hex=("e8", "b0", "ad", "28"),
        expected_text_deltas=("", "", "谭", "("),
        independent_output_oracle_admitted=True,
        semantic_oracle="accepted_q8_host_numeric",
        fp32_contrast="DIFF_DISCLOSED",
    ),
    I136TextCase(
        name="emoji_prompt",
        prompt="🙂",
        prompt_token_ids=(8582, 25081),
        max_new_tokens=4,
        eos_token_id=None,
        expected_generated_token_ids=(38461, 241, 25, 314),
        expected_generated_text="間: I",
        expected_generated_raw_byte_hex=("e996", "93", "3a", "2049"),
        expected_text_deltas=("", "間", ":", " I"),
        independent_output_oracle_admitted=True,
        semantic_oracle="accepted_q8_host_numeric",
        fp32_contrast="TOKEN_EXACT",
    ),
    I136TextCase(
        name="configured_eos_first_token",
        prompt="The DSP runs the projections.",
        prompt_token_ids=(464, 360, 4303, 4539, 262, 19887, 13),
        max_new_tokens=16,
        eos_token_id=198,
        expected_generated_token_ids=(198,),
        expected_generated_text="",
        expected_generated_raw_byte_hex=("0a",),
        expected_text_deltas=("",),
        independent_output_oracle_admitted=True,
        semantic_oracle="accepted_existing_q8_physical",
        fp32_contrast="NOT_RELEVANT",
    ),
    I136TextCase(
        name="boundary_22_steps",
        prompt="The DSP runs the projections.",
        prompt_token_ids=(464, 360, 4303, 4539, 262, 19887, 13),
        max_new_tokens=16,
        eos_token_id=None,
        expected_generated_token_ids=(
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
        ),
        expected_generated_text=(
            "\n\nThe DSP is a statistical tool that can be used to predict the"
        ),
        expected_generated_raw_byte_hex=(
            "0a", "0a", "546865", "2044", "5350", "206973", "2061",
            "20737461746973746963616c", "20746f6f6c", "2074686174",
            "2063616e", "206265", "2075736564", "20746f",
            "2070726564696374", "20746865",
        ),
        expected_text_deltas=(
            "\n", "\n", "The", " D", "SP", " is", " a", " statistical",
            " tool", " that", " can", " be", " used", " to", " predict", " the",
        ),
        independent_output_oracle_admitted=True,
        semantic_oracle="accepted_existing_q8_physical",
        fp32_contrast="NOT_RELEVANT",
    ),
)

I136_EXPECTED_SESSION_INVOKES: Final = sum(
    case.expected_invoke_count for case in I136_TEXT_CASES
)
I136_EXPECTED_SESSION_ALLOCATIONS: Final = PERSISTENT_ALLOCATION_COUNT + sum(
    case.expected_request_allocation_count for case in I136_TEXT_CASES
)
