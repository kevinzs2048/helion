"""Minimal ascii+emoji Q8 admission for I139 recovery."""

from __future__ import annotations

import codecs
from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Final

from test import qualcomm_e2e_m11_i136_q8_oracle_admission as i136
from test import qualcomm_e2e_m11_i139_rejection_recovery_contract as contract


REPO_ROOT: Final = Path(__file__).resolve().parents[1]
ORACLE_SCHEMA: Final = "helion.qualcomm.e2e_m11.i139.ascii_emoji_q8.v1"
SOURCE_SHA256S: Final = {
    "test/qualcomm_e2e_m11_i136_q8_oracle_admission.py":
        "94723f3b55074d940b7db5a7eb39cf282230f6a06eab7e49c4a416939426d995",
    "test/qualcomm_e2e_m11_i139_rejection_recovery_contract.py":
        "d452f1f54cf9d703c080c9bbfc34d5519a41db46a83a31cbfd4093ab670e3482",
}


@dataclass(frozen=True, slots=True)
class I139RecoveryQ8Oracle:
    schema: str
    records: tuple[i136.I136Q8OracleRecord, i136.I136Q8OracleRecord]
    names: tuple[str, str]
    transformer_steps: tuple[int, int]
    generated_token_counts: tuple[int, int]


I139_RECOVERY_Q8_ORACLE: Final = I139RecoveryQ8Oracle(
    ORACLE_SCHEMA,
    (i136.I136_Q8_ORACLES[0], i136.I136_Q8_ORACLES[2]),
    (contract.REQUEST_1_CASE.name, contract.REQUEST_4_CASE.name),
    (
        contract.REQUEST_1_CASE.expected_transformer_steps,
        contract.REQUEST_4_CASE.expected_transformer_steps,
    ),
    (
        contract.REQUEST_1_CASE.expected_generated_count,
        contract.REQUEST_4_CASE.expected_generated_count,
    ),
)


def verify_i139_source_seal() -> None:
    for logical, expected in SOURCE_SHA256S.items():
        path = REPO_ROOT / logical
        if not path.is_file() or path.is_symlink():
            raise RuntimeError(f"I139 source path is not regular: {logical}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"I139 source seal drifted: {logical}")


def validate_i139_recovery_q8_oracle(
    prepared: object,
    tokenizer: object,
) -> I139RecoveryQ8Oracle:
    """Replay exactly ascii_short and emoji_prompt, never all I136 cases."""
    from helion._compiler.qualcomm import resident_gpt2_text as text
    from test import qualcomm_e2e_m11_r0_canonical_prefix_board_driver as r0
    from test.qualcomm_e2e_m2_reference_runner import BoardFreeQ8ReferenceRunner

    verify_i139_source_seal()
    i136.verify_i136_source_seal()
    r0.verify_prepared_unchanged(prepared)
    if (
        type(tokenizer) is not text.PinnedLocalGPT2Tokenizer
        or tokenizer.seal != text.PINNED_GPT2_TOKENIZER_SEAL
        or tokenizer.seal.revision != i136.TOKENIZER_REVISION
    ):
        raise RuntimeError("I139 tokenizer identity drifted")
    cases = (contract.REQUEST_1_CASE, contract.REQUEST_4_CASE)
    records = I139_RECOVERY_Q8_ORACLE.records
    for case, record in zip(cases, records, strict=True):
        raw_bytes = tuple(
            tokenizer.token_bytes(token_id)
            for token_id in record.generated_token_ids
        )
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        deltas = tuple(
            decoder.decode(raw, final=index + 1 == len(raw_bytes))
            for index, raw in enumerate(raw_bytes)
        )
        if (
            case.name != record.name
            or tokenizer.encode(case.prompt) != record.prompt_token_ids
            or tuple(raw.hex() for raw in raw_bytes)
            != record.generated_raw_byte_hex
            or deltas != case.expected_text_deltas
            or "".join(deltas) != record.generated_text
            or "\ufffd" in record.generated_text
        ):
            raise RuntimeError(f"I139 tokenizer replay drifted: {record.name}")
        runner = BoardFreeQ8ReferenceRunner()
        result = prepared.bound_model.generate(
            runner,
            record.prompt_token_ids,
            max_new_tokens=case.max_new_tokens,
        )
        observed = (
            result.generated_token_ids,
            result.resident_token_step_count,
            result.ingress_sha256s,
            result.selection_logits_sha256s,
            len(runner.numeric_operations),
            runner.materialization_count,
            len(runner.arenas),
            len(runner.temporaries),
            all(arena.released for arena in runner.arenas),
            all(item.released for item in runner.temporaries),
            runner.runner_close_calls,
        )
        expected = (
            record.generated_token_ids,
            record.transformer_steps,
            record.ingress_sha256s,
            record.logits_sha256s,
            record.numeric_operation_count,
            record.materialization_count,
            record.arena_count,
            record.temporary_count,
            True,
            True,
            0,
        )
        if observed != expected:
            raise RuntimeError(f"I139 Q8 replay drifted: {record.name}")
    r0.verify_prepared_unchanged(prepared)
    return I139_RECOVERY_Q8_ORACLE


def replay_i139_recovery_q8_oracle() -> I139RecoveryQ8Oracle:
    from helion._compiler.qualcomm import resident_gpt2_text as text
    from test import qualcomm_e2e_m11_r0_canonical_prefix_board_driver as r0

    prepared = r0.rebuild_m10_prelock()
    tokenizer = text.load_pinned_local_gpt2_tokenizer(
        Path.home() / r0.SNAPSHOT_LOGICAL
    )
    return validate_i139_recovery_q8_oracle(prepared, tokenizer)


if __name__ == "__main__":
    replay_i139_recovery_q8_oracle()
