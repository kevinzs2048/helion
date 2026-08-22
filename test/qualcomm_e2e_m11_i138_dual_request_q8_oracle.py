"""Minimal independent Q8 admission for the two exact I138 requests."""

from __future__ import annotations

import codecs
from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Final

from test import qualcomm_e2e_m11_i136_q8_oracle_admission as i136
from test import qualcomm_e2e_m11_i137_capacity64_q8_oracle as i137
from test import qualcomm_e2e_m11_i138_dual_request_contract as contract


REPO_ROOT: Final = Path(__file__).resolve().parents[1]
ORACLE_SCHEMA: Final = "helion.qualcomm.e2e_m11.i138.dual_request_q8.v1"
SOURCE_SHA256S: Final = {
    "test/qualcomm_e2e_m11_i137_capacity64_q8_oracle.py":
        "b12954074aa2ef5c3cea10caab33243860ae478baa022336836ac20a94d98ee1",
    "test/qualcomm_e2e_m11_i136_q8_oracle_admission.py":
        "94723f3b55074d940b7db5a7eb39cf282230f6a06eab7e49c4a416939426d995",
    "test/qualcomm_e2e_m11_i138_dual_request_contract.py":
        "2d1bd04a50e063f40e8e0416d66377c0b0c1ef3f89061316cda75a2a288eacc8",
}


@dataclass(frozen=True, slots=True)
class I138DualRequestQ8Oracle:
    schema: str
    request_1: i137.I137Capacity64Q8Oracle
    request_2: i136.I136Q8OracleRecord
    request_names: tuple[str, str]
    transformer_steps: tuple[int, int]
    generated_token_counts: tuple[int, int]


I138_DUAL_REQUEST_Q8_ORACLE: Final = I138DualRequestQ8Oracle(
    ORACLE_SCHEMA,
    i137.I137_CAPACITY64_Q8_ORACLE,
    i136.I136_Q8_ORACLES[0],
    (contract.REQUEST_1_CASE.name, contract.REQUEST_2_CASE.name),
    (
        contract.REQUEST_1_CASE.expected_transformer_steps,
        contract.REQUEST_2_CASE.expected_transformer_steps,
    ),
    (
        contract.REQUEST_1_CASE.expected_generated_count,
        contract.REQUEST_2_CASE.expected_generated_count,
    ),
)


def verify_i138_source_seal() -> None:
    for logical, expected in SOURCE_SHA256S.items():
        path = REPO_ROOT / logical
        if not path.is_file() or path.is_symlink():
            raise RuntimeError(
                f"I138 source seal path is not a regular file: {logical}"
            )
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"I138 source seal drifted: {logical}")


def _validate_short4(
    prepared: object,
    tokenizer: object,
) -> i136.I136Q8OracleRecord:
    from helion._compiler.qualcomm import resident_gpt2_text as text
    from test import qualcomm_e2e_m11_r0_canonical_prefix_board_driver as r0
    from test.qualcomm_e2e_m2_reference_runner import BoardFreeQ8ReferenceRunner

    i136.verify_i136_source_seal()
    r0.verify_prepared_unchanged(prepared)
    case = contract.REQUEST_2_CASE
    record = i136.I136_Q8_ORACLES[0]
    if (
        record.name != "ascii_short"
        or case.name != record.name
        or type(tokenizer) is not text.PinnedLocalGPT2Tokenizer
        or tokenizer.seal != text.PINNED_GPT2_TOKENIZER_SEAL
        or tokenizer.seal.revision != i136.TOKENIZER_REVISION
    ):
        raise RuntimeError("I138 short4 identity drifted")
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
        tokenizer.encode(case.prompt) != record.prompt_token_ids
        or tuple(raw.hex() for raw in raw_bytes)
        != record.generated_raw_byte_hex
        or deltas != case.expected_text_deltas
        or "".join(deltas) != record.generated_text
        or "\ufffd" in record.generated_text
    ):
        raise RuntimeError("I138 short4 tokenizer replay drifted")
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
        raise RuntimeError("I138 short4 Q8 replay drifted")
    r0.verify_prepared_unchanged(prepared)
    return record


def validate_i138_dual_request_q8_oracle(
    prepared: object,
    tokenizer: object,
) -> I138DualRequestQ8Oracle:
    """Replay I137 capacity64 plus only I136 ascii_short, never all I136."""
    verify_i138_source_seal()
    request_1 = i137.validate_i137_q8_oracle(prepared, tokenizer)
    request_2 = _validate_short4(prepared, tokenizer)
    value = I138DualRequestQ8Oracle(
        ORACLE_SCHEMA,
        request_1,
        request_2,
        (contract.REQUEST_1_CASE.name, request_2.name),
        (request_1.transformer_steps, request_2.transformer_steps),
        (
            len(request_1.generated_token_ids),
            len(request_2.generated_token_ids),
        ),
    )
    if value != I138_DUAL_REQUEST_Q8_ORACLE:
        raise RuntimeError("I138 dual-request oracle record drifted")
    return value


def replay_i138_dual_request_q8_oracle() -> I138DualRequestQ8Oracle:
    from helion._compiler.qualcomm import resident_gpt2_text as text
    from test import qualcomm_e2e_m11_r0_canonical_prefix_board_driver as r0

    prepared = r0.rebuild_m10_prelock()
    tokenizer = text.load_pinned_local_gpt2_tokenizer(
        Path.home() / r0.SNAPSHOT_LOGICAL
    )
    return validate_i138_dual_request_q8_oracle(prepared, tokenizer)


if __name__ == "__main__":
    replay_i138_dual_request_q8_oracle()
