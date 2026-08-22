"""Source-sealed, replayable Q8 numeric admissions for I136.

The admitted semantic truth is the accepted quantized host numeric route.  The
fp32 model is contrast evidence only and is deliberately not an I136 oracle.
"""

from __future__ import annotations

import hashlib
import codecs
from dataclasses import dataclass
from pathlib import Path
from typing import Final


REPO_ROOT: Final = Path(__file__).resolve().parents[1]
ORACLE_SCHEMA: Final = "helion.qualcomm.e2e_m11.i136.q8_host_numeric.v1"
SEMANTIC_ORACLE: Final = "accepted_q8_host_numeric"
MODEL_STATE_SHA256: Final = (
    "dba84d2c855de566de82c528dfbb95cca860ca1e9fe345cfc0abbb53fb7460af"
)
MANIFEST_SHA256: Final = (
    "4ae4e58bcd19085ad738f38af476014e4d8e66b15a706ca5f76b7b73962ea8a0"
)
ASSET_BINDING_SHA256: Final = (
    "87d16f8cf3687a698aa4ad0c5e82477bc29d8d3f2bb9e0dc889dbab2fedc35e4"
)
Q8_CONTRACT_ID: Final = (
    "torchao.int8_dynamic_activation.int8_weight.per_group_256."
    "symmetric_weight.asymmetric_activation.v1"
)
TOKENIZER_REVISION: Final = "607a30d783dfa663caf39e06633721c8d4cfcd7e"

# The admission module itself is intentionally excluded so that the seal has
# no self-referential digest.  These are the direct orchestration inputs; the
# physical parent owns the complete transitive execution-source seal.
SOURCE_SHA256S: Final = {
    "helion/_compiler/qualcomm/resident_gpt2_generation.py":
        "14296284833d64369ab4e4d4a482f90fb1d665301ab2992a73c1a8018325e25f",
    "helion/_compiler/qualcomm/resident_gpt2_text.py":
        "27b9d0f6d574f7f2b9f1482d33dffa473528e7ba058f9b58e155d1c2333ab83f",
    "test/qualcomm_e2e_m2_reference_runner.py":
        "2ae93c13ae7409ce9fb70a69f437111190e419ecd330f8472f0990e8698a7577",
    "test/qualcomm_e2e_m11_r0_canonical_prefix_board_driver.py":
        "b8cb067c3964b5838fa311015ad93ffc8f705159db21d9a4368dd056aad96078",
    "test/qualcomm_e2e_m11_i136_heterogeneous_text_contract.py":
        "e25615593ae022d65531c89eef5f7dc4c8ff80ed8246f9ac522f6e33b928c610",
}


@dataclass(frozen=True, slots=True)
class I136Q8OracleRecord:
    name: str
    prompt_token_ids: tuple[int, ...]
    generated_token_ids: tuple[int, ...]
    generated_text: str
    generated_raw_byte_hex: tuple[str, ...]
    transformer_steps: int
    ingress_sha256s: tuple[str, ...]
    logits_sha256s: tuple[str, ...]
    numeric_operation_count: int
    materialization_count: int
    arena_count: int
    temporary_count: int
    fp32_contrast: str


I136_Q8_ORACLES: Final = (
    I136Q8OracleRecord(
        "ascii_short", (15496,), (11, 314, 1101, 7926), ", I'm sorry",
        ("2c", "2049", "276d", "20736f727279"), 4,
        (
            "a4b17896f03ea975836f10c9821d66a1dc1d1c21ea87539fa07a4c04f5e5c74a",
            "7bf7b85565fa1f86cf66bb9a9048ad35ad923225983b8e43b4ba3a627f675007",
            "b80d74eb589e2405aa6b27ea374ff585232af79aecb15f38a67c97dfdf329faf",
            "c6f91dbfcb650a6932a166513b824faedfbd315093e83e5ee2b1d46b9c2df744",
        ),
        (
            "bcea1283422de22faedd419c84b8d9f79c4cd5e5efaeb3bac248914a1cd091ff",
            "cb75f150720e87ddca3b2804ec78ee8bf3b076653fd261828ee9035c0b940636",
            "2584fcb30b5db9765adb80cf670c7fcdd58dce9e79329d3b8514c8eed6d0dbf3",
            "c0c8e9dfbeb1817cc94e5e0b9e0528f92962feedd5d5d40aa5e95191be178dbe",
        ), 1060, 4, 15, 1208, "TOKEN_EXACT",
    ),
    I136Q8OracleRecord(
        "cjk_prompt", (19526, 254, 25001, 121), (164, 108, 255, 7), "谭(",
        ("e8", "b0", "ad", "28"), 7,
        (
            "c7003da916c7e3dd1e081b98804be3e39100d5d691985497bd4834456dff4f78",
            "c92a3eb1aaeb7afbc3af3e439403e52043bd937bcf46f0da561eecce3419cc83",
            "c9d3624be2e5eb34a322a3dd44d0b4d8ce6c280c0628cbc7ae50bba1f00ab017",
            "1c7bd0983d58327cc38a5ca0920c8692f02c4ab6b88f11e1362b1067552522b3",
            "f7ce5cea19caa407edd763c0b1ff66702af8a5c7ce08468f8271c166146d622a",
            "e958d774c516e0f7b4c2f8e0a306176272c996c6e6b874dce042e63f26235a2e",
            "fc224d86d8b3ffd653a12a18f1d1746027cf56f2f6ded33ec48a1b2511ae17ed",
        ),
        (
            "97a2e7cdcdb0e395650763ab768b520e08dc4140781d11256fbf3d272b54cd46",
            "d77dd21645c9cd64a127aef3de0e0031408b9a611a09317522c833cf739e782a",
            "9ff65481bc2ebfe0416e426c08c0da09d0826c22c6bad052649b9a28d5a2f18a",
            "349365e281bae6db7118ec47957c991b28158891ce47dbc4c60d7fa056744bcb",
        ), 1855, 7, 15, 2114, "DIFF_DISCLOSED",
    ),
    I136Q8OracleRecord(
        "emoji_prompt", (8582, 25081), (38461, 241, 25, 314), "間: I",
        ("e996", "93", "3a", "2049"), 5,
        (
            "21fc8637cd218a0830466156d6cefe0bbaf7527b676770d68cf9e30c9ba14324",
            "4784dbda1134167656e29a666f133e3785f03b80b5452f2f305689f8563091cd",
            "417429ec9904f52a843d2d308a4f128914a35831b99cbf132331e53bf93ce476",
            "f33a42980ab21847e251453a8e1d4dc7aec63648c20d7d4a3610ce6af7d12ce4",
            "26932e8e6c5500a9b7b3b3d74ee632d1ebfba9cb4110d21196a5a5ca1bb836a9",
        ),
        (
            "1d27238222f8c63554c5bc231bb94bdc5032aa31aaa31067dba52e5730f94502",
            "bd8bd27425e1ab666f86eb43b885726377f7b147917ebb4a56092cbfb162534b",
            "d940da51c1b1a85df63dbe44bbea79e7f0837edb6c09d296ff53ac622810e009",
            "dd583fdfbb1835da2dd46c0123f5a72792a5c430899682b6337b2b2d86ef65b0",
        ), 1325, 5, 15, 1510, "TOKEN_EXACT",
    ),
)


def verify_i136_source_seal() -> None:
    for logical, expected in SOURCE_SHA256S.items():
        path = REPO_ROOT / logical
        if not path.is_file() or path.is_symlink():
            raise RuntimeError(
                f"I136 source seal path is not a regular file: {logical}"
            )
        observed = hashlib.sha256(path.read_bytes()).hexdigest()
        if observed != expected:
            raise RuntimeError(f"I136 source seal drifted: {logical}")


def validate_i136_q8_oracles(
    prepared: object, tokenizer: object
) -> tuple[I136Q8OracleRecord, ...]:
    """Validate admissions using the caller's prepared model and tokenizer."""
    from test import qualcomm_e2e_m11_r0_canonical_prefix_board_driver as r0
    from test import qualcomm_e2e_m11_i136_heterogeneous_text_contract as contract
    from test.qualcomm_e2e_m2_reference_runner import BoardFreeQ8ReferenceRunner
    from helion._compiler.qualcomm import resident_gpt2_text as text

    verify_i136_source_seal()
    r0.verify_prepared_unchanged(prepared)
    receipt = prepared.prefix_result.asset_receipt
    if (
        receipt.model_state_sha256 != MODEL_STATE_SHA256
        or receipt.manifest_sha256 != MANIFEST_SHA256
        or receipt.binding_sha256 != ASSET_BINDING_SHA256
        or receipt.quantization_contract_id != Q8_CONTRACT_ID
    ):
        raise RuntimeError("I136 prepared Q8 asset identity drifted")
    if (
        type(tokenizer) is not text.PinnedLocalGPT2Tokenizer
        or tokenizer.seal.revision != TOKENIZER_REVISION
        or tokenizer.seal != text.PINNED_GPT2_TOKENIZER_SEAL
    ):
        raise RuntimeError("I136 tokenizer identity drifted")
    cases = {case.name: case for case in contract.I136_TEXT_CASES}
    if set(cases) != {record.name for record in I136_Q8_ORACLES} | {
        "configured_eos_first_token", "boundary_22_steps"
    }:
        raise RuntimeError("I136 contract/oracle case inventory drifted")
    for record in I136_Q8_ORACLES:
        case = cases[record.name]
        raw_bytes = tuple(
            tokenizer.token_bytes(token_id)
            for token_id in record.generated_token_ids
        )
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        deltas = tuple(
            decoder.decode(raw, final=index + 1 == len(raw_bytes))
            for index, raw in enumerate(raw_bytes)
        )
        decoded = "".join(deltas)
        if (
            tokenizer.encode(case.prompt) != record.prompt_token_ids
            or tuple(raw.hex() for raw in raw_bytes)
            != record.generated_raw_byte_hex
            or record.generated_raw_byte_hex
            != case.expected_generated_raw_byte_hex
            or deltas != case.expected_text_deltas
            or decoded != record.generated_text
            or "\ufffd" in decoded
            or (
                record.name in {"cjk_prompt", "emoji_prompt"}
                and deltas[0] != ""
            )
        ):
            raise RuntimeError(f"I136 tokenizer replay drifted: {record.name}")
        runner = BoardFreeQ8ReferenceRunner()
        result = prepared.bound_model.generate(
            runner, record.prompt_token_ids, max_new_tokens=case.max_new_tokens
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
            raise RuntimeError(f"I136 Q8 oracle replay drifted: {record.name}")
    return I136_Q8_ORACLES


def replay_i136_q8_oracles() -> tuple[I136Q8OracleRecord, ...]:
    """Rebuild once and recompute every admission without touching a board."""
    from test import qualcomm_e2e_m11_r0_canonical_prefix_board_driver as r0
    from helion._compiler.qualcomm import resident_gpt2_text as text

    prepared = r0.rebuild_m10_prelock()
    snapshot = Path.home() / r0.SNAPSHOT_LOGICAL
    tokenizer = text.load_pinned_local_gpt2_tokenizer(snapshot)
    records = validate_i136_q8_oracles(prepared, tokenizer)
    r0.verify_prepared_unchanged(prepared)
    return records


if __name__ == "__main__":
    replay_i136_q8_oracles()
