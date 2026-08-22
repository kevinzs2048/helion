"""I63 R0H dual-reference oracle capture contract."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Final

import numpy as np

from helion._compiler.qualcomm import resident_gpt2_experimental_canonical_prefix as canonical_prefix
from helion._compiler.qualcomm import resident_gpt2_generation as generation
from helion._compiler.qualcomm import resident_gpt2_model as model_adapter
from helion._compiler.qualcomm.resident_gpt2 import ResidentGPT2Q8Request
from test import qualcomm_e2e_m2_reference_runner as reference
from test import (
    qualcomm_e2e_m11_i60_r0h_resident_decode_capture_transport_boundary as i60,
)
from test import (
    qualcomm_e2e_m11_i61_r0h_resident_decode_streaming_materialization_collector
    as i61,
)


WORK_ORDER: Final = "M11-R0H-OFFBOARD-DUAL-REFERENCE-ORACLE-CAPTURE-PACKAGE"
PURPOSE: Final = "M11-R0H-DUAL-REFERENCE-ORACLE-CAPTURE"
REFUSAL: Final = "OFFBOARD_I63_R0H_DUAL_REFERENCE_ORACLE_CAPTURE_REFUSED"
EXPECTED_MATERIALIZATION_COUNT: Final = 40
RESULT_FIELDS: Final = (
    "oracle_a_package",
    "oracle_b_package",
    "arm_a_generation_witness",
    "arm_b_generation_witness",
    "ingress_sha256",
    "layer0_ln1_gamma_sha256",
    "layer0_ln1_beta_sha256",
    "arm_a_materialization_count",
    "arm_b_materialization_count",
    "arm_a_request_close_count",
    "arm_b_request_close_count",
    "arm_a_arena_count",
    "arm_b_arena_count",
    "arm_a_arena_release_once_count",
    "arm_b_arena_release_once_count",
    "arm_a_temporary_count",
    "arm_b_temporary_count",
    "arm_a_temporary_release_once_count",
    "arm_b_temporary_release_once_count",
)
WITNESS_FIELDS: Final = (
    "generated_token_ids",
    "selection_logits_sha256s",
    "imported_final_hidden_sha256",
    "decode_ingress_sha256s",
    "terminal_sha256",
)


class R0HDualReferenceOracleCaptureRefusedError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class R0HGenerationWitness:
    generated_token_ids: tuple[int, ...]
    selection_logits_sha256s: tuple[str, ...]
    imported_final_hidden_sha256: str
    decode_ingress_sha256s: tuple[str, ...]
    terminal_sha256: str


@dataclass(frozen=True, slots=True)
class DualReferenceOracleCaptureResult:
    oracle_a_package: i60.CaptureDigestPackage
    oracle_b_package: i60.CaptureDigestPackage
    arm_a_generation_witness: R0HGenerationWitness
    arm_b_generation_witness: R0HGenerationWitness
    ingress_sha256: str
    layer0_ln1_gamma_sha256: str
    layer0_ln1_beta_sha256: str
    arm_a_materialization_count: int
    arm_b_materialization_count: int
    arm_a_request_close_count: int
    arm_b_request_close_count: int
    arm_a_arena_count: int
    arm_b_arena_count: int
    arm_a_arena_release_once_count: int
    arm_b_arena_release_once_count: int
    arm_a_temporary_count: int
    arm_b_temporary_count: int
    arm_a_temporary_release_once_count: int
    arm_b_temporary_release_once_count: int


@dataclass(frozen=True, slots=True)
class _ArmFacts:
    package: i60.CaptureDigestPackage
    generation_witness: R0HGenerationWitness
    materialization_count: int
    request_close_count: int
    arena_count: int
    arena_release_once_count: int
    temporary_count: int
    temporary_release_once_count: int


def validate_generation_witness(value: object) -> bool:
    try:
        return (
            type(value) is R0HGenerationWitness
            and tuple(value.__dataclass_fields__) == WITNESS_FIELDS
            and type(value.generated_token_ids) is tuple
            and len(value.generated_token_ids) == 2
            and all(
                type(token_id) is int
                and 0 <= token_id < generation.GPT2_VOCAB_SIZE
                for token_id in value.generated_token_ids
            )
            and type(value.selection_logits_sha256s) is tuple
            and len(value.selection_logits_sha256s) == 2
            and all(
                type(digest) is str
                and i60.SHA256_RE.fullmatch(digest) is not None
                for digest in value.selection_logits_sha256s
            )
            and type(value.imported_final_hidden_sha256) is str
            and i60.SHA256_RE.fullmatch(
                value.imported_final_hidden_sha256
            )
            is not None
            and type(value.decode_ingress_sha256s) is tuple
            and len(value.decode_ingress_sha256s) == 1
            and type(value.decode_ingress_sha256s[0]) is str
            and i60.SHA256_RE.fullmatch(value.decode_ingress_sha256s[0])
            is not None
            and type(value.terminal_sha256) is str
            and i60.SHA256_RE.fullmatch(value.terminal_sha256) is not None
        )
    except BaseException:
        return False


def validate_dual_reference_result(value: object) -> bool:
    try:
        if (
            type(value) is not DualReferenceOracleCaptureResult
            or tuple(value.__dataclass_fields__) != RESULT_FIELDS
            or i60.validate_capture_digest_package(value.oracle_a_package)
            is not True
            or i60.validate_capture_digest_package(value.oracle_b_package)
            is not True
            or value.oracle_a_package != value.oracle_b_package
            or validate_generation_witness(value.arm_a_generation_witness)
            is not True
            or validate_generation_witness(value.arm_b_generation_witness)
            is not True
            or value.arm_a_generation_witness
            != value.arm_b_generation_witness
            or value.arm_a_generation_witness.terminal_sha256
            != value.oracle_a_package.terminal_sha256
            or value.arm_b_generation_witness.terminal_sha256
            != value.oracle_b_package.terminal_sha256
            or type(value.ingress_sha256) is not str
            or i60.SHA256_RE.fullmatch(value.ingress_sha256) is None
            or type(value.layer0_ln1_gamma_sha256) is not str
            or i60.SHA256_RE.fullmatch(value.layer0_ln1_gamma_sha256) is None
            or type(value.layer0_ln1_beta_sha256) is not str
            or i60.SHA256_RE.fullmatch(value.layer0_ln1_beta_sha256) is None
        ):
            return False
        pre_ln = value.oracle_a_package.pre_ln_resident
        if (
            i60.validate_pre_ln_resident_digest_capture(pre_ln) is not True
            or pre_ln.ingress_sha256 != value.ingress_sha256
            or pre_ln.gamma_sha256 != value.layer0_ln1_gamma_sha256
            or pre_ln.beta_sha256 != value.layer0_ln1_beta_sha256
        ):
            return False
        if (
            value.arm_a_generation_witness.decode_ingress_sha256s
            != (value.ingress_sha256,)
            or value.arm_b_generation_witness.decode_ingress_sha256s
            != (value.ingress_sha256,)
        ):
            return False
        scalar_names = RESULT_FIELDS[7:]
        if any(type(getattr(value, name)) is not int for name in scalar_names):
            return False
        return (
            value.arm_a_materialization_count
            == value.arm_b_materialization_count
            == EXPECTED_MATERIALIZATION_COUNT
            and value.arm_a_request_close_count
            == value.arm_b_request_close_count
            == 1
            and value.arm_a_arena_count > 0
            and value.arm_b_arena_count > 0
            and value.arm_a_arena_count
            == value.arm_a_arena_release_once_count
            and value.arm_b_arena_count
            == value.arm_b_arena_release_once_count
            and value.arm_a_temporary_count > 0
            and value.arm_b_temporary_count > 0
            and value.arm_a_temporary_count
            == value.arm_a_temporary_release_once_count
            and value.arm_b_temporary_count
            == value.arm_b_temporary_release_once_count
        )
    except BaseException:
        return False


def _validate_model_and_state(
    model: object,
    state: object,
) -> tuple[
    generation.ResidentGPT2Q8GenerationModel,
    canonical_prefix.ExperimentalCanonicalPrefixState,
    tuple[int, ...],
]:
    if type(model) is not generation.ResidentGPT2Q8GenerationModel:
        raise TypeError("model type")
    if type(state) is not canonical_prefix.ExperimentalCanonicalPrefixState:
        raise TypeError("state type")
    prompt = generation._require_token_tuple(
        state.prompt_token_ids,
        path="state.prompt_token_ids",
        allow_empty=False,
    )
    provenance = model.assets.provenance
    if (
        type(state.schedule_evidence) is not (
            canonical_prefix.ExperimentalCanonicalPrefixScheduleEvidence
        )
        or type(state.contract_id) is not str
        or state.contract_id
        != canonical_prefix.EXPERIMENTAL_CANONICAL_PREFIX_CONTRACT_ID
        or type(state.schedule_evidence.contract_id) is not str
        or state.schedule_evidence.contract_id
        != canonical_prefix.EXPERIMENTAL_CANONICAL_PREFIX_CONTRACT_ID
        or type(state.model_state_sha256) is not str
        or type(state.quantization_contract_id) is not str
        or type(provenance.model_state_sha256) is not str
        or state.model_state_sha256 != provenance.model_state_sha256
        or type(provenance.quantization_contract_id) is not str
        or state.quantization_contract_id
        != provenance.quantization_contract_id
        or state.quantization_contract_id
        != model_adapter.Q8_QUANTIZATION_CONTRACT_ID
        or state.schedule_evidence.prompt_length != len(prompt)
        or len(prompt) + 2 > generation.GPT2_POSITION_COUNT
    ):
        raise ValueError("canonical-prefix provenance")
    return model, state, prompt


def _ingress_snapshot(
    model: generation.ResidentGPT2Q8GenerationModel,
    state: canonical_prefix.ExperimentalCanonicalPrefixState,
    prompt: tuple[int, ...],
) -> tuple[bytes, str]:
    first_token_id, _first_logits_sha256 = generation._select_greedy_token(
        state.final_hidden,
        model.lm_head_weight,
    )
    ingress = generation._build_host_ingress(
        model.token_embedding,
        model.position_embedding,
        token_id=first_token_id,
        position=len(prompt),
    )
    if (
        type(ingress) is not np.ndarray
        or ingress.dtype.str != "<f4"
        or ingress.shape != (1, 768)
        or not ingress.flags.c_contiguous
    ):
        raise ValueError("ingress contract")
    snapshot = bytes(memoryview(ingress).cast("B"))
    if len(snapshot) != i60.PAYLOAD_NBYTES:
        raise ValueError("ingress bytes")
    return snapshot, hashlib.sha256(snapshot).hexdigest()


def _independent_ingress(snapshot: bytes) -> np.ndarray:
    ingress = np.frombuffer(snapshot, dtype=np.dtype("<f4")).reshape(1, 768)
    return np.array(ingress, dtype=np.dtype("<f4"), order="C", copy=True)


def _layer0_ln1_param_sha256s(
    model: generation.ResidentGPT2Q8GenerationModel,
) -> tuple[str, str]:
    params = model.assets.layer_norms["transformer.h.0.ln_1"]
    values = (params.gamma, params.beta)
    if any(
        type(value) is not np.ndarray
        or value.dtype.str != "<f4"
        or value.shape != (768,)
        or value.flags.c_contiguous is not True
        or value.flags.writeable is not False
        or bool(
            np.logical_and.reduce(
                np.isfinite(value).reshape(-1), initial=True
            )
        )
        is not True
        for value in values
    ):
        raise ValueError("layer0 LN1 parameter contract")
    return tuple(
        hashlib.sha256(memoryview(value).cast("B")).hexdigest()
        for value in values
    )


def _state_guard(
    state: canonical_prefix.ExperimentalCanonicalPrefixState,
) -> str:
    digest = hashlib.sha256()
    evidence = state.schedule_evidence
    if type(evidence) is not (
        canonical_prefix.ExperimentalCanonicalPrefixScheduleEvidence
    ):
        raise ValueError("state evidence guard")
    evidence_fields = tuple(evidence.__dataclass_fields__)
    evidence_values = tuple(getattr(evidence, name) for name in evidence_fields)
    metadata = (
        state.prompt_token_ids,
        state.model_state_sha256,
        state.quantization_contract_id,
        state.contract_id,
        evidence_fields,
        evidence_values,
    )
    digest.update(repr(metadata).encode("utf-8"))
    for group in (state.key_cache, state.value_cache):
        if type(group) is not tuple or len(group) != 12:
            raise ValueError("state cache guard")
        for array in group:
            if type(array) is not np.ndarray:
                raise ValueError("state cache guard")
            digest.update(
                repr(
                    (
                        array.dtype.str,
                        array.shape,
                        array.strides,
                        bool(array.flags.c_contiguous),
                        bool(array.flags.writeable),
                    )
                ).encode("utf-8")
            )
            digest.update(memoryview(array).cast("B"))
    if type(state.final_hidden) is not np.ndarray:
        raise ValueError("state hidden guard")
    digest.update(
        repr(
            (
                state.final_hidden.dtype.str,
                state.final_hidden.shape,
                state.final_hidden.strides,
                bool(state.final_hidden.flags.c_contiguous),
                bool(state.final_hidden.flags.writeable),
            )
        ).encode("utf-8")
    )
    digest.update(memoryview(state.final_hidden).cast("B"))
    return digest.hexdigest()


def _run_arm(
    model: generation.ResidentGPT2Q8GenerationModel,
    state: canonical_prefix.ExperimentalCanonicalPrefixState,
    prompt: tuple[int, ...],
    snapshot: bytes,
) -> _ArmFacts:
    runner = reference.BoardFreeQ8ReferenceRunner()
    if type(runner) is not reference.BoardFreeQ8ReferenceRunner:
        raise TypeError("runner type")
    collector = i61.StreamingMaterializationCollector(require_pre_ln=True)
    if type(collector) is not i61.StreamingMaterializationCollector:
        raise TypeError("collector type")
    request = model.assets.create_request(
        runner,
        kv_capacity=len(prompt) + 1,
    )
    package: i60.CaptureDigestPackage
    witness: R0HGenerationWitness
    close_count = 0
    try:
        if type(request) is not ResidentGPT2Q8Request:
            raise TypeError("request type")
        first_token_id, first_logits_sha256 = generation._select_greedy_token(
            state.final_hidden,
            model.lm_head_weight,
        )
        imported_final_hidden_sha256 = (
            generation._sha256_fp32_c_little_endian(
                state.final_hidden,
                path="arm.state.final_hidden",
            )
        )
        ingress = generation._build_host_ingress(
            model.token_embedding,
            model.position_embedding,
            token_id=first_token_id,
            position=len(prompt),
        )
        ingress_bytes = bytes(memoryview(ingress).cast("B"))
        ingress_sha256 = hashlib.sha256(ingress_bytes).hexdigest()
        if ingress_bytes != snapshot:
            raise RuntimeError("arm independent ingress disagreement")
        request.seed_experimental_canonical_prefix_kv(
            key_cache=state.key_cache,
            value_cache=state.value_cache,
        )
        terminal, package = request.token_step_with_diagnostic(
            ingress,
            collector,
        )
        second_token_id, second_logits_sha256 = (
            generation._select_greedy_token(
                terminal,
                model.lm_head_weight,
            )
        )
        terminal_sha256 = generation._sha256_fp32_c_little_endian(
            terminal,
            path="arm.terminal",
        )
        witness = R0HGenerationWitness(
            generated_token_ids=(first_token_id, second_token_id),
            selection_logits_sha256s=(
                first_logits_sha256,
                second_logits_sha256,
            ),
            imported_final_hidden_sha256=imported_final_hidden_sha256,
            decode_ingress_sha256s=(ingress_sha256,),
            terminal_sha256=terminal_sha256,
        )
        del terminal, ingress, ingress_bytes
        if (
            runner.materialization_count != EXPECTED_MATERIALIZATION_COUNT
            or i60.validate_capture_digest_package(package) is not True
            or collector.state != i61.STATE_FINALIZED
            or collector.captured_count != 0
            or collector.next_coordinate is not None
            or validate_generation_witness(witness) is not True
            or witness.terminal_sha256 != package.terminal_sha256
            or witness.decode_ingress_sha256s
            != (package.pre_ln_resident.ingress_sha256,)
        ):
            raise RuntimeError("arm diagnostic contract")
    finally:
        close_count += 1
        request.close()  # type: ignore[attr-defined]
    arenas = runner.arenas
    temporaries = runner.temporaries
    if (
        close_count != 1
        or runner.runner_close_calls != 0
        or not arenas
        or not temporaries
        or any(arena.release_count != 1 for arena in arenas)
        or any(arena.release_attempts != 1 for arena in arenas)
        or any(temporary.release_count != 1 for temporary in temporaries)
        or any(temporary.release_attempts != 1 for temporary in temporaries)
    ):
        raise RuntimeError("arm release contract")
    return _ArmFacts(
        package=package,
        generation_witness=witness,
        materialization_count=runner.materialization_count,
        request_close_count=close_count,
        arena_count=len(arenas),
        arena_release_once_count=sum(
            arena.release_count == 1 for arena in arenas
        ),
        temporary_count=len(temporaries),
        temporary_release_once_count=sum(
            temporary.release_count == 1 for temporary in temporaries
        ),
    )


def capture_dual_reference_oracle(
    model: generation.ResidentGPT2Q8GenerationModel,
    state: canonical_prefix.ExperimentalCanonicalPrefixState,
) -> DualReferenceOracleCaptureResult:
    """Capture two independent board-free first-decode oracle packages."""
    try:
        exact_model, exact_state, prompt = _validate_model_and_state(
            model,
            state,
        )
        snapshot, ingress_sha256 = _ingress_snapshot(
            exact_model,
            exact_state,
            prompt,
        )
        gamma_sha256, beta_sha256 = _layer0_ln1_param_sha256s(exact_model)
        state_guard = _state_guard(exact_state)
        arm_a = _run_arm(
            exact_model,
            exact_state,
            prompt,
            snapshot,
        )
        if _state_guard(exact_state) != state_guard:
            raise RuntimeError("arm A changed shared state")
        pre_b_snapshot, pre_b_ingress_sha256 = _ingress_snapshot(
            exact_model,
            exact_state,
            prompt,
        )
        if (
            pre_b_snapshot != snapshot
            or pre_b_ingress_sha256 != ingress_sha256
        ):
            raise RuntimeError("arm A changed shared input")
        arm_b = _run_arm(
            exact_model,
            exact_state,
            prompt,
            snapshot,
        )
        if _state_guard(exact_state) != state_guard:
            raise RuntimeError("arm B changed shared state")
        post_snapshot, post_ingress_sha256 = _ingress_snapshot(
            exact_model,
            exact_state,
            prompt,
        )
        if (
            arm_a.package != arm_b.package
            or arm_a.generation_witness != arm_b.generation_witness
            or post_snapshot != snapshot
            or post_ingress_sha256 != ingress_sha256
        ):
            raise RuntimeError("dual oracle disagreement")
        result = DualReferenceOracleCaptureResult(
            oracle_a_package=arm_a.package,
            oracle_b_package=arm_b.package,
            arm_a_generation_witness=arm_a.generation_witness,
            arm_b_generation_witness=arm_b.generation_witness,
            ingress_sha256=ingress_sha256,
            layer0_ln1_gamma_sha256=gamma_sha256,
            layer0_ln1_beta_sha256=beta_sha256,
            arm_a_materialization_count=arm_a.materialization_count,
            arm_b_materialization_count=arm_b.materialization_count,
            arm_a_request_close_count=arm_a.request_close_count,
            arm_b_request_close_count=arm_b.request_close_count,
            arm_a_arena_count=arm_a.arena_count,
            arm_b_arena_count=arm_b.arena_count,
            arm_a_arena_release_once_count=arm_a.arena_release_once_count,
            arm_b_arena_release_once_count=arm_b.arena_release_once_count,
            arm_a_temporary_count=arm_a.temporary_count,
            arm_b_temporary_count=arm_b.temporary_count,
            arm_a_temporary_release_once_count=(
                arm_a.temporary_release_once_count
            ),
            arm_b_temporary_release_once_count=(
                arm_b.temporary_release_once_count
            ),
        )
        if validate_dual_reference_result(result) is not True:
            raise RuntimeError("dual oracle result contract")
        return result
    except BaseException:
        raise R0HDualReferenceOracleCaptureRefusedError(
            REFUSAL
        ) from None
