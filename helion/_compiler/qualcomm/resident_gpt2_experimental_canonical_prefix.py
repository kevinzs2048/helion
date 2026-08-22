"""Explicit board-free canonical-prefix production interface for GPT-2 Q8.

This module owns an opt-in schedule and an immutable handoff artifact.  It
does not select a product/default route, claim device execution, or claim a
high-performance batched attention implementation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any
from typing import Protocol

import numpy as np

from .resident_gpt2 import GPT2_HEAD_COUNT
from .resident_gpt2 import GPT2_HEAD_DIM
from .resident_gpt2 import GPT2_HIDDEN_SIZE
from .resident_gpt2 import GPT2_LAYER_COUNT
from .resident_gpt2_model import Q8_QUANTIZATION_CONTRACT_ID


__all__ = [
    "ExperimentalCanonicalPrefixError",
    "ExperimentalCanonicalPrefixExecutor",
    "ExperimentalCanonicalPrefixScheduleEvidence",
    "ExperimentalCanonicalPrefixState",
    "run_experimental_canonical_prefix",
]


EXPERIMENTAL_CANONICAL_PREFIX_CONTRACT_ID = (
    "gpt2_124m_q8.experimental_canonical_prefix.v1"
)
EXPERIMENTAL_CANONICAL_PREFIX_TRACK_A_LABEL = (
    "BATCH_MODEL_WITH_Q1_PREFIX_SDPA_LOOP_NOT_HIGH_PERFORMANCE_BATCHED"
)
EXPERIMENTAL_CANONICAL_PREFIX_M7_SCHEMA = (
    "helion.qualcomm.e2e_m7."
    "prefix_scheduled_q8_observed_torch_authority_a2.v1"
)
EXPERIMENTAL_CANONICAL_PREFIX_M7_ATTEMPT_ID = (
    "M7_TRACK_A2_OBSERVED_Q8_AUTHORITY_ONE_SHOT"
)
EXPERIMENTAL_CANONICAL_PREFIX_M7_AUTHORITY = (
    "FROZEN_M4_OBSERVED_TORCH_ROWWISE_OWN_ARM"
)
EXPERIMENTAL_CANONICAL_PREFIX_M7_HELPER_SHA256 = (
    "dab167cb48e0067c1d2cbeaa9d449820dbbf8ccc7ee1564e075c0922a8992cdc"
)
EXPERIMENTAL_CANONICAL_PREFIX_M7_TEST_SHA256 = (
    "0947564b3cf98005d30b960a55cad0158b9d5aea960e68fdf0cc80fd5b38f725"
)

_GPT2_VOCAB_SIZE = 50257
_LOWER_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class ExperimentalCanonicalPrefixError(ValueError):
    """An explicit canonical-prefix state or schedule contract violation."""


def _require_exact_sha256(value: Any, *, path: str) -> str:
    if type(value) is not str or _LOWER_SHA256.fullmatch(value) is None:
        raise ExperimentalCanonicalPrefixError(
            f"{path} must be a lowercase 64-hex SHA256"
        )
    return value


def _require_prompt_token_ids(
    value: Any,
    *,
    prompt_length: int | None,
) -> tuple[int, ...]:
    if type(value) is not tuple or not value:
        raise ExperimentalCanonicalPrefixError(
            "prompt_token_ids must be a non-empty exact tuple"
        )
    if len(value) > 1024:
        raise ExperimentalCanonicalPrefixError(
            "prompt_token_ids length must be at most 1024"
        )
    if prompt_length is not None and len(value) != prompt_length:
        raise ExperimentalCanonicalPrefixError(
            "prompt_token_ids length must equal canonical prompt length"
        )
    for index, token_id in enumerate(value):
        if type(token_id) is not int:
            raise ExperimentalCanonicalPrefixError(
                f"prompt_token_ids[{index}] must be an exact int"
            )
        if not 0 <= token_id < _GPT2_VOCAB_SIZE:
            raise ExperimentalCanonicalPrefixError(
                f"prompt_token_ids[{index}] is outside the GPT-2 vocabulary"
            )
    return tuple(token_id for token_id in value)


def _require_q8_contract(value: Any) -> str:
    if (
        type(value) is not str
        or value != Q8_QUANTIZATION_CONTRACT_ID
    ):
        raise ExperimentalCanonicalPrefixError(
            "quantization_contract_id must be the frozen GPT-2 Q8 contract"
        )
    return value


def _immutable_fp32_snapshot(
    value: Any,
    *,
    shape: tuple[int, ...],
    path: str,
) -> np.ndarray:
    if type(value) is not np.ndarray:
        raise ExperimentalCanonicalPrefixError(
            f"{path} must be an explicit numpy.ndarray"
        )
    if value.dtype != np.float32:
        raise ExperimentalCanonicalPrefixError(
            f"{path} must have dtype float32, got {value.dtype}"
        )
    if value.shape != shape:
        raise ExperimentalCanonicalPrefixError(
            f"{path} must have shape {shape}, got {value.shape}"
        )
    if not value.flags.c_contiguous:
        raise ExperimentalCanonicalPrefixError(
            f"{path} must be C-contiguous"
        )
    if not bool(
        np.logical_and.reduce(np.isfinite(value).reshape(-1), initial=True)
    ):
        raise ExperimentalCanonicalPrefixError(
            f"{path} must contain only finite values"
        )
    immutable_bytes = value.tobytes(order="C")
    return np.frombuffer(immutable_bytes, dtype=np.float32).reshape(shape)


def _snapshot_canonical_cache(
    value: Any,
    *,
    prompt_length: int,
    path: str,
) -> tuple[np.ndarray, ...]:
    if type(value) is not tuple or len(value) != GPT2_LAYER_COUNT:
        raise ExperimentalCanonicalPrefixError(
            f"{path} must be an exact tuple of {GPT2_LAYER_COUNT} layers"
        )
    shape = (
        1,
        GPT2_HEAD_COUNT,
        prompt_length,
        GPT2_HEAD_DIM,
    )
    return tuple(
        _immutable_fp32_snapshot(
            layer,
            shape=shape,
            path=f"{path}[{index}]",
        )
        for index, layer in enumerate(value)
    )


@dataclass(frozen=True)
class ExperimentalCanonicalPrefixScheduleEvidence:
    """Honest schedule accounting and frozen offboard evidence basis.

    M7 is basis-only: this caller-injected executor is not provenance-bound,
    did not rerun M7, and did not establish current equivalence.  None of those
    basis facts is a device, product-route, or current correctness claim.
    """

    prompt_length: int
    qkv_batch_calls: int
    layer_tail_batch_calls: int
    native_sdpa_calls: int
    final_layer_norm_calls: int
    logical_projection_batch_calls: int
    logical_projection_row_equivalents: int
    attention_score_cells_per_head: int
    attention_score_cells_all_heads: int
    track_a_label: str = EXPERIMENTAL_CANONICAL_PREFIX_TRACK_A_LABEL
    high_performance: bool = False
    high_performance_batched: bool = False
    product_route_eligible: bool = False
    default_route_eligible: bool = False
    device_execution_claimed: bool = False
    m7_evidence_basis_only: bool = True
    m7_current_run_reproduced: bool = False
    executor_provenance_verified: bool = False
    canonical_prefix_equivalence_claimed: bool = False
    m7_schema: str = EXPERIMENTAL_CANONICAL_PREFIX_M7_SCHEMA
    m7_attempt_id: str = EXPERIMENTAL_CANONICAL_PREFIX_M7_ATTEMPT_ID
    m7_observed_q8_authority: str = (
        EXPERIMENTAL_CANONICAL_PREFIX_M7_AUTHORITY
    )
    m7_helper_sha256: str = EXPERIMENTAL_CANONICAL_PREFIX_M7_HELPER_SHA256
    m7_test_sha256: str = EXPERIMENTAL_CANONICAL_PREFIX_M7_TEST_SHA256
    m7_direct_relations: int = 336
    m7_composed_relations: int = 6468
    m7_quant_records_per_arm: int = 1344
    m7_quant_code_cells_per_arm: int = 1806336
    m7_logical_qkv_identities: int = 1008
    m7_prompt_length: int = 28
    m7_p_installed_sdpa_calls: int = 12
    m7_p_native_prefix_calls: int = 336
    m7_s_installed_sdpa_calls: int = 336
    m7_s_native_prefix_calls: int = 336
    m7_p_projection_calls: int = 48
    m7_p_projection_row_equivalents: int = 1344
    m7_s_projection_calls: int = 1344
    m7_s_projection_row_equivalents: int = 1344
    m7_outcome: str = "OWNER_EQUIVALENT_QUANT_EXACT"
    m7_product_route_eligible: bool = False
    m7_default_route_eligible: bool = False
    contract_id: str = EXPERIMENTAL_CANONICAL_PREFIX_CONTRACT_ID

    def __post_init__(self) -> None:
        prompt_length = self.prompt_length
        if (
            type(prompt_length) is not int
            or not 1 <= prompt_length <= 1024
        ):
            raise ExperimentalCanonicalPrefixError(
                "schedule prompt_length must be an exact int in [1, 1024]"
            )
        triangular = prompt_length * (prompt_length + 1) // 2
        expected = (
            ("qkv_batch_calls", self.qkv_batch_calls, GPT2_LAYER_COUNT),
            (
                "layer_tail_batch_calls",
                self.layer_tail_batch_calls,
                GPT2_LAYER_COUNT,
            ),
            (
                "native_sdpa_calls",
                self.native_sdpa_calls,
                GPT2_LAYER_COUNT * prompt_length,
            ),
            (
                "final_layer_norm_calls",
                self.final_layer_norm_calls,
                1,
            ),
            (
                "logical_projection_batch_calls",
                self.logical_projection_batch_calls,
                4 * GPT2_LAYER_COUNT,
            ),
            (
                "logical_projection_row_equivalents",
                self.logical_projection_row_equivalents,
                4 * GPT2_LAYER_COUNT * prompt_length
            ),
            (
                "attention_score_cells_per_head",
                self.attention_score_cells_per_head,
                GPT2_LAYER_COUNT * triangular,
            ),
            (
                "attention_score_cells_all_heads",
                self.attention_score_cells_all_heads,
                GPT2_LAYER_COUNT * GPT2_HEAD_COUNT * triangular,
            ),
        )
        for field_name, actual_value, expected_value in expected:
            if (
                type(actual_value) is not type(expected_value)
                or actual_value != expected_value
            ):
                raise ExperimentalCanonicalPrefixError(
                    f"schedule {field_name} must be {expected_value}"
                )
        frozen = (
            (
                "track_a_label",
                self.track_a_label,
                EXPERIMENTAL_CANONICAL_PREFIX_TRACK_A_LABEL,
            ),
            ("high_performance", self.high_performance, False),
            (
                "high_performance_batched",
                self.high_performance_batched,
                False,
            ),
            (
                "product_route_eligible",
                self.product_route_eligible,
                False,
            ),
            (
                "default_route_eligible",
                self.default_route_eligible,
                False,
            ),
            (
                "device_execution_claimed",
                self.device_execution_claimed,
                False,
            ),
            (
                "m7_evidence_basis_only",
                self.m7_evidence_basis_only,
                True,
            ),
            (
                "m7_current_run_reproduced",
                self.m7_current_run_reproduced,
                False,
            ),
            (
                "executor_provenance_verified",
                self.executor_provenance_verified,
                False,
            ),
            (
                "canonical_prefix_equivalence_claimed",
                self.canonical_prefix_equivalence_claimed,
                False,
            ),
            (
                "m7_schema",
                self.m7_schema,
                EXPERIMENTAL_CANONICAL_PREFIX_M7_SCHEMA,
            ),
            (
                "m7_attempt_id",
                self.m7_attempt_id,
                EXPERIMENTAL_CANONICAL_PREFIX_M7_ATTEMPT_ID,
            ),
            (
                "m7_observed_q8_authority",
                self.m7_observed_q8_authority,
                EXPERIMENTAL_CANONICAL_PREFIX_M7_AUTHORITY
            ),
            (
                "m7_helper_sha256",
                self.m7_helper_sha256,
                EXPERIMENTAL_CANONICAL_PREFIX_M7_HELPER_SHA256,
            ),
            (
                "m7_test_sha256",
                self.m7_test_sha256,
                EXPERIMENTAL_CANONICAL_PREFIX_M7_TEST_SHA256,
            ),
            ("m7_direct_relations", self.m7_direct_relations, 336),
            ("m7_composed_relations", self.m7_composed_relations, 6468),
            (
                "m7_quant_records_per_arm",
                self.m7_quant_records_per_arm,
                1344,
            ),
            (
                "m7_quant_code_cells_per_arm",
                self.m7_quant_code_cells_per_arm,
                1806336,
            ),
            (
                "m7_logical_qkv_identities",
                self.m7_logical_qkv_identities,
                1008,
            ),
            ("m7_prompt_length", self.m7_prompt_length, 28),
            (
                "m7_p_installed_sdpa_calls",
                self.m7_p_installed_sdpa_calls,
                12,
            ),
            (
                "m7_p_native_prefix_calls",
                self.m7_p_native_prefix_calls,
                336,
            ),
            (
                "m7_s_installed_sdpa_calls",
                self.m7_s_installed_sdpa_calls,
                336,
            ),
            (
                "m7_s_native_prefix_calls",
                self.m7_s_native_prefix_calls,
                336,
            ),
            (
                "m7_p_projection_calls",
                self.m7_p_projection_calls,
                48,
            ),
            (
                "m7_p_projection_row_equivalents",
                self.m7_p_projection_row_equivalents,
                1344,
            ),
            (
                "m7_s_projection_calls",
                self.m7_s_projection_calls,
                1344,
            ),
            (
                "m7_s_projection_row_equivalents",
                self.m7_s_projection_row_equivalents,
                1344,
            ),
            (
                "m7_outcome",
                self.m7_outcome,
                "OWNER_EQUIVALENT_QUANT_EXACT",
            ),
            (
                "m7_product_route_eligible",
                self.m7_product_route_eligible,
                False,
            ),
            (
                "m7_default_route_eligible",
                self.m7_default_route_eligible,
                False,
            ),
            (
                "contract_id",
                self.contract_id,
                EXPERIMENTAL_CANONICAL_PREFIX_CONTRACT_ID,
            ),
        )
        for field_name, actual_value, expected_value in frozen:
            if (
                type(actual_value) is not type(expected_value)
                or actual_value != expected_value
            ):
                raise ExperimentalCanonicalPrefixError(
                    f"schedule {field_name} drifted from its frozen value"
                )


def _build_schedule_evidence(
    prompt_length: int,
) -> ExperimentalCanonicalPrefixScheduleEvidence:
    triangular = prompt_length * (prompt_length + 1) // 2
    return ExperimentalCanonicalPrefixScheduleEvidence(
        prompt_length=prompt_length,
        qkv_batch_calls=GPT2_LAYER_COUNT,
        layer_tail_batch_calls=GPT2_LAYER_COUNT,
        native_sdpa_calls=GPT2_LAYER_COUNT * prompt_length,
        final_layer_norm_calls=1,
        logical_projection_batch_calls=4 * GPT2_LAYER_COUNT,
        logical_projection_row_equivalents=(
            4 * GPT2_LAYER_COUNT * prompt_length
        ),
        attention_score_cells_per_head=GPT2_LAYER_COUNT * triangular,
        attention_score_cells_all_heads=(
            GPT2_LAYER_COUNT * GPT2_HEAD_COUNT * triangular
        ),
    )


@dataclass(frozen=True)
class ExperimentalCanonicalPrefixState:
    """Immutable, bytes-rooted handoff from prefix schedule to generation."""

    prompt_token_ids: tuple[int, ...]
    model_state_sha256: str
    quantization_contract_id: str
    key_cache: tuple[np.ndarray, ...]
    value_cache: tuple[np.ndarray, ...]
    final_hidden: np.ndarray
    schedule_evidence: ExperimentalCanonicalPrefixScheduleEvidence
    contract_id: str = EXPERIMENTAL_CANONICAL_PREFIX_CONTRACT_ID

    def __post_init__(self) -> None:
        if type(self.schedule_evidence) is not (
            ExperimentalCanonicalPrefixScheduleEvidence
        ):
            raise ExperimentalCanonicalPrefixError(
                "schedule_evidence has the wrong contract type"
            )
        prompt_length = self.schedule_evidence.prompt_length
        prompt = _require_prompt_token_ids(
            self.prompt_token_ids,
            prompt_length=prompt_length,
        )
        model_sha = _require_exact_sha256(
            self.model_state_sha256,
            path="model_state_sha256",
        )
        q8_contract = _require_q8_contract(
            self.quantization_contract_id
        )
        key_cache = _snapshot_canonical_cache(
            self.key_cache,
            prompt_length=prompt_length,
            path="key_cache",
        )
        value_cache = _snapshot_canonical_cache(
            self.value_cache,
            prompt_length=prompt_length,
            path="value_cache",
        )
        final_hidden = _immutable_fp32_snapshot(
            self.final_hidden,
            shape=(1, GPT2_HIDDEN_SIZE),
            path="final_hidden",
        )
        if (
            type(self.contract_id) is not str
            or self.contract_id
            != EXPERIMENTAL_CANONICAL_PREFIX_CONTRACT_ID
        ):
            raise ExperimentalCanonicalPrefixError(
                "state contract_id drifted from the frozen value"
            )
        object.__setattr__(self, "prompt_token_ids", prompt)
        object.__setattr__(self, "model_state_sha256", model_sha)
        object.__setattr__(
            self,
            "quantization_contract_id",
            q8_contract,
        )
        object.__setattr__(self, "key_cache", key_cache)
        object.__setattr__(self, "value_cache", value_cache)
        object.__setattr__(self, "final_hidden", final_hidden)


class ExperimentalCanonicalPrefixExecutor(Protocol):
    """Injected public executor for the explicit Track-A schedule."""

    def experimental_canonical_prefix_batched_qkv(
        self,
        layer: int,
        hidden: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]: ...

    def experimental_canonical_prefix_native_sdpa(
        self,
        query: np.ndarray,
        key: np.ndarray,
        value: np.ndarray,
        *,
        attn_mask: None,
        dropout_p: float,
        is_causal: bool,
        scale: None,
    ) -> np.ndarray: ...

    def experimental_canonical_prefix_batched_layer_tail(
        self,
        layer: int,
        hidden: np.ndarray,
        merged_context: np.ndarray,
    ) -> np.ndarray: ...

    def experimental_canonical_prefix_final_layer_norm(
        self,
        hidden: np.ndarray,
    ) -> np.ndarray: ...


def run_experimental_canonical_prefix(
    *,
    executor: ExperimentalCanonicalPrefixExecutor,
    hidden: np.ndarray,
    prompt_token_ids: tuple[int, ...],
    model_state_sha256: str,
    quantization_contract_id: str,
) -> ExperimentalCanonicalPrefixState:
    """Run the explicit batch-nonattention plus native-Q1-prefix schedule."""
    if type(hidden) is not np.ndarray or hidden.ndim != 2:
        raise ExperimentalCanonicalPrefixError(
            "hidden must be an explicit rank-2 numpy.ndarray"
        )
    prompt_length = hidden.shape[0]
    prompt = _require_prompt_token_ids(
        prompt_token_ids,
        prompt_length=prompt_length,
    )
    model_sha = _require_exact_sha256(
        model_state_sha256,
        path="model_state_sha256",
    )
    q8_contract = _require_q8_contract(quantization_contract_id)
    current = _immutable_fp32_snapshot(
        hidden,
        shape=(prompt_length, GPT2_HIDDEN_SIZE),
        path="hidden",
    )

    key_cache: list[np.ndarray] = []
    value_cache: list[np.ndarray] = []
    qkv_shape = (
        1,
        GPT2_HEAD_COUNT,
        prompt_length,
        GPT2_HEAD_DIM,
    )
    one_shape = (1, GPT2_HEAD_COUNT, 1, GPT2_HEAD_DIM)
    for layer in range(GPT2_LAYER_COUNT):
        qkv = executor.experimental_canonical_prefix_batched_qkv(
            layer,
            current,
        )
        if type(qkv) is not tuple or len(qkv) != 3:
            raise ExperimentalCanonicalPrefixError(
                f"batched_qkv layer {layer} must return an exact Q/K/V tuple"
            )
        query = _immutable_fp32_snapshot(
            qkv[0],
            shape=qkv_shape,
            path=f"batched_qkv[{layer}].query",
        )
        key = _immutable_fp32_snapshot(
            qkv[1],
            shape=qkv_shape,
            path=f"batched_qkv[{layer}].key",
        )
        value = _immutable_fp32_snapshot(
            qkv[2],
            shape=qkv_shape,
            path=f"batched_qkv[{layer}].value",
        )
        key_cache.append(key)
        value_cache.append(value)

        context_rows: list[np.ndarray] = []
        for step in range(prompt_length):
            query_row = _immutable_fp32_snapshot(
                np.ascontiguousarray(query[:, :, step : step + 1, :]),
                shape=one_shape,
                path=f"native_sdpa[{layer},{step}].query",
            )
            prefix_shape = (
                1,
                GPT2_HEAD_COUNT,
                step + 1,
                GPT2_HEAD_DIM,
            )
            key_prefix = _immutable_fp32_snapshot(
                np.ascontiguousarray(key[:, :, : step + 1, :]),
                shape=prefix_shape,
                path=f"native_sdpa[{layer},{step}].key",
            )
            value_prefix = _immutable_fp32_snapshot(
                np.ascontiguousarray(value[:, :, : step + 1, :]),
                shape=prefix_shape,
                path=f"native_sdpa[{layer},{step}].value",
            )
            context_rows.append(
                _immutable_fp32_snapshot(
                    executor.experimental_canonical_prefix_native_sdpa(
                        query_row,
                        key_prefix,
                        value_prefix,
                        attn_mask=None,
                        dropout_p=0.0,
                        is_causal=False,
                        scale=None,
                    ),
                    shape=one_shape,
                    path=f"native_sdpa[{layer},{step}].output",
                )
            )
        context_heads = np.concatenate(context_rows, axis=2)
        merged_context = np.array(
            context_heads.transpose(0, 2, 1, 3),
            dtype=np.float32,
            order="C",
            copy=True,
        ).reshape(prompt_length, GPT2_HIDDEN_SIZE)
        current = _immutable_fp32_snapshot(
            executor.experimental_canonical_prefix_batched_layer_tail(
                layer,
                current,
                merged_context,
            ),
            shape=(prompt_length, GPT2_HIDDEN_SIZE),
            path=f"batched_layer_tail[{layer}]",
        )

    normalized = _immutable_fp32_snapshot(
        executor.experimental_canonical_prefix_final_layer_norm(current),
        shape=(prompt_length, GPT2_HIDDEN_SIZE),
        path="final_layer_norm",
    )
    final_hidden = _immutable_fp32_snapshot(
        np.ascontiguousarray(normalized[-1:, :]),
        shape=(1, GPT2_HIDDEN_SIZE),
        path="final_hidden",
    )
    return ExperimentalCanonicalPrefixState(
        prompt_token_ids=prompt,
        model_state_sha256=model_sha,
        quantization_contract_id=q8_contract,
        key_cache=tuple(key_cache),
        value_cache=tuple(value_cache),
        final_hidden=final_hidden,
        schedule_evidence=_build_schedule_evidence(prompt_length),
    )
