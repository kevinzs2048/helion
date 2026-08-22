"""Board-free sequential-M=1 GPT-2 host-boundary orchestration contracts.

This module binds accepted resident Q8 assets to immutable host embeddings and
defines host-only ingress, terminal, tied-lm-head, and artifact contracts.  It
does not claim that sequential prompt feeding is tensor-equivalent to true
prefill, that model numerics are correct, that a device ran, that generation is
high quality, or that this is true end-to-end generation.

Tokenization and detokenization remain entirely caller-owned.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np
import torch

from . import pack_format as pf
from . import quantized_api as api
from . import resident_gpt2_experimental_canonical_prefix as canonical_prefix
from . import resident_gpt2_model as model_adapter
from .device import i128_block_plan as i128_plan
from .resident_gpt2 import GPT2_HIDDEN_SIZE
from .resident_gpt2 import GPT2_LAYER_COUNT
from .resident_gpt2 import GPT2_LAYERNORM_ORDER
from .resident_gpt2 import GPT2_Q8_PROJECTION_ORDER
from .resident_gpt2 import GPT2LayerNorm
from .resident_gpt2 import GPT2Q8Projection
from .resident_gpt2 import GPT2_RESIDENT_DIAGNOSTIC_BATCH_BYTES
from .resident_gpt2 import GPT2_RESIDENT_DIAGNOSTIC_STEP_COUNT
from .resident_gpt2 import OwnedResidentDiagnosticBatch
from .resident_gpt2 import ResidentDiagnosticBatchBundle
from .resident_gpt2 import ResidentDiagnosticBatchSession
from .resident_gpt2 import ResidentGPT2I129SessionModel


GPT2_VOCAB_SIZE = 50257
GPT2_POSITION_COUNT = 1024
GENERATION_SCOPE = "M1.3 host-boundary orchestration"
GENERATION_CONTRACT_ID = (
    "board_free_sequential_m1_host_boundary_orchestration_only"
)
EXPERIMENTAL_CANONICAL_PREFIX_GENERATION_SCOPE = (
    "M8 explicit experimental canonical-prefix resume orchestration"
)
EXPERIMENTAL_CANONICAL_PREFIX_GENERATION_CONTRACT_ID = (
    "board_free_experimental_canonical_prefix_resume_only.v1"
)
TOKEN_ONLY_GENERATION_SCOPE = (
    "M1.4 resident scalar-ID greedy generation; text conversion caller-owned"
)
TOKEN_ONLY_GENERATION_CONTRACT_ID = (
    "resident_m530_transformer_m532_token_only_generation.v1"
)

_LOWER_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_PROJECTION_SPECS = (
    ("attn.c_attn", 768, 2304),
    ("attn.c_proj", 768, 768),
    ("mlp.c_fc", 768, 3072),
    ("mlp.c_proj", 3072, 768),
)
_PROJECTION_GEOMETRY = {
    f"transformer.h.{layer}.{suffix}": (k, n)
    for layer in range(12)
    for suffix, k, n in _PROJECTION_SPECS
}


class ResidentGPT2GenerationError(ValueError):
    """A board-free host-boundary orchestration contract violation."""


class _FullReferenceNumericCollector:
    """Authentically materialize A/B/C handles for every reference step."""

    __slots__ = ("_batches", "_payload", "_cursor", "_aborted")

    def __init__(self) -> None:
        self._batches: list[OwnedResidentDiagnosticBatch] = []
        self._payload = bytearray()
        self._cursor = 0
        self._aborted = False

    def capture_pre_ln(
        self, runner: Any, ingress_handle: Any, ln_params: Any
    ) -> None:
        return None

    def capture(
        self,
        runner: Any,
        handle: Any,
        layer: int,
        tap: str,
    ) -> None:
        if (
            self._aborted
            or type(layer) is not int
            or type(tap) is not str
            or (layer, tap)
            != (self._cursor // 3, ("A", "B", "C")[self._cursor % 3])
        ):
            self.abort()
            raise ResidentGPT2GenerationError(
                "reference numeric coordinate order is invalid"
            )
        value = runner.materialize_resident_fp32(handle, release=False)
        if (
            type(value) is not np.ndarray
            or value.dtype != np.float32
            or value.shape != (1, GPT2_HIDDEN_SIZE)
            or not value.flags.c_contiguous
            or not bool(
                np.logical_and.reduce(
                    np.isfinite(value).reshape(-1), initial=True
                )
            )
        ):
            self.abort()
            raise ResidentGPT2GenerationError(
                "reference numeric vector is invalid"
            )
        little_endian = value.astype(np.dtype("<f4"), copy=False)
        self._payload.extend(memoryview(little_endian).cast("B"))
        value[...] = np.float32(0.0)
        self._cursor += 1

    def finalize(self, terminal: np.ndarray) -> int:
        if (
            self._aborted
            or self._cursor != 36
            or len(self._payload) != GPT2_RESIDENT_DIAGNOSTIC_BATCH_BYTES
            or type(terminal) is not np.ndarray
        ):
            self.abort()
            raise ResidentGPT2GenerationError(
                "reference numeric step is incomplete"
            )
        resident_step = len(self._batches)
        self._batches.append(
            OwnedResidentDiagnosticBatch(resident_step, self._payload)
        )
        self._payload = bytearray()
        self._cursor = 0
        return resident_step

    def abort(self) -> None:
        self._payload[:] = bytes(len(self._payload))
        self._payload = bytearray()
        for batch in self._batches:
            batch.abort_wipe()
        self._batches.clear()
        self._aborted = True

    def finish(self) -> ResidentDiagnosticBatchBundle:
        if (
            self._aborted
            or self._cursor != 0
            or self._payload
            or len(self._batches) != GPT2_RESIDENT_DIAGNOSTIC_STEP_COUNT
        ):
            self.abort()
            raise ResidentGPT2GenerationError(
                "full reference numeric capture is incomplete"
            )
        batches = self._batches
        self._batches = []
        self._aborted = True
        return ResidentDiagnosticBatchBundle(batches)


def _require_sha256(value: Any, *, path: str) -> str:
    if type(value) is not str or _LOWER_SHA256.fullmatch(value) is None:
        raise ResidentGPT2GenerationError(
            f"{path} must be a lowercase 64-hex SHA256"
        )
    return value


def _require_token_tuple(
    value: Any,
    *,
    path: str,
    allow_empty: bool,
) -> tuple[int, ...]:
    if type(value) is not tuple:
        raise ResidentGPT2GenerationError(f"{path} must be an exact tuple")
    if not allow_empty and not value:
        raise ResidentGPT2GenerationError(f"{path} must not be empty")
    for index, token_id in enumerate(value):
        if type(token_id) is not int:
            raise ResidentGPT2GenerationError(
                f"{path}[{index}] must be an exact int"
            )
        if not 0 <= token_id < GPT2_VOCAB_SIZE:
            raise ResidentGPT2GenerationError(
                f"{path}[{index}] must be in [0, {GPT2_VOCAB_SIZE})"
            )
    return value


def _require_digest_tuple(value: Any, *, path: str) -> tuple[str, ...]:
    if type(value) is not tuple:
        raise ResidentGPT2GenerationError(f"{path} must be an exact tuple")
    for index, digest in enumerate(value):
        _require_sha256(digest, path=f"{path}[{index}]")
    return value


@dataclass(frozen=True)
class ResidentGPT2GenerationResult:
    """Immutable orchestration-only token and host-boundary digest artifact."""

    prompt_token_ids: tuple[int, ...]
    generated_token_ids: tuple[int, ...]
    all_token_ids: tuple[int, ...]
    max_new_tokens: int
    eos_token_id: int | None
    finish_reason: str
    resident_token_step_count: int
    terminal_materialization_count: int
    ingress_sha256s: tuple[str, ...]
    selection_logits_sha256s: tuple[str, ...]
    orchestration_scope: str = GENERATION_SCOPE
    orchestration_contract_id: str = GENERATION_CONTRACT_ID

    def __post_init__(self) -> None:
        prompt = _require_token_tuple(
            self.prompt_token_ids,
            path="result.prompt_token_ids",
            allow_empty=False,
        )
        generated = _require_token_tuple(
            self.generated_token_ids,
            path="result.generated_token_ids",
            allow_empty=True,
        )
        all_tokens = _require_token_tuple(
            self.all_token_ids,
            path="result.all_token_ids",
            allow_empty=False,
        )
        if all_tokens != prompt + generated:
            raise ResidentGPT2GenerationError(
                "result.all_token_ids must equal prompt + generated"
            )
        if type(self.max_new_tokens) is not int:
            raise ResidentGPT2GenerationError(
                "result.max_new_tokens must be an exact int"
            )
        if self.max_new_tokens < 0:
            raise ResidentGPT2GenerationError(
                "result.max_new_tokens must be nonnegative"
            )
        if len(prompt) + self.max_new_tokens > GPT2_POSITION_COUNT:
            raise ResidentGPT2GenerationError(
                "result prompt plus max_new_tokens exceeds 1024 positions"
            )
        if self.eos_token_id is not None:
            if type(self.eos_token_id) is not int:
                raise ResidentGPT2GenerationError(
                    "result.eos_token_id must be an exact int or None"
                )
            if not 0 <= self.eos_token_id < GPT2_VOCAB_SIZE:
                raise ResidentGPT2GenerationError(
                    f"result.eos_token_id must be in [0, {GPT2_VOCAB_SIZE})"
                )
        if len(generated) > self.max_new_tokens:
            raise ResidentGPT2GenerationError(
                "result generated length exceeds max_new_tokens"
            )
        if (
            type(self.finish_reason) is not str
            or self.finish_reason not in ("eos", "max_new_tokens")
        ):
            raise ResidentGPT2GenerationError(
                "result.finish_reason must be 'eos' or 'max_new_tokens'"
            )
        if self.finish_reason == "max_new_tokens":
            if len(generated) != self.max_new_tokens:
                raise ResidentGPT2GenerationError(
                    "max_new_tokens finish requires the full requested count"
                )
            if (
                self.eos_token_id is not None
                and self.eos_token_id in generated
            ):
                raise ResidentGPT2GenerationError(
                    "a selected configured EOS requires finish_reason='eos'"
                )
        else:
            if (
                self.eos_token_id is None
                or not generated
                or generated[-1] != self.eos_token_id
                or self.eos_token_id in generated[:-1]
            ):
                raise ResidentGPT2GenerationError(
                    "eos finish requires a configured EOS selected exactly last"
                )

        for field_name, count in (
            ("resident_token_step_count", self.resident_token_step_count),
            (
                "terminal_materialization_count",
                self.terminal_materialization_count,
            ),
        ):
            if type(count) is not int or count < 0:
                raise ResidentGPT2GenerationError(
                    f"result.{field_name} must be an exact nonnegative int"
                )
        ingress_hashes = _require_digest_tuple(
            self.ingress_sha256s,
            path="result.ingress_sha256s",
        )
        logits_hashes = _require_digest_tuple(
            self.selection_logits_sha256s,
            path="result.selection_logits_sha256s",
        )
        generated_count = len(generated)
        expected_steps = (
            0
            if generated_count == 0
            else len(prompt) + generated_count - 1
        )
        if (
            self.resident_token_step_count != expected_steps
            or self.terminal_materialization_count != expected_steps
            or len(ingress_hashes) != expected_steps
        ):
            raise ResidentGPT2GenerationError(
                "result step, terminal, and ingress counts must equal "
                "L+G-1 for G>0 and zero for G=0"
            )
        if len(logits_hashes) != generated_count:
            raise ResidentGPT2GenerationError(
                "result logits digest count must equal generated token count"
            )
        if (
            type(self.orchestration_scope) is not str
            or self.orchestration_scope != GENERATION_SCOPE
        ):
            raise ResidentGPT2GenerationError(
                f"result scope must be {GENERATION_SCOPE!r}"
            )
        if (
            type(self.orchestration_contract_id) is not str
            or self.orchestration_contract_id != GENERATION_CONTRACT_ID
        ):
            raise ResidentGPT2GenerationError(
                f"result contract ID must be {GENERATION_CONTRACT_ID!r}"
            )


@dataclass(frozen=True)
class ResidentGPT2TokenOnlyGenerationResult:
    """Immutable counters for the no-hidden/no-logits production token path.

    Input and output values are token IDs.  Tokenization and detokenization are
    deliberately caller-owned and are not performed or implied by this API.
    """

    prompt_token_ids: tuple[int, ...]
    generated_token_ids: tuple[int, ...]
    all_token_ids: tuple[int, ...]
    max_new_tokens: int
    eos_token_id: int | None
    finish_reason: str
    transformer_step_count: int
    token_only_selection_count: int
    token_d2h_byte_count: int
    host_hidden_ingress_count: int
    terminal_hidden_materialization_count: int
    full_logits_materialization_count: int
    text_input_conversion_owner: str = "caller"
    text_output_conversion_owner: str = "caller"
    orchestration_scope: str = TOKEN_ONLY_GENERATION_SCOPE
    orchestration_contract_id: str = TOKEN_ONLY_GENERATION_CONTRACT_ID

    def __post_init__(self) -> None:
        prompt = _require_token_tuple(
            self.prompt_token_ids,
            path="token_only_result.prompt_token_ids",
            allow_empty=False,
        )
        generated = _require_token_tuple(
            self.generated_token_ids,
            path="token_only_result.generated_token_ids",
            allow_empty=True,
        )
        all_tokens = _require_token_tuple(
            self.all_token_ids,
            path="token_only_result.all_token_ids",
            allow_empty=False,
        )
        if all_tokens != prompt + generated:
            raise ResidentGPT2GenerationError(
                "token-only result all_token_ids must equal prompt + generated"
            )
        if type(self.max_new_tokens) is not int or self.max_new_tokens < 0:
            raise ResidentGPT2GenerationError(
                "token-only result max_new_tokens must be an exact nonnegative int"
            )
        if len(prompt) + self.max_new_tokens > GPT2_POSITION_COUNT:
            raise ResidentGPT2GenerationError(
                "token-only result prompt plus generation exceeds 1024 positions"
            )
        if self.eos_token_id is not None and (
            type(self.eos_token_id) is not int
            or not 0 <= self.eos_token_id < GPT2_VOCAB_SIZE
        ):
            raise ResidentGPT2GenerationError(
                "token-only result eos_token_id is invalid"
            )
        if len(generated) > self.max_new_tokens:
            raise ResidentGPT2GenerationError(
                "token-only result exceeds max_new_tokens"
            )
        if self.finish_reason == "max_new_tokens":
            if len(generated) != self.max_new_tokens or (
                self.eos_token_id is not None
                and self.eos_token_id in generated
            ):
                raise ResidentGPT2GenerationError(
                    "token-only max_new_tokens finish is inconsistent"
                )
        elif self.finish_reason == "eos":
            if (
                self.eos_token_id is None
                or not generated
                or generated[-1] != self.eos_token_id
                or self.eos_token_id in generated[:-1]
            ):
                raise ResidentGPT2GenerationError(
                    "token-only EOS finish is inconsistent"
                )
        else:
            raise ResidentGPT2GenerationError(
                "token-only finish_reason must be 'eos' or 'max_new_tokens'"
            )
        generated_count = len(generated)
        expected_steps = (
            0
            if generated_count == 0
            else len(prompt) + generated_count - 1
        )
        expected_counts = {
            "transformer_step_count": expected_steps,
            "token_only_selection_count": generated_count,
            "token_d2h_byte_count": 4 * generated_count,
            "host_hidden_ingress_count": 0,
            "terminal_hidden_materialization_count": 0,
            "full_logits_materialization_count": 0,
        }
        for name, expected in expected_counts.items():
            value = getattr(self, name)
            if type(value) is not int or value != expected:
                raise ResidentGPT2GenerationError(
                    f"token-only result {name} must equal {expected}"
                )
        for name in (
            "text_input_conversion_owner",
            "text_output_conversion_owner",
        ):
            if type(getattr(self, name)) is not str or getattr(self, name) != "caller":
                raise ResidentGPT2GenerationError(
                    f"token-only result {name} must be 'caller'"
                )
        if self.orchestration_scope != TOKEN_ONLY_GENERATION_SCOPE:
            raise ResidentGPT2GenerationError(
                "token-only result orchestration scope mismatch"
            )
        if self.orchestration_contract_id != TOKEN_ONLY_GENERATION_CONTRACT_ID:
            raise ResidentGPT2GenerationError(
                "token-only result contract ID mismatch"
            )


@dataclass(frozen=True, slots=True)
class ResidentGPT2StreamToken:
    """One immutable token delivered immediately after its scalar D2H."""

    token_index: int
    token_id: int
    ingress_position: int

    def __post_init__(self) -> None:
        if type(self.token_index) is not int or self.token_index < 0:
            raise ResidentGPT2GenerationError(
                "stream token_index must be an exact nonnegative int"
            )
        if type(self.token_id) is not int or not (
            0 <= self.token_id < GPT2_VOCAB_SIZE
        ):
            raise ResidentGPT2GenerationError(
                f"stream token_id must be in [0, {GPT2_VOCAB_SIZE})"
            )
        if type(self.ingress_position) is not int or not (
            0 <= self.ingress_position < GPT2_POSITION_COUNT
        ):
            raise ResidentGPT2GenerationError(
                "stream ingress_position must be an exact valid position"
            )


@dataclass(frozen=True)
class ExperimentalCanonicalPrefixGenerationResult:
    """Honest result for explicit canonical-prefix continuation only.

    Frozen M7 data is basis-only.  The caller-injected prefix executor is not
    provenance-bound, M7 was not rerun, and current equivalence is not claimed.
    """

    prompt_token_ids: tuple[int, ...]
    generated_token_ids: tuple[int, ...]
    all_token_ids: tuple[int, ...]
    max_new_tokens: int
    eos_token_id: int | None
    finish_reason: str
    canonical_prefix_seeded: bool
    canonical_prefix_host_to_resident_row_count: int
    resident_decode_token_step_count: int
    resident_decode_terminal_materialization_count: int
    decode_ingress_sha256s: tuple[str, ...]
    selection_logits_sha256s: tuple[str, ...]
    imported_final_hidden_sha256: str
    high_performance: bool = False
    product_route_eligible: bool = False
    default_route_eligible: bool = False
    device_execution_claimed: bool = False
    m7_evidence_basis_only: bool = True
    m7_current_run_reproduced: bool = False
    executor_provenance_verified: bool = False
    canonical_prefix_equivalence_claimed: bool = False
    orchestration_scope: str = (
        EXPERIMENTAL_CANONICAL_PREFIX_GENERATION_SCOPE
    )
    orchestration_contract_id: str = (
        EXPERIMENTAL_CANONICAL_PREFIX_GENERATION_CONTRACT_ID
    )

    def __post_init__(self) -> None:
        prompt = _require_token_tuple(
            self.prompt_token_ids,
            path="result.prompt_token_ids",
            allow_empty=False,
        )
        generated = _require_token_tuple(
            self.generated_token_ids,
            path="result.generated_token_ids",
            allow_empty=True,
        )
        all_tokens = _require_token_tuple(
            self.all_token_ids,
            path="result.all_token_ids",
            allow_empty=False,
        )
        if all_tokens != prompt + generated:
            raise ResidentGPT2GenerationError(
                "result.all_token_ids must equal prompt + generated"
            )
        if type(self.max_new_tokens) is not int or self.max_new_tokens < 0:
            raise ResidentGPT2GenerationError(
                "result.max_new_tokens must be an exact nonnegative int"
            )
        if len(prompt) + self.max_new_tokens > GPT2_POSITION_COUNT:
            raise ResidentGPT2GenerationError(
                "result prompt plus max_new_tokens exceeds 1024 positions"
            )
        if self.eos_token_id is not None and (
            type(self.eos_token_id) is not int
            or not 0 <= self.eos_token_id < GPT2_VOCAB_SIZE
        ):
            raise ResidentGPT2GenerationError(
                "result.eos_token_id must be an in-range exact int or None"
            )
        if len(generated) > self.max_new_tokens:
            raise ResidentGPT2GenerationError(
                "result generated length exceeds max_new_tokens"
            )
        if (
            type(self.finish_reason) is not str
            or self.finish_reason not in ("eos", "max_new_tokens")
        ):
            raise ResidentGPT2GenerationError(
                "result.finish_reason must be 'eos' or 'max_new_tokens'"
            )
        if self.finish_reason == "eos":
            if (
                self.eos_token_id is None
                or not generated
                or generated[-1] != self.eos_token_id
                or self.eos_token_id in generated[:-1]
            ):
                raise ResidentGPT2GenerationError(
                    "eos finish requires configured EOS selected exactly last"
                )
        elif (
            len(generated) != self.max_new_tokens
            or (
                self.eos_token_id is not None
                and self.eos_token_id in generated
            )
        ):
            raise ResidentGPT2GenerationError(
                "max_new_tokens finish requires the full non-EOS count"
            )

        expected_decode_steps = max(0, len(generated) - 1)
        expected_seeded = expected_decode_steps > 0
        if type(self.canonical_prefix_seeded) is not bool:
            raise ResidentGPT2GenerationError(
                "result.canonical_prefix_seeded must be an exact bool"
            )
        if self.canonical_prefix_seeded != expected_seeded:
            raise ResidentGPT2GenerationError(
                "result canonical-prefix seed flag disagrees with decode count"
            )
        expected_seed_rows = (
            2 * GPT2_LAYER_COUNT * len(prompt)
            if expected_seeded
            else 0
        )
        if (
            type(self.canonical_prefix_host_to_resident_row_count) is not int
            or self.canonical_prefix_host_to_resident_row_count
            != expected_seed_rows
        ):
            raise ResidentGPT2GenerationError(
                "result canonical-prefix row count must be 24*M when seeded"
            )
        for field_name, count in (
            (
                "resident_decode_token_step_count",
                self.resident_decode_token_step_count,
            ),
            (
                "resident_decode_terminal_materialization_count",
                self.resident_decode_terminal_materialization_count,
            ),
        ):
            if type(count) is not int or count != expected_decode_steps:
                raise ResidentGPT2GenerationError(
                    f"result.{field_name} must equal generated count minus one"
                )
        ingress_hashes = _require_digest_tuple(
            self.decode_ingress_sha256s,
            path="result.decode_ingress_sha256s",
        )
        logits_hashes = _require_digest_tuple(
            self.selection_logits_sha256s,
            path="result.selection_logits_sha256s",
        )
        if len(ingress_hashes) != expected_decode_steps:
            raise ResidentGPT2GenerationError(
                "result decode ingress digest count must equal decode steps"
            )
        if len(logits_hashes) != len(generated):
            raise ResidentGPT2GenerationError(
                "result logits digest count must equal generated count"
            )
        _require_sha256(
            self.imported_final_hidden_sha256,
            path="result.imported_final_hidden_sha256",
        )
        for field_name, value in (
            ("high_performance", self.high_performance),
            ("product_route_eligible", self.product_route_eligible),
            ("default_route_eligible", self.default_route_eligible),
            ("device_execution_claimed", self.device_execution_claimed),
            (
                "m7_current_run_reproduced",
                self.m7_current_run_reproduced,
            ),
            (
                "executor_provenance_verified",
                self.executor_provenance_verified,
            ),
            (
                "canonical_prefix_equivalence_claimed",
                self.canonical_prefix_equivalence_claimed,
            ),
        ):
            if type(value) is not bool or value:
                raise ResidentGPT2GenerationError(
                    f"result.{field_name} must be exact False"
                )
        if (
            type(self.m7_evidence_basis_only) is not bool
            or not self.m7_evidence_basis_only
        ):
            raise ResidentGPT2GenerationError(
                "result.m7_evidence_basis_only must be exact True"
            )
        if (
            type(self.orchestration_scope) is not str
            or self.orchestration_scope
            != EXPERIMENTAL_CANONICAL_PREFIX_GENERATION_SCOPE
        ):
            raise ResidentGPT2GenerationError(
                "result experimental canonical-prefix scope drifted"
            )
        if (
            type(self.orchestration_contract_id) is not str
            or self.orchestration_contract_id
            != EXPERIMENTAL_CANONICAL_PREFIX_GENERATION_CONTRACT_ID
        ):
            raise ResidentGPT2GenerationError(
                "result experimental canonical-prefix contract ID drifted"
            )


def _bytes_root(value: np.ndarray) -> Any:
    root: Any = value
    while isinstance(root, np.ndarray):
        root = root.base
    return root


def _require_fp32_c_matrix(
    value: Any,
    *,
    shape: tuple[int, int] | None,
    path: str,
    require_immutable_bytes: bool,
) -> np.ndarray:
    if type(value) is not np.ndarray:
        raise ResidentGPT2GenerationError(
            f"{path} must be an exact numpy.ndarray"
        )
    if value.dtype != np.float32:
        raise ResidentGPT2GenerationError(
            f"{path} must have dtype float32, got {value.dtype}"
        )
    if value.ndim != 2:
        raise ResidentGPT2GenerationError(
            f"{path} must be a 2D matrix, got shape {value.shape}"
        )
    if shape is not None and value.shape != shape:
        raise ResidentGPT2GenerationError(
            f"{path} must have shape {shape}, got {value.shape}"
        )
    if not value.flags.c_contiguous:
        raise ResidentGPT2GenerationError(f"{path} must be C-contiguous")
    # Avoid all: lazy numpy._core._methods violates the controlled static graph.
    if not bool(
        np.logical_and.reduce(np.isfinite(value).reshape(-1), initial=True)
    ):
        raise ResidentGPT2GenerationError(
            f"{path} must contain only finite values"
        )
    if require_immutable_bytes:
        if value.flags.writeable or type(_bytes_root(value)) is not bytes:
            raise ResidentGPT2GenerationError(
                f"{path} must be readonly and bytes-rooted"
            )
    return value


def _require_fp32_c_vector(
    value: Any,
    *,
    length: int,
    path: str,
    require_immutable_bytes: bool,
) -> np.ndarray:
    if type(value) is not np.ndarray:
        raise ResidentGPT2GenerationError(
            f"{path} must be an exact numpy.ndarray"
        )
    if value.dtype != np.float32 or value.shape != (length,):
        raise ResidentGPT2GenerationError(
            f"{path} must be float32 with shape ({length},)"
        )
    # Avoid all: lazy numpy._core._methods violates the controlled static graph.
    if not value.flags.c_contiguous or not bool(
        np.logical_and.reduce(np.isfinite(value).reshape(-1), initial=True)
    ):
        raise ResidentGPT2GenerationError(
            f"{path} must be finite and C-contiguous"
        )
    if require_immutable_bytes:
        if value.flags.writeable or type(_bytes_root(value)) is not bytes:
            raise ResidentGPT2GenerationError(
                f"{path} must be readonly and bytes-rooted"
            )
    return value


def _validate_assets_for_binding(
    assets: Any,
) -> model_adapter.ResidentGPT2Q8Assets:
    if type(assets) is not model_adapter.ResidentGPT2Q8Assets:
        raise ResidentGPT2GenerationError(
            "assets must be an exact ResidentGPT2Q8Assets"
        )
    provenance = assets.provenance
    if type(provenance) is not model_adapter.ResidentGPT2Q8Provenance:
        raise ResidentGPT2GenerationError(
            "assets provenance must be exact ResidentGPT2Q8Provenance"
        )
    if (
        provenance.model_id != model_adapter.MODEL_ID
        or provenance.quantization_contract_id
        != model_adapter.Q8_QUANTIZATION_CONTRACT_ID
        or provenance.manifest_scope != model_adapter.MANIFEST_SCOPE
    ):
        raise ResidentGPT2GenerationError(
            "assets provenance does not match the frozen static Q8 contract"
        )
    _require_sha256(
        provenance.model_state_sha256,
        path="assets.provenance.model_state_sha256",
    )
    _require_sha256(
        provenance.manifest_sha256,
        path="assets.provenance.manifest_sha256",
    )
    if (
        type(provenance.torch_version) is not str
        or not provenance.torch_version
        or type(provenance.torchao_version) is not str
        or not provenance.torchao_version
    ):
        raise ResidentGPT2GenerationError(
            "assets provenance needs exact non-empty version strings"
        )
    if (
        type(assets.projections) is not MappingProxyType
        or tuple(assets.projections) != GPT2_Q8_PROJECTION_ORDER
    ):
        raise ResidentGPT2GenerationError(
            "assets projections must be the canonical immutable 48"
        )
    if (
        type(assets.layer_norms) is not MappingProxyType
        or tuple(assets.layer_norms) != GPT2_LAYERNORM_ORDER
    ):
        raise ResidentGPT2GenerationError(
            "assets LayerNorms must be the canonical immutable 25"
        )
    if (
        type(provenance.projection_blob_sha256s) is not tuple
        or type(provenance.projection_cache_ids) is not tuple
        or len(provenance.projection_blob_sha256s) != 48
        or len(provenance.projection_cache_ids) != 48
    ):
        raise ResidentGPT2GenerationError(
            "assets provenance must carry canonical 48 blob/cache tuples"
        )
    for index, digest in enumerate(provenance.projection_blob_sha256s):
        _require_sha256(
            digest,
            path=f"assets.provenance.projection_blob_sha256s[{index}]",
        )
    if (
        len(set(provenance.projection_blob_sha256s)) != 48
        or any(
            type(cache_id) is not str or not cache_id
            for cache_id in provenance.projection_cache_ids
        )
        or len(set(provenance.projection_cache_ids)) != 48
    ):
        raise ResidentGPT2GenerationError(
            "assets provenance blob hashes and cache IDs must be distinct"
        )
    for name, expected_blob_sha, expected_cache_id in zip(
        GPT2_Q8_PROJECTION_ORDER,
        provenance.projection_blob_sha256s,
        provenance.projection_cache_ids,
        strict=True,
    ):
        projection = assets.projections[name]
        if type(projection) is not GPT2Q8Projection:
            raise ResidentGPT2GenerationError(
                f"assets projection {name} has wrong type"
            )
        handle = projection.packed_weight
        expected_k, expected_n = _PROJECTION_GEOMETRY[name]
        if (
            type(handle) is not api.PackedWeightHandle
            or handle.layout_id != api.LAYOUT_Q8
            or handle.format_version != pf.PACK_FORMAT_VERSION
            or any(
                type(value) is not int
                for value in (handle.k, handle.n, handle.d)
            )
            or (handle.k, handle.n, handle.d)
            != (expected_k, expected_n, expected_k // pf.K_BLOCK)
            or type(handle.blob) is not bytes
            or handle.blob_sha256 != expected_blob_sha
            or handle.cache_id != expected_cache_id
        ):
            raise ResidentGPT2GenerationError(
                f"assets projection {name} disagrees with provenance"
            )
        try:
            handle.validate()
        except api.QuantizedApiError as error:
            raise ResidentGPT2GenerationError(
                f"assets projection {name} handle validation failed"
            ) from error
        _require_fp32_c_vector(
            projection.bias,
            length=handle.n,
            path=f"assets.projections.{name}.bias",
            require_immutable_bytes=True,
        )
    for name in GPT2_LAYERNORM_ORDER:
        layer_norm = assets.layer_norms[name]
        if type(layer_norm) is not GPT2LayerNorm:
            raise ResidentGPT2GenerationError(
                f"assets LayerNorm {name} has wrong type"
            )
        _require_fp32_c_vector(
            layer_norm.gamma,
            length=GPT2_HIDDEN_SIZE,
            path=f"assets.layer_norms.{name}.gamma",
            require_immutable_bytes=True,
        )
        _require_fp32_c_vector(
            layer_norm.beta,
            length=GPT2_HIDDEN_SIZE,
            path=f"assets.layer_norms.{name}.beta",
            require_immutable_bytes=True,
        )
    return assets


@dataclass(frozen=True)
class _TensorGuard:
    tensor_identity: int
    version: int
    storage_identity: int
    storage_base: int
    relative_start: int
    relative_end: int
    shape: tuple[int, ...]
    stride: tuple[int, ...]


def _capture_tensor_guard(tensor: torch.Tensor) -> _TensorGuard:
    storage = tensor.untyped_storage()
    relative_start = tensor.storage_offset() * tensor.element_size()
    relative_end = relative_start + tensor.numel() * tensor.element_size()
    return _TensorGuard(
        tensor_identity=id(tensor),
        version=tensor._version,
        storage_identity=int(storage._cdata),
        storage_base=storage.data_ptr(),
        relative_start=relative_start,
        relative_end=relative_end,
        shape=tuple(tensor.shape),
        stride=tuple(tensor.stride()),
    )


def _native_tensor_sha256(tensor: torch.Tensor) -> str:
    return hashlib.sha256(
        memoryview(tensor.detach().numpy()).cast("B")
    ).hexdigest()


def _snapshot_state_matrix(
    name: str,
    tensor: torch.Tensor,
    *,
    expected_sha256: str,
    initial_guard: _TensorGuard,
    shape: tuple[int, int],
) -> np.ndarray:
    if _capture_tensor_guard(tensor) != initial_guard:
        raise ResidentGPT2GenerationError(
            f"{name} changed before host snapshot"
        )
    before_sha256 = _native_tensor_sha256(tensor)
    if before_sha256 != expected_sha256:
        raise ResidentGPT2GenerationError(
            f"{name} SHA256 changed before host snapshot"
        )
    immutable_bytes = tensor.detach().numpy().tobytes(order="C")
    snapshot = np.frombuffer(
        immutable_bytes,
        dtype=np.float32,
    ).reshape(shape)
    if hashlib.sha256(memoryview(snapshot).cast("B")).hexdigest() != (
        expected_sha256
    ):
        raise ResidentGPT2GenerationError(
            f"{name} immutable host snapshot SHA256 mismatch"
        )
    if (
        _native_tensor_sha256(tensor) != expected_sha256
        or _capture_tensor_guard(tensor) != initial_guard
    ):
        raise ResidentGPT2GenerationError(
            f"{name} changed during host snapshot"
        )
    return snapshot


@dataclass(frozen=True, init=False)
class ResidentGPT2Q8GenerationModel:
    """Immutable M1.3 host-boundary binding; not a correctness claim."""

    assets: model_adapter.ResidentGPT2Q8Assets
    token_embedding: np.ndarray
    position_embedding: np.ndarray

    def __init__(self) -> None:
        raise ResidentGPT2GenerationError(
            "use build_resident_gpt2_q8_generation_model"
        )

    @classmethod
    def _from_validated_snapshots(
        cls,
        assets: model_adapter.ResidentGPT2Q8Assets,
        token_embedding: np.ndarray,
        position_embedding: np.ndarray,
    ) -> ResidentGPT2Q8GenerationModel:
        _validate_assets_for_binding(assets)
        _require_fp32_c_matrix(
            token_embedding,
            shape=(GPT2_VOCAB_SIZE, GPT2_HIDDEN_SIZE),
            path="generation_model.token_embedding",
            require_immutable_bytes=True,
        )
        _require_fp32_c_matrix(
            position_embedding,
            shape=(GPT2_POSITION_COUNT, GPT2_HIDDEN_SIZE),
            path="generation_model.position_embedding",
            require_immutable_bytes=True,
        )
        instance = object.__new__(cls)
        object.__setattr__(instance, "assets", assets)
        object.__setattr__(
            instance,
            "token_embedding",
            token_embedding,
        )
        object.__setattr__(
            instance,
            "position_embedding",
            position_embedding,
        )
        return instance

    @property
    def lm_head_weight(self) -> np.ndarray:
        """The tied host lm-head is the exact token-embedding object."""
        return self.token_embedding

    def create_i129_session_model(
        self, runner: Any
    ) -> ResidentGPT2I129SessionModel:
        """Explicitly cold-stage immutable I128 assets for request reuse."""

        return self.assets.create_i129_session_model(
            runner,
            token_embedding=self.token_embedding,
            position_embedding=self.position_embedding,
        )

    def generate(
        self,
        runner: Any,
        input_ids: Sequence[int],
        *,
        max_new_tokens: int,
        eos_token_id: int | None = None,
    ) -> ResidentGPT2GenerationResult:
        """Greedily orchestrate the frozen board-free sequential-M=1 path."""
        if not isinstance(input_ids, Sequence) or isinstance(
            input_ids,
            (str, bytes, bytearray, memoryview),
        ):
            raise ResidentGPT2GenerationError(
                "input_ids must be a non-text Sequence of token IDs"
            )
        prompt_token_ids = tuple(token_id for token_id in input_ids)
        _require_token_tuple(
            prompt_token_ids,
            path="input_ids",
            allow_empty=False,
        )
        if type(max_new_tokens) is not int or max_new_tokens < 0:
            raise ResidentGPT2GenerationError(
                "max_new_tokens must be an exact nonnegative int"
            )
        if eos_token_id is not None:
            if type(eos_token_id) is not int:
                raise ResidentGPT2GenerationError(
                    "eos_token_id must be an exact int or None"
                )
            if not 0 <= eos_token_id < GPT2_VOCAB_SIZE:
                raise ResidentGPT2GenerationError(
                    f"eos_token_id must be in [0, {GPT2_VOCAB_SIZE})"
                )
        if len(prompt_token_ids) + max_new_tokens > GPT2_POSITION_COUNT:
            raise ResidentGPT2GenerationError(
                "input_ids plus max_new_tokens exceeds 1024 positions"
            )

        if max_new_tokens == 0:
            return ResidentGPT2GenerationResult(
                prompt_token_ids=prompt_token_ids,
                generated_token_ids=(),
                all_token_ids=prompt_token_ids,
                max_new_tokens=0,
                eos_token_id=eos_token_id,
                finish_reason="max_new_tokens",
                resident_token_step_count=0,
                terminal_materialization_count=0,
                ingress_sha256s=(),
                selection_logits_sha256s=(),
            )

        request = self.assets.create_request(
            runner,
            kv_capacity=(
                len(prompt_token_ids) + max_new_tokens - 1
            ),
        )
        try:
            ingress_sha256s: list[str] = []
            selection_logits_sha256s: list[str] = []
            generated_token_ids: list[int] = []
            terminal_hidden: np.ndarray | None = None

            for position, token_id in enumerate(prompt_token_ids):
                hidden_ingress = _build_host_ingress(
                    self.token_embedding,
                    self.position_embedding,
                    token_id=token_id,
                    position=position,
                )
                ingress_sha256s.append(
                    _sha256_fp32_c_little_endian(
                        hidden_ingress,
                        path="hidden_ingress",
                    )
                )
                terminal_hidden = _validate_terminal_hidden(
                    request.token_step(hidden_ingress),
                    hidden_size=self.token_embedding.shape[1],
                )

            while True:
                selected_token_id, logits_sha256 = _select_greedy_token(
                    terminal_hidden,
                    self.lm_head_weight,
                )
                generated_token_ids.append(selected_token_id)
                selection_logits_sha256s.append(logits_sha256)
                if (
                    eos_token_id is not None
                    and selected_token_id == eos_token_id
                ):
                    finish_reason = "eos"
                    break
                if len(generated_token_ids) == max_new_tokens:
                    finish_reason = "max_new_tokens"
                    break

                position = (
                    len(prompt_token_ids)
                    + len(generated_token_ids)
                    - 1
                )
                hidden_ingress = _build_host_ingress(
                    self.token_embedding,
                    self.position_embedding,
                    token_id=selected_token_id,
                    position=position,
                )
                ingress_sha256s.append(
                    _sha256_fp32_c_little_endian(
                        hidden_ingress,
                        path="hidden_ingress",
                    )
                )
                terminal_hidden = _validate_terminal_hidden(
                    request.token_step(hidden_ingress),
                    hidden_size=self.token_embedding.shape[1],
                )

            generated = tuple(generated_token_ids)
            result = ResidentGPT2GenerationResult(
                prompt_token_ids=prompt_token_ids,
                generated_token_ids=generated,
                all_token_ids=prompt_token_ids + generated,
                max_new_tokens=max_new_tokens,
                eos_token_id=eos_token_id,
                finish_reason=finish_reason,
                resident_token_step_count=len(ingress_sha256s),
                terminal_materialization_count=len(ingress_sha256s),
                ingress_sha256s=tuple(ingress_sha256s),
                selection_logits_sha256s=tuple(
                    selection_logits_sha256s
                ),
            )
        except BaseException as body_error:
            try:
                request.close()
            except BaseException as close_error:
                raise body_error from close_error
            raise
        request.close()
        return result

    def generate_resident_from_ids(
        self,
        runner: Any,
        input_ids: Sequence[int],
        *,
        max_new_tokens: int,
        eos_token_id: int | None = None,
        use_i128_fused_blocks: bool = False,
        i129_session_model: ResidentGPT2I129SessionModel | None = None,
    ) -> ResidentGPT2TokenOnlyGenerationResult:
        """Greedily generate token IDs using only modes 530 and 532 at edges.

        The caller owns tokenization and detokenization.  Prompt prefixes only
        advance resident KV state; the last prompt token produces the first
        selected token, and each selected nonterminal token becomes the next
        scalar-ID ingress.  Only one four-byte int32 is copied to the host per
        generated token.
        """

        if type(use_i128_fused_blocks) is not bool:
            raise ResidentGPT2GenerationError(
                "use_i128_fused_blocks must be an exact bool"
            )
        if i129_session_model is not None and (
            type(i129_session_model) is not ResidentGPT2I129SessionModel
            or not use_i128_fused_blocks
        ):
            raise ResidentGPT2GenerationError(
                "i129_session_model requires exact owner and fused opt-in"
            )
        if i129_session_model is not None and not (
            i129_session_model._matches_source_assets(
                self.assets.projections,
                self.assets.layer_norms,
                self.token_embedding,
                self.position_embedding,
            )
        ):
            raise ResidentGPT2GenerationError(
                "i129_session_model belongs to a different generation model"
            )
        if not isinstance(input_ids, Sequence) or isinstance(
            input_ids,
            (str, bytes, bytearray, memoryview),
        ):
            raise ResidentGPT2GenerationError(
                "input_ids must be a non-text Sequence of token IDs"
            )
        prompt_token_ids = tuple(input_ids)
        _require_token_tuple(
            prompt_token_ids,
            path="input_ids",
            allow_empty=False,
        )
        if type(max_new_tokens) is not int or max_new_tokens < 0:
            raise ResidentGPT2GenerationError(
                "max_new_tokens must be an exact nonnegative int"
            )
        if eos_token_id is not None and (
            type(eos_token_id) is not int
            or not 0 <= eos_token_id < GPT2_VOCAB_SIZE
        ):
            raise ResidentGPT2GenerationError(
                f"eos_token_id must be in [0, {GPT2_VOCAB_SIZE}) or None"
            )
        if len(prompt_token_ids) + max_new_tokens > GPT2_POSITION_COUNT:
            raise ResidentGPT2GenerationError(
                "input_ids plus max_new_tokens exceeds 1024 positions"
            )
        required_steps = len(prompt_token_ids) + max_new_tokens - 1
        if (
            use_i128_fused_blocks
            and required_steps > i128_plan.I128_KV_CAPACITY
        ):
            raise ResidentGPT2GenerationError(
                "I128 fused blocks support at most "
                f"{i128_plan.I128_KV_CAPACITY} transformer steps, got "
                f"{required_steps}"
            )

        if max_new_tokens == 0:
            return ResidentGPT2TokenOnlyGenerationResult(
                prompt_token_ids=prompt_token_ids,
                generated_token_ids=(),
                all_token_ids=prompt_token_ids,
                max_new_tokens=0,
                eos_token_id=eos_token_id,
                finish_reason="max_new_tokens",
                transformer_step_count=0,
                token_only_selection_count=0,
                token_d2h_byte_count=0,
                host_hidden_ingress_count=0,
                terminal_hidden_materialization_count=0,
                full_logits_materialization_count=0,
            )

        i128_option = (
            {"use_i128_fused_blocks": True}
            if use_i128_fused_blocks
            else {}
        )
        if i129_session_model is None:
            request = self.assets.create_request_with_resident_embeddings(
                runner,
                token_embedding=self.token_embedding,
                position_embedding=self.position_embedding,
                kv_capacity=(
                    i128_plan.I128_KV_CAPACITY
                    if use_i128_fused_blocks
                    else required_steps
                ),
                **i128_option,
            )
        else:
            request = self.assets.create_request_from_i129_session(
                runner,
                i129_session_model,
                kv_capacity=i128_plan.I128_KV_CAPACITY,
            )
        try:
            for position, token_id in enumerate(prompt_token_ids[:-1]):
                request.token_step_from_ids_discard_terminal(
                    token_id,
                    position,
                )

            generated_token_ids: list[int] = []
            ingress_token = prompt_token_ids[-1]
            position = len(prompt_token_ids) - 1
            while True:
                selected_token = request.token_step_from_ids_select_token(
                    ingress_token,
                    position,
                )
                if type(selected_token) is not int or not (
                    0 <= selected_token < GPT2_VOCAB_SIZE
                ):
                    raise ResidentGPT2GenerationError(
                        "resident token-only step returned an invalid token"
                    )
                generated_token_ids.append(selected_token)
                if eos_token_id is not None and selected_token == eos_token_id:
                    finish_reason = "eos"
                    break
                if len(generated_token_ids) == max_new_tokens:
                    finish_reason = "max_new_tokens"
                    break
                ingress_token = selected_token
                position += 1

            generated = tuple(generated_token_ids)
            result = ResidentGPT2TokenOnlyGenerationResult(
                prompt_token_ids=prompt_token_ids,
                generated_token_ids=generated,
                all_token_ids=prompt_token_ids + generated,
                max_new_tokens=max_new_tokens,
                eos_token_id=eos_token_id,
                finish_reason=finish_reason,
                transformer_step_count=(
                    len(prompt_token_ids) + len(generated) - 1
                ),
                token_only_selection_count=len(generated),
                token_d2h_byte_count=4 * len(generated),
                host_hidden_ingress_count=0,
                terminal_hidden_materialization_count=0,
                full_logits_materialization_count=0,
            )
        except BaseException as body_error:
            try:
                request.close()
            except BaseException as close_error:
                raise body_error from close_error
            raise
        request.close()
        return result

    def generate_resident_from_ids_streaming(
        self,
        runner: Any,
        input_ids: Sequence[int],
        *,
        max_new_tokens: int,
        token_sink: Callable[[ResidentGPT2StreamToken], None],
        eos_token_id: int | None = None,
        use_i128_fused_blocks: bool = True,
        i129_session_model: ResidentGPT2I129SessionModel,
    ) -> ResidentGPT2TokenOnlyGenerationResult:
        """Deliver each resident scalar token before EOS/next-token handling.

        This explicit I129 API leaves the existing batch API unchanged.  The
        sink runs synchronously immediately after the four-byte token D2H and
        must return exactly ``None``.  Sink failure closes request state before
        propagating to the caller.
        """

        if not callable(token_sink):
            raise ResidentGPT2GenerationError("token_sink must be callable")
        if type(use_i128_fused_blocks) is not bool or not use_i128_fused_blocks:
            raise ResidentGPT2GenerationError(
                "streaming requires use_i128_fused_blocks=True"
            )
        if type(i129_session_model) is not ResidentGPT2I129SessionModel:
            raise ResidentGPT2GenerationError(
                "streaming requires an exact I129 session model"
            )
        if not i129_session_model._matches_source_assets(
            self.assets.projections,
            self.assets.layer_norms,
            self.token_embedding,
            self.position_embedding,
        ):
            raise ResidentGPT2GenerationError(
                "i129_session_model belongs to a different generation model"
            )
        if (
            i129_session_model._runner is not runner
            or i129_session_model.closed
            or i129_session_model.poisoned
            or i129_session_model.active_request
        ):
            raise ResidentGPT2GenerationError(
                "i129_session_model is not available for this runner"
            )
        if not isinstance(input_ids, Sequence) or isinstance(
            input_ids,
            (str, bytes, bytearray, memoryview),
        ):
            raise ResidentGPT2GenerationError(
                "input_ids must be a non-text Sequence of token IDs"
            )
        prompt_token_ids = tuple(input_ids)
        _require_token_tuple(
            prompt_token_ids,
            path="input_ids",
            allow_empty=False,
        )
        if type(max_new_tokens) is not int or max_new_tokens < 0:
            raise ResidentGPT2GenerationError(
                "max_new_tokens must be an exact nonnegative int"
            )
        if eos_token_id is not None and (
            type(eos_token_id) is not int
            or not 0 <= eos_token_id < GPT2_VOCAB_SIZE
        ):
            raise ResidentGPT2GenerationError(
                f"eos_token_id must be in [0, {GPT2_VOCAB_SIZE}) or None"
            )
        if len(prompt_token_ids) + max_new_tokens > GPT2_POSITION_COUNT:
            raise ResidentGPT2GenerationError(
                "input_ids plus max_new_tokens exceeds 1024 positions"
            )
        required_steps = len(prompt_token_ids) + max_new_tokens - 1
        if required_steps > i128_plan.I128_KV_CAPACITY:
            raise ResidentGPT2GenerationError(
                "I128 fused blocks support at most "
                f"{i128_plan.I128_KV_CAPACITY} transformer steps, got "
                f"{required_steps}"
            )
        if max_new_tokens == 0:
            return ResidentGPT2TokenOnlyGenerationResult(
                prompt_token_ids=prompt_token_ids,
                generated_token_ids=(),
                all_token_ids=prompt_token_ids,
                max_new_tokens=0,
                eos_token_id=eos_token_id,
                finish_reason="max_new_tokens",
                transformer_step_count=0,
                token_only_selection_count=0,
                token_d2h_byte_count=0,
                host_hidden_ingress_count=0,
                terminal_hidden_materialization_count=0,
                full_logits_materialization_count=0,
            )

        request = self.assets.create_request_from_i129_session(
            runner,
            i129_session_model,
            kv_capacity=i128_plan.I128_KV_CAPACITY,
        )
        try:
            for position, token_id in enumerate(prompt_token_ids[:-1]):
                request.token_step_from_ids_discard_terminal(
                    token_id,
                    position,
                )

            generated_token_ids: list[int] = []
            ingress_token = prompt_token_ids[-1]
            position = len(prompt_token_ids) - 1
            while True:
                selected_token = request.token_step_from_ids_select_token(
                    ingress_token,
                    position,
                )
                if type(selected_token) is not int or not (
                    0 <= selected_token < GPT2_VOCAB_SIZE
                ):
                    raise ResidentGPT2GenerationError(
                        "resident token-only step returned an invalid token"
                    )
                event = ResidentGPT2StreamToken(
                    token_index=len(generated_token_ids),
                    token_id=selected_token,
                    ingress_position=position,
                )
                if token_sink(event) is not None:
                    raise ResidentGPT2GenerationError(
                        "token_sink must return exactly None"
                    )
                generated_token_ids.append(selected_token)
                if eos_token_id is not None and selected_token == eos_token_id:
                    finish_reason = "eos"
                    break
                if len(generated_token_ids) == max_new_tokens:
                    finish_reason = "max_new_tokens"
                    break
                ingress_token = selected_token
                position += 1

            generated = tuple(generated_token_ids)
            result = ResidentGPT2TokenOnlyGenerationResult(
                prompt_token_ids=prompt_token_ids,
                generated_token_ids=generated,
                all_token_ids=prompt_token_ids + generated,
                max_new_tokens=max_new_tokens,
                eos_token_id=eos_token_id,
                finish_reason=finish_reason,
                transformer_step_count=(
                    len(prompt_token_ids) + len(generated) - 1
                ),
                token_only_selection_count=len(generated),
                token_d2h_byte_count=4 * len(generated),
                host_hidden_ingress_count=0,
                terminal_hidden_materialization_count=0,
                full_logits_materialization_count=0,
            )
        except BaseException as body_error:
            try:
                request.close()
            except BaseException as close_error:
                raise body_error from close_error
            raise
        request.close()
        return result

    def generate_from_experimental_canonical_prefix_with_diagnostic(
        self,
        runner: Any,
        state: canonical_prefix.ExperimentalCanonicalPrefixState,
        collector: Any,
        *,
        max_new_tokens: int,
        eos_token_id: int | None = None,
    ) -> tuple[ExperimentalCanonicalPrefixGenerationResult, Any]:
        """Run the frozen first-decode diagnostic orchestration."""
        if type(max_new_tokens) is not int or max_new_tokens != 2:
            raise ResidentGPT2GenerationError(
                "diagnostic canonical-prefix generation requires exactly two tokens"
            )
        if eos_token_id is not None:
            raise ResidentGPT2GenerationError(
                "diagnostic canonical-prefix generation forbids EOS termination"
            )
        try:
            if not all(
                callable(getattr(collector, name))
                for name in ("capture", "finalize", "abort")
            ):
                raise RuntimeError
        except BaseException:
            raise ResidentGPT2GenerationError(
                "diagnostic collector must expose callable capture, finalize, and abort"
            ) from None
        result, package = self._generate_from_experimental_canonical_prefix_impl(
            runner,
            state,
            max_new_tokens=max_new_tokens,
            eos_token_id=eos_token_id,
            diagnostic_collector=collector,
        )
        if package is None:
            raise ResidentGPT2GenerationError(
                "diagnostic canonical-prefix generation produced no package"
            )
        del runner, collector
        return result, package

    def generate_from_experimental_canonical_prefix_with_first_decode_diagnostic(
        self,
        runner: Any,
        state: canonical_prefix.ExperimentalCanonicalPrefixState,
        collector: Any,
        *,
        max_new_tokens: int,
        eos_token_id: int | None = None,
    ) -> tuple[ExperimentalCanonicalPrefixGenerationResult, Any]:
        """Run the bounded 16-token first-decode diagnostic orchestration."""
        if type(max_new_tokens) is not int or max_new_tokens != 16:
            raise ResidentGPT2GenerationError(
                "first-decode diagnostic requires exactly sixteen tokens"
            )
        if eos_token_id is not None:
            raise ResidentGPT2GenerationError(
                "first-decode diagnostic forbids EOS termination"
            )
        expected_prompt = (464, 360, 4303, 4539, 262, 19887, 13)
        expected_state_fields = (
            "prompt_token_ids",
            "model_state_sha256",
            "quantization_contract_id",
            "key_cache",
            "value_cache",
            "final_hidden",
            "schedule_evidence",
            "contract_id",
        )
        try:
            state_valid = (
                type(state) is canonical_prefix.ExperimentalCanonicalPrefixState
                and tuple(type(state).__dataclass_fields__)
                == expected_state_fields
                and type(state.prompt_token_ids) is tuple
                and state.prompt_token_ids == expected_prompt
                and all(
                    type(token_id) is int
                    and 0 <= token_id < GPT2_VOCAB_SIZE
                    for token_id in state.prompt_token_ids
                )
            )
        except BaseException:
            state_valid = False
        if not state_valid:
            raise ResidentGPT2GenerationError(
                "first-decode diagnostic state contract is invalid"
            ) from None
        try:
            collector_valid = all(
                callable(getattr(collector, name))
                for name in ("capture", "finalize", "abort")
            )
        except BaseException:
            collector_valid = False
        if not collector_valid:
            raise ResidentGPT2GenerationError(
                "first-decode diagnostic collector contract is invalid"
            )

        result, package = self._generate_from_experimental_canonical_prefix_impl(
            runner,
            state,
            max_new_tokens=max_new_tokens,
            eos_token_id=eos_token_id,
            diagnostic_collector=collector,
        )

        expected_fields = (
            "prompt_token_ids",
            "generated_token_ids",
            "all_token_ids",
            "max_new_tokens",
            "eos_token_id",
            "finish_reason",
            "canonical_prefix_seeded",
            "canonical_prefix_host_to_resident_row_count",
            "resident_decode_token_step_count",
            "resident_decode_terminal_materialization_count",
            "decode_ingress_sha256s",
            "selection_logits_sha256s",
            "imported_final_hidden_sha256",
            "high_performance",
            "product_route_eligible",
            "default_route_eligible",
            "device_execution_claimed",
            "m7_evidence_basis_only",
            "m7_current_run_reproduced",
            "executor_provenance_verified",
            "canonical_prefix_equivalence_claimed",
            "orchestration_scope",
            "orchestration_contract_id",
        )
        try:
            generated = result.generated_token_ids
            ingress = result.decode_ingress_sha256s
            logits = result.selection_logits_sha256s
            claims = (
                result.high_performance,
                result.product_route_eligible,
                result.default_route_eligible,
                result.device_execution_claimed,
                result.m7_current_run_reproduced,
                result.executor_provenance_verified,
                result.canonical_prefix_equivalence_claimed,
            )
            valid = (
                type(result) is ExperimentalCanonicalPrefixGenerationResult
                and tuple(type(result).__dataclass_fields__) == expected_fields
                and type(state.prompt_token_ids) is tuple
                and state.prompt_token_ids == expected_prompt
                and type(result.prompt_token_ids) is tuple
                and result.prompt_token_ids == expected_prompt
                and all(
                    type(token_id) is int
                    and 0 <= token_id < GPT2_VOCAB_SIZE
                    for token_id in result.prompt_token_ids
                )
                and type(generated) is tuple
                and len(generated) == 16
                and all(
                    type(token_id) is int
                    and 0 <= token_id < GPT2_VOCAB_SIZE
                    for token_id in generated
                )
                and type(result.all_token_ids) is tuple
                and result.all_token_ids == expected_prompt + generated
                and len(result.all_token_ids) == 23
                and all(
                    type(token_id) is int
                    and 0 <= token_id < GPT2_VOCAB_SIZE
                    for token_id in result.all_token_ids
                )
                and type(result.max_new_tokens) is int
                and result.max_new_tokens == 16
                and result.eos_token_id is None
                and type(result.finish_reason) is str
                and result.finish_reason == "max_new_tokens"
                and type(result.canonical_prefix_seeded) is bool
                and result.canonical_prefix_seeded
                and type(
                    result.canonical_prefix_host_to_resident_row_count
                ) is int
                and result.canonical_prefix_host_to_resident_row_count
                == 2 * GPT2_LAYER_COUNT * len(expected_prompt)
                and type(result.resident_decode_token_step_count) is int
                and result.resident_decode_token_step_count == 15
                and type(
                    result.resident_decode_terminal_materialization_count
                ) is int
                and result.resident_decode_terminal_materialization_count == 15
                and type(ingress) is tuple
                and len(ingress) == 15
                and type(logits) is tuple
                and len(logits) == 16
                and all(
                    type(digest) is str
                    and _LOWER_SHA256.fullmatch(digest) is not None
                    for digest in ingress + logits
                )
                and type(result.imported_final_hidden_sha256) is str
                and _LOWER_SHA256.fullmatch(
                    result.imported_final_hidden_sha256
                ) is not None
                and all(type(claim) is bool and not claim for claim in claims)
                and type(result.m7_evidence_basis_only) is bool
                and result.m7_evidence_basis_only
                and type(result.orchestration_scope) is str
                and result.orchestration_scope
                == EXPERIMENTAL_CANONICAL_PREFIX_GENERATION_SCOPE
                and type(result.orchestration_contract_id) is str
                and result.orchestration_contract_id
                == EXPERIMENTAL_CANONICAL_PREFIX_GENERATION_CONTRACT_ID
                and package is not None
            )
        except BaseException:
            valid = False
        if not valid:
            raise ResidentGPT2GenerationError(
                "first-decode diagnostic result contract is invalid"
            ) from None
        del runner, collector
        return result, package

    def _generate_from_experimental_canonical_prefix_impl(
        self,
        runner: Any,
        state: canonical_prefix.ExperimentalCanonicalPrefixState,
        *,
        max_new_tokens: int,
        eos_token_id: int | None,
        diagnostic_collector: Any | None,
        numeric_batch_session: ResidentDiagnosticBatchSession | None = None,
        all_step_diagnostic_collector: Any | None = None,
    ) -> tuple[ExperimentalCanonicalPrefixGenerationResult, Any | None]:
        """Shared canonical-prefix generation implementation."""
        if type(state) is not canonical_prefix.ExperimentalCanonicalPrefixState:
            raise ResidentGPT2GenerationError(
                "state must be an exact ExperimentalCanonicalPrefixState"
            )
        prompt_token_ids = _require_token_tuple(
            state.prompt_token_ids,
            path="state.prompt_token_ids",
            allow_empty=False,
        )
        provenance = self.assets.provenance
        if (
            type(provenance.model_state_sha256) is not str
            or state.model_state_sha256
            != provenance.model_state_sha256
        ):
            raise ResidentGPT2GenerationError(
                "state model SHA256 disagrees with generation assets"
            )
        if (
            type(provenance.quantization_contract_id) is not str
            or state.quantization_contract_id
            != provenance.quantization_contract_id
            or state.quantization_contract_id
            != model_adapter.Q8_QUANTIZATION_CONTRACT_ID
        ):
            raise ResidentGPT2GenerationError(
                "state and generation assets must use the frozen Q8 contract"
            )
        if (
            state.schedule_evidence.prompt_length
            != len(prompt_token_ids)
        ):
            raise ResidentGPT2GenerationError(
                "state schedule length disagrees with prompt token IDs"
            )
        if type(max_new_tokens) is not int or max_new_tokens < 0:
            raise ResidentGPT2GenerationError(
                "max_new_tokens must be an exact nonnegative int"
            )
        if eos_token_id is not None and (
            type(eos_token_id) is not int
            or not 0 <= eos_token_id < GPT2_VOCAB_SIZE
        ):
            raise ResidentGPT2GenerationError(
                "eos_token_id must be an in-range exact int or None"
            )
        if len(prompt_token_ids) + max_new_tokens > GPT2_POSITION_COUNT:
            raise ResidentGPT2GenerationError(
                "state prompt plus max_new_tokens exceeds 1024 positions"
            )

        imported_hidden_sha256 = _sha256_fp32_c_little_endian(
            state.final_hidden,
            path="state.final_hidden",
        )
        if max_new_tokens == 0:
            return (
                ExperimentalCanonicalPrefixGenerationResult(
                    prompt_token_ids=prompt_token_ids,
                    generated_token_ids=(),
                    all_token_ids=prompt_token_ids,
                    max_new_tokens=0,
                    eos_token_id=eos_token_id,
                    finish_reason="max_new_tokens",
                    canonical_prefix_seeded=False,
                    canonical_prefix_host_to_resident_row_count=0,
                    resident_decode_token_step_count=0,
                    resident_decode_terminal_materialization_count=0,
                    decode_ingress_sha256s=(),
                    selection_logits_sha256s=(),
                    imported_final_hidden_sha256=imported_hidden_sha256,
                ),
                None,
            )

        first_token_id, first_logits_sha256 = _select_greedy_token(
            state.final_hidden,
            self.lm_head_weight,
        )
        generated_token_ids = [first_token_id]
        selection_logits_sha256s = [first_logits_sha256]
        if eos_token_id is not None and first_token_id == eos_token_id:
            return (
                ExperimentalCanonicalPrefixGenerationResult(
                    prompt_token_ids=prompt_token_ids,
                    generated_token_ids=(first_token_id,),
                    all_token_ids=prompt_token_ids + (first_token_id,),
                    max_new_tokens=max_new_tokens,
                    eos_token_id=eos_token_id,
                    finish_reason="eos",
                    canonical_prefix_seeded=False,
                    canonical_prefix_host_to_resident_row_count=0,
                    resident_decode_token_step_count=0,
                    resident_decode_terminal_materialization_count=0,
                    decode_ingress_sha256s=(),
                    selection_logits_sha256s=(first_logits_sha256,),
                    imported_final_hidden_sha256=imported_hidden_sha256,
                ),
                None,
            )
        if max_new_tokens == 1:
            return (
                ExperimentalCanonicalPrefixGenerationResult(
                    prompt_token_ids=prompt_token_ids,
                    generated_token_ids=(first_token_id,),
                    all_token_ids=prompt_token_ids + (first_token_id,),
                    max_new_tokens=1,
                    eos_token_id=eos_token_id,
                    finish_reason="max_new_tokens",
                    canonical_prefix_seeded=False,
                    canonical_prefix_host_to_resident_row_count=0,
                    resident_decode_token_step_count=0,
                    resident_decode_terminal_materialization_count=0,
                    decode_ingress_sha256s=(),
                    selection_logits_sha256s=(first_logits_sha256,),
                    imported_final_hidden_sha256=imported_hidden_sha256,
                ),
                None,
            )

        diagnostic_package: Any | None = None
        request = self.assets.create_request(
            runner,
            kv_capacity=(
                len(prompt_token_ids) + max_new_tokens - 1
            ),
        )
        try:
            request.seed_experimental_canonical_prefix_kv(
                key_cache=state.key_cache,
                value_cache=state.value_cache,
            )
            decode_ingress_sha256s: list[str] = []
            finish_reason = "max_new_tokens"
            while len(generated_token_ids) < max_new_tokens:
                position = (
                    len(prompt_token_ids)
                    + len(generated_token_ids)
                    - 1
                )
                hidden_ingress = _build_host_ingress(
                    self.token_embedding,
                    self.position_embedding,
                    token_id=generated_token_ids[-1],
                    position=position,
                )
                decode_ingress_sha256s.append(
                    _sha256_fp32_c_little_endian(
                        hidden_ingress,
                        path="hidden_ingress",
                    )
                )
                if numeric_batch_session is not None:
                    raw_terminal_hidden = request.token_step_with_numeric_batch(
                        hidden_ingress,
                        numeric_batch_session,
                        resident_step=len(decode_ingress_sha256s) - 1,
                    )
                elif all_step_diagnostic_collector is not None:
                    raw_terminal_hidden, step_package = (
                        request.token_step_with_diagnostic(
                            hidden_ingress,
                            all_step_diagnostic_collector,
                        )
                    )
                    if type(step_package) is not int or step_package != (
                        len(decode_ingress_sha256s) - 1
                    ):
                        raise ResidentGPT2GenerationError(
                            "all-step diagnostic package order is invalid"
                        )
                elif (
                    diagnostic_collector is None
                    or diagnostic_package is not None
                ):
                    raw_terminal_hidden = request.token_step(
                        hidden_ingress
                    )
                else:
                    (
                        raw_terminal_hidden,
                        diagnostic_package,
                    ) = request.token_step_with_diagnostic(
                        hidden_ingress,
                        diagnostic_collector,
                    )
                terminal_hidden = _validate_terminal_hidden(
                    raw_terminal_hidden,
                    hidden_size=self.token_embedding.shape[1],
                )
                del raw_terminal_hidden, hidden_ingress
                selected_token_id, logits_sha256 = _select_greedy_token(
                    terminal_hidden,
                    self.lm_head_weight,
                )
                del terminal_hidden
                generated_token_ids.append(selected_token_id)
                selection_logits_sha256s.append(logits_sha256)
                if (
                    eos_token_id is not None
                    and selected_token_id == eos_token_id
                ):
                    finish_reason = "eos"
                    break

            generated = tuple(generated_token_ids)
            decode_steps = len(generated) - 1
            result = ExperimentalCanonicalPrefixGenerationResult(
                prompt_token_ids=prompt_token_ids,
                generated_token_ids=generated,
                all_token_ids=prompt_token_ids + generated,
                max_new_tokens=max_new_tokens,
                eos_token_id=eos_token_id,
                finish_reason=finish_reason,
                canonical_prefix_seeded=True,
                canonical_prefix_host_to_resident_row_count=(
                    2 * GPT2_LAYER_COUNT * len(prompt_token_ids)
                ),
                resident_decode_token_step_count=decode_steps,
                resident_decode_terminal_materialization_count=(
                    decode_steps
                ),
                decode_ingress_sha256s=tuple(
                    decode_ingress_sha256s
                ),
                selection_logits_sha256s=tuple(
                    selection_logits_sha256s
                ),
                imported_final_hidden_sha256=imported_hidden_sha256,
            )
        except BaseException as body_error:
            try:
                request.close()
            except BaseException as close_error:
                raise body_error from close_error
            raise
        request.close()
        return result, diagnostic_package

    def generate_from_experimental_canonical_prefix_with_numeric_batches(
        self,
        runner: Any,
        state: canonical_prefix.ExperimentalCanonicalPrefixState,
        *,
        max_new_tokens: int,
        eos_token_id: int | None = None,
    ) -> tuple[
        ExperimentalCanonicalPrefixGenerationResult,
        ResidentDiagnosticBatchBundle,
    ]:
        """Run the fixed full-16 route with 15 destination-backed batches.

        This additive diagnostic route does not cover the imported canonical
        prefix final-hidden selection.  The returned bundle owns exactly 15
        one-shot payloads; callers must take them or explicitly wipe them.
        """
        if type(max_new_tokens) is not int or max_new_tokens != 16:
            raise ResidentGPT2GenerationError(
                "numeric batch generation requires exactly sixteen tokens"
            )
        if eos_token_id is not None:
            raise ResidentGPT2GenerationError(
                "numeric batch generation forbids EOS termination"
            )
        session: ResidentDiagnosticBatchSession | None = None
        bundle: ResidentDiagnosticBatchBundle | None = None
        try:
            session = ResidentDiagnosticBatchSession(runner)
            result, package = (
                self._generate_from_experimental_canonical_prefix_impl(
                    runner,
                    state,
                    max_new_tokens=max_new_tokens,
                    eos_token_id=eos_token_id,
                    diagnostic_collector=None,
                    numeric_batch_session=session,
                )
            )
            if package is not None:
                raise ResidentGPT2GenerationError(
                    "numeric batch generation produced a legacy diagnostic package"
                )
            if (
                result.resident_decode_token_step_count != 15
                or result.resident_decode_terminal_materialization_count != 15
                or len(result.generated_token_ids) != 16
                or len(result.decode_ingress_sha256s) != 15
                or len(result.selection_logits_sha256s) != 16
            ):
                raise ResidentGPT2GenerationError(
                    "numeric batch generation result is not full-16"
                )
            bundle = session.finish()
            return result, bundle
        except BaseException:
            if bundle is not None:
                bundle.abort_wipe()
            if session is not None:
                session.abort()
            raise

    def generate_from_experimental_canonical_prefix_with_full_reference_numeric_capture(
        self,
        runner: Any,
        state: canonical_prefix.ExperimentalCanonicalPrefixState,
        *,
        max_new_tokens: int,
        eos_token_id: int | None = None,
    ) -> tuple[
        ExperimentalCanonicalPrefixGenerationResult,
        ResidentDiagnosticBatchBundle,
    ]:
        """Materialize authentic A/B/C vectors at all 540 reference points.

        This is intentionally a reference-only, high-egress seam.  It is not
        the production board transport and makes no device or performance
        claim.
        """
        if type(max_new_tokens) is not int or max_new_tokens != 16:
            raise ResidentGPT2GenerationError(
                "full reference numeric capture requires exactly sixteen tokens"
            )
        if eos_token_id is not None:
            raise ResidentGPT2GenerationError(
                "full reference numeric capture forbids EOS termination"
            )
        try:
            production_slab_capable = callable(
                getattr(runner, "allocate_resident_diagnostic_slab", None)
            )
        except BaseException:
            production_slab_capable = True
        if production_slab_capable:
            raise ResidentGPT2GenerationError(
                "full reference numeric capture forbids production slab runners"
            )
        collector = _FullReferenceNumericCollector()
        bundle: ResidentDiagnosticBatchBundle | None = None
        try:
            result, package = (
                self._generate_from_experimental_canonical_prefix_impl(
                    runner,
                    state,
                    max_new_tokens=max_new_tokens,
                    eos_token_id=eos_token_id,
                    diagnostic_collector=None,
                    all_step_diagnostic_collector=collector,
                )
            )
            if package is not None:
                raise ResidentGPT2GenerationError(
                    "full reference capture produced a legacy package"
                )
            if (
                result.resident_decode_token_step_count != 15
                or result.resident_decode_terminal_materialization_count != 15
                or len(result.generated_token_ids) != 16
                or len(result.decode_ingress_sha256s) != 15
                or len(result.selection_logits_sha256s) != 16
            ):
                raise ResidentGPT2GenerationError(
                    "full reference capture result is not full-16"
                )
            bundle = collector.finish()
            return result, bundle
        except BaseException:
            if bundle is not None:
                bundle.abort_wipe()
            collector.abort()
            raise

    def generate_from_experimental_canonical_prefix(
        self,
        runner: Any,
        state: canonical_prefix.ExperimentalCanonicalPrefixState,
        *,
        max_new_tokens: int,
        eos_token_id: int | None = None,
    ) -> ExperimentalCanonicalPrefixGenerationResult:
        """Greedily continue one explicit canonical-prefix handoff."""
        result, _package = self._generate_from_experimental_canonical_prefix_impl(
            runner,
            state,
            max_new_tokens=max_new_tokens,
            eos_token_id=eos_token_id,
            diagnostic_collector=None,
        )
        if _package is not None:
            raise ResidentGPT2GenerationError(
                "legacy canonical-prefix generation produced a diagnostic package"
            )
        return result


def build_resident_gpt2_q8_generation_model(
    assets: model_adapter.ResidentGPT2Q8Assets,
    state_entries: Iterable[tuple[str, torch.Tensor]],
) -> ResidentGPT2Q8GenerationModel:
    """Atomically bind static Q8 assets to immutable host embedding snapshots."""
    accepted_assets = _validate_assets_for_binding(assets)
    expected_model_sha256 = accepted_assets.provenance.model_state_sha256
    try:
        initial = model_adapter._index_and_validate_state(
            state_entries,
            expected_model_state_sha256=expected_model_sha256,
        )
    except model_adapter.ResidentGPT2ModelError as error:
        raise ResidentGPT2GenerationError(
            "generation binding state validation failed"
        ) from error
    if initial.content.model_state_sha256 != expected_model_sha256:
        raise ResidentGPT2GenerationError(
            "generation binding state disagrees with asset provenance"
        )
    initial_hashes = dict(initial.content.tensor_sha256)
    initial_guards = {
        name: _capture_tensor_guard(tensor)
        for name, tensor in initial.tensors.items()
    }
    token_embedding = _snapshot_state_matrix(
        "transformer.wte.weight",
        initial.tensors["transformer.wte.weight"],
        expected_sha256=initial_hashes["transformer.wte.weight"],
        initial_guard=initial_guards["transformer.wte.weight"],
        shape=(GPT2_VOCAB_SIZE, GPT2_HIDDEN_SIZE),
    )
    position_embedding = _snapshot_state_matrix(
        "transformer.wpe.weight",
        initial.tensors["transformer.wpe.weight"],
        expected_sha256=initial_hashes["transformer.wpe.weight"],
        initial_guard=initial_guards["transformer.wpe.weight"],
        shape=(GPT2_POSITION_COUNT, GPT2_HIDDEN_SIZE),
    )
    try:
        final = model_adapter._index_and_validate_state(
            initial.tensors.items(),
            expected_model_state_sha256=expected_model_sha256,
        )
    except model_adapter.ResidentGPT2ModelError as error:
        raise ResidentGPT2GenerationError(
            "generation binding final state validation failed"
        ) from error
    if (
        final.content.model_state_sha256
        != initial.content.model_state_sha256
        or dict(final.content.tensor_sha256) != initial_hashes
    ):
        raise ResidentGPT2GenerationError(
            "generation binding state content changed during snapshot"
        )
    for name, tensor in initial.tensors.items():
        if _capture_tensor_guard(tensor) != initial_guards[name]:
            raise ResidentGPT2GenerationError(
                f"{name} version or storage changed during generation binding"
            )
    return ResidentGPT2Q8GenerationModel._from_validated_snapshots(
        accepted_assets,
        token_embedding,
        position_embedding,
    )


def _sha256_fp32_c_little_endian(value: Any, *, path: str) -> str:
    matrix = _require_fp32_c_matrix(
        value,
        shape=None,
        path=path,
        require_immutable_bytes=False,
    )
    little_endian = matrix.astype(np.dtype("<f4"), copy=False)
    return hashlib.sha256(memoryview(little_endian).cast("B")).hexdigest()


def _build_host_ingress(
    token_embedding: np.ndarray,
    position_embedding: np.ndarray,
    *,
    token_id: int,
    position: int,
) -> np.ndarray:
    token_matrix = _require_fp32_c_matrix(
        token_embedding,
        shape=None,
        path="token_embedding",
        require_immutable_bytes=False,
    )
    position_matrix = _require_fp32_c_matrix(
        position_embedding,
        shape=None,
        path="position_embedding",
        require_immutable_bytes=False,
    )
    if token_matrix.shape[1] != position_matrix.shape[1]:
        raise ResidentGPT2GenerationError(
            "token and position embeddings must have the same hidden size"
        )
    if type(token_id) is not int or not 0 <= token_id < token_matrix.shape[0]:
        raise ResidentGPT2GenerationError(
            "token_id must be an exact in-range int"
        )
    if type(position) is not int or not 0 <= position < position_matrix.shape[0]:
        raise ResidentGPT2GenerationError(
            "position must be an exact in-range int"
        )
    summed = np.add(
        token_matrix[token_id],
        position_matrix[position],
        dtype=np.float32,
    )
    ingress = np.array(
        summed.reshape(1, token_matrix.shape[1]),
        dtype=np.float32,
        order="C",
        copy=True,
    )
    _require_fp32_c_matrix(
        ingress,
        shape=(1, token_matrix.shape[1]),
        path="hidden_ingress",
        require_immutable_bytes=False,
    )
    return ingress


def _validate_terminal_hidden(
    value: Any,
    *,
    hidden_size: int,
) -> np.ndarray:
    if type(hidden_size) is not int or hidden_size <= 0:
        raise ResidentGPT2GenerationError(
            "hidden_size must be an exact positive int"
        )
    return _require_fp32_c_matrix(
        value,
        shape=(1, hidden_size),
        path="terminal_hidden",
        require_immutable_bytes=False,
    )


def _select_greedy_token(
    terminal_hidden: Any,
    token_embedding: np.ndarray,
) -> tuple[int, str]:
    embedding = _require_fp32_c_matrix(
        token_embedding,
        shape=None,
        path="token_embedding",
        require_immutable_bytes=False,
    )
    terminal = _validate_terminal_hidden(
        terminal_hidden,
        hidden_size=embedding.shape[1],
    )
    logits = np.matmul(terminal, embedding.T)
    _require_fp32_c_matrix(
        logits,
        shape=(1, embedding.shape[0]),
        path="selection_logits",
        require_immutable_bytes=False,
    )
    digest = _sha256_fp32_c_little_endian(
        logits,
        path="selection_logits",
    )
    token_id = int(np.argmax(logits[0]))
    return token_id, digest
