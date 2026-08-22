"""Board-free numerical runner for the M2 GPT-2 Q8 reference-only gate.

This module is test support.  It implements the runner surface borrowed by the
unchanged M1.1 owner, but every numerical operation is delegated to one of the
accepted host oracle modules.  It has no device or session integration and no
production-routing fallback.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from typing import Any

import numpy as np

from helion._compiler.qualcomm.device import resident_attention_ref as attention_ref
from helion._compiler.qualcomm.device import resident_layernorm_ref as layernorm_ref
from helion._compiler.qualcomm.device import resident_mlp_ref as mlp_ref
from helion._compiler.qualcomm.device import resident_q8_ref as q8_ref


RULER_GOAL_LABEL = (
    "board_free_q8_short_sequential_m1_numeric_reference_reproduction_only"
)
RULER_SLICE = "legacy_q8_short_functional_ruler_slice"
LEGACY_MODEL_GOLDEN_MANIFEST_SHA256 = (
    "dddda967fa11adadb881b499a514fcece62d9c706848f616d987e0c54bddf310"
)
SEQUENTIAL_SUPPLEMENT_CONTRACT_SHA256 = (
    "95d318632725ab6b57e0dc4e23d4ca66156304a08b116e2e231f46c8d1a80027"
)
SEQUENTIAL_SUPPLEMENT_RAW_SHA256 = (
    "a6045850a2be8ffae8c2fbfc1175494d67d1a888618ccdf47de89eaf66d1567c"
)
SEQUENTIAL_VERDICT_RAW_SHA256 = (
    "6bf3484f2c4e2c73dd9d36355905c63b3ee6d2615080c6bb00b708b0b5761467"
)
RULER_INPUT_IDS = (464, 360, 4303, 4539, 262, 19887, 13)
RULER_EXPECTED_TOKENS = (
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
)
RULER_TOKEN_STEPS = 22
RULER_EXECUTION_LABEL = "OBTAINED_UNDER_SEQUENTIAL_PREFILL"
RULER_REPRESENTATION_LABEL = "REPRESENTATION_MISMATCH_DISCLOSED"

_HEADS = 12
_HEAD_DIM = 64
_HIDDEN = 768


class ReferenceReleaseError(RuntimeError):
    """A test-only reference resource was released more than once."""


class ReferenceInjectedError(RuntimeError):
    """A deterministic failure requested by a lifecycle test."""


class _ReferenceArena:
    def __init__(self, role: str, index: int, *, fail_release: bool = False) -> None:
        self.role = role
        self.index = index
        self.release_attempts = 0
        self.release_count = 0
        self._fail_release = fail_release

    @property
    def released(self) -> bool:
        return self.release_count != 0

    def release(self) -> None:
        self.release_attempts += 1
        if self.released:
            raise ReferenceReleaseError(
                f"{self.role} arena {self.index} released twice"
            )
        if self._fail_release:
            self._fail_release = False
            raise ReferenceInjectedError(
                f"injected release failure for {self.role} arena {self.index}"
            )
        self.release_count = 1


class _ReferenceTemporary:
    def __init__(
        self,
        runner: "BoardFreeQ8ReferenceRunner",
        operation: str,
        array: np.ndarray,
    ) -> None:
        self.operation = operation
        self.array = np.ascontiguousarray(array).copy()
        self.release_attempts = 0
        self.release_count = 0
        self._runner = runner
        runner._temporaries.append(self)

    @property
    def released(self) -> bool:
        return self.release_count != 0

    def release(self) -> None:
        self.release_attempts += 1
        if self.released:
            raise ReferenceReleaseError(
                f"{self.operation} temporary released twice"
            )
        if self._runner._fail_temp_release_operation == self.operation:
            self._runner._fail_temp_release_operation = None
            raise ReferenceInjectedError(
                f"injected release failure for {self.operation} temporary"
            )
        self.release_count = 1


class _ReferenceTensor(_ReferenceTemporary):
    pass


class _ReferenceScores(_ReferenceTensor):
    def __init__(
        self,
        runner: "BoardFreeQ8ReferenceRunner",
        visible_fp32: np.ndarray,
    ) -> None:
        super().__init__(runner, "qk_scaled", visible_fp32)


class _ReferenceActivation(_ReferenceTemporary):
    def __init__(
        self,
        runner: "BoardFreeQ8ReferenceRunner",
        operation: str,
        u8: np.ndarray,
        *,
        zero_point_s8: int,
        scale: float,
    ) -> None:
        u8_copy = np.ascontiguousarray(u8, dtype=np.uint8).copy()
        super().__init__(runner, operation, u8_copy)
        self.u8 = self.array
        self.m, self.n = self.u8.shape
        self.zero_point_s8 = int(zero_point_s8)
        self.zero_point_u8 = self.zero_point_s8 + 128
        self.scale = np.float32(scale)
        self.qparam = (
            np.array([self.zero_point_u8], dtype=np.int32).tobytes()
            + np.array([self.scale], dtype=np.float32).tobytes()
        )


class _ReferenceWeight:
    def __init__(
        self,
        arena: _ReferenceArena,
        packed_handle: Any,
        bias: np.ndarray,
        *,
        index: int,
    ) -> None:
        self._arena = arena
        self.index = index
        self.k = packed_handle.k
        self.n = packed_handle.n
        self.blob = bytes(packed_handle.blob)
        self.packed_handle = packed_handle
        self.bias = np.ascontiguousarray(bias, dtype=np.float32).copy()


class _ReferenceLayerNormParams:
    def __init__(
        self,
        arena: _ReferenceArena,
        gamma: np.ndarray,
        beta: np.ndarray,
        *,
        index: int,
    ) -> None:
        self._arena = arena
        self.index = index
        self.gamma = np.ascontiguousarray(gamma, dtype=np.float32).copy()
        self.beta = np.ascontiguousarray(beta, dtype=np.float32).copy()

    @property
    def released(self) -> bool:
        return self._arena.released


class _ReferenceKVSlab:
    def __init__(
        self,
        arena: _ReferenceArena,
        *,
        role: str,
        index: int,
        capacity: int,
        row_elems: int,
    ) -> None:
        self._arena = arena
        self.role = role
        self.index = index
        self.capacity = capacity
        self.row_elems = row_elems
        self.append_pos = 0
        self.storage = np.zeros(
            (capacity, _HEADS, _HEAD_DIM), dtype=np.float32
        )


class BoardFreeQ8ReferenceRunner:
    """Test-only runner that delegates all numerical work to host oracles."""

    def __init__(
        self,
        *,
        stage_fail_at: str | None = None,
        fail_arena_release_role: str | None = None,
        fail_temp_release_operation: str | None = None,
    ) -> None:
        self._stage_fail_at = stage_fail_at
        self._fail_arena_release_role = fail_arena_release_role
        self._fail_temp_release_operation = fail_temp_release_operation
        self._arenas: list[_ReferenceArena] = []
        self._temporaries: list[_ReferenceTemporary] = []
        self._numeric_operations: list[str] = []
        self._kv_appends: list[tuple[str, int, int, int]] = []
        self._staging_calls: list[tuple[str, int]] = []
        self._runner_close_calls = 0
        self._materialization_count = 0
        self._materialized_sha256s: list[str] = []
        self._kv_group_count = 0

    @property
    def arenas(self) -> tuple[_ReferenceArena, ...]:
        return tuple(self._arenas)

    @property
    def temporaries(self) -> tuple[_ReferenceTemporary, ...]:
        return tuple(self._temporaries)

    @property
    def numeric_operations(self) -> tuple[str, ...]:
        return tuple(self._numeric_operations)

    @property
    def kv_append_records(self) -> tuple[tuple[str, int, int, int], ...]:
        return tuple(self._kv_appends)

    @property
    def staging_calls(self) -> tuple[tuple[str, int], ...]:
        return tuple(self._staging_calls)

    @property
    def runner_close_calls(self) -> int:
        return self._runner_close_calls

    @property
    def materialization_count(self) -> int:
        return self._materialization_count

    @property
    def materialized_sha256s(self) -> tuple[str, ...]:
        return tuple(self._materialized_sha256s)

    def _arena(self, role: str, index: int) -> _ReferenceArena:
        fail = (
            self._fail_arena_release_role == role
            and not any(
                arena.role == role and arena._fail_release
                for arena in self._arenas
            )
        )
        arena = _ReferenceArena(role, index, fail_release=fail)
        self._arenas.append(arena)
        return arena

    def _stage_failure(self, point: str) -> None:
        if self._stage_fail_at == point:
            raise ReferenceInjectedError(f"injected {point} staging failure")

    def _numeric(self, operation: str) -> None:
        self._numeric_operations.append(operation)

    def resident_weight_arena(
        self, handles: list[Any], biases: list[np.ndarray]
    ) -> list[_ReferenceWeight]:
        self._staging_calls.append(("weights", len(handles)))
        self._stage_failure("weights")
        if len(handles) != 48 or len(biases) != 48:
            raise ValueError("reference runner requires 48 weights and biases")
        arenas = [self._arena("weights", layer) for layer in range(12)]
        return [
            _ReferenceWeight(
                arenas[index // 4],
                handle,
                biases[index],
                index=index,
            )
            for index, handle in enumerate(handles)
        ]

    def resident_ln_param_arena(
        self, pairs: list[tuple[np.ndarray, np.ndarray]]
    ) -> list[_ReferenceLayerNormParams]:
        self._staging_calls.append(("layer_norms", len(pairs)))
        self._stage_failure("layer_norms")
        if len(pairs) != 25:
            raise ValueError("reference runner requires 25 LayerNorm pairs")
        arena = self._arena("layer_norms", 0)
        return [
            _ReferenceLayerNormParams(
                arena, gamma, beta, index=index
            )
            for index, (gamma, beta) in enumerate(pairs)
        ]

    def resident_kv_arena(
        self, *, slabs: int, capacity: int, row_elems: int
    ) -> list[_ReferenceKVSlab]:
        role = "key_kv" if self._kv_group_count == 0 else "value_kv"
        self._kv_group_count += 1
        self._staging_calls.append((role, slabs))
        self._stage_failure(role)
        if slabs != 12 or row_elems != _HIDDEN:
            raise ValueError(
                "reference runner requires 12 KV slabs with 768 row elements"
            )
        arena = self._arena(role, 0)
        return [
            _ReferenceKVSlab(
                arena,
                role=role,
                index=index,
                capacity=capacity,
                row_elems=row_elems,
            )
            for index in range(slabs)
        ]

    def resident_fp32_from_host(
        self, hidden: np.ndarray
    ) -> _ReferenceTensor:
        return _ReferenceTensor(self, "ingress", hidden)

    def resident_layernorm(
        self,
        value: _ReferenceTensor,
        params: _ReferenceLayerNormParams,
        *,
        eps: float,
    ) -> _ReferenceTensor:
        self._numeric("layernorm")
        result = layernorm_ref.resident_layernorm(
            value.array, params.gamma, params.beta, eps=eps
        )
        return _ReferenceTensor(self, "layernorm", result)

    def _activation(
        self,
        operation: str,
        result: tuple[np.ndarray, int, float],
    ) -> _ReferenceActivation:
        u8, zero_point_s8, scale = result
        return _ReferenceActivation(
            self,
            operation,
            u8,
            zero_point_s8=zero_point_s8,
            scale=scale,
        )

    def resident_ln_requant(
        self, value: _ReferenceTensor
    ) -> _ReferenceActivation:
        self._numeric("ln_requant")
        m, n = value.array.shape
        result = layernorm_ref.resident_ln_requant_u8(
            value.array, M=m, N=n
        )
        return self._activation("ln_requant", result)

    def _projection(
        self,
        operation: str,
        oracle: Any,
        value: _ReferenceActivation,
        weight: _ReferenceWeight,
    ) -> _ReferenceTensor:
        self._numeric(operation)
        result = oracle(
            value.u8,
            weight.blob,
            value.qparam,
            M=value.m,
            N=weight.n,
            K=weight.k,
        )
        return _ReferenceTensor(self, operation, result)

    def resident_c_attn(
        self, value: _ReferenceActivation, weight: _ReferenceWeight
    ) -> _ReferenceTensor:
        return self._projection(
            "c_attn",
            attention_ref.resident_c_attn_q8_projection,
            value,
            weight,
        )

    def resident_attn_cproj(
        self, value: _ReferenceActivation, weight: _ReferenceWeight
    ) -> _ReferenceTensor:
        return self._projection(
            "attn_cproj",
            attention_ref.resident_attn_cproj_q8_projection,
            value,
            weight,
        )

    def resident_projection(
        self, value: _ReferenceActivation, weight: _ReferenceWeight
    ) -> _ReferenceTensor:
        return self._projection(
            "projection", q8_ref.resident_q8_projection, value, weight
        )

    def resident_cproj(
        self, value: _ReferenceActivation, weight: _ReferenceWeight
    ) -> _ReferenceTensor:
        return self._projection(
            "cproj",
            mlp_ref.resident_cproj_q8_projection,
            value,
            weight,
        )

    def resident_bias_add_resident(
        self, value: _ReferenceTensor, weight: _ReferenceWeight
    ) -> _ReferenceTensor:
        self._numeric("bias")
        result = q8_ref.resident_bias_add(value.array, weight.bias)
        return _ReferenceTensor(self, "bias", result)

    def resident_slice(
        self, value: _ReferenceTensor, start: int, length: int
    ) -> _ReferenceTensor:
        result = np.ascontiguousarray(
            value.array[:, start : start + length]
        ).copy()
        return _ReferenceTensor(self, "slice", result)

    def resident_kv_append_resident(
        self, slab: _ReferenceKVSlab, row: _ReferenceTensor
    ) -> _ReferenceTensor:
        self._numeric("kv_append")
        append_pos = slab.append_pos
        row_heads = np.ascontiguousarray(
            row.array.reshape(_HEADS, _HEAD_DIM), dtype=np.float32
        )
        updated, logical = attention_ref.resident_kv_append_read(
            slab.storage, row_heads, append_pos=append_pos
        )
        slab.storage[...] = updated
        slab.append_pos = int(logical.shape[0])
        self._kv_appends.append(
            (slab.role, slab.index, append_pos, slab.append_pos)
        )
        return _ReferenceTensor(self, "kv_append", logical)

    def resident_kv_append_read(
        self,
        slab: _ReferenceKVSlab,
        new_row: np.ndarray,
    ) -> _ReferenceTensor:
        """Append one explicit host fp32 row to a reference-owned KV slab."""
        if type(slab) is not _ReferenceKVSlab:
            raise ValueError("host KV append requires an exact reference slab")
        if (
            slab._arena not in self._arenas
            or slab._arena.released
            or slab.role not in ("key_kv", "value_kv")
            or type(slab.index) is not int
            or not 0 <= slab.index < 12
            or type(slab.capacity) is not int
            or slab.capacity <= 0
            or slab.row_elems != _HIDDEN
            or type(slab.storage) is not np.ndarray
            or slab.storage.dtype != np.float32
            or slab.storage.shape
            != (slab.capacity, _HEADS, _HEAD_DIM)
            or not slab.storage.flags.c_contiguous
            or not bool(
                np.logical_and.reduce(
                    np.isfinite(slab.storage).reshape(-1), initial=True
                )
            )
        ):
            raise ValueError("host KV append slab geometry is invalid")
        if (
            type(slab.append_pos) is not int
            or not 0 <= slab.append_pos < slab.capacity
        ):
            raise ValueError("host KV append position is invalid")
        if (
            type(new_row) is not np.ndarray
            or new_row.dtype != np.float32
            or new_row.shape != (_HIDDEN,)
            or not new_row.flags.c_contiguous
            or not bool(
                np.logical_and.reduce(
                    np.isfinite(new_row).reshape(-1), initial=True
                )
            )
        ):
            raise ValueError(
                "host KV append row must be finite contiguous float32[768]"
            )

        append_pos = slab.append_pos
        row_heads = np.ascontiguousarray(
            new_row.reshape(_HEADS, _HEAD_DIM),
            dtype=np.float32,
        )
        updated, logical = attention_ref.resident_kv_append_read(
            slab.storage.copy(),
            row_heads,
            append_pos=append_pos,
        )
        if (
            type(updated) is not np.ndarray
            or updated.dtype != np.float32
            or updated.shape != slab.storage.shape
            or not updated.flags.c_contiguous
            or not bool(
                np.logical_and.reduce(
                    np.isfinite(updated).reshape(-1), initial=True
                )
            )
            or type(logical) is not np.ndarray
            or logical.dtype != np.float32
            or logical.shape
            != (append_pos + 1, _HEADS, _HEAD_DIM)
            or not logical.flags.c_contiguous
            or not bool(
                np.logical_and.reduce(
                    np.isfinite(logical).reshape(-1), initial=True
                )
            )
        ):
            raise ValueError("host KV append oracle result geometry is invalid")

        result = _ReferenceTensor(self, "kv_append", logical)
        slab.storage[...] = updated
        slab.append_pos = append_pos + 1
        self._numeric("kv_append")
        self._kv_appends.append(
            (slab.role, slab.index, append_pos, slab.append_pos)
        )
        return result

    def resident_qk_scaled(
        self,
        query: _ReferenceTensor,
        key_read: _ReferenceTensor,
        *,
        heads: int,
        head_dim: int,
        scale: float,
    ) -> _ReferenceScores:
        self._numeric("qk_scaled")
        q_heads = np.ascontiguousarray(
            query.array.reshape(heads, head_dim), dtype=np.float32
        )
        visible = attention_ref.resident_qk_scaled(
            q_heads, key_read.array, scale=scale, return_fp64=False
        )
        return _ReferenceScores(self, visible)

    def resident_softmax_causal(
        self, scores: _ReferenceScores
    ) -> _ReferenceTensor:
        self._numeric("softmax")
        result = attention_ref.resident_softmax_causal_f32(
            scores.array
        )
        return _ReferenceTensor(self, "softmax", result)

    def resident_v_aggregate(
        self,
        probabilities: _ReferenceTensor,
        value_read: _ReferenceTensor,
        *,
        heads: int,
        head_dim: int,
    ) -> _ReferenceTensor:
        if probabilities.array.shape[0] != heads:
            raise ValueError("probability head geometry mismatch")
        if value_read.array.shape[2] != head_dim:
            raise ValueError("value head geometry mismatch")
        self._numeric("v_aggregate")
        result = attention_ref.resident_v_aggregate(
            probabilities.array, value_read.array
        )
        return _ReferenceTensor(self, "v_aggregate", result)

    def resident_ctx_requant(
        self, value: _ReferenceTensor
    ) -> _ReferenceActivation:
        self._numeric("ctx_requant")
        m, n = value.array.shape
        result = attention_ref.resident_ctx_requant_u8(
            value.array, M=m, N=n
        )
        return self._activation("ctx_requant", result)

    def resident_residual_add(
        self, left: _ReferenceTensor, right: _ReferenceTensor
    ) -> _ReferenceTensor:
        self._numeric("residual")
        result = mlp_ref.resident_residual_add(left.array, right.array)
        return _ReferenceTensor(self, "residual", result)

    def resident_gelu(
        self, value: _ReferenceTensor
    ) -> _ReferenceTensor:
        self._numeric("gelu")
        result = mlp_ref.resident_gelu_new(value.array)
        return _ReferenceTensor(self, "gelu", result)

    def resident_requant(
        self, value: _ReferenceTensor
    ) -> _ReferenceActivation:
        self._numeric("requant")
        m, n = value.array.shape
        result = mlp_ref.resident_requant_u8(value.array, M=m, N=n)
        return self._activation("requant", result)

    def materialize_resident_fp32(
        self, value: _ReferenceTensor, *, release: bool
    ) -> np.ndarray:
        self._materialization_count += 1
        result = np.ascontiguousarray(value.array, dtype=np.float32).copy()
        little_endian = result.astype(np.dtype("<f4"), copy=False)
        self._materialized_sha256s.append(
            hashlib.sha256(
                memoryview(little_endian).cast("B")
            ).hexdigest()
        )
        if release:
            value.release()
        return result

    def materialize_resident_ln_params(
        self, params: _ReferenceLayerNormParams
    ) -> tuple[np.ndarray, np.ndarray]:
        if (
            type(params) is not _ReferenceLayerNormParams
            or params._arena.released
            or any(
                type(value) is not np.ndarray
                or value.dtype.str != "<f4"
                or value.shape != (_HIDDEN,)
                or value.flags.c_contiguous is not True
                or bool(
                    np.logical_and.reduce(
                        np.isfinite(value).reshape(-1), initial=True
                    )
                )
                is not True
                for value in (params.gamma, params.beta)
            )
        ):
            raise ValueError("invalid reference LayerNorm parameters")
        gamma, beta = tuple(
            np.array(value, dtype=np.dtype("<f4"), order="C", copy=True)
            for value in (params.gamma, params.beta)
        )
        for output in (gamma, beta):
            output.flags.writeable = False
            self._materialized_sha256s.append(
                hashlib.sha256(memoryview(output).cast("B")).hexdigest()
            )
        self._materialization_count += 2
        return gamma, beta

    def close(self) -> None:
        self._runner_close_calls += 1
        raise AssertionError("the borrowed board-free reference runner was closed")


def all_slab_positions(
    groups: Sequence[Sequence[_ReferenceKVSlab]],
) -> tuple[int, ...]:
    """Return a read-only snapshot used by lifecycle assertions."""
    return tuple(slab.append_pos for group in groups for slab in group)
