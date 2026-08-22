"""Explicit Q8-only ownership for one resident GPT-2 token-step request.

``ResidentGPT2Q8Request`` owns the staged parameters and KV cache needed by a
single-threaded, 12-layer GPT-2 124M request.  Its allowed host boundaries are
the current hidden-state ingress (normally token embedding plus position
embedding) and the terminal final hidden state.

Tokenization and detokenization remain caller-owned.  The production scalar-ID
path stages embeddings, executes the transformer graph, and performs tied-WTE
greedy token selection without materializing hidden states or logits.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import quantized_api as api
from .device import i128_block_plan as i128_plan
from .device_runner import DeviceRunnerError
from .device_runner import ResidentI128LayerMaterial


GPT2_LAYER_COUNT = 12
GPT2_HEAD_COUNT = 12
GPT2_HIDDEN_SIZE = 768
GPT2_HEAD_DIM = 64
GPT2_RESIDENT_DIAGNOSTIC_STEP_COUNT = 15
GPT2_RESIDENT_DIAGNOSTIC_COORDINATES_PER_STEP = 36
GPT2_RESIDENT_DIAGNOSTIC_BATCH_BYTES = 36 * GPT2_HIDDEN_SIZE * 4

_PROJECTION_SPECS = (
    ("attn.c_attn", 768, 2304),
    ("attn.c_proj", 768, 768),
    ("mlp.c_fc", 768, 3072),
    ("mlp.c_proj", 3072, 768),
)

GPT2_Q8_PROJECTION_ORDER = tuple(
    f"transformer.h.{layer}.{suffix}"
    for layer in range(GPT2_LAYER_COUNT)
    for suffix, _k, _n in _PROJECTION_SPECS
)
GPT2_LAYERNORM_ORDER = (
    tuple(
        f"transformer.h.{layer}.{suffix}"
        for layer in range(GPT2_LAYER_COUNT)
        for suffix in ("ln_1", "ln_2")
    )
    + ("transformer.ln_f",)
)

_PROJECTION_GEOMETRY = {
    f"transformer.h.{layer}.{suffix}": (k, n)
    for layer in range(GPT2_LAYER_COUNT)
    for suffix, k, n in _PROJECTION_SPECS
}


@dataclass(frozen=True)
class GPT2Q8Projection:
    """One canonically named packed Q8 projection and its fp32 bias."""

    packed_weight: api.PackedWeightHandle
    bias: np.ndarray


@dataclass(frozen=True)
class GPT2LayerNorm:
    """One canonically named fp32 LayerNorm gamma/beta pair."""

    gamma: np.ndarray
    beta: np.ndarray


def _inventory_mismatch(
    what: str, got: set[str], expected: set[str]
) -> DeviceRunnerError:
    missing = sorted(expected - got)
    extra = sorted(got - expected)
    return DeviceRunnerError(
        f"{what} inventory mismatch: missing={missing}, extra={extra}"
    )


def _require_fp32_vector(value: Any, *, length: int, what: str) -> np.ndarray:
    if not isinstance(value, np.ndarray):
        raise DeviceRunnerError(
            f"{what} must be an explicit numpy.ndarray; implicit conversion is "
            f"not allowed"
        )
    if value.dtype != np.float32:
        raise DeviceRunnerError(f"{what} must have dtype float32, got {value.dtype}")
    if value.shape != (length,):
        raise DeviceRunnerError(
            f"{what} must have shape ({length},), got {value.shape}"
        )
    if not value.flags.c_contiguous:
        raise DeviceRunnerError(f"{what} must be C-contiguous")
    if not bool(
        np.logical_and.reduce(np.isfinite(value).reshape(-1), initial=True)
    ):
        raise DeviceRunnerError(f"{what} must contain only finite values")
    return value


class _TokenTemporaries:
    """Release each per-token resident handle once, including failure paths."""

    def __init__(self) -> None:
        self._values: list[Any] = []
        self._active: set[int] = set()

    def add(self, value: Any) -> Any:
        identity = id(value)
        if identity in self._active:
            raise DeviceRunnerError(
                "runner returned the same live temporary handle twice"
            )
        self._values.append(value)
        self._active.add(identity)
        return value

    def release(self, value: Any) -> None:
        identity = id(value)
        if identity not in self._active:
            return
        if value.released:
            self._active.remove(identity)
            return
        value.release()
        self._active.remove(identity)

    def release_all(self) -> Exception | None:
        first_error: Exception | None = None
        for value in reversed(self._values):
            identity = id(value)
            if identity not in self._active:
                continue
            try:
                if value.released:
                    self._active.remove(identity)
                    continue
                value.release()
                self._active.remove(identity)
            except Exception as error:
                if first_error is None:
                    first_error = error
        return first_error


class OwnedResidentDiagnosticBatch:
    """One-shot owned bytes from one destination-backed resident step."""

    __slots__ = ("_payload", "_resident_step", "_released")

    def __init__(self, resident_step: int, payload: bytearray) -> None:
        if (
            type(resident_step) is not int
            or not 0 <= resident_step < GPT2_RESIDENT_DIAGNOSTIC_STEP_COUNT
            or type(payload) is not bytearray
            or len(payload) != GPT2_RESIDENT_DIAGNOSTIC_BATCH_BYTES
        ):
            if type(payload) is bytearray:
                payload[:] = bytes(len(payload))
            raise DeviceRunnerError("invalid resident diagnostic batch")
        self._resident_step = resident_step
        self._payload = payload
        self._released = False

    @property
    def resident_step(self) -> int:
        return self._resident_step

    @property
    def released(self) -> bool:
        return self._released

    def take(self) -> bytearray:
        if self._released:
            raise DeviceRunnerError("resident diagnostic batch is released")
        payload = self._payload
        self._payload = bytearray()
        self._released = True
        return payload

    def abort_wipe(self) -> None:
        self._payload[:] = bytes(len(self._payload))
        self._payload = bytearray()
        self._released = True


class ResidentDiagnosticBatchBundle:
    """One-shot owner for all 15 resident-step diagnostic batches."""

    __slots__ = ("_batches", "_released")

    def __init__(self, batches: list[OwnedResidentDiagnosticBatch]) -> None:
        if (
            type(batches) is not list
            or len(batches) != GPT2_RESIDENT_DIAGNOSTIC_STEP_COUNT
            or any(
                type(batch) is not OwnedResidentDiagnosticBatch
                or batch.resident_step != step
                or batch.released
                for step, batch in enumerate(batches)
            )
        ):
            for batch in batches if type(batches) is list else ():
                if type(batch) is OwnedResidentDiagnosticBatch:
                    batch.abort_wipe()
            raise DeviceRunnerError("invalid full resident diagnostic bundle")
        self._batches = batches
        self._released = False

    @property
    def released(self) -> bool:
        return self._released

    def take(self) -> tuple[bytearray, ...]:
        if self._released:
            raise DeviceRunnerError("resident diagnostic bundle is released")
        payloads: list[bytearray] = []
        try:
            for batch in self._batches:
                payloads.append(batch.take())
        except BaseException:
            for payload in payloads:
                payload[:] = bytes(len(payload))
            for batch in self._batches:
                batch.abort_wipe()
            self._released = True
            raise
        self._batches.clear()
        self._released = True
        return tuple(payloads)

    def abort_wipe(self) -> None:
        for batch in self._batches:
            batch.abort_wipe()
        self._batches.clear()
        self._released = True


class ResidentDiagnosticBatchSession:
    """Own one reusable I118 slab across exactly 15 resident token steps."""

    __slots__ = (
        "_runner", "_slab", "_batches", "_active_step", "_closed",
    )

    _REQUIRED_RUNNER_METHODS = (
        "allocate_resident_diagnostic_slab",
        "begin_resident_diagnostic_step",
        "reserve_resident_diagnostic_destination",
        "materialize_resident_diagnostic_step",
        "release_resident_diagnostic_slab",
    )

    def __init__(self, runner: Any) -> None:
        try:
            valid = all(
                callable(getattr(runner, name))
                for name in self._REQUIRED_RUNNER_METHODS
            )
        except BaseException:
            valid = False
        if not valid:
            raise DeviceRunnerError(
                "runner does not expose the resident diagnostic slab contract"
            )
        self._runner = runner
        self._slab = None
        self._batches: list[OwnedResidentDiagnosticBatch] = []
        self._active_step: int | None = None
        self._closed = False
        try:
            self._slab = runner.allocate_resident_diagnostic_slab()
        except BaseException:
            self._closed = True
            raise

    def _begin(self, runner: Any, resident_step: int) -> None:
        if (
            self._closed
            or runner is not self._runner
            or self._active_step is not None
            or type(resident_step) is not int
            or resident_step != len(self._batches)
            or not 0 <= resident_step < GPT2_RESIDENT_DIAGNOSTIC_STEP_COUNT
        ):
            raise DeviceRunnerError("invalid resident diagnostic session step")
        self._runner.begin_resident_diagnostic_step(
            self._slab, resident_step
        )
        self._active_step = resident_step

    def _reserve(self, layer: int, tap: str) -> Any:
        if self._closed or self._active_step is None:
            raise DeviceRunnerError("resident diagnostic session is not active")
        return self._runner.reserve_resident_diagnostic_destination(
            self._slab, layer, tap
        )

    def _materialize(self) -> None:
        if self._closed or self._active_step is None:
            raise DeviceRunnerError("resident diagnostic session is not active")
        resident_step = self._active_step
        payload = self._runner.materialize_resident_diagnostic_step(self._slab)
        self._active_step = None
        try:
            batch = OwnedResidentDiagnosticBatch(resident_step, payload)
        except BaseException:
            if type(payload) is bytearray:
                payload[:] = bytes(len(payload))
            raise
        try:
            self._batches.append(batch)
        except BaseException:
            batch.abort_wipe()
            raise

    def finish(self) -> ResidentDiagnosticBatchBundle:
        if (
            self._closed
            or self._active_step is not None
            or len(self._batches) != GPT2_RESIDENT_DIAGNOSTIC_STEP_COUNT
        ):
            self.abort()
            raise DeviceRunnerError("resident diagnostic session is incomplete")
        try:
            self._runner.release_resident_diagnostic_slab(self._slab)
        except BaseException:
            self.abort()
            raise
        self._closed = True
        batches = self._batches
        self._batches = []
        return ResidentDiagnosticBatchBundle(batches)

    def abort(self) -> None:
        if self._closed:
            return
        self._closed = True
        for batch in self._batches:
            batch.abort_wipe()
        self._batches.clear()
        try:
            self._runner.release_resident_diagnostic_slab(self._slab)
        except BaseException as release_error:
            raise DeviceRunnerError(
                "resident diagnostic slab abort release failed"
            ) from release_error


class ResidentSingleDiagnosticBatchSession:
    """Own one destination-backed slab for exactly one captured token step."""

    __slots__ = ("_runner", "_slab", "_batch", "_active", "_closed")

    _REQUIRED_RUNNER_METHODS = (
        "allocate_resident_diagnostic_slab",
        "begin_resident_diagnostic_step",
        "reserve_resident_diagnostic_destination",
        "materialize_resident_diagnostic_step",
        "release_resident_diagnostic_slab",
    )

    def __init__(self, runner: Any) -> None:
        try:
            valid = all(
                callable(getattr(runner, name))
                for name in self._REQUIRED_RUNNER_METHODS
            )
        except BaseException:
            valid = False
        if not valid:
            raise DeviceRunnerError(
                "runner does not expose the resident diagnostic slab contract"
            )
        self._runner = runner
        self._slab = None
        self._batch: OwnedResidentDiagnosticBatch | None = None
        self._active = False
        self._closed = False
        try:
            self._slab = runner.allocate_resident_diagnostic_slab()
        except BaseException:
            self._closed = True
            raise

    def _begin(self, runner: Any, resident_step: int) -> None:
        if (
            self._closed
            or runner is not self._runner
            or self._active
            or self._batch is not None
            or type(resident_step) is not int
            or resident_step != 0
        ):
            raise DeviceRunnerError("invalid single diagnostic session step")
        self._runner.begin_resident_diagnostic_step(self._slab, 0)
        self._active = True

    def _reserve(self, layer: int, tap: str) -> Any:
        if self._closed or not self._active:
            raise DeviceRunnerError("single diagnostic session is not active")
        return self._runner.reserve_resident_diagnostic_destination(
            self._slab, layer, tap
        )

    def _materialize(self) -> None:
        if self._closed or not self._active or self._batch is not None:
            raise DeviceRunnerError("single diagnostic session is not active")
        payload = self._runner.materialize_resident_diagnostic_step(self._slab)
        self._active = False
        try:
            self._batch = OwnedResidentDiagnosticBatch(0, payload)
        except BaseException:
            if type(payload) is bytearray:
                payload[:] = bytes(len(payload))
            raise

    def finish(self) -> OwnedResidentDiagnosticBatch:
        if self._closed or self._active or self._batch is None:
            self.abort()
            raise DeviceRunnerError("single diagnostic session is incomplete")
        try:
            self._runner.release_resident_diagnostic_slab(self._slab)
        except BaseException:
            self.abort()
            raise
        self._closed = True
        batch = self._batch
        self._batch = None
        return batch

    def abort(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._batch is not None:
            self._batch.abort_wipe()
            self._batch = None
        try:
            self._runner.release_resident_diagnostic_slab(self._slab)
        except BaseException as release_error:
            raise DeviceRunnerError(
                "single diagnostic slab abort release failed"
            ) from release_error


class OwnedI124TiedWteSelection:
    """One-shot host ownership of mode-531 logits plus its DSP token slot."""

    __slots__ = ("_output", "token_id", "_released")

    def __init__(self, output: np.ndarray, token_id: int) -> None:
        if (
            type(output) is not np.ndarray
            or output.dtype != np.float32
            or output.shape != (1, 50_258)
            or not output.flags.c_contiguous
            or not bool(np.isfinite(output).all())
            or type(token_id) is not int
            or not 0 <= token_id < 50_257
            or output[0, 50_257] != np.float32(token_id)
        ):
            if type(output) is np.ndarray:
                output[...] = np.float32(0.0)
            raise DeviceRunnerError("invalid I124 owned selection output")
        self._output: np.ndarray | None = output
        self.token_id = token_id
        self._released = False

    @property
    def released(self) -> bool:
        return self._released

    def take(self) -> tuple[np.ndarray, int]:
        if self._released or self._output is None:
            self.abort_wipe()
            raise DeviceRunnerError("I124 selection output may be taken once")
        output = self._output
        self._output = None
        self._released = True
        return output, self.token_id

    def abort_wipe(self) -> None:
        if self._output is not None:
            self._output[...] = np.float32(0.0)
            self._output = None
        self._released = True


def _i128_layer_materials(
    handles: list[Any],
    biases: list[np.ndarray],
    pairs: list[tuple[np.ndarray, np.ndarray]],
) -> list[ResidentI128LayerMaterial]:
    def immutable_copy(value: np.ndarray) -> np.ndarray:
        copied = np.array(value, dtype=np.float32, order="C", copy=True)
        copied.flags.writeable = False
        return copied

    result: list[ResidentI128LayerMaterial] = []
    for layer in range(GPT2_LAYER_COUNT):
        weight_offset = 4 * layer
        ln_offset = 2 * layer
        result.append(ResidentI128LayerMaterial(
            c_attn_weight=handles[weight_offset],
            c_attn_bias=immutable_copy(biases[weight_offset]),
            attn_cproj_weight=handles[weight_offset + 1],
            attn_cproj_bias=immutable_copy(biases[weight_offset + 1]),
            c_fc_weight=handles[weight_offset + 2],
            c_fc_bias=immutable_copy(biases[weight_offset + 2]),
            mlp_cproj_weight=handles[weight_offset + 3],
            mlp_cproj_bias=immutable_copy(biases[weight_offset + 3]),
            ln1_gamma=immutable_copy(pairs[ln_offset][0]),
            ln1_beta=immutable_copy(pairs[ln_offset][1]),
            ln2_gamma=immutable_copy(pairs[ln_offset + 1][0]),
            ln2_beta=immutable_copy(pairs[ln_offset + 1][1]),
        ))
    return result


class ResidentGPT2Q8Request:
    """Q8-only public resident owner for one GPT-2 124M token-step request.

    The owner is explicitly constructed and is never selected by a default
    route.  It borrows its runner, stages the canonical 48 projection bundles
    and 25 LayerNorm pairs once, and owns one 12-K plus one 12-V slab arena.
    Instances have single-threaded request semantics; concurrent ``token_step``
    or ``close`` calls are outside this interface's contract.

    A failure after resident graph execution begins poisons the request because
    an already-appended KV row cannot be transactionally rolled back.  Closing
    a poisoned request remains safe and releases its persistent arenas.
    """

    def __init__(
        self,
        runner: Any,
        projections: Mapping[str, GPT2Q8Projection],
        layer_norms: Mapping[str, GPT2LayerNorm],
        *,
        kv_capacity: int,
        layer_norm_epsilon: float = 1.0e-5,
        num_layers: int = GPT2_LAYER_COUNT,
        num_heads: int = GPT2_HEAD_COUNT,
        hidden_size: int = GPT2_HIDDEN_SIZE,
        head_dim: int = GPT2_HEAD_DIM,
        token_embedding: np.ndarray | None = None,
        position_embedding: np.ndarray | None = None,
        use_i128_fused_blocks: bool = False,
        i129_session_model: "ResidentGPT2I129SessionModel | None" = None,
    ) -> None:
        self._runner = runner
        self._closed = False
        self._poisoned = False
        self._owned_arenas: list[Any] = []
        self._owned_arena_ids: set[int] = set()
        self._weights: list[Any] = []
        self._ln_params: list[Any] = []
        self._key_slabs: list[Any] = []
        self._value_slabs: list[Any] = []
        self._embedding_arena: Any | None = None
        self._i128_arenas: Any | None = None
        self._i129_immutable: Any | None = None
        self._i129_state: Any | None = None
        self._i129_session_model = i129_session_model
        self._i129_borrowed = False

        if type(use_i128_fused_blocks) is not bool:
            raise DeviceRunnerError("use_i128_fused_blocks must be an exact bool")
        self._use_i128_fused_blocks = use_i128_fused_blocks
        if i129_session_model is not None and (
            not isinstance(i129_session_model, ResidentGPT2I129SessionModel)
            or not use_i128_fused_blocks
            or token_embedding is not None
            or position_embedding is not None
        ):
            raise DeviceRunnerError(
                "I129 session model requires explicit fused blocks and borrowed embeddings"
            )

        self._validate_geometry(
            num_layers=num_layers,
            num_heads=num_heads,
            hidden_size=hidden_size,
            head_dim=head_dim,
        )
        self._kv_capacity = self._validate_capacity(kv_capacity)
        self._layer_norm_epsilon = self._validate_epsilon(layer_norm_epsilon)
        if use_i128_fused_blocks and (
            self._kv_capacity != i128_plan.I128_KV_CAPACITY
            or self._layer_norm_epsilon != i128_plan.I128_EPS
        ):
            raise DeviceRunnerError(
                "I128 fused blocks require "
                f"kv_capacity={i128_plan.I128_KV_CAPACITY} and epsilon=1e-5"
            )
        ordered_projections = self._validate_projections(projections)
        ordered_layer_norms = self._validate_layer_norms(layer_norms)
        if (token_embedding is None) != (position_embedding is None):
            raise DeviceRunnerError(
                "token_embedding and position_embedding must be provided together"
            )

        handles = [item.packed_weight for item in ordered_projections]
        biases = [item.bias for item in ordered_projections]
        pairs = [(item.gamma, item.beta) for item in ordered_layer_norms]

        try:
            if i129_session_model is not None:
                borrowed = i129_session_model._borrow_request(runner)
                self._i129_borrowed = True
                self._embedding_arena = borrowed[0]
                self._i129_immutable = borrowed[1]
                self._ln_params = [borrowed[2]]
                self._i129_state = borrowed[3]
                self._register_owned_arena(self._i129_state)
            elif token_embedding is not None:
                embedding_arena = runner.resident_embedding_arena(
                    token_embedding, position_embedding
                )
                if (
                    not callable(getattr(embedding_arena, "release", None))
                    or bool(getattr(embedding_arena, "released", True))
                ):
                    raise DeviceRunnerError(
                        "embedding staging returned an invalid live arena"
                    )
                self._embedding_arena = embedding_arena
                self._register_owned_arena(embedding_arena)

            if use_i128_fused_blocks:
                if i129_session_model is None:
                    i128_arenas = runner.resident_i128_block_arenas(
                        _i128_layer_materials(handles, biases, pairs)
                    )
                    if (
                        not callable(getattr(i128_arenas, "release", None))
                        or bool(getattr(i128_arenas, "released", True))
                    ):
                        raise DeviceRunnerError(
                            "I128 staging returned invalid block arenas"
                        )
                    self._i128_arenas = i128_arenas
                    self._register_owned_arena(i128_arenas)
                    final_ln_params = runner.resident_ln_param_arena([pairs[-1]])
                    self._ln_params = self._accept_staged(
                        final_ln_params, expected=1, what="final LayerNorm"
                    )
            else:
                weights = runner.resident_weight_arena(handles, biases)
                self._weights = self._accept_staged(
                    weights, expected=48, what="projection"
                )

                ln_params = runner.resident_ln_param_arena(pairs)
                self._ln_params = self._accept_staged(
                    ln_params, expected=25, what="LayerNorm"
                )
                if len({id(param._arena) for param in self._ln_params}) != 1:
                    raise DeviceRunnerError(
                        "LayerNorm parameters must share exactly one arena"
                    )

                key_slabs = runner.resident_kv_arena(
                    slabs=GPT2_LAYER_COUNT,
                    capacity=self._kv_capacity,
                    row_elems=GPT2_HIDDEN_SIZE,
                )
                self._key_slabs = self._accept_kv_slabs(key_slabs, what="K")

                value_slabs = runner.resident_kv_arena(
                    slabs=GPT2_LAYER_COUNT,
                    capacity=self._kv_capacity,
                    row_elems=GPT2_HIDDEN_SIZE,
                )
                self._value_slabs = self._accept_kv_slabs(value_slabs, what="V")
                if self._key_slabs[0]._arena is self._value_slabs[0]._arena:
                    raise DeviceRunnerError(
                        "K and V KV groups must own distinct arenas"
                    )
        except Exception as staging_error:
            # A completed top-level staging call returns every arena we can own,
            # and those are all rolled back here.  resident_weight_arena cannot
            # expose allocations made before an internal exception, so rollback
            # inside that black-box primitive remains a device_runner TODO.
            cleanup_error = self._release_owned_arenas()
            if self._i129_borrowed:
                i129_session_model._return_request(cleanup_error is None)
                self._i129_borrowed = False
            self._closed = True
            if cleanup_error is not None:
                raise staging_error from cleanup_error
            raise

    @staticmethod
    def _validate_geometry(
        *,
        num_layers: int,
        num_heads: int,
        hidden_size: int,
        head_dim: int,
    ) -> None:
        got = (num_layers, num_heads, hidden_size, head_dim)
        if any(isinstance(value, bool) or not isinstance(value, int) for value in got):
            raise DeviceRunnerError(
                "resident GPT-2 geometry values must be explicit ints"
            )
        expected = (
            GPT2_LAYER_COUNT,
            GPT2_HEAD_COUNT,
            GPT2_HIDDEN_SIZE,
            GPT2_HEAD_DIM,
        )
        if got != expected:
            raise DeviceRunnerError(
                "resident GPT-2 owner requires geometry "
                f"(layers, heads, hidden, head_dim)={expected}, got {got}"
            )
        if num_heads * head_dim != hidden_size:
            raise DeviceRunnerError(
                f"heads*head_dim {num_heads * head_dim} != hidden {hidden_size}"
            )

    @staticmethod
    def _validate_capacity(kv_capacity: Any) -> int:
        if isinstance(kv_capacity, bool) or not isinstance(kv_capacity, int):
            raise DeviceRunnerError(
                f"kv_capacity must be an explicit positive int, got "
                f"{type(kv_capacity).__name__}"
            )
        if kv_capacity <= 0:
            raise DeviceRunnerError(
                f"kv_capacity must be positive, got {kv_capacity}"
            )
        return kv_capacity

    @staticmethod
    def _validate_epsilon(epsilon: Any) -> float:
        if not isinstance(epsilon, float):
            raise DeviceRunnerError(
                "layer_norm_epsilon must be an explicit finite positive float"
            )
        if not math.isfinite(epsilon) or epsilon <= 0.0:
            raise DeviceRunnerError(
                f"layer_norm_epsilon must be finite and positive, got {epsilon}"
            )
        return epsilon

    @staticmethod
    def _validate_projections(
        projections: Mapping[str, GPT2Q8Projection],
    ) -> list[GPT2Q8Projection]:
        if not isinstance(projections, Mapping):
            raise DeviceRunnerError("projections must be a canonical-name mapping")
        got = set(projections)
        expected = set(GPT2_Q8_PROJECTION_ORDER)
        if got != expected:
            raise _inventory_mismatch("projection", got, expected)

        ordered: list[GPT2Q8Projection] = []
        for name in GPT2_Q8_PROJECTION_ORDER:
            item = projections[name]
            if not isinstance(item, GPT2Q8Projection):
                raise DeviceRunnerError(
                    f"{name} must be a GPT2Q8Projection, got "
                    f"{type(item).__name__}"
                )
            handle = item.packed_weight
            if not isinstance(handle, api.PackedWeightHandle):
                raise DeviceRunnerError(
                    f"{name} packed_weight must be a PackedWeightHandle"
                )
            if handle.layout_id != api.LAYOUT_Q8:
                raise DeviceRunnerError(f"{name} requires Q8 packed weights")
            want_k, want_n = _PROJECTION_GEOMETRY[name]
            if any(
                isinstance(value, bool) or not isinstance(value, int)
                for value in (handle.k, handle.n, handle.d)
            ):
                raise DeviceRunnerError(
                    f"{name} packed geometry values must be explicit ints"
                )
            if (handle.k, handle.n) != (want_k, want_n):
                raise DeviceRunnerError(
                    f"{name} packed geometry must be K/N={want_k}/{want_n}, "
                    f"got {handle.k}/{handle.n}"
                )
            if handle.d != want_k // 256:
                raise DeviceRunnerError(
                    f"{name} packed depth must be {want_k // 256}, got {handle.d}"
                )
            handle.validate()
            _require_fp32_vector(
                item.bias, length=want_n, what=f"{name}.bias"
            )
            ordered.append(item)
        return ordered

    @staticmethod
    def _validate_layer_norms(
        layer_norms: Mapping[str, GPT2LayerNorm],
    ) -> list[GPT2LayerNorm]:
        if not isinstance(layer_norms, Mapping):
            raise DeviceRunnerError("layer_norms must be a canonical-name mapping")
        got = set(layer_norms)
        expected = set(GPT2_LAYERNORM_ORDER)
        if got != expected:
            raise _inventory_mismatch("LayerNorm", got, expected)

        ordered: list[GPT2LayerNorm] = []
        for name in GPT2_LAYERNORM_ORDER:
            item = layer_norms[name]
            if not isinstance(item, GPT2LayerNorm):
                raise DeviceRunnerError(
                    f"{name} must be a GPT2LayerNorm, got {type(item).__name__}"
                )
            _require_fp32_vector(
                item.gamma, length=GPT2_HIDDEN_SIZE, what=f"{name}.gamma"
            )
            _require_fp32_vector(
                item.beta, length=GPT2_HIDDEN_SIZE, what=f"{name}.beta"
            )
            ordered.append(item)
        return ordered

    def _accept_staged(
        self, resources: Any, *, expected: int, what: str
    ) -> list[Any]:
        if not isinstance(resources, list):
            raise DeviceRunnerError(
                f"resident {what} staging must return a list"
            )
        self._register_arenas(resources)
        if len(resources) != expected:
            raise DeviceRunnerError(
                f"resident {what} staging returned {len(resources)}, "
                f"expected {expected}"
            )
        return resources

    def _accept_kv_slabs(self, resources: Any, *, what: str) -> list[Any]:
        slabs = self._accept_staged(
            resources, expected=GPT2_LAYER_COUNT, what=f"{what} KV"
        )
        if len({id(slab._arena) for slab in slabs}) != 1:
            raise DeviceRunnerError(
                f"{what} KV slabs must share exactly one arena"
            )
        for index, slab in enumerate(slabs):
            if (
                slab.capacity != self._kv_capacity
                or slab.row_elems != GPT2_HIDDEN_SIZE
                or slab.append_pos != 0
            ):
                raise DeviceRunnerError(
                    f"{what} KV slab {index} has invalid "
                    f"capacity/row_elems/append_pos"
                )
        return slabs

    def _register_arenas(self, resources: list[Any]) -> None:
        for resource in resources:
            arena = resource._arena
            if not callable(arena.release):
                raise DeviceRunnerError(
                    "staged resource arena must expose callable release()"
                )
            self._register_owned_arena(arena)

    def _register_owned_arena(self, arena: Any) -> None:
        if not callable(getattr(arena, "release", None)):
            raise DeviceRunnerError(
                "staged resource arena must expose callable release()"
            )
        identity = id(arena)
        if identity not in self._owned_arena_ids:
            self._owned_arena_ids.add(identity)
            self._owned_arenas.append(arena)

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def poisoned(self) -> bool:
        return self._poisoned

    def _preflight_empty_kv(self) -> None:
        positions: list[int] = []
        for label, slabs in (
            ("K", self._key_slabs),
            ("V", self._value_slabs),
        ):
            for layer, slab in enumerate(slabs):
                position = slab.append_pos
                if isinstance(position, bool) or not isinstance(position, int):
                    raise DeviceRunnerError(
                        f"{label} KV append_pos at layer {layer} must be an "
                        f"explicit int, got {type(position).__name__}"
                    )
                positions.append(position)
        if any(position != 0 for position in positions):
            raise DeviceRunnerError(
                "experimental canonical-prefix KV seed requires all 24 "
                f"slabs to be empty, got append_pos values {positions}"
            )

    def _snapshot_experimental_canonical_prefix_kv(
        self,
        *,
        key_cache: Any,
        value_cache: Any,
    ) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...], int]:
        caches = (("key_cache", key_cache), ("value_cache", value_cache))
        for name, cache in caches:
            if type(cache) is not tuple or len(cache) != GPT2_LAYER_COUNT:
                raise DeviceRunnerError(
                    f"{name} must be an exact tuple of "
                    f"{GPT2_LAYER_COUNT} canonical layers"
                )

        prompt_length: int | None = None
        snapshots: list[tuple[np.ndarray, ...]] = []
        for name, cache in caches:
            rows_by_layer: list[np.ndarray] = []
            for layer, value in enumerate(cache):
                path = f"{name}[{layer}]"
                if type(value) is not np.ndarray:
                    raise DeviceRunnerError(
                        f"{path} must be an explicit numpy.ndarray"
                    )
                if value.dtype != np.float32:
                    raise DeviceRunnerError(
                        f"{path} must have dtype float32, got {value.dtype}"
                    )
                if value.ndim != 4:
                    raise DeviceRunnerError(
                        f"{path} must have rank 4, got shape {value.shape}"
                    )
                layer_length = value.shape[2]
                expected_shape = (
                    1,
                    GPT2_HEAD_COUNT,
                    layer_length,
                    GPT2_HEAD_DIM,
                )
                if value.shape != expected_shape:
                    raise DeviceRunnerError(
                        f"{path} must have canonical shape "
                        f"[1, {GPT2_HEAD_COUNT}, M, {GPT2_HEAD_DIM}], "
                        f"got {value.shape}"
                    )
                if layer_length <= 0:
                    raise DeviceRunnerError(
                        f"{path} prompt length M must be positive"
                    )
                if prompt_length is None:
                    prompt_length = layer_length
                elif layer_length != prompt_length:
                    raise DeviceRunnerError(
                        "experimental canonical-prefix KV layers must have "
                        f"one prompt length M, got {prompt_length} and "
                        f"{layer_length}"
                    )
                if not value.flags.c_contiguous:
                    raise DeviceRunnerError(f"{path} must be C-contiguous")
                if not bool(
                    np.logical_and.reduce(
                        np.isfinite(value).reshape(-1), initial=True
                    )
                ):
                    raise DeviceRunnerError(
                        f"{path} must contain only finite values"
                    )
                rows = np.array(
                    value.transpose(0, 2, 1, 3),
                    dtype=np.float32,
                    order="C",
                    copy=True,
                ).reshape(layer_length, GPT2_HIDDEN_SIZE)
                if np.shares_memory(rows, value):
                    raise DeviceRunnerError(
                        f"{path} snapshot unexpectedly aliases its source"
                    )
                rows_by_layer.append(rows)
            snapshots.append(tuple(rows_by_layer))

        if prompt_length is None:
            raise DeviceRunnerError(
                "experimental canonical-prefix KV prompt length is missing"
            )
        if prompt_length > self._kv_capacity:
            raise DeviceRunnerError(
                "experimental canonical-prefix KV prompt length exceeds "
                f"capacity: M={prompt_length}, capacity={self._kv_capacity}"
            )
        return snapshots[0], snapshots[1], prompt_length

    def seed_experimental_canonical_prefix_kv(
        self,
        *,
        key_cache: Any,
        value_cache: Any,
    ) -> None:
        """Copy one canonical fp32 prefix into this empty request's KV owner.

        Canonical layers have layout ``[1, heads, M, head_dim]``.  Each is
        snapshotted before the first runner call and transformed into slab rows
        satisfying ``row[p, h * head_dim + d] == cache[0, h, p, d]``.
        """
        if self._closed:
            raise DeviceRunnerError("resident GPT-2 request is closed")
        if self._poisoned:
            raise DeviceRunnerError("resident GPT-2 request is poisoned")
        if self._i128_arenas is not None or self._i129_state is not None:
            raise DeviceRunnerError(
                "I128 fused blocks do not support host canonical-prefix KV seeding"
            )
        self._preflight_empty_kv()
        key_rows, value_rows, prompt_length = (
            self._snapshot_experimental_canonical_prefix_kv(
                key_cache=key_cache,
                value_cache=value_cache,
            )
        )

        runner = self._runner
        live_prefix: Any = None
        transfer_started = False
        try:
            transfer_started = True
            for position in range(prompt_length):
                for layer in range(GPT2_LAYER_COUNT):
                    for slab, rows in (
                        (self._key_slabs[layer], key_rows[layer]),
                        (self._value_slabs[layer], value_rows[layer]),
                    ):
                        live_prefix = runner.resident_kv_append_read(
                            slab,
                            rows[position],
                        )
                        live_prefix.release()
                        live_prefix = None
            positions = [
                slab.append_pos
                for slabs in (self._key_slabs, self._value_slabs)
                for slab in slabs
            ]
            if positions != [prompt_length] * (2 * GPT2_LAYER_COUNT):
                raise DeviceRunnerError(
                    "experimental canonical-prefix KV transfer finished with "
                    f"invalid append_pos values {positions}"
                )
        except BaseException as transfer_error:
            if transfer_started:
                self._poisoned = True
            cleanup_error: BaseException | None = None
            if live_prefix is not None:
                try:
                    if not live_prefix.released:
                        live_prefix.release()
                except BaseException as error:
                    cleanup_error = error
            if cleanup_error is not None:
                raise transfer_error from cleanup_error
            raise

    def _preflight_kv_position(self) -> int:
        if self._i128_arenas is not None or self._i129_state is not None:
            state_owner = self._i128_arenas or self._i129_state
            positions = list(state_owner._committed_lengths)
            if (
                len(positions) != GPT2_LAYER_COUNT
                or any(type(value) is not int for value in positions)
                or len(set(positions)) != 1
            ):
                raise DeviceRunnerError(
                    f"I128 committed mirrors are inconsistent: {positions}"
                )
            position = positions[0]
            if not 0 <= position < self._kv_capacity:
                raise DeviceRunnerError(
                    f"I128 KV capacity exhausted: position={position}, "
                    f"capacity={self._kv_capacity}"
                )
            return position
        positions: list[int] = []
        for label, slabs in (
            ("K", self._key_slabs),
            ("V", self._value_slabs),
        ):
            for layer, slab in enumerate(slabs):
                position = slab.append_pos
                if isinstance(position, bool) or not isinstance(position, int):
                    raise DeviceRunnerError(
                        f"{label} KV append_pos at layer {layer} must be an "
                        f"explicit int, got {type(position).__name__}"
                    )
                if position < 0:
                    raise DeviceRunnerError(
                        f"{label} KV append_pos at layer {layer} is negative: "
                        f"{position}"
                    )
                if position >= slab.capacity:
                    raise DeviceRunnerError(
                        f"{label} KV capacity exhausted at layer {layer}: "
                        f"append_pos={position}, capacity={slab.capacity}"
                    )
                positions.append(position)
        if len(set(positions)) != 1:
            raise DeviceRunnerError(
                f"K/V KV append_pos values are inconsistent: {positions}"
            )
        return positions[0]

    @staticmethod
    def _validate_hidden_ingress(hidden_ingress: Any) -> None:
        if not isinstance(hidden_ingress, np.ndarray):
            raise DeviceRunnerError(
                "hidden_ingress must be an explicit numpy.ndarray; implicit "
                "conversion is not allowed"
            )
        if hidden_ingress.dtype != np.float32:
            raise DeviceRunnerError(
                f"hidden_ingress must have dtype float32, got "
                f"{hidden_ingress.dtype}"
            )
        if hidden_ingress.shape != (1, GPT2_HIDDEN_SIZE):
            raise DeviceRunnerError(
                f"hidden_ingress must have shape (1, {GPT2_HIDDEN_SIZE}), got "
                f"{hidden_ingress.shape}"
            )
        if not hidden_ingress.flags.c_contiguous:
            raise DeviceRunnerError("hidden_ingress must be C-contiguous")
        if not bool(
            np.logical_and.reduce(
                np.isfinite(hidden_ingress).reshape(-1), initial=True
            )
        ):
            raise DeviceRunnerError(
                "hidden_ingress must contain only finite values"
            )

    @staticmethod
    def _validate_terminal_hidden(value: Any) -> None:
        if not isinstance(value, np.ndarray):
            raise DeviceRunnerError(
                "terminal final hidden must be an explicit numpy.ndarray; "
                "implicit conversion is not allowed"
            )
        if value.dtype != np.float32:
            raise DeviceRunnerError(
                f"terminal final hidden must have dtype float32, got {value.dtype}"
            )
        if value.shape != (1, GPT2_HIDDEN_SIZE):
            raise DeviceRunnerError(
                "terminal final hidden must have shape "
                f"(1, {GPT2_HIDDEN_SIZE}), got {value.shape}"
            )
        if not value.flags.c_contiguous:
            raise DeviceRunnerError(
                "terminal final hidden must be C-contiguous"
            )
        if not bool(
            np.logical_and.reduce(np.isfinite(value).reshape(-1), initial=True)
        ):
            raise DeviceRunnerError(
                "terminal final hidden must contain only finite values"
            )

    @staticmethod
    def _capture_diagnostic_boundary(
        collector: object,
        runner: object,
        handle: object,
        layer: int,
        tap: str,
    ) -> None:
        try:
            result = collector.capture(  # type: ignore[attr-defined]
                runner,
                handle,
                layer,
                tap,
            )
        except BaseException as capture_error:
            raise DeviceRunnerError(
                "diagnostic collector capture failed"
            ) from capture_error
        if result is not None:
            raise DeviceRunnerError(
                "diagnostic collector capture must return None"
            )
        return None

    @staticmethod
    def _capture_diagnostic_pre_ln(
        collector: object,
        runner: object,
        ingress_handle: object,
        ln_params: object,
    ) -> None:
        try:
            result = collector.capture_pre_ln(  # type: ignore[attr-defined]
                runner,
                ingress_handle,
                ln_params,
            )
        except BaseException as capture_error:
            raise DeviceRunnerError(
                "diagnostic collector pre-LayerNorm capture failed"
            ) from capture_error
        if result is not None:
            raise DeviceRunnerError(
                "diagnostic collector pre-LayerNorm capture must return None"
            )

    def token_step(self, hidden_ingress: np.ndarray) -> np.ndarray:
        """Run one resident M=1 transformer-core step and materialize its end."""
        terminal, package, selection = self._token_step_impl(hidden_ingress, None)
        if package is not None or selection is not None:
            raise DeviceRunnerError(
                "legacy resident GPT-2 token step produced a diagnostic package"
            )
        return terminal

    def token_step_with_diagnostic(
        self,
        hidden_ingress: np.ndarray,
        collector: object,
    ) -> tuple[np.ndarray, Any]:
        """Run one token step with an opt-in diagnostic collector."""
        try:
            if not all(
                callable(getattr(collector, name))
                for name in ("capture_pre_ln", "capture", "finalize", "abort")
            ):
                raise RuntimeError
        except BaseException:
            raise DeviceRunnerError(
                "diagnostic collector must expose callable pre-LN capture, "
                "capture, finalize, and abort"
            ) from None
        terminal, package, selection = self._token_step_impl(
            hidden_ingress,
            collector,
        )
        if selection is not None:
            selection.abort_wipe()
            raise DeviceRunnerError("legacy diagnostic step produced I124 selection")
        return terminal, package

    def token_step_with_numeric_batch(
        self,
        hidden_ingress: np.ndarray,
        session: (
            ResidentDiagnosticBatchSession
            | ResidentSingleDiagnosticBatchSession
        ),
        *,
        resident_step: int,
    ) -> np.ndarray:
        """Run one step with A/B/C written directly into the shared slab."""
        if type(session) not in (
            ResidentDiagnosticBatchSession,
            ResidentSingleDiagnosticBatchSession,
        ):
            raise DeviceRunnerError(
                "numeric batch session must have an exact production type"
            )
        terminal, package, selection = self._token_step_impl(
            hidden_ingress,
            None,
            numeric_batch_session=session,
            resident_step=resident_step,
        )
        if package is not None or selection is not None:
            raise DeviceRunnerError(
                "numeric batch token step produced a legacy diagnostic package"
            )
        return terminal

    def token_step_discard_terminal(
        self,
        hidden_ingress: np.ndarray,
    ) -> None:
        """Advance the same resident graph and KV without terminal D2H."""

        terminal, package, selection = self._token_step_impl(
            hidden_ingress,
            None,
            discard_terminal=True,
        )
        if terminal is not None or package is not None or selection is not None:
            raise DeviceRunnerError(
                "discard terminal step unexpectedly produced host output"
            )

    def token_step_from_ids(self, token_id: int, position: int) -> np.ndarray:
        """Run one step whose 768-wide ingress is produced by DSP mode 530."""
        terminal, package, selection = self._token_step_impl(
            None, None, token_id=token_id, position=position
        )
        if package is not None or terminal is None or selection is not None:
            raise DeviceRunnerError("ID token step produced an invalid result")
        return terminal

    def token_step_from_ids_with_numeric_batch(
        self,
        token_id: int,
        position: int,
        session: (
            ResidentDiagnosticBatchSession
            | ResidentSingleDiagnosticBatchSession
        ),
        *,
        resident_step: int,
    ) -> np.ndarray:
        """Mode-530 ingress plus the existing destination-backed numeric slab."""
        if type(session) not in (
            ResidentDiagnosticBatchSession,
            ResidentSingleDiagnosticBatchSession,
        ):
            raise DeviceRunnerError(
                "numeric batch session must have an exact production type"
            )
        terminal, package, selection = self._token_step_impl(
            None,
            None,
            token_id=token_id,
            position=position,
            numeric_batch_session=session,
            resident_step=resident_step,
        )
        if package is not None or terminal is None or selection is not None:
            raise DeviceRunnerError("ID numeric token step produced an invalid result")
        return terminal

    def token_step_from_ids_with_numeric_batch_and_i124_selection(
        self,
        token_id: int,
        position: int,
        session: (
            ResidentDiagnosticBatchSession
            | ResidentSingleDiagnosticBatchSession
        ),
        *,
        resident_step: int,
    ) -> tuple[np.ndarray, OwnedI124TiedWteSelection]:
        """Run mode 531 before terminal D2H and retain its full logits."""

        if type(session) not in (
            ResidentDiagnosticBatchSession,
            ResidentSingleDiagnosticBatchSession,
        ):
            raise DeviceRunnerError(
                "numeric batch session must have an exact production type"
            )
        terminal, package, selection = self._token_step_impl(
            None,
            None,
            token_id=token_id,
            position=position,
            numeric_batch_session=session,
            resident_step=resident_step,
            select_with_tied_wte=True,
        )
        if package is not None or terminal is None or selection is None:
            if selection is not None:
                selection.abort_wipe()
            if terminal is not None:
                terminal[...] = np.float32(0.0)
            raise DeviceRunnerError("I124 selection token step produced invalid output")
        return terminal, selection

    def token_step_from_ids_discard_terminal(
        self, token_id: int, position: int
    ) -> None:
        """Advance mode-530 ingress graph and KV without terminal D2H."""
        terminal, package, selection = self._token_step_impl(
            None,
            None,
            token_id=token_id,
            position=position,
            discard_terminal=True,
        )
        if terminal is not None or package is not None or selection is not None:
            raise DeviceRunnerError(
                "ID discard terminal step unexpectedly produced host output"
            )

    def token_step_from_ids_select_token(
        self, token_id: int, position: int
    ) -> int:
        """Run one complete resident token step and D2H only its int32 token.

        This production path uses mode 530 for scalar-ID ingress and mode 532
        for tied-WTE greedy selection.  It never invokes diagnostic mode 531,
        never allocates or materializes full logits, and never materializes the
        terminal hidden state.
        """

        terminal, package, selection = self._token_step_impl(
            None,
            None,
            token_id=token_id,
            position=position,
            select_token_only=True,
        )
        if (
            terminal is not None
            or package is not None
            or type(selection) is not int
            or not 0 <= selection < 50_257
        ):
            self._poisoned = True
            raise DeviceRunnerError(
                "token-only ID step produced an invalid scalar result"
            )
        return selection

    def _token_step_i128(
        self,
        hidden_ingress: np.ndarray | None,
        *,
        token_id: int | None,
        position: int | None,
        kv_position: int,
        discard_terminal: bool,
        select_with_tied_wte: bool,
        select_token_only: bool,
    ) -> tuple[
        np.ndarray | None,
        None,
        OwnedI124TiedWteSelection | int | None,
    ]:
        """Run the explicit I128 route: exactly twelve fused block invokes."""

        runner = self._runner
        temporaries = _TokenTemporaries()
        selection_owner: OwnedI124TiedWteSelection | None = None
        try:
            if token_id is not None:
                cur = temporaries.add(
                    runner.resident_embedding_lookup_add(
                        self._embedding_arena, token_id, position
                    )
                )
            else:
                cur = temporaries.add(
                    runner.resident_fp32_from_host(hidden_ingress)
                )
            for layer in range(GPT2_LAYER_COUNT):
                if self._i129_state is None:
                    produced = runner.resident_i128_block_q8_m1(
                        self._i128_arenas, layer, kv_position, cur
                    )
                else:
                    produced = runner.resident_i129_block_q8_m1(
                        self._i129_immutable,
                        self._i129_state,
                        layer,
                        kv_position,
                        cur,
                    )
                next_hidden = temporaries.add(produced)
                temporaries.release(cur)
                cur = next_hidden

            final_ln = temporaries.add(
                runner.resident_layernorm(
                    cur,
                    self._ln_params[0],
                    eps=self._layer_norm_epsilon,
                )
            )
            selection_resident = None
            if select_with_tied_wte:
                selection_resident = temporaries.add(
                    runner.resident_tied_wte_lm_head_argmax(
                        final_ln, self._embedding_arena
                    )
                )
            elif select_token_only:
                selection_resident = temporaries.add(
                    runner.resident_tied_wte_token_argmax(
                        final_ln, self._embedding_arena
                    )
                )
            if discard_terminal:
                temporaries.release(final_ln)
                temporaries.release(cur)
                cleanup_error = temporaries.release_all()
                if cleanup_error is not None:
                    raise cleanup_error
                return None, None, None
            if selection_resident is not None:
                if select_token_only:
                    selected_token = runner.materialize_resident_token_i32(
                        selection_resident, release=True
                    )
                    temporaries.release(selection_resident)
                    temporaries.release(final_ln)
                    temporaries.release(cur)
                    cleanup_error = temporaries.release_all()
                    if cleanup_error is not None:
                        raise cleanup_error
                    if type(selected_token) is not int or not (
                        0 <= selected_token < 50_257
                    ):
                        raise DeviceRunnerError(
                            "mode-532 materializer returned an invalid token"
                        )
                    return None, None, selected_token
                selection_output, selected_token = (
                    runner.materialize_resident_tied_wte_selection(
                        selection_resident, release=True
                    )
                )
                temporaries.release(selection_resident)
                selection_owner = OwnedI124TiedWteSelection(
                    selection_output, selected_token
                )
            terminal = runner.materialize_resident_fp32(final_ln, release=True)
            temporaries.release(final_ln)
            temporaries.release(cur)
            self._validate_terminal_hidden(terminal)
            cleanup_error = temporaries.release_all()
            if cleanup_error is not None:
                raise cleanup_error
            return terminal, None, selection_owner
        except Exception as graph_error:
            self._poisoned = True
            if selection_owner is not None:
                selection_owner.abort_wipe()
            cleanup_error = temporaries.release_all()
            if cleanup_error is not None:
                raise graph_error from cleanup_error
            raise

    def _token_step_impl(
        self,
        hidden_ingress: np.ndarray | None,
        diagnostic_collector: object | None,
        *,
        token_id: int | None = None,
        position: int | None = None,
        numeric_batch_session: (
            ResidentDiagnosticBatchSession
            | ResidentSingleDiagnosticBatchSession
            | None
        ) = None,
        resident_step: int | None = None,
        discard_terminal: bool = False,
        select_with_tied_wte: bool = False,
        select_token_only: bool = False,
    ) -> tuple[
        np.ndarray | None,
        Any | None,
        OwnedI124TiedWteSelection | int | None,
    ]:
        if self._closed:
            raise DeviceRunnerError("resident GPT-2 request is closed")
        if self._poisoned:
            raise DeviceRunnerError("resident GPT-2 request is poisoned")
        kv_position = self._preflight_kv_position()
        uses_ids = token_id is not None or position is not None
        if uses_ids:
            if hidden_ingress is not None:
                raise DeviceRunnerError(
                    "token step accepts either hidden ingress or scalar ids, not both"
                )
            if self._embedding_arena is None:
                raise DeviceRunnerError(
                    "scalar-id token step requires staged resident embeddings"
                )
            if type(token_id) is not int or not 0 <= token_id < 50257:
                raise DeviceRunnerError(
                    f"token_id must be an exact int in [0, 50257), got {token_id!r}"
                )
            if type(position) is not int or not 0 <= position < 1024:
                raise DeviceRunnerError(
                    f"position must be an exact int in [0, 1024), got {position!r}"
                )
            if position != kv_position:
                raise DeviceRunnerError(
                    f"position {position} does not equal KV append position "
                    f"{kv_position}"
                )
        else:
            self._validate_hidden_ingress(hidden_ingress)
        if (
            type(discard_terminal) is not bool
            or type(select_with_tied_wte) is not bool
            or type(select_token_only) is not bool
            or (select_with_tied_wte and select_token_only)
            or (
                select_with_tied_wte
                and (not uses_ids or self._embedding_arena is None)
            )
            or (
                select_token_only
                and (
                    not uses_ids
                    or self._embedding_arena is None
                    or diagnostic_collector is not None
                    or numeric_batch_session is not None
                    or resident_step is not None
                    or discard_terminal
                )
            )
            or (
                discard_terminal
                and (
                    diagnostic_collector is not None
                    or numeric_batch_session is not None
                    or resident_step is not None
                    or select_with_tied_wte
                )
            )
        ):
            raise DeviceRunnerError(
                "discard terminal step forbids diagnostic capture"
            )

        if self._i128_arenas is not None or self._i129_state is not None:
            if (
                diagnostic_collector is not None
                or numeric_batch_session is not None
                or resident_step is not None
            ):
                raise DeviceRunnerError(
                    "I128 fused blocks do not support diagnostic/numeric capture"
                )
            return self._token_step_i128(
                hidden_ingress,
                token_id=token_id,
                position=position,
                kv_position=kv_position,
                discard_terminal=discard_terminal,
                select_with_tied_wte=select_with_tied_wte,
                select_token_only=select_token_only,
            )

        runner = self._runner
        temporaries = _TokenTemporaries()
        selection_owner: OwnedI124TiedWteSelection | None = None
        try:
            if numeric_batch_session is not None:
                if diagnostic_collector is not None:
                    raise DeviceRunnerError(
                        "legacy and numeric diagnostics are mutually exclusive"
                    )
                if type(resident_step) is not int:
                    raise DeviceRunnerError(
                        "numeric diagnostic resident_step must be an exact int"
                    )
                numeric_batch_session._begin(runner, resident_step)
            elif resident_step is not None:
                raise DeviceRunnerError(
                    "resident_step requires a numeric batch session"
                )
            if uses_ids:
                cur = temporaries.add(
                    runner.resident_embedding_lookup_add(
                        self._embedding_arena, token_id, position
                    )
                )
            else:
                cur = temporaries.add(
                    runner.resident_fp32_from_host(hidden_ingress)
                )
            if diagnostic_collector is not None:
                self._capture_diagnostic_pre_ln(
                    diagnostic_collector,
                    runner,
                    cur,
                    self._ln_params[0],
                )
            for layer in range(GPT2_LAYER_COUNT):
                weight_offset = 4 * layer
                ln_offset = 2 * layer
                w_c_attn = self._weights[weight_offset]
                w_attn_cproj = self._weights[weight_offset + 1]
                w_c_fc = self._weights[weight_offset + 2]
                w_mlp_cproj = self._weights[weight_offset + 3]

                ln1_destination = (
                    None
                    if numeric_batch_session is None
                    else temporaries.add(
                        numeric_batch_session._reserve(layer, "A")
                    )
                )
                if ln1_destination is None:
                    ln1 = temporaries.add(
                        runner.resident_layernorm(
                            cur,
                            self._ln_params[ln_offset],
                            eps=self._layer_norm_epsilon,
                        )
                    )
                else:
                    produced_ln1 = runner.resident_layernorm(
                        cur,
                        self._ln_params[ln_offset],
                        eps=self._layer_norm_epsilon,
                        output_destination=ln1_destination,
                    )
                    if produced_ln1 is not ln1_destination:
                        temporaries.add(produced_ln1)
                        raise DeviceRunnerError(
                            "resident LayerNorm did not return its diagnostic "
                            "destination"
                        )
                    ln1 = ln1_destination
                if diagnostic_collector is not None:
                    self._capture_diagnostic_boundary(
                        diagnostic_collector,
                        runner,
                        ln1,
                        layer,
                        "A",
                    )
                ln1_envelope = temporaries.add(
                    runner.resident_ln_requant(ln1)
                )
                qkv_pre_bias = temporaries.add(
                    runner.resident_c_attn(ln1_envelope, w_c_attn)
                )
                qkv = temporaries.add(
                    runner.resident_bias_add_resident(
                        qkv_pre_bias, w_c_attn
                    )
                )
                query = temporaries.add(
                    runner.resident_slice(qkv, 0, GPT2_HIDDEN_SIZE)
                )
                key_row = temporaries.add(
                    runner.resident_slice(
                        qkv, GPT2_HIDDEN_SIZE, GPT2_HIDDEN_SIZE
                    )
                )
                value_row = temporaries.add(
                    runner.resident_slice(
                        qkv, 2 * GPT2_HIDDEN_SIZE, GPT2_HIDDEN_SIZE
                    )
                )
                key_read = temporaries.add(
                    runner.resident_kv_append_resident(
                        self._key_slabs[layer], key_row
                    )
                )
                value_read = temporaries.add(
                    runner.resident_kv_append_resident(
                        self._value_slabs[layer], value_row
                    )
                )
                scores = temporaries.add(
                    runner.resident_qk_scaled(
                        query,
                        key_read,
                        heads=GPT2_HEAD_COUNT,
                        head_dim=GPT2_HEAD_DIM,
                        scale=1.0 / math.sqrt(GPT2_HEAD_DIM),
                    )
                )
                probabilities = temporaries.add(
                    runner.resident_softmax_causal(scores)
                )
                context = temporaries.add(
                    runner.resident_v_aggregate(
                        probabilities,
                        value_read,
                        heads=GPT2_HEAD_COUNT,
                        head_dim=GPT2_HEAD_DIM,
                    )
                )
                context_envelope = temporaries.add(
                    runner.resident_ctx_requant(context)
                )
                attn_pre_bias = temporaries.add(
                    runner.resident_attn_cproj(
                        context_envelope, w_attn_cproj
                    )
                )
                attn_out = temporaries.add(
                    runner.resident_bias_add_resident(
                        attn_pre_bias, w_attn_cproj
                    )
                )
                residual1_destination = (
                    None
                    if numeric_batch_session is None
                    else temporaries.add(
                        numeric_batch_session._reserve(layer, "B")
                    )
                )
                if residual1_destination is None:
                    residual1 = temporaries.add(
                        runner.resident_residual_add(attn_out, cur)
                    )
                else:
                    produced_residual1 = runner.resident_residual_add(
                        attn_out,
                        cur,
                        output_destination=residual1_destination,
                    )
                    if produced_residual1 is not residual1_destination:
                        temporaries.add(produced_residual1)
                        raise DeviceRunnerError(
                            "first residual add did not return its diagnostic "
                            "destination"
                        )
                    residual1 = residual1_destination
                if diagnostic_collector is not None:
                    self._capture_diagnostic_boundary(
                        diagnostic_collector,
                        runner,
                        residual1,
                        layer,
                        "B",
                    )
                ln2 = temporaries.add(
                    runner.resident_layernorm(
                        residual1,
                        self._ln_params[ln_offset + 1],
                        eps=self._layer_norm_epsilon,
                    )
                )
                ln2_envelope = temporaries.add(
                    runner.resident_ln_requant(ln2)
                )
                fc_pre_bias = temporaries.add(
                    runner.resident_projection(ln2_envelope, w_c_fc)
                )
                fc = temporaries.add(
                    runner.resident_bias_add_resident(fc_pre_bias, w_c_fc)
                )
                gelu = temporaries.add(runner.resident_gelu(fc))
                gelu_envelope = temporaries.add(
                    runner.resident_requant(gelu)
                )
                mlp_pre_bias = temporaries.add(
                    runner.resident_cproj(gelu_envelope, w_mlp_cproj)
                )
                mlp_out = temporaries.add(
                    runner.resident_bias_add_resident(
                        mlp_pre_bias, w_mlp_cproj
                    )
                )
                next_hidden_destination = (
                    None
                    if numeric_batch_session is None
                    else temporaries.add(
                        numeric_batch_session._reserve(layer, "C")
                    )
                )
                if next_hidden_destination is None:
                    next_hidden = temporaries.add(
                        runner.resident_residual_add(mlp_out, residual1)
                    )
                else:
                    produced_next_hidden = runner.resident_residual_add(
                        mlp_out,
                        residual1,
                        output_destination=next_hidden_destination,
                    )
                    if produced_next_hidden is not next_hidden_destination:
                        temporaries.add(produced_next_hidden)
                        raise DeviceRunnerError(
                            "second residual add did not return its diagnostic "
                            "destination"
                        )
                    next_hidden = next_hidden_destination
                if diagnostic_collector is not None:
                    self._capture_diagnostic_boundary(
                        diagnostic_collector,
                        runner,
                        next_hidden,
                        layer,
                        "C",
                    )

                for consumed in (
                    ln1,
                    ln1_envelope,
                    qkv_pre_bias,
                    qkv,
                    query,
                    key_row,
                    value_row,
                    key_read,
                    value_read,
                    scores,
                    probabilities,
                    context,
                    context_envelope,
                    attn_pre_bias,
                    attn_out,
                    ln2,
                    ln2_envelope,
                    fc_pre_bias,
                    fc,
                    gelu,
                    gelu_envelope,
                    mlp_pre_bias,
                    mlp_out,
                    cur,
                    residual1,
                ):
                    temporaries.release(consumed)
                cur = next_hidden

            final_ln = temporaries.add(
                runner.resident_layernorm(
                    cur,
                    self._ln_params[-1],
                    eps=self._layer_norm_epsilon,
                )
            )
            selection_resident = None
            if select_with_tied_wte:
                selection_resident = temporaries.add(
                    runner.resident_tied_wte_lm_head_argmax(
                        final_ln, self._embedding_arena
                    )
                )
            elif select_token_only:
                selection_resident = temporaries.add(
                    runner.resident_tied_wte_token_argmax(
                        final_ln, self._embedding_arena
                    )
                )
            if discard_terminal:
                temporaries.release(final_ln)
                temporaries.release(cur)
                cleanup_error = temporaries.release_all()
                if cleanup_error is not None:
                    raise cleanup_error
                return None, None, None
            if numeric_batch_session is not None:
                # The last C destination remains ``cur`` until final-LN has
                # consumed it.  Release it before the slab's sole step D2H so
                # I118 can prove no diagnostic destination view remains live.
                temporaries.release(cur)
                numeric_batch_session._materialize()
            if selection_resident is not None:
                if select_token_only:
                    selected_token = runner.materialize_resident_token_i32(
                        selection_resident, release=True
                    )
                    temporaries.release(selection_resident)
                    temporaries.release(final_ln)
                    temporaries.release(cur)
                    cleanup_error = temporaries.release_all()
                    if cleanup_error is not None:
                        raise cleanup_error
                    if type(selected_token) is not int or not (
                        0 <= selected_token < 50_257
                    ):
                        raise DeviceRunnerError(
                            "mode-532 materializer returned an invalid token"
                        )
                    return None, None, selected_token
                selection_output, selected_token = (
                    runner.materialize_resident_tied_wte_selection(
                        selection_resident, release=True
                    )
                )
                temporaries.release(selection_resident)
                selection_owner = OwnedI124TiedWteSelection(
                    selection_output, selected_token
                )
            terminal = runner.materialize_resident_fp32(
                final_ln, release=True
            )
            temporaries.release(final_ln)
            temporaries.release(cur)
            self._validate_terminal_hidden(terminal)
            cleanup_error = temporaries.release_all()
            if cleanup_error is not None:
                raise cleanup_error
            package = None
            if diagnostic_collector is not None:
                try:
                    finalize = diagnostic_collector.finalize  # type: ignore[attr-defined]
                    package = finalize(terminal)
                except BaseException as finalize_error:
                    raise DeviceRunnerError(
                        "diagnostic collector finalize failed"
                    ) from finalize_error
                if package is None:
                    raise DeviceRunnerError(
                        "diagnostic collector finalize must return a package"
                    )
            return terminal, package, selection_owner
        except Exception as graph_error:
            self._poisoned = True
            if selection_owner is not None:
                selection_owner.abort_wipe()
            cleanup_error = temporaries.release_all()
            abort_error: BaseException | None = None
            if diagnostic_collector is not None:
                try:
                    abort_result = (  # type: ignore[attr-defined]
                        diagnostic_collector.abort()
                    )
                    if abort_result is not None:
                        abort_error = DeviceRunnerError(
                            "diagnostic collector abort must return None"
                        )
                except BaseException as error:
                    abort_error = error
            if numeric_batch_session is not None:
                try:
                    numeric_batch_session.abort()
                except BaseException as error:
                    if abort_error is None:
                        abort_error = error
            if cleanup_error is not None:
                raise graph_error from cleanup_error
            if abort_error is not None:
                raise graph_error from abort_error
            raise

    def _release_owned_arenas(self) -> Exception | None:
        first_error: Exception | None = None
        for arena in reversed(self._owned_arenas):
            try:
                arena.release()
            except Exception as error:
                if first_error is None:
                    first_error = error
        self._owned_arenas.clear()
        self._owned_arena_ids.clear()
        return first_error

    def close(self) -> None:
        """Release every owned arena once; never close the borrowed runner."""
        if self._closed:
            return
        self._closed = True
        error = self._release_owned_arenas()
        if self._i129_borrowed:
            try:
                self._i129_session_model._return_request(error is None)
                self._i129_borrowed = False
            except Exception as owner_error:
                if error is None:
                    error = owner_error
        if error is not None:
            raise error

    def __enter__(self) -> "ResidentGPT2Q8Request":
        if self._closed:
            raise DeviceRunnerError("resident GPT-2 request is closed")
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class ResidentGPT2I129SessionModel:
    """Explicit session owner for immutable I128 model residency.

    WTE/WPE, twelve block bundles, and final-LayerNorm parameters live for the
    owner's lifetime.  Exactly one request may borrow them at once; that request
    owns only its mutable state arena.
    """

    def __init__(
        self,
        runner: Any,
        projections: Mapping[str, GPT2Q8Projection],
        layer_norms: Mapping[str, GPT2LayerNorm],
        token_embedding: np.ndarray,
        position_embedding: np.ndarray,
    ) -> None:
        self._runner = runner
        self._source_projections = projections
        self._source_layer_norms = layer_norms
        self._source_token_embedding = token_embedding
        self._source_position_embedding = position_embedding
        self._closed = False
        self._poisoned = False
        self._active_request = False
        self._embedding_arena: Any | None = None
        self._immutable_blocks: Any | None = None
        self._final_ln_param: Any | None = None
        self._owned: list[Any] = []

        ordered_projections = ResidentGPT2Q8Request._validate_projections(
            projections
        )
        ordered_layer_norms = ResidentGPT2Q8Request._validate_layer_norms(
            layer_norms
        )
        handles = [item.packed_weight for item in ordered_projections]
        biases = [item.bias for item in ordered_projections]
        pairs = [(item.gamma, item.beta) for item in ordered_layer_norms]
        try:
            embedding = runner.resident_embedding_arena(
                token_embedding, position_embedding
            )
            if (
                not callable(getattr(embedding, "release", None))
                or bool(getattr(embedding, "released", True))
            ):
                raise DeviceRunnerError("I129 embedding staging returned invalid owner")
            self._embedding_arena = embedding
            self._owned.append(embedding)

            immutable = runner.resident_i129_immutable_block_arena(
                _i128_layer_materials(handles, biases, pairs)
            )
            if (
                not callable(getattr(immutable, "release", None))
                or bool(getattr(immutable, "released", True))
            ):
                raise DeviceRunnerError("I129 immutable staging returned invalid owner")
            embedding_context = getattr(embedding, "_context", None)
            if immutable._context is not embedding_context:
                raise DeviceRunnerError("I129 immutable owners use different contexts")
            self._immutable_blocks = immutable
            self._owned.append(immutable)

            final_params = runner.resident_ln_param_arena([pairs[-1]])
            returned_final_arenas: list[Any] = []
            if isinstance(final_params, list):
                for resource in final_params:
                    arena = getattr(resource, "_arena", None)
                    if (
                        arena is not None
                        and callable(getattr(arena, "release", None))
                        and all(arena is not item for item in returned_final_arenas)
                    ):
                        returned_final_arenas.append(arena)
            if (
                not isinstance(final_params, list)
                or len(final_params) != 1
                or len(returned_final_arenas) != 1
                or bool(getattr(final_params[0], "released", True))
                or final_params[0]._context is not immutable._context
            ):
                for arena in reversed(returned_final_arenas):
                    if not bool(getattr(arena, "released", False)):
                        arena.release()
                raise DeviceRunnerError("I129 final LayerNorm staging is invalid")
            self._final_ln_param = final_params[0]
            self._owned.append(returned_final_arenas[0])
        except BaseException as staging_error:
            cleanup_error = self._release_owned()
            self._closed = True
            self._poisoned = True
            if cleanup_error is not None:
                raise staging_error from cleanup_error
            raise

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def poisoned(self) -> bool:
        return self._poisoned

    @property
    def active_request(self) -> bool:
        return self._active_request

    def _matches_source_assets(
        self,
        projections: Mapping[str, GPT2Q8Projection],
        layer_norms: Mapping[str, GPT2LayerNorm],
        token_embedding: np.ndarray | None = None,
        position_embedding: np.ndarray | None = None,
    ) -> bool:
        return bool(
            projections is self._source_projections
            and layer_norms is self._source_layer_norms
            and (
                token_embedding is None
                or token_embedding is self._source_token_embedding
            )
            and (
                position_embedding is None
                or position_embedding is self._source_position_embedding
            )
        )

    def _borrow_request(self, runner: Any) -> tuple[Any, Any, Any, Any]:
        if (
            self._closed
            or self._poisoned
            or self._active_request
            or runner is not self._runner
        ):
            raise DeviceRunnerError("I129 session model cannot lend a request")
        state = runner.resident_i129_request_state_arena()
        if (
            not callable(getattr(state, "release", None))
            or bool(getattr(state, "released", True))
            or state._context is not self._immutable_blocks._context
            or state._committed_lengths != [0] * GPT2_LAYER_COUNT
            or state._poisoned_layers
        ):
            try:
                if not bool(getattr(state, "released", True)):
                    state.release()
            finally:
                raise DeviceRunnerError("I129 request state staging is invalid")
        self._active_request = True
        return (
            self._embedding_arena,
            self._immutable_blocks,
            self._final_ln_param,
            state,
        )

    def _return_request(self, cleanup_ok: bool) -> None:
        if not self._active_request or type(cleanup_ok) is not bool:
            self._poisoned = True
            raise DeviceRunnerError("I129 request return protocol refused")
        self._active_request = False
        if not cleanup_ok:
            self._poisoned = True

    def _release_owned(self) -> BaseException | None:
        first_error: BaseException | None = None
        for owner in reversed(self._owned):
            try:
                owner.release()
            except BaseException as error:
                if first_error is None:
                    first_error = error
        self._owned.clear()
        return first_error

    def close(self) -> None:
        if self._closed:
            return
        if self._active_request:
            raise DeviceRunnerError("I129 session model has an active request")
        self._closed = True
        error = self._release_owned()
        if error is not None:
            self._poisoned = True
            raise error

    def __enter__(self) -> "ResidentGPT2I129SessionModel":
        if self._closed:
            raise DeviceRunnerError("I129 session model is closed")
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
