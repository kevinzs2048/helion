"""Explicit M11 R0 measured Q8 continuation over the public M8 handoff.

This module is opt-in only.  It does not alter a default or product route and
does not establish numeric equivalence or performance.  The sole accepted R0
claim is structural/provenance evidence from one physical-board continuation.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from dataclasses import replace
from typing import Any

from .device import abi as resident_abi
from .device.hexagon_bridge import ChainWindowGuard
from .device.hexagon_device_tensor import HexagonDeviceContext
from .device.hexagon_device_tensor import ABI_PATH_BOARD
from .device_runner import HexagonDeviceRunner


R0_SCHEMA = "helion.qualcomm.e2e_m11.r0_structural_provenance.v1"
R0_PASS = "R0_STRUCTURAL_PROVENANCE_PASS"
R0_REJECT = "R0_STRUCTURAL_REJECT"
R0_EXPECTED_CAPACITY = 8
R0_EXPECTED_SEED_HOST_APPENDS = 168
R0_EXPECTED_RESIDENT_APPENDS = 24
R0_EXPECTED_DECODE_STEPS = 1
R0_EXPECTED_MATERIALIZATIONS = 1
R0_EXPECTED_LOGITS = 2
R0_EXPECTED_TOTAL_INVOKES = 433
R0_EXPECTED_PROMPT_TOKEN_IDS = (
    464,
    360,
    4303,
    4539,
    262,
    19887,
    13,
)
R0_EXPECTED_DECODE_INGRESS_POSITION = 7
R0_EXPECTED_DECODE_INGRESS_TOKEN_ID = 198

R0_EXPECTED_INVOKE_INVENTORY = {
    "f_a5_kv_append_read": 192,
    "f_a6_layernorm_f32": 25,
    "f_a6_ln_requant_u8": 24,
    "f_a5_c_attn_q8_projection_m1": 12,
    "f_a3_bias_add_f32": 48,
    "f_a5_qk_scaled": 12,
    "f_a5_softmax_causal_f32": 12,
    "f_a5_v_aggregate": 12,
    "f_a5_ctx_requant_u8": 12,
    "f_a5_attn_cproj_q8_projection_m1": 12,
    "f_a4_residual_add_f32": 24,
    "f_a3_q8_projection_m1": 12,
    "f_a4_gelu_new_f32": 12,
    "f_a4_requant_u8": 12,
    "f_a4_cproj_q8_projection_m1": 12,
}
R0_EXPECTED_STAGE_RESOURCE_REFS = {
    "weights": 48,
    "layer_norms": 25,
    "key_slabs": 12,
    "value_slabs": 12,
}
R0_EXPECTED_STAGE_ARENA_ALLOCS = {
    "weights": 36,
    "layer_norms": 1,
    "key_slabs": 1,
    "value_slabs": 1,
}


def _sorted_items(value: dict[str, int]) -> tuple[tuple[str, int], ...]:
    return tuple(sorted(value.items()))


def _required_int(container: dict[str, object], name: str) -> int:
    value = container.get(name)
    if type(value) is not int:
        raise ValueError(f"resident reply {name} must be an int")
    return value


def _required_str(container: dict[str, object], name: str) -> str:
    value = container.get(name)
    if type(value) is not str:
        raise ValueError(f"resident reply {name} must be a string")
    return value


def _exact_token_ids(value: object, name: str) -> tuple[int, ...]:
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"{name} must be a list or tuple")
    token_ids = tuple(value)
    if not all(type(token_id) is int for token_id in token_ids):
        raise TypeError(f"{name} must contain only ints")
    return token_ids


@dataclass(frozen=True)
class MeasuredResidentIdentity:
    """Sanitized DSP operand identity without a raw fd or DSP address."""

    storage_label: str
    generation: int
    byte_offset: int
    span: int


def _raw_operand_identity(
    operand: object,
) -> tuple[int, int, int, int]:
    if not isinstance(operand, dict):
        raise ValueError("resident evidence operand must be a dict")
    values: dict[str, int] = {}
    for name in ("fd", "generation", "byte_offset", "span"):
        value = operand.get(name)
        if type(value) is not int:
            raise ValueError(
                f"resident evidence operand {name} must be an int"
            )
        values[name] = value
    return (
        values["fd"],
        values["generation"],
        values["byte_offset"],
        values["span"],
    )


@dataclass(frozen=True)
class MeasuredResidentInvocation:
    """One sanitized resident reply collected after public validation."""

    kernel_id: str
    requested_mode: int
    reply_mode: int | None
    rpc_rc: int
    abi_path: str | None
    canary_ok: int | None
    mapping: str | None
    mapping_status: int | None
    evidence_rc: int | None
    evidence_abi_version: int | None
    evidence_magic: int | None
    n_inputs: int | None
    n_operands: int | None
    resident_invokes: int | None
    evidence_level: str
    board_authoritative: bool
    dsp_evidence_verified: bool
    mode_binding_valid: bool
    session_identity_present: bool
    session_label: str
    inputs: tuple[MeasuredResidentIdentity, ...]
    output: MeasuredResidentIdentity | None
    requested_M: int = 0
    requested_N: int = 0
    requested_K: int = 0


@dataclass(frozen=True)
class MeasuredKVAppendTransition:
    """One public slab append transition using only a stable stage label."""

    slab_label: str
    kind: str
    before: int
    after: int


@dataclass(frozen=True)
class MeasuredDiagnosticCounters:
    """Immutable successful-call counters for the I118/I119 batch seam."""

    slab_allocation_count: int
    step_begin_count: int
    destination_reservation_count: int
    direct_producer_write_count: int
    host_materialization_count: int
    slab_release_count: int


@dataclass(frozen=True)
class MeasuredEmbeddingMeasurements:
    """I123 host-observed stage window plus successful public route calls."""

    stage_arena_allocation_count: int
    stage_buffer_alloc_event_count: int
    stage_buffer_copy_h2d_event_count: int
    embedding_lookup_call_count: int
    host_hidden_ingress_call_count: int
    staged_resource_count: int
    all_staged_resources_released: bool


@dataclass(frozen=True)
class MeasuredI124SelectionMeasurements:
    lm_head_select_call_count: int
    selection_materialization_count: int


@dataclass(frozen=True)
class MeasuredI126TokenMeasurements:
    """Successful mode-532 calls and their exact scalar D2H boundary."""

    token_select_invoke_count: int
    token_materialization_count: int
    token_d2h_event_count: int
    token_d2h_byte_count: int


@dataclass(frozen=True)
class MeasuredI126ExecutionMeasurements:
    """Sanitized post-request topology and lifecycle facts for I126."""

    resident_append_count: int
    host_hidden_ingress_call_count: int
    total_materialization_count: int
    legacy_invoke_count: int
    kv_capacity: int | None
    stage_resource_ref_counts: tuple[tuple[str, int], ...]
    stage_arena_allocation_counts: tuple[tuple[str, int], ...]
    kv_append_transitions: tuple[MeasuredKVAppendTransition, ...]
    final_append_positions: tuple[int, ...]
    all_tracked_resources_released: bool
    context_live_allocations_after_request: int
    guard_opened_at: int | None
    guard_closed_at: int | None
    adb_in_window: int
    invocations: tuple[MeasuredResidentInvocation, ...]
    invoke_inventory: tuple[tuple[str, int], ...]
    same_session: bool


class MeasuredHexagonDeviceContext(HexagonDeviceContext):
    """Public context that records sanitized results of public resident calls."""

    def __init__(self, session: Any, request_timeout: float = 60.0) -> None:
        super().__init__(session, request_timeout=request_timeout)
        self._measured_invocations: list[MeasuredResidentInvocation] = []
        self._storage_labels: dict[int, str] = {}
        self._session_labels: dict[str, str] = {}

    def clear_measured_invocations(
        self, *, preserve_identity_labels: bool = False
    ) -> None:
        self._measured_invocations.clear()
        if not preserve_identity_labels:
            self._storage_labels.clear()
            self._session_labels.clear()

    def measured_invocations(self) -> tuple[MeasuredResidentInvocation, ...]:
        return tuple(self._measured_invocations)

    def request_event_mark(self) -> int:
        value = self.session.event_log.mark()
        if type(value) is not int:
            raise RuntimeError("session event_log.mark() must return an int")
        return value

    def _storage_label(self, fd: int) -> str:
        label = self._storage_labels.get(fd)
        if label is None:
            label = f"resident_storage_{len(self._storage_labels) + 1:04d}"
            self._storage_labels[fd] = label
        return label

    def _session_label(self, session_id: str) -> str:
        label = self._session_labels.get(session_id)
        if label is None:
            label = f"resident_session_{len(self._session_labels) + 1:04d}"
            self._session_labels[session_id] = label
        return label

    def _measured_identity(
        self,
        operand: object,
    ) -> MeasuredResidentIdentity:
        fd, generation, byte_offset, span = _raw_operand_identity(operand)
        return MeasuredResidentIdentity(
            storage_label=self._storage_label(fd),
            generation=generation,
            byte_offset=byte_offset,
            span=span,
        )

    def invoke_resident(
        self,
        kernel_id: str,
        inputs: list[Any],
        output: Any,
        mode: int = 0,
        M: int = 0,
        N: int = 0,
        K: int = 0,
        eps: float = 0.0,
    ) -> dict[str, object]:
        reply = super().invoke_resident(
            kernel_id,
            inputs,
            output,
            mode=mode,
            M=M,
            N=N,
            K=K,
            eps=eps,
        )
        evidence = reply.get("evidence")
        board = self.is_board
        session_id = reply.get(
            "session_id",
            getattr(self.session, "session_id", None),
        )
        session_present = (
            type(session_id) is str and bool(session_id)
        )
        session_label = (
            self._session_label(session_id)
            if session_present
            else "resident_session_absent"
        )
        reply_mode: int | None = None
        mapping_status: int | None = None
        canary_ok: int | None = None
        mapping: str | None = None
        evidence_rc: int | None = None
        evidence_abi_version: int | None = None
        evidence_magic: int | None = None
        n_inputs: int | None = None
        n_operands: int | None = None
        resident_invokes: int | None = None
        measured_inputs: tuple[MeasuredResidentIdentity, ...] = ()
        measured_output: MeasuredResidentIdentity | None = None
        verified = False
        if board and isinstance(evidence, dict):
            reply_mode = _required_int(evidence, "mode")
            mapping_status = _required_int(evidence, "mapping_status")
            canary_ok = _required_int(reply, "canary_ok")
            mapping = _required_str(reply, "mapping")
            evidence_rc = _required_int(evidence, "rc")
            evidence_abi_version = _required_int(evidence, "abi_version")
            evidence_magic = _required_int(evidence, "magic")
            n_inputs = _required_int(evidence, "n_inputs")
            n_operands = _required_int(evidence, "n_operands")
            resident_invokes = _required_int(reply, "resident_invokes")
            if canary_ok != 1:
                raise ValueError("resident reply canary_ok must equal 1")
            if mapping != "hit":
                raise ValueError("resident reply mapping must equal 'hit'")
            if evidence_rc != 0:
                raise ValueError("resident evidence rc must equal zero")
            if resident_invokes < 1:
                raise ValueError("resident_invokes must be positive")
            operands = evidence.get("operands")
            if not isinstance(operands, list):
                raise ValueError("resident evidence operands must be a list")
            if (
                n_inputs < 1
                or n_operands != len(operands)
                or n_operands != n_inputs + 1
            ):
                raise ValueError("resident evidence operand arity is invalid")
            measured_operands = tuple(
                self._measured_identity(operand) for operand in operands
            )
            measured_inputs = measured_operands[:n_inputs]
            measured_output = measured_operands[-1]
            if self._measured_identity(
                evidence.get("out")
            ) != measured_output:
                raise ValueError(
                    "resident evidence out does not match final operand"
                )
            if self._measured_identity(
                evidence.get("in0")
            ) != measured_inputs[0]:
                raise ValueError(
                    "resident evidence in0 does not match first operand"
                )
            verified = True
        expected_mode = resident_abi.resident_mode_for(kernel_id)
        self._measured_invocations.append(
            MeasuredResidentInvocation(
                kernel_id=kernel_id,
                requested_mode=mode,
                reply_mode=reply_mode,
                rpc_rc=int(reply["rpc_rc"]),
                abi_path=(
                    reply.get("abi_path")
                    if isinstance(reply.get("abi_path"), str)
                    else None
                ),
                canary_ok=canary_ok,
                mapping=mapping,
                mapping_status=mapping_status,
                evidence_rc=evidence_rc,
                evidence_abi_version=evidence_abi_version,
                evidence_magic=evidence_magic,
                n_inputs=n_inputs,
                n_operands=n_operands,
                resident_invokes=resident_invokes,
                evidence_level="MEASURED" if board else "STRUCTURAL",
                board_authoritative=board,
                dsp_evidence_verified=verified,
                mode_binding_valid=(
                    mode == expected_mode
                    and reply_mode == expected_mode
                    if board
                    else mode == expected_mode
                ),
                session_identity_present=session_present,
                session_label=session_label,
                inputs=measured_inputs,
                output=measured_output,
                requested_M=M,
                requested_N=N,
                requested_K=K,
            )
        )
        return reply


@dataclass
class _RunnerMeasurements:
    seed_host_append_count: int = 0
    resident_append_count: int = 0
    decode_ingress_count: int = 0
    materialize_count: int = 0
    legacy_invoke_count: int = 0
    diagnostic_slab_allocation_count: int = 0
    diagnostic_step_begin_count: int = 0
    diagnostic_destination_reservation_count: int = 0
    diagnostic_direct_producer_write_count: int = 0
    diagnostic_host_materialization_count: int = 0
    diagnostic_slab_release_count: int = 0
    stage_resource_refs: dict[str, list[Any]] | None = None
    stage_arena_allocations: dict[str, int] | None = None
    kv_capacity: int | None = None
    kv_labels: dict[int, str] | None = None
    kv_append_transitions: list[MeasuredKVAppendTransition] | None = None
    embedding_stage_arena_allocations: int = 0
    embedding_stage_buffer_alloc_events: int = 0
    embedding_stage_h2d_events: int = 0
    embedding_lookup_count: int = 0
    embedding_resources: list[Any] | None = None
    lm_head_select_count: int = 0
    selection_materialization_count: int = 0
    token_select_invoke_count: int = 0
    token_materialization_count: int = 0
    token_d2h_event_count: int = 0
    token_d2h_byte_count: int = 0

    def __post_init__(self) -> None:
        if self.stage_resource_refs is None:
            self.stage_resource_refs = {
                name: [] for name in R0_EXPECTED_STAGE_RESOURCE_REFS
            }
        if self.stage_arena_allocations is None:
            self.stage_arena_allocations = {
                name: 0 for name in R0_EXPECTED_STAGE_ARENA_ALLOCS
            }
        if self.kv_labels is None:
            self.kv_labels = {}
        if self.kv_append_transitions is None:
            self.kv_append_transitions = []
        if self.embedding_resources is None:
            self.embedding_resources = []


class MeasuredHexagonDeviceRunner:
    """Explicit measured wrapper over public ``HexagonDeviceRunner`` methods."""

    def __init__(
        self,
        delegate: HexagonDeviceRunner,
        context: MeasuredHexagonDeviceContext,
        *,
        control: bool = False,
    ) -> None:
        self.delegate = delegate
        self.context = context
        self.control = bool(control)
        self._measurements = _RunnerMeasurements()

    def reset_measurements(
        self, *, preserve_identity_labels: bool = False
    ) -> None:
        self._measurements = _RunnerMeasurements()
        if preserve_identity_labels:
            self.context.clear_measured_invocations(
                preserve_identity_labels=True
            )
        else:
            self.context.clear_measured_invocations()

    @property
    def diagnostic_counters(self) -> MeasuredDiagnosticCounters:
        measurements = self._measurements
        return MeasuredDiagnosticCounters(
            slab_allocation_count=(
                measurements.diagnostic_slab_allocation_count
            ),
            step_begin_count=measurements.diagnostic_step_begin_count,
            destination_reservation_count=(
                measurements.diagnostic_destination_reservation_count
            ),
            direct_producer_write_count=(
                measurements.diagnostic_direct_producer_write_count
            ),
            host_materialization_count=(
                measurements.diagnostic_host_materialization_count
            ),
            slab_release_count=measurements.diagnostic_slab_release_count,
        )

    @property
    def embedding_measurements(self) -> MeasuredEmbeddingMeasurements:
        measurements = self._measurements
        resources = measurements.embedding_resources or []
        return MeasuredEmbeddingMeasurements(
            stage_arena_allocation_count=(
                measurements.embedding_stage_arena_allocations
            ),
            stage_buffer_alloc_event_count=(
                measurements.embedding_stage_buffer_alloc_events
            ),
            stage_buffer_copy_h2d_event_count=(
                measurements.embedding_stage_h2d_events
            ),
            embedding_lookup_call_count=measurements.embedding_lookup_count,
            host_hidden_ingress_call_count=measurements.decode_ingress_count,
            staged_resource_count=len(resources),
            all_staged_resources_released=(
                bool(resources)
                and all(getattr(resource, "released", False) is True
                        for resource in resources)
            ),
        )

    def resident_embedding_arena(
        self, token_embedding: Any, position_embedding: Any
    ) -> Any:
        event_log = self.context.session.event_log
        mark = event_log.mark()
        before = set(self.context.live_allocation_ids())
        resource = self.delegate.resident_embedding_arena(
            token_embedding, position_embedding
        )
        end = event_log.mark()
        after = set(self.context.live_allocation_ids())
        measurements = self._measurements
        measurements.embedding_stage_arena_allocations += len(after - before)
        measurements.embedding_stage_buffer_alloc_events += event_log.count(
            "buffer_alloc", mark, end
        )
        measurements.embedding_stage_h2d_events += event_log.count(
            "buffer_copy_h2d", mark, end
        )
        assert measurements.embedding_resources is not None
        measurements.embedding_resources.append(resource)
        return resource

    def resident_embedding_lookup_add(
        self, arena: Any, token_id: int, position: int
    ) -> Any:
        result = self.delegate.resident_embedding_lookup_add(
            arena, token_id, position
        )
        self._measurements.embedding_lookup_count += 1
        return result

    @property
    def i124_selection_measurements(self) -> MeasuredI124SelectionMeasurements:
        return MeasuredI124SelectionMeasurements(
            self._measurements.lm_head_select_count,
            self._measurements.selection_materialization_count,
        )

    def resident_tied_wte_lm_head_argmax(
        self, final_ln: Any, arena: Any
    ) -> Any:
        result = self.delegate.resident_tied_wte_lm_head_argmax(final_ln, arena)
        self._measurements.lm_head_select_count += 1
        return result

    def materialize_resident_tied_wte_selection(
        self, value: Any, *, release: bool = True
    ) -> Any:
        result = self.delegate.materialize_resident_tied_wte_selection(
            value, release=release
        )
        self._measurements.materialize_count += 1
        self._measurements.selection_materialization_count += 1
        return result

    @property
    def i126_token_measurements(self) -> MeasuredI126TokenMeasurements:
        measurements = self._measurements
        return MeasuredI126TokenMeasurements(
            measurements.token_select_invoke_count,
            measurements.token_materialization_count,
            measurements.token_d2h_event_count,
            measurements.token_d2h_byte_count,
        )

    def i126_execution_measurements(
        self, guard: ChainWindowGuard
    ) -> MeasuredI126ExecutionMeasurements:
        measurements = self._measurements
        refs = measurements.stage_resource_refs
        arenas = measurements.stage_arena_allocations
        assert refs is not None and arenas is not None
        tracked = [
            resource
            for resources in refs.values()
            for resource in resources
        ]
        tracked.extend(measurements.embedding_resources or [])
        slabs = refs["key_slabs"] + refs["value_slabs"]
        invocations = self.context.measured_invocations()
        inventory = Counter(item.kernel_id for item in invocations)
        session_labels = {
            item.session_label
            for item in invocations
            if item.session_identity_present
        }
        return MeasuredI126ExecutionMeasurements(
            resident_append_count=measurements.resident_append_count,
            host_hidden_ingress_call_count=measurements.decode_ingress_count,
            total_materialization_count=measurements.materialize_count,
            legacy_invoke_count=measurements.legacy_invoke_count,
            kv_capacity=measurements.kv_capacity,
            stage_resource_ref_counts=_sorted_items(
                {name: len(resources) for name, resources in refs.items()}
            ),
            stage_arena_allocation_counts=_sorted_items(dict(arenas)),
            kv_append_transitions=tuple(
                measurements.kv_append_transitions or ()
            ),
            final_append_positions=tuple(
                int(resource.append_pos) for resource in slabs
            ),
            all_tracked_resources_released=(
                bool(tracked)
                and all(
                    getattr(resource, "released", False) is True
                    for resource in tracked
                )
            ),
            context_live_allocations_after_request=len(
                self.context.live_allocation_ids()
            ),
            guard_opened_at=guard.opened_at,
            guard_closed_at=guard.closed_at,
            adb_in_window=guard.adb_in_window,
            invocations=invocations,
            invoke_inventory=_sorted_items(dict(inventory)),
            same_session=(
                bool(invocations)
                and len(session_labels) == 1
                and all(item.session_identity_present for item in invocations)
            ),
        )

    def resident_tied_wte_token_argmax(
        self, final_ln: Any, arena: Any
    ) -> Any:
        result = self.delegate.resident_tied_wte_token_argmax(final_ln, arena)
        self._measurements.token_select_invoke_count += 1
        return result

    def materialize_resident_token_i32(
        self, value: Any, *, release: bool = True
    ) -> int:
        tensor = getattr(value, "_tensor", None)
        if (
            getattr(tensor, "dtype", None) != "int32"
            or getattr(tensor, "shape", None) != (1,)
            or getattr(tensor, "logical_bytes", None) != 4
        ):
            raise TypeError("I126 measured token must be resident int32[1]/4B")
        event_log = self.context.session.event_log
        start = event_log.mark()
        result = self.delegate.materialize_resident_token_i32(
            value, release=release
        )
        end = event_log.mark()
        d2h_events = event_log.count("buffer_copy_d2h", start, end)
        if (
            type(result) is not int
            or not 0 <= result < 50_257
            or d2h_events != 1
        ):
            raise TypeError(
                "I126 materializer must return one in-range token from one D2H"
            )
        measurements = self._measurements
        measurements.materialize_count += 1
        measurements.token_materialization_count += 1
        measurements.token_d2h_event_count += d2h_events
        measurements.token_d2h_byte_count += 4
        return result

    def allocate_resident_diagnostic_slab(self) -> Any:
        slab = self.delegate.allocate_resident_diagnostic_slab()
        self._measurements.diagnostic_slab_allocation_count += 1
        return slab

    def begin_resident_diagnostic_step(
        self,
        slab: Any,
        step: int,
    ) -> None:
        result = self.delegate.begin_resident_diagnostic_step(slab, step)
        if result is not None:
            raise TypeError("diagnostic step begin must return None")
        self._measurements.diagnostic_step_begin_count += 1

    def reserve_resident_diagnostic_destination(
        self,
        slab: Any,
        layer: int,
        tap: str,
    ) -> Any:
        destination = self.delegate.reserve_resident_diagnostic_destination(
            slab,
            layer,
            tap,
        )
        self._measurements.diagnostic_destination_reservation_count += 1
        return destination

    def materialize_resident_diagnostic_step(self, slab: Any) -> bytearray:
        payload = self.delegate.materialize_resident_diagnostic_step(slab)
        if type(payload) is not bytearray or len(payload) != 110_592:
            if type(payload) is bytearray:
                payload[:] = bytes(len(payload))
            raise TypeError(
                "diagnostic step materialization must return 110592 bytearray bytes"
            )
        self._measurements.diagnostic_host_materialization_count += 1
        self._measurements.materialize_count += 1
        return payload

    def release_resident_diagnostic_slab(self, slab: Any) -> None:
        result = self.delegate.release_resident_diagnostic_slab(slab)
        if result is not None:
            raise TypeError("diagnostic slab release must return None")
        self._measurements.diagnostic_slab_release_count += 1

    def _stage(
        self,
        category: str,
        operation: Any,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        before = set(self.context.live_allocation_ids())
        resources = operation(*args, **kwargs)
        after = set(self.context.live_allocation_ids())
        if not isinstance(resources, list):
            raise TypeError(f"{category} staging must return a list")
        refs = self._measurements.stage_resource_refs
        arenas = self._measurements.stage_arena_allocations
        assert refs is not None and arenas is not None
        refs[category].extend(resources)
        arenas[category] += len(after - before)
        return resources

    def resident_weight_arena(
        self,
        handles: Any,
        biases: Any,
    ) -> Any:
        return self._stage(
            "weights",
            self.delegate.resident_weight_arena,
            handles,
            biases,
        )

    def resident_ln_param_arena(self, pairs: Any) -> Any:
        return self._stage(
            "layer_norms",
            self.delegate.resident_ln_param_arena,
            pairs,
        )

    def resident_kv_arena(
        self,
        slabs: int,
        capacity: int,
        row_elems: int,
    ) -> Any:
        category = (
            "key_slabs"
            if not self._measurements.stage_resource_refs["key_slabs"]
            else "value_slabs"
        )
        resources = self._stage(
            category,
            self.delegate.resident_kv_arena,
            slabs,
            capacity,
            row_elems,
        )
        if self._measurements.kv_capacity is None:
            self._measurements.kv_capacity = capacity
        elif self._measurements.kv_capacity != capacity:
            raise ValueError("K and V staging used different capacities")
        labels = self._measurements.kv_labels
        assert labels is not None
        prefix = "key" if category == "key_slabs" else "value"
        for index, resource in enumerate(resources):
            resource_id = id(resource)
            if resource_id in labels:
                raise ValueError("a staged KV slab appeared more than once")
            labels[resource_id] = f"{prefix}_{index:02d}"
        return resources

    def _record_kv_append(
        self,
        slab: Any,
        row: Any,
        *,
        kind: str,
        operation: Any,
    ) -> Any:
        labels = self._measurements.kv_labels
        transitions = self._measurements.kv_append_transitions
        assert labels is not None and transitions is not None
        label = labels.get(id(slab))
        if label is None:
            raise ValueError("KV append consumed an unstaged slab")
        before = getattr(slab, "append_pos")
        if type(before) is not int:
            raise TypeError("KV slab append_pos must be an int")
        result = operation(slab, row)
        after = getattr(slab, "append_pos")
        if type(after) is not int:
            raise TypeError("KV slab append_pos must be an int")
        transitions.append(
            MeasuredKVAppendTransition(
                slab_label=label,
                kind=kind,
                before=before,
                after=after,
            )
        )
        return result

    def resident_kv_append_read(self, slab: Any, row: Any) -> Any:
        result = self._record_kv_append(
            slab,
            row,
            kind="host",
            operation=self.delegate.resident_kv_append_read,
        )
        self._measurements.seed_host_append_count += 1
        return result

    def resident_fp32_from_host(self, host: Any) -> Any:
        result = self.delegate.resident_fp32_from_host(host)
        self._measurements.decode_ingress_count += 1
        return result

    def resident_layernorm(
        self,
        value: Any,
        params: Any,
        *,
        eps: float,
        output_destination: Any | None = None,
    ) -> Any:
        if output_destination is None:
            return self.delegate.resident_layernorm(value, params, eps=eps)
        result = self.delegate.resident_layernorm(
            value,
            params,
            eps=eps,
            output_destination=output_destination,
        )
        if result is not output_destination:
            raise ValueError(
                "diagnostic LayerNorm did not return its output destination"
            )
        self._measurements.diagnostic_direct_producer_write_count += 1
        return result

    def resident_ln_requant(self, value: Any) -> Any:
        return self.delegate.resident_ln_requant(value)

    def resident_c_attn(self, value: Any, weights: Any) -> Any:
        return self.delegate.resident_c_attn(value, weights)

    def resident_bias_add_resident(
        self,
        value: Any,
        weights: Any,
    ) -> Any:
        return self.delegate.resident_bias_add_resident(value, weights)

    def resident_slice(
        self,
        value: Any,
        start: int,
        length: int,
    ) -> Any:
        return self.delegate.resident_slice(value, start, length)

    def resident_kv_append_resident(
        self,
        slab: Any,
        row: Any,
    ) -> Any:
        result = self._record_kv_append(
            slab,
            row,
            kind="resident",
            operation=self.delegate.resident_kv_append_resident,
        )
        self._measurements.resident_append_count += 1
        return result

    def resident_qk_scaled(
        self,
        query: Any,
        key_read: Any,
        *,
        heads: int,
        head_dim: int,
        scale: float,
    ) -> Any:
        return self.delegate.resident_qk_scaled(
            query,
            key_read,
            heads=heads,
            head_dim=head_dim,
            scale=scale,
        )

    def resident_softmax_causal(self, scores: Any) -> Any:
        return self.delegate.resident_softmax_causal(scores)

    def resident_v_aggregate(
        self,
        probabilities: Any,
        value_read: Any,
        *,
        heads: int,
        head_dim: int,
    ) -> Any:
        return self.delegate.resident_v_aggregate(
            probabilities,
            value_read,
            heads=heads,
            head_dim=head_dim,
        )

    def resident_ctx_requant(self, value: Any) -> Any:
        return self.delegate.resident_ctx_requant(value)

    def resident_attn_cproj(self, value: Any, weights: Any) -> Any:
        return self.delegate.resident_attn_cproj(value, weights)

    def resident_residual_add(
        self,
        left: Any,
        right: Any,
        *,
        output_destination: Any | None = None,
    ) -> Any:
        if output_destination is None:
            return self.delegate.resident_residual_add(left, right)
        result = self.delegate.resident_residual_add(
            left,
            right,
            output_destination=output_destination,
        )
        if result is not output_destination:
            raise ValueError(
                "diagnostic residual add did not return its output destination"
            )
        self._measurements.diagnostic_direct_producer_write_count += 1
        return result

    def resident_projection(self, value: Any, weights: Any) -> Any:
        return self.delegate.resident_projection(value, weights)

    def resident_gelu(self, value: Any) -> Any:
        return self.delegate.resident_gelu(value)

    def resident_requant(self, value: Any) -> Any:
        return self.delegate.resident_requant(value)

    def resident_cproj(self, value: Any, weights: Any) -> Any:
        return self.delegate.resident_cproj(value, weights)

    def materialize_resident_fp32(
        self,
        value: Any,
        *,
        release: bool = True,
    ) -> Any:
        result = self.delegate.materialize_resident_fp32(
            value,
            release=release,
        )
        self._measurements.materialize_count += 1
        return result

    def materialize_resident_ln_params(self, params: Any) -> Any:
        result = self.delegate.materialize_resident_ln_params(params)
        self._measurements.materialize_count += 2
        return result

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        self._measurements.legacy_invoke_count += 1
        return self.delegate(*args, **kwargs)

    def build_receipt(
        self,
        generation_result: Any,
        guard: ChainWindowGuard,
    ) -> "MeasuredR0Receipt":
        measurements = self._measurements
        refs = measurements.stage_resource_refs
        arenas = measurements.stage_arena_allocations
        assert refs is not None and arenas is not None
        all_resources = [
            resource
            for resources in refs.values()
            for resource in resources
        ]
        all_resources.extend(measurements.embedding_resources or [])
        slabs = refs["key_slabs"] + refs["value_slabs"]
        invocations = self.context.measured_invocations()
        inventory = Counter(item.kernel_id for item in invocations)
        session_labels = {
            item.session_label
            for item in invocations
            if item.session_identity_present
        }
        prompt_token_ids = _exact_token_ids(
            generation_result.prompt_token_ids,
            "generation_result.prompt_token_ids",
        )
        generated_token_ids = _exact_token_ids(
            generation_result.generated_token_ids,
            "generation_result.generated_token_ids",
        )
        return MeasuredR0Receipt(
            schema=R0_SCHEMA,
            evidence_level=(
                "MEASURED"
                if self.context.is_board
                else "STRUCTURAL"
            ),
            board_authoritative=self.context.is_board,
            control=self.control,
            seed_host_append_count=measurements.seed_host_append_count,
            resident_append_count=measurements.resident_append_count,
            decode_ingress_count=measurements.decode_ingress_count,
            materialize_count=measurements.materialize_count,
            legacy_invoke_count=measurements.legacy_invoke_count,
            kv_capacity=measurements.kv_capacity,
            stage_resource_ref_counts=_sorted_items(
                {
                    name: len(resources)
                    for name, resources in refs.items()
                }
            ),
            stage_arena_allocation_counts=_sorted_items(dict(arenas)),
            kv_append_transitions=tuple(
                measurements.kv_append_transitions or ()
            ),
            final_append_positions=tuple(
                int(resource.append_pos) for resource in slabs
            ),
            all_tracked_resources_released=(
                bool(all_resources)
                and all(
                    getattr(resource, "released", False) is True
                    for resource in all_resources
                )
            ),
            context_live_allocations_after_request=len(
                self.context.live_allocation_ids()
            ),
            guard_opened_at=guard.opened_at,
            guard_closed_at=guard.closed_at,
            adb_in_window=guard.adb_in_window,
            invocations=invocations,
            invoke_inventory=_sorted_items(dict(inventory)),
            same_session=(
                bool(invocations)
                and len(session_labels) == 1
                and all(
                    item.session_identity_present for item in invocations
                )
            ),
            prompt_token_ids=prompt_token_ids,
            generated_token_ids=generated_token_ids,
            decode_ingress_position=len(prompt_token_ids),
            decode_ingress_token_id=(
                generated_token_ids[0]
                if generated_token_ids
                else None
            ),
            generated_token_count=len(generated_token_ids),
            selection_logits_count=len(
                generation_result.selection_logits_sha256s
            ),
            generation_seeded=(
                generation_result.canonical_prefix_seeded is True
            ),
            generation_seed_row_count=(
                generation_result
                .canonical_prefix_host_to_resident_row_count
            ),
            generation_decode_step_count=(
                generation_result.resident_decode_token_step_count
            ),
            generation_materialization_count=(
                generation_result
                .resident_decode_terminal_materialization_count
            ),
            session_close_stats=(),
        )


@dataclass(frozen=True)
class MeasuredR0Receipt:
    schema: str
    evidence_level: str
    board_authoritative: bool
    control: bool
    seed_host_append_count: int
    resident_append_count: int
    decode_ingress_count: int
    materialize_count: int
    legacy_invoke_count: int
    kv_capacity: int | None
    stage_resource_ref_counts: tuple[tuple[str, int], ...]
    stage_arena_allocation_counts: tuple[tuple[str, int], ...]
    kv_append_transitions: tuple[MeasuredKVAppendTransition, ...]
    final_append_positions: tuple[int, ...]
    all_tracked_resources_released: bool
    context_live_allocations_after_request: int
    guard_opened_at: int | None
    guard_closed_at: int | None
    adb_in_window: int
    invocations: tuple[MeasuredResidentInvocation, ...]
    invoke_inventory: tuple[tuple[str, int], ...]
    same_session: bool
    prompt_token_ids: tuple[int, ...]
    generated_token_ids: tuple[int, ...]
    decode_ingress_position: int
    decode_ingress_token_id: int | None
    generated_token_count: int
    selection_logits_count: int
    generation_seeded: bool
    generation_seed_row_count: int
    generation_decode_step_count: int
    generation_materialization_count: int
    session_close_stats: tuple[tuple[str, int], ...]

    def with_session_close_stats(
        self,
        stats: dict[str, object],
    ) -> "MeasuredR0Receipt":
        accepted: dict[str, int] = {}
        for name in ("rpcmem_alloc", "rpcmem_free", "fd_count"):
            value = stats.get(name)
            if type(value) is int:
                accepted[name] = value
        return replace(
            self,
            session_close_stats=_sorted_items(accepted),
        )


@dataclass(frozen=True)
class MeasuredR0GenerationResult:
    generation_result: Any
    receipt: MeasuredR0Receipt

    def with_session_close_stats(
        self,
        stats: dict[str, object],
    ) -> "MeasuredR0GenerationResult":
        return replace(
            self,
            receipt=self.receipt.with_session_close_stats(stats),
        )


@dataclass(frozen=True)
class MeasuredR0Decision:
    schema: str
    classification: str
    contract_checks: tuple[tuple[str, bool], ...]
    claims: tuple[tuple[str, object], ...]


def _kv_transitions_exact(
    transitions: tuple[MeasuredKVAppendTransition, ...],
) -> bool:
    expected_labels = {
        f"{prefix}_{index:02d}"
        for prefix in ("key", "value")
        for index in range(12)
    }
    if len(transitions) != 192:
        return False
    if {item.slab_label for item in transitions} != expected_labels:
        return False
    for label in expected_labels:
        observed = [
            (item.kind, item.before, item.after)
            for item in transitions
            if item.slab_label == label
        ]
        expected = [
            ("host", position, position + 1)
            for position in range(7)
        ]
        expected.append(("resident", 7, 8))
        if observed != expected:
            return False
    return True


def run_measured_r0_generation(
    bound_model: Any,
    runner: MeasuredHexagonDeviceRunner,
    state: Any,
) -> MeasuredR0GenerationResult:
    """Run exactly one public M8 continuation request with two output tokens."""

    if type(runner) is not MeasuredHexagonDeviceRunner:
        raise TypeError("runner must be an exact MeasuredHexagonDeviceRunner")
    runner.reset_measurements()
    guard = ChainWindowGuard()
    start = runner.context.request_event_mark()
    guard.open(at_request_id=start)
    try:
        generation_result = (
            bound_model.generate_from_experimental_canonical_prefix(
                runner,
                state,
                max_new_tokens=2,
                eos_token_id=None,
            )
        )
    finally:
        guard.close(
            at_request_id=runner.context.request_event_mark()
        )
    return MeasuredR0GenerationResult(
        generation_result=generation_result,
        receipt=runner.build_receipt(generation_result, guard),
    )


def evaluate_measured_r0(
    result: MeasuredR0GenerationResult,
) -> MeasuredR0Decision:
    """Apply the frozen R0 structural/provenance ruler."""

    if type(result) is not MeasuredR0GenerationResult:
        raise TypeError("result must be an exact MeasuredR0GenerationResult")
    receipt = result.receipt
    invocations = receipt.invocations
    close_stats = dict(receipt.session_close_stats)
    checks = {
        "schema_exact": receipt.schema == R0_SCHEMA,
        "not_control": receipt.control is False,
        "board_authoritative": (
            receipt.board_authoritative is True
            and receipt.evidence_level == "MEASURED"
        ),
        "generation_counts_exact": (
            receipt.generated_token_count == R0_EXPECTED_LOGITS
            and receipt.selection_logits_count == R0_EXPECTED_LOGITS
            and receipt.generation_seeded is True
            and receipt.generation_seed_row_count
            == R0_EXPECTED_SEED_HOST_APPENDS
            and receipt.generation_decode_step_count
            == R0_EXPECTED_DECODE_STEPS
            and receipt.generation_materialization_count
            == R0_EXPECTED_MATERIALIZATIONS
        ),
        "decode_ingress_exact": (
            receipt.prompt_token_ids == R0_EXPECTED_PROMPT_TOKEN_IDS
            and receipt.decode_ingress_position
            == len(receipt.prompt_token_ids)
            == R0_EXPECTED_DECODE_INGRESS_POSITION
            and len(receipt.generated_token_ids) == R0_EXPECTED_LOGITS
            and receipt.decode_ingress_token_id
            == receipt.generated_token_ids[0]
            == R0_EXPECTED_DECODE_INGRESS_TOKEN_ID
        ),
        "runner_counts_exact": (
            receipt.seed_host_append_count
            == R0_EXPECTED_SEED_HOST_APPENDS
            and receipt.resident_append_count
            == R0_EXPECTED_RESIDENT_APPENDS
            and receipt.decode_ingress_count
            == R0_EXPECTED_DECODE_STEPS
            and receipt.materialize_count
            == R0_EXPECTED_MATERIALIZATIONS
            and receipt.legacy_invoke_count == 0
        ),
        "capacity_and_append_positions_exact": (
            receipt.kv_capacity == R0_EXPECTED_CAPACITY
            and len(receipt.final_append_positions) == 24
            and set(receipt.final_append_positions)
            == {R0_EXPECTED_CAPACITY}
        ),
        "kv_append_transitions_exact": _kv_transitions_exact(
            receipt.kv_append_transitions
        ),
        "stage_resource_refs_exact": (
            dict(receipt.stage_resource_ref_counts)
            == R0_EXPECTED_STAGE_RESOURCE_REFS
        ),
        "stage_arena_allocations_exact": (
            dict(receipt.stage_arena_allocation_counts)
            == R0_EXPECTED_STAGE_ARENA_ALLOCS
            and sum(dict(receipt.stage_arena_allocation_counts).values())
            == 39
        ),
        "invoke_inventory_exact": (
            len(invocations) == R0_EXPECTED_TOTAL_INVOKES
            and dict(receipt.invoke_inventory)
            == R0_EXPECTED_INVOKE_INVENTORY
        ),
        "all_replies_measured": (
            bool(invocations)
            and all(
                item.evidence_level == "MEASURED"
                and item.board_authoritative
                and item.dsp_evidence_verified
                and item.rpc_rc == 0
                and item.abi_path == ABI_PATH_BOARD
                and item.canary_ok == 1
                and item.mapping == "hit"
                and item.mapping_status == resident_abi.HEX_OK
                and item.evidence_rc == 0
                and item.evidence_abi_version
                == resident_abi.RESIDENT_ENTRY_ABI_VERSION
                and item.evidence_magic
                == resident_abi.RESIDENT_EVIDENCE_ABI_TAG
                and item.mode_binding_valid
                and item.n_inputs == len(item.inputs)
                and item.n_operands == len(item.inputs) + 1
                and bool(item.inputs)
                and item.output is not None
                for item in invocations
            )
        ),
        "fresh_resident_invoke_sequence": (
            tuple(item.resident_invokes for item in invocations)
            == tuple(range(1, R0_EXPECTED_TOTAL_INVOKES + 1))
        ),
        "kv_append_in_place_exact": (
            sum(
                item.kernel_id == "f_a5_kv_append_read"
                for item in invocations
            )
            == R0_EXPECTED_INVOKE_INVENTORY[
                "f_a5_kv_append_read"
            ]
            and all(
                item.inputs[0] == item.output
                for item in invocations
                if item.kernel_id == "f_a5_kv_append_read"
                and item.inputs
            )
        ),
        "same_session": receipt.same_session,
        "guard_closed_and_adb_zero": (
            receipt.guard_opened_at is not None
            and receipt.guard_closed_at is not None
            and receipt.guard_closed_at >= receipt.guard_opened_at
            and receipt.adb_in_window == 0
        ),
        "request_cleanup_exact": (
            receipt.context_live_allocations_after_request == 0
            and receipt.all_tracked_resources_released is True
        ),
        "session_close_exact": (
            set(close_stats) == {
                "rpcmem_alloc",
                "rpcmem_free",
                "fd_count",
            }
            and close_stats.get("rpcmem_alloc")
            == close_stats.get("rpcmem_free")
            and close_stats.get("fd_count") == 0
        ),
    }
    classification = (
        R0_PASS
        if all(checks.values())
        else R0_REJECT
    )
    claims: dict[str, object] = {
        "numeric_equivalence": "NOT_RUN",
        "product_route_eligible": False,
        "default_route_eligible": False,
        "performance_claimed": False,
        "q4_claimed": False,
        "r1_claimed": False,
        "r2_claimed": False,
    }
    return MeasuredR0Decision(
        schema=R0_SCHEMA,
        classification=classification,
        contract_checks=tuple(sorted(checks.items())),
        claims=tuple(sorted(claims.items())),
    )


__all__ = [
    "MeasuredDiagnosticCounters",
    "MeasuredHexagonDeviceContext",
    "MeasuredHexagonDeviceRunner",
    "MeasuredR0Decision",
    "MeasuredR0GenerationResult",
    "MeasuredR0Receipt",
    "MeasuredKVAppendTransition",
    "MeasuredResidentIdentity",
    "MeasuredResidentInvocation",
    "R0_EXPECTED_CAPACITY",
    "R0_EXPECTED_DECODE_INGRESS_POSITION",
    "R0_EXPECTED_DECODE_INGRESS_TOKEN_ID",
    "R0_EXPECTED_DECODE_STEPS",
    "R0_EXPECTED_INVOKE_INVENTORY",
    "R0_EXPECTED_LOGITS",
    "R0_EXPECTED_MATERIALIZATIONS",
    "R0_EXPECTED_PROMPT_TOKEN_IDS",
    "R0_EXPECTED_RESIDENT_APPENDS",
    "R0_EXPECTED_SEED_HOST_APPENDS",
    "R0_EXPECTED_STAGE_ARENA_ALLOCS",
    "R0_EXPECTED_STAGE_RESOURCE_REFS",
    "R0_EXPECTED_TOTAL_INVOKES",
    "R0_PASS",
    "R0_REJECT",
    "R0_SCHEMA",
    "evaluate_measured_r0",
    "run_measured_r0_generation",
]
