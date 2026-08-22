"""Device execution for the explicit quantized API.

This is the seam ``hexagon_quantized_matmul(execution="device")`` calls. It owns
the three things that make a real dispatch different from a board experiment:

* **the kernel build is cached on what changes the source** -- ABI, mode, layout,
  arch, codegen text, flags, numerics contract. Never on M/N/K: the generated C
  is a runtime loop and does not mention them, so a shape in the key would only
  force rebuilds that produce a byte-identical artifact;
* **the resident session is reused** per build. Opening a FastRPC domain is the
  expensive part, and a caller that pays it per call is measuring the wrong
  thing;
* **evidence is collected from the run**, not asserted about it. The counters
  build reports fallback lanes and partial DDR bytes from the device itself, and
  the route decision, build id, packed-weight cache id and session id all travel
  back with the result.

There is deliberately no fallback to host anywhere in here. If the device path
cannot run, the caller gets an exception: silently returning host numbers under
``execution="device"`` would make every measurement and every judge meaningless.
"""

from __future__ import annotations

import hashlib
import shutil
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from . import fused
from . import pack_format as pf
from . import quantized_api as api
from . import routing as rt
from .device import abi as resident_abi
from .device import hexagon_cross as hx
from .device import hexagon_runner as hr
from .device import i128_block_plan as i128_plan
from .device.hexagon_bridge import ChainWindowGuard
from .device.hexagon_device_tensor import HexagonAllocator
from .device.hexagon_device_tensor import HexagonDeviceContext
from .device.hexagon_device_tensor import HexagonTensor
from .hexagon_device import DeviceConfig


@dataclass
class _Build:
    so_path: Path
    build_id: str
    cache_id: str
    compile_s: float
    skel_bytes: int
    generated_c_bytes: int


@dataclass(frozen=True)
class ResidentRoute:
    """Explicit opt-in inputs for the production resident projection route.

    The first layer receives host uint8 activation bytes plus the asymmetric
    per-token qparams carried here. A later layer receives a
    :class:`ResidentActivation` instead and therefore needs no host qparams:
    they are views of mode 516's resident output envelope.

    This object is deliberately never inferred from environment or global
    state. Absence means the frozen legacy ``invoke`` path.
    """

    zero_point_u8: np.ndarray | None = None
    bias: np.ndarray | None = None


@dataclass
class ResidentTensor:
    """A resident fp32 value with NO quantization envelope.

    The second resident kind. ``ResidentActivation`` is a mode-516/527 u8
    envelope carrying its own qparams; this is a plain fp32 buffer -- what a
    LayerNorm consumes and produces. Keeping them as distinct types is
    deliberate: a requant op must not be handed an envelope and a projection
    must not be handed raw fp32, and a wrong kind has to fail loudly rather than
    be reinterpreted. Like ``ResidentActivation`` this is an ownership handle,
    not residency evidence.
    """

    _tensor: HexagonTensor
    _context: HexagonDeviceContext
    m: int
    n: int

    @property
    def released(self) -> bool:
        return self._tensor.released

    def release(self) -> None:
        self._tensor.release()


@dataclass
class ResidentWeights:
    """One projection's packed weight (+optional bias) inside a shared arena.

    Twelve GPT-2 layers have 48 projections. Giving each its own allocation
    spends 48 of the DSP's 64 registry entries before any KV slab, LayerNorm
    parameter or transient exists, which is what stopped F-A11.6 at layer 11.
    Packing a layer's four projections into one arena spends 12.
    """

    _arena: HexagonTensor
    _context: HexagonDeviceContext
    weight_offset: int
    weight_bytes: int
    bias_offset: int | None
    bias_elements: int
    k: int
    n: int

    @property
    def released(self) -> bool:
        return self._arena.released

    def views(self) -> tuple[HexagonTensor, HexagonTensor | None]:
        weight = HexagonTensor(
            self._arena.storage, "int8", (self.weight_bytes,),
            byte_offset=self.weight_offset,
        )
        bias = (
            None
            if self.bias_offset is None
            else HexagonTensor(
                self._arena.storage, "fp32", (self.bias_elements,),
                byte_offset=self.bias_offset,
            )
        )
        return weight, bias


@dataclass
class ResidentLNParams:
    """A gamma/beta pair living at an offset inside a shared parameter arena."""

    _arena: HexagonTensor
    _context: HexagonDeviceContext
    byte_offset: int
    n: int

    @property
    def released(self) -> bool:
        return self._arena.released

    def views(self) -> tuple[HexagonTensor, HexagonTensor]:
        gamma = HexagonTensor(
            self._arena.storage, "fp32", (self.n,), byte_offset=self.byte_offset
        )
        beta = HexagonTensor(
            self._arena.storage, "fp32", (self.n,),
            byte_offset=self.byte_offset + self.n * 4,
        )
        return gamma, beta


@dataclass
class ResidentEmbeddingArena:
    """I123 raw GPT-2 WTE/WPE tables staged once in two resident buffers."""

    token_table: HexagonTensor
    position_table: HexagonTensor
    _context: HexagonDeviceContext

    @property
    def released(self) -> bool:
        return self.token_table.released and self.position_table.released

    def release(self) -> None:
        first_error: Exception | None = None
        for tensor in (self.position_table, self.token_table):
            try:
                tensor.release()
            except Exception as error:
                if first_error is None:
                    first_error = error
        if first_error is not None:
            raise first_error


@dataclass(frozen=True)
class ResidentI128LayerMaterial:
    """Exact immutable material for one mode-533 GPT-2 block bundle."""

    c_attn_weight: api.PackedWeightHandle
    c_attn_bias: np.ndarray
    attn_cproj_weight: api.PackedWeightHandle
    attn_cproj_bias: np.ndarray
    c_fc_weight: api.PackedWeightHandle
    c_fc_bias: np.ndarray
    mlp_cproj_weight: api.PackedWeightHandle
    mlp_cproj_bias: np.ndarray
    ln1_gamma: np.ndarray
    ln1_beta: np.ndarray
    ln2_gamma: np.ndarray
    ln2_beta: np.ndarray


@dataclass
class ResidentI128BlockArenas:
    """One 12-layer immutable bundle arena plus one mutable state arena."""

    _bundle_arena: HexagonTensor
    _state_arena: HexagonTensor
    _context: HexagonDeviceContext
    _poisoned_layers: set[int]
    _committed_lengths: list[int]

    @property
    def released(self) -> bool:
        return self._bundle_arena.released or self._state_arena.released

    def is_poisoned(self, layer_index: int) -> bool:
        return layer_index in self._poisoned_layers

    def views(self, layer_index: int) -> tuple[HexagonTensor, HexagonTensor]:
        if self.released:
            raise DeviceRunnerError("I128 block arenas have been released")
        if (
            type(layer_index) is not int
            or not 0 <= layer_index < i128_plan.I128_LAYER_COUNT
        ):
            raise DeviceRunnerError(f"I128 layer index refused: {layer_index!r}")
        bundle = None
        try:
            bundle = HexagonTensor(
                self._bundle_arena.storage,
                "uint8",
                (i128_plan.I128_BUNDLE_BYTES,),
                byte_offset=layer_index * i128_plan.I128_BUNDLE_BYTES,
            )
            state = HexagonTensor(
                self._state_arena.storage,
                "uint8",
                (i128_plan.I128_MUTABLE_LAYER_BYTES,),
                byte_offset=layer_index * i128_plan.I128_MUTABLE_LAYER_BYTES,
            )
            return bundle, state
        except BaseException:
            if bundle is not None:
                bundle.release()
            raise

    def release(self) -> None:
        first_error: BaseException | None = None
        for arena in (self._state_arena, self._bundle_arena):
            try:
                arena.release()
            except BaseException as exc:
                if first_error is None:
                    first_error = exc
        if first_error is not None:
            raise first_error


@dataclass
class ResidentI128ImmutableBlockArena:
    """Session-scoped read-only 12-layer I128 bundle allocation."""

    _bundle_arena: HexagonTensor
    _context: HexagonDeviceContext

    @property
    def released(self) -> bool:
        return self._bundle_arena.released

    def view(self, layer_index: int) -> HexagonTensor:
        if self.released:
            raise DeviceRunnerError("I129 immutable block arena is released")
        if (
            type(layer_index) is not int
            or not 0 <= layer_index < i128_plan.I128_LAYER_COUNT
        ):
            raise DeviceRunnerError(f"I129 layer index refused: {layer_index!r}")
        return HexagonTensor(
            self._bundle_arena.storage,
            "uint8",
            (i128_plan.I128_BUNDLE_BYTES,),
            byte_offset=layer_index * i128_plan.I128_BUNDLE_BYTES,
        )

    def release(self) -> None:
        self._bundle_arena.release()


@dataclass
class ResidentI128RequestStateArena:
    """Request-local mutable I128 state, committed mirrors, and poison set."""

    _state_arena: HexagonTensor
    _context: HexagonDeviceContext
    _poisoned_layers: set[int]
    _committed_lengths: list[int]

    @property
    def released(self) -> bool:
        return self._state_arena.released

    def is_poisoned(self, layer_index: int) -> bool:
        return layer_index in self._poisoned_layers

    def view(self, layer_index: int) -> HexagonTensor:
        if self.released:
            raise DeviceRunnerError("I129 request state arena is released")
        if (
            type(layer_index) is not int
            or not 0 <= layer_index < i128_plan.I128_LAYER_COUNT
        ):
            raise DeviceRunnerError(f"I129 layer index refused: {layer_index!r}")
        return HexagonTensor(
            self._state_arena.storage,
            "uint8",
            (i128_plan.I128_MUTABLE_LAYER_BYTES,),
            byte_offset=layer_index * i128_plan.I128_MUTABLE_LAYER_BYTES,
        )

    def release(self) -> None:
        self._state_arena.release()


@dataclass
class ResidentDiagnosticSlab:
    """One reusable 36x768 fp32 destination-backed diagnostic arena."""

    _arena: HexagonTensor
    _context: HexagonDeviceContext
    next_step: int = 0
    active_step: int | None = None
    cursor: int = 0
    materialized: bool = False

    @property
    def released(self) -> bool:
        return self._arena.released


@dataclass
class ResidentKVSlab:
    """A MUTABLE, persistently-owned KV cache slab. The third resident kind.

    ``ResidentTensor`` and ``ResidentActivation`` are single-assignment values:
    an op consumes one and produces a new buffer, and a holder may assume the
    contents it saw are the contents it will keep seeing. **A KV slab breaks
    that assumption on purpose.** Mode 521 overwrites one row in place and the
    logical length grows, so two holders of the same slab observe different
    contents before and after an append.

    Three consequences, all deliberate:

    * ``append_pos`` is state the buffer cannot tell you. It lives here and is
      advanced only by :meth:`HexagonDeviceRunner.resident_kv_append_read`.
    * the allocation is fixed at ``[capacity, row_elems]`` while the readable
      prefix is ``[append_pos, row_elems]`` -- a logical length distinct from
      the allocation, which neither other kind carries.
    * a slab is a **view into an arena**, not its own allocation. The DSP
      registry is a fixed ``entries[64]`` array
      (``HELION_RESIDENT_REGISTRY_MAX``), and GPT-2 needs 24 slabs on top of 48
      projection bundles, which does not fit. Packing K and V into shared
      arenas is therefore mandatory, not an optimisation.

    Residency evidence for this kind must never be "same fd across invokes":
    a stale slab and a double-appended slab have exactly the same fd. Callers
    reporting residency must publish ``append_pos`` monotonicity and the
    capacity invariant as separate observable facts.
    """

    _arena: HexagonTensor
    _context: HexagonDeviceContext
    byte_offset: int
    capacity: int
    row_elems: int
    append_pos: int = 0

    @property
    def released(self) -> bool:
        return self._arena.released

    @property
    def logical_rows(self) -> int:
        """Rows actually written so far -- the readable prefix length."""
        return self.append_pos

    def identity(self) -> dict:
        """The observable facts a judge needs. fd alone is NOT residency."""
        storage = self._arena.storage
        return {
            "fd": storage.fd,
            "allocation_id": storage.allocation_id,
            "generation": storage.generation,
            "byte_offset": self.byte_offset,
            "capacity": self.capacity,
            "row_elems": self.row_elems,
            "append_pos": self.append_pos,
        }

    def release(self) -> None:
        self._arena.release()


@dataclass
class ResidentActivation:
    """A mode-516 asymmetric envelope retained in one resident context.

    It is an ownership handle, not residency evidence. Off-board code can
    inspect the descriptor call shape but cannot turn this host object into an
    identity/residency/adb verdict.
    """

    _envelope: HexagonTensor
    _context: HexagonDeviceContext
    m: int
    k: int
    _host_shape: tuple[int, ...] | None = None
    # F-A13.20: the four-family evidence COLLECTED FROM the resident call that
    # produced this envelope (identity/residency/adb/reply_stats). It is
    # populated from the run -- never asserted by this object, which remains an
    # ownership handle, not residency evidence. ``None`` on paths that did not
    # run the three-kernel chain (e.g. a bare handle); off-board it degrades to
    # a STRUCTURAL descriptor with every family NOT_MEASURED.
    helion_route_evidence: dict | None = None

    @property
    def released(self) -> bool:
        return self._envelope.released

    def release(self) -> None:
        self._envelope.release()


@dataclass
class _ResidentParameterBundle:
    """One mapping for one projection's packed weight plus optional bias."""

    buffer: HexagonTensor
    weight_bytes: int
    bias_offset: int | None
    bias_elements: int

    def views(self) -> tuple[HexagonTensor, HexagonTensor | None]:
        weight = HexagonTensor(
            self.buffer.storage, "int8", (self.weight_bytes,), byte_offset=0
        )
        bias = (
            None
            if self.bias_offset is None
            else HexagonTensor(
                self.buffer.storage,
                "fp32",
                (self.bias_elements,),
                byte_offset=self.bias_offset,
            )
        )
        return weight, bias


GPT2_LAYER_COUNT = 12
GPT2_PROJECTION_SHAPES = (
    (768, 2304),
    (768, 768),
    (768, 3072),
    (3072, 768),
)
GPT2_PROJECTION_COUNT = GPT2_LAYER_COUNT * len(GPT2_PROJECTION_SHAPES)
RESIDENT_REGISTRY_CAPACITY = 64


def resident_capacity_bound(
    projection_count: int = GPT2_PROJECTION_COUNT,
) -> dict[str, int]:
    """Structural mapping high-water for the projection-only resident route.

    Weight+bias share one mapping per projection. At the peak all parameter
    bundles are live together with the prior activation envelope and two
    transient outputs: pre-bias+final, or final+next-envelope. The two pairs do
    not overlap because pre-bias is released before next-envelope allocation.
    """
    if projection_count <= 0:
        raise DeviceRunnerError(
            f"projection_count must be positive, got {projection_count}"
        )
    parameter_buffers = projection_count
    activation_envelopes = 1
    transient_outputs = 2
    high_water = parameter_buffers + activation_envelopes + transient_outputs
    return {
        "projection_count": projection_count,
        "parameter_bundle_buffers": parameter_buffers,
        "activation_envelope_buffers": activation_envelopes,
        "transient_output_buffers": transient_outputs,
        "resident_buffer_high_water": high_water,
        "registry_capacity": RESIDENT_REGISTRY_CAPACITY,
        "registry_headroom": RESIDENT_REGISTRY_CAPACITY - high_water,
    }


def resident_gpt2_byte_bound(m: int = 1) -> dict[str, int]:
    """Structural byte high-water for GPT-2's 48 Q8 projections.

    This is the decode-token route (``M=1`` by default). It uses the canonical
    packed-blob geometry rather than allocating example weights. Every GPT-2
    projection has a bias, stored after its packed blob in the same bundle.
    """
    if m <= 0:
        raise DeviceRunnerError(f"M must be positive, got {m}")
    per_layer_parameter_bytes = 0
    max_parameter_bundle_bytes = 0
    transient_high_water = 0
    for k, n in GPT2_PROJECTION_SHAPES:
        weight_bytes = pf.blob_geometry(api.LAYOUT_Q8, k, n).total_bytes
        bundle_bytes = ((weight_bytes + 3) & ~3) + n * 4
        per_layer_parameter_bytes += bundle_bytes
        max_parameter_bundle_bytes = max(
            max_parameter_bundle_bytes, bundle_bytes
        )
        input_envelope_bytes = m * k + m * 8
        pre_and_final_bytes = 2 * m * n * 4
        final_and_output_bytes = m * n * 4 + m * n + m * 8
        transient_high_water = max(
            transient_high_water,
            input_envelope_bytes
            + max(pre_and_final_bytes, final_and_output_bytes),
        )
    parameter_bytes = GPT2_LAYER_COUNT * per_layer_parameter_bytes
    return {
        "M": m,
        "parameter_bundle_bytes": parameter_bytes,
        "max_parameter_bundle_bytes": max_parameter_bundle_bytes,
        "max_inline_bytes": hr.MAX_INLINE_BYTES,
        "max_inline_headroom": hr.MAX_INLINE_BYTES - max_parameter_bundle_bytes,
        "transient_bytes_high_water": transient_high_water,
        "resident_bytes_high_water": parameter_bytes + transient_high_water,
    }


class DeviceRunnerError(RuntimeError):
    """The device path could not run. Never downgraded to a host result."""


def _freeze_close_value(value: object) -> object:
    """Make JSON-like transport evidence immutable without losing content."""
    if isinstance(value, dict):
        return tuple(
            (str(key), _freeze_close_value(item))
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        )
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_close_value(item) for item in value)
    return value


def _thaw_close_value(value: object) -> object:
    """Return a defensive JSON-compatible copy of frozen close evidence."""
    if isinstance(value, tuple):
        if all(
            isinstance(item, tuple)
            and len(item) == 2
            and isinstance(item[0], str)
            for item in value
        ):
            return {
                item[0]: _thaw_close_value(item[1])
                for item in value
            }
        return [_thaw_close_value(item) for item in value]
    return value


@dataclass(frozen=True, slots=True)
class DeviceRunnerCloseReceipt:
    """Terminal, immutable proof of the cleanup this runner actually owned."""

    schema: str
    closed: bool
    cleanup_succeeded: bool
    workdir: str
    workdir_owned: bool
    workdir_existed_before_close: bool
    workdir_removed: bool
    workdir_exists_after_close: bool
    live_allocations_before_reset: tuple[str, ...]
    live_allocations_after_reset: tuple[str, ...]
    resident_session_present: bool
    resident_session_close_stats: object
    resident_session_state: str | None
    resident_process_absent: bool | None
    resident_ready_pid: int | None
    legacy_session_close_stats: object
    remote_cleanup_claimed: bool
    failures: tuple[str, ...]

    def as_dict(self) -> dict[str, object]:
        """Return mutable evidence whose mutation cannot alter this receipt."""
        return {
            "schema": self.schema,
            "closed": self.closed,
            "cleanup_succeeded": self.cleanup_succeeded,
            "workdir": self.workdir,
            "workdir_owned": self.workdir_owned,
            "workdir_existed_before_close": self.workdir_existed_before_close,
            "workdir_removed": self.workdir_removed,
            "workdir_exists_after_close": self.workdir_exists_after_close,
            "live_allocations_before_reset": list(
                self.live_allocations_before_reset
            ),
            "live_allocations_after_reset": list(
                self.live_allocations_after_reset
            ),
            "resident_session_present": self.resident_session_present,
            "resident_session_close_stats": _thaw_close_value(
                self.resident_session_close_stats
            ),
            "resident_session_state": self.resident_session_state,
            "resident_process_absent": self.resident_process_absent,
            "resident_ready_pid": self.resident_ready_pid,
            "legacy_session_close_stats": _thaw_close_value(
                self.legacy_session_close_stats
            ),
            # I143 certifies the host-owned workdir and process lifecycle. The
            # deployed session directory is intentionally outside this claim.
            "remote_cleanup_claimed": self.remote_cleanup_claimed,
            "failures": list(self.failures),
        }


class HexagonDeviceRunner:
    """Compiles once per kernel, opens one session per build, invokes many times.

    ``counters=True`` (the default) builds the diagnostic variant, whose out0
    carries a 24-byte counter tail beyond the ``[M, N]`` result. The tensor
    handed back is still exactly ``[M, N]`` float32 -- the tail is evidence, not
    output -- and ``counters=False`` gives the strict production buffer contract.
    """

    def __init__(self, cfg: DeviceConfig | None = None, *,
                 workdir: Path | None = None, counters: bool = True,
                 resident_context: HexagonDeviceContext | None = None) -> None:
        self.cfg = cfg or DeviceConfig.from_env()
        self._owns_root = workdir is None
        self.root = Path(
            tempfile.mkdtemp(prefix="helion_qapi_")
            if workdir is None else workdir
        )
        # The destructive target is the exact path returned by mkdtemp, never
        # the mutable public ``root`` attribute. Reassigning ``root`` must not
        # turn close() into an arbitrary-directory deletion primitive.
        self._initial_root = self.root
        self._owned_root = self.root if self._owns_root else None
        self.io = self.root / "io"
        self.io.mkdir(parents=True, exist_ok=True)
        self.counters = counters
        self._builds: dict[str, _Build] = {}
        self._sessions: dict[str, hr.ResidentSession] = {}
        self._runner_bin: Path | None = None
        self._closed = False
        self._close_receipt: DeviceRunnerCloseReceipt | None = None
        # F-A8: the generic resident route owns a resident-only skel/session,
        # not a legacy fused-mode build. ``resident_context`` is an explicit
        # injection seam for board-free structural tests; production lazily
        # constructs the real ResidentSession on first opted-in call.
        self._resident_context = resident_context
        self._resident_session: hr.ResidentSession | None = None
        self._resident_parameters: dict[str, _ResidentParameterBundle] = {}
        # Headroom under HELION_MAX_INLINE_BYTES: buffer_alloc past it
        # calls protocol_abort and kills the session, so weight arenas
        # are packed to stay below it.
        self._weight_arena_bytes = 4 * 1024 * 1024 - 65536
        self.stats = {"kernel_builds": 0, "kernel_cache_hits": 0,
                      "sessions_opened": 0, "session_reuses": 0, "invocations": 0,
                      "weight_uploads": 0}
        # Packed weights are owned by the CALLER, so this process does not own
        # their bytes -- but it records which ones it has already seen, which is
        # what makes "host packed hit" a checkable claim rather than an inference
        # from the handle being the same object. Whether a weight is RESIDENT on
        # the device is a separate question answered by the session.
        self._seen_blobs: set[str] = set()
        # handle cache id -> the id the DEVICE derived for those bytes
        self._device_ids: dict[str, str] = {}
        # "host_packed" and "device_weight" are two DIFFERENT caches and are
        # never merged into one flag: host_packed says this process has seen the
        # handle, device_weight says the live session still holds its bytes.
        self._last = {"kernel": None, "session": None,
                      "host_packed": None, "device_weight": None}

    # -- artifacts ------------------------------------------------------------
    def _require_not_closed(self, operation: str) -> None:
        if self._closed:
            raise DeviceRunnerError(
                f"cannot {operation}: HexagonDeviceRunner is closed"
            )

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def workdir_owned(self) -> bool:
        return self._owns_root

    @property
    def close_receipt(self) -> DeviceRunnerCloseReceipt | None:
        return self._close_receipt

    def _runner(self) -> Path:
        self._require_not_closed("build or access the runner artifact")
        if self._runner_bin is None:
            self._runner_bin = hr.build_runner(self.root / "runner").path
        return self._runner_bin

    def build_for(self, mode: int, *, hvx: bool = True,
                  fast_fake: bool = False) -> _Build:
        """Cross-compile, or reuse an artifact whose key is unchanged."""
        import time

        self._require_not_closed("build a device kernel")
        key = api.kernel_build_key(mode, hvx=hvx, fast_fake=fast_fake,
                                   arch=rt.SUPPORTED_ARCH)
        cid = key.cache_id
        if cid in self._builds:
            self.stats["kernel_cache_hits"] += 1
            self._last["kernel"] = "hit"
            return self._builds[cid]
        self._last["kernel"] = "miss"
        src = fused.kernel_c(mode)
        dev = hx.device_dir()
        t0 = time.time()
        res = hx.cross_compile_skel(
            src, fused.adapter_c(mode, hvx=hvx, with_counters=self.counters),
            self.root / f"build_{cid[:12]}",
            # Declared per mode: the fused kernels read helion_f32_epilogue.h
            # for the scale contract, and mode 18 also compiles the shared VTCM
            # helper. Both were outside the fingerprint, so editing either left
            # every previously built .so loadable and silently wrong.
            dependencies=[dev / n for n in fused.dependency_headers(mode)],
            support_sources=[dev / n for n in fused.support_sources(mode)])
        b = _Build(so_path=res.so_path, build_id=res.build_id, cache_id=cid,
                   compile_s=time.time() - t0,
                   skel_bytes=res.so_path.stat().st_size,
                   generated_c_bytes=len(src))
        self._builds[cid] = b
        self.stats["kernel_builds"] += 1
        return b

    def _session(self, b: _Build) -> hr.ResidentSession:
        self._require_not_closed("open or access a device session")
        s = self._sessions.get(b.cache_id)
        if s is not None and s.state is hr.SessionState.OPEN:
            self.stats["session_reuses"] += 1
            self._last["session"] = "hit"
            return s
        self._last["session"] = "miss"
        if s is not None:
            # A dead session must not be silently replaced under the same
            # identity -- it is dropped and a new one is opened explicitly.
            self._sessions.pop(b.cache_id, None)
        s = hr.ResidentSession(self.cfg, b.so_path, self._runner(),
                               f"qapi_{b.cache_id[:12]}")
        s.open()
        self._sessions[b.cache_id] = s
        self.stats["sessions_opened"] += 1
        return s

    def _resident_context_for_call(self) -> HexagonDeviceContext:
        """Return the one generic-resident context owned by this runner."""
        self._require_not_closed("open or access a resident context")
        if self._resident_context is not None:
            return self._resident_context
        built = hx.cross_compile_skel(
            "/* fixed resident kernels; no JIT kernel source */\n",
            "",
            self.root / "resident_build",
            omit_adapter_c=True,
            resident_only=True,
        )
        sess = hr.ResidentSession(
            self.cfg,
            built.so_path,
            self._runner(),
            f"qapi_resident_{built.build_id}",
        )
        sess.open()
        self._resident_session = sess
        self._resident_context = HexagonDeviceContext(sess)
        self.stats["sessions_opened"] += 1
        return self._resident_context

    @staticmethod
    def _resident_qparam_bytes(
        scale: np.ndarray, zero_point_u8: np.ndarray, m: int
    ) -> bytes:
        scale32 = np.ascontiguousarray(scale, dtype=np.float32)
        zp32 = np.ascontiguousarray(zero_point_u8, dtype=np.int32)
        if scale32.shape != (m,):
            raise DeviceRunnerError(
                f"resident activation scale must be [{m}], got {scale32.shape}"
            )
        if zp32.shape != (m,):
            raise DeviceRunnerError(
                f"resident uint8 zero point must be [{m}], got {zp32.shape}"
            )
        if np.any(zp32 < 0) or np.any(zp32 > 255):
            raise DeviceRunnerError("resident uint8 zero point must be in [0, 255]")
        return zp32.tobytes() + scale32.tobytes()

    def _resident_parameter_views(
        self,
        allocator: HexagonAllocator,
        handle: api.PackedWeightHandle,
        bias: np.ndarray | None,
    ) -> tuple[HexagonTensor, HexagonTensor | None]:
        """Return weight/bias views over one persistent allocation.

        One mapping per projection keeps GPT-2's 48 projection parameters below
        the frozen 64-entry registry. Separate weight and bias allocations would
        require 96 persistent entries before any activation/output existed.
        """
        bias32: np.ndarray | None = None
        if bias is not None:
            bias32 = np.ascontiguousarray(bias, dtype=np.float32)
            if bias32.shape != (handle.n,):
                raise DeviceRunnerError(
                    f"resident bias must be [{handle.n}], got {bias32.shape}"
                )
        bias_key = (
            "none"
            if bias32 is None
            else hashlib.sha256(bias32.tobytes()).hexdigest()
        )
        key = f"{handle.cache_id}:{bias_key}"
        bundle = self._resident_parameters.get(key)
        if bundle is None or bundle.buffer.released:
            bias_offset = None
            payload = handle.blob
            if bias32 is not None:
                bias_offset = (len(handle.blob) + 3) & ~3
                payload = (
                    handle.blob
                    + bytes(bias_offset - len(handle.blob))
                    + bias32.tobytes()
                )
            buffer = allocator.copy_from_host(
                payload, (len(payload),), "uint8"
            )
            bundle = _ResidentParameterBundle(
                buffer=buffer,
                weight_bytes=len(handle.blob),
                bias_offset=bias_offset,
                bias_elements=0 if bias32 is None else handle.n,
            )
            self._resident_parameters[key] = bundle
        return bundle.views()

    def resident_ln_param_arena(
        self, pairs: "list[tuple[np.ndarray, np.ndarray]]"
    ) -> "list[ResidentLNParams]":
        """Stage many LayerNorm gamma/beta pairs into ONE allocation.

        Parameters, like a projection's packed weight, should be staged once and
        reused -- staging them per invoke cost 4 H2D per block, 48 per token at
        12 layers. But giving each pair its own allocation trades that traffic
        for a registry entry per LayerNorm: GPT-2 needs 25, and 48 projection
        bundles + 2 KV arenas + 25 is 75 of the 64 available. One arena spends
        one entry for all of them.
        """
        if not pairs:
            raise DeviceRunnerError("resident_ln_param_arena needs at least one pair")
        payload = b""
        offsets = []
        for gamma, beta in pairs:
            g = np.ascontiguousarray(gamma, dtype=np.float32).reshape(-1)
            b = np.ascontiguousarray(beta, dtype=np.float32).reshape(-1)
            if g.shape[0] != b.shape[0]:
                raise DeviceRunnerError(
                    f"gamma/beta length mismatch {g.shape[0]} vs {b.shape[0]}"
                )
            offsets.append((len(payload), g.shape[0]))
            payload += g.tobytes() + b.tobytes()
        ctx = self._resident_context_for_call()
        arena = HexagonAllocator(ctx).copy_from_host(
            payload, (len(payload),), "uint8"
        )
        return [ResidentLNParams(arena, ctx, off, n) for off, n in offsets]

    def resident_weight_arena(
        self,
        handles: "list[api.PackedWeightHandle]",
        biases: "list[np.ndarray | None] | None" = None,
    ) -> "list[ResidentWeights]":
        """Stage several projections' parameters into ONE allocation.

        Additive: the per-projection path in ``_resident_parameter_views`` is
        untouched, so the legacy resident route keeps its current allocation
        shape. Callers that need the registry headroom -- a twelve-layer decode
        does -- opt into this instead.
        """
        if not handles:
            raise DeviceRunnerError("resident_weight_arena needs at least one handle")
        if biases is None:
            biases = [None] * len(handles)
        if len(biases) != len(handles):
            raise DeviceRunnerError("handles and biases differ in length")
        # Two budgets pull opposite ways and BOTH bind. The registry wants few
        # large allocations (entries[64]); buffer_alloc refuses anything over
        # HELION_MAX_INLINE_BYTES and kills the session doing it. GPT-2's 48
        # projections are 83.54 MiB, so one arena per layer is 6.96 MiB and
        # fatal, while one per projection is 48 entries and overflows.
        #
        # This packs greedily in the order given. For GPT-2's per-layer order
        # (c_attn, attn c_proj, c_fc, mlp c_proj) that yields 3 bins per layer,
        # so 36 arenas for 12 layers, measured high-water 57 of 64. A global
        # bin-packing across layers would reach 21, but 36 fits and the greedy
        # order is the one callers actually use; the number is an outcome of
        # the cap and the input order, not a target.
        out: list[ResidentWeights] = []
        batch_handles: list = []
        batch_biases: list = []
        batch_bytes = 0
        for handle, bias in zip(handles, biases):
            need = len(handle.blob) + 4
            if bias is not None:
                need += int(np.asarray(bias).size) * 4 + 4
            if batch_handles and batch_bytes + need > self._weight_arena_bytes:
                out.extend(self._stage_weight_arena(batch_handles, batch_biases))
                batch_handles, batch_biases, batch_bytes = [], [], 0
            if need > self._weight_arena_bytes:
                raise DeviceRunnerError(
                    f"projection needs {need} bytes, over the "
                    f"{self._weight_arena_bytes}-byte allocation cap"
                )
            batch_handles.append(handle)
            batch_biases.append(bias)
            batch_bytes += need
        if batch_handles:
            out.extend(self._stage_weight_arena(batch_handles, batch_biases))
        return out

    def resident_embedding_arena(
        self,
        token_embedding: np.ndarray,
        position_embedding: np.ndarray,
    ) -> ResidentEmbeddingArena:
        """Stage immutable GPT-2 embedding tables using bounded H2D chunks."""

        specs = (
            ("token_embedding", token_embedding, (50257, 768)),
            ("position_embedding", position_embedding, (1024, 768)),
        )
        for name, value, shape in specs:
            if not isinstance(value, np.ndarray):
                raise DeviceRunnerError(f"{name} must be an explicit numpy.ndarray")
            if value.dtype != np.float32 or value.shape != shape:
                raise DeviceRunnerError(
                    f"{name} must be immutable C-contiguous float32{shape}, "
                    f"got dtype={value.dtype}, shape={value.shape}"
                )
            if not value.flags.c_contiguous:
                raise DeviceRunnerError(f"{name} must be C-contiguous")
            if value.flags.writeable:
                raise DeviceRunnerError(f"{name} must be immutable")
            flat = value.reshape(-1)
            # Bound validation scratch while scanning the 147 MiB WTE.  The
            # generation binder already checks this, but this public staging
            # API must fail closed independently when called directly.
            for offset in range(0, flat.size, 1024 * 1024):
                if not bool(np.isfinite(flat[offset:offset + 1024 * 1024]).all()):
                    raise DeviceRunnerError(f"{name} must contain only finite values")
        ctx = self._resident_context_for_call()
        allocator = HexagonAllocator(ctx)
        wte = wpe = None
        try:
            wte = allocator.copy_from_host_chunked(
                memoryview(token_embedding), (50257, 768), "fp32"
            )
            wpe = allocator.copy_from_host_chunked(
                memoryview(position_embedding), (1024, 768), "fp32"
            )
            return ResidentEmbeddingArena(wte, wpe, ctx)
        except BaseException:
            if wpe is not None and not wpe.released:
                wpe.release()
            if wte is not None and not wte.released:
                wte.release()
            raise

    @staticmethod
    def _validate_i128_layer_material(
        layer_index: int, material: ResidentI128LayerMaterial
    ) -> None:
        if not isinstance(material, ResidentI128LayerMaterial):
            raise DeviceRunnerError(
                f"I128 layer {layer_index} material has wrong type"
            )
        sections = {
            name: (offset, span)
            for name, offset, span in i128_plan.I128_BUNDLE_LAYOUT
        }
        weights = {
            "c_attn_weight": material.c_attn_weight,
            "attn_cproj_weight": material.attn_cproj_weight,
            "c_fc_weight": material.c_fc_weight,
            "mlp_cproj_weight": material.mlp_cproj_weight,
        }
        for name, handle in weights.items():
            if not isinstance(handle, api.PackedWeightHandle):
                raise DeviceRunnerError(
                    f"I128 layer {layer_index} {name} must be a packed handle"
                )
            handle.validate()
            expected_k, expected_n = i128_plan.I128_WEIGHT_GEOMETRY[name]
            offset, span = sections[name]
            if (
                handle.layout_id != api.LAYOUT_Q8
                or (handle.k, handle.n) != (expected_k, expected_n)
                or len(handle.blob) != span
            ):
                raise DeviceRunnerError(
                    f"I128 layer {layer_index} {name} geometry/layout refused"
                )

        arrays = {
            "c_attn_bias": (material.c_attn_bias, 2304),
            "attn_cproj_bias": (material.attn_cproj_bias, 768),
            "c_fc_bias": (material.c_fc_bias, 3072),
            "mlp_cproj_bias": (material.mlp_cproj_bias, 768),
            "ln1_gamma": (material.ln1_gamma, 768),
            "ln1_beta": (material.ln1_beta, 768),
            "ln2_gamma": (material.ln2_gamma, 768),
            "ln2_beta": (material.ln2_beta, 768),
        }
        for name, (value, elements) in arrays.items():
            if (
                not isinstance(value, np.ndarray)
                or value.dtype != np.float32
                or value.shape != (elements,)
                or not value.flags.c_contiguous
                or value.flags.writeable
                or not bool(np.isfinite(value).all())
            ):
                raise DeviceRunnerError(
                    f"I128 layer {layer_index} {name} must be finite "
                    f"immutable C-contiguous float32[{elements}]"
                )
            offset, span = sections[name]
            raw = memoryview(value).cast("B")
            if raw.nbytes != span:
                raise DeviceRunnerError(
                    f"I128 layer {layer_index} {name} span drift"
                )
        return None

    @classmethod
    def _i128_bundle_payload(
        cls, layer_index: int, material: ResidentI128LayerMaterial
    ) -> bytearray:
        block_plan = i128_plan.I128BlockPlan(
            layer_index=layer_index,
            capacity=i128_plan.I128_KV_CAPACITY,
            hidden_size=i128_plan.I128_ROW_ELEMENTS,
            bundle_bytes=i128_plan.I128_BUNDLE_BYTES,
            mutable_bytes=i128_plan.I128_MUTABLE_LAYER_BYTES,
        )
        payload = bytearray(i128_plan.I128_BUNDLE_BYTES)
        payload[:i128_plan.I128_HEADER_BYTES] = block_plan.bundle_header()
        sections = {
            name: (offset, span)
            for name, offset, span in i128_plan.I128_BUNDLE_LAYOUT
        }
        weights = {
            "c_attn_weight": material.c_attn_weight,
            "attn_cproj_weight": material.attn_cproj_weight,
            "c_fc_weight": material.c_fc_weight,
            "mlp_cproj_weight": material.mlp_cproj_weight,
        }
        for name, handle in weights.items():
            offset, span = sections[name]
            payload[offset:offset + span] = handle.blob
        arrays = {
            "c_attn_bias": material.c_attn_bias,
            "attn_cproj_bias": material.attn_cproj_bias,
            "c_fc_bias": material.c_fc_bias,
            "mlp_cproj_bias": material.mlp_cproj_bias,
            "ln1_gamma": material.ln1_gamma,
            "ln1_beta": material.ln1_beta,
            "ln2_gamma": material.ln2_gamma,
            "ln2_beta": material.ln2_beta,
        }
        for name, value in arrays.items():
            offset, span = sections[name]
            payload[offset:offset + span] = memoryview(value).cast("B")
        return payload

    def resident_i128_block_arenas(
        self, materials: "list[ResidentI128LayerMaterial]"
    ) -> ResidentI128BlockArenas:
        """Stage 12 block bundles/state slots in exactly two resident arenas.

        Each 7.3 MiB layer payload is constructed and discarded independently,
        and every H2D write is at most 4 MiB. No 88 MiB aggregate host copy is
        formed. The mutable arena starts with twelve committed_length=0 headers
        and zero K/V/scratch.
        """

        if (
            not isinstance(materials, list)
            or len(materials) != i128_plan.I128_LAYER_COUNT
        ):
            raise DeviceRunnerError(
                f"I128 staging needs exactly {i128_plan.I128_LAYER_COUNT} layers"
            )
        # Validate all twelve layers before allocation or the first H2D. A bad
        # layer 11 may not leave ten earlier layers externally staged.
        for layer_index, material in enumerate(materials):
            self._validate_i128_layer_material(layer_index, material)
        ctx = self._resident_context_for_call()
        allocator = HexagonAllocator(ctx)
        bundle_arena = state_arena = None
        chunk_bytes = min(hr.MAX_INLINE_BYTES, 4 * 1024 * 1024)
        try:
            bundle_arena = allocator.empty(
                (i128_plan.I128_LAYER_COUNT * i128_plan.I128_BUNDLE_BYTES,),
                "uint8",
            )
            state_arena = allocator.empty(
                (
                    i128_plan.I128_LAYER_COUNT
                    * i128_plan.I128_MUTABLE_LAYER_BYTES,
                ),
                "uint8",
            )
            for layer_index, material in enumerate(materials):
                payload = self._i128_bundle_payload(layer_index, material)
                source = memoryview(payload)
                base = layer_index * i128_plan.I128_BUNDLE_BYTES
                for offset in range(0, len(payload), chunk_bytes):
                    ctx.buffer_copy_h2d(
                        bundle_arena.storage,
                        source[offset:offset + chunk_bytes],
                        base + offset,
                    )
                state_payload = bytearray(i128_plan.I128_MUTABLE_LAYER_BYTES)
                block_plan = i128_plan.I128BlockPlan(
                    layer_index=layer_index,
                    capacity=i128_plan.I128_KV_CAPACITY,
                    hidden_size=i128_plan.I128_ROW_ELEMENTS,
                    bundle_bytes=i128_plan.I128_BUNDLE_BYTES,
                    mutable_bytes=i128_plan.I128_MUTABLE_LAYER_BYTES,
                )
                state_payload[:i128_plan.I128_HEADER_BYTES] = (
                    block_plan.state_header(0)
                )
                state_base = layer_index * i128_plan.I128_MUTABLE_LAYER_BYTES
                ctx.buffer_copy_h2d(
                    state_arena.storage, memoryview(state_payload), state_base
                )
            return ResidentI128BlockArenas(
                bundle_arena,
                state_arena,
                ctx,
                set(),
                [0] * i128_plan.I128_LAYER_COUNT,
            )
        except BaseException:
            if state_arena is not None and not state_arena.released:
                state_arena.release()
            if bundle_arena is not None and not bundle_arena.released:
                bundle_arena.release()
            raise

    def resident_i128_block_q8_m1(
        self,
        arenas: ResidentI128BlockArenas,
        layer_index: int,
        position: int,
        hidden: ResidentTensor,
    ) -> ResidentTensor:
        """Opt-in one-layer mode-533 seam; one invoke, no intermediate wire."""

        if not isinstance(arenas, ResidentI128BlockArenas) or arenas.released:
            raise DeviceRunnerError("I128 mode-533 needs live block arenas")
        if (
            type(layer_index) is not int
            or not 0 <= layer_index < i128_plan.I128_LAYER_COUNT
            or type(position) is not int
            or not 0 <= position < i128_plan.I128_KV_CAPACITY
        ):
            raise DeviceRunnerError("I128 layer/position refused")
        if arenas.is_poisoned(layer_index):
            raise DeviceRunnerError(
                f"I128 layer {layer_index} state is poisoned after failed invoke"
            )
        if position != arenas._committed_lengths[layer_index]:
            raise DeviceRunnerError(
                f"I128 layer {layer_index} position {position} disagrees with "
                f"host committed mirror {arenas._committed_lengths[layer_index]}"
            )
        if (
            not isinstance(hidden, ResidentTensor)
            or hidden.released
            or hidden.m != 1
            or hidden.n != i128_plan.I128_ROW_ELEMENTS
            or hidden._tensor.dtype != "fp32"
            or hidden._tensor.shape != (1, i128_plan.I128_ROW_ELEMENTS)
        ):
            raise DeviceRunnerError("I128 mode-533 needs live fp32[1,768] hidden")
        ctx = self._resident_context_for_call()
        if arenas._context is not ctx or hidden._context is not ctx:
            raise DeviceRunnerError("I128 operands belong to another context")
        bundle = state = output = None
        invoke_entered = False
        try:
            bundle, state = arenas.views(layer_index)
            output = HexagonAllocator(ctx).empty(
                (1, i128_plan.I128_ROW_ELEMENTS), "fp32"
            )
            invoke_entered = True
            ctx.invoke_resident(
                i128_plan.I128_KERNEL_ID,
                [bundle.desc(), state.desc(), hidden._tensor.desc()],
                output.desc(),
                mode=i128_plan.I128_MODE,
                M=position,
                N=i128_plan.I128_KV_CAPACITY,
                K=i128_plan.I128_ROW_ELEMENTS,
                eps=float(i128_plan.I128_EPS),
            )
            arenas._committed_lengths[layer_index] = position + 1
            return ResidentTensor(
                output, ctx, 1, i128_plan.I128_ROW_ELEMENTS
            )
        except BaseException:
            if invoke_entered:
                arenas._poisoned_layers.add(layer_index)
            if output is not None:
                output.release()
            raise
        finally:
            if state is not None:
                state.release()
            if bundle is not None:
                bundle.release()

    def resident_i129_immutable_block_arena(
        self, materials: "list[ResidentI128LayerMaterial]"
    ) -> ResidentI128ImmutableBlockArena:
        """Cold-stage the I128 immutable bundles in one session allocation."""

        if (
            not isinstance(materials, list)
            or len(materials) != i128_plan.I128_LAYER_COUNT
        ):
            raise DeviceRunnerError(
                f"I129 immutable staging needs {i128_plan.I128_LAYER_COUNT} layers"
            )
        for layer_index, material in enumerate(materials):
            self._validate_i128_layer_material(layer_index, material)
        ctx = self._resident_context_for_call()
        arena = None
        chunk_bytes = min(hr.MAX_INLINE_BYTES, 4 * 1024 * 1024)
        try:
            arena = HexagonAllocator(ctx).empty(
                (i128_plan.I128_LAYER_COUNT * i128_plan.I128_BUNDLE_BYTES,),
                "uint8",
            )
            for layer_index, material in enumerate(materials):
                payload = self._i128_bundle_payload(layer_index, material)
                source = memoryview(payload)
                base = layer_index * i128_plan.I128_BUNDLE_BYTES
                for offset in range(0, len(payload), chunk_bytes):
                    ctx.buffer_copy_h2d(
                        arena.storage,
                        source[offset:offset + chunk_bytes],
                        base + offset,
                    )
            return ResidentI128ImmutableBlockArena(arena, ctx)
        except BaseException:
            if arena is not None and not arena.released:
                arena.release()
            raise

    def resident_i129_request_state_arena(
        self,
    ) -> ResidentI128RequestStateArena:
        """Create one clean 12-layer mutable state owner for a warm request."""

        ctx = self._resident_context_for_call()
        arena = None
        try:
            arena = HexagonAllocator(ctx).empty(
                (
                    i128_plan.I128_LAYER_COUNT
                    * i128_plan.I128_MUTABLE_LAYER_BYTES,
                ),
                "uint8",
            )
            for layer_index in range(i128_plan.I128_LAYER_COUNT):
                payload = bytearray(i128_plan.I128_MUTABLE_LAYER_BYTES)
                plan = i128_plan.I128BlockPlan(
                    layer_index=layer_index,
                    capacity=i128_plan.I128_KV_CAPACITY,
                    hidden_size=i128_plan.I128_ROW_ELEMENTS,
                    bundle_bytes=i128_plan.I128_BUNDLE_BYTES,
                    mutable_bytes=i128_plan.I128_MUTABLE_LAYER_BYTES,
                )
                payload[:i128_plan.I128_HEADER_BYTES] = plan.state_header(0)
                ctx.buffer_copy_h2d(
                    arena.storage,
                    memoryview(payload),
                    layer_index * i128_plan.I128_MUTABLE_LAYER_BYTES,
                )
            return ResidentI128RequestStateArena(
                arena, ctx, set(), [0] * i128_plan.I128_LAYER_COUNT
            )
        except BaseException:
            if arena is not None and not arena.released:
                arena.release()
            raise

    def resident_i129_block_q8_m1(
        self,
        immutable: ResidentI128ImmutableBlockArena,
        state: ResidentI128RequestStateArena,
        layer_index: int,
        position: int,
        hidden: ResidentTensor,
    ) -> ResidentTensor:
        """One mode-533 invoke over borrowed immutable and request-local state."""

        if (
            not isinstance(immutable, ResidentI128ImmutableBlockArena)
            or immutable.released
            or not isinstance(state, ResidentI128RequestStateArena)
            or state.released
        ):
            raise DeviceRunnerError("I129 mode-533 needs live immutable/state owners")
        if (
            type(layer_index) is not int
            or not 0 <= layer_index < i128_plan.I128_LAYER_COUNT
            or type(position) is not int
            or not 0 <= position < i128_plan.I128_KV_CAPACITY
        ):
            raise DeviceRunnerError("I129 layer/position refused")
        if state.is_poisoned(layer_index):
            raise DeviceRunnerError(
                f"I129 request layer {layer_index} is poisoned after failed invoke"
            )
        if position != state._committed_lengths[layer_index]:
            raise DeviceRunnerError(
                f"I129 layer {layer_index} position {position} disagrees with "
                f"request committed mirror {state._committed_lengths[layer_index]}"
            )
        if (
            not isinstance(hidden, ResidentTensor)
            or hidden.released
            or hidden.m != 1
            or hidden.n != i128_plan.I128_ROW_ELEMENTS
            or hidden._tensor.dtype != "fp32"
            or hidden._tensor.shape != (1, i128_plan.I128_ROW_ELEMENTS)
        ):
            raise DeviceRunnerError("I129 mode-533 needs live fp32[1,768] hidden")
        ctx = self._resident_context_for_call()
        if (
            immutable._context is not ctx
            or state._context is not ctx
            or hidden._context is not ctx
        ):
            raise DeviceRunnerError("I129 operands belong to another context")
        bundle = state_view = output = None
        invoke_entered = False
        try:
            bundle = immutable.view(layer_index)
            state_view = state.view(layer_index)
            output = HexagonAllocator(ctx).empty(
                (1, i128_plan.I128_ROW_ELEMENTS), "fp32"
            )
            invoke_entered = True
            ctx.invoke_resident(
                i128_plan.I128_KERNEL_ID,
                [bundle.desc(), state_view.desc(), hidden._tensor.desc()],
                output.desc(),
                mode=i128_plan.I128_MODE,
                M=position,
                N=i128_plan.I128_KV_CAPACITY,
                K=i128_plan.I128_ROW_ELEMENTS,
                eps=float(i128_plan.I128_EPS),
            )
            state._committed_lengths[layer_index] = position + 1
            return ResidentTensor(output, ctx, 1, i128_plan.I128_ROW_ELEMENTS)
        except BaseException:
            if invoke_entered:
                state._poisoned_layers.add(layer_index)
            if output is not None:
                output.release()
            raise
        finally:
            if state_view is not None:
                state_view.release()
            if bundle is not None:
                bundle.release()

    def resident_i131_profile_block_q8_m1(
        self,
        immutable: ResidentI128ImmutableBlockArena,
        state: ResidentI128RequestStateArena,
        layer_index: int,
        position: int,
        hidden: ResidentTensor,
    ) -> tuple[np.ndarray, i128_plan.I131ProfileRecord]:
        """Diagnostic mode 534: one block plus device-authored stage pcycles.

        The diagnostic output is deliberately materialized as one 3,328-byte
        packet. It is not a production hot-path API and never performs a
        partial D2H from the mutable state arena.
        """

        if (
            not isinstance(immutable, ResidentI128ImmutableBlockArena)
            or immutable.released
            or not isinstance(state, ResidentI128RequestStateArena)
            or state.released
        ):
            raise DeviceRunnerError("I131 profiling needs live immutable/state")
        if (
            type(layer_index) is not int
            or not 0 <= layer_index < i128_plan.I128_LAYER_COUNT
            or type(position) is not int
            or not 0 <= position < i128_plan.I128_KV_CAPACITY
        ):
            raise DeviceRunnerError("I131 layer/position refused")
        if state.is_poisoned(layer_index):
            raise DeviceRunnerError(f"I131 layer {layer_index} state is poisoned")
        if position != state._committed_lengths[layer_index]:
            raise DeviceRunnerError(
                f"I131 layer {layer_index} position {position} disagrees with "
                f"request committed mirror {state._committed_lengths[layer_index]}"
            )
        if (
            not isinstance(hidden, ResidentTensor)
            or hidden.released
            or hidden.m != 1
            or hidden.n != i128_plan.I128_ROW_ELEMENTS
            or hidden._tensor.dtype != "fp32"
            or hidden._tensor.shape != (1, i128_plan.I128_ROW_ELEMENTS)
        ):
            raise DeviceRunnerError("I131 needs live fp32[1,768] hidden")
        ctx = self._resident_context_for_call()
        if (
            immutable._context is not ctx
            or state._context is not ctx
            or hidden._context is not ctx
        ):
            raise DeviceRunnerError("I131 operands belong to another context")

        bundle = state_view = packet = None
        invoke_entered = False
        try:
            bundle = immutable.view(layer_index)
            state_view = state.view(layer_index)
            packet = HexagonAllocator(ctx).empty(
                (i128_plan.I131_PACKET_BYTES,), "uint8"
            )
            invoke_entered = True
            ctx.invoke_resident(
                i128_plan.I131_KERNEL_ID,
                [bundle.desc(), state_view.desc(), hidden._tensor.desc()],
                packet.desc(),
                mode=i128_plan.I131_MODE,
                M=position,
                N=i128_plan.I128_KV_CAPACITY,
                K=i128_plan.I128_ROW_ELEMENTS,
                eps=float(i128_plan.I128_EPS),
            )
            raw = HexagonAllocator(ctx).copy_to_host(packet)
            if len(raw) != i128_plan.I131_PACKET_BYTES:
                raise DeviceRunnerError("I131 packet byte length drift")
            hidden_out = np.frombuffer(
                raw[:i128_plan.I128_HIDDEN_BYTES], dtype="<f4"
            ).reshape(1, i128_plan.I128_ROW_ELEMENTS).copy()
            profile = i128_plan.parse_i131_profile_record(
                bytes(raw[i128_plan.I128_HIDDEN_BYTES:])
            )
            if profile.layer_index != layer_index or profile.position != position:
                raise DeviceRunnerError("I131 profile identity mismatch")
            state._committed_lengths[layer_index] = position + 1
            return hidden_out, profile
        except BaseException:
            if invoke_entered and state._committed_lengths[layer_index] == position:
                state._poisoned_layers.add(layer_index)
            raise
        finally:
            if packet is not None and not packet.released:
                packet.release()
            if state_view is not None:
                state_view.release()
            if bundle is not None:
                bundle.release()

    def resident_embedding_lookup_add(
        self,
        arena: ResidentEmbeddingArena,
        token_id: int,
        position: int,
    ) -> ResidentTensor:
        """Mode 530: produce resident WTE[token_id] + WPE[position]."""

        if not isinstance(arena, ResidentEmbeddingArena) or arena.released:
            raise DeviceRunnerError("embedding lookup needs a live embedding arena")
        if type(token_id) is not int or not 0 <= token_id < 50257:
            raise DeviceRunnerError(
                f"token_id must be an exact int in [0, 50257), got {token_id!r}"
            )
        if type(position) is not int or not 0 <= position < 1024:
            raise DeviceRunnerError(
                f"position must be an exact int in [0, 1024), got {position!r}"
            )
        ctx = arena._context
        if ctx is not self._resident_context_for_call():
            raise DeviceRunnerError("embedding arena belongs to another context")
        out = HexagonAllocator(ctx).empty((1, 768), "fp32")
        try:
            ctx.invoke_resident(
                "f_i123_embedding_lookup_add_f32",
                [arena.token_table.desc(), arena.position_table.desc()],
                out.desc(),
                mode=resident_abi.resident_mode_for(
                    "f_i123_embedding_lookup_add_f32"
                ),
                M=token_id,
                N=position,
                K=768,
                eps=0.0,
            )
            return ResidentTensor(out, ctx, 1, 768)
        except BaseException:
            out.release()
            raise

    def resident_tied_wte_lm_head_argmax(
        self,
        final_ln: ResidentTensor,
        arena: ResidentEmbeddingArena,
    ) -> ResidentTensor:
        """Mode 531: resident tied-WTE logits plus first-index argmax token."""

        if (
            not isinstance(final_ln, ResidentTensor)
            or final_ln.released
            or final_ln.m != 1
            or final_ln.n != 768
            or final_ln._tensor.dtype != "fp32"
            or final_ln._tensor.shape != (1, 768)
        ):
            raise DeviceRunnerError(
                "I124 LM head needs a live resident fp32[1,768] final_ln"
            )
        if not isinstance(arena, ResidentEmbeddingArena) or arena.released:
            raise DeviceRunnerError(
                "I124 LM head needs the live I123 resident embedding arena"
            )
        ctx = self._resident_context_for_call()
        if final_ln._context is not ctx or arena._context is not ctx:
            raise DeviceRunnerError(
                "I124 final_ln and resident WTE must belong to this context"
            )
        out = HexagonAllocator(ctx).empty((1, 50_258), "fp32")
        try:
            ctx.invoke_resident(
                "f_i124_tied_wte_lm_head_argmax_f32",
                [final_ln._tensor.desc(), arena.token_table.desc()],
                out.desc(),
                mode=resident_abi.resident_mode_for(
                    "f_i124_tied_wte_lm_head_argmax_f32"
                ),
                M=1,
                N=50_257,
                K=768,
                eps=0.0,
            )
            return ResidentTensor(out, ctx, 1, 50_258)
        except BaseException:
            out.release()
            raise

    def resident_tied_wte_token_argmax(
        self,
        final_ln: ResidentTensor,
        arena: ResidentEmbeddingArena,
    ) -> ResidentTensor:
        """Mode 532: return one resident int32 token without logits storage."""

        if (
            not isinstance(final_ln, ResidentTensor)
            or final_ln.released
            or final_ln.m != 1
            or final_ln.n != 768
            or final_ln._tensor.dtype != "fp32"
            or final_ln._tensor.shape != (1, 768)
        ):
            raise DeviceRunnerError(
                "I126 token selection needs live resident fp32[1,768] final_ln"
            )
        if not isinstance(arena, ResidentEmbeddingArena) or arena.released:
            raise DeviceRunnerError("I126 token selection needs live WTE arena")
        ctx = self._resident_context_for_call()
        if final_ln._context is not ctx or arena._context is not ctx:
            raise DeviceRunnerError("I126 token operands belong to another context")
        out = HexagonAllocator(ctx).empty((1,), "int32")
        try:
            ctx.invoke_resident(
                "f_i126_tied_wte_token_argmax_i32",
                [final_ln._tensor.desc(), arena.token_table.desc()],
                out.desc(),
                mode=resident_abi.resident_mode_for(
                    "f_i126_tied_wte_token_argmax_i32"
                ),
                M=1, N=50_257, K=768, eps=0.0,
            )
            return ResidentTensor(out, ctx, 1, 1)
        except BaseException:
            out.release()
            raise

    def _stage_weight_arena(
        self,
        handles: "list[api.PackedWeightHandle]",
        biases: "list[np.ndarray | None]",
    ) -> "list[ResidentWeights]":
        payload = b""
        specs = []
        for handle, bias in zip(handles, biases):
            handle.validate()
            w_off = (len(payload) + 3) & ~3
            payload += bytes(w_off - len(payload)) + handle.blob
            b_off = None
            b_elems = 0
            if bias is not None:
                b32 = np.ascontiguousarray(bias, dtype=np.float32).reshape(-1)
                if b32.shape[0] != handle.n:
                    raise DeviceRunnerError(
                        f"bias must be [{handle.n}], got {b32.shape}"
                    )
                b_off = (len(payload) + 3) & ~3
                payload += bytes(b_off - len(payload)) + b32.tobytes()
                b_elems = handle.n
            specs.append((w_off, len(handle.blob), b_off, b_elems,
                          handle.k, handle.n))
        ctx = self._resident_context_for_call()
        arena = HexagonAllocator(ctx).copy_from_host(
            payload, (len(payload),), "uint8"
        )
        return [ResidentWeights(arena, ctx, *spec) for spec in specs]

    @staticmethod
    def _resident_call_evidence(
        ctx: HexagonDeviceContext,
        guard: ChainWindowGuard,
        replies: list[dict],
        ev_start: int | None,
    ) -> dict:
        """Collect the four evidence families FROM a completed resident chain.

        ``replies`` is the ordered list of ``invoke_resident`` reply dicts the
        chain returned, one per kernel that actually ran (the mode-514 bias add
        is optional, so the list is 2 or 3 long). Nothing here asserts
        residency:

        * ``identity`` / ``residency`` are read straight off the DSP-authored
          evidence each board reply carries -- the ``(fd, generation,
          byte_offset, span)`` tuple of every operand, and the DSP's own proof
          that each producer's output buffer IS the next consumer's input
          buffer by reference (equal identity tuples across the boundary).
        * ``adb`` is the guard's in-window spawn COUNT only. The
          ``adb_procs_*`` process listings (which carry live lock tokens, home
          paths, and the device ip) are NEVER stamped here.
        * ``reply_stats`` is the session's own request-event window plus each
          reply's ``rpc_rc``/``abi_path`` and the session id.

        Off-board (``ctx.is_board`` False) there is no board to measure: the
        guard wraps an in-process transport (its spawn count is degenerate, not
        residency), and the numeric session carries no board reply. So EVERY
        family degrades to ``NOT_MEASURED`` and the whole record is a
        ``STRUCTURAL`` descriptor with ``reason="off_board"`` -- an in-process
        model manufactures no family verdict, matching the F-A8 board-free
        contract that no fd/count it returns participates in a verdict.
        """
        if not ctx.is_board:
            return {
                "evidence_level": "STRUCTURAL",
                "reason": "off_board",
                "identity": "NOT_MEASURED",
                "residency": "NOT_MEASURED",
                "adb": "NOT_MEASURED",
                "reply_stats": "NOT_MEASURED",
            }
        boundary = guard.boundary()
        adb = {
            "opened_at": boundary["opened_at"],
            "closed_at": boundary["closed_at"],
            "adb_in_window": boundary["adb_in_window"],
        }
        session = ctx.session
        reply_stats = {
            "session_id": getattr(session, "session_id", None),
            "invokes_collected": len(replies),
            "rpc_rc": [r["resp"].get("rpc_rc") for r in replies],
            "abi_path": [r["resp"].get("abi_path") for r in replies],
        }
        if ev_start is not None:
            reply_stats["session_events_in_window"] = (
                session.event_log.total() - ev_start
            )
        identity = []
        for r in replies:
            evi = r["resp"]["evidence"]
            identity.append({
                "kernel_id": r["kernel_id"],
                "mode": evi.get("mode"),
                "mapping_status": evi.get("mapping_status"),
                "in0": resident_abi.resident_evidence_identity(evi["in0"]),
                "out": resident_abi.resident_evidence_identity(evi["out"]),
            })
        residency = []
        for i in range(len(replies) - 1):
            producer = replies[i]["resp"]["evidence"]
            consumer = replies[i + 1]["resp"]["evidence"]
            prod_out = resident_abi.resident_evidence_identity(producer["out"])
            cons_in = resident_abi.resident_evidence_identity(consumer["in0"])
            residency.append({
                "producer": replies[i]["kernel_id"],
                "consumer": replies[i + 1]["kernel_id"],
                "producer_out": prod_out,
                "consumer_in0": cons_in,
                "by_reference": prod_out == cons_in,
            })
        return {
            "evidence_level": "MEASURED",
            "identity": identity,
            "residency": residency,
            "adb": adb,
            "reply_stats": reply_stats,
        }

    def _call_resident(
        self,
        act: np.ndarray | ResidentActivation,
        handle: api.PackedWeightHandle,
        ascale: np.ndarray | None,
        route: ResidentRoute,
    ) -> ResidentActivation:
        """513 projection -> optional 514 bias -> asymmetric 516 envelope.

        Every kernel operand is a descriptor. Host bytes appear only while
        staging immutable weight/bias or the genuine first activation; a prior
        mode-516 result is consumed by descriptor on the next call. No output is
        materialized here.
        """
        if handle.layout_id != api.LAYOUT_Q8:
            raise DeviceRunnerError(
                "resident production route currently requires the frozen Q8 "
                "projection ABI; Q4 has no resident projection binding"
            )
        handle.validate()
        ctx = self._resident_context_for_call()
        allocator = HexagonAllocator(ctx)
        ingress: HexagonTensor | None = None
        if isinstance(act, ResidentActivation):
            if act.released:
                raise DeviceRunnerError("resident activation has been released")
            if act._context is not ctx:
                raise DeviceRunnerError(
                    "resident activation belongs to another session/context"
                )
            if route.zero_point_u8 is not None or ascale is not None:
                raise DeviceRunnerError(
                    "resident activation already carries mode-516 qparams; "
                    "host scale/zero-point substitution is refused"
                )
            envelope = act._envelope
            m, k = act.m, act.k
            if k != handle.k:
                raise DeviceRunnerError(
                    f"resident activation K={k} != packed weight K={handle.k}"
                )
        else:
            host_act = np.ascontiguousarray(act)
            if host_act.dtype != np.uint8 or host_act.ndim != 2:
                raise DeviceRunnerError(
                    "resident host activation must be uint8 [M,K]"
                )
            if ascale is None or route.zero_point_u8 is None:
                raise DeviceRunnerError(
                    "first resident activation requires asymmetric scale and "
                    "uint8 zero point"
                )
            m, k = host_act.shape
            if k != handle.k:
                raise DeviceRunnerError(
                    f"resident activation K={k} != packed weight K={handle.k}"
                )
            qparam = self._resident_qparam_bytes(
                ascale, route.zero_point_u8, m
            )
            ingress = allocator.copy_from_host(
                host_act.tobytes() + qparam, (m * k + m * 8,), "uint8"
            )
            envelope = ingress

        n = handle.n
        act_view: HexagonTensor | None = None
        qparam_view: HexagonTensor | None = None
        weight_view: HexagonTensor | None = None
        bias_view: HexagonTensor | None = None
        pre: HexagonTensor | None = None
        final: HexagonTensor | None = None
        output: HexagonTensor | None = None
        # F-A13.20: the three kernels ride the open session pipe by descriptor.
        # The guard forbids (and counts) any adb spawn between the first and last
        # invoke -- a push/pull here would move a tensor by a path residency
        # removed. ``replies`` collects each invoke's DSP reply so the evidence
        # is read FROM the chain, not asserted about it.
        guard = ChainWindowGuard()
        replies: list[dict] = []
        ev_start: int | None = None
        try:
            act_view = envelope.view((m, k), byte_offset=0)
            qparam_view = envelope.view((m * 8,), byte_offset=m * k)
            weight_view, bias_view = self._resident_parameter_views(
                allocator, handle, route.bias
            )
            pre = allocator.empty((m, n), "fp32")
            # Open the adb window immediately before the first invoke, after the
            # weight/bias/pre staging above, so legitimate pre-chain allocation
            # is not counted. The event mark is the session's own request index.
            event_log = getattr(ctx.session, "event_log", None)
            ev_start = event_log.total() if event_log is not None else None
            guard.open(at_request_id=ev_start)
            proj_resp = ctx.invoke_resident(
                "f_a3_q8_projection_m1",
                [act_view.desc(), weight_view.desc(), qparam_view.desc()],
                pre.desc(),
                mode=resident_abi.resident_mode_for("f_a3_q8_projection_m1"),
                M=m,
                N=n,
                K=k,
            )
            replies.append(
                {"kernel_id": "f_a3_q8_projection_m1", "resp": proj_resp}
            )
            if bias_view is None:
                final = pre
            else:
                final = allocator.empty((m, n), "fp32")
                bias_resp = ctx.invoke_resident(
                    "f_a3_bias_add_f32",
                    [pre.desc(), bias_view.desc()],
                    final.desc(),
                    mode=resident_abi.resident_mode_for("f_a3_bias_add_f32"),
                    M=m,
                    N=n,
                    K=0,
                )
                replies.append(
                    {"kernel_id": "f_a3_bias_add_f32", "resp": bias_resp}
                )
                pre.release()
            output = allocator.empty((m * n + m * 8,), "uint8")
            requant_resp = ctx.invoke_resident(
                "f_a4_requant_u8",
                [final.desc()],
                output.desc(),
                mode=resident_abi.resident_mode_for("f_a4_requant_u8"),
                M=m,
                N=n,
                K=0,
            )
            replies.append(
                {"kernel_id": "f_a4_requant_u8", "resp": requant_resp}
            )
            final.release()
            # Close the window (restore adb) before reading the boundary count
            # into evidence; close is idempotent with the finally below.
            end_mark = event_log.total() if event_log is not None else None
            guard.close(at_request_id=end_mark)
            evidence = self._resident_call_evidence(
                ctx, guard, replies, ev_start
            )
            return ResidentActivation(
                output, ctx, m, n, helion_route_evidence=evidence
            )
        except Exception:
            if output is not None and not output.released:
                output.release()
            if final is not None and not final.released:
                final.release()
            if pre is not None and not pre.released:
                pre.release()
            raise
        finally:
            guard.close()
            if act_view is not None and not act_view.released:
                act_view.release()
            if qparam_view is not None and not qparam_view.released:
                qparam_view.release()
            if weight_view is not None and not weight_view.released:
                weight_view.release()
            if bias_view is not None and not bias_view.released:
                bias_view.release()
            if ingress is not None and not ingress.released:
                ingress.release()

    # ------------------------------------------------------------------
    # F-A11.2a: resident LayerNorm (528) and LN requant (527).
    #
    # These are independent ops, not a composite: mode 528's fp32 output is a
    # value in its own right (FB7 anchors ln1_out/ln2_out) and mode 527's
    # envelope is another (ln1_envelope/ln2_envelope). Fusing them would hide
    # the boundary between two separately frozen anchors.
    #
    # The kernels are issued here, in the production runner, through the same
    # ``ctx.invoke_resident`` + ``resident_abi.resident_mode_for`` path the
    # 513/514/516 route uses. No proof driver is imported: the board-free
    # ``resident_layernorm_ref`` / ``resident_layernorm_native`` modules were
    # read as reference for the operand contract and are NOT called.
    # ------------------------------------------------------------------
    def resident_fp32_from_host(self, host: np.ndarray) -> ResidentTensor:
        """The deliberate fp32 ingress: one H2D, returns a resident fp32 value."""
        x = np.ascontiguousarray(host, dtype=np.float32)
        if x.ndim != 2:
            raise DeviceRunnerError(
                f"resident fp32 ingress needs a 2-D [M,N] array, got {x.shape}"
            )
        ctx = self._resident_context_for_call()
        allocator = HexagonAllocator(ctx)
        m, n = x.shape
        tensor = allocator.copy_from_host(x.tobytes(), (m, n), "fp32")
        return ResidentTensor(tensor, ctx, m, n)

    def resident_layernorm(
        self,
        x: ResidentTensor,
        gamma: "np.ndarray | ResidentLNParams",
        beta: "np.ndarray | None" = None,
        *,
        eps: float,
        output_destination: ResidentTensor | None = None,
    ) -> ResidentTensor:
        """Mode 528: strict-fp32 LayerNorm over the last dim of a resident value.

        ``gamma``/``beta`` are ordinary [N] operands staged as resident buffers,
        so one shape-generic kernel serves ln_1 and ln_2. ``eps`` rides the
        invoke signature. The input is NOT released here: its owner decides.
        """
        if not isinstance(x, ResidentTensor):
            raise DeviceRunnerError(
                f"resident LayerNorm consumes a ResidentTensor, got {type(x).__name__}"
            )
        if x.released:
            raise DeviceRunnerError("resident LayerNorm input has been released")
        ctx = x._context
        if ctx is not self._resident_context_for_call():
            raise DeviceRunnerError(
                "resident tensor belongs to another session/context"
            )
        allocator = HexagonAllocator(ctx)
        staged = isinstance(gamma, ResidentLNParams)
        gamma_t = beta_t = out = None
        if staged:
            if gamma.n != x.n:
                raise DeviceRunnerError(
                    f"staged LN params length {gamma.n} != last dim {x.n}"
                )
        else:
            g = np.ascontiguousarray(gamma, dtype=np.float32).reshape(-1)
            b = np.ascontiguousarray(beta, dtype=np.float32).reshape(-1)
            if g.shape[0] != x.n or b.shape[0] != x.n:
                raise DeviceRunnerError(
                    f"gamma/beta length {g.shape[0]}/{b.shape[0]} != last dim {x.n}"
                )
        try:
            if staged:
                gamma_t, beta_t = gamma.views()
            else:
                gamma_t = allocator.copy_from_host(
                    g.tobytes(), (x.n,), "fp32"
                )
                beta_t = allocator.copy_from_host(
                    b.tobytes(), (x.n,), "fp32"
                )
            out = self._resident_output_destination(
                ctx, x.m, x.n, output_destination,
                (x._tensor, gamma_t, beta_t),
            )
            ctx.invoke_resident(
                "f_a6_layernorm_f32",
                [x._tensor.desc(), gamma_t.desc(), beta_t.desc()],
                out.desc(),
                mode=resident_abi.resident_mode_for("f_a6_layernorm_f32"),
                M=x.m,
                N=x.n,
                K=0,
                eps=float(eps),
            )
            return output_destination or ResidentTensor(out, ctx, x.m, x.n)
        except Exception:
            if (
                output_destination is None
                and out is not None and not out.released
            ):
                out.release()
            raise
        finally:
            for t in (gamma_t, beta_t):
                if t is not None and not t.released:
                    t.release()

    def resident_ln_requant(self, x: ResidentTensor) -> ResidentActivation:
        """Mode 527: resident fp32 [M,N] -> the u8 activation envelope.

        Own build identity; forwards to the frozen 516 requant core. Produces a
        ``ResidentActivation`` -- the kind a projection can consume. The input is
        NOT released here.
        """
        if not isinstance(x, ResidentTensor):
            raise DeviceRunnerError(
                f"resident LN requant consumes a ResidentTensor, got "
                f"{type(x).__name__}"
            )
        if x.released:
            raise DeviceRunnerError("resident LN requant input has been released")
        ctx = x._context
        if ctx is not self._resident_context_for_call():
            raise DeviceRunnerError(
                "resident tensor belongs to another session/context"
            )
        allocator = HexagonAllocator(ctx)
        out = allocator.empty((x.m * x.n + x.m * 8,), "uint8")
        try:
            ctx.invoke_resident(
                "f_a6_ln_requant_u8",
                [x._tensor.desc()],
                out.desc(),
                mode=resident_abi.resident_mode_for("f_a6_ln_requant_u8"),
                M=x.m,
                N=x.n,
                K=0,
            )
        except Exception:
            if not out.released:
                out.release()
            raise
        return ResidentActivation(out, ctx, x.m, x.n)

    # ------------------------------------------------------------------
    # F-A11.2b: GELU (515), c_proj projection (517), residual add (519).
    # Independent ops for the same reason 528/527 are: FB5 freezes
    # cproj_pre_bias, cproj_final and residual_out as separate anchors.
    # ------------------------------------------------------------------
    def resident_activation_from_host_envelope(
        self, envelope: bytes, m: int, n: int
    ) -> ResidentActivation:
        """Stage a KNOWN u8 activation envelope into resident memory.

        The explicit envelope ingress: ``u8[m*n] || azp int32[m] || ascale
        fp32[m]``, byte-for-byte as a consumer kernel expects it. Used to feed a
        controlled envelope (for instance a frozen one) to a projection, so that
        a run can vary the envelope alone and hold everything else fixed.
        """
        want = m * n + m * 8
        if len(envelope) != want:
            raise DeviceRunnerError(
                f"envelope must be {want} bytes for m={m} n={n}, got {len(envelope)}"
            )
        ctx = self._resident_context_for_call()
        allocator = HexagonAllocator(ctx)
        tensor = allocator.copy_from_host(bytes(envelope), (want,), "uint8")
        return ResidentActivation(tensor, ctx, m, n)

    def resident_gelu(self, x: ResidentTensor) -> ResidentTensor:
        """Mode 515: gelu_new (tanh approximation) over resident fp32 [M,N]."""
        return self._resident_unary_fp32(x, "f_a4_gelu_new_f32")

    def _resident_unary_fp32(
        self, x: ResidentTensor, kernel_id: str
    ) -> ResidentTensor:
        if not isinstance(x, ResidentTensor):
            raise DeviceRunnerError(
                f"{kernel_id} consumes a ResidentTensor, got {type(x).__name__}"
            )
        if x.released:
            raise DeviceRunnerError(f"{kernel_id} input has been released")
        ctx = x._context
        if ctx is not self._resident_context_for_call():
            raise DeviceRunnerError(
                "resident tensor belongs to another session/context"
            )
        out = HexagonAllocator(ctx).empty((x.m, x.n), "fp32")
        try:
            ctx.invoke_resident(
                kernel_id,
                [x._tensor.desc()],
                out.desc(),
                mode=resident_abi.resident_mode_for(kernel_id),
                M=x.m,
                N=x.n,
                K=0,
            )
        except Exception:
            if not out.released:
                out.release()
            raise
        return ResidentTensor(out, ctx, x.m, x.n)

    def resident_residual_add(
        self, a: ResidentTensor, b: ResidentTensor, *,
        output_destination: ResidentTensor | None = None,
    ) -> ResidentTensor:
        """Mode 519: elementwise fp32 residual add of two resident values."""
        for t in (a, b):
            if not isinstance(t, ResidentTensor):
                raise DeviceRunnerError(
                    f"residual add consumes ResidentTensor, got {type(t).__name__}"
                )
            if t.released:
                raise DeviceRunnerError("residual add input has been released")
        if (a.m, a.n) != (b.m, b.n):
            raise DeviceRunnerError(
                f"residual add shape mismatch {(a.m, a.n)} vs {(b.m, b.n)}"
            )
        ctx = a._context
        if ctx is not b._context or ctx is not self._resident_context_for_call():
            raise DeviceRunnerError(
                "resident tensor belongs to another session/context"
            )
        out = self._resident_output_destination(
            ctx, a.m, a.n, output_destination, (a, b)
        )
        owns_out = output_destination is None
        try:
            ctx.invoke_resident(
                "f_a4_residual_add_f32",
                [a._tensor.desc(), b._tensor.desc()],
                out.desc(),
                mode=resident_abi.resident_mode_for("f_a4_residual_add_f32"),
                M=a.m,
                N=a.n,
                K=0,
            )
        except Exception:
            if owns_out and not out.released:
                out.release()
            raise
        return output_destination or ResidentTensor(out, ctx, a.m, a.n)

    @staticmethod
    def _resident_output_destination(
        ctx: HexagonDeviceContext, m: int, n: int,
        destination: ResidentTensor | None,
        inputs: tuple[ResidentTensor | HexagonTensor, ...],
    ) -> HexagonTensor:
        if destination is None:
            return HexagonAllocator(ctx).empty((m, n), "fp32")
        if (
            type(destination) is not ResidentTensor or destination.released
            or destination._context is not ctx
            or destination._tensor.storage._ctx is not ctx
            or (destination.m, destination.n) != (m, n)
            or destination._tensor.dtype != "fp32"
            or destination._tensor.shape != (m, n)
            or destination._tensor.byte_offset % 4 != 0
            or destination._tensor.logical_bytes != m * n * 4
        ):
            raise DeviceRunnerError("invalid resident output destination")
        output = destination._tensor
        output_start = output.byte_offset
        output_end = output_start + output.logical_bytes
        for value in inputs:
            tensor = value._tensor if type(value) is ResidentTensor else value
            if tensor.storage is output.storage:
                start = tensor.byte_offset
                end = start + tensor.logical_bytes
                if output_start < end and start < output_end:
                    raise DeviceRunnerError(
                        "resident output destination overlaps an input"
                    )
        return output

    def allocate_resident_diagnostic_slab(self) -> ResidentDiagnosticSlab:
        ctx = self._resident_context_for_call()
        arena = HexagonAllocator(ctx).empty((36, 768), "fp32")
        return ResidentDiagnosticSlab(arena, ctx)

    def begin_resident_diagnostic_step(
        self, slab: ResidentDiagnosticSlab, step: int
    ) -> None:
        self._validate_diagnostic_slab(slab)
        if (
            type(step) is not int or not 0 <= step < 15
            or step != slab.next_step or slab.active_step is not None
            or (step == 0 and slab.materialized)
            or (step > 0 and not slab.materialized)
            or slab._arena.storage.refcount != 1
        ):
            raise DeviceRunnerError("invalid resident diagnostic step begin")
        slab.active_step = step
        slab.cursor = 0
        slab.materialized = False

    def reserve_resident_diagnostic_destination(
        self, slab: ResidentDiagnosticSlab, layer: int, tap: str
    ) -> ResidentTensor:
        self._validate_diagnostic_slab(slab)
        if (
            slab.active_step is None or slab.materialized
            or type(layer) is not int or type(tap) is not str
            or not 0 <= slab.cursor < 36
            or (layer, tap) != (slab.cursor // 3, ("A", "B", "C")[slab.cursor % 3])
        ):
            raise DeviceRunnerError("invalid resident diagnostic destination order")
        view = slab._arena.view(
            (1, 768), byte_offset=slab.cursor * 768 * 4
        )
        slab.cursor += 1
        return ResidentTensor(view, slab._context, 1, 768)

    def materialize_resident_diagnostic_step(
        self, slab: ResidentDiagnosticSlab
    ) -> bytearray:
        self._validate_diagnostic_slab(slab)
        if (
            slab.active_step is None or slab.materialized or slab.cursor != 36
            or slab._arena.storage.refcount != 1
        ):
            raise DeviceRunnerError("resident diagnostic step is not complete")
        raw = bytearray(
            HexagonAllocator(slab._context).copy_to_host(slab._arena)
        )
        if len(raw) != 36 * 768 * 4:
            raw[:] = bytes(len(raw))
            raise DeviceRunnerError("resident diagnostic slab byte count mismatch")
        slab.materialized = True
        slab.active_step = None
        slab.next_step += 1
        return raw

    def release_resident_diagnostic_slab(
        self, slab: ResidentDiagnosticSlab
    ) -> None:
        self._validate_diagnostic_slab(slab)
        if slab._arena.storage.refcount != 1:
            raise DeviceRunnerError("resident diagnostic slab cannot be released")
        slab._arena.release()

    def _validate_diagnostic_slab(self, slab: object) -> None:
        if (
            type(slab) is not ResidentDiagnosticSlab or slab.released
            or slab._arena.released
            or slab._context is not self._resident_context_for_call()
            or slab._arena.storage._ctx is not slab._context
            or slab._arena.dtype != "fp32" or slab._arena.shape != (36, 768)
            or slab._arena.byte_offset != 0
            or slab._arena.storage.nbytes != 36 * 768 * 4
            or type(slab.next_step) is not int or not 0 <= slab.next_step <= 15
            or (
                slab.active_step is not None
                and (
                    type(slab.active_step) is not int
                    or not 0 <= slab.active_step < 15
                )
            )
            or type(slab.cursor) is not int or not 0 <= slab.cursor <= 36
            or type(slab.materialized) is not bool
            or not (
                (
                    slab.next_step == 0 and slab.active_step is None
                    and slab.cursor == 0 and not slab.materialized
                )
                or (
                    slab.active_step == slab.next_step
                    and slab.active_step is not None
                    and not slab.materialized
                )
                or (
                    1 <= slab.next_step <= 15 and slab.active_step is None
                    and slab.cursor == 36 and slab.materialized
                )
            )
        ):
            raise DeviceRunnerError("invalid resident diagnostic slab")

    # ------------------------------------------------------------------
    # F-A11.4: the mutable KV slab and mode 521.
    # ------------------------------------------------------------------
    def resident_kv_arena(
        self, slabs: int, capacity: int, row_elems: int
    ) -> list[ResidentKVSlab]:
        """Allocate ONE arena holding ``slabs`` KV slabs and return views.

        One registry entry serves every slab in the arena. That is required, not
        thrifty: the DSP registry is ``entries[64]``, GPT-2's 48 projection
        bundles already occupy 48 of them, and 24 separately-allocated slabs
        would need 75 entries in total.
        """
        if slabs <= 0 or capacity <= 0 or row_elems <= 0:
            raise DeviceRunnerError(
                f"kv arena needs positive slabs/capacity/row_elems, got "
                f"{slabs}/{capacity}/{row_elems}"
            )
        ctx = self._resident_context_for_call()
        per_slab_bytes = capacity * row_elems * 4
        arena = HexagonAllocator(ctx).empty(
            (slabs * capacity * row_elems,), "fp32"
        )
        return [
            ResidentKVSlab(arena, ctx, i * per_slab_bytes, capacity, row_elems)
            for i in range(slabs)
        ]

    def resident_kv_append_read(
        self, slab: ResidentKVSlab, new_row: np.ndarray
    ) -> ResidentTensor:
        """Mode 521: append one row in place, return the readable prefix.

        Writes ``new_row`` at ``slab.append_pos`` inside the slab and returns a
        resident fp32 view of rows ``[0, append_pos+1)``. ``append_pos`` is
        advanced only on success, so a failed invoke cannot leave the slab
        claiming a row it does not hold.
        """
        if not isinstance(slab, ResidentKVSlab):
            raise DeviceRunnerError(
                f"kv append consumes a ResidentKVSlab, got {type(slab).__name__}"
            )
        if slab.released:
            raise DeviceRunnerError("kv slab has been released")
        if slab.append_pos >= slab.capacity:
            raise DeviceRunnerError(
                f"kv capacity invariant violated: append_pos "
                f"{slab.append_pos} would reach capacity {slab.capacity}"
            )
        ctx = slab._context
        if ctx is not self._resident_context_for_call():
            raise DeviceRunnerError("kv slab belongs to another session/context")
        row = np.ascontiguousarray(new_row, dtype=np.float32).reshape(-1)
        if row.shape[0] != slab.row_elems:
            raise DeviceRunnerError(
                f"kv row has {row.shape[0]} elements, slab expects "
                f"{slab.row_elems}"
            )
        row_t = HexagonAllocator(ctx).copy_from_host(
            row.tobytes(), (slab.row_elems,), "fp32"
        )
        try:
            return self._kv_append(slab, row_t)
        finally:
            if not row_t.released:
                row_t.release()

    def _kv_append(
        self, slab: ResidentKVSlab, row_tensor: HexagonTensor
    ) -> ResidentTensor:
        """Shared 521 body. ``row_tensor`` is already resident either way."""
        if slab.released:
            raise DeviceRunnerError("kv slab has been released")
        if slab.append_pos >= slab.capacity:
            raise DeviceRunnerError(
                f"kv capacity invariant violated: append_pos "
                f"{slab.append_pos} would reach capacity {slab.capacity}"
            )
        ctx = slab._context
        slab_view = None
        try:
            # in0 and out0 are the SAME slab view. The kernel copies in0 into
            # out0 and then writes the new row, so aliasing them makes the copy
            # a self-copy and the append genuinely in place. The alternative --
            # a fresh capacity-sized output per append -- would burn a registry
            # entry per token and defeat the arena packing the entries[64]
            # budget forces.
            slab_view = self._kv_slab_view(slab)
            ctx.invoke_resident(
                "f_a5_kv_append_read",
                [slab_view.desc(), row_tensor.desc()],
                slab_view.desc(),
                mode=resident_abi.resident_mode_for("f_a5_kv_append_read"),
                M=slab.append_pos,
                N=slab.row_elems,
                K=slab.capacity,
            )
        finally:
            if slab_view is not None and not slab_view.released:
                slab_view.release()
        # advance ONLY after the device accepted the append
        slab.append_pos += 1
        return self.resident_kv_read(slab)

    def resident_slice(
        self, x: ResidentTensor, start: int, length: int
    ) -> ResidentTensor:
        """A resident view of ``x``'s elements ``[start, start+length)``.

        No copy and no transfer: the view names the same allocation at a byte
        offset. This is what lets a fused output be consumed in pieces -- the
        QKV projection writes one buffer and Q, K and V are read out of it by
        descriptor instead of being split on the host.
        """
        if not isinstance(x, ResidentTensor):
            raise DeviceRunnerError(
                f"slice consumes a ResidentTensor, got {type(x).__name__}"
            )
        if x.released:
            raise DeviceRunnerError("slice input has been released")
        total = x.m * x.n
        if start < 0 or length <= 0 or start + length > total:
            raise DeviceRunnerError(
                f"slice [{start}, {start + length}) out of bounds for {total}"
            )
        base = x._tensor
        view = HexagonTensor(
            base.storage,
            "fp32",
            (length,),
            byte_offset=base.byte_offset + start * 4,
        )
        return ResidentTensor(view, x._context, 1, length)

    def resident_kv_append_resident(
        self, slab: ResidentKVSlab, row: ResidentTensor
    ) -> ResidentTensor:
        """Mode 521 with the appended row already resident.

        The transfer-free form: the row is a descriptor into an existing
        resident buffer, so a decode step appends K/V without any host round
        trip. :meth:`resident_kv_append_read` is the host-ingress form.
        """
        if not isinstance(row, ResidentTensor):
            raise DeviceRunnerError(
                f"kv append expects a ResidentTensor row, got {type(row).__name__}"
            )
        if row.m * row.n != slab.row_elems:
            raise DeviceRunnerError(
                f"kv row has {row.m * row.n} elements, slab expects "
                f"{slab.row_elems}"
            )
        return self._kv_append(slab, row._tensor)

    def resident_kv_read(self, slab: ResidentKVSlab) -> ResidentTensor:
        """The readable prefix ``[append_pos, row_elems]`` of a slab.

        A view, not a copy: it names the same allocation at the slab's offset
        with the logical length, which is the whole point of separating logical
        rows from capacity.
        """
        if slab.released:
            raise DeviceRunnerError("kv slab has been released")
        if slab.append_pos <= 0:
            raise DeviceRunnerError("kv slab is empty; nothing to read")
        view = HexagonTensor(
            slab._arena.storage,
            "fp32",
            (slab.append_pos * slab.row_elems,),
            byte_offset=slab.byte_offset,
        )
        return ResidentTensor(view, slab._context, slab.append_pos,
                              slab.row_elems)

    def _kv_slab_view(self, slab: ResidentKVSlab) -> HexagonTensor:
        """The whole fixed-capacity slab as the kernel addresses it."""
        return HexagonTensor(
            slab._arena.storage,
            "fp32",
            (slab.capacity * slab.row_elems,),
            byte_offset=slab.byte_offset,
        )

    # ------------------------------------------------------------------
    # F-A11.5: the remaining six attention ops.
    #
    # 520/525 are Q8 projections (same operand contract as 513/517), 526 is a
    # requant (same core as 516), and 522/523/524 are fp32 compute. Kept as
    # separate public entries for the reason the earlier ops are: each is a
    # distinct kernel identity and a distinct observable boundary.
    # ------------------------------------------------------------------
    def resident_c_attn(
        self, act: ResidentActivation, handle: api.PackedWeightHandle
    ) -> ResidentTensor:
        """Mode 520: the QKV projection -> pre-bias fp32 [M, 3*hidden]."""
        return self._resident_q8_projection(
            act, handle, "f_a5_c_attn_q8_projection_m1"
        )

    def resident_attn_cproj(
        self, act: ResidentActivation, handle: api.PackedWeightHandle
    ) -> ResidentTensor:
        """Mode 525: the attention output projection -> pre-bias fp32 [M,N]."""
        return self._resident_q8_projection(
            act, handle, "f_a5_attn_cproj_q8_projection_m1"
        )

    def resident_ctx_requant(self, x: ResidentTensor) -> ResidentActivation:
        """Mode 526: attention context fp32 -> u8 envelope (own identity,
        forwards to the frozen 516 core)."""
        if not isinstance(x, ResidentTensor):
            raise DeviceRunnerError(
                f"ctx requant consumes a ResidentTensor, got {type(x).__name__}"
            )
        if x.released:
            raise DeviceRunnerError("ctx requant input has been released")
        ctx = x._context
        if ctx is not self._resident_context_for_call():
            raise DeviceRunnerError(
                "resident tensor belongs to another session/context"
            )
        out = HexagonAllocator(ctx).empty((x.m * x.n + x.m * 8,), "uint8")
        try:
            ctx.invoke_resident(
                "f_a5_ctx_requant_u8",
                [x._tensor.desc()],
                out.desc(),
                mode=resident_abi.resident_mode_for("f_a5_ctx_requant_u8"),
                M=x.m,
                N=x.n,
                K=0,
            )
        except Exception:
            if not out.released:
                out.release()
            raise
        return ResidentActivation(out, ctx, x.m, x.n)

    def resident_qk_scaled(
        self,
        q: ResidentTensor,
        k_read: ResidentTensor,
        *,
        heads: int,
        head_dim: int,
        scale: float,
    ) -> ResidentTensor:
        """Mode 522: per-head QK^T * scale -> scores [heads, keys].

        ``k_read`` must be the slab's LOGICAL prefix, not its capacity: the
        number of keys is taken from its row count, so a caller that passes the
        whole slab would silently attend over unwritten rows.
        """
        keys = k_read.m
        return self._resident_attn_compute(
            "f_a5_qk_scaled", [q, k_read], m=heads, n=keys, k=head_dim,
            out_shape=(heads, keys), eps=float(scale),
        )

    def resident_softmax_causal(self, scores: ResidentTensor) -> ResidentTensor:
        """Mode 523: causal softmax over the last dim of [heads, keys].

        Transcendental: like LayerNorm and GELU its fp32 output is not expected
        to be bit-identical to a host reference, and must be judged by the
        frozen fp32 predicate rather than by byte equality.
        """
        return self._resident_attn_compute(
            "f_a5_softmax_causal_f32", [scores], m=scores.m, n=scores.n, k=0,
            out_shape=(scores.m, scores.n),
        )

    def resident_v_aggregate(
        self,
        probs: ResidentTensor,
        v_read: ResidentTensor,
        *,
        heads: int,
        head_dim: int,
    ) -> ResidentTensor:
        """Mode 524: probs @ V -> the context row [1, heads*head_dim].

        ``v_read`` is the slab's logical prefix, for the same reason as 522.
        """
        keys = v_read.m
        return self._resident_attn_compute(
            "f_a5_v_aggregate", [probs, v_read], m=heads, n=keys, k=head_dim,
            out_shape=(1, heads * head_dim),
        )

    def _resident_attn_compute(
        self,
        kernel_id: str,
        inputs: "list[ResidentTensor]",
        *,
        m: int,
        n: int,
        k: int,
        out_shape: "tuple[int, int]",
        eps: float = 0.0,
    ) -> ResidentTensor:
        """Shared body for the fp32 attention kernels (522/523/524).

        ``out_shape`` is the LOGICAL shape the result carries, which is not the
        same for all three: 522 and 523 produce [heads, keys] while 524 produces
        [1, heads*head_dim]. Returning a single hardcoded shape made mode 522
        hand mode 523 an [1, heads*keys] tensor, so 523 normalised once over all
        heads instead of once per head. The shape is now stated per call site.
        """
        for t in inputs:
            if not isinstance(t, ResidentTensor):
                raise DeviceRunnerError(
                    f"{kernel_id} consumes ResidentTensor, got {type(t).__name__}"
                )
            if t.released:
                raise DeviceRunnerError(f"{kernel_id} input has been released")
        ctx = inputs[0]._context
        if any(t._context is not ctx for t in inputs):
            raise DeviceRunnerError(f"{kernel_id} inputs span two contexts")
        if ctx is not self._resident_context_for_call():
            raise DeviceRunnerError(
                "resident tensor belongs to another session/context"
            )
        out_elems = out_shape[0] * out_shape[1]
        out = HexagonAllocator(ctx).empty((out_elems,), "fp32")
        try:
            ctx.invoke_resident(
                kernel_id,
                [t._tensor.desc() for t in inputs],
                out.desc(),
                mode=resident_abi.resident_mode_for(kernel_id),
                M=m,
                N=n,
                K=k,
                eps=eps,
            )
        except Exception:
            if not out.released:
                out.release()
            raise
        return ResidentTensor(out, ctx, out_shape[0], out_shape[1])

    def resident_projection(
        self, act: ResidentActivation, handle: api.PackedWeightHandle
    ) -> ResidentTensor:
        """Mode 513: the c_fc-stage Q8 projection -> PRE-BIAS fp32 [M,N].

        Same operand contract as 517; a separate public entry because 513 and
        517 are distinct kernel identities serving different stages of the MLP.
        """
        return self._resident_q8_projection(
            act, handle, "f_a3_q8_projection_m1"
        )

    def resident_bias_add(
        self, x: ResidentTensor, bias: np.ndarray
    ) -> ResidentTensor:
        """Mode 514: add an fp32 bias [N] to a resident fp32 [M,N]."""
        if not isinstance(x, ResidentTensor):
            raise DeviceRunnerError(
                f"bias add consumes a ResidentTensor, got {type(x).__name__}"
            )
        if x.released:
            raise DeviceRunnerError("bias add input has been released")
        ctx = x._context
        if ctx is not self._resident_context_for_call():
            raise DeviceRunnerError(
                "resident tensor belongs to another session/context"
            )
        b = np.ascontiguousarray(bias, dtype=np.float32).reshape(-1)
        if b.shape[0] != x.n:
            raise DeviceRunnerError(
                f"bias length {b.shape[0]} != N {x.n}"
            )
        allocator = HexagonAllocator(ctx)
        bias_t = out = None
        try:
            bias_t = allocator.copy_from_host(b.tobytes(), (x.n,), "fp32")
            out = allocator.empty((x.m, x.n), "fp32")
            ctx.invoke_resident(
                "f_a3_bias_add_f32",
                [x._tensor.desc(), bias_t.desc()],
                out.desc(),
                mode=resident_abi.resident_mode_for("f_a3_bias_add_f32"),
                M=x.m,
                N=x.n,
                K=0,
            )
            return ResidentTensor(out, ctx, x.m, x.n)
        except Exception:
            if out is not None and not out.released:
                out.release()
            raise
        finally:
            if bias_t is not None and not bias_t.released:
                bias_t.release()

    def resident_bias_add_resident(
        self, x: ResidentTensor, weights: ResidentWeights
    ) -> ResidentTensor:
        """Mode 514 reading the bias from the weight arena instead of the host.

        Same kernel identity and operand order as ``resident_bias_add``; the
        only difference is that the bias descriptor points into the arena the
        projection's weight already lives in. A full GPT-2 decode step performs
        48 bias adds, so staging each bias per call would put 48 parameter H2D
        transfers inside the hot window -- the same defect the LayerNorm
        parameter arena removed for gamma/beta.
        """
        if not isinstance(x, ResidentTensor):
            raise DeviceRunnerError(
                f"bias add consumes a ResidentTensor, got {type(x).__name__}"
            )
        if x.released:
            raise DeviceRunnerError("bias add input has been released")
        if weights.released:
            raise DeviceRunnerError("weight arena has been released")
        ctx = x._context
        if ctx is not self._resident_context_for_call():
            raise DeviceRunnerError(
                "resident tensor belongs to another session/context"
            )
        if weights._context is not ctx:
            raise DeviceRunnerError(
                "weight arena belongs to another session/context"
            )
        if weights.bias_offset is None:
            raise DeviceRunnerError("weight arena entry carries no bias")
        if weights.bias_elements != x.n:
            raise DeviceRunnerError(
                f"bias length {weights.bias_elements} != N {x.n}"
            )
        weight_t = bias_t = out = None
        try:
            weight_t, bias_t = weights.views()
            if bias_t is None:
                raise DeviceRunnerError("weight arena entry carries no bias")
            out = HexagonAllocator(ctx).empty((x.m, x.n), "fp32")
            ctx.invoke_resident(
                "f_a3_bias_add_f32",
                [x._tensor.desc(), bias_t.desc()],
                out.desc(),
                mode=resident_abi.resident_mode_for("f_a3_bias_add_f32"),
                M=x.m,
                N=x.n,
                K=0,
            )
            return ResidentTensor(out, ctx, x.m, x.n)
        except Exception:
            if out is not None and not out.released:
                out.release()
            raise
        finally:
            for t in (weight_t, bias_t):
                if t is not None and not t.released:
                    t.release()

    def resident_requant(self, x: ResidentTensor) -> ResidentActivation:
        """Mode 516: the frozen asymmetric requant core, resident fp32 -> u8
        envelope. 527 is the LN-output sibling with its own identity."""
        if not isinstance(x, ResidentTensor):
            raise DeviceRunnerError(
                f"requant consumes a ResidentTensor, got {type(x).__name__}"
            )
        if x.released:
            raise DeviceRunnerError("requant input has been released")
        ctx = x._context
        if ctx is not self._resident_context_for_call():
            raise DeviceRunnerError(
                "resident tensor belongs to another session/context"
            )
        out = HexagonAllocator(ctx).empty((x.m * x.n + x.m * 8,), "uint8")
        try:
            ctx.invoke_resident(
                "f_a4_requant_u8",
                [x._tensor.desc()],
                out.desc(),
                mode=resident_abi.resident_mode_for("f_a4_requant_u8"),
                M=x.m,
                N=x.n,
                K=0,
            )
        except Exception:
            if not out.released:
                out.release()
            raise
        return ResidentActivation(out, ctx, x.m, x.n)

    def resident_cproj(
        self, act: ResidentActivation, handle: api.PackedWeightHandle
    ) -> ResidentTensor:
        """Mode 517: c_proj Q8 projection -> PRE-BIAS fp32 [M,N].

        Operand contract is 513's: in0 = activation u8 [M,K], in1 = the full
        HPK1 Q8 blob, in2 = the qparam record (azp int32[M] u8-domain + ascale
        fp32[M]) -- both in0 and in2 are views into ``act``'s envelope. Bias is
        NOT applied here; mode 514 does that separately, because FB5 freezes
        pre-bias and final as distinct anchors.
        """
        return self._resident_q8_projection(
            act, handle, "f_a4_cproj_q8_projection_m1"
        )

    def _resident_q8_projection(
        self,
        act: ResidentActivation,
        handle: api.PackedWeightHandle,
        kernel_id: str,
    ) -> ResidentTensor:
        """Shared body for the two Q8 projection identities (513 and 517).

        in0 = activation u8 [M,K] and in2 = the qparam record are both views
        into ``act``'s envelope; in1 is the full HPK1 blob. Bias is not applied.
        """
        if not isinstance(act, ResidentActivation):
            raise DeviceRunnerError(
                f"{kernel_id} consumes a ResidentActivation, got "
                f"{type(act).__name__}"
            )
        if act.released:
            raise DeviceRunnerError(f"{kernel_id} activation has been released")
        packed = isinstance(handle, ResidentWeights)
        if not packed:
            if handle.layout_id != api.LAYOUT_Q8:
                raise DeviceRunnerError(
                    f"{kernel_id} requires the frozen Q8 projection ABI"
                )
            handle.validate()
        ctx = act._context
        if ctx is not self._resident_context_for_call():
            raise DeviceRunnerError(
                "resident activation belongs to another session/context"
            )
        m, k, n = act.m, act.k, handle.n
        if k != handle.k:
            raise DeviceRunnerError(
                f"{kernel_id} activation K={k} != packed weight K={handle.k}"
            )
        allocator = HexagonAllocator(ctx)
        act_view = qparam_view = weight_view = bias_view = out = None
        try:
            act_view = act._envelope.view((m, k), byte_offset=0)
            qparam_view = act._envelope.view((m * 8,), byte_offset=m * k)
            if packed:
                weight_view, bias_view = handle.views()
            else:
                weight_view, bias_view = self._resident_parameter_views(
                    allocator, handle, None
                )
            out = allocator.empty((m, n), "fp32")
            ctx.invoke_resident(
                kernel_id,
                [act_view.desc(), weight_view.desc(), qparam_view.desc()],
                out.desc(),
                mode=resident_abi.resident_mode_for(kernel_id),
                M=m,
                N=n,
                K=k,
            )
            return ResidentTensor(out, ctx, m, n)
        except Exception:
            if out is not None and not out.released:
                out.release()
            raise
        finally:
            for t in (act_view, qparam_view, weight_view, bias_view):
                if t is not None and not t.released:
                    t.release()

    def materialize_resident_fp32(
        self, tensor: ResidentTensor, *, release: bool = True
    ) -> np.ndarray:
        """Terminal D2H for a resident fp32 value (no dequantization)."""
        if not isinstance(tensor, ResidentTensor):
            raise DeviceRunnerError(
                f"expected a ResidentTensor, got {type(tensor).__name__}"
            )
        if tensor.released:
            raise DeviceRunnerError("resident fp32 tensor has been released")
        raw = HexagonAllocator(tensor._context).copy_to_host(tensor._tensor)
        out = np.frombuffer(raw, dtype=np.float32).reshape(tensor.m, tensor.n).copy()
        if release:
            tensor.release()
        return out

    def materialize_resident_tied_wte_selection(
        self, tensor: ResidentTensor, *, release: bool = True
    ) -> tuple[np.ndarray, int]:
        """Materialize mode-531 logits and validate its DSP-selected token."""

        out: np.ndarray | None = None
        try:
            if (
                not isinstance(tensor, ResidentTensor)
                or tensor.released
                or tensor.m != 1
                or tensor.n != 50_258
                or tensor._tensor.dtype != "fp32"
                or tensor._tensor.shape != (1, 50_258)
            ):
                raise DeviceRunnerError(
                    "I124 selection must be resident fp32[1,50258]"
                )
            raw = HexagonAllocator(tensor._context).copy_to_host(tensor._tensor)
            out = np.frombuffer(raw, dtype="<f4").reshape(1, 50_258).copy()
            if not bool(np.isfinite(out).all()):
                raise DeviceRunnerError("I124 selection output must be finite")
            encoded = out[0, 50_257]
            token_id = int(encoded)
            if encoded != np.float32(token_id) or not 0 <= token_id < 50_257:
                raise DeviceRunnerError(
                    "I124 DSP argmax slot must be an exact in-range fp32 integer"
                )
            return out, token_id
        except BaseException:
            if out is not None:
                out[...] = np.float32(0.0)
            raise
        finally:
            if release and isinstance(tensor, ResidentTensor) and not tensor.released:
                tensor.release()

    def materialize_resident_token_i32(
        self, tensor: ResidentTensor, *, release: bool = True
    ) -> int:
        """D2H exactly one mode-532 int32 token and validate vocabulary range."""

        try:
            if (
                not isinstance(tensor, ResidentTensor)
                or tensor.released
                or tensor.m != 1
                or tensor.n != 1
                or tensor._tensor.dtype != "int32"
                or tensor._tensor.shape != (1,)
            ):
                raise DeviceRunnerError("I126 token must be resident int32[1]")
            raw = HexagonAllocator(tensor._context).copy_to_host(tensor._tensor)
            if len(raw) != 4:
                raise DeviceRunnerError("I126 token D2H must be exactly 4 bytes")
            token_id = int(np.frombuffer(raw, dtype="<i4", count=1)[0])
            if not 0 <= token_id < 50_257:
                raise DeviceRunnerError("I126 DSP token is outside GPT-2 vocabulary")
            return token_id
        finally:
            if release and isinstance(tensor, ResidentTensor) and not tensor.released:
                tensor.release()

    def materialize_resident_ln_params(
        self, params: ResidentLNParams
    ) -> tuple[np.ndarray, np.ndarray]:
        """Diagnostic D2H for one resident GPT-2 LayerNorm parameter pair.

        The shared arena remains owned by the request.  Only the two temporary
        descriptor views are released here; either both independent readonly
        arrays are returned or no partial result escapes.
        """
        if type(params) is not ResidentLNParams:
            raise DeviceRunnerError(
                f"expected ResidentLNParams, got {type(params).__name__}"
            )
        if params.released:
            raise DeviceRunnerError("resident LayerNorm parameter arena released")
        if type(params.n) is not int or params.n != 768:
            raise DeviceRunnerError(
                f"resident LayerNorm parameter length must be 768, got {params.n}"
            )
        ctx = self._resident_context_for_call()
        if params._context is not ctx:
            raise DeviceRunnerError(
                "resident LayerNorm parameters belong to another context"
            )
        gamma_view = beta_view = None
        gamma_raw = beta_raw = None
        gamma_out = beta_out = None
        operation_error: BaseException | None = None
        try:
            gamma_view, beta_view = params.views()
            allocator = HexagonAllocator(ctx)
            gamma_raw = bytearray(allocator.copy_to_host(gamma_view))
            if len(gamma_raw) != params.n * 4:
                raise DeviceRunnerError("resident LayerNorm gamma byte length drift")
            gamma_out = np.frombuffer(gamma_raw, dtype="<f4").copy()
            beta_raw = bytearray(allocator.copy_to_host(beta_view))
            if len(beta_raw) != params.n * 4:
                raise DeviceRunnerError("resident LayerNorm beta byte length drift")
            beta_out = np.frombuffer(beta_raw, dtype="<f4").copy()
            if (
                params.released
                or gamma_out.shape != (768,)
                or beta_out.shape != (768,)
                or gamma_out.dtype.str != "<f4"
                or beta_out.dtype.str != "<f4"
                or not gamma_out.flags.c_contiguous
                or not beta_out.flags.c_contiguous
                or not bool(
                    np.logical_and.reduce(
                        np.isfinite(gamma_out).reshape(-1), initial=True
                    )
                )
                or not bool(
                    np.logical_and.reduce(
                        np.isfinite(beta_out).reshape(-1), initial=True
                    )
                )
            ):
                raise DeviceRunnerError(
                    "resident LayerNorm parameter materialization contract drift"
                )
        except BaseException as error:
            operation_error = error

        cleanup_error: BaseException | None = None
        for view in (gamma_view, beta_view):
            if view is not None:
                try:
                    view.release()
                except BaseException as error:
                    if cleanup_error is None:
                        cleanup_error = error
        for raw in (gamma_raw, beta_raw):
            if raw is not None:
                raw[:] = b"\x00" * len(raw)
        if operation_error is not None or cleanup_error is not None:
            for output in (gamma_out, beta_out):
                if output is not None:
                    output.fill(np.float32(0.0))
            if operation_error is not None and cleanup_error is None:
                if isinstance(operation_error, DeviceRunnerError):
                    raise operation_error
            raise DeviceRunnerError(
                "resident LayerNorm parameter materialization failed"
            ) from None
        assert gamma_out is not None and beta_out is not None
        gamma_out.flags.writeable = False
        beta_out.flags.writeable = False
        return gamma_out, beta_out

    def materialize_resident_envelope_bytes(
        self, activation: ResidentActivation, *, release: bool = True
    ) -> bytes:
        """Terminal D2H returning the envelope BYTES exactly as the device wrote
        them (u8[M,N] || azp int32[M] || ascale fp32[M]).

        ``materialize_resident`` dequantizes on the host and returns a float
        tensor; the FB7 envelope anchors are hashes of the raw device bytes, so
        they need this instead. Same single-D2H discipline.
        """
        if activation.released:
            raise DeviceRunnerError("resident envelope has been released")
        raw = HexagonAllocator(activation._context).copy_to_host(
            activation._envelope)
        if release:
            activation.release()
        return bytes(raw)

    def materialize_resident(
        self, activation: ResidentActivation, *, release: bool = True
    ) -> torch.Tensor:
        """The explicit terminal D2H owner for a mode-516 envelope.

        No intermediate call reaches this method. It performs one envelope D2H,
        dequantizes the asymmetric u8 values on the host, and optionally releases
        the final resident allocation after the copy succeeds.
        """
        ctx = self._resident_context_for_call()
        if activation.released:
            raise DeviceRunnerError("cannot materialize a released activation")
        if activation._context is not ctx:
            raise DeviceRunnerError(
                "terminal activation belongs to another session/context"
            )
        raw = HexagonAllocator(ctx).copy_to_host(activation._envelope)
        m, n = activation.m, activation.k
        q_end = m * n
        zp_end = q_end + m * 4
        q_u8 = np.frombuffer(raw[:q_end], dtype=np.uint8).reshape(m, n)
        zp_u8 = np.frombuffer(raw[q_end:zp_end], dtype=np.int32)
        scale = np.frombuffer(raw[zp_end:], dtype=np.float32)
        if zp_u8.shape != (m,) or scale.shape != (m,):
            raise DeviceRunnerError(
                "terminal mode-516 envelope has an invalid qparam extent"
            )
        host = (
            (q_u8.astype(np.float32) - zp_u8[:, None].astype(np.float32))
            * scale[:, None]
        )
        result = torch.from_numpy(np.ascontiguousarray(host))
        if release:
            activation.release()
        return result

    # -- the call the API makes ----------------------------------------------
    def __call__(
        self,
        act: np.ndarray | ResidentActivation,
        handle: api.PackedWeightHandle,
        ascale: np.ndarray | None,
        decision: rt.RouteDecision | None,
        *,
        resident: ResidentRoute | None = None,
    ) -> torch.Tensor | ResidentActivation:
        self._require_not_closed("invoke a device kernel")
        # F-A8.1 is explicit opt-in. The absence of this argument preserves the
        # frozen legacy request/reply route below as the production default.
        if resident is not None:
            return self._call_resident(act, handle, ascale, resident)
        if decision is None:
            raise DeviceRunnerError("legacy route requires a RouteDecision")
        if decision.selected_path is rt.Path.LEGACY:
            raise DeviceRunnerError(
                f"routing did not select a device path: {decision.reason} "
                f"{list(decision.unsupported_reasons)}")
        # One build per board path: SLOW is the coordinate-addressed scalar,
        # FAST_FAKE the HVX nest with a scalar body, FAST the real thing.
        fast_fake = decision.selected_path is rt.Path.FAST_FAKE
        hvx = decision.selected_path is rt.Path.FAST
        mode = decision.mode
        if mode is None:
            raise DeviceRunnerError("route decision carries no device mode")
        m, k = act.shape
        n = handle.n
        # TWO different questions, deliberately two different names:
        #   host_packed_cache_hit    -- has THIS PROCESS seen this handle
        #   device_weight_resident_hit -- is it resident in THIS SESSION's rpcmem
        # A killed runner makes the first true and the second false. One name for
        # both would report a hit while a megabyte goes back over the wire.
        host_hit = handle.cache_id in self._seen_blobs
        self._seen_blobs.add(handle.cache_id)
        b = self.build_for(mode, hvx=hvx, fast_fake=fast_fake)
        sess = self._session(b)
        rid = "q" + uuid.uuid4().hex[:10]
        extra = fused.counter_slots(mode) * 4 if self.counters else 0
        out_file = self.io / f"{rid}_out.bin"
        out_file.unlink(missing_ok=True)
        # v3 transport: activation and scale travel inline in the request line,
        # the output comes back the same way, and the packed blob is uploaded
        # ONCE per handle and stays resident in the runner's rpcmem. A warm call
        # spawns no adb process and re-sends no weight bytes.
        #
        # The device is asked about the SESSION, not this process: the resident
        # id is what the DEVICE derived from the bytes it received, so a handle
        # whose id the host got wrong misses here instead of running.
        # The SESSION is the authority on what is resident, not this process:
        # as of protocol v4 it holds a bounded LRU, so "resident" is a set
        # membership question and an entry can be evicted by later puts.
        want = sess.resident_device_id(handle.cache_id)
        device_hit = want is not None
        if device_hit:
            upload_bytes = 0
        else:
            want = sess.put_weight(handle.cache_id, handle.blob,
                                   handle.layout_id, k, n)
            self._device_ids[handle.cache_id] = want
            upload_bytes = len(handle.blob)
            self.stats["weight_uploads"] += 1
        self._last["host_packed"] = "hit" if host_hit else "miss"
        self._last["device_weight"] = "hit" if device_hit else "miss"
        a_bytes = ascale.astype(np.float32).tobytes()
        inputs = [
            (act.tobytes(), int(act.size)),
            (hr.ResidentWeight(want), len(handle.blob)),
            (a_bytes, len(a_bytes)),
        ]
        res = sess.invoke(rid, inputs, m * n * 4 + extra, out_file,
                          mode=mode, M=m, N=n, K=k, timeout=300.0,
                          inline_out=True)
        self.stats["invocations"] += 1
        if res.rpc_rc != 0:
            raise DeviceRunnerError(
                f"device returned kernel status {res.rpc_rc} "
                f"(mode={mode}, layout={handle.layout_name}, shape M{m} K{k} N{n})")
        raw = res.inline_output if res.inline_output is not None \
            else out_file.read_bytes()
        # The kernel the DEVICE says it ran must be the one this build was
        # compiled for. Recording a disagreement as evidence is not enough: a
        # result labelled mode 18 that was produced by mode 17 is the exact
        # failure the fidelity work exists to rule out, so it fails the call.
        executed = res.status.get("mode")
        if executed is not None and int(executed) != int(mode):
            raise DeviceRunnerError(
                f"the device executed mode {executed} but this build is mode "
                f"{mode} (build {b.build_id}); refusing to label the result")
        # copy: frombuffer is read-only and torch warns about undefined
        # behaviour on non-writable tensors
        vals = np.frombuffer(raw[: m * n * 4], dtype=np.float32).reshape(
            m, n).copy()
        cnt = (np.frombuffer(raw[m * n * 4:], dtype=np.int32).tolist()
               if extra else None)
        t = torch.from_numpy(vals)
        t.helion_route_evidence = {
            **decision.as_evidence(),
            "execution": "device",
            "kernel_build_id": b.build_id,
            "kernel_cache_id": b.cache_id,
            "packed_cache_id": handle.cache_id,
            "host_packed_cache_hit": host_hit,
            "device_weight_resident_hit": device_hit,
            "device_weight_id": want,
            "device_weight_upload_bytes": upload_bytes,
            "device_weight_evictions": int(res.status.get("cache_evictions") or 0),
            "device_cache_entries": res.status.get("cache_entries"),
            "device_cache_bytes": res.status.get("cache_bytes"),
            "device_cache_capacity": res.status.get("cache_capacity"),
            "session_id": sess.session_id,
            "rpc_count": 1,
            "rpc_rc": res.rpc_rc,
            "cache": dict(self._last),
            "host_packed_cache": self._last["host_packed"],
            "device_weight_cache": self._last["device_weight"],
            "device_weight_cache_hit": bool(
                res.status.get("device_weight_cache_hit")),
            "weight_upload_bytes": (
                0 if self._last["device_weight"] == "hit" else len(handle.blob)),
            "compiled_mode": mode,
            "executed_mode": res.status.get("mode", mode),
            "request_id": res.status.get("request_id"),
            "counters": (dict(zip(fused.counter_names(mode), cnt))
                         if cnt else None),
            "fallback_lanes": (cnt[fused.CN_FB] if cnt else None),
            "partial_ddr_bytes": (cnt[fused.CN_PARTIAL_BYTES] if cnt else None),
            "invoke_us": hr.invoke_us(res.status),
            "canary_ok": hr.canary_ok(res.status),
            "fd_count": res.status.get("fd_count"),
            "packed": handle.as_evidence(),
        }
        return t

    def close(self) -> DeviceRunnerCloseReceipt:
        """Attempt every owned cleanup once and retain exact terminal evidence."""
        if self._close_receipt is not None:
            return self._close_receipt

        # Terminal first: no callback or concurrent caller may resurrect a
        # session while teardown is in progress, even if a later cleanup fails.
        self._closed = True
        failures: list[str] = []
        cleanup_root = self._owned_root or self._initial_root
        root_existed = cleanup_root.exists() or cleanup_root.is_symlink()
        context = self._resident_context
        resident_session = self._resident_session
        legacy_sessions = tuple(self._sessions.items())
        before: tuple[str, ...] = ()
        after: tuple[str, ...] = ()
        resident_stats: dict[str, object] = {}
        legacy_stats: list[tuple[str, object]] = []

        if context is not None:
            try:
                before = tuple(context.live_allocation_ids())
            except Exception as exc:
                failures.append(f"resident allocations before reset: {exc}")
            try:
                # Advance the host generation while transport is live. This
                # makes every outstanding tensor stale before process teardown.
                context.context_reset()
            except Exception as exc:
                failures.append(f"resident context reset: {exc}")
            try:
                after = tuple(context.live_allocation_ids())
                if after:
                    failures.append(
                        "resident allocations after reset: " + ",".join(after)
                    )
            except Exception as exc:
                failures.append(f"resident allocations after reset: {exc}")

        if resident_session is not None:
            try:
                resident_stats = dict(resident_session.close())
            except Exception as exc:
                failures.append(f"resident session close: {exc}")

        resident_state = None
        resident_process_absent = None
        resident_ready_pid = None
        if resident_session is not None:
            try:
                state = resident_session.state
                resident_state = getattr(state, "value", str(state))
                if resident_state != hr.SessionState.CLOSED.value:
                    failures.append(
                        f"resident session terminal state: {resident_state}"
                    )
            except Exception as exc:
                failures.append(f"resident session state evidence: {exc}")
            try:
                proc = resident_session._proc
                resident_process_absent = (
                    proc is None or proc.poll() is not None
                )
                if not resident_process_absent:
                    failures.append("resident runner process remains live")
            except Exception as exc:
                failures.append(f"resident process evidence: {exc}")
            try:
                pid = resident_session.ready.get("pid")
                resident_ready_pid = int(pid) if pid is not None else None
                if resident_ready_pid not in (None, 0):
                    failures.append(
                        f"resident READY pid remains live: {resident_ready_pid}"
                    )
            except Exception as exc:
                failures.append(f"resident READY pid evidence: {exc}")

        for cache_id, session in legacy_sessions:
            stats: dict[str, object] = {}
            try:
                stats = dict(session.close())
            except Exception as exc:
                failures.append(f"legacy session {cache_id} close: {exc}")
            state_value = None
            process_absent = None
            ready_pid = None
            try:
                state = session.state
                state_value = getattr(state, "value", str(state))
                if state_value != hr.SessionState.CLOSED.value:
                    failures.append(
                        f"legacy session {cache_id} terminal state: {state_value}"
                    )
            except Exception as exc:
                failures.append(f"legacy session {cache_id} state evidence: {exc}")
            try:
                proc = session._proc
                process_absent = proc is None or proc.poll() is not None
                if not process_absent:
                    failures.append(
                        f"legacy session {cache_id} process remains live"
                    )
            except Exception as exc:
                failures.append(
                    f"legacy session {cache_id} process evidence: {exc}"
                )
            try:
                pid = session.ready.get("pid")
                ready_pid = int(pid) if pid is not None else None
                if ready_pid not in (None, 0):
                    failures.append(
                        f"legacy session {cache_id} READY pid remains live: "
                        f"{ready_pid}"
                    )
            except Exception as exc:
                failures.append(
                    f"legacy session {cache_id} READY pid evidence: {exc}"
                )
            legacy_stats.append((cache_id, _freeze_close_value({
                "close_stats": stats,
                "state": state_value,
                "process_absent": process_absent,
                "ready_pid": ready_pid,
            })))

        # Drop every host reference whether or not a transport operation failed.
        self._resident_session = None
        self._resident_context = None
        self._resident_parameters.clear()
        self._sessions.clear()
        self._builds.clear()
        self._runner_bin = None
        self._seen_blobs.clear()
        self._device_ids.clear()
        self._last = {
            "kernel": None,
            "session": None,
            "host_packed": None,
            "device_weight": None,
        }

        if self._owned_root is not None and (
            cleanup_root.exists() or cleanup_root.is_symlink()
        ):
            if cleanup_root.is_symlink():
                failures.append("owned workdir became a symbolic link")
            else:
                try:
                    shutil.rmtree(cleanup_root)
                except Exception as exc:
                    failures.append(f"owned workdir removal: {exc}")
        root_exists_after = cleanup_root.exists() or cleanup_root.is_symlink()
        root_removed = self._owns_root and root_existed and not root_exists_after
        if self._owns_root and root_exists_after:
            failures.append("owned workdir remains after close")

        self._close_receipt = DeviceRunnerCloseReceipt(
            schema="helion.qualcomm.device_runner.close.v1",
            closed=True,
            cleanup_succeeded=not failures,
            workdir=str(cleanup_root),
            workdir_owned=self._owns_root,
            workdir_existed_before_close=root_existed,
            workdir_removed=root_removed,
            workdir_exists_after_close=root_exists_after,
            live_allocations_before_reset=before,
            live_allocations_after_reset=after,
            resident_session_present=resident_session is not None,
            resident_session_close_stats=_freeze_close_value(resident_stats),
            resident_session_state=resident_state,
            resident_process_absent=resident_process_absent,
            resident_ready_pid=resident_ready_pid,
            legacy_session_close_stats=tuple(legacy_stats),
            remote_cleanup_claimed=False,
            failures=tuple(failures),
        )
        if failures:
            raise DeviceRunnerError(
                "HexagonDeviceRunner cleanup failed after attempting all steps: "
                + "; ".join(failures)
            )
        return self._close_receipt

    def __enter__(self) -> "HexagonDeviceRunner":
        self._require_not_closed("enter the runner context")
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


# No `_w` file-staging helper any more. On the default legacy route activation
# and scale go inline, the weight uses the legacy cache, and output comes back
# inline. The explicit F-A8 route instead uses generic resident buffer ops and
# descriptors; neither route stages per-call files.
