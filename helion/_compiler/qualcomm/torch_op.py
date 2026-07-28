"""The PyTorch dispatcher boundary for the Hexagon quantized kernels.

Until S0 the verified kernels were reachable only by importing a module and
calling ``quantized_api.hexagon_quantized_matmul`` by hand. This registers them
as a real torch op, so a real model can route to them.

## What crosses the boundary, and what deliberately does not

**Neither a ``PackedWeightHandle`` nor the correction vector crosses.** The op
takes Tensors, a *string* handle id, and small scalars.

The correction used to be an argument, and that was a hole: a caller could pass
weight A's handle id together with weight B's correction and every check in the
system would pass -- the registry would find a valid handle, the blob validator
would approve valid bytes, and the answer would be silently wrong. The
correction is a *property of the weight*, so it is now derived once, at
registration, from that weight's own validated blob, and lives with it in the
registry. There is no argument through which the two can disagree.

**The handle id is the weight's content cache id**, so it survives
``state_dict``/``load_state_dict``, ``deepcopy`` and re-materialisation -- none
of which preserve Python object identity. Registering the same content twice is
idempotent; registering different bytes under the same id raises.

**The fake/meta implementation touches neither the registry nor a device.** It
derives the output shape from the explicit ``n`` argument and nothing else.

## Scope

**Eager inference only.** No autograd. No ``torch.compile`` support is claimed:
the op records route evidence as a side effect on the registry entry, which is
correct in eager and would be wrong under tracing -- another reason the claim is
not made.
"""

from __future__ import annotations

import hashlib
import threading
from dataclasses import dataclass, field

import torch

from . import activation_bridge as ab
from .hexagon_device import SessionInvalidatedError

OP_NAMESPACE = "helion_hexagon"
OP_NAME = "quantized_linear"
QUALIFIED = f"{OP_NAMESPACE}::{OP_NAME}"

VALID_PATHS = ("slow", "fast_fake", "fast", "auto")
# The epilogue the CALLER asks for. "scalar_ieee" additionally requires
# experimental_numerics=True in the same call; see routing.Epilogue.
VALID_EPILOGUES = ("default", "scalar_ieee")
VALID_EXECUTION = ("host", "device")


class HandleRegistryError(KeyError):
    """A handle id was not registered, or was registered inconsistently."""


class RouteContractError(ValueError):
    """The call disagreed with the registered weight. Never reconciled."""


@dataclass
class RegistryEntry:
    """One weight: its handle, ITS correction, and the identity of both.

    The correction is stored beside the handle rather than passed in, so a
    mismatched pair is unrepresentable rather than merely unlikely.
    """

    handle: object
    correction: torch.Tensor
    correction_sha256: str
    last_evidence: dict[str, object] = field(default_factory=dict)

    @property
    def identity(self) -> str:
        """What this entry *is*: weight content plus correction content."""
        return f"{self.handle.cache_id}+{self.correction_sha256[:16]}"


def _sha256_tensor(t: torch.Tensor) -> str:
    a = t.detach().contiguous().to(torch.float32).numpy()
    return hashlib.sha256(a.tobytes()).hexdigest()


class _Registry:
    """Process-local ``handle_id -> RegistryEntry``.

    Registration is explicit, lookup failure is loud and names the id, and the
    key is weight content, so the same weight registered twice is one entry.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._by_id: dict[str, RegistryEntry] = {}

    def register(self, handle) -> str:
        """Register a validated handle and DERIVE its correction. Idempotent."""
        handle.validate()
        hid = handle.cache_id
        with self._lock:
            prev = self._by_id.get(hid)
            if prev is not None:
                if prev.handle.blob != handle.blob:
                    raise HandleRegistryError(
                        f"handle id {hid} is already registered with different "
                        f"bytes -- the id is content-derived, so this means the "
                        f"cache id is not doing its job")
                return hid
            corr = ab.correction_vector(handle)
            self._by_id[hid] = RegistryEntry(
                handle=handle, correction=corr,
                correction_sha256=_sha256_tensor(corr))
        return hid

    def entry(self, hid: str) -> RegistryEntry:
        with self._lock:
            e = self._by_id.get(hid)
        if e is None:
            raise HandleRegistryError(
                f"packed weight {hid!r} is not registered in this process. "
                f"After load_state_dict/deepcopy/device rebuild the module must "
                f"rebuild and re-register from its own persisted quantized "
                f"weight; a stale Python reference is not enough")
        return e

    def get(self, hid: str):
        return self.entry(hid).handle

    def forget(self, hid: str) -> None:
        with self._lock:
            self._by_id.pop(hid, None)

    def clear(self) -> None:
        """Drop everything -- used to prove a module can rebuild from itself."""
        with self._lock:
            self._by_id.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._by_id)


REGISTRY = _Registry()

# The device runner, keyed and guarded.
#
# One runner per (device, remote dir, arch, control-protocol version). Keying
# matters: a bare process global would happily hand a session opened against one
# board to a call configured for another, and the failure would look like a
# numerical one. Reuse is what makes M6's resident weight cache meaningful --
# a fresh session starts with an empty device cache by design -- so the reuse
# has to be correct rather than merely convenient.
#
# Death is not repaired in place. If a call loses its session, THAT call fails
# loud and the dead runner is evicted; the next independent call may build a new
# one. Retrying inside the failing call would turn "the session died mid-model"
# into a silent partial re-execution.
_RUNNERS: dict[tuple, object] = {}
_RUNNER_LOCK = threading.RLock()
_INVOKE_LOCK = threading.RLock()


def _runner_key():
    from .device import hexagon_runner as hr
    from .hexagon_device import DeviceConfig
    from .routing import SUPPORTED_ARCH

    cfg = DeviceConfig.from_env()
    return (cfg.device, cfg.remote_dir, SUPPORTED_ARCH,
            hr.RUNNER_PROTOCOL_VERSION)


def device_runner():
    """The runner for this configuration. Built on first device use."""
    key = _runner_key()
    with _RUNNER_LOCK:
        r = _RUNNERS.get(key)
        if r is None:
            from .device_runner import HexagonDeviceRunner

            r = HexagonDeviceRunner()
            _RUNNERS[key] = r
        return r


def set_device_runner(runner) -> None:
    """Inject a runner for this configuration (tests, or an owning caller)."""
    with _RUNNER_LOCK:
        _RUNNERS[_runner_key()] = runner


def close_device_runner() -> None:
    """Explicit shutdown. Safe to call twice."""
    with _RUNNER_LOCK:
        for r in list(_RUNNERS.values()):
            r.close()
        _RUNNERS.clear()


def _evict_dead_runner() -> None:
    with _RUNNER_LOCK:
        _RUNNERS.pop(_runner_key(), None)


def runner_count() -> int:
    with _RUNNER_LOCK:
        return len(_RUNNERS)


class ResidentModelExecution:
    """Explicit owner for a chain of resident quantized-linear calls.

    The owner makes two boundaries unambiguous: it releases an intermediate
    envelope only after the next projection has consumed it, and it alone may
    perform the single terminal D2H. Constructing one does not change any module
    or global default; a module must be wired to this exact owner explicitly.
    """

    def __init__(self, runner=None) -> None:
        self.runner = runner if runner is not None else device_runner()
        self._current = None
        self._closed = False
        self.layer_invocations = 0
        self.terminal_d2h_count = 0

    @property
    def current(self):
        return self._current

    @property
    def capacity_bound(self) -> dict[str, int]:
        from . import device_runner as dr

        return dr.resident_capacity_bound()

    def _require_open(self) -> None:
        if self._closed:
            raise RouteContractError("resident model execution is closed")

    def linear(
        self,
        x,
        x_scale: torch.Tensor | None,
        x_zero_point: torch.Tensor | None,
        handle_id: str,
        bias: torch.Tensor | None,
    ):
        """Run one public projection and retain its mode-516 envelope."""
        from . import device_runner as dr

        self._require_open()
        entry = REGISTRY.entry(handle_id)
        handle = entry.handle
        handle.validate()
        if bias is not None:
            if bias.device.type != "cpu":
                raise RouteContractError(
                    f"resident bias must be on cpu, got {bias.device}"
                )
            if bias.dtype != torch.float32 or tuple(bias.shape) != (handle.n,):
                raise RouteContractError(
                    "resident bias must be float32 "
                    f"[{handle.n}], got {bias.dtype} {tuple(bias.shape)}"
                )
            bias_np = bias.detach().contiguous().numpy()
        else:
            bias_np = None
        previous = None
        if isinstance(x, dr.ResidentActivation):
            if x is not self._current:
                raise RouteContractError(
                    "resident input is not the envelope currently owned by "
                    "this model execution"
                )
            if x_scale is not None or x_zero_point is not None:
                raise RouteContractError(
                    "resident input already carries qparams; host substitution "
                    "is refused"
                )
            previous = x
            runner_input = x
            scale_np = None
            route = dr.ResidentRoute(bias=bias_np)
        else:
            if self._current is not None:
                raise RouteContractError(
                    "resident model execution already owns an intermediate; "
                    "consume, materialize, or close it before a new CPU ingress"
                )
            if x_scale is None or x_zero_point is None:
                raise RouteContractError(
                    "initial resident input requires scale and signed zero point"
                )
            _check_operands(x, x_scale, x_zero_point)
            u8, zp_u8 = ab.to_uint8(x, x_zero_point)
            runner_input = u8.detach().cpu().numpy()
            scale_np = x_scale.detach().cpu().numpy()
            route = dr.ResidentRoute(
                zero_point_u8=zp_u8.detach().cpu().numpy(), bias=bias_np
            )
        with _INVOKE_LOCK:
            try:
                output = self.runner(
                    runner_input,
                    handle,
                    scale_np,
                    None,
                    resident=route,
                )
            except SessionInvalidatedError:
                _evict_dead_runner()
                raise
        if not isinstance(output, dr.ResidentActivation):
            raise RouteContractError(
                "resident runner returned a host tensor instead of an envelope"
            )
        if previous is not None:
            previous.release()
        self._current = output
        self.layer_invocations += 1
        # F-A13.20: land the four evidence families FROM the run that produced
        # this envelope, not as constants. ``device_runner._call_resident``
        # attaches ``helion_route_evidence`` collected off the resident chain:
        # DSP-authored identity/residency, the adb in-window spawn COUNT (never
        # the process listing), and the session reply stats. Off-board the
        # collector honestly reports ``STRUCTURAL`` with the board families
        # ``NOT_MEASURED``; a missing dict (no chain ran) falls back the same
        # way, so a family is never stamped as measured when it was not.
        ev = getattr(output, "helion_route_evidence", None) or {}
        entry.last_evidence = {
            "execution": "device",
            "route": "resident_explicit_opt_in",
            "evidence_level": ev.get("evidence_level", "STRUCTURAL"),
            "quantization": "asymmetric_mode_516",
            "identity": ev.get("identity", "NOT_MEASURED"),
            "residency": ev.get("residency", "NOT_MEASURED"),
            "adb": ev.get("adb", "NOT_MEASURED"),
            "reply_stats": ev.get("reply_stats", "NOT_MEASURED"),
        }
        return output

    def materialize(self, activation=None) -> torch.Tensor:
        """Perform the one terminal D2H and consume the final envelope."""
        self._require_open()
        target = self._current if activation is None else activation
        if target is None or target is not self._current:
            raise RouteContractError(
                "terminal D2H must consume this execution's current envelope"
            )
        result = self.runner.materialize_resident(target, release=True)
        self._current = None
        self.terminal_d2h_count += 1
        return result

    def close(self) -> None:
        if self._closed:
            return
        if self._current is not None and not self._current.released:
            self._current.release()
        self._current = None
        self._closed = True

    def __enter__(self) -> "ResidentModelExecution":
        self._require_open()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def resident_quantized_linear(
    x,
    x_scale: torch.Tensor | None,
    x_zero_point: torch.Tensor | None,
    handle_id: str,
    bias: torch.Tensor | None,
    execution: ResidentModelExecution,
):
    """Public Python bridge from a swapped module to the resident owner."""
    if not isinstance(execution, ResidentModelExecution):
        raise RouteContractError(
            "resident quantized linear requires an explicit "
            "ResidentModelExecution owner"
        )
    return execution.linear(x, x_scale, x_zero_point, handle_id, bias)


def _check_operands(x_q: torch.Tensor, x_scale: torch.Tensor,
                    x_zero_point: torch.Tensor) -> None:
    """Frozen input types. No implicit cast, broadcast or silent copy.

    A quiet ``.to()`` here would hide the exact failure this contract exists to
    catch -- a caller handing over uint8 data, or a float64 scale, or a
    non-contiguous view whose strides the packer never sees.
    """
    if x_q.dtype != torch.int8:
        raise RouteContractError(f"x_q must be torch.int8, got {x_q.dtype}")
    if x_q.ndim != 2:
        raise RouteContractError(f"x_q must be 2D [M, K], got {x_q.ndim}D")
    if not x_q.is_contiguous():
        raise RouteContractError("x_q must be contiguous")
    m = x_q.shape[0]
    if x_scale.dtype != torch.float32:
        raise RouteContractError(
            f"x_scale must be torch.float32, got {x_scale.dtype}")
    if x_scale.shape != (m,) or not x_scale.is_contiguous():
        raise RouteContractError(
            f"x_scale must be a contiguous [M]={m} tensor, got "
            f"{tuple(x_scale.shape)}")
    if x_zero_point.dtype != torch.int32:
        raise RouteContractError(
            f"x_zero_point must be torch.int32, got {x_zero_point.dtype}")
    if x_zero_point.shape != (m,) or not x_zero_point.is_contiguous():
        raise RouteContractError(
            f"x_zero_point must be a contiguous [M]={m} tensor, got "
            f"{tuple(x_zero_point.shape)}")
    for t, name in ((x_q, "x_q"), (x_scale, "x_scale"),
                    (x_zero_point, "x_zero_point")):
        if t.device.type != "cpu":
            raise RouteContractError(
                f"{name} must be on cpu; this path marshals through the host")


@torch.library.custom_op(QUALIFIED, mutates_args=())
def quantized_linear(
    x_q: torch.Tensor,
    x_scale: torch.Tensor,
    x_zero_point: torch.Tensor,
    handle_id: str,
    n: int,
    execution: str,
    path: str,
    epilogue: str = "default",
    experimental_numerics: bool = False,
) -> torch.Tensor:
    """int8 ``[M, K]`` x registered packed weight -> fp32 ``[M, N]``.

    ``x_zero_point`` is in the **signed** domain, matching what torch produces;
    the offset to uint8 happens once, inside the bridge.
    """
    from . import quantized_api as api

    if execution not in VALID_EXECUTION:
        raise RouteContractError(
            f"execution must be one of {VALID_EXECUTION}, got {execution!r}")
    if path not in VALID_PATHS:
        raise RouteContractError(
            f"path must be one of {VALID_PATHS}, got {path!r}")
    if epilogue not in VALID_EPILOGUES:
        raise RouteContractError(
            f"epilogue must be one of {VALID_EPILOGUES}, got {epilogue!r}")
    if not isinstance(experimental_numerics, bool):
        raise RouteContractError(
            "experimental_numerics must be a bool")
    _check_operands(x_q, x_scale, x_zero_point)

    entry = REGISTRY.entry(handle_id)
    handle = entry.handle
    if n != handle.n:
        raise RouteContractError(
            f"declared N={n} != registered weight N={handle.n} for {handle_id}")
    if x_q.shape[1] != handle.k:
        raise RouteContractError(
            f"x_q K={x_q.shape[1]} != registered weight K={handle.k}")
    if entry.correction.shape != (handle.n,):
        raise RouteContractError(
            f"registered correction is {tuple(entry.correction.shape)}, "
            f"expected ({handle.n},)")
    if _sha256_tensor(entry.correction) != entry.correction_sha256:
        raise RouteContractError(
            f"the registered correction for {handle_id} has been modified "
            f"since registration -- its content no longer matches its hash")

    u8, zp_u8 = ab.to_uint8(x_q, x_zero_point)
    if execution == "device":
        # Serialised: one resident session, one request at a time. Interleaving
        # two calls on the same session would break the request-id monotonicity
        # the runner enforces, and the failure would surface as a dead session
        # rather than as the race it is.
        with _INVOKE_LOCK:
            runner = device_runner()
            try:
                raw = api.hexagon_quantized_matmul(
                    u8, x_scale, handle, execution=execution, path=path,
                    epilogue=epilogue,
                    experimental_numerics=experimental_numerics,
                    _device_runner=runner)
            except SessionInvalidatedError:
                # ONLY a dead session evicts the runner. An earlier version
                # caught bare Exception, so a caller's own mistake -- a wrong N,
                # an unregistered handle -- tore down a perfectly healthy
                # session, and every later call silently got a different runner.
                # This call still fails loud; a later independent call rebuilds.
                _evict_dead_runner()
                raise
    else:
        raw = api.hexagon_quantized_matmul(
            u8, x_scale, handle, execution=execution, path=path,
            epilogue=epilogue, experimental_numerics=experimental_numerics)
    out = ab.apply_correction(raw, x_scale, zp_u8, entry.correction)

    # Route evidence, taken FROM the run -- never inferred from timing or from
    # the output. A side effect on the entry, which is correct in eager and is
    # one of the reasons no torch.compile support is claimed.
    ev = dict(getattr(raw, "helion_route_evidence", {}) or {})
    entry.last_evidence = {
        "execution": execution,
        "requested_path": path,
        "requested_epilogue": epilogue,
        "selected_epilogue": ev.get("selected_epilogue"),
        "experimental_numerics": experimental_numerics,
        "numerics_status": ev.get("numerics_status"),
        "production_ready": ev.get("production_ready"),
        "selected_path": ev.get("selected_path"),
        "mode": ev.get("compiled_mode"),
        "executed_mode": ev.get("executed_mode"),
        "handle_id": handle_id,
        "correction_sha256": entry.correction_sha256,
        "registry_identity": entry.identity,
        "session_id": ev.get("session_id"),
        "request_id": ev.get("request_id"),
        "rpc_count": ev.get("rpc_count"),
        "fallback_lanes": ev.get("fallback_lanes"),
        "partial_ddr_bytes": ev.get("partial_ddr_bytes"),
        # The device's own counter block. Mode 18's VTCM accounting -- lease
        # acquire/release, canary checks, the three sizes -- is only checkable
        # through the public surface if it actually reaches the public surface.
        "counters": ev.get("counters"),
        "canary_ok": ev.get("canary_ok"),
        "invoke_us": ev.get("invoke_us"),
        "device_weight_resident_hit": ev.get("device_weight_resident_hit"),
        "device_weight_upload_bytes": ev.get("device_weight_upload_bytes"),
        # v4 cache state, reported so a caller never infers residency
        "device_weight_evictions": ev.get("device_weight_evictions"),
        "device_cache_entries": ev.get("device_cache_entries"),
        "device_cache_bytes": ev.get("device_cache_bytes"),
        "device_cache_capacity": ev.get("device_cache_capacity"),
    }
    return out.contiguous()


@quantized_linear.register_fake
def _quantized_linear_fake(x_q, x_scale, x_zero_point, handle_id, n, execution,
                           path, epilogue="default",
                           experimental_numerics=False):
    # shape and dtype from the EXPLICIT n only -- no registry, no device, no blob
    return x_q.new_empty((x_q.shape[0], n), dtype=torch.float32)


def route_evidence(handle_id: str) -> dict[str, object]:
    """The evidence recorded by the last call that used this weight."""
    return dict(REGISTRY.entry(handle_id).last_evidence)


def preload_hexagon_weights(handles, *, execution: str = "device",
                            epilogue: str = "default") -> dict:
    """Upload a batch of weights and report what the device already had.

    S2 measured the cost of not having this: with one resident slot a GPT-2
    block re-uploaded 7.30 MB (Q8) on every forward because its four weights
    evicted each other. Preloading turns that into a cold cost paid once.

    Returns per-handle hit/miss plus the device's own cache summary -- read from
    the runner's replies, never inferred from timing.
    """
    if execution != "device":
        raise RouteContractError("preload is a device operation")
    if epilogue not in VALID_EPILOGUES:
        raise RouteContractError(
            f"epilogue must be one of {VALID_EPILOGUES}, got {epilogue!r}")
    runner = device_runner()
    per: list[dict] = []
    uploaded = 0
    sess = None
    with _INVOKE_LOCK:
        for h in handles:
            hid = REGISTRY.register(h)
            # A session is keyed by BUILD: weights preloaded for mode 17 are
            # not resident for a mode-18 call, so the caller says which epilogue
            # it is about to run rather than discovering a cold upload mid-model.
            build = runner.build_for(
                _mode_for_layout(h.layout_id, epilogue=epilogue), hvx=True)
            sess = runner._session(build)
            sess.weight_cache_bytes = getattr(sess, "weight_cache_bytes", None)
            already = sess.resident_device_id(h.cache_id)
            if already is not None:
                per.append({"handle_id": hid, "hit": True, "uploaded_bytes": 0,
                            "device_weight_id": already})
                continue
            did = sess.put_weight(h.cache_id, h.blob, h.layout_id, h.k, h.n)
            uploaded += len(h.blob)
            per.append({"handle_id": hid, "hit": False,
                        "uploaded_bytes": len(h.blob), "device_weight_id": did})
    stats = dict(sess.last_cache_stats) if sess is not None else {}
    return {
        "per_handle": per,
        "hits": sum(1 for r in per if r["hit"]),
        "misses": sum(1 for r in per if not r["hit"]),
        "uploaded_bytes": uploaded,
        "session_id": None if sess is None else sess.session_id,
        "entries": stats.get("cache_entries"),
        "resident_bytes": stats.get("cache_bytes"),
        "capacity_bytes": stats.get("cache_capacity"),
        "device_evictions": stats.get("cache_evictions"),
        "device_hits": stats.get("cache_hits"),
        "device_misses": stats.get("cache_misses"),
    }


def _mode_for_layout(layout_id: int, *, epilogue: str = "default") -> int:
    from . import quantized_api as api
    from . import routing as rt

    lid = api.LAYOUT_Q4 if layout_id == api.LAYOUT_Q4 else api.LAYOUT_Q8
    epi = rt.Epilogue(epilogue)
    mode = rt.MODE_FOR_LAYOUT_EPILOGUE.get((lid, epi))
    if mode is None:
        raise RouteContractError(
            f"epilogue {epilogue!r} has no kernel for layout {lid}")
    return mode
