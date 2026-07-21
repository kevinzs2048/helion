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

OP_NAMESPACE = "helion_hexagon"
OP_NAME = "quantized_linear"
QUALIFIED = f"{OP_NAMESPACE}::{OP_NAME}"

VALID_PATHS = ("slow", "fast_fake", "fast", "auto")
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

# One device runner per process, created lazily and REUSED.
#
# Without this every op call would construct its own HexagonDeviceRunner, which
# rebuilds the kernel and opens a new resident session each time -- and would
# also make the M6 resident-weight cache meaningless, since a fresh session
# starts with an empty device cache by design. The evidence would then report a
# weight upload on every call and be right to.
_DEVICE_RUNNER = None
_DEVICE_RUNNER_LOCK = threading.Lock()


def device_runner():
    """The shared runner. Only built when a device call actually happens."""
    global _DEVICE_RUNNER
    with _DEVICE_RUNNER_LOCK:
        if _DEVICE_RUNNER is None:
            from .device_runner import HexagonDeviceRunner

            _DEVICE_RUNNER = HexagonDeviceRunner()
        return _DEVICE_RUNNER


def set_device_runner(runner) -> None:
    """Inject a runner (tests, or a caller that owns the session lifetime)."""
    global _DEVICE_RUNNER
    with _DEVICE_RUNNER_LOCK:
        _DEVICE_RUNNER = runner


def close_device_runner() -> None:
    global _DEVICE_RUNNER
    with _DEVICE_RUNNER_LOCK:
        if _DEVICE_RUNNER is not None:
            _DEVICE_RUNNER.close()
            _DEVICE_RUNNER = None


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
    kw = {}
    if execution == "device":
        kw["_device_runner"] = device_runner()
    raw = api.hexagon_quantized_matmul(
        u8, x_scale, handle, execution=execution, path=path, **kw)
    out = ab.apply_correction(raw, x_scale, zp_u8, entry.correction)

    # Route evidence, taken FROM the run -- never inferred from timing or from
    # the output. A side effect on the entry, which is correct in eager and is
    # one of the reasons no torch.compile support is claimed.
    ev = dict(getattr(raw, "helion_route_evidence", {}) or {})
    entry.last_evidence = {
        "execution": execution,
        "requested_path": path,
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
        "canary_ok": ev.get("canary_ok"),
        "invoke_us": ev.get("invoke_us"),
        "device_weight_resident_hit": ev.get("device_weight_resident_hit"),
        "device_weight_upload_bytes": ev.get("device_weight_upload_bytes"),
    }
    return out.contiguous()


@quantized_linear.register_fake
def _quantized_linear_fake(x_q, x_scale, x_zero_point, handle_id, n, execution,
                           path):
    # shape and dtype from the EXPLICIT n only -- no registry, no device, no blob
    return x_q.new_empty((x_q.shape[0], n), dtype=torch.float32)


def route_evidence(handle_id: str) -> dict[str, object]:
    """The evidence recorded by the last call that used this weight."""
    return dict(REGISTRY.entry(handle_id).last_evidence)
