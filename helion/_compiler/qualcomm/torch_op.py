"""The PyTorch dispatcher boundary for the Hexagon quantized kernels.

Until now the verified kernels were reachable only by importing a module and
calling ``quantized_api.hexagon_quantized_matmul`` by hand. This registers them
as a real torch op, so a real model can route to them.

## What crosses the boundary, and what deliberately does not

**A ``PackedWeightHandle`` never crosses.** The op takes Tensors, a *string*
handle id, and integers. The handle lives in a process-local registry keyed by
that id, and the id is the handle's own **content** cache id -- so it survives
``state_dict``/``load_state_dict``, ``deepcopy`` and re-materialisation, none of
which preserve a Python object identity. Keying on ``id(obj)`` would appear to
work for exactly as long as the tests never round-tripped a module.

Re-registering the same content id is idempotent by construction: the id is
derived from the bytes, so two handles sharing an id are the same weight.

**The fake/meta implementation touches neither the registry nor a device.** It
computes a shape and a dtype and nothing else, which is the whole contract
``torch.compile`` and meta tracing need from it. A fake kernel that consulted the
registry would fail on any traced module whose weights had not been registered
yet -- and would do it as a confusing tracing error rather than an honest one.

## Scope

**Eager inference only.** No autograd (the op has no backward and does not claim
one), and no ``torch.compile`` support is claimed at this stage -- the fake
implementation is registered because it is cheap and correct to do so, not
because the compiled path has been verified.
"""

from __future__ import annotations

import threading

import torch

from . import activation_bridge as ab

OP_NAMESPACE = "helion_hexagon"
OP_NAME = "quantized_linear"
QUALIFIED = f"{OP_NAMESPACE}::{OP_NAME}"


class HandleRegistryError(KeyError):
    """A handle id was not registered, or was registered inconsistently."""


class _Registry:
    """Process-local ``handle_id -> PackedWeightHandle``.

    Not a global dict passed around implicitly: registration is explicit, lookup
    failure is loud and names the id, and the contents are keyed on weight
    content so that the same weight registered twice is the same entry.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._by_id: dict[str, object] = {}

    def register(self, handle) -> str:
        hid = handle.cache_id
        with self._lock:
            prev = self._by_id.get(hid)
            if prev is not None and prev.blob != handle.blob:
                raise HandleRegistryError(
                    f"handle id {hid} is already registered with different "
                    f"bytes -- the id is content-derived, so this means the "
                    f"cache id is not doing its job")
            self._by_id[hid] = handle
        return hid

    def get(self, hid: str):
        with self._lock:
            h = self._by_id.get(hid)
        if h is None:
            raise HandleRegistryError(
                f"packed weight {hid!r} is not registered in this process. "
                f"After load_state_dict/deepcopy/device rebuild the module must "
                f"re-register its handle; a stale Python reference is not enough")
        return h

    def forget(self, hid: str) -> None:
        with self._lock:
            self._by_id.pop(hid, None)

    def __len__(self) -> int:
        with self._lock:
            return len(self._by_id)


REGISTRY = _Registry()


@torch.library.custom_op(QUALIFIED, mutates_args=())
def quantized_linear(
    x_q: torch.Tensor,
    x_scale: torch.Tensor,
    x_zero_point: torch.Tensor,
    correction: torch.Tensor,
    handle_id: str,
    n: int,
    execution: str,
) -> torch.Tensor:
    """int8 ``[M, K]`` x packed weight -> fp32 ``[M, N]``.

    ``x_zero_point`` is in the **signed** domain, matching what torch produces;
    the offset to uint8 happens inside, once, in
    :mod:`~helion._compiler.qualcomm.activation_bridge`.
    """
    from . import quantized_api as api

    handle = REGISTRY.get(handle_id)
    if n != handle.n:
        raise ValueError(f"declared N={n} != packed weight N={handle.n}")
    u8, zp_u8 = ab.to_uint8(x_q, x_zero_point)
    raw = api.hexagon_quantized_matmul(
        u8, x_scale, handle, execution=execution,
        path=("fast" if execution == "device" else "auto"))
    return ab.apply_correction(raw, x_scale, zp_u8, correction)


@quantized_linear.register_fake
def _quantized_linear_fake(x_q, x_scale, x_zero_point, correction, handle_id,
                           n, execution):
    # shape and dtype only -- no registry, no device, no blob
    return x_q.new_empty((x_q.shape[0], n), dtype=torch.float32)
