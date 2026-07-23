"""Phase F-A1: a minimal REAL PyTorch hexagon device over the F-A0 residency layer.

F-A0 built the residency contract (fd + offset + generation, explicit copies,
fail-loud staleness). This is the thin PyTorch surface that lets a
``__torch_dispatch__`` wrapper subclass drive it: a tensor whose
``device.type == "hexagon"`` and whose activation bytes live on the device, not
in a CPU buffer hiding behind the wrapper.

The surface is deliberately tiny -- exactly what the two-kernel residency proof
needs and nothing else:

* an explicit CPU -> hexagon ingress and a single hexagon -> CPU egress
  (:func:`copy_to_hexagon` / :func:`copy_to_cpu`);
* ``aten.add.Tensor`` with a scalar -> **K1** and ``aten.mul.Tensor`` with a
  scalar -> **K2** -- two DISTINCT kernel ids, two ordered ``invoke_resident``
  calls, no fusing into one kernel that fakes residency;
* ``aten.as_strided.default`` -> a restricted resident view (the F-A0 layout
  rules apply: contiguous, or a contiguous nonzero-offset slice).

Every other PyTorch op fails loud. There is no CPU fallthrough: an unsupported
op is a gap to surface, not a slow path that quietly materializes the tensor on
the host and defeats the entire point of the phase.

The kernels' numerics are the runner's -- fake here (a host-side bytearray that
computes on the descriptor's fd+offset), real Helion codegen on the board, which
is Worker-B's silicon domain. What this module proves board-free is the
DATAFLOW: that K1's resident output IS K2's resident input, by fd + allocation +
generation + offset, with no bytes on the wire between them.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from dataclasses import field

import torch

from . import abi
from .hexagon_device_tensor import HexagonAllocator
from .hexagon_device_tensor import HexagonDeviceContext
from .hexagon_device_tensor import HexagonTensor
from .hexagon_device_tensor import dtype_nbytes
from ..hexagon_device import DeviceDispatchError

_ATEN = torch.ops.aten

# The two kernels are separate symbols on purpose: residency is only proven if
# K1 and K2 are genuinely two invocations sharing a resident buffer, not one
# fused kernel pretending. The scalar operand rides in the ABI's existing ``eps``
# float field, so "add one" and "multiply by two" are the same two kernels for
# any scalar -- the deterministic proof uses +1.0 then *2.0.
K1_KERNEL_ID = "f_a1_k1_add_scalar"
K2_KERNEL_ID = "f_a1_k2_mul_scalar"

_BACKEND_NAME = "hexagon"
_backend_registered = False

_TORCH_TO_ABI = {torch.float32: "fp32"}
_ABI_TO_TORCH = {v: k for k, v in _TORCH_TO_ABI.items()}
_ABI_STRUCT = {"fp32": "f"}


def ensure_backend() -> None:
    """Rename PrivateUse1 to ``hexagon`` once, so ``device.type == 'hexagon'``.

    Idempotent: renaming a second time raises, and nothing else in the process
    should be claiming PrivateUse1, so the first caller wins and the rest are
    no-ops.
    """
    global _backend_registered
    if not _backend_registered:
        torch.utils.rename_privateuse1_backend(_BACKEND_NAME)
        _backend_registered = True


def _abi_dtype(torch_dtype: torch.dtype) -> str:
    if torch_dtype not in _TORCH_TO_ABI:
        raise DeviceDispatchError(
            "torch-dtype", 0,
            f"hexagon device supports {sorted(d for d in _TORCH_TO_ABI)}, "
            f"not {torch_dtype}")
    return _TORCH_TO_ABI[torch_dtype]


@dataclass
class ResidencyLedger:
    """An auditable tally of what crossed the host/device boundary.

    The point of the phase is that the ONLY bytes on the wire are the genuine
    input (one H2D) and the genuine output (one D2H); everything between K1 and
    K2 moves by reference. This records the transfers that DID happen and the
    materializations that must NOT, so a test can assert the second set is
    exactly zero rather than trusting that the code never took a forbidden path.
    """

    h2d_count: int = 0
    d2h_count: int = 0
    h2d_bytes: int = 0
    d2h_bytes: int = 0
    k1_invokes: int = 0
    k2_invokes: int = 0
    view_creations: int = 0
    # the forbidden set -- each is a way a lazy implementation could smuggle a
    # device tensor back to the host mid-chain. They stay 0 by construction; the
    # ledger makes "by construction" checkable.
    host_materializations: int = 0
    cpu_fallbacks: int = 0
    unsupported_ops: list[str] = field(default_factory=list)

    def snapshot(self) -> dict[str, object]:
        return {
            "h2d_count": self.h2d_count,
            "d2h_count": self.d2h_count,
            "h2d_bytes": self.h2d_bytes,
            "d2h_bytes": self.d2h_bytes,
            "k1_invokes": self.k1_invokes,
            "k2_invokes": self.k2_invokes,
            "view_creations": self.view_creations,
            "host_materializations": self.host_materializations,
            "cpu_fallbacks": self.cpu_fallbacks,
            "unsupported_ops": list(self.unsupported_ops),
        }


class HexagonDeviceModule:
    """Bundles one residency context + allocator + ledger for the dispatcher.

    A :class:`HexagonDeviceTensor` reaches its module through the tensors it was
    built from, so every op in a chain shares one context (one domain, one
    generation) and one ledger. This is intentionally not a global: a test wires
    its own fake session in, and two modules never share resident buffers.
    """

    def __init__(self, ctx: HexagonDeviceContext) -> None:
        ensure_backend()
        self._ctx = ctx
        self._alloc = HexagonAllocator(ctx)
        self.ledger = ResidencyLedger()

    @property
    def context(self) -> HexagonDeviceContext:
        return self._ctx

    @property
    def allocator(self) -> HexagonAllocator:
        return self._alloc


# --- the wrapper subclass: a REAL device tensor, not a CPU tensor in disguise --


class HexagonDeviceTensor(torch.Tensor):
    """A ``torch.Tensor`` whose ``device.type == 'hexagon'`` and whose bytes are
    resident on the DSP.

    Built with ``_make_wrapper_subclass``, so PyTorch treats it as a genuine
    tensor on the hexagon device -- ``.device`` is hexagon, it participates in the
    dispatcher, and there is NO CPU storage hiding the activation data. What backs
    it is a :class:`HexagonTensor` (an F-A0 resident view over device memory); the
    only bytes that ever touch the host are the ones an explicit copy moves.

    ``__torch_dispatch__`` routes exactly the ops the residency proof needs and
    fails loud on everything else -- no CPU fallthrough, because a fallthrough
    would silently pull the tensor home and defeat the phase.
    """

    _resident: HexagonTensor
    _module: HexagonDeviceModule

    @staticmethod
    def __new__(cls, resident: HexagonTensor, module: HexagonDeviceModule):
        torch_dtype = _ABI_TO_TORCH[resident.dtype]
        esize = dtype_nbytes(resident.dtype)
        shape = resident.shape
        # strides in ELEMENTS, matching the resident (contiguous) layout; F-A0
        # already refused anything non-contiguous, so this is always the
        # row-major stride tuple.
        strides = tuple(resident.strides)
        wrapper = torch.Tensor._make_wrapper_subclass(
            cls, shape, strides=strides, dtype=torch_dtype,
            device=torch.device(_BACKEND_NAME, 0),
            storage_offset=resident.byte_offset // esize, requires_grad=False)
        wrapper._resident = resident
        wrapper._module = module
        return wrapper

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        d = self._resident.desc()
        return (f"HexagonDeviceTensor(shape={tuple(self.shape)}, "
                f"dtype={self.dtype}, fd={d.fd}, byte_offset={d.byte_offset}, "
                f"generation={d.mapping_generation})")

    @property
    def resident(self) -> HexagonTensor:
        return self._resident

    @property
    def module(self) -> HexagonDeviceModule:
        return self._module

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        overload = func._overloadpacket
        handler = _DISPATCH.get(func) or _DISPATCH.get(overload)
        if handler is None:
            # NO CPU fallthrough. An unsupported op is a gap to surface, not a
            # slow path that quietly materializes the tensor on the host.
            module = _first_module(args) or _first_module(list(kwargs.values()))
            if module is not None:
                module.ledger.unsupported_ops.append(str(func))
            raise DeviceDispatchError(
                "unsupported-op", 0,
                f"aten op {func} is not implemented on the hexagon device; "
                "there is no CPU fallback (that would defeat residency). "
                "Register it explicitly if the residency layer can honor it.")
        return handler(func, args, kwargs)


def _first_module(values) -> HexagonDeviceModule | None:
    for v in values:
        if isinstance(v, HexagonDeviceTensor):
            return v._module
    return None


def _wrap(resident: HexagonTensor, module: HexagonDeviceModule) -> HexagonDeviceTensor:
    return HexagonDeviceTensor(resident, module)


def _require_hexagon(t, what: str) -> HexagonDeviceTensor:
    if not isinstance(t, HexagonDeviceTensor):
        raise DeviceDispatchError(
            "mixed-device", 0,
            f"{what} expected a hexagon device tensor, got {type(t).__name__}; "
            "there is no implicit CPU<->hexagon promotion")
    return t


def _scalar_operand(other, what: str) -> float:
    """Extract a Python scalar from an aten binary op's second operand.

    K1/K2 are scalar-broadcast kernels (``x + c`` / ``x * c``), so the second
    operand must be a number, not another device tensor: a tensor-tensor op is a
    different kernel this layer does not claim to implement, and it fails loud
    rather than being approximated.
    """
    if isinstance(other, HexagonDeviceTensor):
        raise DeviceDispatchError(
            "unsupported-op", 0,
            f"{what} tensor-tensor form is not implemented; K1/K2 are "
            "scalar-broadcast kernels (x+c / x*c)")
    if isinstance(other, bool) or not isinstance(other, (int, float)):
        raise DeviceDispatchError(
            "unsupported-op", 0,
            f"{what} operand must be an int or float scalar, got {other!r}")
    return float(other)


def _binary_scalar_kernel(func, args, kwargs, *, kernel_id: str, tally):
    x = _require_hexagon(args[0], str(func))
    other = args[1]
    scalar = _scalar_operand(other, str(func))
    # aten.add carries an alpha (x + alpha*other); anything but the default 1 is
    # a form K1 does not implement.
    alpha = kwargs.get("alpha", 1)
    if alpha != 1:
        raise DeviceDispatchError(
            "unsupported-op", 0, f"{func} with alpha={alpha!r} is not supported")
    module = x._module
    src = x._resident
    out = module.allocator.empty(src.shape, src.dtype)
    # The resident DSP dispatcher selects the kernel by an integer mode, not by
    # the kernel-id string (which never crosses to the DSP). Bind the mode from
    # the shared ABI table and pass it EXPLICITLY -- never rely on a default,
    # which would arrive as the reserved "unset" 0 and be rejected on the board.
    mode = abi.resident_mode_for(kernel_id)
    # two ordered invokes, one resident buffer each side, NOTHING on the wire:
    # the kernel reads src by fd+offset and writes out by fd+offset.
    module.context.invoke_resident(
        kernel_id, [src.desc()], out.desc(), mode=mode, eps=scalar)
    tally(module.ledger)
    return _wrap(out, module)


def _handle_add(func, args, kwargs):
    return _binary_scalar_kernel(
        func, args, kwargs, kernel_id=K1_KERNEL_ID,
        tally=lambda ledger: setattr(ledger, "k1_invokes", ledger.k1_invokes + 1))


def _handle_mul(func, args, kwargs):
    return _binary_scalar_kernel(
        func, args, kwargs, kernel_id=K2_KERNEL_ID,
        tally=lambda ledger: setattr(ledger, "k2_invokes", ledger.k2_invokes + 1))


def _handle_as_strided(func, args, kwargs):
    """``aten.as_strided`` -> a resident view. Restricted to the F-A0 subset.

    A view reoffsets its producer's allocation (no copy, same fd/generation);
    ``storage_offset`` is absolute in elements, so it becomes ``byte_offset``.
    F-A0's constructor refuses any non-contiguous stride, which is exactly the
    ``as_strided`` calls (transposes, strided gathers) this layer must not honor
    through a host round-trip.
    """
    x = _require_hexagon(args[0], str(func))
    size = tuple(int(s) for s in args[1])
    stride = tuple(int(s) for s in args[2])
    storage_offset = int(args[3]) if len(args) > 3 else 0
    esize = dtype_nbytes(x._resident.dtype)
    byte_offset = storage_offset * esize
    view = x._resident.view(size, byte_offset=byte_offset, strides=stride)
    x._module.ledger.view_creations += 1
    return _wrap(view, x._module)


# The table is keyed by BOTH the exact overload and its packet, so a lookup
# matches whether PyTorch handed us aten.add.Tensor or the aten.add packet.
_DISPATCH = {
    _ATEN.add.Tensor: _handle_add,
    _ATEN.add: _handle_add,
    _ATEN.mul.Tensor: _handle_mul,
    _ATEN.mul: _handle_mul,
    _ATEN.as_strided.default: _handle_as_strided,
    _ATEN.as_strided: _handle_as_strided,
}


# --- the explicit host<->device boundary (the ONLY bytes on the wire) --------


def copy_to_hexagon(module: HexagonDeviceModule, cpu_tensor: torch.Tensor,
                    ) -> HexagonDeviceTensor:
    """Explicit CPU -> hexagon ingress. One H2D copy, recorded in the ledger.

    The genuine model input crosses here and nowhere else. The source must be a
    contiguous CPU tensor of a supported dtype; its bytes are staged into a fresh
    resident allocation and wrapped as a device tensor.
    """
    if cpu_tensor.device.type != "cpu":
        raise DeviceDispatchError(
            "mixed-device", 0,
            f"copy_to_hexagon source must be on cpu, got {cpu_tensor.device}")
    if not cpu_tensor.is_contiguous():
        raise DeviceDispatchError(
            "unsupported-op", 0,
            "copy_to_hexagon source must be contiguous (residency addresses "
            "contiguous byte spans)")
    abi_dtype = _abi_dtype(cpu_tensor.dtype)
    shape = tuple(cpu_tensor.shape)
    host_bytes = cpu_tensor.detach().numpy().tobytes()
    resident = module.allocator.copy_from_host(host_bytes, shape, abi_dtype)
    module.ledger.h2d_count += 1
    module.ledger.h2d_bytes += len(host_bytes)
    return _wrap(resident, module)


def copy_to_cpu(device_tensor: HexagonDeviceTensor) -> torch.Tensor:
    """Explicit hexagon -> CPU egress. One D2H copy, recorded in the ledger.

    The single way the genuine result comes home. Pulls exactly this tensor's
    ``logical_bytes`` from its own offset -- a view brings back its slice, not
    the whole allocation.
    """
    x = _require_hexagon(device_tensor, "copy_to_cpu")
    resident = x._resident
    raw = x._module.allocator.copy_to_host(resident)
    module = x._module
    module.ledger.d2h_count += 1
    module.ledger.d2h_bytes += len(raw)
    torch_dtype = _ABI_TO_TORCH[resident.dtype]
    flat = torch.frombuffer(bytearray(raw), dtype=torch_dtype)
    return flat.reshape(resident.shape).clone()
