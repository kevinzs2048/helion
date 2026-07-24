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
from .hexagon_device_tensor import HexagonSessionPool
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

# F-A3 resident Q8 chain kernel ids (modes 513 / 514, bound in abi.py). These
# are the kernels the two PUBLIC torch ops below route to through the dispatcher:
# the projection produces a resident pre_bias, the bias-add reads it by reference
# and writes the resident final -- the path B found missing.
F_A3_PROJECTION_KERNEL_ID = "f_a3_q8_projection_m1"
F_A3_BIAS_ADD_KERNEL_ID = "f_a3_bias_add_f32"

# The four F-A4 MLP kernel identifiers (GELU, requant, c_proj projection, residual-add).
F_A4_GELU_KERNEL_ID = "f_a4_gelu_new_f32"
F_A4_REQUANT_KERNEL_ID = "f_a4_requant_u8"
F_A4_CPROJ_PROJECTION_KERNEL_ID = "f_a4_cproj_q8_projection_m1"
F_A4_RESIDUAL_ADD_KERNEL_ID = "f_a4_residual_add_f32"

# F-A3.10 pool roles for the two churning dispatched outputs. A handler acquires
# its output under its role when the module carries a pool; the role is part of
# the pool key, so K1's pre_bias and K2's final never share a slot even though
# both are fp32[M,N].
POOL_ROLE_PRE_BIAS = "pre_bias"
POOL_ROLE_FINAL = "final"

# F-A3.11 pool roles for the two remaining per-arm churning storages the real
# two-arm perf schedule produces (beyond the two dispatched outputs above):
# the per-arm activation envelope (both arms open on a fresh activation H2D) and
# the host-roundtrip scratch buffer the baseline arm re-uploads pre_bias into.
# Both are distinct roles in the pool key, so none of the four fp32/uint8 slots
# is ever handed to another role.
POOL_ROLE_ENVELOPE = "activation_envelope"
POOL_ROLE_HOST_ROUNDTRIP = "host_roundtrip_temp"

# F-A4.4 frozen F-B5.3 pool roles (``REQUIRED_POOL_ROLES`` @ c29ffc9b). The
# seven-kernel MLP chain has TEN distinct per-chain logical tensors and the
# frozen table forbids cross-role reuse -- so the two mode-514 bias-adds land in
# ``cfc_post_bias`` vs ``cproj_post_bias`` and the two projections in
# ``cfc_pre_bias`` vs ``cproj_pre_bias``, never sharing a slot even where the
# dtype/shape coincide. A handler acquires its DEFAULT role (F-A3 semantics)
# unless the driver has armed a one-shot per-invoke override (see
# ``HexagonDeviceModule.set_next_output_role``); the override lets the SAME
# public op write to a distinct frozen slot on each invoke while every kernel
# still enters through ``__torch_dispatch__``.
POOL_ROLE_CFC_ACTIVATION_ENVELOPE = "cfc_activation_envelope"
POOL_ROLE_RESIDUAL_INPUT = "residual_input"
POOL_ROLE_CFC_PRE_BIAS = "cfc_pre_bias"
POOL_ROLE_CFC_POST_BIAS = "cfc_post_bias"
POOL_ROLE_GELU_OUT = "gelu_out"
POOL_ROLE_REQUANT_ENVELOPE = "requant_envelope"
POOL_ROLE_CPROJ_PRE_BIAS = "cproj_pre_bias"
POOL_ROLE_CPROJ_POST_BIAS = "cproj_post_bias"
POOL_ROLE_RESIDUAL_OUT = "residual_out"


def _acquire_output(module: HexagonDeviceModule, role: str,
                    shape: tuple[int, ...], dtype: str) -> HexagonTensor:
    """The output storage for a dispatched kernel.

    With a pool attached, take the role's reserved slot (pure host bookkeeping,
    no runner request). Without one, allocate fresh exactly as before. A pool
    miss fails loud inside ``acquire`` -- it never degrades to a physical
    ``buffer_alloc`` here.

    ``role`` is the handler's DEFAULT F-A3 role. If the driver has armed a
    one-shot per-invoke override (``set_next_output_role``), it wins for exactly
    this acquire and is then cleared -- this is how one public op (e.g.
    ``bias_add_f32``) writes to two distinct frozen slots across two invokes.
    """
    role = module.take_next_output_role(role)
    if module.pool is not None:
        return module.pool.acquire(role=role, dtype=dtype, shape=shape)
    return module.allocator.empty(shape, dtype)

_BACKEND_NAME = "hexagon"
_backend_registered = False

# The dtypes the resident Q8 chain moves: fp32 for activations-scale/pre_bias/
# bias/final, uint8 for the quantized activation + the packed qparam record,
# int8 for the packed weight blob. Anything else fails loud in ``_abi_dtype``.
_TORCH_TO_ABI = {
    torch.float32: "fp32",
    torch.uint8: "uint8",
    torch.int8: "int8",
}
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
    # A machine-readable record of every resident op that entered
    # ``__torch_dispatch__`` and reached a kernel: the torch overload, the
    # handler, the kernel-id, and the ABI mode -- in dispatch order. F-A3.5
    # provenance is DERIVED from this trace (what actually dispatched), never
    # asserted by a caller-passed flag.
    dispatch_trace: list[dict] = field(default_factory=list)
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
            "dispatch_trace": [dict(e) for e in self.dispatch_trace],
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

    def __init__(self, ctx: HexagonDeviceContext,
                 pool: HexagonSessionPool | None = None) -> None:
        ensure_backend()
        self._ctx = ctx
        self._alloc = HexagonAllocator(ctx)
        self.ledger = ResidencyLedger()
        # Optional host-side resident storage pool (F-A3.10). When attached, a
        # handler acquires its role-keyed output from the pool (pure host
        # bookkeeping, no runner request) instead of a fresh ``allocator.empty``
        # (a physical ``buffer_alloc``). Absent, the handlers behave exactly as
        # before -- every prior F-A3 dispatcher test is unaffected.
        self._pool = pool
        # F-A4.4 one-shot per-invoke output-role override. The driver arms this
        # immediately before a dispatched op so the handler's next
        # ``_acquire_output`` takes the named frozen slot instead of the
        # handler's default role; it is consumed (cleared) by that single
        # acquire. ``None`` means "use the handler default" (F-A3 behavior), so
        # every prior dispatcher path is unchanged.
        self._next_output_role: str | None = None

    @property
    def context(self) -> HexagonDeviceContext:
        return self._ctx

    @property
    def allocator(self) -> HexagonAllocator:
        return self._alloc

    @property
    def pool(self) -> HexagonSessionPool | None:
        return self._pool

    def set_next_output_role(self, role: str | None) -> None:
        """Arm the role the NEXT dispatched kernel's output acquire will use.

        One-shot: the following ``_acquire_output`` consumes and clears it. The
        driver uses this to place each of the seven MLP kernels into its own
        frozen F-B5.3 slot (so the two 514 bias-adds and the two projections do
        not collide) without leaving the ``__torch_dispatch__`` route.
        """
        self._next_output_role = role

    def take_next_output_role(self, default: str) -> str:
        """Return the armed one-shot role (clearing it), else ``default``."""
        role = self._next_output_role
        if role is None:
            return default
        self._next_output_role = None
        return role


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


# --- F-A3 resident Q8 chain handlers (modes 513 / 514) -----------------------
#
# These are the handlers the two PUBLIC torch ops route to. Each validates its
# operand set strictly (device, dtype, contiguity, shared context), allocates a
# resident output, reaches the frozen ``invoke_resident`` with the ABI-bound
# mode, and records the dispatch in the ledger's trace. No CPU fallback, no host
# tensor backing: an unsupported operand set fails loud before the wire.


def _require_same_module(tensors, what: str) -> HexagonDeviceModule:
    """Every operand must be a hexagon tensor sharing ONE residency context.

    Two device tensors from different modules name fds in different mapping
    tables; letting them meet in one kernel would address the wrong memory. A
    mixed CPU/device operand set has no implicit promotion. Both fail loud.
    """
    module = None
    for t, name in tensors:
        ht_t = _require_hexagon(t, f"{what} operand {name}")
        if module is None:
            module = ht_t._module
        elif ht_t._module is not module:
            raise DeviceDispatchError(
                "mixed-context", 0,
                f"{what} operand {name} belongs to a different hexagon context; "
                "resident operands must share one context (one mapping table)")
    return module


def _require_dtype(t: HexagonDeviceTensor, dtype: str, what: str) -> None:
    if t._resident.dtype != dtype:
        raise DeviceDispatchError(
            "torch-dtype", 0,
            f"{what} must be a {dtype} operand, got {t._resident.dtype}")


def _record_dispatch(module, func, *, kernel_id, mode, handler) -> None:
    module.ledger.dispatch_trace.append({
        "overload": str(func),
        "handler": handler,
        "kernel_id": kernel_id,
        "mode": mode,
    })


def _handle_q8_projection(func, args, kwargs):
    """Mode 513: resident Q8 fused projection -> resident pre_bias.

    Operands: activation uint8 ``[M, K]``, packed weight int8 ``[blob]``, qparam
    uint8 ``[azp int32[M] ++ ascale fp32[M]]``. Output: resident fp32 ``[M, N]``.
    """
    act, blob, qparam = args[0], args[1], args[2]
    M, N, K = int(args[3]), int(args[4]), int(args[5])
    module = _require_same_module(
        [(act, "activation"), (blob, "weight_blob"), (qparam, "qparam")],
        str(func))
    a, b, q = act._resident, blob._resident, qparam._resident
    _require_dtype(act, "uint8", f"{func} activation")
    _require_dtype(blob, "int8", f"{func} weight_blob")
    _require_dtype(qparam, "uint8", f"{func} qparam")
    if tuple(a.shape) != (M, K):
        raise DeviceDispatchError(
            "shape", 0,
            f"{func} activation shape {tuple(a.shape)} != declared (M,K)=({M},{K})")
    out = _acquire_output(module, POOL_ROLE_PRE_BIAS, (M, N), "fp32")
    mode = abi.resident_mode_for(F_A3_PROJECTION_KERNEL_ID)
    module.context.invoke_resident(
        F_A3_PROJECTION_KERNEL_ID, [a.desc(), b.desc(), q.desc()], out.desc(),
        mode=mode, M=M, N=N, K=K)
    module.ledger.k1_invokes += 1
    _record_dispatch(module, func, kernel_id=F_A3_PROJECTION_KERNEL_ID,
                     mode=mode, handler="q8_projection_m1")
    return _wrap(out, module)


def _handle_bias_add(func, args, kwargs):
    """Mode 514: resident per-column bias-add -> resident final.

    Operands: pre_bias fp32 ``[M, N]`` (K1's resident output, by reference),
    bias fp32 ``[N]``. Output: resident fp32 ``[M, N]``.
    """
    pre, bias = args[0], args[1]
    module = _require_same_module(
        [(pre, "pre_bias"), (bias, "bias")], str(func))
    p, bvec = pre._resident, bias._resident
    _require_dtype(pre, "fp32", f"{func} pre_bias")
    _require_dtype(bias, "fp32", f"{func} bias")
    if len(p.shape) != 2:
        raise DeviceDispatchError(
            "shape", 0, f"{func} pre_bias must be 2-D [M,N], got {tuple(p.shape)}")
    M, N = int(p.shape[0]), int(p.shape[1])
    if tuple(bvec.shape) != (N,):
        raise DeviceDispatchError(
            "shape", 0,
            f"{func} bias shape {tuple(bvec.shape)} != (N,)=({N},)")
    out = _acquire_output(module, POOL_ROLE_FINAL, (M, N), "fp32")
    mode = abi.resident_mode_for(F_A3_BIAS_ADD_KERNEL_ID)
    module.context.invoke_resident(
        F_A3_BIAS_ADD_KERNEL_ID, [p.desc(), bvec.desc()], out.desc(),
        mode=mode, M=M, N=N, K=0)
    module.ledger.k2_invokes += 1
    _record_dispatch(module, func, kernel_id=F_A3_BIAS_ADD_KERNEL_ID,
                     mode=mode, handler="bias_add_f32")
    return _wrap(out, module)


def _handle_gelu_new(func, args, kwargs):
    """Mode 515: resident GELU-new activation -> resident output.

    Operands: x fp32 ``[M, N]``. Output: resident fp32 ``[M, N]``.
    """
    x = args[0]
    M, N = int(args[1]), int(args[2])
    module = _require_same_module([(x, "x")], str(func))
    xr = x._resident
    _require_dtype(x, "fp32", f"{func} x")
    if len(xr.shape) != 2:
        raise DeviceDispatchError(
            "shape", 0, f"{func} x must be 2-D [M,N], got {tuple(xr.shape)}")
    if tuple(xr.shape) != (M, N):
        raise DeviceDispatchError(
            "shape", 0,
            f"{func} x shape {tuple(xr.shape)} != declared (M,N)=({M},{N})")
    out = _acquire_output(module, POOL_ROLE_FINAL, (M, N), "fp32")
    mode = abi.resident_mode_for(F_A4_GELU_KERNEL_ID)
    module.context.invoke_resident(
        F_A4_GELU_KERNEL_ID, [xr.desc()], out.desc(),
        mode=mode, M=M, N=N, K=0)
    _record_dispatch(module, func, kernel_id=F_A4_GELU_KERNEL_ID,
                     mode=mode, handler="gelu_new_f32")
    return _wrap(out, module)


def _handle_requant(func, args, kwargs):
    """Mode 516: resident requant fp32 -> resident uint8 envelope.

    Operands: x fp32 ``[M, N]``. Output: resident uint8 envelope
    ``[M*N + M*8 BYTES]`` packing u8[M,N] + azp_u8 int32[M] + ascale fp32[M].
    """
    x = args[0]
    M, N = int(args[1]), int(args[2])
    module = _require_same_module([(x, "x")], str(func))
    xr = x._resident
    _require_dtype(x, "fp32", f"{func} x")
    if len(xr.shape) != 2:
        raise DeviceDispatchError(
            "shape", 0, f"{func} x must be 2-D [M,N], got {tuple(xr.shape)}")
    if tuple(xr.shape) != (M, N):
        raise DeviceDispatchError(
            "shape", 0,
            f"{func} x shape {tuple(xr.shape)} != declared (M,N)=({M},{N})")
    envelope_nbytes = M * N + M * 8
    out = _acquire_output(module, POOL_ROLE_ENVELOPE, (envelope_nbytes,), "uint8")
    mode = abi.resident_mode_for(F_A4_REQUANT_KERNEL_ID)
    module.context.invoke_resident(
        F_A4_REQUANT_KERNEL_ID, [xr.desc()], out.desc(),
        mode=mode, M=M, N=N, K=0)
    _record_dispatch(module, func, kernel_id=F_A4_REQUANT_KERNEL_ID,
                     mode=mode, handler="requant_u8")
    return _wrap(out, module)


def _handle_cproj_projection(func, args, kwargs):
    """Mode 517: resident c_proj Q8 fused projection -> resident pre_bias.

    Operands: activation uint8 ``[M, K]``, packed weight int8 ``[blob]``, qparam
    uint8 ``[azp int32[M] ++ ascale fp32[M]]``. Output: resident fp32 ``[M, N]``.
    Delegates to the frozen Q8 projection core, but carries its own kernel_id/mode.
    """
    act, blob, qparam = args[0], args[1], args[2]
    M, N, K = int(args[3]), int(args[4]), int(args[5])
    module = _require_same_module(
        [(act, "activation"), (blob, "weight_blob"), (qparam, "qparam")],
        str(func))
    a, b, q = act._resident, blob._resident, qparam._resident
    _require_dtype(act, "uint8", f"{func} activation")
    _require_dtype(blob, "int8", f"{func} weight_blob")
    _require_dtype(qparam, "uint8", f"{func} qparam")
    if tuple(a.shape) != (M, K):
        raise DeviceDispatchError(
            "shape", 0,
            f"{func} activation shape {tuple(a.shape)} != declared (M,K)=({M},{K})")
    out = _acquire_output(module, POOL_ROLE_PRE_BIAS, (M, N), "fp32")
    mode = abi.resident_mode_for(F_A4_CPROJ_PROJECTION_KERNEL_ID)
    module.context.invoke_resident(
        F_A4_CPROJ_PROJECTION_KERNEL_ID, [a.desc(), b.desc(), q.desc()], out.desc(),
        mode=mode, M=M, N=N, K=K)
    _record_dispatch(module, func, kernel_id=F_A4_CPROJ_PROJECTION_KERNEL_ID,
                     mode=mode, handler="cproj_q8_projection_m1")
    return _wrap(out, module)


def _handle_residual_add(func, args, kwargs):
    """Mode 519: resident residual-add -> resident output.

    Operands: x fp32 ``[M, N]`` (residual input), proj fp32 ``[M, N]`` (c_proj output).
    Output: resident fp32 ``[M, N]``.
    """
    x, proj = args[0], args[1]
    M, N = int(args[2]), int(args[3])
    module = _require_same_module([(x, "x"), (proj, "proj")], str(func))
    xr, pr = x._resident, proj._resident
    _require_dtype(x, "fp32", f"{func} x")
    _require_dtype(proj, "fp32", f"{func} proj")
    if len(xr.shape) != 2:
        raise DeviceDispatchError(
            "shape", 0, f"{func} x must be 2-D [M,N], got {tuple(xr.shape)}")
    if len(pr.shape) != 2:
        raise DeviceDispatchError(
            "shape", 0, f"{func} proj must be 2-D [M,N], got {tuple(pr.shape)}")
    if tuple(xr.shape) != (M, N):
        raise DeviceDispatchError(
            "shape", 0,
            f"{func} x shape {tuple(xr.shape)} != declared (M,N)=({M},{N})")
    if tuple(pr.shape) != (M, N):
        raise DeviceDispatchError(
            "shape", 0,
            f"{func} proj shape {tuple(pr.shape)} != declared (M,N)=({M},{N})")
    out = _acquire_output(module, POOL_ROLE_FINAL, (M, N), "fp32")
    mode = abi.resident_mode_for(F_A4_RESIDUAL_ADD_KERNEL_ID)
    module.context.invoke_resident(
        F_A4_RESIDUAL_ADD_KERNEL_ID, [xr.desc(), pr.desc()], out.desc(),
        mode=mode, M=M, N=N, K=0)
    _record_dispatch(module, func, kernel_id=F_A4_RESIDUAL_ADD_KERNEL_ID,
                     mode=mode, handler="residual_add_f32")
    return _wrap(out, module)


# --- the two PUBLIC torch custom ops (the dispatcher entrypoint) -------------
#
# Registering these under ``helion_hexagon`` is what gives a real model something
# to call: ``torch.ops.helion_hexagon.q8_projection_m1(...)`` on hexagon device
# tensors ENTERS ``HexagonDeviceTensor.__torch_dispatch__`` and routes to the
# handlers above. The op BODY here is only reached for non-subclass (e.g. CPU)
# inputs -- for which the residency layer has no honest answer, so it fails loud
# rather than silently computing on the host.

OP_NAMESPACE = "helion_hexagon"
_PROJECTION_OP = f"{OP_NAMESPACE}::q8_projection_m1"
_BIAS_ADD_OP = f"{OP_NAMESPACE}::bias_add_f32"
_GELU_NEW_OP = f"{OP_NAMESPACE}::gelu_new_f32"
_REQUANT_OP = f"{OP_NAMESPACE}::requant_u8"
_CPROJ_PROJECTION_OP = f"{OP_NAMESPACE}::cproj_q8_projection_m1"
_RESIDUAL_ADD_OP = f"{OP_NAMESPACE}::residual_add_f32"


@torch.library.custom_op(_PROJECTION_OP, mutates_args=())
def q8_projection_m1(activation: torch.Tensor, weight_blob: torch.Tensor,
                     qparam: torch.Tensor, M: int, N: int, K: int
                     ) -> torch.Tensor:
    # Reached only for non-hexagon inputs (a subclass routes via
    # __torch_dispatch__ and never runs this body). The Q8 projection is a
    # resident-only kernel; there is no host path.
    raise DeviceDispatchError(
        "unsupported-op", 0,
        "helion_hexagon::q8_projection_m1 is a resident hexagon kernel; it must "
        "be called on hexagon device tensors (routing through __torch_dispatch__)"
        " -- there is no CPU/host implementation")


@q8_projection_m1.register_fake
def _q8_projection_m1_fake(activation, weight_blob, qparam, M, N, K):
    return activation.new_empty((M, N), dtype=torch.float32)


@torch.library.custom_op(_BIAS_ADD_OP, mutates_args=())
def bias_add_f32(pre_bias: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    raise DeviceDispatchError(
        "unsupported-op", 0,
        "helion_hexagon::bias_add_f32 is a resident hexagon kernel; it must be "
        "called on hexagon device tensors (routing through __torch_dispatch__) "
        "-- there is no CPU/host implementation")


@bias_add_f32.register_fake
def _bias_add_f32_fake(pre_bias, bias):
    return pre_bias.new_empty(tuple(pre_bias.shape), dtype=torch.float32)


@torch.library.custom_op(_GELU_NEW_OP, mutates_args=())
def gelu_new_f32(x: torch.Tensor, M: int, N: int) -> torch.Tensor:
    raise DeviceDispatchError(
        "unsupported-op", 0,
        "helion_hexagon::gelu_new_f32 is a resident hexagon kernel; it must be "
        "called on hexagon device tensors (routing through __torch_dispatch__) "
        "-- there is no CPU/host implementation")


@gelu_new_f32.register_fake
def _gelu_new_f32_fake(x, M, N):
    return x.new_empty((M, N), dtype=torch.float32)


@torch.library.custom_op(_REQUANT_OP, mutates_args=())
def requant_u8(x: torch.Tensor, M: int, N: int) -> torch.Tensor:
    raise DeviceDispatchError(
        "unsupported-op", 0,
        "helion_hexagon::requant_u8 is a resident hexagon kernel; it must be "
        "called on hexagon device tensors (routing through __torch_dispatch__) "
        "-- there is no CPU/host implementation")


@requant_u8.register_fake
def _requant_u8_fake(x, M, N):
    envelope_nbytes = M * N + M * 8
    return x.new_empty((envelope_nbytes,), dtype=torch.uint8)


@torch.library.custom_op(_CPROJ_PROJECTION_OP, mutates_args=())
def cproj_q8_projection_m1(activation: torch.Tensor, weight_blob: torch.Tensor,
                           qparam: torch.Tensor, M: int, N: int, K: int
                           ) -> torch.Tensor:
    raise DeviceDispatchError(
        "unsupported-op", 0,
        "helion_hexagon::cproj_q8_projection_m1 is a resident hexagon kernel; it must "
        "be called on hexagon device tensors (routing through __torch_dispatch__) "
        "-- there is no CPU/host implementation")


@cproj_q8_projection_m1.register_fake
def _cproj_q8_projection_m1_fake(activation, weight_blob, qparam, M, N, K):
    return activation.new_empty((M, N), dtype=torch.float32)


@torch.library.custom_op(_RESIDUAL_ADD_OP, mutates_args=())
def residual_add_f32(x: torch.Tensor, proj: torch.Tensor, M: int, N: int) -> torch.Tensor:
    raise DeviceDispatchError(
        "unsupported-op", 0,
        "helion_hexagon::residual_add_f32 is a resident hexagon kernel; it must be "
        "called on hexagon device tensors (routing through __torch_dispatch__) "
        "-- there is no CPU/host implementation")


@residual_add_f32.register_fake
def _residual_add_f32_fake(x, proj, M, N):
    return x.new_empty((M, N), dtype=torch.float32)


# The table is keyed by BOTH the exact overload and its packet, so a lookup
# matches whether PyTorch handed us aten.add.Tensor or the aten.add packet.
_DISPATCH = {
    _ATEN.add.Tensor: _handle_add,
    _ATEN.add: _handle_add,
    _ATEN.mul.Tensor: _handle_mul,
    _ATEN.mul: _handle_mul,
    _ATEN.as_strided.default: _handle_as_strided,
    _ATEN.as_strided: _handle_as_strided,
    torch.ops.helion_hexagon.q8_projection_m1.default: _handle_q8_projection,
    torch.ops.helion_hexagon.q8_projection_m1: _handle_q8_projection,
    torch.ops.helion_hexagon.bias_add_f32.default: _handle_bias_add,
    torch.ops.helion_hexagon.bias_add_f32: _handle_bias_add,
    torch.ops.helion_hexagon.gelu_new_f32.default: _handle_gelu_new,
    torch.ops.helion_hexagon.gelu_new_f32: _handle_gelu_new,
    torch.ops.helion_hexagon.requant_u8.default: _handle_requant,
    torch.ops.helion_hexagon.requant_u8: _handle_requant,
    torch.ops.helion_hexagon.cproj_q8_projection_m1.default: _handle_cproj_projection,
    torch.ops.helion_hexagon.cproj_q8_projection_m1: _handle_cproj_projection,
    torch.ops.helion_hexagon.residual_add_f32.default: _handle_residual_add,
    torch.ops.helion_hexagon.residual_add_f32: _handle_residual_add,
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
