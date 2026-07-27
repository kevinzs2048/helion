"""Module-level integration: audit a model, swap the layers that qualify.

## The orientation trap, and the single place it is handled

The packer wants the weight as **logical ``[K, N]``** -- reduction axis first.
The two module types in GPT-2 disagree about how they store that:

| module | ``weight.shape`` | forward | needs transpose |
|---|---|---|---|
| ``transformers.Conv1D`` | ``[K, N]`` (in, out) | ``addmm(bias, x, W)`` i.e. ``x @ W`` | **no** |
| ``torch.nn.Linear`` | ``[N, K]`` (out, in) | ``x @ W.T + b`` | **yes** |

GPT-2's 48 projections are all ``Conv1D``, so they are *already* in packer
orientation; only ``nn.Linear`` needs `.t()`. Getting this backwards does not
crash -- at ``c_proj`` (768x768) it is even shape-valid -- it silently computes
the wrong matmul. So the transpose happens in exactly one function,
:func:`weight_kn`, every caller goes through it, and a coordinate anchor test
proves ``(k, n)`` survives pack/unpack unswapped.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch import nn

from . import activation_bridge as ab
from . import pack_format as pf
from . import quantized_api as api
from . import torch_op

if TYPE_CHECKING:
    from .device_runner import ResidentActivation


class ModuleSwapError(ValueError):
    """The module cannot be represented on this backend. Never silently kept."""


# ---------------------------------------------------------------- audit ----

@dataclass(frozen=True)
class LayerAudit:
    name: str
    module_type: str
    weight_shape: tuple[int, ...]
    k: int
    n: int
    needs_transpose: bool
    accepted: bool
    reason: str


def _kn_of(mod: nn.Module) -> tuple[int, int, bool]:
    """Logical ``(K, N)`` and whether the stored weight must be transposed."""
    cls = type(mod).__name__
    if cls == "Conv1D":                      # transformers: weight is [K, N]
        k, n = int(mod.weight.shape[0]), int(mod.weight.shape[1])
        return k, n, False
    if isinstance(mod, nn.Linear):           # torch: weight is [N, K]
        n, k = int(mod.weight.shape[0]), int(mod.weight.shape[1])
        return k, n, True
    raise ModuleSwapError(f"unsupported module type for swapping: {cls}")


def geometry_reason(k: int, n: int) -> str:
    """Empty string if the shape is routable, else why it is not."""
    if k % pf.K_BLOCK:
        return f"K={k} is not a multiple of {pf.K_BLOCK}"
    if n % pf.N_TILE:
        return f"N={n} is not a multiple of {pf.N_TILE}"
    return ""


def audit_model(model: nn.Module) -> list[LayerAudit]:
    """Every Conv1D/Linear, with the reason each is accepted or refused.

    Reports refusals rather than skipping them: "which layers did NOT go to the
    DSP" is the part of a mixed-execution claim that is easy to leave out.
    """
    out: list[LayerAudit] = []
    for name, mod in model.named_modules():
        cls = type(mod).__name__
        if cls != "Conv1D" and not isinstance(mod, nn.Linear):
            continue
        k, n, tr = _kn_of(mod)
        why = geometry_reason(k, n)
        out.append(LayerAudit(
            name=name, module_type=cls, weight_shape=tuple(mod.weight.shape),
            k=k, n=n, needs_transpose=tr, accepted=not why,
            reason=why or "K and N satisfy the tile geometry"))
    return out


def weight_kn(mod: nn.Module) -> torch.Tensor:
    """THE single orientation point: any module -> logical ``[K, N]`` float."""
    k, n, needs_t = _kn_of(mod)
    w = mod.weight.detach().to(torch.float32)
    w = w.t().contiguous() if needs_t else w.contiguous()
    if tuple(w.shape) != (k, n):
        raise ModuleSwapError(
            f"orientation error: produced {tuple(w.shape)}, expected ({k}, {n})")
    return w


# ------------------------------------------------------------ quantize ----

def quantize_weight_groupwise(
    w_kn: torch.Tensor, *, layout_id: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Logical ``[K, N]`` float -> ``(q [K, N] int8, scale [D, N] fp32)``.

    Symmetric, group-wise along K with group = ``K_BLOCK``, which is what the
    blob's per-(K-block, column) scale section means and what torchao's
    ``PerGroup(256)`` produces.
    """
    k, n = w_kn.shape
    if k % pf.K_BLOCK:
        raise ModuleSwapError(f"K={k} is not a multiple of {pf.K_BLOCK}")
    qmax = 7 if layout_id == api.LAYOUT_Q4 else 127
    qmin = -8 if layout_id == api.LAYOUT_Q4 else -127
    d = k // pf.K_BLOCK
    g = w_kn.reshape(d, pf.K_BLOCK, n)
    amax = g.abs().amax(dim=1).clamp(min=1e-12)          # [D, N]
    scale = (amax / qmax).to(torch.float32)
    q = torch.round(g / scale[:, None, :]).clamp(qmin, qmax)
    return q.reshape(k, n).to(torch.int8), scale


# -------------------------------------------------------------- module ----

class HexagonQuantizedLinear(nn.Module):
    """A drop-in for one projection, routed to the Hexagon Q8/Q4 kernels.

    ## Why the quantized weight is a buffer

    The module persists everything needed to REBUILD the packed handle -- the
    quantized weight, its group scales, the layout id and the pack format
    version -- and rebuilds lazily whenever the process registry does not have
    it. A content-stable id is not the same as a recoverable object: after
    ``load_state_dict`` into a fresh process there is no handle anywhere, and a
    module that had persisted only the id would fail with a lookup error at the
    first forward. Persisting the quantized weight is what makes the module
    self-sufficient.

    ``execution="host"`` runs the identical documented semantics on the CPU and
    needs no board, which is what S0/S0a are tested against.
    """

    def __init__(self, q_weight: torch.Tensor, w_scale: torch.Tensor,
                 bias: torch.Tensor | None, *, layout_id: int,
                 execution: str = "host", path: str = "auto",
                 symmetric: bool = True, epilogue: str = "default",
                 experimental_numerics: bool = False,
                 resident_execution: torch_op.ResidentModelExecution | None = None,
                 ) -> None:
        super().__init__()
        k, n = q_weight.shape
        self.k = int(k)
        self.n = int(n)
        self.layout_id = int(layout_id)
        self.format_version = int(pf.PACK_FORMAT_VERSION)
        self.execution = execution
        self.path = path
        self.symmetric = symmetric
        self.resident_execution = resident_execution
        if resident_execution is not None:
            if execution != "device":
                raise ModuleSwapError(
                    "resident execution requires execution='device'"
                )
            if symmetric:
                raise ModuleSwapError(
                    "resident execution is pinned to the Phase D asymmetric "
                    "path; pass symmetric=False explicitly"
                )
            if layout_id != api.LAYOUT_Q8:
                raise ModuleSwapError(
                    "resident execution requires Q8; no resident Q4 projection "
                    "ABI exists"
                )
        if epilogue not in torch_op.VALID_EPILOGUES:
            raise ModuleSwapError(
                f"epilogue must be one of {torch_op.VALID_EPILOGUES}, "
                f"got {epilogue!r}")
        # WHICH arithmetic this layer asks for. Configuration: it travels with
        # the module through deepcopy and rebuild, because a copy that quietly
        # computed something else would be a different model.
        self.epilogue = epilogue
        # WHETHER the caller accepts an unestablished error model. An
        # authorisation, not configuration: it is deliberately NOT carried
        # through deepcopy, pickling or a checkpoint, so a new process must be
        # told again. See __getstate__.
        self.experimental_numerics = bool(experimental_numerics)
        # persisted: enough to rebuild the handle from nothing but this module
        self.register_buffer("q_weight", q_weight.detach().to(torch.int8))
        self.register_buffer("w_scale", w_scale.detach().to(torch.float32))
        self.register_buffer(
            "bias", None if bias is None else bias.detach().to(torch.float32))
        self._handle = None
        self._handle_id: str | None = None

    # -- handle lifecycle ---------------------------------------------------
    def _build_handle(self):
        return api.prepare_hexagon_weight(
            self.q_weight, self.w_scale, layout=self.layout_id)

    def ensure_registered(self) -> str:
        """Rebuild and re-register if this process does not have the weight.

        Idempotent and lazy: the common case is a dict lookup.
        """
        if self._handle_id is not None:
            try:
                torch_op.REGISTRY.entry(self._handle_id)
                return self._handle_id
            except torch_op.HandleRegistryError:
                pass                       # registry was cleared -- rebuild
        if self._handle is None:
            self._handle = self._build_handle()
        self._handle_id = torch_op.REGISTRY.register(self._handle)
        return self._handle_id

    @property
    def handle_id(self) -> str:
        return self.ensure_registered()

    @property
    def correction_sha256(self) -> str:
        return torch_op.REGISTRY.entry(self.ensure_registered()).correction_sha256

    @property
    def last_route_evidence(self) -> dict:
        return torch_op.route_evidence(self.ensure_registered())

    def __getstate__(self):
        """Copy/pickle drops the experimental AUTHORISATION, keeps the config.

        ``epilogue`` says what this layer computes and must survive; a copy that
        silently reverted to mode 17 would be a different model wearing the same
        name. ``experimental_numerics`` says a human accepted an unvalidated
        error model, and consent does not travel with a file.
        """
        state = dict(self.__dict__)
        state["experimental_numerics"] = False
        # A live model execution owns a session and resident buffers. It is an
        # explicit runtime authority, not checkpoint/module configuration.
        state["resident_execution"] = None
        return state

    def _load_from_state_dict(self, *args, **kwargs):  # noqa: D102
        super()._load_from_state_dict(*args, **kwargs)
        # the loaded bytes are a different weight: drop the stale identity and
        # let the next call rebuild, rather than pointing at the old content id
        self._handle = None
        self._handle_id = None

    # -- construction -------------------------------------------------------
    @classmethod
    def from_module(cls, mod: nn.Module, *, layout_id: int = api.LAYOUT_Q8,
                    execution: str = "host", path: str = "auto",
                    symmetric: bool = True, epilogue: str = "default",
                    experimental_numerics: bool = False,
                    resident_execution: (
                        torch_op.ResidentModelExecution | None
                    ) = None,
                    ) -> "HexagonQuantizedLinear":
        k, n, _ = _kn_of(mod)
        why = geometry_reason(k, n)
        if why:
            raise ModuleSwapError(f"cannot swap this module: {why}")
        w_kn = weight_kn(mod)
        q, scale = quantize_weight_groupwise(w_kn, layout_id=layout_id)
        bias = getattr(mod, "bias", None)
        return cls(q, scale, bias, layout_id=layout_id, execution=execution,
                   path=path, symmetric=symmetric, epilogue=epilogue,
                   experimental_numerics=experimental_numerics,
                   resident_execution=resident_execution)

    # -- forward ------------------------------------------------------------
    def forward(
        self, x: torch.Tensor | ResidentActivation
    ) -> torch.Tensor | ResidentActivation:
        if self.resident_execution is not None:
            from .device_runner import ResidentActivation

            if isinstance(x, ResidentActivation):
                if x.k != self.k:
                    raise ModuleSwapError(
                        f"resident input K={x.k} != weight K={self.k}"
                    )
                output = torch_op.resident_quantized_linear(
                    x,
                    None,
                    None,
                    self.ensure_registered(),
                    self.bias,
                    self.resident_execution,
                )
                prior_shape = x._host_shape or (x.m, x.k)
                output._host_shape = tuple(prior_shape[:-1]) + (self.n,)
                return output
            shape = tuple(x.shape)
            flat = x.reshape(-1, x.shape[-1]).contiguous()
            if flat.shape[1] != self.k:
                raise ModuleSwapError(
                    f"input K={flat.shape[1]} != weight K={self.k}"
                )
            q, scale, zp = ab.quantize_activation_per_token(
                flat, symmetric=False
            )
            output = torch_op.resident_quantized_linear(
                q.contiguous(),
                scale.contiguous(),
                zp.to(torch.int32).contiguous(),
                self.ensure_registered(),
                self.bias,
                self.resident_execution,
            )
            # The resident envelope carries flattened [M,N]. Non-flat shape is
            # restored once, by the terminal owner after its sole D2H.
            output._host_shape = shape[:-1] + (self.n,)
            return output
        shape_out = x.shape[:-1] + (self.n,)
        flat = x.reshape(-1, x.shape[-1]).contiguous()
        if flat.shape[1] != self.k:
            raise ModuleSwapError(
                f"input K={flat.shape[1]} != weight K={self.k}")
        q, scale, zp = ab.quantize_activation_per_token(
            flat, symmetric=self.symmetric)
        out = torch.ops.helion_hexagon.quantized_linear(
            q.contiguous(), scale.contiguous(), zp.to(torch.int32).contiguous(),
            self.ensure_registered(), self.n, self.execution, self.path,
            self.epilogue, self.experimental_numerics)
        if self.bias is not None:
            out = out + self.bias
        return out.reshape(shape_out)


def swap_layers(model: nn.Module, names: list[str], *,
                layout_id: int = api.LAYOUT_Q8, execution: str = "host",
                strict: bool = True, symmetric: bool = True,
                resident_execution: (
                    torch_op.ResidentModelExecution | None
                ) = None,
                ) -> dict[str, str]:
    """Replace the named modules in place. Returns name -> handle id.

    ``strict=True`` (FORCE) raises if a named layer cannot be represented;
    ``strict=False`` (AUTO) leaves it as the original PyTorch module and records
    nothing for it -- it never silently substitutes a different computation.
    """
    swapped: dict[str, str] = {}
    for name in names:
        parent = model
        parts = name.split(".")
        for p in parts[:-1]:
            # ModuleList/Sequential children are indexed, not attributes
            parent = (parent[int(p)] if p.isdigit() else getattr(parent, p))
        last = parts[-1]
        mod = (parent[int(last)] if last.isdigit() else getattr(parent, last))
        try:
            new = HexagonQuantizedLinear.from_module(
                mod, layout_id=layout_id, execution=execution,
                symmetric=symmetric, resident_execution=resident_execution)
        except ModuleSwapError:
            if strict:
                raise
            continue
        if last.isdigit():
            parent[int(last)] = new
        else:
            setattr(parent, last, new)
        swapped[name] = new.handle_id
    return swapped


def materialize_resident_output(
    execution: torch_op.ResidentModelExecution,
    output: ResidentActivation | None = None,
) -> torch.Tensor:
    """The public model-terminal owner for the single final envelope D2H."""
    target = execution.current if output is None else output
    shape = None if target is None else target._host_shape
    host = execution.materialize(target)
    if shape is not None:
        return host.reshape(shape)
    return host


# ------------------------------------------------------------- torchao ----

def from_torchao_intx_tensor(w_ao) -> tuple[torch.Tensor, torch.Tensor]:
    """torchao ``IntxUnpackedToInt8Tensor`` -> ``(q [K, N] int8, scale [D, N])``.

    THE SECOND orientation point, and it transposes where :func:`weight_kn` does
    not: torchao quantizes an ``nn.Linear``, so its ``qdata`` is ``[N, K]`` and
    its ``scale`` is ``[N, D]`` with ``block_size = (1, group)`` -- the group
    runs along K, which is what this backend's per-(K-block, column) scale
    section means. The packer wants ``[K, N]`` and ``[D, N]``, so both are
    transposed here, once, with the geometry asserted rather than assumed.

    torchao's weight zero point must be all zero: the blob format has no weight
    zero point, so a non-zero one would be silently dropped.
    """
    qdata = w_ao.qdata
    scale = w_ao.scale
    zp = w_ao.zero_point
    if qdata.dtype != torch.int8:
        raise ModuleSwapError(f"torchao qdata must be int8, got {qdata.dtype}")
    if qdata.ndim != 2 or scale.ndim != 2:
        raise ModuleSwapError("torchao qdata/scale must both be 2D")
    n, k = int(qdata.shape[0]), int(qdata.shape[1])
    d = k // pf.K_BLOCK
    block = tuple(w_ao.block_size)
    if block != (1, pf.K_BLOCK):
        raise ModuleSwapError(
            f"torchao block_size is {block}; this backend needs "
            f"(1, {pf.K_BLOCK}) -- a group that is not the K-block cannot be "
            f"expressed by the blob's per-(K-block, column) scale section")
    if tuple(scale.shape) != (n, d):
        raise ModuleSwapError(
            f"torchao scale is {tuple(scale.shape)}, expected ({n}, {d})")
    if zp is not None and int(zp.abs().max()) != 0:
        raise ModuleSwapError(
            "torchao produced a non-zero WEIGHT zero point; the blob format has "
            "no weight zero point and would silently drop it. Quantize the "
            "weight with MappingType.SYMMETRIC")
    q_kn = qdata.t().contiguous()                 # [N, K] -> [K, N]
    s_dn = scale.t().contiguous().to(torch.float32)   # [N, D] -> [D, N]
    if tuple(q_kn.shape) != (k, n) or tuple(s_dn.shape) != (d, n):
        raise ModuleSwapError(
            f"transpose produced {tuple(q_kn.shape)} / {tuple(s_dn.shape)}, "
            f"expected ({k}, {n}) / ({d}, {n})")
    return q_kn, s_dn


def torchao_orientation_probes(w_ao, q_kn: torch.Tensor,
                               s_dn: torch.Tensor) -> list[dict]:
    """Head/middle/tail spot checks that the transpose did not swap (k, n).

    Returns one record per probe so a caller can print them: a transpose bug is
    invisible in aggregate error on a near-symmetric weight, and visible here.
    """
    k, n = q_kn.shape
    d = s_dn.shape[0]
    out = []
    for label, (kk, nn_) in (("head", (0, 0)),
                             ("mid", (k // 2 + 1, n // 2 + 3)),
                             ("tail", (k - 1, n - 1))):
        out.append({
            "probe": label, "k": kk, "n": nn_,
            "torchao_qdata[n,k]": int(w_ao.qdata[nn_, kk]),
            "blob_q[k,n]": int(q_kn[kk, nn_]),
            "q_match": int(w_ao.qdata[nn_, kk]) == int(q_kn[kk, nn_]),
            "torchao_scale[n,d]": float(w_ao.scale[nn_, kk // pf.K_BLOCK]),
            "blob_scale[d,n]": float(s_dn[kk // pf.K_BLOCK, nn_]),
            "scale_match": float(w_ao.scale[nn_, kk // pf.K_BLOCK])
            == float(s_dn[kk // pf.K_BLOCK, nn_]),
        })
    _ = d
    return out


def quantize_activation_torchao(x: torch.Tensor):
    """Per-token int8 activation using **torchao's own** primitives.

    Not a look-alike: this calls the same ``choose_qparams_affine`` /
    ``quantize_affine`` that ``IntxUnpackedToInt8Tensor`` uses for its
    ``INT8_ASYM_PER_TOKEN`` activation, so a comparison against a torchao
    reference is not confounded by a different quantizer. torchao's convention
    is ``x ~= scale * (q - zero_point)``, which is the bridge's convention too.
    """
    from torchao.quantization.quant_primitives import (
        _DTYPE_TO_QVALUE_BOUNDS, MappingType, choose_qparams_affine,
        quantize_affine)
    from torchao.quantization.utils import _get_per_token_block_size

    if x.ndim != 2:
        raise ModuleSwapError(f"activation must be 2D [M, K], got {x.ndim}D")
    qmin, qmax = _DTYPE_TO_QVALUE_BOUNDS[torch.int8]
    block = _get_per_token_block_size(x)
    scale, zp = choose_qparams_affine(
        x, MappingType.ASYMMETRIC, block, target_dtype=torch.int8,
        quant_min=qmin, quant_max=qmax, zero_point_dtype=torch.int8)
    q = quantize_affine(x, block, scale, zp, output_dtype=torch.int8,
                        quant_min=qmin, quant_max=qmax)
    return (q.contiguous(),
            scale.reshape(-1).to(torch.float32).contiguous(),
            zp.reshape(-1).to(torch.int32).contiguous())
