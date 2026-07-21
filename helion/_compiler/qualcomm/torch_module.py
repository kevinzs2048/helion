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

import torch
from torch import nn

from . import activation_bridge as ab
from . import pack_format as pf
from . import quantized_api as api
from . import torch_op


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
                 symmetric: bool = True) -> None:
        super().__init__()
        k, n = q_weight.shape
        self.k = int(k)
        self.n = int(n)
        self.layout_id = int(layout_id)
        self.format_version = int(pf.PACK_FORMAT_VERSION)
        self.execution = execution
        self.path = path
        self.symmetric = symmetric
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
                    symmetric: bool = True) -> "HexagonQuantizedLinear":
        k, n, _ = _kn_of(mod)
        why = geometry_reason(k, n)
        if why:
            raise ModuleSwapError(f"cannot swap this module: {why}")
        w_kn = weight_kn(mod)
        q, scale = quantize_weight_groupwise(w_kn, layout_id=layout_id)
        bias = getattr(mod, "bias", None)
        return cls(q, scale, bias, layout_id=layout_id, execution=execution,
                   path=path, symmetric=symmetric)

    # -- forward ------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape_out = x.shape[:-1] + (self.n,)
        flat = x.reshape(-1, x.shape[-1]).contiguous()
        if flat.shape[1] != self.k:
            raise ModuleSwapError(
                f"input K={flat.shape[1]} != weight K={self.k}")
        q, scale, zp = ab.quantize_activation_per_token(
            flat, symmetric=self.symmetric)
        out = torch.ops.helion_hexagon.quantized_linear(
            q.contiguous(), scale.contiguous(), zp.to(torch.int32).contiguous(),
            self.ensure_registered(), self.n, self.execution, self.path)
        if self.bias is not None:
            out = out + self.bias
        return out.reshape(shape_out)


def swap_layers(model: nn.Module, names: list[str], *,
                layout_id: int = api.LAYOUT_Q8, execution: str = "host",
                strict: bool = True) -> dict[str, str]:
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
            parent = getattr(parent, p)
        mod = getattr(parent, parts[-1])
        try:
            new = HexagonQuantizedLinear.from_module(
                mod, layout_id=layout_id, execution=execution)
        except ModuleSwapError:
            if strict:
                raise
            continue
        setattr(parent, parts[-1], new)
        swapped[name] = new.handle_id
    return swapped
