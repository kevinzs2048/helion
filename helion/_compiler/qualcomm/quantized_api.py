"""The explicit Hexagon quantized-matmul API.

This is **the only supported entry to the fused Hexagon kernels**, not a test
bypass. The bare ``mm(uint8, int8)`` graph path stays LEGACY and must not be
described as having the fused path: the M5-F1.0 audit found that the matched
subgraph carries no scale of either kind, so it cannot express what the fused
kernel needs, and inventing one would be fabricating a number the caller never
supplied.

Two stages on purpose.

**Preparation** turns a logical weight plus its scale into an immutable
``PackedWeightHandle``. Packing is expensive and weight-shaped, so it happens
once and is keyed on content; the handle carries the hashes that make that
keying checkable. A raw untyped blob is deliberately NOT the interface -- a
caller holding only bytes cannot tell a Q4 blob from a Q8 one, which is exactly
the confusion the format's layout IDs exist to prevent.

**Execution** takes uint8 activations, their per-row scale, and a handle. The
activation scale is REQUIRED: there is no default, no inference from the uint8
data, and no silent zero. A missing scale means the caller has not quantized
their activations yet, and the honest answer is to say so.

Two caches, keyed on different things because they are invalidated by different
things:

* the **kernel build** depends only on what changes the SOURCE -- ABI, mode,
  layout, arch, codegen text and flags, numerics contract. The generated C does
  not mention M, N or K (they are runtime loop bounds), so putting a shape in
  this key would only cause spurious rebuilds;
* the **packed weight** depends on the weight and scale CONTENT, K/N, layout,
  format version and packer version. Changing M must not repack; changing one
  weight byte must.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from dataclasses import field

import numpy as np
import torch

from . import f32_epilogue as ep
from . import fused
from . import numerics_status as ns
from . import pack_format as pf
from . import q4_partial as q4m
from . import q8_partial as q8m
from . import routing as rt
from . import weight_pack

PACKER_VERSION = "m5a.v1"
API_VERSION = "m5f.v1"

LAYOUT_Q8 = pf.LAYOUT_HELION_Q8X4X2_KBLOCK_V1
LAYOUT_Q4 = pf.LAYOUT_HELION_Q4X4X2_KBLOCK_V1


class QuantizedApiError(ValueError):
    """A contract violation at the API boundary."""


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _packer_source_hash() -> str:
    import inspect

    return _sha(
        (inspect.getsource(weight_pack) + inspect.getsource(pf)).encode()
    )[:16]


def _check_scale(a: np.ndarray, what: str) -> None:
    """finite, non-negative, and +0.0 is the only legal zero."""
    v = ep.scale_violation(a)
    if v == ep.HEX_KSTAT_SCALE_NOT_FINITE:
        raise QuantizedApiError(f"{what} contains NaN or Inf")
    if v == ep.HEX_KSTAT_SCALE_NEGATIVE:
        raise QuantizedApiError(
            f"{what} contains a negative value or -0.0 (+0.0 is legal). "
            f"-0.0 is caught by the sign bit, not by a comparison, because "
            f"`-0.0 < 0` is false and it would silently negate a column"
        )


@dataclass(frozen=True)
class PackedWeightHandle:
    """An immutable packed weight plus everything needed to key and check it."""

    blob: bytes
    layout_id: int
    format_version: int
    k: int
    n: int
    d: int
    blob_sha256: str
    weight_sha256: str
    scale_sha256: str
    packer_version: str
    packer_source_sha256: str
    cache_id: str
    _frozen: bool = field(default=True, repr=False)

    @property
    def layout_name(self) -> str:
        return pf.LAYOUT_NAMES[self.layout_id]

    @property
    def is_q4(self) -> bool:
        return self.layout_id == LAYOUT_Q4

    def validate(self) -> None:
        """Re-check the blob against its own record and the M5-A validator.

        A handle whose bytes were edited after packing must not be usable; the
        hash is what makes tampering visible rather than merely unlikely.
        """
        if _sha(self.blob) != self.blob_sha256:
            raise QuantizedApiError(
                "packed blob does not match its recorded SHA256 -- the handle "
                "has been modified since it was prepared"
            )
        rc = pf.validate_blob(self.blob, self.k, self.n, self.layout_id)
        if rc != 0:
            raise QuantizedApiError(
                f"packed blob rejected by the format validator: "
                f"{rc} ({pf.BLOB_STATUS_NAMES.get(rc, 'unknown')})"
            )

    def as_evidence(self) -> dict[str, object]:
        return {
            "layout_id": self.layout_id, "layout_name": self.layout_name,
            "format_version": self.format_version,
            "K": self.k, "N": self.n, "D": self.d,
            "blob_bytes": len(self.blob), "blob_sha256": self.blob_sha256,
            "weight_sha256": self.weight_sha256,
            "scale_sha256": self.scale_sha256,
            "packer_version": self.packer_version,
            "packed_cache_id": self.cache_id,
        }


def prepare_hexagon_weight(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    layout: int,
) -> PackedWeightHandle:
    """Pack a logical ``[K,N]`` weight and its ``[K/256,N]`` scale.

    Uses the M5-A production packer and ``build_blob``; the prototype repo is
    never involved. Re-preparing after mutating the source tensor produces a new
    cache id -- the handle is a snapshot, not a view.
    """
    if layout not in (LAYOUT_Q8, LAYOUT_Q4):
        raise QuantizedApiError(
            f"layout must be Q8 ({LAYOUT_Q8}) or Q4 ({LAYOUT_Q4}), got {layout}")
    if not isinstance(weight, torch.Tensor) or weight.dtype != torch.int8:
        raise QuantizedApiError("weight must be an int8 tensor [K, N]")
    if weight.ndim != 2:
        raise QuantizedApiError(f"weight must be 2D [K, N], got {weight.ndim}D")
    k, n = weight.shape
    if k <= 0 or k % pf.K_BLOCK:
        raise QuantizedApiError(f"K={k} must be a positive multiple of {pf.K_BLOCK}")
    if n <= 0 or n % pf.N_TILE:
        raise QuantizedApiError(f"N={n} must be a positive multiple of {pf.N_TILE}")
    if layout == LAYOUT_Q4:
        lo, hi = int(weight.min()), int(weight.max())
        if lo < q4m.Q4_MIN or hi > q4m.Q4_MAX:
            raise QuantizedApiError(
                f"Q4 weight must be in [{q4m.Q4_MIN}, {q4m.Q4_MAX}], got [{lo}, {hi}]")
    d = k // pf.K_BLOCK
    if not isinstance(weight_scale, torch.Tensor) or weight_scale.dtype != torch.float32:
        raise QuantizedApiError("weight_scale must be a float32 tensor [K/256, N]")
    if tuple(weight_scale.shape) != (d, n):
        raise QuantizedApiError(
            f"weight_scale must be [{d}, {n}], got {tuple(weight_scale.shape)}")
    ws_np = weight_scale.detach().cpu().numpy()
    _check_scale(ws_np, "weight_scale")

    w_c = weight.detach().cpu().contiguous()
    blob = pf.build_blob(w_c, weight_scale.detach().cpu().contiguous(),
                         layout_id=layout)
    w_sha = _sha(w_c.numpy().tobytes())
    s_sha = _sha(np.ascontiguousarray(ws_np).tobytes())
    psrc = _packer_source_hash()
    cache_id = _sha(
        "|".join([w_sha, s_sha, str(k), str(n), str(layout),
                  str(pf.PACK_FORMAT_VERSION), PACKER_VERSION, psrc]).encode()
    )[:32]
    return PackedWeightHandle(
        blob=blob, layout_id=layout, format_version=pf.PACK_FORMAT_VERSION,
        k=k, n=n, d=d, blob_sha256=_sha(blob), weight_sha256=w_sha,
        scale_sha256=s_sha, packer_version=PACKER_VERSION,
        packer_source_sha256=psrc, cache_id=cache_id)


def load_packed_weight(blob: bytes, *, k: int, n: int, layout: int) -> PackedWeightHandle:
    """Adopt an existing blob -- after running the full M5-A validator.

    Arbitrary bytes are not accepted: the validator is what turns "some data"
    into a handle, and the layout is passed explicitly rather than guessed from
    the bytes (guessing is the failure the format's IDs exist to prevent).
    """
    rc = pf.validate_blob(blob, k, n, layout)
    if rc != 0:
        raise QuantizedApiError(
            f"blob rejected by the format validator: {rc} "
            f"({pf.BLOB_STATUS_NAMES.get(rc, 'unknown')})")
    geo = pf.blob_geometry(layout, k, n)
    sec = blob[geo.scale_off: geo.scale_off + geo.scale_bytes]
    body = blob[geo.packed_off: geo.packed_off + geo.packed_bytes]
    return PackedWeightHandle(
        blob=blob, layout_id=layout, format_version=pf.PACK_FORMAT_VERSION,
        k=k, n=n, d=k // pf.K_BLOCK, blob_sha256=_sha(blob),
        weight_sha256=_sha(body), scale_sha256=_sha(sec),
        packer_version="adopted", packer_source_sha256=_packer_source_hash(),
        cache_id=_sha(blob)[:32])


# --- kernel build cache -------------------------------------------------------
@dataclass(frozen=True)
class KernelBuildKey:
    """Only what changes the SOURCE. Runtime M/N/K are deliberately absent."""

    abi_version: int
    mode: int
    layout_id: int
    arch: str
    source_sha256: str
    flags_sha256: str
    numerics_contract: str
    # Device files this mode compiles or reads, by content. Empty for a mode
    # that declares none, so their build key is exactly what it was before this
    # field existed.
    deps_sha256: str = _sha(b"")

    @property
    def cache_id(self) -> str:
        fields = ["abi_version", "mode", "layout_id", "arch", "source_sha256",
                  "flags_sha256", "numerics_contract"]
        if self.deps_sha256 != _sha(b""):
            fields.append("deps_sha256")
        return _sha("|".join(str(getattr(self, f)) for f in fields).encode())[:32]


def kernel_build_key(mode: int, *, hvx: bool = True, fast_fake: bool = False,
                     arch: str = rt.SUPPORTED_ARCH) -> KernelBuildKey:
    from .device import abi
    from .device import hexagon_cross as hx

    layout = fused.MODE_LAYOUT[mode]
    src = (fused.kernel_c(mode)
           + fused.adapter_c(mode, hvx=hvx, fast_fake=fast_fake))
    # Every device file this build compiles or reads, hashed IN ORDER. A key that
    # ignored them would hand back a cached .so built from the old helper text.
    names = fused.support_sources(mode) + fused.dependency_headers(mode)
    deps = _sha("|".join(
        f"{n}:{_sha((hx.device_dir() / n).read_bytes())}"
        for n in names).encode())
    return KernelBuildKey(
        abi_version=abi.ABI_VERSION, mode=mode, layout_id=layout, arch=arch,
        source_sha256=_sha(src.encode()),
        flags_sha256=_sha(str(hx.CODEGEN_FLAGS).encode()),
        numerics_contract=rt.NUMERICS_FOR_MODE[mode],
        deps_sha256=deps)


# --- execution ----------------------------------------------------------------
def _host_reference(act: np.ndarray, handle: PackedWeightHandle,
                    ascale: np.ndarray) -> np.ndarray:
    """The documented semantics, on the host: integer dot then the frozen
    fp32 epilogue order. This is what ``execution='host'`` computes."""
    geo = pf.blob_geometry(handle.layout_id, handle.k, handle.n)
    ws = np.frombuffer(
        handle.blob[geo.scale_off: geo.scale_off + geo.scale_bytes],
        dtype=np.float32).reshape(handle.d, handle.n)
    body = handle.blob[geo.packed_off: geo.packed_off + geo.packed_bytes]
    if handle.is_q4:
        from .weight_pack import unpack_q4x4x2

        w = unpack_q4x4x2(torch.frombuffer(bytearray(body), dtype=torch.uint8),
                          handle.k, handle.n).numpy()
        partial = q4m.reference_partial(act, w)
    else:
        from .weight_pack import unpack_q8x4x2

        w = unpack_q8x4x2(torch.frombuffer(bytearray(body), dtype=torch.int8),
                          handle.k, handle.n).numpy()
        partial = q8m.reference_partial(act, w)
    return ep.reference_fp32_ops(partial, ws, ascale)


def hexagon_quantized_matmul(
    activation: torch.Tensor,
    activation_scale: torch.Tensor,
    packed_weight: PackedWeightHandle,
    *,
    execution: str = "host",
    path: str = "auto",
    arch: str = rt.SUPPORTED_ARCH,
    epilogue: str = "default",
    experimental_numerics: bool = False,
    _device_runner=None,
) -> torch.Tensor:
    """uint8 x packed weight -> float32 ``[M, N]``.

    ``activation_scale`` is REQUIRED and is never inferred. Returns a real
    ``torch.float32`` tensor, not a path to a dump.

    ``epilogue="default"`` is the shipped behaviour, unchanged: Q4 runs mode 17.
    ``epilogue="scalar_ieee"`` asks for the Q4 fidelity kernel, mode 18, and is
    REFUSED unless ``experimental_numerics=True`` is passed in the same call --
    that kernel's error model is not established, and a path reachable by naming
    one thing is a path somebody reaches by accident. Neither flag is ever read
    from the environment or from global state.
    """
    if not isinstance(packed_weight, PackedWeightHandle):
        raise QuantizedApiError(
            "packed_weight must be a PackedWeightHandle from "
            "prepare_hexagon_weight() or load_packed_weight() -- raw bytes are "
            "not accepted, because a caller holding bytes cannot tell Q4 from Q8")
    packed_weight.validate()
    if not isinstance(activation, torch.Tensor) or activation.dtype != torch.uint8:
        raise QuantizedApiError(
            f"activation must be uint8 [M, K]; got "
            f"{getattr(activation, 'dtype', type(activation))}. Signed activation "
            f"needs the deferred zero-point extension")
    if activation.ndim != 2:
        raise QuantizedApiError(f"activation must be 2D [M, K], got {activation.ndim}D")
    m, k = activation.shape
    if k != packed_weight.k:
        raise QuantizedApiError(
            f"activation K={k} != packed weight K={packed_weight.k}")
    if m <= 0:
        raise QuantizedApiError(f"M must be >= 1, got {m}")
    if activation_scale is None:
        raise QuantizedApiError(
            "activation_scale is required: it is never inferred from the uint8 "
            "data and never defaulted")
    if (not isinstance(activation_scale, torch.Tensor)
            or activation_scale.dtype != torch.float32):
        raise QuantizedApiError("activation_scale must be a float32 tensor [M]")
    if tuple(activation_scale.shape) != (m,):
        raise QuantizedApiError(
            f"activation_scale must be [{m}], got {tuple(activation_scale.shape)}")
    a_np = activation_scale.detach().cpu().numpy()
    _check_scale(a_np, "activation_scale")

    try:
        epi = rt.Epilogue(epilogue)
    except ValueError:
        raise QuantizedApiError(
            f"epilogue must be one of "
            f"{[e.value for e in rt.Epilogue]}, got {epilogue!r}") from None
    if not isinstance(experimental_numerics, bool):
        raise QuantizedApiError(
            f"experimental_numerics must be a bool, got "
            f"{type(experimental_numerics).__name__}")
    mode_map = {"auto": rt.Mode.AUTO, "fast": rt.Mode.FORCE_FAST}
    cfg = rt.RouteConfig(
        execution=execution,
        mode=mode_map.get(path, rt.Mode.AUTO),
        path=(rt.Path.SLOW if path == "slow"
              else rt.Path.FAST_FAKE if path == "fast_fake" else None),
        epilogue=epi,
        experimental_numerics=experimental_numerics,
    )
    decision = rt.decide(
        cfg, act_dtype="uint8", k=k, n=packed_weight.n,
        layout_id=packed_weight.layout_id,
        blob_format_version=packed_weight.format_version, arch=arch,
        has_activation_scale=True)

    act_np = activation.detach().cpu().numpy()
    if execution == "host":
        out = _host_reference(act_np, packed_weight, a_np)
        t = torch.from_numpy(np.ascontiguousarray(out))
        t.helion_route_evidence = {**decision.as_evidence(),
                                   "execution": "host",
                                   "packed": packed_weight.as_evidence()}
        return t
    if _device_runner is None:
        raise QuantizedApiError(
            "execution='device' requires a configured device runner; it is not "
            "reachable in this environment (and must not silently fall back to "
            "host -- that would report device numbers for host work)")
    return _device_runner(act_np, packed_weight, a_np, decision)
