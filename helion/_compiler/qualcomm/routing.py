"""Which path a Qualcomm matmul takes, and the evidence for it.

Routing is a DECISION, and a decision that cannot be inspected is indistinguish-
able from luck. Every call returns a ``RouteDecision`` naming the path, the
reason, the mode, the layout, the numerics status and the build -- so a test can
assert the fast path was taken instead of inferring it from a number that looks
right or a timing that looks fast. Both of those inferences have been wrong in
this project before.

Three rules shape the table:

* **default is unchanged.** FAST is opt-in. A backend that silently starts using
  a new kernel is a backend whose regressions are attributed to the wrong change.
* **unsupported in AUTO is not an error** -- it falls back to the existing path
  and records WHY, so "it didn't get faster" has an answer.
* **unsupported under FORCE is an error**, loudly, because the caller asked for
  something this input cannot have and quietly giving them something else is how
  a benchmark ends up measuring the wrong kernel.

And one that is not about speed at all: a path whose numerics status is not
production-ready may not be selected, however fast it is. That gate is what keeps
``qf32_epilogue_unvalidated`` from being reachable by accident.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass
from dataclasses import field

from . import fused
from . import numerics_status as ns
from . import pack_format as pf

SUPPORTED_ARCH = "v73"


class Path(str, enum.Enum):
    """Where the work actually runs."""

    LEGACY = "legacy"  # the pre-existing path; unchanged, still the default
    SLOW = "slow"  # board scalar reference
    FAST_FAKE = "fast_fake"  # board vector skeleton, scalar body
    FAST = "fast"  # board fused HVX


class Mode(str, enum.Enum):
    AUTO = "auto"  # use FAST when supported, otherwise fall back and say why
    FORCE_FAST = "force_fast"  # FAST or a loud failure -- never a silent fallback
    OFF = "off"  # the default: behave exactly as before


@dataclass(frozen=True)
class RouteConfig:
    """Explicit configuration. The defaults reproduce today's behaviour."""

    execution: str = "host"  # "host" | "device"
    mode: Mode = Mode.OFF
    path: Path | None = None  # pin a specific board path (judge use)

    def __post_init__(self) -> None:
        if self.execution not in ("host", "device"):
            raise ValueError(f"execution must be host|device, got {self.execution!r}")


@dataclass(frozen=True)
class RouteDecision:
    """What was chosen and everything needed to check it."""

    selected_path: Path
    reason: str
    mode: int | None = None  # the device kernel mode selector
    layout_id: int | None = None
    numerics_status: str = ns.UNKNOWN
    build_id: str | None = None
    unsupported_reasons: tuple[str, ...] = field(default_factory=tuple)

    @property
    def is_fast(self) -> bool:
        return self.selected_path is Path.FAST

    def as_evidence(self) -> dict[str, object]:
        """Flat, serialisable, and complete enough to assert on."""
        return {
            "selected_path": self.selected_path.value,
            "reason": self.reason,
            "mode": self.mode,
            "layout_id": self.layout_id,
            "layout_name": (pf.LAYOUT_NAMES.get(self.layout_id)
                            if self.layout_id is not None else None),
            "numerics_status": self.numerics_status,
            "production_ready": ns.is_production_ready(self.numerics_status),
            "build_id": self.build_id,
            "unsupported_reasons": list(self.unsupported_reasons),
        }


class RoutingUnsupported(Exception):
    """FORCE_FAST was asked for on an input that cannot have it."""


FUSED_MODE_FOR_LAYOUT = {
    pf.LAYOUT_HELION_Q8X4X2_KBLOCK_V1: fused.MODE_Q8_FUSED_U8_F32_V1,
    pf.LAYOUT_HELION_Q4X4X2_KBLOCK_V1: fused.MODE_Q4_FUSED_U8_F32_V1,
}
NUMERICS_FOR_LAYOUT = {
    pf.LAYOUT_HELION_Q8X4X2_KBLOCK_V1: ns.Q8_FUSED_QF32_VALIDATED_V73,
    pf.LAYOUT_HELION_Q4X4X2_KBLOCK_V1: ns.Q4_FUSED_QF32_VALIDATED_V73,
}


def unsupported_reasons(
    *,
    act_dtype: str,
    k: int,
    n: int,
    layout_id: int,
    blob_format_version: int,
    arch: str,
    has_activation_scale: bool,
    numerics: str | None = None,
) -> tuple[str, ...]:
    """Every reason this input cannot take FAST. Empty tuple means it can.

    ALL reasons are collected rather than returning at the first: "it fell back"
    is much less useful than "it fell back for these three reasons", and a caller
    fixing one of them wants to know what is still in the way.
    """
    bad: list[str] = []
    if act_dtype != "uint8":
        bad.append(f"activation dtype {act_dtype!r} is not uint8")
    if layout_id not in FUSED_MODE_FOR_LAYOUT:
        name = pf.LAYOUT_NAMES.get(layout_id, "unregistered")
        bad.append(f"layout {layout_id} ({name}) has no fused kernel")
    if blob_format_version != pf.PACK_FORMAT_VERSION:
        bad.append(
            f"blob format version {blob_format_version} != {pf.PACK_FORMAT_VERSION}")
    if k <= 0 or k % pf.K_BLOCK:
        bad.append(f"K={k} is not a positive multiple of {pf.K_BLOCK}")
    if n <= 0 or n % pf.N_TILE:
        bad.append(f"N={n} is not a positive multiple of {pf.N_TILE}")
    if arch != SUPPORTED_ARCH:
        bad.append(f"arch {arch!r} != {SUPPORTED_ARCH!r} (the envelope is v73-only)")
    if not has_activation_scale:
        bad.append("no per-row activation scale supplied")
    if layout_id in FUSED_MODE_FOR_LAYOUT:
        status = numerics if numerics is not None else NUMERICS_FOR_LAYOUT[layout_id]
        if not ns.is_production_ready(status):
            bad.append(f"numerics status {status!r} is not production-ready")
    return tuple(bad)


def decide(
    config: RouteConfig,
    *,
    act_dtype: str,
    k: int,
    n: int,
    layout_id: int,
    blob_format_version: int = pf.PACK_FORMAT_VERSION,
    arch: str = SUPPORTED_ARCH,
    has_activation_scale: bool = True,
    numerics: str | None = None,
    build_id: str | None = None,
) -> RouteDecision:
    """Pick a path and record why."""
    if config.mode is Mode.OFF and config.path is None:
        return RouteDecision(
            Path.LEGACY, "fused routing is off by default (opt in explicitly)")

    reasons = unsupported_reasons(
        act_dtype=act_dtype, k=k, n=n, layout_id=layout_id,
        blob_format_version=blob_format_version, arch=arch,
        has_activation_scale=has_activation_scale, numerics=numerics)

    # An explicitly pinned board path is a judge facility: it still requires the
    # shape/layout to be routable, but it does not require FAST.
    if config.path in (Path.SLOW, Path.FAST_FAKE):
        blocking = [r for r in reasons if "numerics status" not in r]
        if blocking:
            raise RoutingUnsupported(
                f"path={config.path.value} requested but the input is not "
                f"routable: {blocking}")
        return RouteDecision(
            config.path, f"path pinned to {config.path.value}",
            mode=FUSED_MODE_FOR_LAYOUT.get(layout_id), layout_id=layout_id,
            numerics_status=(numerics or NUMERICS_FOR_LAYOUT.get(layout_id, ns.UNKNOWN)),
            build_id=build_id)

    if reasons:
        if config.mode is Mode.FORCE_FAST:
            raise RoutingUnsupported(
                "IN_DOMAIN_UNSUPPORTED: force_fast requested but this input "
                f"cannot take the fused path: {list(reasons)}")
        return RouteDecision(
            Path.LEGACY, "unsupported for the fused path; kept the existing one",
            layout_id=layout_id, unsupported_reasons=reasons)

    status = numerics if numerics is not None else NUMERICS_FOR_LAYOUT[layout_id]
    return RouteDecision(
        Path.FAST, "uint8 activation + fused-capable blob on v73",
        mode=FUSED_MODE_FOR_LAYOUT[layout_id], layout_id=layout_id,
        numerics_status=status, build_id=build_id)
