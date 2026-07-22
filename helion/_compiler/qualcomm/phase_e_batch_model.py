"""E-A3: Phase-E B=3 multi-session decode batch model backend.

Drives 3 independent GPT-2 decode sessions in lockstep: at each decode step,
every (layer, module) projection merges the three lanes into ONE M=3 fused RPC
via phase_e_batch_projection. Prefill is NOT batched here -- each session runs
its own Phase-D staged prefill (that policy is frozen and lives in E-A2).

RPC hard ledger (frozen target for this work order):
- prefill: 3 sessions x 96 staged RPC   = 288  (per-session, NOT batched)
- decode : 15 steps x 48 modules x 1 RPC = 720  (B=3 batched)
- total  :                                 1008
  vs E-A2 unbatched 2448  -> -58.824%
  vs Phase-D 4608          -> -78.125%

Every batched decode projection is exactly one host transport RPC and one
device kernel invoke (a single M=3 kernel), so decode host_rpc_envelopes ==
device_kernel_invokes == 720.
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field

from . import phase_e_batch_projection as pebp
from . import phase_e_model as pem
from . import q8_fused_projection_emit as fused_emit

N_LAYERS = pem.N_LAYERS
PROJECTIONS_PER_LAYER = pem.PROJECTIONS_PER_LAYER
N_PROJECTIONS = pem.N_PROJECTIONS
PROJECTION_SHAPE = pem.PROJECTION_SHAPE

BATCH_LANES = pebp.BATCH_LANES
FUSED_SYMBOL = pebp.FUSED_SYMBOL


@dataclass
class BatchForwardEvidence:
    policy: str = pebp.POLICY_ID
    batch_lanes: int = BATCH_LANES
    batched_decode_projections: list = field(default_factory=list)

    @property
    def n_batched_projections(self) -> int:
        return len(self.batched_decode_projections)

    @property
    def decode_host_rpc_envelopes(self) -> int:
        return sum(p.get("host_rpc_envelopes", 0)
                   for p in self.batched_decode_projections)

    @property
    def decode_device_kernel_invokes(self) -> int:
        return sum(p.get("device_kernel_invokes", 0)
                   for p in self.batched_decode_projections)

    @property
    def any_fallback(self) -> bool:
        return any(p.get("fallback_used", False)
                   for p in self.batched_decode_projections)

    @property
    def distinct_physical_m(self) -> set:
        return {p.get("physical_m") for p in self.batched_decode_projections}

    def summary(self) -> dict:
        build_ids = {p.get("build_id")
                     for p in self.batched_decode_projections} - {None}
        return {
            "policy": self.policy,
            "batch_axis": pebp.BATCH_AXIS,
            "batch_lanes": self.batch_lanes,
            "logical_m_per_lane": pebp.LOGICAL_M_PER_LANE,
            "physical_m": sorted(self.distinct_physical_m - {None}),
            "n_batched_decode_projections": self.n_batched_projections,
            "decode_host_rpc_envelopes": self.decode_host_rpc_envelopes,
            "decode_device_kernel_invokes": self.decode_device_kernel_invokes,
            "fused_build_ids": sorted(build_ids),
            "distinct_execution": sorted(
                {p.get("execution") for p in self.batched_decode_projections}),
            "any_fallback": self.any_fallback,
        }


class GPT2BatchDecodeBackend:
    """B=3 multi-session decode backend.

    Each decode-step projection over the three lanes is one M=3 fused RPC.
    Prefill is delegated per-session to the frozen E-A2 backend (staged policy),
    never batched here. No fallback, no M>1 staged router on the batch path.
    """

    def __init__(self, runner):
        self.runner = runner
        self.ev = BatchForwardEvidence()
        # One fused source per unique (K, N) shape (shape-independent emitter).
        self._fused_sources = {}
        for module, (k, n) in PROJECTION_SHAPE.items():
            if (k, n) not in self._fused_sources:
                self._fused_sources[(k, n)] = \
                    fused_emit.emit_q8_fused_projection_slow_c(FUSED_SYMBOL)

    def run_batch_decode_projection(self, decode_step: int, layer: int,
                                    module: str, lanes, weight_blob, bias, n: int):
        """Route one decode-step projection for BATCH_LANES sessions as one RPC."""
        if module not in PROJECTIONS_PER_LAYER:
            raise ValueError(
                f"{module!r} not in supported projections {PROJECTIONS_PER_LAYER}")
        if not (0 <= layer < N_LAYERS):
            raise ValueError(f"layer must be 0-{N_LAYERS-1}, got {layer}")

        k, n_expected = PROJECTION_SHAPE[module]
        if n != n_expected:
            raise ValueError(f"{module} expects N={n_expected}, got {n}")
        fused_source = self._fused_sources[(k, n)]

        full = f"transformer.h.{layer}.{module}"
        res = pebp.run_batch_decode_projection(
            full, "q8", lanes, weight_blob, bias, n,
            fused_source=fused_source, runner=self.runner,
            decode_step=decode_step, layer=layer, module=full)

        self.ev.batched_decode_projections.append(dict(res.evidence))
        return res
