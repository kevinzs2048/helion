"""E-A2: Phase-E decode-fused model backend (48-projection GPT-2).

Routes all 48 GPT-2 transformer projections (12 layers × 4 projections/layer)
through the Phase-E decode-fused policy:
- M == 1 decode: fused Q8 1-RPC kernel
- M > 1 prefill: Phase-D staged 2-RPC chain (intentional policy)

The model-level backend accumulates per-projection evidence and provides
forward summary with:
- 48 complete (layer, module) identities
- Fused vs staged projection counts
- Total RPC count
- Distinct modules and shapes
- Execution/fallback/pool/cache/canary aggregates

Board-free: drives an injected runner (HelionDeviceJitRunner on silicon,
HostRefRunner for host verification).
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field

from . import phase_e_projection as pep
from . import q8_fused_projection_emit as fused_emit

N_LAYERS = 12
PROJECTIONS_PER_LAYER = ("attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj")
N_PROJECTIONS = N_LAYERS * len(PROJECTIONS_PER_LAYER)   # 48

# (K, N) per projection type -- the four supported shapes
PROJECTION_SHAPE = {
    "attn.c_attn": (768, 2304),
    "attn.c_proj": (768, 768),
    "mlp.c_fc": (768, 3072),
    "mlp.c_proj": (3072, 768),
}
LM_HEAD_SHAPE = (768, 50257)   # NOT compiler-supported (N-tail 17)

# Phase-E frozen identities
FUSED_BUILD_ID = "15483e9e6ba495ded1125eb5f95721fb"
FUSED_SYMBOL = "_hexkl_q8_fused_projection_slow"
FUSED_MODE = 512

STAGED_PARTIAL_BUILD_ID = "e654b0ccb69d8b9e303d31b69e49404c"
STAGED_PARTIAL_SYMBOL = "_hexkl_q8_corrected_partial_slow"
STAGED_EPILOGUE_BUILD_ID = "1bad9fa393cb3975518b883bdeae6a6e"
STAGED_EPILOGUE_SYMBOL = "_hexkl_q8_epilogue_helion_q8_scalar_epilogue"


def artifact_identity_table() -> dict:
    """The Phase-E artifact identity table: fused (M=1) and staged (M>1)."""
    return {
        "policy": "decode_fused_prefill_staged",
        "fused": {
            "build_id": FUSED_BUILD_ID,
            "symbol": FUSED_SYMBOL,
            "mode": FUSED_MODE,
            "rpc": 1,
            "condition": "m_eq_1",
        },
        "staged": {
            "partial_build_id": STAGED_PARTIAL_BUILD_ID,
            "partial_symbol": STAGED_PARTIAL_SYMBOL,
            "epilogue_build_id": STAGED_EPILOGUE_BUILD_ID,
            "epilogue_symbol": STAGED_EPILOGUE_SYMBOL,
            "rpc": 2,
            "condition": "m_gt_1",
        },
        "shapes": list(PROJECTION_SHAPE.items()),
        "n_layers": N_LAYERS,
        "projections_per_layer": list(PROJECTIONS_PER_LAYER),
        "n_projections": N_PROJECTIONS,
    }


@dataclass
class ModelForwardEvidence:
    policy: str = "decode_fused_prefill_staged"
    compiler_projections: list = field(default_factory=list)
    boundaries: list = field(default_factory=list)
    lm_head: dict | None = None

    @property
    def n_compiler_projections(self) -> int:
        return len(self.compiler_projections)

    @property
    def n_fused_projections(self) -> int:
        return sum(1 for p in self.compiler_projections
                   if p.get("selected_path") == "fused")

    @property
    def n_staged_projections(self) -> int:
        return sum(1 for p in self.compiler_projections
                   if p.get("selected_path") == "staged_policy")

    @property
    def total_rpc(self) -> int:
        return sum(p.get("rpc_total", 0) for p in self.compiler_projections)

    @property
    def distinct_modules(self) -> set:
        return {p["module"].split(".")[-1]  # extract module name from full path
                for p in self.compiler_projections}

    @property
    def distinct_shapes(self) -> set:
        return {(p["K"], p["N"]) for p in self.compiler_projections}

    @property
    def all_execution_device(self) -> bool:
        return (bool(self.compiler_projections) and
                all(p.get("execution") == "device"
                    for p in self.compiler_projections))

    @property
    def any_fallback(self) -> bool:
        return any(p.get("fallback_used", False)
                   for p in self.compiler_projections)

    def summary(self) -> dict:
        """Forward summary with actual ledger aggregates."""
        fused_build_ids = {p.get("build_id") for p in self.compiler_projections
                          if p.get("selected_path") == "fused"}
        staged_partial_ids = {p.get("partial_build_id")
                             for p in self.compiler_projections
                             if p.get("selected_path") == "staged_policy"}
        staged_epilogue_ids = {p.get("epilogue_build_id")
                              for p in self.compiler_projections
                              if p.get("selected_path") == "staged_policy"}

        return {
            "policy": self.policy,
            "n_compiler_projections": self.n_compiler_projections,
            "n_fused_projections": self.n_fused_projections,
            "n_staged_projections": self.n_staged_projections,
            "total_rpc": self.total_rpc,
            "distinct_modules": sorted(self.distinct_modules),
            "distinct_shapes": sorted(self.distinct_shapes),
            "fused_build_ids": sorted(fused_build_ids - {None}),
            "staged_partial_build_ids": sorted(staged_partial_ids - {None}),
            "staged_epilogue_build_ids": sorted(staged_epilogue_ids - {None}),
            "distinct_execution": sorted(
                {p.get("execution") for p in self.compiler_projections}),
            "all_execution_device": self.all_execution_device,
            "any_fallback": self.any_fallback,
            "lm_head": self.lm_head,
            "n_host_boundaries": len(self.boundaries),
        }


class GPT2CompilerBackendPhaseE:
    """Phase-E model-level backend: routes 48 projections through decode-fused policy.

    Explicit backend selector: M=1 → fused (1 RPC), M>1 → staged policy (2 RPC).
    No env/monkeypatch/global, no fallback. Accumulates per-projection evidence.

    Holds fused compute sources (one per shape) to eliminate cold-pool build miss.
    """

    def __init__(self, runner):
        self.runner = runner
        self.ev = ModelForwardEvidence()
        # Generate and cache fused compute source once per unique (K, N) shape
        self._fused_sources = {}
        for module, (k, n) in PROJECTION_SHAPE.items():
            shape_key = (k, n)
            if shape_key not in self._fused_sources:
                self._fused_sources[shape_key] = fused_emit.emit_q8_fused_projection_slow_c(
                    FUSED_SYMBOL)

    def run_projection(self, layer: int, module: str, act_u8, weight_blob,
                       ascale, azp, bias, n: int):
        """Route one projection through Phase-E decode-fused policy."""
        if module not in PROJECTIONS_PER_LAYER:
            raise ValueError(
                f"{module!r} not in supported projections {PROJECTIONS_PER_LAYER}")
        if not (0 <= layer < N_LAYERS):
            raise ValueError(f"layer must be 0-{N_LAYERS-1}, got {layer}")

        # Get fused source for this shape
        k, n_expected = PROJECTION_SHAPE[module]
        if n != n_expected:
            raise ValueError(f"{module} expects N={n_expected}, got {n}")
        fused_source = self._fused_sources[(k, n)]

        full = f"transformer.h.{layer}.{module}"
        res = pep.run_projection_helion_codegen_phase_e(
            full, "q8", act_u8, weight_blob, ascale, azp, bias, n,
            fused_source=fused_source, runner=self.runner)

        # Enrich evidence with layer/module identity
        ev = dict(res.evidence)
        ev.update({"layer": layer, "module": full})
        self.ev.compiler_projections.append(ev)
        return res

    def record_host_boundary(self, kind: str, layer: int | None = None,
                             detail: str = "") -> None:
        """Record a NON-compiler op (LayerNorm/attention/GELU/embedding)."""
        self.ev.boundaries.append(
            {"kind": kind, "layer": layer, "execution": "host", "detail": detail})

    def record_lm_head(self, *, M: int) -> None:
        """lm_head is host tail reference: N=50257 not multiple of 64."""
        k, n = LM_HEAD_SHAPE
        self.ev.lm_head = {
            "module": "lm_head", "K": k, "N": n, "M": M,
            "status": "host_tail_reference", "execution": "host",
            "compiler": False, "reason": f"N={n} not a multiple of 64 (tail 17)"}
