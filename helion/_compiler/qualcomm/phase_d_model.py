"""D-A3: the 48-projection GPT-2 compiler backend (model-level integration).

Routes the 48 supported transformer linear projections (12 layers x
{attn.c_attn, attn.c_proj, mlp.c_fc, mlp.c_proj}) through the accepted Phase-D
staged chain -- corrected partial RPC -> scalar epilogue RPC -> host bias -- with
activation per-token asymmetric quantization (Q8: ``-zp_u8*sumw``; Q4:
``-8*Sum_act - zp_u8*logical_sumw``). ONE shared device runner drives the whole
generation session: the corrected-partial and epilogue artifacts are shape-
agnostic (M/N/K runtime), so a single build id per dtype serves all four shapes --
the build cache and the static weight blobs are reused, never recompiled or
re-uploaded per token.

``lm_head`` (N=50257, N%64=17) is NOT a compiler projection: it is recorded as
``host_tail_reference`` and is not one of the 48. Other boundaries (LayerNorm,
attention softmax, GELU, embeddings) are host ops, recorded truthfully.

This module is the explicit model-level backend selector (no env var, no
monkeypatch, no global mutable state) and the per-projection evidence contract.
Board-free: it drives an injected runner (the real ``HelionDeviceJitRunner`` on
silicon; ``HostRefRunner`` for host verification).
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field

from . import phase_d_projection as pdp

N_LAYERS = 12
PROJECTIONS_PER_LAYER = ("attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj")
N_PROJECTIONS = N_LAYERS * len(PROJECTIONS_PER_LAYER)   # 48

# (K, N) per projection type -- the four supported shapes.
PROJECTION_SHAPE = {
    "attn.c_attn": (768, 2304),
    "attn.c_proj": (768, 768),
    "mlp.c_fc": (768, 3072),
    "mlp.c_proj": (3072, 768),
}
LM_HEAD_SHAPE = (768, 50257)   # NOT compiler-supported (N-tail 17)

# The frozen shape-agnostic device build ids (D-A1/D-A2 + Gap B epilogue).
#
# REBASED at F-A10.1.3 (B contract 8cc80117). Superseded Phase D values, kept
# here so the old identity never disappears from the record:
#
#     q8: e654b0ccb69d8b9e303d31b69e49404c  -> 64c609ee45d5f707ae69e0946259c37b
#     q4: 807eb63ccc5d9c3c2d25fa0a04bab0ad  -> 62cf0becd2bfbad5a1498c7269e1f32c
#
# Named cause: 805225ea (Phase F-A2.5) added
# ``#define HEX_ERR_LEGACY_UNSUPPORTED 1006`` at helion_hexagon_abi.h:20, i.e.
# inside the BASE region, in the legacy namespace. ``deps_sha`` hashes that
# header, so a genuine legacy-ABI addition genuinely moved the artifact
# identity. F-A3.5's base-region projection neither can nor should absorb it:
# the projection exists to ignore RESIDENT-region growth, and by its own design
# "a future edit to the base region still moves the legacy identity". Only
# pinning deps_sha to the 2026-07-22 header bytes would reproduce the old ids,
# which would turn deps_sha into a constant and stop it detecting any future
# ABI break -- rejected.
#
# This rebase is bookkeeping only. Across the change the kernel, adapter,
# spec_build, compute_source, ir and artifact hashes are all unchanged for both
# dtypes, and no numeric anchor is touched: F-A10.1 reproduced all 15 Phase D
# Q8 E2E values bit-exactly on silicon while the drifted id was already
# present. Evidence: worker-a/f_a10_1_2/F_A10_1_2_REBASE_EVIDENCE.md.
CORRECTED_PARTIAL_BUILD_ID = {
    "q8": "64c609ee45d5f707ae69e0946259c37b",
    "q4": "62cf0becd2bfbad5a1498c7269e1f32c",
}
# The pre-F-A10.1.3 Phase D identities, retained for provenance. Never delete:
# B's IDENTITY_REBASE_WITHOUT_NAMED_CAUSE requires the superseded value and its
# named cause to remain recoverable.
SUPERSEDED_CORRECTED_PARTIAL_BUILD_ID = {
    "q8": "e654b0ccb69d8b9e303d31b69e49404c",
    "q4": "807eb63ccc5d9c3c2d25fa0a04bab0ad",
}
SUPERSEDED_BUILD_ID_CAUSE = (
    "805225ea Phase F-A2.5: HEX_ERR_LEGACY_UNSUPPORTED 1006 added to the base "
    "region of helion_hexagon_abi.h (legacy namespace, hashed by deps_sha)"
)
CORRECTED_PARTIAL_SYMBOL = {
    "q8": "_hexkl_q8_corrected_partial_slow",
    "q4": "_hexkl_q4_corrected_partial_slow",
}
# REBASED at F-A10.1.3 for the same named cause as the corrected-partial ids
# above: q8_epilogue_jit.build_descriptor also folds the whole
# helion_hexagon_abi.h into its deps_sha, and 805225ea grew that header's base
# region. Its other two deps (helion_f32_epilogue.h, helion_pack_format.h) are
# byte-identical at Phase D and HEAD, so abi.h is again the sole contributor.
# Bookkeeping only: all six epilogue hashes (generated_source, kernel, adapter,
# spec, ir, artifact) and the emitted symbol are byte-identical on the ancestor
# tree that still produces 1bad9fa3.. and on HEAD.
#   1bad9fa393cb3975518b883bdeae6a6e -> 7b1aae58b7c164c9a394602bf775ab77
# Found because it halted the HEAD Gate 1a run at stage "short"; the rebase of
# the corrected-partial ids alone was not sufficient to start the gate.
EPILOGUE_BUILD_ID = "7b1aae58b7c164c9a394602bf775ab77"
SUPERSEDED_EPILOGUE_BUILD_ID = "1bad9fa393cb3975518b883bdeae6a6e"
EPILOGUE_SYMBOL = "_hexkl_q8_epilogue_helion_q8_scalar_epilogue"


def artifact_identity_table(dtype: str) -> dict:
    """The ``{module: {dtype, K, N, partial_build_id, partial_symbol, epilogue_*}}``
    table for one dtype. The corrected-partial artifact is shape-agnostic, so ONE
    partial build id serves all four shapes -- reported explicitly so a shape
    drift or host fallback can never masquerade as reuse."""
    if dtype not in ("q8", "q4"):
        raise ValueError(f"dtype must be q8/q4, got {dtype!r}")
    pid = CORRECTED_PARTIAL_BUILD_ID[dtype]
    psym = CORRECTED_PARTIAL_SYMBOL[dtype]
    rows = {}
    for module, (k, n) in PROJECTION_SHAPE.items():
        rows[module] = {"dtype": dtype, "K": k, "N": n,
                        "partial_build_id": pid, "partial_symbol": psym,
                        "epilogue_build_id": EPILOGUE_BUILD_ID,
                        "epilogue_symbol": EPILOGUE_SYMBOL}
    return {"dtype": dtype, "rows": rows,
            "partial_build_id_reused_across_shapes": True,
            "distinct_partial_build_ids": [pid],
            "epilogue_build_id": EPILOGUE_BUILD_ID}


def verify_artifact_identity(dtype: str) -> dict:
    """SDK-gated: rebuild the corrected-partial descriptor for all four shapes and
    assert the frozen table (build id actually reused, no drift)."""
    from . import q4_corrected_partial_device as q4d
    from . import q8_corrected_partial_device as q8d
    mod = q8d if dtype == "q8" else q4d
    ids = set()
    for _module, (k, n) in PROJECTION_SHAPE.items():
        d = mod.build_descriptor(1, n, k, "slow")
        ids.add(d["build_id"])
    ok = ids == {CORRECTED_PARTIAL_BUILD_ID[dtype]}
    return {"dtype": dtype, "rebuilt_ids": sorted(ids), "matches_frozen": ok}


@dataclass
class ModelForwardEvidence:
    dtype: str
    compiler_projections: list = field(default_factory=list)
    boundaries: list = field(default_factory=list)   # host ops (LN/attn/GELU/...)
    lm_head: dict | None = None

    @property
    def n_compiler_projections(self) -> int:
        return len(self.compiler_projections)

    @property
    def total_rpc(self) -> int:
        return sum(p["rpc_total"] for p in self.compiler_projections)

    def summary(self) -> dict:
        return {
            "dtype": self.dtype,
            "n_compiler_projections": self.n_compiler_projections,
            "total_rpc": self.total_rpc,
            "distinct_partial_build_ids": sorted(
                {p["partial_build_id"] for p in self.compiler_projections}),
            "distinct_epilogue_build_ids": sorted(
                {p["epilogue_build_id"] for p in self.compiler_projections}),
            "distinct_execution": sorted(
                {p["execution"] for p in self.compiler_projections}),
            "all_execution_device": bool(self.compiler_projections) and all(
                p["execution"] == "device" for p in self.compiler_projections),
            "any_host_fallback": any(p["host_fallback"]
                                     for p in self.compiler_projections),
            "any_handwritten": any(p["handwritten_mode_16_17_18_used"]
                                   for p in self.compiler_projections),
            "lm_head": self.lm_head,
            "n_host_boundaries": len(self.boundaries),
        }


class GPT2CompilerBackend:
    """Explicit model-level backend: routes the 48 projections through the shared
    runner and accumulates per-projection evidence. No env/monkeypatch/global."""

    def __init__(self, runner, dtype: str):
        if dtype not in ("q8", "q4"):
            raise ValueError(f"dtype must be q8/q4, got {dtype!r}")
        self.runner = runner            # ONE shared runner for the whole session
        self.dtype = dtype
        self.ev = ModelForwardEvidence(dtype=dtype)

    def run_projection(self, layer: int, module: str, act_u8, weight_blob,
                       ascale, azp, bias, n: int):
        if module not in PROJECTIONS_PER_LAYER:
            raise ValueError(f"{module!r} is not one of the 48 projections")
        full = f"transformer.h.{layer}.{module}"
        res = pdp.run_projection_helion_codegen(
            full, self.dtype, act_u8, weight_blob, ascale, azp, bias, n,
            runner=self.runner)
        ev = dict(res.evidence)
        ev.update({"layer": layer, "module": module, "dtype": self.dtype})
        self.ev.compiler_projections.append(ev)
        return res

    def record_host_boundary(self, kind: str, layer: int | None = None,
                             detail: str = "") -> None:
        """Record a NON-compiler op (LayerNorm / attention softmax / GELU /
        embedding / residual) truthfully -- these never claim compiler execution."""
        self.ev.boundaries.append(
            {"kind": kind, "layer": layer, "execution": "host", "detail": detail})

    def record_lm_head(self, *, M: int) -> None:
        """lm_head is the host tail reference: N=50257 is not a multiple of 64, so
        it is NOT a compiler projection and NOT one of the 48."""
        k, n = LM_HEAD_SHAPE
        self.ev.lm_head = {
            "module": "lm_head", "K": k, "N": n, "M": M,
            "status": "host_tail_reference", "execution": "host",
            "compiler": False, "reason": f"N={n} not a multiple of 64 (tail 17)"}
