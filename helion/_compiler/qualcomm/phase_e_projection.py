"""E-A2: Phase-E decode-fused projection backend (M-aware routing).

Routes GPT-2 projections through a decode-optimized policy:
- M == 1 (decode): fused Q8 1-RPC kernel (mode 512)
- M > 1 (prefill): Phase-D staged 2-RPC chain (intentional policy, NOT fallback)

This is an EXPLICIT backend selector with fail-loud boundaries:
- Only Q8 supported (Q4 rejected)
- Only M == 1 or M > 1 (M <= 0 rejected)
- Only supported shapes (K % 256 == 0, N % 64 == 0)
- Only GPT-2 projection modules (attn.c_attn, attn.c_proj, mlp.c_fc, mlp.c_proj)

No fallback, no transparent retry. Unsupported cases fail loud.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from dataclasses import field

import numpy as np

from . import pack_format as pf
from . import phase_d_projection as pdp

K_BLOCK = 256
N_TILE = 64

# Phase-E decode-fused policy identifier
POLICY_ID = "decode_fused_prefill_staged"

# Fused kernel identity (frozen in E-A0.1 commit 1cad42a1)
FUSED_BUILD_ID = "15483e9e6ba495ded1125eb5f95721fb"
FUSED_SYMBOL = "_hexkl_q8_fused_projection_slow"
FUSED_MODE = 512

# Phase-D staged identity (frozen in D-A1/D-A2)
STAGED_PARTIAL_BUILD_ID = "e654b0ccb69d8b9e303d31b69e49404c"
STAGED_PARTIAL_SYMBOL = "_hexkl_q8_corrected_partial_slow"
STAGED_EPILOGUE_BUILD_ID = "1bad9fa393cb3975518b883bdeae6a6e"
STAGED_EPILOGUE_SYMBOL = "_hexkl_q8_epilogue_helion_q8_scalar_epilogue"


class PhaseEUnsupported(ValueError):
    """A projection the Phase-E backend does not support. Fail-loud."""


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _wscale_from_blob(blob: bytes, k: int, n: int) -> np.ndarray:
    """Extract per-(K-block, column) weight scale [D,N] from blob scale section."""
    layout_id = pf.LAYOUT_HELION_Q8X4X2_KBLOCK_V1
    geo = pf.blob_geometry(layout_id, k, n)
    raw = blob[geo.scale_off:geo.scale_off + geo.scale_bytes]
    return np.frombuffer(raw, dtype=np.float32).reshape(k // K_BLOCK, n).copy()


@dataclass
class ProjectionResult:
    output: np.ndarray            # fp32 [M,N], AFTER host bias
    pre_bias: np.ndarray          # fp32 [M,N], BEFORE bias
    partial: np.ndarray | None    # int32 [M,D,N] for staged, None for fused
    evidence: dict = field(default_factory=dict)


def supportability(k: int, n: int) -> dict:
    """Whether Phase-E backend supports a (K, N) projection."""
    k_ok = k % K_BLOCK == 0
    n_ok = n % N_TILE == 0
    reasons = []
    if not k_ok:
        reasons.append(f"K={k} not a multiple of {K_BLOCK}")
    if not n_ok:
        reasons.append(f"N={n} not a multiple of {N_TILE} (tail {n % N_TILE})")
    return {"supported": k_ok and n_ok, "K": k, "N": n, "D": k // K_BLOCK,
            "reasons": reasons}


def _run_fused_projection(
        name: str, act_u8: np.ndarray, weight_blob: bytes,
        ascale: np.ndarray, azp: np.ndarray, bias: np.ndarray, n: int,
        fused_source: str, runner) -> ProjectionResult:
    """M == 1 decode path: fused Q8 1-RPC kernel (mode 512).

    Args:
        fused_source: Non-empty C++ source for fused projection (from emitter).
                     Must not be None or empty. Runner will build/cache on first call.
    """
    m, k = act_u8.shape
    if m != 1:
        raise PhaseEUnsupported(
            f"{name}: fused path requires M == 1, got M={m}")

    if not fused_source:
        raise PhaseEUnsupported(
            f"{name}: fused path requires non-empty compute_source, got {fused_source!r}")

    # Run fused kernel via host reference or device runner with explicit source
    wscale = _wscale_from_blob(weight_blob, k, n)
    pre_bias, ev = runner.run_q8_fused_projection(
        fused_source,  # Explicit non-None source from backend
        act_u8, weight_blob, azp, wscale, ascale, m, n, k, "slow")

    # Host bias add
    if bias.shape != (n,):
        raise ValueError(f"{name}: bias shape {bias.shape} != ({n},)")
    output = (pre_bias + bias.astype(np.float32)).astype(np.float32)

    # Wrap runner evidence with policy metadata
    evidence = {
        "policy": POLICY_ID,
        "selection_condition": "m_eq_1",
        "selected_path": "fused",
        "fallback_attempted": False,
        "fallback_used": False,
        "module": name,
        "quant": "q8",
        "M": m, "N": n, "K": k, "D": k // K_BLOCK,
        # Propagate actual execution evidence from runner
        "execution": ev.get("execution"),
        "rpc_total": ev.get("rpc_count", 1),
        "build_id": ev.get("build_id"),
        "symbol": ev.get("symbol"),
        "correction_owner": "fused_kernel",
        "bias_location": "host_post_rpc",
        # Propagate hashes from runner
        "input_act_sha256": ev.get("input_act_sha256"),
        "input_blob_sha256": ev.get("input_blob_sha256"),
        "input_in2_packed_sha256": ev.get("input_in2_packed_sha256"),
        "output_sha256": _sha(output.tobytes()),
        "pre_bias_sha256": _sha(np.ascontiguousarray(pre_bias).tobytes()),
        # Propagate pool/cache/canary from runner
        "session_pool": ev.get("session_pool"),
        "session_pool_id": ev.get("session_pool_id"),
        "live_sessions": ev.get("live_sessions"),
        "resident_hit": ev.get("session_cache_hit"),
        "canary_ok": ev.get("canary_ok"),
    }

    return ProjectionResult(output=output, pre_bias=pre_bias, partial=None,
                            evidence=evidence)


def _run_staged_projection_policy(
        name: str, act_u8: np.ndarray, weight_blob: bytes,
        ascale: np.ndarray, azp: np.ndarray, bias: np.ndarray, n: int,
        runner) -> ProjectionResult:
    """M > 1 prefill path: Phase-D staged 2-RPC chain (intentional policy)."""
    m, k = act_u8.shape
    if m <= 1:
        raise PhaseEUnsupported(
            f"{name}: staged-policy path requires M > 1, got M={m}")

    # Call Phase-D staged chain (preserves all evidence layers)
    pd_result = pdp.run_projection_helion_codegen(
        name, "q8", act_u8, weight_blob, ascale, azp, bias, n, runner=runner)

    # Wrap Phase-D evidence with policy metadata
    pd_ev = pd_result.evidence
    evidence = {
        "policy": POLICY_ID,
        "selection_condition": "m_gt_1",
        "selected_path": "staged_policy",
        "fallback_attempted": False,
        "fallback_used": False,
        # Preserve Phase-D two-layer evidence
        "phase_d_evidence": pd_ev,
        # Lift key fields for summary (but preserve full Phase-D provenance)
        "module": pd_ev["module"],
        "quant": pd_ev["quant"],
        "M": pd_ev["M"], "N": pd_ev["N"], "K": pd_ev["K"], "D": pd_ev["D"],
        "execution": pd_ev["execution"],
        "rpc_total": pd_ev["rpc_total"],
        "partial_build_id": pd_ev["partial_build_id"],
        "partial_symbol": pd_ev["partial_symbol"],
        "epilogue_build_id": pd_ev["epilogue_build_id"],
        "epilogue_symbol": pd_ev["epilogue_symbol"],
        "correction_owner": pd_ev["correction_owner"],
        "bias_location": "host_post_epilogue",
        "output_sha256": pd_ev["output_sha256"],
        "pre_bias_sha256": pd_ev["pre_bias_sha256"],
        "session_pool": pd_ev["session_pool"],
        "resident_hit": pd_ev["resident_hit"],
        "canary_ok": pd_ev["canary_ok"],
    }

    return ProjectionResult(output=pd_result.output, pre_bias=pd_result.pre_bias,
                            partial=pd_result.partial, evidence=evidence)


def run_projection_helion_codegen_phase_e(
        name: str, quant: str, act_u8: np.ndarray, weight_blob: bytes,
        ascale: np.ndarray, azp: np.ndarray, bias: np.ndarray, n: int, *,
        fused_source: str, runner) -> ProjectionResult:
    """Phase-E decode-fused policy: M=1 → fused (1 RPC), M>1 → staged (2 RPC).

    Fixed routing, no fallback:
    - M == 1: fused Q8 mode 512 (1 RPC) with explicit compute source
    - M > 1: Phase-D staged chain (2 RPC, intentional policy)
    - M <= 0: rejected
    - Q4: rejected (Phase-E Q8 only)
    - Unsupported shape: rejected

    Args:
        fused_source: C++ source for fused projection kernel. Required for M=1 path.

    Evidence propagated from actual runner execution, not hardcoded.
    """
    # Input validation
    if quant != "q8":
        raise PhaseEUnsupported(
            f"Phase-E backend supports Q8 only, got {quant!r}")
    if act_u8.dtype != np.uint8:
        raise ValueError(f"activation must be uint8, got {act_u8.dtype}")

    m, k = act_u8.shape
    if m <= 0:
        raise PhaseEUnsupported(f"{name}: M must be > 0, got M={m}")

    # Shape supportability
    sup = supportability(k, n)
    if not sup["supported"]:
        raise PhaseEUnsupported(
            f"{name}: (K={k}, N={n}) not supported: {'; '.join(sup['reasons'])}")

    # M-aware routing (fixed policy, no fallback)
    if m == 1:
        return _run_fused_projection(name, act_u8, weight_blob, ascale, azp,
                                      bias, n, fused_source, runner)
    else:
        return _run_staged_projection_policy(name, act_u8, weight_blob, ascale,
                                              azp, bias, n, runner)
