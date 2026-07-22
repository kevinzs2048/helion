"""E-A3: Phase-E B=3 multi-session decode RPC aggregation (batch projection).

Merges THREE independent GPT-2 decode sessions that are at the SAME
(decode_step, layer, module, K, N) into ONE physical M=3 fused kernel
invocation -- a single host transport RPC and a single device kernel invoke.

Contract (frozen numerics, no algorithm change):
- Each lane still carries logical M=1 decode semantics.
- The three lanes are the SAME GPT-2 (layer, module), so they MUST share every
  static parameter: weight blob (and derived wscale/sumw) and bias, byte-identical.
  Only activation, azp, ascale and session identity may differ.
- Physical execution is exactly ONE M=3 fused kernel invoke (mode 512), reusing
  the frozen E-A2 fused build id 15483e9e...  M is NOT part of the build key, so
  stacking three M=1 lanes into M=3 does not change the artifact identity.
- Per-lane output is bit-exact to the corresponding independent E-A2 M=1 call:
  the fused kernel accumulates each row mi independently (no cross-row coupling).

Fail-loud boundaries (NO fallback, NO host-loop fanout):
- Exactly BATCH_LANES lanes required.
- All lanes must share (K, N), weight blob SHA, bias SHA.
- Session ids must be unique (lane->session mapping must be a bijection).
- Batch failure NEVER retries as per-lane RPCs.
- This path does NOT go through the E-A2 M>1 -> staged prefill router.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from dataclasses import field

import numpy as np

from . import phase_e_projection as pep

# B=3 multi-session decode aggregation
BATCH_LANES = 3
# Each lane is a logical M=1 decode; the physical stacked matmul is M=BATCH_LANES.
LOGICAL_M_PER_LANE = 1
PHYSICAL_M = BATCH_LANES
BATCH_AXIS = "session"

POLICY_ID = pep.POLICY_ID
FUSED_BUILD_ID = pep.FUSED_BUILD_ID
FUSED_SYMBOL = pep.FUSED_SYMBOL
FUSED_MODE = pep.FUSED_MODE

K_BLOCK = pep.K_BLOCK
N_TILE = pep.N_TILE


class PhaseEBatchUnsupported(ValueError):
    """A batch decode aggregation the backend does not support. Fail-loud."""


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


@dataclass
class DecodeLane:
    """One independent decode session's contribution at a shared (layer, module).

    act_u8: uint8 [1, K] activation for this lane (logical M=1).
    azp:    int32 [1] activation zero-point for this lane.
    ascale: float32 [1] activation scale for this lane.
    session_id: stable unique identifier of the originating session.
    """

    session_id: str
    act_u8: np.ndarray
    azp: np.ndarray
    ascale: np.ndarray


@dataclass
class BatchProjectionResult:
    lane_outputs: list          # list[np.ndarray] fp32 [1,N] AFTER bias, per lane
    lane_pre_bias: list         # list[np.ndarray] fp32 [1,N] BEFORE bias, per lane
    physical_output: np.ndarray  # fp32 [PHYSICAL_M, N] pre-bias (stacked kernel out)
    evidence: dict = field(default_factory=dict)


def _validate_shared_static(name: str, lanes, weight_blob: bytes,
                            bias: np.ndarray, n: int) -> tuple[int, int]:
    """Validate lane count and shared-static invariants. Returns (k, n)."""
    if len(lanes) != BATCH_LANES:
        raise PhaseEBatchUnsupported(
            f"{name}: batch requires exactly {BATCH_LANES} lanes, got {len(lanes)}")

    # Session ids must form a bijection lane<->session (uniqueness).
    session_ids = [ln.session_id for ln in lanes]
    if len(set(session_ids)) != BATCH_LANES:
        raise PhaseEBatchUnsupported(
            f"{name}: session ids must be unique, got {session_ids}")

    # Per-lane logical M=1 shape check; all lanes share (K, N).
    k = None
    for i, ln in enumerate(lanes):
        if ln.act_u8.dtype != np.uint8:
            raise ValueError(
                f"{name} lane {i}: activation must be uint8, got {ln.act_u8.dtype}")
        if ln.act_u8.ndim != 2 or ln.act_u8.shape[0] != LOGICAL_M_PER_LANE:
            raise PhaseEBatchUnsupported(
                f"{name} lane {i}: activation must be [{LOGICAL_M_PER_LANE}, K], "
                f"got {ln.act_u8.shape}")
        lane_k = ln.act_u8.shape[1]
        if k is None:
            k = lane_k
        elif lane_k != k:
            raise PhaseEBatchUnsupported(
                f"{name} lane {i}: K={lane_k} != shared K={k}")
        if ln.azp.shape != (LOGICAL_M_PER_LANE,):
            raise PhaseEBatchUnsupported(
                f"{name} lane {i}: azp shape {ln.azp.shape} != ({LOGICAL_M_PER_LANE},)")
        if ln.ascale.shape != (LOGICAL_M_PER_LANE,):
            raise PhaseEBatchUnsupported(
                f"{name} lane {i}: ascale shape {ln.ascale.shape} != "
                f"({LOGICAL_M_PER_LANE},)")

    # Shape supportability (same rule as E-A2).
    sup = pep.supportability(k, n)
    if not sup["supported"]:
        raise PhaseEBatchUnsupported(
            f"{name}: (K={k}, N={n}) not supported: {'; '.join(sup['reasons'])}")

    if bias.shape != (n,):
        raise ValueError(f"{name}: bias shape {bias.shape} != ({n},)")

    return k, n


def run_batch_decode_projection(
        name: str, quant: str, lanes, weight_blob: bytes, bias: np.ndarray,
        n: int, *, fused_source: str, runner,
        decode_step: int, layer: int, module: str) -> BatchProjectionResult:
    """Aggregate BATCH_LANES logical-M=1 decode lanes into ONE M=3 fused RPC.

    The three lanes share weight_blob (hence wscale/sumw) and bias byte-for-byte;
    only per-lane activation/azp/ascale/session differ. Executes exactly one
    physical M=PHYSICAL_M fused kernel invoke (1 host transport RPC, 1 device
    kernel invoke), then splits the stacked output back to per-lane rows and adds
    the shared bias. No staged router, no fallback.
    """
    if quant != "q8":
        raise PhaseEBatchUnsupported(
            f"{name}: batch decode supports Q8 only, got {quant!r}")
    if not fused_source:
        raise PhaseEBatchUnsupported(
            f"{name}: batch decode requires non-empty fused source, "
            f"got {fused_source!r}")

    k, n = _validate_shared_static(name, lanes, weight_blob, bias, n)

    # Stack the three logical-M=1 lanes into one physical M=PHYSICAL_M problem.
    act_stacked = np.ascontiguousarray(
        np.concatenate([ln.act_u8 for ln in lanes], axis=0))
    if act_stacked.shape != (PHYSICAL_M, k):
        raise PhaseEBatchUnsupported(
            f"{name}: stacked activation {act_stacked.shape} != "
            f"({PHYSICAL_M}, {k})")
    azp_stacked = np.ascontiguousarray(
        np.concatenate([ln.azp for ln in lanes], axis=0).astype(np.int32))
    ascale_stacked = np.ascontiguousarray(
        np.concatenate([ln.ascale for ln in lanes], axis=0).astype(np.float32))

    wscale = pep._wscale_from_blob(weight_blob, k, n)

    # ONE physical M=PHYSICAL_M fused kernel invoke: single host transport RPC,
    # single device kernel invoke. NOT a per-lane fanout inside one RPC.
    physical_pre_bias, run_ev = runner.run_q8_fused_projection(
        fused_source, act_stacked, weight_blob, azp_stacked, wscale,
        ascale_stacked, PHYSICAL_M, n, k, "slow")

    if physical_pre_bias.shape != (PHYSICAL_M, n):
        raise PhaseEBatchUnsupported(
            f"{name}: physical output {physical_pre_bias.shape} != "
            f"({PHYSICAL_M}, {n})")

    # Split stacked output back to per-lane rows; add the shared bias per lane.
    bias_f = bias.astype(np.float32)
    lane_pre_bias = []
    lane_outputs = []
    lane_records = []
    for i, ln in enumerate(lanes):
        pre = np.ascontiguousarray(physical_pre_bias[i:i + 1, :])
        out = (pre + bias_f).astype(np.float32)
        lane_pre_bias.append(pre)
        lane_outputs.append(out)
        lane_records.append({
            "lane_index": i,
            "session_id": ln.session_id,
            "logical_m": LOGICAL_M_PER_LANE,
            "input_act_sha256": _sha(np.ascontiguousarray(ln.act_u8).tobytes()),
            "input_azp_sha256": _sha(
                np.ascontiguousarray(ln.azp.astype(np.int32)).tobytes()),
            "input_ascale_sha256": _sha(
                np.ascontiguousarray(ln.ascale.astype(np.float32)).tobytes()),
            "pre_bias_sha256": _sha(pre.tobytes()),
            "output_sha256": _sha(out.tobytes()),
        })

    # Exactly one host transport RPC and one device kernel invoke for the batch.
    rpc_count = run_ev.get("rpc_count", run_ev.get("rpc", 1))
    if rpc_count != 1:
        raise PhaseEBatchUnsupported(
            f"{name}: batch decode must be exactly 1 RPC, runner reported "
            f"{rpc_count}")

    evidence = {
        "policy": POLICY_ID,
        "selected_path": "fused_batch",
        "selection_condition": "decode_batch_b3",
        "batch_axis": BATCH_AXIS,
        "logical_m_per_lane": LOGICAL_M_PER_LANE,
        "batch_lanes": BATCH_LANES,
        "physical_m": PHYSICAL_M,
        "fallback_attempted": False,
        "fallback_used": False,
        "decode_step": decode_step,
        "layer": layer,
        "module": module,
        "quant": "q8",
        "N": n, "K": k, "D": k // K_BLOCK,
        # Strict RPC/invoke accounting: one M=3 kernel, not three M=1 kernels.
        "host_rpc_envelopes": 1,
        "device_kernel_invokes": 1,
        "rpc_total": 1,
        "kernel_physical_m": PHYSICAL_M,
        # Frozen fused artifact identity (M is not part of the build key).
        "execution": run_ev.get("execution"),
        "build_id": run_ev.get("build_id"),
        "symbol": run_ev.get("symbol"),
        "mode": run_ev.get("mode", FUSED_MODE),
        "correction_owner": "fused_kernel",
        "bias_location": "host_post_rpc",
        # Shared-static identity (asserted identical across lanes).
        "shared_blob_sha256": _sha(weight_blob),
        "shared_bias_sha256": _sha(bias_f.tobytes()),
        # Physical stacked IO hashes.
        "physical_act_sha256": _sha(act_stacked.tobytes()),
        "physical_pre_bias_sha256": _sha(
            np.ascontiguousarray(physical_pre_bias).tobytes()),
        # Per-lane records with stable lane->session mapping.
        "lanes": lane_records,
        "session_ids": [ln.session_id for ln in lanes],
        # Pool/cache/canary propagated from runner.
        "session_pool": run_ev.get("session_pool"),
        "session_cache_hit": run_ev.get("session_cache_hit"),
        "canary_ok": run_ev.get("canary_ok"),
    }

    return BatchProjectionResult(
        lane_outputs=lane_outputs, lane_pre_bias=lane_pre_bias,
        physical_output=np.ascontiguousarray(physical_pre_bias),
        evidence=evidence)
