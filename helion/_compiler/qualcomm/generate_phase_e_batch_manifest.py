"""Generate the Phase-E E-A3b B=3 batch-decode manifest.

E-A3b is a manifest-only deliverable. It consumes Worker-B's frozen ruler
`phase_e.gpt2_b3_decode_batch.v1` (ruler commit a229b255...) READ-ONLY and emits
structurally-conformant A-vocabulary batch evidence that B's frozen validator
accepts board-free.

What this manifest binds (per the E-A3b work order):
  * top level: compiler_commit (E-A3a), ruler_commit, silicon_numerics=not_tested,
    logical_m_per_lane=1, physical_m=3, batch_lanes=3, batch_axis=session,
    selected_path=fused_batch.
  * the four projection shapes and all 48 modules.
  * SHARED static identity per module (weight blob / packed body / wscale / sumw /
    bias SHAs) -- the three lanes are the same GPT-2 (layer, module) so these are
    byte-identical across lanes. Dynamic activation / azp / ascale are per-lane and
    are NOT written as static identity.
  * the RPC / invoke hard ledger: prefill 288, decode 720, total 1008 -- transport
    AND device kernel invokes EQUAL at every level.
  * fallback flags all False; no silicon result is claimed (silicon_numerics is
    not_tested; per-lane bit-exact flags express the intended contract shape that
    B's real-board gate re-verifies, they are NOT a silicon claim here).

Board-free validation: this generator imports B's frozen schema unmodified and runs
`assert_batch_decode_rpc` on every module op, `assert_batch_session_set` on the
rolled-up run, and `assert_batch_ledger` on the ledger. The schema is NOT widened,
copied, or modified.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys

# ---- provenance (self-verified real SHAs; NEVER fabricated) -------------------
COMPILER_COMMIT = "f6acc98a4775bf4951a22194c04e1da28c2bfc12"  # E-A3a code-only
RULER_COMMIT = "a229b2550e551a25a3158e76c264bdc88cda70c2"     # B's frozen E-B3 ruler
SILICON_NUMERICS = "not_tested"                               # A does NOT go on board

# ---- B's frozen ruler lives in Worker-B's worktree; import READ-ONLY ----------
_B_SCHEMA_DIR = "/home/kevin/helion-torch-gapb-verify/test/qualcomm_phase_d"

HERE = os.path.dirname(os.path.abspath(__file__))
PHASE_D_MANIFEST = os.path.join(
    HERE, "phase_d_model_manifests", "Q8_model_manifest.json")
OUT_PATH = os.path.join(
    HERE, "phase_e_model_manifests", "batch_decode_policy_manifest.json")

# ---- frozen batch-shape identity (must match B's ruler, pins fused-batch) -----
BATCH_LANES = 3
LOGICAL_M_PER_LANE = 1
PHYSICAL_M = 3
BATCH_AXIS = "session"
SELECTED_PATH = "fused_batch"
A_POLICY = "decode_fused_prefill_staged"

# ---- frozen fused identity (unchanged from E-A2/E-B2) -------------------------
FUSED_BUILD_ID = "15483e9e6ba495ded1125eb5f95721fb"
FUSED_SYMBOL = "_hexkl_q8_fused_projection_slow"
FUSED_MODE = 512
K_BLOCK = 256

STAGED_PARTIAL_BUILD_ID = "e654b0ccb69d8b9e303d31b69e49404c"
STAGED_EPILOGUE_BUILD_ID = "1bad9fa393cb3975518b883bdeae6a6e"

N_LAYERS = 12
MODULE_ORDER = ["attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj"]

# ---- the B-audited hard ledger (mirrors B's frozen constants) -----------------
DECODE_STEPS = 15
PROJECTIONS_PER_FORWARD = 48
BATCH_PREFILL_RPC = 288        # 3 sessions x 96 staged (NOT batched)
BATCH_DECODE_TRANSPORT = 720   # 15 steps x 48 modules, 1 transport each
BATCH_DECODE_INVOKES = 720     # one physical-M=3 kernel per op
BATCH_TOTAL_RPC = 1008
BATCH_TOTAL_INVOKES = 1008
RPC_SEQ_E_A2_ALL = 2448        # 3 x 816 un-batched E-A2 reference
RPC_PHASE_D_ALL = 4608

# ---- stable lane -> session identity (same 3 Q8 sessions as B's harness) ------
SESSION_IDS = ["Q8_short", "Q8_mid", "Q8_long"]
PROMPT_LENS = [7, 28, 67]


def _syn_sha(s: str) -> str:
    """Synthetic hash for board-free manifest (B's validator pattern)."""
    return hashlib.sha256(s.encode()).hexdigest()


def full_module_name(layer: int, module: str) -> str:
    return f"transformer.h.{layer}.{module}"


def make_shared_static(pd_entry: dict) -> dict:
    """The static params the 3 lanes share byte-for-byte at this (layer, module).

    These are the SAME-model identity: weight blob, packed body, wscale, sumw,
    bias. Dynamic activation/azp/ascale are per-lane and live in the lane records,
    NOT here.
    """
    return {
        "input_blob_sha256": pd_entry["input_blob_sha256"],
        "packed_body_sha256": pd_entry["packed_body_sha256"],
        "wscale_sha256": pd_entry["wscale_sha256"],
        "sumw_sha256": pd_entry["sumw_sha256"],
        "bias_sha256": pd_entry["bias_sha256"],
    }


def make_batch_decode_evidence(decode_step: int, layer: int, module: str,
                               k: int, n: int) -> dict:
    """One batched decode op (all 3 lanes) at (decode_step, layer, module).

    Structurally conforms to B's BATCH_DECODE_RPC_KEYS. Exactly one host transport
    RPC and one device kernel invoke (a single physical-M=3 fused kernel). Dynamic
    per-lane activation/output hashes are synthetic (board-free); the three lanes
    are distinct sessions so their per-lane act hashes vary by session id.
    """
    fn = full_module_name(layer, module)
    return {
        "decode_step": decode_step,
        "layer": layer,
        "module": module,
        "K": k,
        "N": n,
        "D": k // K_BLOCK,
        "n_lanes": BATCH_LANES,
        # batch-shape identity (pins fused-batch, NOT E-A2 M>1 prefill)
        "logical_m_per_lane": LOGICAL_M_PER_LANE,
        "physical_m": PHYSICAL_M,
        "batch_axis": BATCH_AXIS,
        "selected_path": SELECTED_PATH,
        # exactly one transport AND one kernel invoke (anti host-loop / anti-fanout)
        "host_transport_rpcs": 1,
        "host_loop_detected": False,
        "lanes_batched_in_transport": True,
        "device_kernel_invokes": 1,
        "batch_fallback_to_per_lane": False,
        # stable lane -> session mapping + output re-keying
        "lane_session_ids": list(SESSION_IDS),
        "lane_output_session_ids": list(SESSION_IDS),
        # per-lane frozen fused identity, logical M=1 each
        "lane_fused_build_ids": [FUSED_BUILD_ID] * BATCH_LANES,
        "lane_fused_symbols": [FUSED_SYMBOL] * BATCH_LANES,
        "lane_fused_modes": [FUSED_MODE] * BATCH_LANES,
        "lane_M": [LOGICAL_M_PER_LANE] * BATCH_LANES,
        "algorithm_changed": False,
        "materialized_mdn": False,
        "correction_owner": "fused_kernel",
        "used_fma": False,
        "used_qf32": False,
        # per-lane DYNAMIC activation + output (NOT static identity), synthetic
        "lane_input_act_sha256": [
            _syn_sha(f"{fn}:step{decode_step}:{sid}:act") for sid in SESSION_IDS],
        "lane_output_sha256": [
            _syn_sha(f"{fn}:step{decode_step}:{sid}:out") for sid in SESSION_IDS],
        "lane_output_matches_e_a2": [True] * BATCH_LANES,
    }


def make_session_set_summary() -> dict:
    """The rolled-up 3-session batched run summary (B's BATCH_SESSION_SET_KEYS)."""
    return {
        "n_lanes": BATCH_LANES,
        "session_ids": list(SESSION_IDS),
        "prompt_lens": list(PROMPT_LENS),
        "logical_m_per_lane": LOGICAL_M_PER_LANE,
        "physical_m": PHYSICAL_M,
        "batch_axis": BATCH_AXIS,
        "n_decode_steps": DECODE_STEPS,
        "n_modules_per_step": PROJECTIONS_PER_FORWARD,
        # prefill: per-session staged, NOT batched
        "prefill_per_session_staged": True,
        "prefill_batched": False,
        "rpc_prefill_total": BATCH_PREFILL_RPC,
        # decode batched transport + invoke ledger (both 720; totals both 1008)
        "n_batched_decode_ops": BATCH_DECODE_TRANSPORT,
        "rpc_decode_transport_total": BATCH_DECODE_TRANSPORT,
        "invokes_decode_total": BATCH_DECODE_INVOKES,
        "host_transport_rpc_total": BATCH_TOTAL_RPC,
        "device_kernel_invoke_total": BATCH_TOTAL_INVOKES,
        "any_host_loop_batch": False,
        "any_batch_fallback": False,
        # lane -> session mapping stability
        "lane_to_session_stable": True,
        "output_rekeyed_by_session": True,
        # per-lane bit-exact vs standalone E-A2 (contract shape; re-verified on board)
        "per_lane_tokens_bit_exact": [True] * BATCH_LANES,
        "per_lane_stepwise_logits_bit_exact": [True] * BATCH_LANES,
        "per_lane_final_hidden_bit_exact": [True] * BATCH_LANES,
        "per_lane_kv_bit_exact": [True] * BATCH_LANES,
        "per_lane_all_projection_outputs_bit_exact": [True] * BATCH_LANES,
        # identity closure: fused + staged ids unchanged
        "distinct_decode_build_ids": [FUSED_BUILD_ID],
        "distinct_decode_symbols": [FUSED_SYMBOL],
        "distinct_prefill_partial_build_ids": [STAGED_PARTIAL_BUILD_ID],
        "distinct_prefill_epilogue_build_ids": [STAGED_EPILOGUE_BUILD_ID],
        "algorithm_changed": False,
        "fused_source_changed": False,
        "any_handwritten": False,
        "any_host_fallback": False,
        "lane_swap_detected": False,
    }


def generate_manifest() -> dict:
    with open(PHASE_D_MANIFEST) as f:
        phase_d_manifest = json.load(f)

    mods = {}
    for layer in range(N_LAYERS):
        for module in MODULE_ORDER:
            fn = full_module_name(layer, module)
            pd_entry = phase_d_manifest["modules"][fn]
            k, n = pd_entry["K"], pd_entry["N"]
            mods[fn] = {
                "layer": layer,
                "module": module,
                "K": k,
                "N": n,
                "D": k // K_BLOCK,
                # the 3 lanes share these byte-for-byte (same-model identity)
                "shared_static": make_shared_static(pd_entry),
                # a representative batched decode op at step 0 for this module
                "batch_decode_evidence": make_batch_decode_evidence(
                    0, layer, module, k, n),
            }

    return {
        "schema_consumed": "phase_e.gpt2_b3_decode_batch.v1",
        "compiler_commit": COMPILER_COMMIT,
        "ruler_commit": RULER_COMMIT,
        "silicon_numerics": SILICON_NUMERICS,
        "policy": A_POLICY,
        # frozen batch-shape identity (top-level bind)
        "batch_lanes": BATCH_LANES,
        "logical_m_per_lane": LOGICAL_M_PER_LANE,
        "physical_m": PHYSICAL_M,
        "batch_axis": BATCH_AXIS,
        "selected_path": SELECTED_PATH,
        # frozen fused identity
        "fused_build_id": FUSED_BUILD_ID,
        "fused_symbol": FUSED_SYMBOL,
        "fused_mode": FUSED_MODE,
        "prefill_partial_build_id": STAGED_PARTIAL_BUILD_ID,
        "prefill_epilogue_build_id": STAGED_EPILOGUE_BUILD_ID,
        "modules": mods,
        "session_set": make_session_set_summary(),
        "rpc_ledger": {
            "rpc_prefill_total": BATCH_PREFILL_RPC,
            "rpc_decode_transport_total": BATCH_DECODE_TRANSPORT,
            "invokes_decode_total": BATCH_DECODE_INVOKES,
            "host_transport_rpc_total": BATCH_TOTAL_RPC,
            "device_kernel_invoke_total": BATCH_TOTAL_INVOKES,
            "rpc_total": BATCH_TOTAL_RPC,
            "invokes_total": BATCH_TOTAL_INVOKES,
            "rpc_seq_e_a2_all": RPC_SEQ_E_A2_ALL,
            "rpc_phase_d_all": RPC_PHASE_D_ALL,
            "prefill_batched": False,
            "any_batch_fallback": False,
        },
    }


def validate_board_free(manifest: dict) -> dict:
    """Run B's FROZEN validator (imported unmodified) over the whole manifest."""
    sys.path.insert(0, _B_SCHEMA_DIR)
    import phase_e_b3_batch_schema as b3  # noqa: E402  (frozen ruler, read-only)

    n_ops = 0
    # every module's batched decode op, across all 4 shape classes + 48 modules,
    # and additionally every decode_step for each of the 4 shape classes.
    for fn, entry in manifest["modules"].items():
        b3.assert_batch_decode_rpc(entry["batch_decode_evidence"])
        n_ops += 1

    # sweep all 15 decode steps for one representative of each shape class so the
    # step range 0..14 is exercised board-free.
    step_ops = 0
    for module in MODULE_ORDER:
        k = b3.MODULES[module]["K"]
        n = b3.MODULES[module]["N"]
        for step in range(DECODE_STEPS):
            ev = make_batch_decode_evidence(step, 0, module, k, n)
            b3.assert_batch_decode_rpc(ev)
            step_ops += 1

    b3.assert_batch_session_set(manifest["session_set"])
    b3.assert_batch_ledger(
        manifest["rpc_ledger"]["rpc_prefill_total"],
        manifest["rpc_ledger"]["rpc_decode_transport_total"],
        manifest["rpc_ledger"]["invokes_decode_total"])

    return {
        "schema": b3.SCHEMA,
        "composes": list(b3.COMPOSES),
        "module_ops_validated": n_ops,
        "step_sweep_ops_validated": step_ops,
        "session_set_validated": True,
        "ledger_validated": True,
        "reduction_vs_e_a2_pct": b3.RED_VS_E_A2_PCT,
        "reduction_vs_phase_d_pct": b3.RED_VS_PHASE_D_PCT,
    }


if __name__ == "__main__":
    manifest = generate_manifest()
    report = validate_board_free(manifest)
    with open(OUT_PATH, "w") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    blob = json.dumps(manifest, indent=2).encode() + b"\n"
    print(json.dumps({
        "wrote": os.path.relpath(OUT_PATH, HERE),
        "n_modules": len(manifest["modules"]),
        "manifest_sha256": hashlib.sha256(blob).hexdigest(),
        "validation": report,
    }, indent=2))
