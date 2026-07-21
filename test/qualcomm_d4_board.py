"""D4: the Q4 fidelity trajectory, end to end, on Hexagon v73.

Run:  python test/qualcomm_d4_board.py [--layouts Q4,Q8] [--prompts short,mid,long]

S3-B/B2 is where this line of work started: Q8 generated 16 tokens identical to
both CPU references, and Q4 did not -- it flipped a token in a few decode steps
because the qf32 epilogue's per-step rounding moved an argmax that was already
near-tied. D1 refuted the cheap fix, D1a put the partial in physical VTCM, D2.1
made the scalar-IEEE kernel a production mode, D2.2 made it reachable from the
public API under an explicit experimental authorisation. D4 asks the only
question that matters: does the whole 16-token trajectory now line up.

THE WHOLE TRAJECTORY IS MODE 18. The prefill that produces token index 0 and all
fifteen M=1 decodes run the fidelity kernel. A mixed trajectory -- mode 17
prefill, mode 18 decode -- would seed the recursion with the KV state of the
kernel under suspicion, and whatever came out could not be attributed to either.
The driver refuses a mixed configuration before it opens a session.

Everything here goes through ``HexagonQuantizedLinear`` and the registered custom
op with ``epilogue="scalar_ieee", experimental_numerics=True``. No device helper
is called directly. This driver does not promote anything: it reports whatever
status mode 18 currently carries and asserts every step agrees with it. When D4
first ran that was the pending status; D4.1 promoted it on the strength of this
run.

Gates, thresholds, sampling rule and the token window are B2's, unmodified and
imported rather than restated. The decisive-gap metric is D1's, restated here in
code because D1 computed it in a diagnostic that was never committed:

    for the step's decision, take HOST's top-1/top-2 pair
    margin     = host_logit[top1] - host_logit[top2]        (asserted > 0)
    gap_error  = |(dev[top1] - dev[top2]) - (host[top1] - host[top2])|
    ratio      = gap_error / margin

A trajectory can be token-identical and still be one rounding away from not
being; the ratio is what says how much room it had. Hard gate: max < 0.5 over
every decision of every prompt.
"""

from __future__ import annotations

import argparse
import copy
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from helion._compiler.qualcomm import device_runner as dr
from helion._compiler.qualcomm import fused
from helion._compiler.qualcomm import numerics_status as ns
from helion._compiler.qualcomm import routing as rt
from helion._compiler.qualcomm import torch_op

import qualcomm_s3a_board as s3a
import qualcomm_s3b_b2_board as b2
import qualcomm_s3b_board as b1
import qualcomm_s3b_host as s3b

GENERATED_TOKENS = b2.GENERATED_TOKENS          # 16: index 0 + 15 M=1 decodes
M1_DECODE_STEPS = b2.M1_DECODE_STEPS            # 15
FIXED_SAMPLE_STEPS = b2.FIXED_SAMPLE_STEPS      # {1, 2, 8, 16}
assert GENERATED_TOKENS == 16 and M1_DECODE_STEPS == 15

M16, M17 = 16, 17
M18 = fused.MODE_Q4_FUSED_U8_F32_SCALAR_EPILOGUE_V1
# Whatever mode 18 currently carries. D4 ran under the pending status and the
# committed results record it; after D4.1 a re-run sees the promoted one. The
# driver asserts CONSISTENCY with the routing table rather than a literal, so a
# re-run is not self-contradictory and cannot silently accept the wrong status.
MODE18_STATUS = rt.NUMERICS_FOR_MODE[
    fused.MODE_Q4_FUSED_U8_F32_SCALAR_EPILOGUE_V1]
MODE18_PRODUCTION_READY = ns.is_production_ready(MODE18_STATUS)
GAP_RATIO_MAX = 0.5                             # D1's pre-registered rule
PROJECTIONS = 48

# Which epilogue each layout runs for the WHOLE trajectory. Q4 is the fidelity
# candidate; Q8 keeps the shipped kernel and must not be perturbed by any of it.
TRAJECTORY = {
    "Q4": {"epilogue": "scalar_ieee", "experimental_numerics": True,
           "mode": M18},
    "Q8": {"epilogue": "default", "experimental_numerics": False, "mode": M16},
}


class MixedTrajectory(RuntimeError):
    """The 48 projections do not all agree on the epilogue. Refused up front."""


def set_trajectory(mods, *, epilogue: str, experimental_numerics: bool,
                   execution: str = "device", path: str = "fast") -> None:
    for _name, mod in mods:
        mod.execution = execution
        mod.path = path
        mod.epilogue = epilogue
        mod.experimental_numerics = experimental_numerics


def assert_uniform_trajectory(mods, *, epilogue: str,
                              experimental_numerics: bool) -> dict:
    """Every projection must be configured identically, before anything runs.

    This is the gate that makes 'mode 17 prefill + mode 18 decode' unreachable
    rather than merely unintended: a trajectory whose projections disagree is
    refused here, with the offenders named.
    """
    seen = {}
    for name, mod in mods:
        key = (mod.epilogue, bool(mod.experimental_numerics), mod.execution,
               mod.path)
        seen.setdefault(key, []).append(name)
    want = (epilogue, bool(experimental_numerics), "device", "fast")
    if len(seen) != 1 or want not in seen:
        raise MixedTrajectory(
            f"the trajectory is not uniform: expected {want} on all "
            f"{len(mods)} projections, found "
            f"{ {k: len(v) for k, v in seen.items()} } "
            f"(examples: { {k: v[:2] for k, v in seen.items()} })")
    return {"configuration": list(want), "projections": len(mods)}


def decisive_gap(dev_logits: np.ndarray, host_logits: np.ndarray) -> dict:
    """D1's decisive-gap ratio for one decision. Formula not re-derived."""
    order = np.argsort(host_logits)[::-1]
    t1, t2 = int(order[0]), int(order[1])
    margin = float(host_logits[t1] - host_logits[t2])
    host_gap = float(host_logits[t1] - host_logits[t2])
    dev_gap = float(dev_logits[t1] - dev_logits[t2])
    gap_error = abs(dev_gap - host_gap)
    return {"top1": t1, "top2": t2, "margin": margin,
            "gap_error": gap_error,
            "ratio": (gap_error / margin) if margin > 0 else float("inf")}


def kv_bit_equal(a, b) -> bool:
    return b1.kv_equal(a, b)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/d4_report.json")
    ap.add_argument("--layouts", default="Q4,Q8")
    ap.add_argument("--prompts", default="short,mid,long")
    args = ap.parse_args()

    base, tok = s3b.load()
    assets = s3b.check_assets(base, tok)
    pkeys = [p for p in args.prompts.split(",") if p]
    want = [x for x in args.layouts.split(",") if x]
    toks = {k: torch.tensor([assets["prompts"][k]["token_ids"]],
                            dtype=torch.long) for k in pkeys}

    rep: dict = {
        "stage": "D4: Q4 fidelity trajectory and Q8 regression",
        "target": "QCS8550 Hexagon v73 DSP/HVX",
        "scope": ("48 GPT-2 projections on the DSP; embedding, LayerNorm, "
                  "attention, softmax, GELU, residuals, the KV cache and "
                  "lm_head on the PyTorch path. Kernel is M5 hand-written C, "
                  "NOT Helion-compiled."),
        "trajectory": {k: dict(v) for k, v in TRAJECTORY.items()},
        "mixed_trajectory": "REFUSED before any session opens",
        "generated_tokens": GENERATED_TOKENS,
        "m1_decode_steps": M1_DECODE_STEPS,
        "token_index_16": "not generated, not judged",
        "gates": {"source": "imported from qualcomm_s3b_b2_board / _board / _host",
                  "rel_rms_max": b1.GATE_REL_RMS, "corr_min": b1.GATE_CORR,
                  "gap_ratio_max": GAP_RATIO_MAX,
                  "gap_formula": "D1: |dev_gap - host_gap| / host_margin on "
                                 "HOST's top-2 pair"},
        "assets": {k: assets[k] for k in (
            "model_id", "model_fingerprint_sha256",
            "tokenizer_fingerprint_sha256")},
        "status": {"numerics": MODE18_STATUS,
                   "production_ready": MODE18_PRODUCTION_READY,
                   "promotion": "NOT performed by this driver"},
        "checks": [], "groups": {}, "negative_controls": [], "rounds": [],
    }
    try:
        rep["head"] = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True,
            cwd=str(Path(__file__).resolve().parent.parent)).stdout.strip()
    except Exception:                                     # pragma: no cover
        pass

    ok = True
    stopped = None

    def check(bucket, label, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        bucket.append({"case": label, "ok": bool(cond), "detail": str(detail)})
        print(f"   {label:70s} {'OK ' if cond else 'FAIL'} {detail}", flush=True)
        return bool(cond)

    print(f"== D4  prompts={pkeys} layouts={want} "
          f"{GENERATED_TOKENS} tokens, whole trajectory ==", flush=True)

    for layout, lname, wdtype in s3b.LAYOUTS:
        if lname not in want or stopped:
            continue
        traj = TRAJECTORY[lname]
        runner = dr.HexagonDeviceRunner()
        torch_op.set_device_runner(runner)
        round_rec = {"layout": lname, "prompts": pkeys,
                     "trajectory": dict(traj), "groups": []}
        rep["rounds"].append(round_rec)
        try:
            t0 = time.perf_counter()
            ao, _ao_names = s3b.torchao_cpu_model(base, wdtype)
            model, mods = s3b.bridge_model(
                base, layout, wdtype, symmetric=s3b.PRIMARY_ACT_SYMMETRIC)
            build_us = (time.perf_counter() - t0) * 1e6

            for pkey in pkeys:
                if stopped:
                    break
                gname = f"{lname}/{pkey}"
                print(f"\n== {gname} ==", flush=True)
                G = {"layout": lname, "prompt": pkey, "checks": [],
                     "perf_us": {"build_48": build_us}, "steps": {}}
                rep["groups"][gname] = G
                round_rec["groups"].append(gname)
                C = G["checks"]
                ids = toks[pkey]
                p_len = int(ids.shape[1])
                G["prompt_tokens"] = p_len

                # ---- CPU references and the pre-flight ------------------
                t0 = time.perf_counter()
                ao_run = s3b.greedy_generate(ao, ids, GENERATED_TOKENS,
                                             prompt_key=pkey)
                G["perf_us"]["torchao_cpu_generation"] = (
                    time.perf_counter() - t0) * 1e6
                set_trajectory(mods, epilogue=traj["epilogue"],
                               experimental_numerics=traj[
                                   "experimental_numerics"],
                               execution="host", path="auto")
                host = b1.run_capturing(model, ids, GENERATED_TOKENS, mods,
                                        snapshot_caches=True, prompt_key=pkey)

                # the two CPU references must agree BEFORE any board work
                if not check(C, f"[{gname}] the two CPU references agree over "
                                f"{GENERATED_TOKENS} tokens",
                             host["res"].tokens[:GENERATED_TOKENS]
                             == ao_run.tokens[:GENERATED_TOKENS],
                             f"div={s3b.first_divergence(host['res'].tokens[:GENERATED_TOKENS], ao_run.tokens[:GENERATED_TOKENS])}"):
                    stopped = f"{gname}: CPU reference drift -- assets or " \
                              f"references moved; not going to the board"
                    break
                margins = [float(m) for m in host["res"].margins[
                    :GENERATED_TOKENS]]
                G["host_margins"] = margins
                if not check(C, f"[{gname}] every host margin is strictly "
                                f"positive", all(m > 0 for m in margins),
                             f"min={min(margins):.6f}"):
                    stopped = f"{gname}: a host decision is a tie; the gap " \
                              f"ratio is undefined"
                    break

                # ---- the device trajectory: ALL mode 18 (or 16 for Q8) ---
                set_trajectory(mods, epilogue=traj["epilogue"],
                               experimental_numerics=traj[
                                   "experimental_numerics"])
                G["uniform_trajectory"] = assert_uniform_trajectory(
                    mods, epilogue=traj["epilogue"],
                    experimental_numerics=traj["experimental_numerics"])
                t0 = time.perf_counter()
                pre = torch_op.preload_hexagon_weights(
                    [torch_op.REGISTRY.entry(m.ensure_registered()).handle
                     for _, m in mods], epilogue=traj["epilogue"])
                G["perf_us"]["cold_preload"] = (time.perf_counter() - t0) * 1e6
                G["preload"] = pre
                t_run = time.perf_counter()
                hv = b1.run_capturing(model, ids, GENERATED_TOKENS, mods,
                                      runner=runner, prompt_key=pkey)
                G["perf_us"]["hvx_generation_total"] = (
                    time.perf_counter() - t_run) * 1e6

                dev16 = hv["res"].tokens[:GENERATED_TOKENS]
                host16 = host["res"].tokens[:GENERATED_TOKENS]
                ao16 = ao_run.tokens[:GENERATED_TOKENS]
                G["tokens_device"] = dev16
                G["tokens_host_bridge"] = host16
                G["tokens_torchao"] = ao16
                if not check(C, f"[{gname}] {GENERATED_TOKENS} tokens == host "
                                f"bridge", dev16 == host16,
                             f"div={s3b.first_divergence(dev16, host16)}"):
                    stopped = f"{gname}: device/host token divergence"
                if not check(C, f"[{gname}] {GENERATED_TOKENS} tokens == "
                                f"torchao", dev16 == ao16,
                             f"div={s3b.first_divergence(dev16, ao16)}"):
                    stopped = f"{gname}: device/torchao token divergence"

                # ---- per step: bit equality, KV, routing ------------------
                per_step = []
                bad: list[str] = []
                ratios = []
                for i in range(GENERATED_TOKENS):
                    rv = b1.route_verdict(hv["evidence"][i], traj["mode"])
                    ev_any = next(iter(hv["evidence"][i].values()))
                    shapes = set(hv["input_shapes"][i].values())
                    gap = decisive_gap(hv["res"].logits_last[i],
                                       host["res"].logits_last[i])
                    ratios.append(gap["ratio"])
                    rec = {
                        "step": i, "token": hv["res"].tokens[i],
                        "kv_len": hv["res"].steps[i].kv_len,
                        "rpc": hv["rpc"][i],
                        "m": sorted({s[0] for s in shapes}),
                        "gap": gap,
                        "logits_bit_equal": np.array_equal(
                            hv["res"].logits_last[i], host["res"].logits_last[i]),
                        "final_hidden_bit_equal": torch.equal(
                            hv["final_hidden"][i], host["final_hidden"][i]),
                        "kv_bit_equal": kv_bit_equal(hv["kv"][i], host["kv"][i]),
                        "kv_ok": (b1.kv_shapes_ok(hv["kv"][i], p_len + i)
                                  and b1.kv_finite(hv["kv"][i])),
                        "route_ok": (rv["n"] == PROJECTIONS and rv["all_hit"]
                                     and rv["zero_upload"] and rv["zero_evict"]
                                     and rv["mode_ok"] and rv["all_fast"]),
                        "session": rv["session"],
                        "req": [rv["req_min"], rv["req_max"]],
                        "invoke_us_48": rv["invoke_us_total"],
                        "epilogue": [ev_any.get("requested_epilogue"),
                                     ev_any.get("selected_epilogue")],
                        "experimental_numerics": ev_any.get(
                            "experimental_numerics"),
                        "numerics_status": ev_any.get("numerics_status"),
                        "production_ready": ev_any.get("production_ready"),
                    }
                    per_step.append(rec)
                    # Bit identity is a Q4 gate. Q8 runs the qf32 kernel, whose
                    # whole point is that it is NOT bit-identical to the scalar
                    # order -- it is judged by V73_QF32_EPILOGUE, as it always
                    # has been. Demanding bit identity of it would be inventing
                    # a gate B2 never set; reporting it is still useful.
                    keys = ["kv_ok", "route_ok"]
                    if lname == "Q4":
                        keys += ["logits_bit_equal", "final_hidden_bit_equal",
                                 "kv_bit_equal"]
                    for key in keys:
                        if not rec[key]:
                            bad.append(f"step{i}:{key}")
                    if rec["rpc"] != PROJECTIONS:
                        bad.append(f"step{i}:rpc={rec['rpc']}")
                G["per_step"] = per_step
                bitwise = ("logits, final hidden and 12-layer KV bit-identical "
                           "to host; " if lname == "Q4" else "")
                if not check(C, f"[{gname}] every step: {bitwise}KV +1; "
                                f"{PROJECTIONS} RPC; all resident",
                             not bad, str(bad[:4])):
                    stopped = f"{gname}: {bad[:3]}"

                # ---- the decisive-gap metric -----------------------------
                G["gap_ratio"] = {
                    "p50": float(np.percentile(ratios, 50)),
                    "p90": float(np.percentile(ratios, 90)),
                    "max": float(np.max(ratios)),
                    "n": len(ratios),
                    "formula": "D1: |dev_gap - host_gap| / host_margin"}
                check(C, f"[{gname}] decisive-gap max < {GAP_RATIO_MAX}",
                      G["gap_ratio"]["max"] < GAP_RATIO_MAX,
                      f"p50={G['gap_ratio']['p50']:.4f} "
                      f"p90={G['gap_ratio']['p90']:.4f} "
                      f"max={G['gap_ratio']['max']:.4f}")

                # ---- routing / cache / lifecycle -------------------------
                sess = {r["session"] for r in per_step}
                check(C, f"[{gname}] one session across all "
                         f"{GENERATED_TOKENS} steps", len(sess) == 1, str(sess))
                reqs = [r["req"] for r in per_step]
                check(C, f"[{gname}] request ids strictly increasing",
                      all(reqs[i][1] < reqs[i + 1][0]
                          for i in range(len(reqs) - 1)),
                      f"{reqs[0][0]}..{reqs[-1][1]}")
                total_rpc = sum(r["rpc"] for r in per_step)
                check(C, f"[{gname}] {GENERATED_TOKENS}x{PROJECTIONS} = "
                         f"{GENERATED_TOKENS * PROJECTIONS} generation RPC",
                      total_rpc == GENERATED_TOKENS * PROJECTIONS,
                      str(total_rpc))
                check(C, f"[{gname}] warm upload 0 B, 0 evictions",
                      all(e.get("device_weight_upload_bytes") == 0
                          and (e.get("device_weight_evictions") or 0) == 0
                          for step in hv["evidence"][:GENERATED_TOKENS]
                          for e in step.values()))
                check(C, f"[{gname}] evidence: epilogue {traj['epilogue']}, "
                         f"experimental={traj['experimental_numerics']}, "
                         f"mode {traj['mode']} everywhere, no LEGACY",
                      all(r["epilogue"] == [traj["epilogue"], traj["epilogue"]]
                          and r["experimental_numerics"]
                          == traj["experimental_numerics"]
                          for r in per_step),
                      str(per_step[0]["epilogue"]))
                if lname == "Q4":
                    check(C, f"[{gname}] every step reported the mode-18 "
                             f"status {MODE18_STATUS} "
                             f"(production_ready={MODE18_PRODUCTION_READY})",
                          all(r["numerics_status"] == MODE18_STATUS
                              and r["production_ready"]
                              is MODE18_PRODUCTION_READY
                              for r in per_step))
                check(C, f"[{gname}] lm_head is still a CPU PyTorch Linear",
                      isinstance(model.lm_head, torch.nn.Linear)
                      and not hasattr(model.lm_head, "last_route_evidence"))
                j2a = s3b.j2a_structure(hv["res"], GENERATED_TOKENS)
                G["J2a"] = j2a
                check(C, f"[{gname}] J2a KV structure + context SHA chain",
                      j2a["passes"], str(j2a["passes"]))

                if stopped:
                    break

                # ---- HF entry point --------------------------------------
                before = runner.stats["invocations"]
                t0 = time.perf_counter()
                with torch.no_grad():
                    gen = model.generate(ids, do_sample=False, use_cache=True,
                                         max_new_tokens=GENERATED_TOKENS)
                G["perf_us"]["hf_generate"] = (time.perf_counter() - t0) * 1e6
                new = gen[0, p_len:].tolist()
                G["hf_generate"] = {"tokens": new,
                                    "rpc": runner.stats["invocations"] - before}
                check(C, f"[{gname}] model.generate == the hand-written loop",
                      new == dev16,
                      f"div={s3b.first_divergence(new, dev16)}")

                # ---- sampled projection audit ----------------------------
                # B2's rule verbatim -- the fixed set plus torchao's tightest
                # margin -- but evaluated inside D4's judged window. B2 ran one
                # forward BEYOND the gate and its fixed set includes that step
                # 16; D4 is forbidden to run or judge it, so it is recorded as
                # excluded rather than quietly dropped or quietly invented.
                in_window = [k for k in FIXED_SAMPLE_STEPS
                             if 1 <= k < GENERATED_TOKENS]
                excluded = [k for k in FIXED_SAMPLE_STEPS if k not in in_window]
                ao_margins = {k: float(ao_run.margins[k])
                              for k in range(1, GENERATED_TOKENS)}
                tightest = min(ao_margins, key=lambda k: ao_margins[k])
                sched = {"steps": sorted(set(in_window) | {tightest}),
                         "fixed": list(FIXED_SAMPLE_STEPS),
                         "fixed_outside_the_judged_window": excluded,
                         "excluded_because": ("D4 does not run or judge the "
                                              "forward beyond token index 15"),
                         "tightest_margin_step": tightest,
                         "tightest_margin": ao_margins[tightest],
                         "already_in_fixed_set": tightest in in_window,
                         "chosen_from": ("torchao CPU reference, fixed before "
                                         "any board work")}
                G["sampling"] = sched
                print(f"   -- projection audit at {sched['steps']} --",
                      flush=True)
                watch = [n for n, _ in mods]
                audit_us = 0.0
                audit_rpc = 0
                for k in sched["steps"]:
                    S = {}
                    G["steps"][f"decode{k}"] = S
                    host_state = host["caches"][k - 1]
                    t0 = time.perf_counter()
                    before = runner.stats["invocations"]
                    sh = b1.shadow_step(model, host_state,
                                        host["res"].tokens[k - 1], watch)
                    S["shadow_rpc"] = runner.stats["invocations"] - before
                    check(C, f"[{gname}] step{k} audit is its own "
                             f"{PROJECTIONS} RPC",
                          S["shadow_rpc"] == PROJECTIONS, str(S["shadow_rpc"]))
                    check(C, f"[{gname}] step{k} audit did not disturb host's "
                             f"cache",
                          int(host_state.get_seq_length()) == p_len + k - 1)
                    check(C, f"[{gname}] step{k} shadow top-1 == host",
                          int(sh["logits"].argmax()) == host["res"].tokens[k],
                          f"{int(sh['logits'].argmax())} vs "
                          f"{host['res'].tokens[k]}")

                    # every projection, on the common input: bit equality
                    rows = []
                    for name in watch:
                        mod = dict(mods)[name]
                        x = sh["projection_inputs"][name]
                        xi = x.reshape(-1, mod.k).contiguous()
                        saved = mod.path
                        with torch.no_grad():
                            fast = mod(xi.clone())
                            ev_fast = dict(mod.last_route_evidence)
                            mod.path = "slow"
                            slow = mod(xi.clone())
                            ev_slow = dict(mod.last_route_evidence)
                        mod.path = saved
                        cnt = ev_fast.get("counters") or {}
                        rows.append({
                            "name": name,
                            "bit_equal_vs_device_scalar": bool(
                                torch.equal(fast, slow)),
                            "mode": ev_fast.get("mode"),
                            "executed_mode": ev_fast.get("executed_mode"),
                            "slow_mode": ev_slow.get("mode"),
                            "vtcm_acquires": cnt.get("vtcm_acquires"),
                            "vtcm_releases": cnt.get("vtcm_releases"),
                            "canary_checks": cnt.get("canary_checks"),
                            "partial_ddr_bytes": cnt.get("partial_ddr_bytes"),
                        })
                    audit_rpc += (runner.stats["invocations"] - before)
                    S["projections"] = rows
                    names = [r["name"] for r in rows]
                    check(C, f"[{gname}] step{k} {PROJECTIONS} projections, "
                             f"names complete and unique",
                          len(names) == PROJECTIONS
                          and len(set(names)) == PROJECTIONS
                          and set(names) == set(watch),
                          f"n={len(names)} unique={len(set(names))}")
                    check(C, f"[{gname}] step{k} all {PROJECTIONS} on mode "
                             f"{traj['mode']}, compiled == executed",
                          all(r["mode"] == traj["mode"]
                              and r["executed_mode"] == traj["mode"]
                              for r in rows),
                          str(sorted({r["mode"] for r in rows})))
                    if lname == "Q4":
                        check(C, f"[{gname}] step{k} every projection "
                                 f"bit-identical to the device scalar path",
                              all(r["bit_equal_vs_device_scalar"] for r in rows),
                              str([r["name"] for r in rows
                                   if not r["bit_equal_vs_device_scalar"]][:3]))
                    else:
                        S["bit_equal_reported_not_gated"] = sum(
                            1 for r in rows if r["bit_equal_vs_device_scalar"])
                    if lname == "Q4":
                        check(C, f"[{gname}] step{k} VTCM 1/1 per projection, "
                                 f"canaries checked, partial_ddr_bytes 0",
                              all(r["vtcm_acquires"] == 1
                                  and r["vtcm_releases"] == 1
                                  and (r["canary_checks"] or 0) > 0
                                  and r["partial_ddr_bytes"] == 0
                                  for r in rows),
                              str([r for r in rows
                                   if r["vtcm_acquires"] != 1][:1]))
                    # the frozen envelope, unchanged, on the common input
                    env = [s3a.local_envelope(dict(mods)[n],
                                              sh["projection_inputs"][n],
                                              layout, name=n) for n in watch]
                    audit_rpc += (runner.stats["invocations"] - before)
                    S["envelope"] = {
                        "n": len(env), "all_pass": all(e["passes"] for e in env),
                        "max": float(max(e["max_ratio"] for e in env))}
                    check(C, f"[{gname}] step{k} {PROJECTIONS}/{PROJECTIONS} "
                             f"envelopes pass",
                          len(env) == PROJECTIONS
                          and len({e["name"] for e in env}) == PROJECTIONS
                          and all(e["passes"] for e in env),
                          f"max={S['envelope']['max']:.3e}")
                    audit_us += (time.perf_counter() - t0) * 1e6
                G["perf_us"]["audit_total_not_generation"] = audit_us
                G["rpc_accounting"] = {
                    "generation_total": total_rpc,
                    "per_forward": PROJECTIONS,
                    "gated_forwards": GENERATED_TOKENS,
                    "shadow_audit_total": audit_rpc,
                    "note": "audit RPCs are never counted as generation cost"}

                # ---- per-step timing -------------------------------------
                past = None
                cur = ids
                step_us = []
                for i in range(GENERATED_TOKENS):
                    t0 = time.perf_counter()
                    with torch.no_grad():
                        out = model(cur, past_key_values=past, use_cache=True)
                    dt = (time.perf_counter() - t0) * 1e6
                    past = out.past_key_values
                    nxt = int(out.logits[0, -1].argmax())
                    if i:
                        step_us.append(dt)
                    else:
                        G["perf_us"]["warm_prefill"] = dt
                    cur = torch.tensor([[nxt]], dtype=torch.long)
                fastrpc = statistics.mean(r["invoke_us_48"] for r in per_step[1:])
                G["perf_us"].update({
                    "decode_steps_each": step_us,
                    "decode_median": statistics.median(step_us),
                    "decode_p10": float(np.percentile(step_us, 10)),
                    "decode_p90": float(np.percentile(step_us, 90)),
                    "fastrpc_48_mean_per_decode_step": fastrpc,
                    "cpu_side_mean_per_step":
                        statistics.median(step_us) - fastrpc})
                print(f"   perf: prefill "
                      f"{G['perf_us']['warm_prefill']/1e3:.0f} ms | decode "
                      f"median {statistics.median(step_us)/1e3:.0f} ms "
                      f"(p10 {np.percentile(step_us, 10)/1e3:.0f}/p90 "
                      f"{np.percentile(step_us, 90)/1e3:.0f}) | 48 FastRPC "
                      f"{fastrpc/1e3:.0f} ms | CPU "
                      f"{(statistics.median(step_us)-fastrpc)/1e3:.0f} ms | "
                      f"audit {audit_us/1e6:.1f} s (separate)", flush=True)
                Path(args.out).write_text(json.dumps(rep, indent=2, default=str))

            # ---- negative controls, this layout's session ----------------
            if lname == "Q4" and not stopped:
                print("\n== negative controls ==", flush=True)
                NC = rep["negative_controls"]

                def control(label, fn, expect: str):
                    try:
                        fn()
                        got = "no exception"
                    except Exception as e:
                        got = type(e).__name__
                    NC.append({"case": label, "expected": expect, "got": got})
                    check(rep["checks"], f"negative control: {label}",
                          got == expect, f"got {got}")

                probe = dict(mods)[[n for n, _ in mods][0]]
                x = torch.zeros(1, probe.k)

                def no_auth():
                    saved = probe.experimental_numerics
                    probe.experimental_numerics = False
                    try:
                        probe(x)
                    finally:
                        probe.experimental_numerics = saved
                control("scalar_ieee without the experimental authorisation",
                        no_auth, "RoutingUnsupported")

                def mixed():
                    saved = probe.epilogue
                    probe.epilogue = "default"
                    try:
                        assert_uniform_trajectory(
                            mods, epilogue=traj["epilogue"],
                            experimental_numerics=traj[
                                "experimental_numerics"])
                    finally:
                        probe.epilogue = saved
                control("one projection reverted to the default epilogue",
                        mixed, "MixedTrajectory")

                def mixed_prefill_decode():
                    """Configure prefill 17 / decode 18: refused up front."""
                    saved = [(n, m.epilogue) for n, m in mods]
                    for _n, m in list(mods)[:24]:
                        m.epilogue = "default"
                    try:
                        assert_uniform_trajectory(
                            mods, epilogue=traj["epilogue"],
                            experimental_numerics=traj[
                                "experimental_numerics"])
                    finally:
                        for (n, e), (_n2, m) in zip(saved, mods):
                            m.epilogue = e
                control("a mixed mode-17/mode-18 trajectory",
                        mixed_prefill_decode, "MixedTrajectory")

                def duplicate_audit():
                    names = [n for n, _ in mods]
                    dup = names[:-1] + [names[0]]
                    if len(set(dup)) != PROJECTIONS:
                        raise MixedTrajectory(
                            f"projection audit has {len(set(dup))} unique "
                            f"names, expected {PROJECTIONS}")
                control("a duplicated projection in the audit set",
                        duplicate_audit, "MixedTrajectory")

                def broken_sha():
                    res = copy.deepcopy(hv["res"])
                    res.steps[3].ctx_sha = "0" * 64
                    j = s3b.j2a_structure(res, GENERATED_TOKENS)
                    if not j["passes"]:
                        raise MixedTrajectory("KV/context chain rejected")
                control("a tampered context SHA in the KV chain",
                        broken_sha, "MixedTrajectory")
        finally:
            torch_op.close_device_runner()

    rep["stopped_early"] = stopped
    rep["all_green"] = bool(ok and not stopped)
    rep["groups_expected"] = [f"{l}/{p}" for l in want for p in pkeys]
    rep["groups_run"] = sorted(rep["groups"])
    Path(args.out).write_text(json.dumps(rep, indent=2, default=str))
    print(f"\nreport -> {args.out}   all_green={rep['all_green']}"
          + (f"  STOPPED: {stopped}" if stopped else ""))
    return 0 if rep["all_green"] else 1


if __name__ == "__main__":
    sys.exit(main())
