"""S3-B / B2: sixteen real decode tokens on Hexagon v73, three prompts, Q8+Q4.

Run:  python test/qualcomm_s3b_b2_board.py [--layouts Q8,Q4] [--prompts ...]

B1 proved two decode steps on one prompt. B2 is the acceptance run: **six
groups** (short / mid / long x Q8 / Q4), each generating **16 real M=1 decode
tokens** on the DSP, judged by the contract B0 and B1 arrived at.

## What "16 tokens" means

The authoritative semantics is the public HF entry point,
``model.generate(max_new_tokens=16)``: **token indices 0..15**, where index 0
comes from the prefill logits and the remaining **15** come from M=1 decode
forwards. ``GENERATED_TOKENS = 16`` and ``M1_DECODE_STEPS = 15`` say so in code,
and the guards pin both the HF call and the hand-written loop to the same 16.

Token identity is gated against two witnesses:

* **against the host bridge** -- same quantization scheme, same loop.
* **against torchao** -- the independently quantized CPU model.

Both over indices 0..15 and nothing else. One further M=1 forward is run and
token index 16 recorded, but it is **diagnostic only**: it never enters a
verdict and never enters a pass rate.

## Sampling, fixed before the board

The expensive shadow audit runs on ``FIXED_SAMPLE_STEPS`` plus the step whose
top1-top2 margin is smallest in **torchao's host reference**, computed from the
host run before any device work and never revised afterwards. A sample chosen
after seeing the device's answers would be a sample chosen to pass.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from helion._compiler.qualcomm import device_runner as dr
from helion._compiler.qualcomm import torch_op

import qualcomm_s3a_board as s3a
import qualcomm_s3b_board as b1
import qualcomm_s3b_host as s3b

# The authoritative semantics is the public HF entry point:
# ``model.generate(max_new_tokens=16)``. That returns token indices 0..15 --
# index 0 from the prefill logits, the remaining 15 from M=1 decode forwards.
GENERATED_TOKENS = 16                  # the hard gate, indices 0..15
M1_DECODE_STEPS = 15                   # forwards 1..15, each M=1
assert GENERATED_TOKENS == M1_DECODE_STEPS + 1 == s3b.GATE_FIRST_N

# One forward beyond the gate is still run, and is DIAGNOSTIC ONLY. It produces
# token index 16, which never enters a pass/fail and never enters a pass rate.
DIAGNOSTIC_EXTRA_FORWARDS = 1
N_FORWARDS = GENERATED_TOKENS + DIAGNOSTIC_EXTRA_FORWARDS      # 17

FIXED_SAMPLE_STEPS = (1, 2, 8, 16)


def sample_steps(torchao_run) -> dict:
    """The audit schedule. Fixed set + torchao's own tightest margin.

    Decided from the host reference only. ``torchao_run`` is the CPU model's
    generation; step k reads its margin at token index k.
    """
    margins = {k: torchao_run.margins[k] for k in range(1, N_FORWARDS)}
    tightest = min(margins, key=lambda k: margins[k])
    steps = sorted(set(FIXED_SAMPLE_STEPS) | {tightest})
    return {"steps": steps, "fixed": list(FIXED_SAMPLE_STEPS),
            "tightest_margin_step": tightest,
            "tightest_margin": margins[tightest],
            "already_in_fixed_set": tightest in FIXED_SAMPLE_STEPS,
            "chosen_from": "torchao CPU reference, fixed before any board work"}


def top5(logits_row: np.ndarray) -> list[int]:
    return [int(i) for i in np.argsort(logits_row)[::-1][:5]]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/s3b_b2_report.json")
    ap.add_argument("--layouts", default="Q8,Q4")
    ap.add_argument("--prompts", default="short,mid,long")
    ap.add_argument("--diagnostic-after-failure", action="store_true",
                    help="continue past a token divergence to map the failure "
                         "surface. Records every failure as a failure; it can "
                         "never turn a red verdict green.")
    args = ap.parse_args()

    base, tok = s3b.load()
    assets = s3b.check_assets(base, tok)
    pkeys = [p for p in args.prompts.split(",") if p]
    want = [x for x in args.layouts.split(",") if x]
    toks = {k: torch.tensor([assets["prompts"][k]["token_ids"]],
                            dtype=torch.long) for k in pkeys}

    rep = {
        "stage": "S3-B / B2: 16 decode tokens, three prompts, Q8 and Q4",
        "target": "QCS8550 Hexagon v73 DSP/HVX",
        "scope": ("48 GPT-2 projections on the DSP; embedding, LayerNorm, "
                  "attention, softmax, GELU, residuals, the KV cache and "
                  "lm_head on the PyTorch path. Kernel is M5 hand-written C, "
                  "NOT Helion-compiled."),
        "head": None,
        "primary_activation_symmetric": s3b.PRIMARY_ACT_SYMMETRIC,
        "generated_tokens": GENERATED_TOKENS,
        "m1_decode_steps": M1_DECODE_STEPS,
        "step_numbering": ("model.generate(max_new_tokens=16) is the "
                           "authoritative semantics: token indices 0..15, index "
                           "0 from the prefill logits and the other 15 from M=1 "
                           "decode forwards 1..15"),
        "token_gates": {
            "window": f"indices 0..{GENERATED_TOKENS - 1}",
            "vs_host_bridge": "hard",
            "vs_torchao": "hard",
            "index_16": ("DIAGNOSTIC ONLY -- an extra M=1 forward beyond the "
                         "gate; never enters a verdict or a pass rate")},
        "assets": {k: assets[k] for k in (
            "model_id", "model_fingerprint_sha256",
            "tokenizer_fingerprint_sha256")},
        "gates": {"rel_rms_max": b1.GATE_REL_RMS, "corr_min": b1.GATE_CORR,
                  "max_abs": f"{b1.GATE_MAX_ABS_RTOL}*max_abs(ref)"
                             f"+{b1.GATE_MAX_ABS_ATOL}",
                  "source": "imported from qualcomm_s3b_host <- S3-A"},
        "J2b_split": {"see": "qualcomm_s3b_board.py"},
        "sampling_rule": {"fixed": list(FIXED_SAMPLE_STEPS),
                          "plus": "torchao's tightest top1-top2 margin step",
                          "decided": "before any device call, never revised"},
        "groups": {}, "rounds": [],
    }
    try:
        import subprocess
        rep["head"] = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True,
            cwd=str(Path(__file__).resolve().parent.parent)).stdout.strip()
    except Exception:                                   # pragma: no cover
        pass

    ok = True
    stopped = None
    diagnostic = bool(args.diagnostic_after_failure)
    rep["diagnostic_after_q4_failure"] = diagnostic
    if diagnostic:
        rep["diagnostic_note"] = (
            "This run continued past a token divergence on purpose, to map the "
            "failure surface. Every gate that failed is recorded as failed. "
            "These groups do not enter any pass rate and cannot flip the "
            "verdict that produced them.")

    def check(bucket, label, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        bucket.append({"case": label, "ok": bool(cond), "detail": str(detail)})
        print(f"   {label:58s} {'OK ' if cond else 'FAIL'} {detail}", flush=True)
        return bool(cond)

    print(f"== S3-B / B2  prompts={pkeys} layouts={want} "
          f"{GENERATED_TOKENS} decode tokens ==", flush=True)

    for layout, lname, wdtype in s3b.LAYOUTS:
        if lname not in want or (stopped and not diagnostic):
            continue
        mode = s3a.MODE_FOR[layout]
        runner = dr.HexagonDeviceRunner()
        torch_op.set_device_runner(runner)
        round_rec = {"layout": lname, "prompts": pkeys, "groups": []}
        rep["rounds"].append(round_rec)
        try:
            t0 = time.perf_counter()
            ao, ao_names = s3b.torchao_cpu_model(base, wdtype)
            model, mods = s3b.bridge_model(
                base, layout, wdtype, symmetric=s3b.PRIMARY_ACT_SYMMETRIC)
            build_us = (time.perf_counter() - t0) * 1e6
            handles = [torch_op.REGISTRY.entry(m.handle_id).handle
                       for _, m in mods]
            t0 = time.perf_counter()
            pre = torch_op.preload_hexagon_weights(handles)
            cold_us = (time.perf_counter() - t0) * 1e6
            round_rec["preload"] = pre
            round_rec["req_id_start"] = None

            for pkey in pkeys:
                if stopped and not diagnostic:
                    break
                gname = f"{lname}/{pkey}"
                print(f"\n== {gname} ==", flush=True)
                G = {"layout": lname, "prompt": pkey, "checks": [],
                     "perf_us": {"build_48": build_us, "cold_preload": cold_us},
                     "steps": {}}
                rep["groups"][gname] = G
                round_rec["groups"].append(gname)
                C = G["checks"]
                ids = toks[pkey]
                p_len = int(ids.shape[1])
                G["prompt_tokens"] = p_len

                # ---- CPU references, and the audit schedule they fix -------
                t0 = time.perf_counter()
                ao_run = s3b.greedy_generate(ao, ids, N_FORWARDS,
                                             prompt_key=pkey)
                G["perf_us"]["torchao_cpu_generation"] = (
                    time.perf_counter() - t0) * 1e6
                sched = sample_steps(ao_run)
                G["sampling"] = sched
                print(f"   audit steps {sched['steps']} "
                      f"(tightest torchao margin {sched['tightest_margin']:.4f} "
                      f"at step {sched['tightest_margin_step']})", flush=True)

                s3a.set_all(model, "host", "auto")
                host = b1.run_capturing(model, ids, N_FORWARDS, mods,
                                        snapshot_caches=True, prompt_key=pkey)
                s3a.set_all(model, "device", "slow")
                sc = b1.run_capturing(model, ids, N_FORWARDS, mods,
                                      runner=runner, prompt_key=pkey)
                s3a.set_all(model, "device", "fast_fake")
                ff = b1.run_capturing(model, ids, N_FORWARDS, mods,
                                      runner=runner, prompt_key=pkey)
                s3a.set_all(model, "device", "fast")
                step_us = []
                t_run = time.perf_counter()
                hv = b1.run_capturing(model, ids, N_FORWARDS, mods,
                                      runner=runner, prompt_key=pkey)
                G["perf_us"]["hvx_generation_total"] = (
                    time.perf_counter() - t_run) * 1e6

                # ---- trajectory hard gates, every step ---------------------
                dev16 = hv["res"].tokens[:GENERATED_TOKENS]
                host16 = host["res"].tokens[:GENERATED_TOKENS]
                ao16 = ao_run.tokens[:GENERATED_TOKENS]
                if not check(C, f"[{gname}] generate({GENERATED_TOKENS}) tokens "
                                f"== host bridge",
                             dev16 == host16,
                             f"div={s3b.first_divergence(dev16, host16)}"):
                    stopped = f"{gname}: device/host token divergence"
                if not check(C, f"[{gname}] generate({GENERATED_TOKENS}) tokens "
                                f"== torchao", dev16 == ao16,
                             f"div={s3b.first_divergence(dev16, ao16)}"):
                    stopped = f"{gname}: device/torchao token divergence"
                G["all_divergent_indices_vs_host"] = [
                    i for i in range(GENERATED_TOKENS)
                    if dev16[i] != host16[i]]
                G["all_divergent_indices_vs_torchao"] = [
                    i for i in range(GENERATED_TOKENS) if dev16[i] != ao16[i]]
                G["tokens_device"] = hv["res"].tokens
                G["tokens_host_bridge"] = host["res"].tokens
                G["tokens_torchao"] = ao_run.tokens
                G["index16_diagnostic_only"] = {
                    "device": hv["res"].tokens[GENERATED_TOKENS],
                    "host_bridge": host["res"].tokens[GENERATED_TOKENS],
                    "torchao": ao_run.tokens[GENERATED_TOKENS],
                    "note": ("one forward beyond the gate; never enters a "
                             "verdict or a pass rate")}

                j2a = s3b.j2a_structure(hv["res"], N_FORWARDS)
                G["J2a"] = j2a
                check(C, f"[{gname}] J2a KV structure + context SHA chain",
                      j2a["passes"], str(j2a["passes"]))

                per_step = []
                bad = []
                for i in range(1, N_FORWARDS):
                    rv = b1.route_verdict(hv["evidence"][i], mode)
                    shapes = set(hv["input_shapes"][i].values())
                    rec = {
                        "step": i, "token": hv["res"].tokens[i],
                        "top5": top5(hv["res"].logits_last[i]),
                        "top1": hv["res"].steps[i].top1,
                        "top2": hv["res"].steps[i].top2,
                        "margin_device": hv["res"].steps[i].margin,
                        "margin_host": host["res"].steps[i].margin,
                        "margin_torchao": ao_run.margins[i],
                        "kv_len": hv["res"].steps[i].kv_len,
                        "rpc": hv["rpc"][i],
                        "m_is_one": (len(hv["input_shapes"][i]) == 48
                                     and all(s[0] == 1 for s in shapes)),
                        "kv_ok": (b1.kv_shapes_ok(hv["kv"][i], p_len + i)
                                  and b1.kv_finite(hv["kv"][i])),
                        "route_ok": (rv["n"] == 48 and rv["all_hit"]
                                     and rv["zero_upload"] and rv["zero_evict"]
                                     and rv["mode_ok"] and rv["all_fast"]),
                        "session": rv["session"],
                        "req": [rv["req_min"], rv["req_max"]],
                        "invoke_us_48": rv["invoke_us_total"],
                        "bitexact_scalar_vs_host": (
                            sc["res"].tokens[i] == host["res"].tokens[i]
                            and np.array_equal(sc["res"].logits_last[i],
                                               host["res"].logits_last[i])
                            and b1.kv_equal(sc["kv"][i], host["kv"][i])),
                        "bitexact_fake_vs_scalar": (
                            np.array_equal(ff["res"].logits_last[i],
                                           sc["res"].logits_last[i])
                            and b1.kv_equal(ff["kv"][i], sc["kv"][i])),
                    }
                    v = b1.normalized_verdict(
                        hv["final_hidden"][i], host["final_hidden"][i])
                    v["gated"] = False
                    rec["whole_model_reported_not_gated"] = v
                    per_step.append(rec)
                    for key in ("m_is_one", "kv_ok", "route_ok",
                                "bitexact_scalar_vs_host",
                                "bitexact_fake_vs_scalar"):
                        if not rec[key]:
                            bad.append(f"step{i}:{key}")
                    if rec["rpc"] != 48:
                        bad.append(f"step{i}:rpc={rec['rpc']}")
                G["per_step"] = per_step
                if not check(C, f"[{gname}] all 16 steps: M=1, KV, 48 RPC/hit/"
                                f"0B/0evict, bit-exact scalar & fast_fake",
                             not bad, str(bad[:4])):
                    stopped = f"{gname}: {bad[:3]}"
                sess = {r["session"] for r in per_step}
                check(C, f"[{gname}] one session across all 16 steps",
                      len(sess) == 1, str(sess))
                reqs = [r["req"] for r in per_step]
                check(C, f"[{gname}] request ids strictly increasing",
                      all(reqs[i][1] < reqs[i + 1][0]
                          for i in range(len(reqs) - 1)),
                      f"{reqs[0][0]}..{reqs[-1][1]}")
                check(C, f"[{gname}] lm_head still a CPU PyTorch Linear",
                      isinstance(model.lm_head, torch.nn.Linear)
                      and not hasattr(model.lm_head, "last_route_evidence"))
                G["rpc_accounting"] = {
                    "real_generation_total": sum(hv["rpc"]),
                    "per_forward": 48,
                    "prefill_forwards": 1,
                    "m1_decode_forwards": N_FORWARDS - 1,
                    "of_which_gated_tokens": GENERATED_TOKENS,
                    "prefill": hv["rpc"][0]}
                if round_rec["req_id_start"] is None:
                    round_rec["req_id_start"] = reqs[0][0]
                round_rec["req_id_end"] = reqs[-1][1]
                round_rec["session"] = sorted(sess)

                if stopped and not diagnostic:
                    break

                # ---- sampled shadow audits --------------------------------
                print(f"   -- shadow audits at {sched['steps']} "
                      f"(counted separately) --", flush=True)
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
                    check(C, f"[{gname}] step{k} shadow audit is its own 48 RPC",
                          S["shadow_rpc"] == 48, str(S["shadow_rpc"]))
                    check(C, f"[{gname}] step{k} shadow did not disturb host's "
                             f"cache",
                          int(host_state.get_seq_length()) == p_len + k - 1)
                    if not check(C, f"[{gname}] step{k} shadow top-1 == host",
                                 int(sh["logits"].argmax())
                                 == host["res"].tokens[k],
                                 f"{int(sh['logits'].argmax())} vs "
                                 f"{host['res'].tokens[k]}"):
                        stopped = f"{gname}: shadow top-1 at step {k}"
                    before = runner.stats["invocations"]
                    env = [s3a.local_envelope(dict(mods)[n],
                                              sh["projection_inputs"][n],
                                              layout, name=n) for n in watch]
                    audit_rpc += (runner.stats["invocations"] - before
                                  + S["shadow_rpc"])
                    ratios = [e["max_ratio"] for e in env]
                    S["shadow_envelope"] = {
                        "n": len(env), "all_pass": all(e["passes"] for e in env),
                        "p50": float(np.percentile(ratios, 50)),
                        "p99": float(np.percentile(ratios, 99)),
                        "max": float(max(ratios)),
                        "worst": sorted(zip(ratios, [e["name"] for e in env]),
                                        reverse=True)[:3]}
                    if not check(C, f"[{gname}] step{k} exactly 48/48 HVX "
                                    f"envelopes, all pass",
                                 len(env) == 48
                                 and len({e["name"] for e in env}) == 48
                                 and all(e["passes"] for e in env),
                                 f"n={len(env)} max={max(ratios):.3e}"):
                        stopped = f"{gname}: envelope at step {k}"
                    for what, got, ref in (
                            ("final_hidden", sh["final_hidden"][0, -1],
                             host["final_hidden"][k][0, -1]),
                            ("logits", sh["logits"],
                             torch.from_numpy(host["res"].logits_last[k]))):
                        v = b1.normalized_verdict(got, ref)
                        v["gated"] = False
                        S[f"shadow_{what}_reported_not_gated"] = v
                    audit_us += (time.perf_counter() - t0) * 1e6
                    if stopped and not diagnostic:
                        break
                G["perf_us"]["audit_total_not_generation"] = audit_us
                G["rpc_accounting"]["shadow_audit_total"] = audit_rpc
                G["rpc_accounting"]["note"] = (
                    "audit RPCs are never counted as generation cost")

                if stopped and not diagnostic:
                    break

                # ---- per-step generation timing ---------------------------
                s3a.set_all(model, "device", "fast")
                past = None
                cur = ids
                for i in range(N_FORWARDS):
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
                fastrpc = statistics.mean(r["invoke_us_48"] for r in per_step)
                G["perf_us"].update({
                    "decode_steps_each": step_us,
                    "decode_median": statistics.median(step_us),
                    "decode_p10": float(np.percentile(step_us, 10)),
                    "decode_p90": float(np.percentile(step_us, 90)),
                    "fastrpc_48_mean_per_step": fastrpc,
                    "cpu_side_mean_per_step":
                        statistics.median(step_us) - fastrpc})
                print(f"   perf: prefill {G['perf_us']['warm_prefill']/1e3:.0f} ms"
                      f" | decode median {statistics.median(step_us)/1e3:.0f} ms"
                      f" (p10 {np.percentile(step_us, 10)/1e3:.0f} / p90 "
                      f"{np.percentile(step_us, 90)/1e3:.0f})"
                      f" | 48 FastRPC {fastrpc/1e3:.0f} ms"
                      f" | CPU {(statistics.median(step_us)-fastrpc)/1e3:.0f} ms"
                      f" | audit {audit_us/1e6:.1f} s (separate)", flush=True)

                # ---- the HF entry-point anchor, mid prompt only ------------
                if pkey == "mid":
                    before = runner.stats["invocations"]
                    t0 = time.perf_counter()
                    with torch.no_grad():
                        gen = model.generate(ids, do_sample=False,
                                             use_cache=True,
                                             max_new_tokens=GENERATED_TOKENS)
                    G["perf_us"]["hf_generate"] = (time.perf_counter() - t0) * 1e6
                    new = gen[0, p_len:].tolist()
                    ev = {n: dict(m.last_route_evidence) for n, m in mods}
                    rv = b1.route_verdict(ev, mode)
                    G["hf_generate"] = {
                        "tokens": new, "rpc": runner.stats["invocations"] - before,
                        "route_ok": rv["all_hit"] and rv["zero_upload"]
                        and rv["zero_evict"] and rv["all_fast"] and rv["mode_ok"]}
                    check(C, f"[{gname}] model.generate == the hand-written loop",
                          new == hv["res"].tokens[:GENERATED_TOKENS],
                          f"div={s3b.first_divergence(new, hv['res'].tokens[:GENERATED_TOKENS])}")
                    check(C, f"[{gname}] model.generate: resident hits, no "
                             f"LEGACY, 0 B, 0 evict", G["hf_generate"]["route_ok"],
                          f"rpc={G['hf_generate']['rpc']}")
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
