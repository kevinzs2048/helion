"""S2 kill control: kill the live session BETWEEN two projections of one block.

Run:  python test/qualcomm_s2_kill_control.py [--out report.json]

Target: **QCS8550, Hexagon v73 DSP/HVX**. Q8 only -- this is the minimal fault
carrier, not a second acceptance run.

The question this answers, and which a single-projection test cannot: **inside one
block forward, is a dead session repaired transparently?** It must not be. Two
earlier attempts killed a session before the forward began and reported "not
detected"; both times the control had killed an *idle* session, because the
host/slow/fast_fake runs had each opened their own, and because an over-broad
`except Exception` in the op had already evicted the injected runner when an
earlier negative raised a mere contract error.

So the injection is now deterministic and happens mid-flight: a one-shot forward
hook on ``attn.c_proj`` fires *after that projection has succeeded*, reads its
real route evidence, resolves the runner and session actually in use, kills the
device-side PID, and waits for the local client to exit. Then the forward
continues into ``mlp.c_fc``.

The fault injection lives here, in the test driver. Production forward has no
kill switch, hidden or otherwise.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from helion._compiler.qualcomm import device_runner as dr
from helion._compiler.qualcomm import quantized_api as api
from helion._compiler.qualcomm import torch_module as tm
from helion._compiler.qualcomm import torch_op
from helion._compiler.qualcomm.device import hexagon_runner as hr
from helion._compiler.qualcomm.hexagon_device import SessionInvalidatedError

from qualcomm_s1_board import torchao_quantize_weight

PROMPT = "A dead session must not be repaired in the middle of a forward pass."
LAYER = 0
PROJ = ("attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj")


def build_block(layout=api.LAYOUT_Q8):
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast

    model = GPT2LMHeadModel.from_pretrained("openai-community/gpt2").eval()
    for p in model.parameters():
        p.requires_grad_(False)
    tok = GPT2TokenizerFast.from_pretrained("openai-community/gpt2")
    ids = tok(PROMPT, return_tensors="pt").input_ids
    blk = model.transformer.h[LAYER]
    for pname in PROJ:
        parent = blk
        parts = pname.split(".")
        for part in parts[:-1]:
            parent = getattr(parent, part)
        mod = getattr(parent, parts[-1])
        w_kn = tm.weight_kn(mod)
        _, w_ao = torchao_quantize_weight(w_kn, torch.int8)
        q_kn, s_dn = tm.from_torchao_intx_tensor(w_ao)
        setattr(parent, parts[-1], tm.HexagonQuantizedLinear(
            q_kn, s_dn, mod.bias.detach(), layout_id=layout,
            execution="device", path="fast"))
    return model, ids, blk


def proj_module(blk, pname):
    mod = blk
    for part in pname.split("."):
        mod = getattr(mod, part)
    return mod


def session_ids(runner):
    return {s.session_id for s in runner._sessions.values()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/s2_kill_report.json")
    args = ap.parse_args()
    timeline: list[dict] = []
    rep: dict[str, object] = {"target": "QCS8550 Hexagon v73 DSP/HVX",
                              "layout": "Q8", "timeline": timeline}
    ok = True

    def event(name, detail=None, good=True):
        nonlocal ok
        ok &= bool(good)
        timeline.append({"event": name, "ok": bool(good), "detail": detail})
        print(f"   {'OK ' if good else 'FAIL'} {name:44s} {detail if detail is not None else ''}",
              flush=True)

    model, ids, blk = build_block()
    runner = dr.HexagonDeviceRunner()
    torch_op.set_device_runner(runner)
    try:
        # ---- a clean forward first, so the session and weights are real -----
        with torch.no_grad():
            model(ids, use_cache=False)
        base_sessions = session_ids(torch_op.device_runner())
        print(f"== warm-up forward done; sessions={base_sessions} ==", flush=True)

        # ---- arm the injection ---------------------------------------------
        state: dict[str, object] = {"executed": [], "killed": None}

        def track(pname):
            def hook(_m, _a, out):
                state["executed"].append(pname)
            return hook

        hooks = [proj_module(blk, p).register_forward_hook(track(p))
                 for p in PROJ]

        def kill_after_c_proj(_m, _a, _out):
            """Fires AFTER attn.c_proj returned successfully."""
            if state["killed"] is not None:
                return
            live_runner = torch_op.device_runner()
            ev = proj_module(blk, "attn.c_proj").last_route_evidence
            sid = ev["session_id"]
            sess = next((s for s in live_runner._sessions.values()
                         if s.session_id == sid), None)
            if sess is None:
                state["killed"] = {"error": f"no live session {sid}"}
                return
            first_ev = proj_module(blk, "attn.c_attn").last_route_evidence
            pid = sess.ready.get("pid")
            # kill the DEVICE-side runner by its exact pid
            hr._sh(hr._adb(sess.cfg, "shell", f"kill -9 {int(pid)}"), "inject-kill")
            t0 = time.time()
            while sess._proc.poll() is None and time.time() - t0 < 20:
                time.sleep(0.05)
            state["killed"] = {
                "session_id": sid,
                "same_session_as_first_projection":
                    first_ev.get("session_id") == sid,
                "device_pid": pid,
                "local_client_exit_code": sess._proc.poll(),
                "sessions_at_kill": sorted(session_ids(live_runner)),
                "runner_count_at_kill": torch_op.runner_count(),
            }

        hooks.append(proj_module(blk, "attn.c_proj")
                     .register_forward_hook(kill_after_c_proj))

        # ---- the forward that must die --------------------------------------
        print("== forward with the session killed between c_proj and c_fc ==",
              flush=True)
        raised = None
        try:
            with torch.no_grad():
                model(ids, use_cache=False)
        except Exception as e:
            raised = e
        for h in hooks:
            h.remove()

        k = state["killed"] or {}
        rep["kill"] = k
        event("c_attn executed", state["executed"][:1],
              state["executed"][:1] == ["attn.c_attn"])
        event("attn.c_proj executed", state["executed"][:2],
              state["executed"][:2] == ["attn.c_attn", "attn.c_proj"])
        event("the two share the session that was killed",
              k.get("same_session_as_first_projection"),
              bool(k.get("same_session_as_first_projection")))
        event("killed the exact device pid", k.get("device_pid"),
              k.get("device_pid") is not None)
        event("local client process exited",
              f"exit={k.get('local_client_exit_code')}",
              k.get("local_client_exit_code") is not None)
        event("mlp.c_fc raised SessionInvalidatedError",
              type(raised).__name__ if raised else "NO EXCEPTION",
              isinstance(raised, SessionInvalidatedError))
        event("the exception propagated to the block caller",
              raised is not None, raised is not None)
        event("mlp.c_fc produced no output",
              state["executed"], "mlp.c_fc" not in state["executed"])
        event("mlp.c_proj never executed", state["executed"],
              "mlp.c_proj" not in state["executed"])
        after = sorted(session_ids(runner))
        event("no replacement session inside the failed forward",
              {"at_kill": k.get("sessions_at_kill"), "after": after},
              after == k.get("sessions_at_kill"))
        event("the dead runner was evicted from the cache",
              torch_op.runner_count(), torch_op.runner_count() == 0)

        # ---- the next independent forward may rebuild -----------------------
        print("== next independent forward ==", flush=True)
        state["executed"] = []
        hooks = [proj_module(blk, p).register_forward_hook(track(p))
                 for p in PROJ]
        try:
            with torch.no_grad():
                out = model(ids, use_cache=False)
            recovered, err = True, None
        except Exception as e:
            recovered, err, out = False, e, None
        for h in hooks:
            h.remove()
        event("the next independent forward completes", err, recovered)
        event("all four projections ran", state["executed"],
              state["executed"] == list(PROJ))
        new_runner = torch_op.device_runner()
        new_sessions = sorted(session_ids(new_runner))
        rep["recovery"] = {"sessions": new_sessions,
                           "runner_count": torch_op.runner_count()}
        event("exactly one new session for the rebuilt runner", new_sessions,
              len(new_sessions) == 1)
        sids = {proj_module(blk, p).last_route_evidence["session_id"]
                for p in PROJ}
        event("all four projections share that one session", sorted(sids),
              len(sids) == 1 and sorted(sids) == new_sessions)
        event("the rebuilt session is not the killed one", sorted(sids),
              k.get("session_id") not in sids)
        event("output is finite",
              None if out is None else bool(torch.isfinite(out.logits).all()),
              out is not None and bool(torch.isfinite(out.logits).all()))
    finally:
        torch_op.close_device_runner()

    rep["all_green"] = bool(ok)
    Path(args.out).write_text(json.dumps(rep, indent=2, default=str))
    print(f"\nreport -> {args.out}   all_green={ok}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
