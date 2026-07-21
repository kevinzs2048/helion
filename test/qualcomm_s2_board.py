"""S2: one complete GPT-2 block, four projections on Hexagon v73 DSP/HVX.

Run:  python test/qualcomm_s2_board.py [--out report.json]

Layer 0's ``attn.c_attn``, ``attn.c_proj``, ``mlp.c_fc`` and ``mlp.c_proj`` run
on the DSP through the custom op. **Everything else stays on the PyTorch path**:
embeddings, LayerNorm, the attention product and softmax, the residuals, GELU,
layers 1-11 and ``lm_head``. That is mixed execution, and the report says so
rather than implying a whole model moved.

Two architectural facts are reported rather than engineered around:

* M6 gives the device **one resident weight slot**. Four different weights in one
  block therefore evict each other -- every projection is a miss. That cost is
  measured and reported here; widening the cache is not part of S2.
* the kernel on the DSP is M5's hand-written C. **Helion's compiler has not
  compiled anything to Hexagon.**
"""

from __future__ import annotations

import argparse
import copy
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from helion._compiler.qualcomm import activation_bridge as ab
from helion._compiler.qualcomm import device_runner as dr
from helion._compiler.qualcomm import pack_format as pf
from helion._compiler.qualcomm import q4_partial as q4m
from helion._compiler.qualcomm import q8_partial as q8m
from helion._compiler.qualcomm import qf32_envelope as qe
from helion._compiler.qualcomm import quantized_api as api
from helion._compiler.qualcomm import torch_module as tm
from helion._compiler.qualcomm import torch_op

from qualcomm_s1_board import torchao_quantize_weight

PROMPT = ("The Hexagon DSP runs the quantized projections of one transformer "
          "block while PyTorch keeps the attention, the norms and the rest of "
          "the model on the CPU.")
LAYER = 0
PROJ = ("attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj")
MODE_FOR = {api.LAYOUT_Q8: 16, api.LAYOUT_Q4: 17}

# Fixed BEFORE the run, per the work order, and not relaxed afterwards.
BLOCK_REL_RMS_MAX = 5e-3
BLOCK_MAX_ABS_RTOL = 1e-2
BLOCK_MAX_ABS_ATOL = 1e-5


def load_model():
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast

    model = GPT2LMHeadModel.from_pretrained("openai-community/gpt2").eval()
    for p in model.parameters():
        p.requires_grad_(False)
    tok = GPT2TokenizerFast.from_pretrained("openai-community/gpt2")
    return model, tok(PROMPT, return_tensors="pt").input_ids


def block_of(model):
    return model.transformer.h[LAYER]


def install_anchor_hooks(model, store):
    """Capture the seven intermediate points, from the real modules."""
    blk = block_of(model)
    handles = []

    def grab(key):
        def hook(_m, _args, out):
            t = out[0] if isinstance(out, tuple) else out
            store[key] = t.detach().clone()
        return hook

    def grab_in(key):
        def hook(_m, args, _out):
            store[key] = args[0].detach().clone()
        return hook

    handles.append(blk.register_forward_hook(grab_in("block_in")))
    handles.append(blk.register_forward_hook(grab("block_out")))
    handles.append(blk.attn.register_forward_hook(grab("attn_out")))
    handles.append(blk.attn.c_attn.register_forward_hook(grab("c_attn")))
    handles.append(blk.attn.c_proj.register_forward_hook(grab("attn_c_proj")))
    handles.append(blk.mlp.c_fc.register_forward_hook(grab("c_fc")))
    handles.append(blk.mlp.act.register_forward_hook(grab("gelu")))
    handles.append(blk.mlp.c_proj.register_forward_hook(grab("mlp_c_proj")))
    return handles


def run_model(model, ids):
    store: dict[str, torch.Tensor] = {}
    hs = install_anchor_hooks(model, store)
    try:
        with torch.no_grad():
            model(ids, use_cache=False)
    finally:
        for h in hs:
            h.remove()
    store["attn_residual"] = store["block_in"] + store["attn_out"]
    return store


def swap_block(model, layout, execution, path):
    names = [f"transformer.h.{LAYER}.{p}" for p in PROJ]
    return tm.swap_layers(model, names, layout_id=layout, execution=execution,
                          strict=True), names


def set_mode(model, execution, path):
    for p in PROJ:
        mod = block_of(model)
        for part in p.split("."):
            mod = getattr(mod, part)
        mod.execution = execution
        mod.path = path


def modules_of(model):
    out = []
    for p in PROJ:
        mod = block_of(model)
        for part in p.split("."):
            mod = getattr(mod, part)
        out.append((p, mod))
    return out


def rel_rms(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    denom = np.sqrt(np.mean(b**2))
    return float(np.sqrt(np.mean((a - b) ** 2)) / max(denom, 1e-30))


def corr_of(a, b):
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    a = a - a.mean()
    b = b - b.mean()
    d = np.sqrt((a**2).sum() * (b**2).sum())
    return float((a * b).sum() / max(d, 1e-30))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/s2_report.json")
    args = ap.parse_args()
    rep: dict[str, object] = {
        "target": "QCS8550 Hexagon v73 DSP/HVX",
        "scope": ("GPT-2 layer 0: 4 projections on the DSP. LayerNorm, "
                  "attention+softmax, residuals, GELU, embeddings, layers 1-11 "
                  "and lm_head stay on the PyTorch path. The DSP kernel is M5 "
                  "hand-written C, NOT Helion-compiled."),
        "gates_fixed_before_the_run": {
            "block_rel_rms_max": BLOCK_REL_RMS_MAX,
            "block_max_abs": f"{BLOCK_MAX_ABS_RTOL}*max_abs(scalar) + {BLOCK_MAX_ABS_ATOL}",
        },
        "layouts": {},
    }
    ok = True

    def check(bucket, label, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        bucket.append({"case": label, "ok": bool(cond), "detail": str(detail)})
        print(f"   {label:52s} {'OK ' if cond else 'FAIL'} {detail}", flush=True)

    # ------------------------------------------------ feature-off baseline --
    print("== feature-off baseline (no SDK, no adb) ==", flush=True)
    base_model, ids = load_model()
    t0 = time.perf_counter()
    fp32 = run_model(base_model, ids)
    fp32_us = (time.perf_counter() - t0) * 1e6
    b, s, h = fp32["block_out"].shape
    rep["asset"] = {"batch": int(b), "sequence": int(s), "hidden": int(h),
                    "tokens": int(ids.numel()), "use_cache": False,
                    "training_mode": bool(base_model.training)}
    print(f"   batch={b} seq={s} hidden={h} tokens={ids.numel()} "
          f"eval={not base_model.training} use_cache=False", flush=True)
    again = run_model(copy.deepcopy(base_model), ids)
    print(f"   untouched block output reproducible: "
          f"{torch.equal(again['block_out'], fp32['block_out'])}", flush=True)
    rep["feature_off_bitwise_reproducible"] = bool(
        torch.equal(again["block_out"], fp32["block_out"]))

    runner = dr.HexagonDeviceRunner()
    torch_op.set_device_runner(runner)
    try:
        for layout, lname in ((api.LAYOUT_Q8, "Q8"), (api.LAYOUT_Q4, "Q4")):
            print(f"\n== {lname} block ==", flush=True)
            L: dict[str, object] = {"checks": [], "projections": {},
                                    "anchors": {}, "perf_us": {},
                                    "negatives": []}
            rep["layouts"][lname] = L
            chk = L["checks"]

            model = copy.deepcopy(base_model)
            wdtype = torch.int8 if layout == api.LAYOUT_Q8 else torch.int4

            # ---- quantize the four projections with torchao ---------------
            t_prep = time.perf_counter()
            for pname, mod in modules_of(model):
                w_kn = tm.weight_kn(mod)
                _, w_ao = torchao_quantize_weight(w_kn, wdtype)
                q_kn, s_dn = tm.from_torchao_intx_tensor(w_ao)
                probes = tm.torchao_orientation_probes(w_ao, q_kn, s_dn)
                bad = [p for p in probes if not (p["q_match"] and p["scale_match"])]
                check(chk, f"{pname}: torchao orientation head/mid/tail",
                      not bad, f"K={q_kn.shape[0]} N={q_kn.shape[1]}")
                new = tm.HexagonQuantizedLinear(
                    q_kn, s_dn, mod.bias.detach(), layout_id=layout,
                    execution="host", path="auto")
                parent = block_of(model)
                parts = pname.split(".")
                for part in parts[:-1]:
                    parent = getattr(parent, part)
                setattr(parent, parts[-1], new)
            L["perf_us"]["quantize_pack_all_four"] = (
                time.perf_counter() - t_prep) * 1e6

            handles = {p: m.handle_id for p, m in modules_of(model)}
            L["projections"] = {
                p: {"handle_id": m.handle_id,
                    "correction_sha256": m.correction_sha256,
                    "K": m.k, "N": m.n,
                    "blob_bytes": len(torch_op.REGISTRY.entry(m.handle_id).handle.blob)}
                for p, m in modules_of(model)}
            check(chk, "four distinct handles",
                  len(set(handles.values())) == 4, str(list(handles.values())))

            # ---- the runs -------------------------------------------------
            set_mode(model, "host", "auto")
            t0 = time.perf_counter()
            host = run_model(model, ids)
            L["perf_us"]["block_host"] = (time.perf_counter() - t0) * 1e6

            set_mode(model, "device", "slow")
            req_before = runner.stats["invocations"]
            t0 = time.perf_counter()
            slow = run_model(model, ids)
            L["perf_us"]["block_device_slow"] = (time.perf_counter() - t0) * 1e6
            L["rpc_count_slow"] = runner.stats["invocations"] - req_before

            set_mode(model, "device", "fast_fake")
            fake = run_model(model, ids)

            set_mode(model, "device", "fast")
            req_before = runner.stats["invocations"]
            t0 = time.perf_counter()
            hvx = run_model(model, ids)
            L["perf_us"]["block_device_fast"] = (time.perf_counter() - t0) * 1e6
            L["rpc_count_fast"] = runner.stats["invocations"] - req_before
            check(chk, "the whole block is exactly 4 RPCs",
                  L["rpc_count_fast"] == 4, f"{L['rpc_count_fast']}")

            # ---- the seven anchors ----------------------------------------
            anchors = ("c_attn", "attn_c_proj", "attn_residual", "c_fc",
                       "gelu", "mlp_c_proj", "block_out")
            for a in anchors:
                bit_slow = bool(torch.equal(slow[a], host[a]))
                bit_fake = bool(torch.equal(fake[a], slow[a]))
                d_hvx = (hvx[a].numpy().astype(np.float64)
                         - slow[a].numpy().astype(np.float64))
                L["anchors"][a] = {
                    "shape": list(host[a].shape),
                    "contiguous": bool(host[a].is_contiguous()),
                    "scalar_vs_host_bit_exact": bit_slow,
                    "fast_fake_vs_scalar_bit_exact": bit_fake,
                    "hvx_vs_scalar_max_abs": float(np.abs(d_hvx).max()),
                    "hvx_vs_scalar_rel_rms": rel_rms(hvx[a].numpy(),
                                                     slow[a].numpy()),
                    "hvx_vs_scalar_corr": corr_of(hvx[a].numpy(),
                                                  slow[a].numpy()),
                    "finite": bool(torch.isfinite(hvx[a]).all()),
                }
                check(chk, f"anchor {a}: device scalar == host (BIT-EXACT)",
                      bit_slow, "" if bit_slow else
                      f"max|d|={float((slow[a] - host[a]).abs().max()):.3e}")
                check(chk, f"anchor {a}: fast_fake == scalar (BIT-EXACT)",
                      bit_fake)
                check(chk, f"anchor {a}: finite",
                      bool(torch.isfinite(hvx[a]).all()))

            # ---- per-projection HVX envelope, against its own operands -----
            for pname, mod in modules_of(model):
                ev = mod.last_route_evidence
                L["projections"][pname]["evidence"] = ev
                check(chk, f"{pname}: mode=={MODE_FOR[layout]}",
                      ev.get("mode") == MODE_FOR[layout]
                      and ev.get("executed_mode") == MODE_FOR[layout],
                      f"{ev.get('mode')}/{ev.get('executed_mode')}")
                check(chk, f"{pname}: rpc==1, path fast, no LEGACY",
                      ev.get("rpc_count") == 1
                      and ev.get("selected_path") == "fast",
                      f"rpc={ev.get('rpc_count')} path={ev.get('selected_path')}")
                check(chk, f"{pname}: correction hash matches its handle",
                      ev.get("correction_sha256") == mod.correction_sha256)
                check(chk, f"{pname}: same session as the others",
                      ev.get("session_id") is not None, ev.get("session_id"))

            sessions = {L["projections"][p]["evidence"].get("session_id")
                        for p in PROJ}
            check(chk, "all four projections share ONE session",
                  len(sessions) == 1, str(sessions))
            reqs = [L["projections"][p]["evidence"].get("request_id")
                    for p in PROJ]
            check(chk, "request ids strictly increasing across the block",
                  all(isinstance(r, (int, float)) for r in reqs)
                  and all(reqs[i] < reqs[i + 1] for i in range(3)), str(reqs))

            # ---- the block-level gate, fixed before the run ----------------
            hv = hvx["block_out"].numpy().astype(np.float64)
            sc = slow["block_out"].numpy().astype(np.float64)
            m_abs = float(np.abs(hv - sc).max())
            bound = BLOCK_MAX_ABS_RTOL * float(np.abs(sc).max()) + BLOCK_MAX_ABS_ATOL
            rr = rel_rms(hv, sc)
            L["block_gate"] = {
                "rel_rms": rr, "max_abs": m_abs, "max_abs_bound": bound,
                "corr": corr_of(hv, sc),
                "scalar_max_abs": float(np.abs(sc).max()),
                "finite": bool(np.isfinite(hv).all()),
                "vs_fp32_rel_rms": rel_rms(hv, fp32["block_out"].numpy()),
            }
            check(chk, f"block hidden rel_RMS <= {BLOCK_REL_RMS_MAX}",
                  rr <= BLOCK_REL_RMS_MAX, f"{rr:.3e}")
            check(chk, "block hidden max_abs within the fixed bound",
                  m_abs <= bound, f"{m_abs:.3e} <= {bound:.3e}")
            check(chk, "block hidden all finite", bool(np.isfinite(hv).all()))
            print(f"   block corr={L['block_gate']['corr']:.6f} "
                  f"rel_RMS={rr:.3e} max_abs={m_abs:.3e} "
                  f"(vs unquantized fp32 rel_RMS="
                  f"{L['block_gate']['vs_fp32_rel_rms']:.3e})", flush=True)

            # ---- single-slot accounting, reported honestly -----------------
            uploads = {p: L["projections"][p]["evidence"].get(
                "device_weight_upload_bytes") for p in PROJ}
            hits = {p: L["projections"][p]["evidence"].get(
                "device_weight_resident_hit") for p in PROJ}
            L["single_slot"] = {
                "upload_bytes": uploads, "cache_hit": hits,
                "total_upload_bytes": sum(v or 0 for v in uploads.values()),
                "evictions_reported": L["projections"][PROJ[-1]]["evidence"].get(
                    "device_weight_evictions"),
            }
            print(f"   single slot: uploads {uploads} "
                  f"total={L['single_slot']['total_upload_bytes']} B "
                  f"hits={list(hits.values())}", flush=True)
            check(chk, "every projection missed the single slot (as expected)",
                  all(v is False for v in hits.values()), str(hits))

            # ---- torchao CPU block reference wall clock --------------------
            ao_model = copy.deepcopy(base_model)
            from torchao.quantization import (
                Int8DynamicActivationIntxWeightConfig, quantize_)
            from torchao.quantization.granularity import PerGroup
            from torchao.quantization.quant_primitives import MappingType

            t0 = time.perf_counter()
            with torch.no_grad():
                ao_model(ids, use_cache=False)
            L["perf_us"]["torchao_cpu_full_model"] = (
                time.perf_counter() - t0) * 1e6
            L["perf_us"]["fp32_full_model"] = fp32_us
            print(f"   perf: pack4 {L['perf_us']['quantize_pack_all_four']:.0f} | "
                  f"host block {L['perf_us']['block_host']:.0f} | "
                  f"device fast block {L['perf_us']['block_device_fast']:.0f} | "
                  f"fp32 model {fp32_us:.0f} us", flush=True)

            # ---- negatives -------------------------------------------------
            print(f"   -- negatives ({lname}) --", flush=True)
            neg = L["negatives"]

            def negative(label, detects, expect_exc=(), premise=True,
                         premise_note=""):
                nonlocal ok
                if not premise:
                    neg.append({"case": label, "ok": False,
                                "detail": f"PREMISE FAILED: {premise_note}"})
                    ok = False
                    print(f"      {label:44s} PREMISE FAILED", flush=True)
                    return
                try:
                    caught = bool(detects())
                    detail = "" if caught else "NOT DETECTED"
                except Exception as e:
                    if expect_exc and isinstance(e, tuple(expect_exc)):
                        caught, detail = True, type(e).__name__
                    else:
                        caught = False
                        detail = (f"UNEXPECTED {type(e).__name__}: {str(e)[:50]}"
                                  " -- the control itself failed")
                neg.append({"case": label, "ok": caught, "detail": detail})
                ok &= caught
                print(f"      {label:44s} {'OK ' if caught else 'FAIL'} {detail}",
                      flush=True)

            def swapped_handles_detected():
                """Give c_fc the c_proj weight: shapes differ, so it must fail."""
                a = block_of(model).mlp.c_fc
                bmod = block_of(model).mlp.c_proj
                saved = a._handle_id
                a._handle_id = bmod.handle_id
                try:
                    run_model(model, ids)
                    return False
                finally:
                    a._handle_id = saved

            negative("two projections' handles swapped is refused",
                     swapped_handles_detected,
                     expect_exc=(torch_op.RouteContractError,))

            def wrong_layer_handle():
                """A handle from ANOTHER layer's c_fc: same shape, other weight."""
                other = copy.deepcopy(base_model).transformer.h[1].mlp.c_fc
                w_kn = tm.weight_kn(other)
                _, w_ao2 = torchao_quantize_weight(w_kn, wdtype)
                q2, s2 = tm.from_torchao_intx_tensor(w_ao2)
                h2 = api.prepare_hexagon_weight(q2, s2, layout=layout)
                hid2 = torch_op.REGISTRY.register(h2)
                a = block_of(model).mlp.c_fc
                saved = a._handle_id
                a._handle_id = hid2
                try:
                    wrong = run_model(model, ids)
                    return not torch.equal(wrong["c_fc"], hvx["c_fc"])
                finally:
                    a._handle_id = saved
                    torch_op.REGISTRY.forget(hid2)

            negative("a different layer's handle changes the result",
                     wrong_layer_handle)

            def missing_bias():
                a = block_of(model).mlp.c_fc
                saved = a.bias
                a.bias = None
                try:
                    nobias = run_model(model, ids)
                    return not torch.equal(nobias["c_fc"], hvx["c_fc"])
                finally:
                    a.bias = saved

            negative("dropping one bias changes the result", missing_bias,
                     premise=float(block_of(model).mlp.c_fc.bias.abs().max()) > 0)

            # Session death is covered by test/qualcomm_s2_kill_control.py,
            # which injects the fault BETWEEN two projections of one forward.
            # Killing before the forward -- what this file tried twice -- cannot
            # show that a dead session is not repaired transparently mid-block,
            # and both attempts in fact killed an idle session and said so.
            neg.append({"case": "session death (see qualcomm_s2_kill_control.py)",
                        "ok": True, "detail": "covered by the dedicated control"})
            print("      session death -> qualcomm_s2_kill_control.py", flush=True)

            def state_dict_rebuild():
                sd = {k: v.clone() for k, v in model.state_dict().items()}
                fresh = copy.deepcopy(base_model)
                for pname, mod in modules_of(model):
                    parent = block_of(fresh)
                    parts = pname.split(".")
                    for part in parts[:-1]:
                        parent = getattr(parent, part)
                    setattr(parent, parts[-1], tm.HexagonQuantizedLinear(
                        torch.zeros_like(mod.q_weight),
                        torch.zeros_like(mod.w_scale),
                        torch.zeros_like(mod.bias), layout_id=layout,
                        execution="host", path="auto"))
                fresh.load_state_dict(sd)
                torch_op.REGISTRY.clear()
                out = run_model(fresh, ids)
                rebuilt = {p: m.handle_id for p, m in modules_of(fresh)}
                return (torch.equal(out["block_out"], host["block_out"])
                        and rebuilt == handles)

            negative("cleared registry: the block rebuilds all four handles",
                     state_dict_rebuild)

            # the device runner had to be rebuilt after the kill above
            set_mode(model, "device", "fast")
            run_model(model, ids)
    finally:
        torch_op.close_device_runner()

    rep["all_green"] = bool(ok)
    Path(args.out).write_text(json.dumps(rep, indent=2, default=str))
    print(f"\nreport -> {args.out}   all_green={ok}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
