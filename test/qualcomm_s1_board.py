"""S1: one real GPT-2 layer-0 ``mlp.c_fc`` through the custom op, on silicon.

Run:  python test/qualcomm_s1_board.py [--out report.json]

Target: **QCS8550, Hexagon v73 DSP/HVX**.

Everything here is real: the local GPT-2 weights, a real tokenized prompt, the
activation captured by a forward hook on the actual module, and torchao's own
``PerGroup(256)`` quantization of that weight. Nothing is synthesised to look
like the real thing.

Scope, stated so the result is not over-read: this is **one projection**. The
rest of GPT-2 stays on the PyTorch path. And the kernel running on the DSP is
the M5 hand-written C -- **Helion's compiler has not compiled anything to
Hexagon**; that is a separate project (Gap B in TORCH_INTEGRATION_PLAN.md).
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

from helion._compiler.qualcomm import activation_bridge as ab
from helion._compiler.qualcomm import device_runner as dr
from helion._compiler.qualcomm import pack_format as pf
from helion._compiler.qualcomm import q4_partial as q4m
from helion._compiler.qualcomm import q8_partial as q8m
from helion._compiler.qualcomm import qf32_envelope as qe
from helion._compiler.qualcomm import quantized_api as api
from helion._compiler.qualcomm import torch_module as tm
from helion._compiler.qualcomm import torch_op

PROMPT = ("The Hexagon DSP runs the quantized projection while PyTorch keeps "
          "the rest of the model, which is what mixed execution means.")
LAYER = 0
MODE_FOR = {api.LAYOUT_Q8: 16, api.LAYOUT_Q4: 17}
# the runner poisons the output buffer with 0xA5 before every invoke
POISON_I32 = -1515870811   # 0xA5A5A5A5 read as int32


# ------------------------------------------------------------- fixtures ----

def load_real_activation():
    """Real weights, real prompt, and the activation the module actually sees."""
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast

    model = GPT2LMHeadModel.from_pretrained("openai-community/gpt2").eval()
    tok = GPT2TokenizerFast.from_pretrained("openai-community/gpt2")
    ids = tok(PROMPT, return_tensors="pt").input_ids
    conv = model.transformer.h[LAYER].mlp.c_fc
    seen = {}

    def hook(_mod, args, _out):
        seen["x"] = args[0].detach().clone()

    h = conv.register_forward_hook(hook, with_kwargs=False)
    with torch.no_grad():
        model(ids)
    h.remove()
    return model, conv, ids, seen["x"]


def torchao_quantize_weight(w_kn: torch.Tensor, weight_dtype):
    """torchao's OWN PerGroup(256) product for this weight. Not a look-alike."""
    from torchao.quantization import (Int8DynamicActivationIntxWeightConfig,
                                      quantize_)
    from torchao.quantization.granularity import PerGroup
    from torchao.quantization.quant_primitives import MappingType

    k, n = w_kn.shape
    lin = torch.nn.Linear(k, n, bias=False)      # nn.Linear stores [N, K]
    with torch.no_grad():
        lin.weight.copy_(w_kn.t())
    holder = torch.nn.Sequential(lin)
    quantize_(holder, Int8DynamicActivationIntxWeightConfig(
        weight_dtype=weight_dtype, weight_granularity=PerGroup(pf.K_BLOCK),
        weight_mapping_type=MappingType.SYMMETRIC,
        act_mapping_type=MappingType.ASYMMETRIC))
    return holder, holder[0].weight


def reference_f64(q_s8, ascale, zp_s8, w_kn_i8, wscale_dn):
    """float64 from the integers. Shares no code with the production path."""
    q = q_s8.numpy().astype(np.float64)
    w = w_kn_i8.numpy().astype(np.float64)
    a = ascale.numpy().astype(np.float64)
    z = zp_s8.numpy().astype(np.float64)
    ws = wscale_dn.numpy().astype(np.float64)
    k, n = w.shape
    acc = np.zeros((q.shape[0], n), dtype=np.float64)
    for dd in range(k // pf.K_BLOCK):
        sl = slice(dd * pf.K_BLOCK, (dd + 1) * pf.K_BLOCK)
        acc += ((q[:, sl] - z[:, None]) @ w[sl, :]) * ws[dd]
    return acc * a[:, None]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/s1_report.json")
    ap.add_argument("--iters", type=int, default=20)
    args = ap.parse_args()
    rep: dict[str, object] = {"target": "QCS8550 Hexagon v73 DSP/HVX",
                              "scope": "one GPT-2 layer-0 mlp.c_fc; the kernel "
                                       "is M5 hand-written C, NOT Helion-compiled",
                              "asset": {}, "layouts": {}}
    ok = True

    def check(bucket, label, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        bucket.append({"case": label, "ok": bool(cond), "detail": str(detail)})
        print(f"   {label:44s} {'OK ' if cond else 'FAIL'} {detail}", flush=True)

    print("== real asset ==", flush=True)
    model, conv, ids, x = load_real_activation()
    b, s, kdim = x.shape
    flat = x.reshape(-1, kdim).contiguous()
    m = flat.shape[0]
    n = conv.weight.shape[1]
    rep["asset"] = {
        "prompt_chars": len(PROMPT), "batch": int(b), "sequence": int(s),
        "M": int(m), "K": int(kdim), "N": int(n),
        "module": f"transformer.h.{LAYER}.mlp.c_fc",
        "module_type": type(conv).__name__,
        "weight_shape_stored": list(conv.weight.shape),
        "bias_shape": list(conv.bias.shape),
    }
    print(f"   {rep['asset']['module']} {type(conv).__name__} "
          f"weight{tuple(conv.weight.shape)} batch={b} seq={s} "
          f"M={m} K={kdim} N={n}", flush=True)
    assert (kdim, n) == (768, 3072), "not the c_fc shape"
    assert tuple(conv.weight.shape) == (768, 3072), "Conv1D must stay [K, N]"

    # one shared runner for the whole run: the op uses the process runner, so
    # injecting it here keeps the session (and the resident weight) alive across
    # every path and every layout
    runner = dr.HexagonDeviceRunner()
    torch_op.set_device_runner(runner)
    try:
        for layout, lname in ((api.LAYOUT_Q8, "Q8"), (api.LAYOUT_Q4, "Q4")):
            print(f"\n== {lname} ==", flush=True)
            L: dict[str, object] = {"checks": [], "evidence": {}, "perf_us": {},
                                    "negatives": []}
            rep["layouts"][lname] = L
            chk = L["checks"]

            # ---- weight: torchao's real product, transposed once -----------
            wdtype = torch.int8 if layout == api.LAYOUT_Q8 else torch.int4
            w_kn_f = tm.weight_kn(conv)                 # Conv1D: no transpose
            t0 = time.perf_counter()
            ao_mod, w_ao = torchao_quantize_weight(w_kn_f, wdtype)
            q_kn, s_dn = tm.from_torchao_intx_tensor(w_ao)
            probes = tm.torchao_orientation_probes(w_ao, q_kn, s_dn)
            L["orientation_probes"] = probes
            for p in probes:
                check(chk, f"orientation {p['probe']} (k={p['k']},n={p['n']})",
                      p["q_match"] and p["scale_match"],
                      f"q={p['blob_q[k,n]']} scale={p['blob_scale[d,n]']:.3e}")
            handle = api.prepare_hexagon_weight(q_kn, s_dn, layout=layout)
            L["perf_us"]["prepare_pack"] = (time.perf_counter() - t0) * 1e6
            hid = torch_op.REGISTRY.register(handle)
            entry = torch_op.REGISTRY.entry(hid)
            L["handle_id"] = hid
            L["correction_sha256"] = entry.correction_sha256
            L["registry_identity"] = entry.identity

            # ---- activation: torchao's own per-token asymmetric int8 -------
            q_act, a_scale, a_zp = tm.quantize_activation_torchao(flat)
            zpn = a_zp.numpy()
            L["activation_zero_point"] = {
                "min": int(zpn.min()), "max": int(zpn.max()),
                "mean": float(zpn.mean()), "all_zero": bool((zpn == 0).all()),
                "nonzero_rows": int((zpn != 0).sum()), "rows": int(zpn.size)}
            print(f"   activation zp: min={zpn.min()} max={zpn.max()} "
                  f"nonzero {int((zpn != 0).sum())}/{zpn.size} "
                  f"(all_zero={bool((zpn == 0).all())})", flush=True)

            # ---- the five paths -------------------------------------------
            ref = reference_f64(q_act, a_scale, a_zp, q_kn, s_dn)
            with torch.no_grad():
                ao_out = ao_mod(flat)                    # torchao CPU reference

            def run(execution, path):
                return torch.ops.helion_hexagon.quantized_linear(
                    q_act, a_scale, a_zp, hid, n, execution, path)

            t0 = time.perf_counter()
            host = run("host", "auto")
            L["perf_us"]["host_path_total"] = (time.perf_counter() - t0) * 1e6
            dev_slow = run("device", "slow")
            ev_slow = dict(entry.last_evidence)
            dev_fake = run("device", "fast_fake")
            ev_fake = dict(entry.last_evidence)
            t0 = time.perf_counter()
            dev_hvx = run("device", "fast")
            L["perf_us"]["custom_op_total_device_fast"] = (
                time.perf_counter() - t0) * 1e6
            ev_hvx = dict(entry.last_evidence)
            L["evidence"] = {"slow": ev_slow, "fast_fake": ev_fake, "fast": ev_hvx}

            # ---- criteria ---------------------------------------------------
            u8, zp_u8 = ab.to_uint8(q_act, a_zp)
            partial = (q4m.reference_partial(u8.numpy(), q_kn.numpy())
                       if layout == api.LAYOUT_Q4
                       else q8m.reference_partial(u8.numpy(), q_kn.numpy()))
            sumw = pf.sumw_for(q_kn).numpy()
            B_corr = ab.error_bound(partial, s_dn.numpy(), sumw,
                                    a_scale.numpy(), zp_u8.numpy(), ref)
            r_host = ab.bound_report(host.numpy(), ref, B_corr)
            L["host_vs_reference"] = r_host
            check(chk, "host bridge vs f64 reference (correction bound)",
                  r_host["within_bound"],
                  f"max |err|/B={r_host['max']:.4f} p99={r_host['p99']:.4f}")

            bitexact = bool(torch.equal(dev_slow, host))
            check(chk, "device scalar vs host bridge (BIT-EXACT)", bitexact,
                  "" if bitexact else
                  f"max|diff|={float((dev_slow - host).abs().max()):.3e}")
            if not bitexact:
                print("   STOPPING: device scalar must equal the host bridge "
                      "bit for bit; convict this before going further",
                      flush=True)

            check(chk, "fast_fake vs scalar (BIT-EXACT)",
                  bool(torch.equal(dev_fake, dev_slow)))

            v = qe.envelope_verdict(dev_hvx.numpy(), dev_slow.numpy(), partial,
                                    s_dn.numpy(), a_scale.numpy())
            L["hvx_vs_scalar_envelope"] = {"max_ratio": v["max_ratio"],
                                           "passes": bool(v["passes"])}
            check(chk, "HVX vs scalar (V73_QF32_EPILOGUE)", v["passes"],
                  f"max_ratio={v['max_ratio']:.3e}")

            # HVX vs the torchao-grade reference: BOTH bounds, summed. Picking
            # whichever is wider would let one path's slack excuse the other's
            # error; the triangle inequality is what actually applies here.
            B_env = qe.envelope_bound(partial, s_dn.numpy(), a_scale.numpy(),
                                      dev_slow.numpy())
            B_comb = B_env + B_corr
            r_comb = ab.bound_report(dev_hvx.numpy(), ref, B_comb)
            L["hvx_vs_reference_combined"] = r_comb
            check(chk, "HVX vs f64 reference (envelope + correction)",
                  r_comb["within_bound"],
                  f"max |err|/(B_env+B_corr)={r_comb['max']:.4f}")

            # ---- bias, added exactly once, in PyTorch ----------------------
            t0 = time.perf_counter()
            out_full = (dev_hvx + conv.bias.detach()).reshape(b, s, n)
            L["perf_us"]["bias"] = (time.perf_counter() - t0) * 1e6
            ref_full = ref + conv.bias.detach().numpy()[None, :]
            r_bias = ab.bound_report(
                out_full.reshape(m, n).numpy(), ref_full, B_comb)
            L["with_bias_vs_reference"] = r_bias
            check(chk, "c_fc output WITH bias vs reference",
                  r_bias["within_bound"], f"max={r_bias['max']:.4f}")
            check(chk, "output shape/dtype/contiguity",
                  tuple(out_full.shape) == (b, s, n)
                  and out_full.dtype == torch.float32
                  and out_full.is_contiguous(),
                  f"{tuple(out_full.shape)} {out_full.dtype}")
            check(chk, "no NaN/Inf anywhere",
                  bool(torch.isfinite(out_full).all()))

            # torchao module output, as an end-to-end sanity anchor
            ao_err = float((ao_out - torch.from_numpy(ref).float()).abs().max())
            L["torchao_module_vs_f64_reference_max_abs"] = ao_err
            print(f"   torchao module vs f64 reference: max_abs={ao_err:.3e} "
                  f"(both are 'the reference'; they must agree)", flush=True)

            # ---- route evidence --------------------------------------------
            want_mode = MODE_FOR[layout]
            for pname, ev in (("slow", ev_slow), ("fast_fake", ev_fake),
                              ("fast", ev_hvx)):
                check(chk, f"evidence[{pname}] execution=device",
                      ev.get("execution") == "device", ev.get("execution"))
                check(chk, f"evidence[{pname}] requested==selected path",
                      ev.get("requested_path") == pname
                      and ev.get("selected_path") == pname,
                      f"req={ev.get('requested_path')} sel={ev.get('selected_path')}")
                check(chk, f"evidence[{pname}] mode=={want_mode}",
                      ev.get("mode") == want_mode
                      and ev.get("executed_mode") == want_mode,
                      f"mode={ev.get('mode')} exec={ev.get('executed_mode')}")
                # The counter tail is written by the FUSED HVX adapter only.
                # On the scalar paths it reads back as the runner's 0xA5A5A5A5
                # poison (-1515870811), i.e. "never written" -- which must be
                # reported as such, not asserted to be zero and not mistaken for
                # a measurement.
                ddr = ev.get("partial_ddr_bytes")
                unwritten = ddr == POISON_I32
                L.setdefault("counters", {})[pname] = {
                    "partial_ddr_bytes": ddr, "unwritten_poison": unwritten}
                check(chk, f"evidence[{pname}] rpc==1",
                      ev.get("rpc_count") == 1, f"rpc={ev.get('rpc_count')}")
                if pname == "fast":
                    check(chk, "evidence[fast] partial_ddr_bytes==0",
                          ddr == 0, f"ddr={ddr}")
                else:
                    check(chk, f"evidence[{pname}] counters not written "
                               f"(poison, as expected on a scalar path)",
                          unwritten or ddr == 0, f"ddr={ddr}")
                check(chk, f"evidence[{pname}] identity matches the registry",
                      ev.get("handle_id") == hid
                      and ev.get("correction_sha256") == entry.correction_sha256
                      and ev.get("registry_identity") == entry.identity)
                check(chk, f"evidence[{pname}] has session/request id",
                      ev.get("session_id") and ev.get("request_id") is not None,
                      f"{ev.get('session_id')}/{ev.get('request_id')}")
            check(chk, "fallback lanes reported",
                  ev_hvx.get("fallback_lanes") is not None,
                  f"{ev_hvx.get('fallback_lanes')}")
            # Each path is a different BUILD, hence a different session, and the
            # resident weight cache is per session -- so switching paths
            # re-uploads by design. The claim worth checking is that a repeat
            # call on the SAME path uploads nothing.
            run("device", "fast")
            ev_repeat = dict(entry.last_evidence)
            L["evidence"]["fast_repeat"] = ev_repeat
            check(chk, "repeat call on the same path uploads 0 B",
                  ev_repeat.get("device_weight_upload_bytes") == 0,
                  f"first={ev_hvx.get('device_weight_upload_bytes')} B "
                  f"repeat={ev_repeat.get('device_weight_upload_bytes')} B")
            check(chk, "repeat call reports a device weight cache hit",
                  ev_repeat.get("device_weight_resident_hit") is True,
                  f"{ev_repeat.get('device_weight_resident_hit')}")

            # ---- negative controls -----------------------------------------
            print(f"   -- negatives ({lname}) --", flush=True)
            neg = L["negatives"]

            def negative(label, detects, premise=True, premise_note="",
                         expect_exc=()):
                """``detects()`` returns True if the defect was CAUGHT.

                Only the exception types in ``expect_exc`` count as detection.
                "Any exception means it worked" is how the first run of this
                file passed the tampered-weight control on a TypeError raised by
                the control's OWN bad call -- it tested nothing and said OK.

                ``premise`` is asserted first, for the same reason: a control on
                a corpus that cannot express the defect reports success while
                testing nothing.
                """
                nonlocal ok
                if not premise:
                    neg.append({"case": label, "ok": False,
                                "detail": f"PREMISE FAILED: {premise_note}"})
                    ok = False
                    print(f"      {label:40s} PREMISE FAILED {premise_note}",
                          flush=True)
                    return
                try:
                    caught = bool(detects())
                    detail = "returned True" if caught else "NOT DETECTED"
                except Exception as e:
                    if isinstance(e, tuple(expect_exc)) and expect_exc:
                        caught, detail = True, type(e).__name__
                    else:
                        caught = False
                        detail = (f"UNEXPECTED {type(e).__name__}: {str(e)[:60]} "
                                  f"-- the control itself failed")
                neg.append({"case": label, "ok": caught, "detail": detail})
                ok &= caught
                print(f"      {label:40s} {'OK ' if caught else 'FAIL'} {detail}",
                      flush=True)

            corr_mag = float(entry.correction.abs().max())
            bias_mag = float(conv.bias.detach().abs().max())
            raw_dev = api.hexagon_quantized_matmul(
                u8, a_scale, handle, execution="device", path="fast",
                _device_runner=torch_op.device_runner())

            negative("correction disabled is detected",
                     lambda: not ab.bound_report(
                         raw_dev.numpy(), ref, B_comb)["within_bound"],
                     premise=corr_mag > 1e-6,
                     premise_note=f"|corr|max={corr_mag:.3e} is too small to matter")

            negative("correction sign flipped is detected",
                     lambda: not ab.bound_report(
                         (raw_dev + torch.outer(a_scale * zp_u8.float(),
                                                entry.correction)).numpy(),
                         ref, B_comb)["within_bound"],
                     premise=corr_mag > 1e-6,
                     premise_note=f"|corr|max={corr_mag:.3e}")

            other_mode = MODE_FOR[api.LAYOUT_Q4 if layout == api.LAYOUT_Q8
                                  else api.LAYOUT_Q8]

            def wrong_mode_refused():
                """This layout's blob, dispatched under the OTHER layout's mode.

                The DSP's own validator must reject it -- the blob carries its
                layout id and the kernel reads it rather than inferring it.
                """
                from helion._compiler.qualcomm import routing as rt

                forced = rt.RouteDecision(
                    rt.Path.FAST, "S1 negative: forced mode mismatch",
                    mode=other_mode, layout_id=layout,
                    numerics_status=rt.NUMERICS_FOR_LAYOUT[layout])
                torch_op.device_runner()(
                    u8.numpy(), handle, a_scale.numpy(), forced)
                return False        # returning at all means it was accepted

            negative(f"Q{'8' if layout == api.LAYOUT_Q8 else '4'} blob under "
                     f"mode {other_mode} is refused", wrong_mode_refused,
                     expect_exc=(dr.DeviceRunnerError,))

            def wrong_n_refused():
                torch.ops.helion_hexagon.quantized_linear(
                    q_act, a_scale, a_zp, hid, n // 2, "device", "fast")
                return False

            negative("wrong N is refused", wrong_n_refused,
                     expect_exc=(torch_op.RouteContractError,))

            def cleared_registry_refused():
                torch_op.REGISTRY.forget(hid)
                try:
                    torch.ops.helion_hexagon.quantized_linear(
                        q_act, a_scale, a_zp, hid, n, "device", "fast")
                    return False
                finally:
                    torch_op.REGISTRY.register(handle)

            negative("cleared registry without rebuild is refused",
                     cleared_registry_refused,
                     expect_exc=(torch_op.HandleRegistryError,))

            negative("bias added twice is detected",
                     lambda: not ab.bound_report(
                         (dev_hvx + conv.bias.detach()
                          + conv.bias.detach()).numpy(),
                         ref_full, B_comb)["within_bound"],
                     premise=bias_mag > 1e-6,
                     premise_note=f"|bias|max={bias_mag:.3e}")

            negative("bias omitted is detected",
                     lambda: not ab.bound_report(
                         dev_hvx.numpy(), ref_full, B_comb)["within_bound"],
                     premise=bias_mag > 1e-6,
                     premise_note=f"|bias|max={bias_mag:.3e}")

            def tampered_weight_cannot_claim_the_id():
                """Flip one packed byte; the identity must move with the bytes.

                The blob stays structurally valid -- the packed body is not
                checksummed -- so the validator accepts it. What must NOT happen
                is the modified weight wearing the original's id, or the old id
                resolving to the modified bytes.
                """
                blob = bytearray(handle.blob)
                off = pf.blob_geometry(handle.layout_id, handle.k,
                                       handle.n).packed_off
                before = blob[off]
                blob[off] ^= 0xFF
                assert blob[off] != before, "the tamper changed nothing"
                fake = api.load_packed_weight(bytes(blob), k=handle.k,
                                              n=handle.n, layout=handle.layout_id)
                moved = fake.cache_id != handle.cache_id
                old_id_still_original = (
                    torch_op.REGISTRY.entry(hid).handle.blob == handle.blob)
                torch_op.REGISTRY.forget(fake.cache_id)
                return moved and old_id_still_original

            negative("modified packed weight cannot claim the old id",
                     tampered_weight_cannot_claim_the_id)

            # ---- perf buckets (reported, not gated) -------------------------
            warm, corr_us = [], []
            for _ in range(3):
                run("device", "fast")
            for _ in range(args.iters):
                t0 = time.perf_counter()
                run("device", "fast")
                warm.append((time.perf_counter() - t0) * 1e6)
            for _ in range(args.iters):
                t0 = time.perf_counter()
                ab.apply_correction(raw_dev, a_scale, zp_u8, entry.correction)
                corr_us.append((time.perf_counter() - t0) * 1e6)
            ao_us = []
            with torch.no_grad():
                for _ in range(5):
                    ao_mod(flat)
                for _ in range(args.iters):
                    t0 = time.perf_counter()
                    ao_mod(flat)
                    ao_us.append((time.perf_counter() - t0) * 1e6)
            L["perf_us"].update({
                "warm_custom_op_median": statistics.median(warm),
                "host_correction_median": statistics.median(corr_us),
                "torchao_cpu_reference_median": statistics.median(ao_us),
                "device_invoke_median": ev_hvx.get("invoke_us"),
            })
            print(f"   perf: prepare/pack {L['perf_us']['prepare_pack']:.0f} us | "
                  f"warm op {statistics.median(warm):.0f} us | "
                  f"invoke {ev_hvx.get('invoke_us')} us | "
                  f"correction {statistics.median(corr_us):.0f} us | "
                  f"bias {L['perf_us']['bias']:.0f} us | "
                  f"torchao cpu {statistics.median(ao_us):.0f} us", flush=True)
    finally:
        torch_op.close_device_runner()

    rep["all_green"] = bool(ok)
    Path(args.out).write_text(json.dumps(rep, indent=2, default=str))
    print(f"\nreport -> {args.out}   all_green={ok}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
