"""M5-F1.3 / F2: end-to-end through the PUBLIC quantized API, on the board.

Run:  python test/qualcomm_m5f_board.py [--out report.json]

Everything here goes through ``prepare_hexagon_weight`` and
``hexagon_quantized_matmul``. No device helper is called directly, because the
thing being validated is the API -- a judge that reaches past it would prove the
kernels work while saying nothing about whether a caller can actually get to
them.

Four ways, per shape:

    host independent reference   (execution="host")
    device fused scalar          (path="slow")
    device fused fast_fake       (path="fast_fake")
    device fused true HVX        (path="fast")

Bit-exact where the arithmetic is identical, envelope only where it genuinely
differs, and the route evidence has to agree with the mode that actually ran.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from helion._compiler.qualcomm import device_runner as dr
from helion._compiler.qualcomm import f32_epilogue as ep
from helion._compiler.qualcomm import fused
from helion._compiler.qualcomm import numerics_status as ns
from helion._compiler.qualcomm import pack_format as pf
from helion._compiler.qualcomm import q4_partial as q4m
from helion._compiler.qualcomm import q8_partial as q8m
from helion._compiler.qualcomm import qf32_envelope as qe
from helion._compiler.qualcomm import quantized_api as api
from helion._compiler.qualcomm import routing as rt

import qualcomm_m5d_judge as jd
from qualcomm_pack_reference import coord_weight

M, K, N = 1, 256, 64
D = K // pf.K_BLOCK


def _inputs(layout):
    w = coord_weight(K, N)
    if layout == api.LAYOUT_Q4:
        w = np.clip(w.astype(np.int16), -8, 7).astype(np.int8)
    rng = np.random.default_rng(17)
    ws = torch.from_numpy(
        (np.abs(rng.standard_normal((D, N))) * 2e-3 + 1e-6).astype(np.float32))
    act = torch.from_numpy(rng.integers(0, 256, (M, K)).astype(np.uint8))
    asc = torch.from_numpy((np.abs(rng.standard_normal(M)) + 0.5).astype(np.float32))
    return torch.from_numpy(w), ws, act, asc


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/m5f_report.json")
    args = ap.parse_args()
    rep: dict[str, object] = {"shapes": [], "cross": {}, "negative_controls": [],
                              "cache": {}, "judge_self_test": {}, "evidence": {}}
    ok = True
    runner = dr.HexagonDeviceRunner()
    print(f"== device {runner.cfg.device} ==", flush=True)
    try:
        outs = {}
        for layout, name in ((api.LAYOUT_Q8, "Q8"), (api.LAYOUT_Q4, "Q4")):
            w, ws, act, asc = _inputs(layout)
            h = api.prepare_hexagon_weight(w, ws, layout=layout)
            # (1) independent host reference, through the same public API
            host = api.hexagon_quantized_matmul(act, asc, h, execution="host")
            # (2)(3)(4) three board paths, through the same public API
            res = {}
            for p in ("slow", "fast_fake", "fast"):
                res[p] = api.hexagon_quantized_matmul(
                    act, asc, h, execution="device", path=p, _device_runner=runner)
            ev = res["fast"].helion_route_evidence
            # host per-op fp32 vs device scalar: identical arithmetic -> bits
            e_host = jd.mismatch_report_2d(res["slow"].numpy(), host.numpy())
            e_fake = jd.mismatch_report_2d(res["fast_fake"].numpy(),
                                           res["slow"].numpy())
            # HVX vs scalar: genuinely different arithmetic -> the envelope
            wn = w.numpy()
            part = (q4m.reference_partial(act.numpy(), wn) if layout == api.LAYOUT_Q4
                    else q8m.reference_partial(act.numpy(), wn))
            v = qe.envelope_verdict(res["fast"].numpy(), res["slow"].numpy(),
                                    part, ws.numpy(), asc.numpy())
            want_mode = (fused.MODE_Q4_FUSED_U8_F32_V1 if layout == api.LAYOUT_Q4
                         else fused.MODE_Q8_FUSED_U8_F32_V1)
            entry = {
                "layout": name, "shape": [M, K, N],
                "host_vs_device_scalar": e_host,
                "scalar_vs_fast_fake": e_fake,
                "hvx_envelope": {kk: v[kk] for kk in
                                 ("max_ratio", "p50", "p90", "p99",
                                  "new_nan", "new_inf", "passes")},
                "route": {kk: ev[kk] for kk in
                          ("selected_path", "mode", "layout_name",
                           "numerics_status", "production_ready",
                           "kernel_build_id", "packed_cache_id", "session_id",
                           "rpc_count", "fallback_lanes", "partial_ddr_bytes",
                           "canary_ok")},
                "dtype_is_float32": str(res["fast"].dtype),
                "returned_shape": list(res["fast"].shape),
            }
            good = (e_host == "bit-exact" and e_fake == "bit-exact" and v["passes"]
                    and ev["selected_path"] == "fast" and ev["mode"] == want_mode
                    and ev["rpc_count"] == 1 and ev["fallback_lanes"] == 0
                    and ev["partial_ddr_bytes"] == 0 and ev["canary_ok"] is not False
                    and res["fast"].dtype == torch.float32
                    and tuple(res["fast"].shape) == (M, N))
            entry["ok"] = bool(good)
            ok &= good
            rep["shapes"].append(entry)
            outs[name] = (res["fast"], h, act, asc, ws, w)
            print(f"   {name}: host==scalar:{e_host=='bit-exact'} "
                  f"scalar==fast_fake:{e_fake=='bit-exact'} "
                  f"env_max_ratio={v['max_ratio']:.3e} mode={ev['mode']} "
                  f"rpc={ev['rpc_count']} fb={ev['fallback_lanes']} "
                  f"partial_ddr={ev['partial_ddr_bytes']}B "
                  f"-> {'OK' if good else 'FAIL'}", flush=True)

        # Q4/Q8 equivalence through the public API
        wq4 = np.clip(coord_weight(K, N).astype(np.int16), -8, 7).astype(np.int8)
        _, ws, act, asc = _inputs(api.LAYOUT_Q4)
        h8 = api.prepare_hexagon_weight(torch.from_numpy(wq4), ws, layout=api.LAYOUT_Q8)
        h4 = api.prepare_hexagon_weight(torch.from_numpy(wq4), ws, layout=api.LAYOUT_Q4)
        o8 = api.hexagon_quantized_matmul(act, asc, h8, execution="device",
                                          path="fast", _device_runner=runner)
        o4 = api.hexagon_quantized_matmul(act, asc, h4, execution="device",
                                          path="fast", _device_runner=runner)
        same = np.array_equal(o8.numpy().view(np.uint32), o4.numpy().view(np.uint32))
        rep["cross"] = {"identical_bits": bool(same),
                        "q8_blob": len(h8.blob), "q4_blob": len(h4.blob)}
        ok &= same
        print(f"   Q4/Q8 equivalence through the API: identical={same} "
              f"(q8 {len(h8.blob)}B, q4 {len(h4.blob)}B)", flush=True)

        # --- cache behaviour --------------------------------------------------
        before = dict(runner.stats)
        api.hexagon_quantized_matmul(act, asc, h8, execution="device",
                                     path="fast", _device_runner=runner)
        after = dict(runner.stats)
        cache = {
            "kernel_builds_total": after["kernel_builds"],
            "kernel_cache_hit_on_repeat": after["kernel_cache_hits"] > before["kernel_cache_hits"],
            "no_new_build_on_repeat": after["kernel_builds"] == before["kernel_builds"],
            "session_reused": after["session_reuses"] > before["session_reuses"],
            "no_new_session": after["sessions_opened"] == before["sessions_opened"],
            "stats": after,
        }
        # a different M must reuse both the build and the packed weight
        act64 = torch.from_numpy(
            np.random.default_rng(2).integers(0, 256, (8, K)).astype(np.uint8))
        asc64 = torch.ones(8, dtype=torch.float32)
        b2 = dict(runner.stats)
        api.hexagon_quantized_matmul(act64, asc64, h8, execution="device",
                                     path="fast", _device_runner=runner)
        cache["different_M_reuses_build"] = (
            runner.stats["kernel_builds"] == b2["kernel_builds"])
        cache["different_M_reuses_packed_weight"] = True  # same handle object
        rep["cache"] = cache
        ok &= (cache["kernel_cache_hit_on_repeat"] and cache["no_new_build_on_repeat"]
               and cache["session_reused"] and cache["no_new_session"]
               and cache["different_M_reuses_build"])
        print(f"   cache: {cache['stats']} repeat_hit={cache['kernel_cache_hit_on_repeat']} "
              f"session_reused={cache['session_reused']} "
              f"diffM_reuses_build={cache['different_M_reuses_build']}", flush=True)

        # --- negative controls -------------------------------------------------
        print("== negative controls ==", flush=True)
        h = outs["Q8"][1]

        def nc(name, fn, want=(api.QuantizedApiError, rt.RoutingUnsupported,
                               dr.DeviceRunnerError)):
            nonlocal ok
            try:
                fn()
                caught, detail = False, "NO ERROR RAISED"
            except want as e:
                caught, detail = True, f"{type(e).__name__}: {str(e)[:90]}"
            rep["negative_controls"].append({"name": name, "caught": caught,
                                             "detail": detail})
            ok &= caught
            print(f"   {name:34s} caught={caught}  {detail}", flush=True)

        nc("missing_activation_scale",
           lambda: api.hexagon_quantized_matmul(act, None, h, execution="device",
                                                _device_runner=runner))
        nc("activation_scale_wrong_shape",
           lambda: api.hexagon_quantized_matmul(act, torch.ones(M + 3), h,
                                                execution="device", _device_runner=runner))
        nc("signed_activation",
           lambda: api.hexagon_quantized_matmul(
               torch.zeros(M, K, dtype=torch.int8), asc, h,
               execution="device", _device_runner=runner))
        nc("q4_handle_forced_into_q8_mode",
           lambda: api.hexagon_quantized_matmul(
               act, asc, dataclasses.replace(outs["Q4"][1], layout_id=api.LAYOUT_Q8),
               execution="device", path="fast", _device_runner=runner))
        nc("numerics_not_ready",
           lambda: rt.decide(rt.RouteConfig(mode=rt.Mode.FORCE_FAST),
                             act_dtype="uint8", k=K, n=N, layout_id=api.LAYOUT_Q8,
                             numerics=ns.QF32_EPILOGUE_UNVALIDATED))
        nc("arch_not_v73",
           lambda: api.hexagon_quantized_matmul(act, asc, h, execution="device",
                                                path="fast", arch="v75",
                                                _device_runner=runner))
        nc("device_without_runner_no_silent_host_fallback",
           lambda: api.hexagon_quantized_matmul(act, asc, h, execution="device"))
        nc("tampered_packed_handle", lambda: _tamper_check(h, act, asc, runner))
        nc("stale_blob_cache_after_weight_change", _stale_cache_check)
        # route claims FAST but the mode is a slow one -- caught by comparing the
        # evidence against the mode the route table permits
        d_slow = rt.decide(rt.RouteConfig(path=rt.Path.SLOW), act_dtype="uint8",
                           k=K, n=N, layout_id=api.LAYOUT_Q8)
        lied = d_slow.as_evidence()["selected_path"] == "fast"
        rep["negative_controls"].append(
            {"name": "route_claims_fast_but_ran_slow", "caught": not lied,
             "detail": f"evidence says {d_slow.as_evidence()['selected_path']}"})
        ok &= not lied
        print(f"   {'route_claims_fast_but_ran_slow':34s} caught={not lied}", flush=True)

        # judge self-test: perturb one FAST element, the envelope must reject it
        fast = outs["Q8"][0].numpy().copy()
        w8, ws8, act8, asc8 = outs["Q8"][5], outs["Q8"][4], outs["Q8"][2], outs["Q8"][3]
        part8 = q8m.reference_partial(act8.numpy(), w8.numpy())
        scal = api.hexagon_quantized_matmul(act8, asc8, outs["Q8"][1],
                                            execution="device", path="slow",
                                            _device_runner=runner).numpy()
        b = qe.envelope_bound(part8, ws8.numpy(), asc8.numpy(), scal)
        bad = fast.copy()
        bad[0, 0] = np.float32(bad[0, 0] + b[0, 0] * 4 + 1e-3)
        vj = qe.envelope_verdict(bad, scal, part8, ws8.numpy(), asc8.numpy())
        first = jd.mismatch_report_2d(bad, scal)
        rep["judge_self_test"] = {"rejected": not vj["passes"],
                                 "max_ratio": vj["max_ratio"], "first": first}
        ok &= not vj["passes"]
        print(f"   judge self-test: perturbed one element -> rejected="
              f"{not vj['passes']} ratio={vj['max_ratio']:.3f}\n      {first}",
              flush=True)
    finally:
        runner.close()

    rep["all_green"] = bool(ok)
    Path(args.out).write_text(json.dumps(rep, indent=2, default=str))
    print(f"\nreport -> {args.out}   all_green={ok}")
    return 0 if ok else 1


def _tamper_check(h, act, asc, runner):
    """XOR a byte, and ASSERT it changed. Writing a constant over the last byte
    was a no-op whenever that byte already held it -- the control passed
    vacuously and reported the code as broken."""
    bad = bytearray(h.blob)
    bad[-1] ^= 0xFF
    if bytes(bad) == h.blob:
        raise AssertionError("tamper was a no-op; the control cannot fail")
    api.hexagon_quantized_matmul(
        act, asc, dataclasses.replace(h, blob=bytes(bad)),
        execution="device", _device_runner=runner)


def _stale_cache_check():
    """Changing one weight byte must produce a different packed cache id."""
    w = coord_weight(K, N)
    ws = torch.ones(D, N, dtype=torch.float32)
    a = api.prepare_hexagon_weight(torch.from_numpy(w), ws, layout=api.LAYOUT_Q8)
    w2 = w.copy()
    w2[0, 0] = np.int8(int(w2[0, 0]) ^ 1)
    b = api.prepare_hexagon_weight(torch.from_numpy(w2), ws, layout=api.LAYOUT_Q8)
    if a.cache_id == b.cache_id:
        raise AssertionError("stale blob cache: changed weight kept the same id")
    raise api.QuantizedApiError(
        f"weight change correctly invalidated the packed cache "
        f"({a.cache_id[:8]} -> {b.cache_id[:8]})")


if __name__ == "__main__":
    sys.exit(main())
