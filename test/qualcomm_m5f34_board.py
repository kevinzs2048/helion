"""M5-F3 / F4: the full shape matrix and the performance / caching gates.

Run:  python test/qualcomm_m5f34_board.py [--out report.json]

F3 widens the F2 smoke to the four production shapes in both layouts, and adds
the boundary cases a caller can actually hit: illegal K or N, signed activation,
subnormal scales (which must route to the scalar fallback and come out
bit-identical), non-finite scales (refused), FORCE_FAST on the wrong arch, and
the feature-off default.

F4 measures the thing the fusion was for. The comparison is warm invoke against
warm invoke in the SAME resident session, because a first call includes a
cross-compile and a domain open and comparing against that would flatter the fast
path by several orders of magnitude. First-call latency is reported separately
and broken down, with no gate on it.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from helion._compiler.qualcomm import device_runner as dr
from helion._compiler.qualcomm import fused
from helion._compiler.qualcomm import pack_format as pf
from helion._compiler.qualcomm import q4_partial as q4m
from helion._compiler.qualcomm import q8_partial as q8m
from helion._compiler.qualcomm import qf32_envelope as qe
from helion._compiler.qualcomm import quantized_api as api
from helion._compiler.qualcomm import routing as rt

import qualcomm_m5b_judge as j8
import qualcomm_m5d_judge as jd
from qualcomm_pack_reference import coord_weight

SHAPES = ((1, 256, 64), (1, 512, 128), (4, 2048, 64), (8, 2048, 512))
PERF_SHAPE = (8, 2048, 512)


def _case(m, k, n, layout, seed=0):
    w = coord_weight(k, n)
    if layout == api.LAYOUT_Q4:
        w = np.clip(w.astype(np.int16), -8, 7).astype(np.int8)
    rng = np.random.default_rng(seed + k + n)
    d = k // pf.K_BLOCK
    ws = torch.from_numpy(
        (np.abs(rng.standard_normal((d, n))) * 2e-3 + 1e-6).astype(np.float32))
    act = torch.from_numpy(rng.integers(0, 256, (m, k)).astype(np.uint8))
    asc = torch.from_numpy((np.abs(rng.standard_normal(m)) + 0.5).astype(np.float32))
    return torch.from_numpy(w), ws, act, asc


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/m5f34_report.json")
    ap.add_argument("--iters", type=int, default=50)
    args = ap.parse_args()
    rep: dict[str, object] = {"matrix": [], "boundaries": [], "perf": {},
                              "first_call": {}, "cache": {}}
    ok = True
    runner = dr.HexagonDeviceRunner()
    print(f"== device {runner.cfg.device} ==", flush=True)
    try:
        # ---------------- F3: the shape matrix ----------------------------
        print("== F3 shape matrix (public API, Q8 + Q4) ==", flush=True)
        for (m, k, n) in SHAPES:
            for layout, name in ((api.LAYOUT_Q8, "Q8"), (api.LAYOUT_Q4, "Q4")):
                w, ws, act, asc = _case(m, k, n, layout)
                h = api.prepare_hexagon_weight(w, ws, layout=layout)
                host = api.hexagon_quantized_matmul(act, asc, h, execution="host")
                slow = api.hexagon_quantized_matmul(
                    act, asc, h, execution="device", path="slow",
                    _device_runner=runner)
                fast = api.hexagon_quantized_matmul(
                    act, asc, h, execution="device", path="fast",
                    _device_runner=runner)
                ev = fast.helion_route_evidence
                part = (q4m.reference_partial(act.numpy(), w.numpy())
                        if layout == api.LAYOUT_Q4
                        else q8m.reference_partial(act.numpy(), w.numpy()))
                v = qe.envelope_verdict(fast.numpy(), slow.numpy(), part,
                                        ws.numpy(), asc.numpy())
                e_host = jd.mismatch_report_2d(slow.numpy(), host.numpy())
                good = (e_host == "bit-exact" and v["passes"]
                        and ev["fallback_lanes"] == 0
                        and ev["partial_ddr_bytes"] == 0 and ev["rpc_count"] == 1
                        and tuple(fast.shape) == (m, n)
                        and fast.dtype == torch.float32)
                ok &= good
                rep["matrix"].append({
                    "shape": [m, k, n], "layout": name,
                    "host_vs_device_scalar": e_host,
                    "envelope": {kk: v[kk] for kk in
                                 ("max_ratio", "p50", "p90", "p99", "passes")},
                    "fallback_lanes": ev["fallback_lanes"],
                    "partial_ddr_bytes": ev["partial_ddr_bytes"],
                    "rpc_count": ev["rpc_count"], "mode": ev["mode"],
                    "blob_bytes": len(h.blob), "ok": bool(good)})
                print(f"   M{m} K{k} N{n} {name}: host==scalar:"
                      f"{e_host == 'bit-exact'} env={v['max_ratio']:.3e} "
                      f"fb={ev['fallback_lanes']} ddr={ev['partial_ddr_bytes']} "
                      f"-> {'OK' if good else 'FAIL'}", flush=True)

        # ---------------- F3: boundaries ----------------------------------
        print("== F3 boundaries ==", flush=True)
        w, ws, act, asc = _case(4, 512, 128, api.LAYOUT_Q8)
        h = api.prepare_hexagon_weight(w, ws, layout=api.LAYOUT_Q8)

        def boundary(name, fn, expect_raise=True):
            nonlocal ok
            try:
                r = fn()
                got, detail = False, "no error"
            except Exception as e:
                got, detail = True, f"{type(e).__name__}: {str(e)[:70]}"
            good = got == expect_raise
            ok &= good
            rep["boundaries"].append({"case": name, "raised": got,
                                      "expected_raise": expect_raise,
                                      "detail": detail, "ok": bool(good)})
            print(f"   {name:32s} raised={got} {'OK' if good else 'FAIL'} {detail}",
                  flush=True)

        boundary("illegal_K_not_multiple_of_256",
                 lambda: api.prepare_hexagon_weight(
                     torch.zeros(384, 128, dtype=torch.int8),
                     torch.ones(1, 128), layout=api.LAYOUT_Q8))
        boundary("illegal_N_not_tile",
                 lambda: api.prepare_hexagon_weight(
                     torch.zeros(512, 96, dtype=torch.int8),
                     torch.ones(2, 96), layout=api.LAYOUT_Q8))
        boundary("signed_activation",
                 lambda: api.hexagon_quantized_matmul(
                     torch.zeros(4, 512, dtype=torch.int8), asc, h,
                     execution="device", _device_runner=runner))
        for bad, nm in ((np.nan, "nan"), (np.inf, "inf"), (-1.0, "negative"),
                        (-0.0, "minus_zero")):
            s = asc.clone()
            s[0] = bad
            boundary(f"activation_scale_{nm}",
                     lambda s=s: api.hexagon_quantized_matmul(
                         act, s, h, execution="device", _device_runner=runner))
        boundary("force_fast_wrong_arch",
                 lambda: api.hexagon_quantized_matmul(
                     act, asc, h, execution="device", path="fast", arch="v75",
                     _device_runner=runner))
        # feature off: the default config must stay LEGACY and not touch the board
        d_off = rt.decide(rt.RouteConfig(), act_dtype="uint8", k=512, n=128,
                          layout_id=api.LAYOUT_Q8)
        off_ok = d_off.selected_path is rt.Path.LEGACY
        ok &= off_ok
        rep["boundaries"].append({"case": "feature_off_stays_legacy",
                                  "raised": False, "expected_raise": False,
                                  "detail": d_off.reason, "ok": bool(off_ok)})
        print(f"   {'feature_off_stays_legacy':32s} legacy={off_ok} OK", flush=True)

        # subnormal weight scale -> scalar fallback, bit-identical to scalar
        ws_sub = ws.clone()
        ws_sub[0, ::7] = float(np.finfo(np.float32).tiny) / 4
        h_sub = api.prepare_hexagon_weight(w, ws_sub, layout=api.LAYOUT_Q8)
        s_sub = api.hexagon_quantized_matmul(act, asc, h_sub, execution="device",
                                             path="slow", _device_runner=runner)
        f_sub = api.hexagon_quantized_matmul(act, asc, h_sub, execution="device",
                                             path="fast", _device_runner=runner)
        ev_sub = f_sub.helion_route_evidence
        pred = qe.predict_fallback_lanes(
            q8m.reference_partial(act.numpy(), w.numpy()), ws_sub.numpy(),
            asc.numpy(), s_sub.numpy())
        want_fb = int(pred["any"].sum())
        fb_bits = np.array_equal(
            f_sub.numpy()[pred["any"]].view(np.uint32),
            s_sub.numpy()[pred["any"]].view(np.uint32))
        sub_ok = (ev_sub["fallback_lanes"] == want_fb and want_fb > 0 and fb_bits)
        ok &= sub_ok
        rep["boundaries"].append({
            "case": "subnormal_scale_falls_back", "raised": False,
            "expected_raise": False, "ok": bool(sub_ok),
            "detail": f"device={ev_sub['fallback_lanes']} host_predicted={want_fb} "
                      f"bit_exact_vs_scalar={fb_bits}"})
        print(f"   {'subnormal_scale_falls_back':32s} device={ev_sub['fallback_lanes']} "
              f"host={want_fb} bitexact={fb_bits} {'OK' if sub_ok else 'FAIL'}",
              flush=True)

        # ---------------- F4: performance ---------------------------------
        print("== F4 performance (warm invoke, same session) ==", flush=True)
        pm, pk, pn = PERF_SHAPE
        w, ws, act, asc = _case(pm, pk, pn, api.LAYOUT_Q8)
        # cold: pack + first compile + first call, measured separately
        t0 = time.time()
        h = api.prepare_hexagon_weight(w, ws, layout=api.LAYOUT_Q8)
        pack_s = time.time() - t0
        cold_runner = dr.HexagonDeviceRunner()
        try:
            t0 = time.time()
            first = api.hexagon_quantized_matmul(
                act, asc, h, execution="device", path="fast",
                _device_runner=cold_runner)
            first_call_s = time.time() - t0
            b = cold_runner._builds[next(iter(cold_runner._builds))]
            t0 = time.time()
            api.hexagon_quantized_matmul(act, asc, h, execution="device",
                                         path="fast", _device_runner=cold_runner)
            second_call_s = time.time() - t0
            rep["first_call"] = {
                "pack_s": round(pack_s, 3),
                "first_cross_compile_s": round(b.compile_s, 3),
                "first_call_total_s": round(first_call_s, 3),
                "second_call_total_s": round(second_call_s, 3),
                "kernel_builds": cold_runner.stats["kernel_builds"],
                "cache_hit_second_call": cold_runner.stats["kernel_cache_hits"] >= 1,
                "generated_c_bytes": b.generated_c_bytes,
                "skel_bytes": b.skel_bytes,
            }
            print(f"   pack={pack_s:.3f}s first_compile={b.compile_s:.3f}s "
                  f"first_call={first_call_s:.3f}s second_call={second_call_s:.3f}s "
                  f"builds={cold_runner.stats['kernel_builds']} "
                  f"cache_hit={cold_runner.stats['kernel_cache_hits'] >= 1}", flush=True)
            ok &= cold_runner.stats["kernel_builds"] == 1
            ok &= cold_runner.stats["kernel_cache_hits"] >= 1
        finally:
            cold_runner.close()

        # warm invoke: scalar vs fast, alternating, same runner
        samples = {"slow": [], "fast": []}
        for i in range(10 + args.iters):
            for p in ("slow", "fast"):
                r = api.hexagon_quantized_matmul(
                    act, asc, h, execution="device", path=p, _device_runner=runner)
                if i >= 10:
                    samples[p].append(r.helion_route_evidence["invoke_us"])
        st = {k2: j8.percentiles(v) for k2, v in samples.items()}
        speed = st["slow"]["median"] / st["fast"]["median"]
        ev = r.helion_route_evidence
        rep["perf"] = {
            "shape": list(PERF_SHAPE), "warmup": 10, "iters": args.iters,
            "unit": "us, device-side around the FastRPC invoke only",
            "raw": st, "speedup_fast_vs_scalar": speed,
            "gate_5x": bool(speed >= 5.0),
            "rpc_count": ev["rpc_count"],
            "fallback_lanes": ev["fallback_lanes"],
            "partial_ddr_bytes": ev["partial_ddr_bytes"],
        }
        for kk, vv in st.items():
            print(f"   {kk:5s} median={vv['median']:.0f} p10={vv['p10']:.0f} "
                  f"p90={vv['p90']:.0f}", flush=True)
        print(f"   FAST vs scalar = {speed:.2f}x (gate 5x) rpc={ev['rpc_count']} "
              f"fb={ev['fallback_lanes']} ddr={ev['partial_ddr_bytes']}", flush=True)
        ok &= speed >= 5.0 and ev["rpc_count"] == 1 and ev["fallback_lanes"] == 0
        rep["cache"] = dict(runner.stats)
    finally:
        runner.close()

    rep["all_green"] = bool(ok)
    Path(args.out).write_text(json.dumps(rep, indent=2, default=str))
    print(f"\nreport -> {args.out}   all_green={ok}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
