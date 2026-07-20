"""M5-G: cache/session matrix, public-API wall clock, and the final regression.

Run:  python test/qualcomm_m5g_board.py [--out report.json]

Target: QCS8550, Hexagon v73 DSP/HVX.

Three things M5-F left unevidenced:

1. the cache matrix as MEASURED per-call hit/miss for all three caches (kernel,
   packed blob, session), not inferred from aggregate counters. A result being
   numerically right proves nothing about whether it was recompiled;
2. the public-API WALL CLOCK. The 66.77x figure is a device invoke kernel ratio
   and nothing else -- the API also writes three input files and reads one back,
   and a caller experiences that. Both numbers are reported side by side so the
   kernel ratio can never be quoted as an end-to-end speedup;
3. a fresh-build regression over the whole matrix.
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
from helion._compiler.qualcomm import pack_format as pf
from helion._compiler.qualcomm import q4_partial as q4m
from helion._compiler.qualcomm import q8_partial as q8m
from helion._compiler.qualcomm import qf32_envelope as qe
from helion._compiler.qualcomm import quantized_api as api
from helion._compiler.qualcomm.device import hexagon_runner as hr

import qualcomm_m5b_judge as j8
import qualcomm_m5d_judge as jd
from qualcomm_pack_reference import coord_weight

SHAPES = ((1, 256, 64), (1, 512, 128), (4, 2048, 64), (8, 2048, 512))
PERF = (8, 2048, 512)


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
    ap.add_argument("--out", default="/tmp/m5g_report.json")
    ap.add_argument("--iters", type=int, default=50)
    args = ap.parse_args()
    rep: dict[str, object] = {"target": "QCS8550 Hexagon v73 DSP/HVX",
                              "cache_matrix": [], "wallclock": {},
                              "regression": [], "notes": {}}
    ok = True
    runner = dr.HexagonDeviceRunner()
    print(f"== target QCS8550 Hexagon v73 DSP/HVX  ({runner.cfg.device}) ==",
          flush=True)
    try:
        # ================= 1. cache / session matrix =======================
        print("== 1. cache + session matrix (measured per call) ==", flush=True)
        m, k, n = 4, 512, 128
        w, ws, act, asc = _case(m, k, n, api.LAYOUT_Q8)
        h = api.prepare_hexagon_weight(w, ws, layout=api.LAYOUT_Q8)
        # request ids are monotonic WITHIN a session, not across them: a new
        # session legitimately restarts at 1, and checking globally marks a
        # correct new-session case as a failure.
        seen_req: dict[str, list[int]] = {}

        def call(hh, aa, ss, label, expect, runner_=None):
            nonlocal ok
            r = api.hexagon_quantized_matmul(
                aa, ss, hh, execution="device", path="fast",
                _device_runner=runner_ or runner)
            ev = r.helion_route_evidence
            c = ev["cache"]
            got = (c["kernel"], c["blob"], c["session"])
            good = got == expect
            # every call also re-checks the invariants that must never move
            inv = (ev["rpc_count"] == 1 and ev["partial_ddr_bytes"] == 0
                   and ev["compiled_mode"] == ev["executed_mode"])
            if ev["request_id"] is not None:
                prev = seen_req.setdefault(ev["session_id"], [])
                inv &= all(ev["request_id"] > x for x in prev)
                prev.append(ev["request_id"])
            good &= inv
            ok &= good
            rep["cache_matrix"].append({
                "case": label, "expected": list(expect), "got": list(got),
                "kernel_cache_id": ev["kernel_cache_id"][:12],
                "packed_cache_id": ev["packed_cache_id"][:12],
                "session_id": ev["session_id"], "request_id": ev["request_id"],
                "compiled_mode": ev["compiled_mode"],
                "executed_mode": ev["executed_mode"],
                "rpc_count": ev["rpc_count"],
                "partial_ddr_bytes": ev["partial_ddr_bytes"],
                "ok": bool(good)})
            print(f"   {label:28s} kernel={c['kernel']:4s} blob={c['blob']:4s} "
                  f"session={c['session']:4s} mode={ev['compiled_mode']}=="
                  f"{ev['executed_mode']} rid={ev['request_id']} "
                  f"-> {'OK' if good else 'FAIL'}", flush=True)
            return r, ev

        _, ev1 = call(h, act, asc, "first_call", ("miss", "miss", "miss"))
        _, ev2 = call(h, act, asc, "identical_second_call", ("hit", "hit", "hit"))
        act8 = torch.from_numpy(
            np.random.default_rng(1).integers(0, 256, (8, k)).astype(np.uint8))
        asc8 = torch.ones(8, dtype=torch.float32)
        call(h, act8, asc8, "only_M_changed", ("hit", "hit", "hit"))
        w2 = w.clone()
        w2[3, 7] = torch.tensor(int(w2[3, 7]) ^ 1, dtype=torch.int8)
        h_w = api.prepare_hexagon_weight(w2, ws, layout=api.LAYOUT_Q8)
        _, evw = call(h_w, act, asc, "one_weight_byte_changed",
                      ("hit", "miss", "hit"))
        ws2 = ws.clone()
        ws2[0, 1] = ws2[0, 1] * 2
        h_s = api.prepare_hexagon_weight(w, ws2, layout=api.LAYOUT_Q8)
        _, evs = call(h_s, act, asc, "one_scale_changed", ("hit", "miss", "hit"))
        w4 = torch.from_numpy(
            np.clip(coord_weight(k, n).astype(np.int16), -8, 7).astype(np.int8))
        h4 = api.prepare_hexagon_weight(w4, ws, layout=api.LAYOUT_Q4)
        _, ev4 = call(h4, act, asc, "Q8_to_Q4", ("miss", "miss", "miss"))
        q8_q4_distinct = (ev1["kernel_cache_id"] != ev4["kernel_cache_id"]
                          and ev1["kernel_build_id"] != ev4["kernel_build_id"]
                          and ev1["packed_cache_id"] != ev4["packed_cache_id"])
        ok &= q8_q4_distinct
        rep["notes"]["q8_q4_ids_distinct"] = bool(q8_q4_distinct)
        print(f"   Q8/Q4 kernel+build+blob ids all distinct: {q8_q4_distinct}",
              flush=True)

        # kill the resident session: the call ON IT must fail loud, with no
        # transparent retry; a later independent call reuses kernel+blob but
        # opens a NEW session.
        from helion._compiler.qualcomm import fused as _fu

        b = runner.build_for(_fu.MODE_Q8_FUSED_U8_F32_V1, hvx=True)
        sess = runner._sessions[b.cache_id]
        dead_id = sess.session_id
        sess.kill_runner()
        failed_loud = False
        try:
            sess.invoke("dead", [(None, 0), (None, 0), (None, 0)], 4,
                        runner.io / "dead.bin", mode=16, M=1, N=1, K=256)
        except Exception as e:
            failed_loud = True
            detail = f"{type(e).__name__}: {str(e)[:70]}"
        _, evk = call(h, act, asc, "after_session_kill", ("hit", "hit", "miss"))
        new_session = evk["session_id"] != dead_id
        ok &= failed_loud and new_session
        rep["cache_matrix"].append({
            "case": "killed_session_fails_loud", "ok": bool(failed_loud),
            "detail": detail if failed_loud else "no error raised"})
        rep["notes"]["new_session_after_kill"] = bool(new_session)
        print(f"   killed_session_fails_loud   {failed_loud} ({detail})\n"
              f"   new session after kill: {new_session} "
              f"({dead_id} -> {evk['session_id']})", flush=True)

        # ================= 2. public-API wall clock ========================
        print("== 2. wall clock: device invoke vs public API ==", flush=True)
        pm, pk, pn = PERF
        w, ws, act, asc = _case(pm, pk, pn, api.LAYOUT_Q8)
        hp = api.prepare_hexagon_weight(w, ws, layout=api.LAYOUT_Q8)
        wall = {"host": [], "slow": [], "fast": []}
        invoke = {"slow": [], "fast": []}
        for i in range(10 + args.iters):
            t0 = time.perf_counter()
            api.hexagon_quantized_matmul(act, asc, hp, execution="host")
            t_host = (time.perf_counter() - t0) * 1e6
            per = {}
            for p in ("slow", "fast"):
                t0 = time.perf_counter()
                r = api.hexagon_quantized_matmul(
                    act, asc, hp, execution="device", path=p,
                    _device_runner=runner)
                per[p] = ((time.perf_counter() - t0) * 1e6,
                          r.helion_route_evidence["invoke_us"])
            if i >= 10:
                wall["host"].append(t_host)
                for p in ("slow", "fast"):
                    wall[p].append(per[p][0])
                    invoke[p].append(per[p][1])
        wst = {k2: j8.percentiles(v) for k2, v in wall.items()}
        ist = {k2: j8.percentiles(v) for k2, v in invoke.items()}
        per_call_bytes = {
            "activation_push": int(act.numel()),
            "blob_push": len(hp.blob),
            "scale_push": int(asc.numel() * 4),
            "output_pull": pm * pn * 4,
        }
        per_call_bytes["total"] = sum(per_call_bytes.values())
        rep["wallclock"] = {
            "shape": list(PERF), "warmup": 10, "iters": args.iters,
            "unit": "us", "per_call_transfer_bytes": per_call_bytes,
            "device_invoke_us": ist,
            "public_api_wallclock_us": wst,
            "device_invoke_kernel_ratio": ist["slow"]["median"] / ist["fast"]["median"],
            "public_api_ratio_fast_vs_scalar":
                wst["slow"]["median"] / wst["fast"]["median"],
            "public_api_ratio_fast_vs_host":
                wst["host"]["median"] / wst["fast"]["median"],
        }
        for label, t in (("host(api)", wst["host"]), ("slow(api)", wst["slow"]),
                         ("fast(api)", wst["fast"])):
            print(f"   {label:11s} wall median={t['median']:9.0f} p10={t['p10']:9.0f} "
                  f"p90={t['p90']:9.0f}", flush=True)
        for label, t in (("slow", ist["slow"]), ("fast", ist["fast"])):
            print(f"   {label:11s} invoke median={t['median']:9.0f} "
                  f"p10={t['p10']:9.0f} p90={t['p90']:9.0f}", flush=True)
        r1 = rep["wallclock"]["device_invoke_kernel_ratio"]
        r2 = rep["wallclock"]["public_api_ratio_fast_vs_scalar"]
        r3 = rep["wallclock"]["public_api_ratio_fast_vs_host"]
        print(f"   device invoke kernel ratio = {r1:.2f}x | public API "
              f"fast vs scalar = {r2:.2f}x | fast vs host = {r3:.2f}x", flush=True)
        tb = per_call_bytes
        print(f"   per-call transfer: act {tb['activation_push']}B + blob "
              f"{tb['blob_push']}B + scale {tb['scale_push']}B pushed, "
              f"{tb['output_pull']}B pulled = {tb['total']}B "
              f"({tb['blob_push'] * 100 // tb['total']}% is the blob, re-pushed "
              f"every call although it never changes)", flush=True)

        # ================= 3. final regression =============================
        print("== 3. regression: 4 shapes x Q8/Q4 ==", flush=True)
        for (m, k, n) in SHAPES:
            for layout, name in ((api.LAYOUT_Q8, "Q8"), (api.LAYOUT_Q4, "Q4")):
                w, ws, act, asc = _case(m, k, n, layout)
                hh = api.prepare_hexagon_weight(w, ws, layout=layout)
                host = api.hexagon_quantized_matmul(act, asc, hh, execution="host")
                slow = api.hexagon_quantized_matmul(
                    act, asc, hh, execution="device", path="slow",
                    _device_runner=runner)
                fast = api.hexagon_quantized_matmul(
                    act, asc, hh, execution="device", path="fast",
                    _device_runner=runner)
                ev = fast.helion_route_evidence
                part = (q4m.reference_partial(act.numpy(), w.numpy())
                        if layout == api.LAYOUT_Q4
                        else q8m.reference_partial(act.numpy(), w.numpy()))
                v = qe.envelope_verdict(fast.numpy(), slow.numpy(), part,
                                        ws.numpy(), asc.numpy())
                e_host = jd.mismatch_report_2d(slow.numpy(), host.numpy())
                contig = fast.is_contiguous()
                good = (e_host == "bit-exact" and v["passes"] and contig
                        and fast.dtype == torch.float32
                        and tuple(fast.shape) == (m, n)
                        and ev["fallback_lanes"] == 0
                        and ev["partial_ddr_bytes"] == 0)
                ok &= good
                rep["regression"].append({
                    "shape": [m, k, n], "layout": name,
                    "host_vs_scalar": e_host, "envelope_max": v["max_ratio"],
                    "contiguous": bool(contig), "dtype": str(fast.dtype),
                    "ok": bool(good)})
                print(f"   M{m} K{k} N{n} {name}: bit={e_host == 'bit-exact'} "
                      f"env={v['max_ratio']:.3e} contiguous={contig} "
                      f"{'OK' if good else 'FAIL'}", flush=True)

        # subnormal fallback vs independent host prediction
        w, ws, act, asc = _case(4, 512, 128, api.LAYOUT_Q8)
        ws_sub = ws.clone()
        ws_sub[0, ::7] = float(np.finfo(np.float32).tiny) / 4
        hs = api.prepare_hexagon_weight(w, ws_sub, layout=api.LAYOUT_Q8)
        s = api.hexagon_quantized_matmul(act, asc, hs, execution="device",
                                         path="slow", _device_runner=runner)
        f = api.hexagon_quantized_matmul(act, asc, hs, execution="device",
                                         path="fast", _device_runner=runner)
        pred = qe.predict_fallback_lanes(
            q8m.reference_partial(act.numpy(), w.numpy()), ws_sub.numpy(),
            asc.numpy(), s.numpy())
        want = int(pred["any"].sum())
        got_fb = f.helion_route_evidence["fallback_lanes"]
        bits = np.array_equal(f.numpy()[pred["any"]].view(np.uint32),
                              s.numpy()[pred["any"]].view(np.uint32))
        sub_ok = got_fb == want and want > 0 and bits
        ok &= sub_ok
        rep["regression"].append({"case": "subnormal_fallback",
                                  "device": got_fb, "host_predicted": want,
                                  "bit_exact_vs_scalar": bool(bits),
                                  "ok": bool(sub_ok)})
        print(f"   subnormal fallback: device={got_fb} host={want} "
              f"bitexact={bits} {'OK' if sub_ok else 'FAIL'}", flush=True)
    finally:
        runner.close()

    rep["all_green"] = bool(ok)
    Path(args.out).write_text(json.dumps(rep, indent=2, default=str))
    print(f"\nreport -> {args.out}   all_green={ok}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
