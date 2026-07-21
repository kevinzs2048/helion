"""M6-T1: resident inline I/O -- verification and wall clock.

Run:  python test/qualcomm_t1_board.py [--out report.json]

Target: QCS8550 Hexagon v73 DSP/HVX.

T1 moves the activation, the activation scale and the output onto the resident
stdin/stdout channel, and removes the per-call ``adb shell mkdir``. What is being
bought is not bandwidth: the audit measured ~18 ms of fixed cost per adb process
regardless of payload (32 bytes cost the same as 16 KB), so the win comes from
not spawning them.

The blob is still pushed in T1 -- T2 makes it resident -- so a warm call should
spawn exactly ONE adb process, and these four buckets should be gone:
mkdir-run, push-in0, push-in2, pull-out.

Numerics must not move at all: the transport changes where bytes travel, not
what is computed.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import defaultdict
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

import qualcomm_m5d_judge as jd
from qualcomm_pack_reference import coord_weight

SHAPES = ((1, 256, 64), (1, 512, 128), (4, 2048, 64), (8, 2048, 512))
PERF = (8, 2048, 512)
BASELINE_US = 173038.0  # measured on this board before T1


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


def stats(v):
    s = sorted(v)
    return {"n": len(s), "median": statistics.median(s),
            "p10": s[max(0, int(0.1 * len(s)) - 1)],
            "p90": s[min(len(s) - 1, int(0.9 * len(s)))]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/t1_report.json")
    ap.add_argument("--iters", type=int, default=50)
    args = ap.parse_args()
    rep: dict[str, object] = {"target": "QCS8550 Hexagon v73 DSP/HVX",
                              "protocol_version": hr.RUNNER_PROTOCOL_VERSION,
                              "judge": [], "adb": {}, "wallclock": {},
                              "negatives": []}
    ok = True
    runner = dr.HexagonDeviceRunner()
    print(f"== QCS8550 Hexagon v73 DSP/HVX, protocol v"
          f"{hr.RUNNER_PROTOCOL_VERSION} ==", flush=True)
    try:
        # ---------------- numerics must not move -------------------------
        print("== judge-3 through the public API (Q8 + Q4) ==", flush=True)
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
                e = jd.mismatch_report_2d(slow.numpy(), host.numpy())
                good = (e == "bit-exact" and v["passes"]
                        and ev["fallback_lanes"] == 0
                        and ev["partial_ddr_bytes"] == 0
                        and ev["canary_ok"] is not False
                        and fast.is_contiguous() and fast.dtype == torch.float32)
                ok &= good
                rep["judge"].append({"shape": [m, k, n], "layout": name,
                                     "host_vs_scalar": e,
                                     "envelope_max": v["max_ratio"],
                                     "ok": bool(good)})
                print(f"   M{m} K{k} N{n} {name}: bit={e == 'bit-exact'} "
                      f"env={v['max_ratio']:.3e} canary={ev['canary_ok']} "
                      f"{'OK' if good else 'FAIL'}", flush=True)

        # ---------------- adb spawn accounting ---------------------------
        print("== adb processes per warm call ==", flush=True)
        pm, pk, pn = PERF
        w, ws, act, asc = _case(pm, pk, pn, api.LAYOUT_Q8)
        h = api.prepare_hexagon_weight(w, ws, layout=api.LAYOUT_Q8)
        for _ in range(5):
            api.hexagon_quantized_matmul(act, asc, h, execution="device",
                                         path="fast", _device_runner=runner)
        counts: dict[str, int] = defaultdict(int)
        real_sh = hr._sh

        def counting_sh(cmd, step):
            counts[step] += 1
            return real_sh(cmd, step)

        hr._sh = counting_sh
        try:
            n_calls = 10
            for _ in range(n_calls):
                api.hexagon_quantized_matmul(act, asc, h, execution="device",
                                             path="fast", _device_runner=runner)
        finally:
            hr._sh = real_sh
        per_call = {kk: vv / n_calls for kk, vv in counts.items()}
        total_spawn = sum(per_call.values())
        gone = {b: per_call.get(b, 0.0) for b in
                ("mkdir-run", "push-in0", "push-in2", "pull-out")}
        rep["adb"] = {"per_call": per_call, "total_per_call": total_spawn,
                      "target_buckets_zeroed": gone}
        zeroed = all(v == 0 for v in gone.values())
        ok &= zeroed
        for b, v in gone.items():
            print(f"   {b:12s} {v:.1f}/call  {'ZERO' if v == 0 else 'STILL PRESENT'}",
                  flush=True)
        print(f"   remaining adb spawns per warm call: {total_spawn:.1f} "
              f"({dict(per_call)})", flush=True)

        # ---------------- wall clock -------------------------------------
        print("== wall clock ==", flush=True)
        wall, invoke = [], []
        for i in range(10 + args.iters):
            t0 = time.perf_counter()
            r = api.hexagon_quantized_matmul(act, asc, h, execution="device",
                                             path="fast", _device_runner=runner)
            if i >= 10:
                wall.append((time.perf_counter() - t0) * 1e6)
                invoke.append(r.helion_route_evidence["invoke_us"])
        hostt = []
        for _ in range(5):
            api.hexagon_quantized_matmul(act, asc, h, execution="host")
        for _ in range(args.iters):
            t0 = time.perf_counter()
            api.hexagon_quantized_matmul(act, asc, h, execution="host")
            hostt.append((time.perf_counter() - t0) * 1e6)
        ws_ = stats(wall)
        rep["wallclock"] = {
            "shape": list(PERF), "api_wall_us": ws_,
            "device_invoke_us": stats(invoke), "host_us": stats(hostt),
            "baseline_us": BASELINE_US,
            "speedup_vs_baseline": BASELINE_US / ws_["median"],
            "vs_host": ws_["median"] / statistics.median(hostt),
        }
        print(f"   api wall  median={ws_['median']:9.0f} p10={ws_['p10']:9.0f} "
              f"p90={ws_['p90']:9.0f} us", flush=True)
        print(f"   invoke    median={stats(invoke)['median']:9.0f} us", flush=True)
        print(f"   host      median={statistics.median(hostt):9.0f} us", flush=True)
        print(f"   vs T1 baseline {BASELINE_US:.0f} us -> "
              f"{BASELINE_US / ws_['median']:.2f}x ; vs host "
              f"{ws_['median'] / statistics.median(hostt):.2f}x", flush=True)

        # ---------------- protocol negatives ------------------------------
        # These corrupt the REAL payload on its way out, rather than hand-rolling
        # one. A hand-rolled request is rejected by the first guard it happens to
        # miss (`invoke missing run_id/out0`), which looks identical from the
        # host and proves nothing about the guard under test -- so each case
        # below also has to name the guard that fired.
        print("== protocol negatives (all must fail loud) ==", flush=True)

        real_request = hr.ResidentSession._request

        def neg(label, corrupt, expect):
            nonlocal ok
            rr = dr.HexagonDeviceRunner()
            armed = [False]

            def patched(self, payload, timeout):
                if armed[0] and payload.get("op") == "invoke":
                    armed[0] = False
                    payload = corrupt(self, dict(payload))
                return real_request(self, payload, timeout)

            try:
                # one clean warm call first: the session, build and blob push
                # must all be out of the way, so the only novelty is the defect
                api.hexagon_quantized_matmul(act, asc, h, execution="device",
                                             path="fast", _device_runner=rr)
                sess = next(iter(rr._sessions.values()))
                hr.ResidentSession._request = patched
                armed[0] = True
                try:
                    api.hexagon_quantized_matmul(act, asc, h, execution="device",
                                                 path="fast", _device_runner=rr)
                    caught, why = False, "NO ERROR RAISED"
                except Exception as e:
                    caught = True
                    err = sess.stderr_text().strip()
                    why = err.splitlines()[-1][:120] if err else str(e)[-120:]
            finally:
                hr.ResidentSession._request = real_request
                rr.close()
            right = caught and expect in why
            rep["negatives"].append({"case": label, "caught": caught,
                                     "reason": why, "expected": expect,
                                     "ok": bool(right)})
            ok &= right
            print(f"   {label:24s} caught={caught} right_guard={right}\n"
                  f"        {why}", flush=True)

        def _trunc(s, p):
            p["in0_b64"] = p["in0_b64"][:-8]
            return p

        def _short(s, p):
            p["in0_bytes"] -= 1
            return p

        def _long(s, p):
            p["in0_bytes"] += 1
            return p

        def _replay(s, p):
            # _request stamps request_id itself, so rewinding the counter is the
            # only way to make the WIRE carry an id the runner has already seen
            s._request_id -= 2
            return p

        def _kill(s, p):
            s.kill_runner()
            return p

        neg("truncated_base64", _trunc, "base64 decoded")
        neg("length_one_byte_short", _short, "base64 decoded")
        neg("length_one_byte_long", _long, "base64 decoded")
        neg("replayed_request_id", _replay, "request_id not monotonic")
        neg("runner_killed", _kill, "runner died")
    finally:
        runner.close()

    rep["all_green"] = bool(ok)
    Path(args.out).write_text(json.dumps(rep, indent=2, default=str))
    print(f"\nreport -> {args.out}   all_green={ok}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
