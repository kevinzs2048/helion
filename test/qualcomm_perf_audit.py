"""Perf audit: where the public-API wall clock actually goes.

Run:  python test/qualcomm_perf_audit.py [--out report.json]

Target: QCS8550 Hexagon v73 DSP/HVX.

M5-G measured the end result -- the public API device path is ~14x SLOWER than
host at M8/K2048/N512 -- and attributed it to the packed blob being re-pushed
every call. That attribution was arithmetic on byte counts, not a measurement.
This bucketises the call by INSTRUMENTING each step, so the plan that follows is
aimed at a bucket someone actually timed.

The buckets come from reading ``ResidentSession.invoke``, not from guessing:

    host file writes        device_runner writes 3 inputs to local disk
    adb shell mkdir         one round trip per call, to make the run directory
    adb push in0/in1/in2    activation / packed blob / activation scale
    _request                JSON to the resident runner and back. Inside it the
                            device reads the 3 files, copies them into rpcmem,
                            runs FastRPC (this is invoke_us) and writes out0
    adb pull out0           the result

Each is timed by wrapping ``_sh`` and ``_request`` -- no production code is
modified to measure it, and the parts must add up to the whole (the residual is
reported, and a large residual would mean the bucket list is wrong).
"""

from __future__ import annotations

import argparse
import json
import os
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
from helion._compiler.qualcomm import quantized_api as api
from helion._compiler.qualcomm.device import hexagon_runner as hr

from qualcomm_pack_reference import coord_weight

SHAPE = (8, 2048, 512)
SMALL = (1, 256, 64)


def _case(m, k, n, seed=0):
    w = torch.from_numpy(coord_weight(k, n))
    rng = np.random.default_rng(seed + k + n)
    d = k // pf.K_BLOCK
    ws = torch.from_numpy(
        (np.abs(rng.standard_normal((d, n))) * 2e-3 + 1e-6).astype(np.float32))
    act = torch.from_numpy(rng.integers(0, 256, (m, k)).astype(np.uint8))
    asc = torch.from_numpy((np.abs(rng.standard_normal(m)) + 0.5).astype(np.float32))
    return w, ws, act, asc


def med(v):
    return statistics.median(v) if v else 0.0


def stats(v):
    if not v:
        return {}
    s = sorted(v)
    return {"n": len(s), "median": med(s),
            "p10": s[max(0, int(0.1 * len(s)) - 1)],
            "p90": s[min(len(s) - 1, int(0.9 * len(s)))]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/perf_audit.json")
    ap.add_argument("--iters", type=int, default=30)
    args = ap.parse_args()

    rep: dict[str, object] = {"target": "QCS8550 Hexagon v73 DSP/HVX",
                              "shape": list(SHAPE), "buckets": {}, "raw": {}}
    runner = dr.HexagonDeviceRunner()
    m, k, n = SHAPE
    w, ws, act, asc = _case(m, k, n)
    h = api.prepare_hexagon_weight(w, ws, layout=api.LAYOUT_Q8)
    print(f"== QCS8550 Hexagon v73 DSP/HVX  shape M{m} K{k} N{n} ==", flush=True)
    print(f"   blob {len(h.blob)}B  act {act.numel()}B  scale {asc.numel()*4}B  "
          f"out {m*n*4}B", flush=True)

    # --- instrument: wrap _sh (every adb call) and _request (the RPC turn) ---
    buckets: dict[str, list[float]] = defaultdict(list)
    real_sh = hr._sh
    real_request = hr.ResidentSession._request

    def timed_sh(cmd, step):
        t0 = time.perf_counter()
        try:
            return real_sh(cmd, step)
        finally:
            buckets[f"adb:{step}"].append((time.perf_counter() - t0) * 1e6)

    def timed_request(self, payload, timeout):
        t0 = time.perf_counter()
        try:
            return real_request(self, payload, timeout)
        finally:
            buckets["rpc:_request"].append((time.perf_counter() - t0) * 1e6)

    hr._sh = timed_sh
    hr.ResidentSession._request = timed_request
    try:
        # warmup (also builds + opens the session, which we do NOT want timed)
        for _ in range(5):
            api.hexagon_quantized_matmul(act, asc, h, execution="device",
                                         path="fast", _device_runner=runner)
        buckets.clear()
        totals, invokes = [], []
        for _ in range(args.iters):
            t0 = time.perf_counter()
            r = api.hexagon_quantized_matmul(act, asc, h, execution="device",
                                             path="fast", _device_runner=runner)
            totals.append((time.perf_counter() - t0) * 1e6)
            invokes.append(r.helion_route_evidence["invoke_us"])
    finally:
        hr._sh = real_sh
        hr.ResidentSession._request = real_request

    # --- report -------------------------------------------------------------
    per_call = {}
    for kk, v in buckets.items():
        occ = len(v) / args.iters
        per_call[kk] = med(v) * occ
    total_med = med(totals)
    accounted = sum(per_call.values())
    rep["buckets"] = {kk: round(vv, 1) for kk, vv in
                      sorted(per_call.items(), key=lambda x: -x[1])}
    rep["raw"] = {"api_total_us": stats(totals),
                  "device_invoke_us": stats(invokes),
                  "accounted_us": accounted,
                  "residual_us": total_med - accounted,
                  "residual_pct": 100 * (total_med - accounted) / total_med}
    print(f"\n== per-call buckets (median x occurrences), total "
          f"{total_med:.0f} us ==", flush=True)
    for kk, vv in sorted(per_call.items(), key=lambda x: -x[1]):
        occ = len(buckets[kk]) / args.iters
        print(f"   {kk:22s} {vv:10.0f} us  ({100*vv/total_med:5.1f}%)  "
              f"x{occ:.0f}/call", flush=True)
    print(f"   {'residual (host-side)':22s} {total_med - accounted:10.0f} us  "
          f"({100*(total_med-accounted)/total_med:5.1f}%)", flush=True)
    print(f"   {'-- of which FastRPC':22s} {med(invokes):10.0f} us  "
          f"({100*med(invokes)/total_med:5.1f}%)  [inside rpc:_request]",
          flush=True)

    # --- what a blob-resident call would cost -------------------------------
    push_blob = per_call.get("adb:push-in1", 0.0)
    projected = total_med - push_blob
    rep["projection"] = {
        "blob_push_us": push_blob,
        "blob_push_pct": 100 * push_blob / total_med,
        "projected_total_if_blob_resident_us": projected,
        "projected_speedup_vs_current": total_med / projected if projected else None,
    }
    print(f"\n== if the blob were resident ==", flush=True)
    print(f"   blob push is {push_blob:.0f} us = {100*push_blob/total_med:.1f}% "
          f"of the call", flush=True)
    print(f"   projected total {projected:.0f} us "
          f"({total_med/projected:.2f}x faster than now)", flush=True)

    # host baseline for the same shape, same process
    hosts = []
    for _ in range(5):
        api.hexagon_quantized_matmul(act, asc, h, execution="host")
    for _ in range(args.iters):
        t0 = time.perf_counter()
        api.hexagon_quantized_matmul(act, asc, h, execution="host")
        hosts.append((time.perf_counter() - t0) * 1e6)
    rep["host_us"] = stats(hosts)
    rep["projection"]["projected_vs_host"] = projected / med(hosts)
    print(f"   host {med(hosts):.0f} us -> projected device/host ratio "
          f"{projected/med(hosts):.2f}x "
          f"(now {total_med/med(hosts):.2f}x)", flush=True)

    runner.close()
    Path(args.out).write_text(json.dumps(rep, indent=2, default=str))
    print(f"\nreport -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
