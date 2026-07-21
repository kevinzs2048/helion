"""S2.5: the bounded multi-weight resident cache, on Hexagon v73 DSP/HVX.

Run:  python test/qualcomm_s25_board.py [--out report.json]

S2 measured what one resident slot costs: a GPT-2 block's four weights evict
each other, so every forward re-uploaded 7.30 MB (Q8) / 3.76 MB (Q4) and the
device block took 1.5 / 1.3 s. This replaces the slot with a bounded LRU keyed
on the blob's own SHA256, length, layout and format version, and re-proves S2 on
top of it.

Stops at one block. No 12-layer run, no token generation, no per-forward fusion.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from helion._compiler.qualcomm import device_runner as dr
from helion._compiler.qualcomm import pack_format as pf
from helion._compiler.qualcomm import quantized_api as api
from helion._compiler.qualcomm import torch_module as tm
from helion._compiler.qualcomm import torch_op

from qualcomm_s1_board import torchao_quantize_weight
from qualcomm_s2_board import (BLOCK_REL_RMS_MAX, PROJ, block_of, corr_of,
                               load_model, modules_of, rel_rms, run_model,
                               set_mode)

# S2's single-slot numbers, same board, same shapes -- the baseline this stage
# must beat, quoted from the S2 acceptance run and not re-derived here.
S2_BLOCK_US = {"Q8": 1510619.0, "Q4": 1338799.0}
WARM_TARGET_US = 400000.0
MIN_SPEEDUP = 2.0


def quantize_block(model, layout, layer):
    wdtype = torch.int8 if layout == api.LAYOUT_Q8 else torch.int4
    blk = model.transformer.h[layer]
    mods = []
    for pname in PROJ:
        parent = blk
        parts = pname.split(".")
        for part in parts[:-1]:
            parent = getattr(parent, part)
        mod = getattr(parent, parts[-1])
        w_kn = tm.weight_kn(mod)
        _, w_ao = torchao_quantize_weight(w_kn, wdtype)
        q_kn, s_dn = tm.from_torchao_intx_tensor(w_ao)
        new = tm.HexagonQuantizedLinear(q_kn, s_dn, mod.bias.detach(),
                                        layout_id=layout, execution="device",
                                        path="fast")
        setattr(parent, parts[-1], new)
        mods.append((pname, new))
    return mods


def handles_of(mods):
    return [torch_op.REGISTRY.entry(m.handle_id).handle for _, m in mods]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/s25_report.json")
    args = ap.parse_args()
    rep: dict[str, object] = {"target": "QCS8550 Hexagon v73 DSP/HVX",
                              "protocol_version": None, "sections": {}}
    ok = True

    def check(bucket, label, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        bucket.append({"case": label, "ok": bool(cond), "detail": str(detail)})
        print(f"   {label:50s} {'OK ' if cond else 'FAIL'} {detail}", flush=True)

    from helion._compiler.qualcomm.device import hexagon_runner as hr
    rep["protocol_version"] = hr.RUNNER_PROTOCOL_VERSION
    base_model, ids = load_model()

    # ---------------------------------------------------------- LRU + cache --
    print("== cache contract ==", flush=True)
    C: list = []
    rep["sections"]["cache"] = C
    runner = dr.HexagonDeviceRunner()
    torch_op.set_device_runner(runner)
    try:
        model = copy.deepcopy(base_model)
        mods = quantize_block(model, api.LAYOUT_Q8, 0)
        hs = handles_of(mods)

        r1 = torch_op.preload_hexagon_weights(hs)
        check(C, "preload a block: 4 miss, 0 eviction",
              r1["misses"] == 4 and r1["hits"] == 0
              and (r1["device_evictions"] or 0) == 0,
              f"miss={r1['misses']} evict={r1['device_evictions']} "
              f"entries={r1['entries']} bytes={r1['resident_bytes']}")
        r2 = torch_op.preload_hexagon_weights(hs)
        check(C, "preload again: 4 hit, 0 B uploaded",
              r2["hits"] == 4 and r2["uploaded_bytes"] == 0,
              f"hits={r2['hits']} uploaded={r2['uploaded_bytes']}")
        rep["sections"]["preload"] = {"first": r1, "second": r2}

        out_a = run_model(model, ids)
        ev = {p: m.last_route_evidence for p, m in modules_of(model)}
        check(C, "warm block: every projection hits, 0 B uploaded",
              all(e.get("device_weight_resident_hit") for e in ev.values())
              and all(e.get("device_weight_upload_bytes") == 0
                      for e in ev.values()),
              f"{[e.get('device_weight_upload_bytes') for e in ev.values()]}")
        check(C, "warm block: 0 evictions",
              all((e.get("device_weight_evictions") or 0) == 0
                  for e in ev.values()),
              f"{[e.get('device_weight_evictions') for e in ev.values()]}")

        # only M changes -> the weights are untouched
        short = ids[:, :12]
        run_model(model, short)
        ev2 = {p: m.last_route_evidence for p, m in modules_of(model)}
        check(C, "only M changes: still all hits",
              all(e.get("device_weight_resident_hit") for e in ev2.values()),
              f"M {ids.shape[1]} -> {short.shape[1]}")

        # Q8 and Q4 of the same projection must not be confused
        m4 = copy.deepcopy(base_model)
        mods4 = quantize_block(m4, api.LAYOUT_Q4, 0)
        hs4 = handles_of(mods4)
        ids8 = {h.cache_id for h in hs}
        ids4 = {h.cache_id for h in hs4}
        check(C, "Q8 and Q4 of the same layer share no handle id",
              not (ids8 & ids4), f"{len(ids8 & ids4)} shared")

        stats_before = dict(next(iter(runner._sessions.values())).last_cache_stats)
        rep["sections"]["stats_after_block"] = stats_before
        print(f"   cache stats: {stats_before}", flush=True)
    finally:
        torch_op.close_device_runner()

    # --------------------------------------------------- GPT-2 capacity gate --
    print("== GPT-2 capacity ==", flush=True)
    G: list = []
    rep["sections"]["capacity"] = G
    for layout, lname in ((api.LAYOUT_Q8, "Q8"), (api.LAYOUT_Q4, "Q4")):
        runner = dr.HexagonDeviceRunner()
        torch_op.set_device_runner(runner)
        try:
            full = copy.deepcopy(base_model)
            t0 = time.perf_counter()
            all_h = []
            for layer in range(12):
                all_h.extend(handles_of(quantize_block(full, layout, layer)))
            quant_us = (time.perf_counter() - t0) * 1e6
            total = sum(len(h.blob) for h in all_h)
            biggest = max(len(h.blob) for h in all_h)
            t0 = time.perf_counter()
            pr = torch_op.preload_hexagon_weights(all_h)
            pre_us = (time.perf_counter() - t0) * 1e6
            rec = {"layout": lname, "handles": len(all_h),
                   "total_blob_bytes": total, "largest_blob_bytes": biggest,
                   "quantize_us": quant_us, "preload_us": pre_us,
                   "entries": pr["entries"], "resident_bytes": pr["resident_bytes"],
                   "capacity_bytes": pr["capacity_bytes"],
                   "evictions": pr["device_evictions"]}
            G.append(rec)
            print(f"   {lname}: 48 handles, {total/1e6:.1f} MB total, "
                  f"largest {biggest/1e6:.2f} MB, preload {pre_us/1e3:.0f} ms, "
                  f"entries={pr['entries']} resident={pr['resident_bytes']} "
                  f"cap={pr['capacity_bytes']} evict={pr['device_evictions']}",
                  flush=True)
            check(G, f"{lname}: all 48 resident, no eviction",
                  pr["entries"] == 48 and (pr["device_evictions"] or 0) == 0,
                  f"entries={pr['entries']}")
            # sample layers 0, 6, 11 -- every projection must hit
            for layer in (0, 6, 11):
                blk = full.transformer.h[layer]
                sample = [getattr(getattr(blk, p.split(".")[0]),
                                  p.split(".")[1]) for p in PROJ]
                hh = [torch_op.REGISTRY.entry(m.handle_id).handle for m in sample]
                rr = torch_op.preload_hexagon_weights(hh)
                check(G, f"{lname} layer {layer}: 4/4 hit", rr["hits"] == 4,
                      f"hits={rr['hits']}")
        finally:
            torch_op.close_device_runner()

    # ------------------------------------------------------- S2 regression ---
    print("== S2 regression with preload ==", flush=True)
    R: dict = {}
    rep["sections"]["s2_regression"] = R
    for layout, lname in ((api.LAYOUT_Q8, "Q8"), (api.LAYOUT_Q4, "Q4")):
        runner = dr.HexagonDeviceRunner()
        torch_op.set_device_runner(runner)
        try:
            model = copy.deepcopy(base_model)
            mods = quantize_block(model, layout, 0)
            pre = torch_op.preload_hexagon_weights(handles_of(mods))
            set_mode(model, "host", "auto")
            host = run_model(model, ids)
            set_mode(model, "device", "slow")
            slow = run_model(model, ids)
            set_mode(model, "device", "fast_fake")
            fake = run_model(model, ids)
            set_mode(model, "device", "fast")
            before = runner.stats["invocations"]
            hvx = run_model(model, ids)
            rpc = runner.stats["invocations"] - before
            L: list = []
            R[lname] = {"checks": L, "preload": pre}
            for a in ("c_attn", "attn_c_proj", "attn_residual", "c_fc", "gelu",
                      "mlp_c_proj", "block_out"):
                check(L, f"{lname} anchor {a}: scalar==host bit-exact",
                      bool(torch.equal(slow[a], host[a])))
                check(L, f"{lname} anchor {a}: fast_fake==scalar bit-exact",
                      bool(torch.equal(fake[a], slow[a])))
            hv = hvx["block_out"].numpy().astype(np.float64)
            sc = slow["block_out"].numpy().astype(np.float64)
            rr = rel_rms(hv, sc)
            R[lname]["block"] = {"rel_rms": rr, "corr": corr_of(hv, sc),
                                 "max_abs": float(np.abs(hv - sc).max())}
            check(L, f"{lname} block rel_RMS <= {BLOCK_REL_RMS_MAX}",
                  rr <= BLOCK_REL_RMS_MAX, f"{rr:.3e}")
            check(L, f"{lname} block is 4 RPCs", rpc == 4, str(rpc))
            ev = {p: m.last_route_evidence for p, m in modules_of(model)}
            check(L, f"{lname} warm block uploads 0 B",
                  all(e.get("device_weight_upload_bytes") == 0 for e in ev.values()),
                  str([e.get("device_weight_upload_bytes") for e in ev.values()]))
            check(L, f"{lname} one session, 4 projections",
                  len({e.get("session_id") for e in ev.values()}) == 1)

            warm = []
            for _ in range(2):
                run_model(model, ids)
            for _ in range(5):
                t0 = time.perf_counter()
                run_model(model, ids)
                warm.append((time.perf_counter() - t0) * 1e6)
            med = statistics.median(warm)
            base_us = S2_BLOCK_US[lname]
            R[lname]["perf_us"] = {
                "warm_block_median": med, "s2_single_slot_baseline": base_us,
                "speedup": base_us / med,
                "preload_cold_us": pre.get("uploaded_bytes"),
                "invoke_us_last": ev[PROJ[-1]].get("invoke_us")}
            check(L, f"{lname} warm block >= {MIN_SPEEDUP}x vs S2 single slot",
                  base_us / med >= MIN_SPEEDUP,
                  f"{med/1e3:.0f} ms vs {base_us/1e3:.0f} ms = {base_us/med:.2f}x")
            check(L, f"{lname} warm block <= {WARM_TARGET_US/1e3:.0f} ms target",
                  med <= WARM_TARGET_US, f"{med/1e3:.0f} ms")
            print(f"   {lname}: warm block {med/1e3:.0f} ms "
                  f"(S2 {base_us/1e3:.0f} ms, {base_us/med:.2f}x)", flush=True)
        finally:
            torch_op.close_device_runner()

    rep["all_green"] = bool(ok)
    Path(args.out).write_text(json.dumps(rep, indent=2, default=str))
    print(f"\nreport -> {args.out}   all_green={ok}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
