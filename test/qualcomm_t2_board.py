"""M6-T2: resident weight -- state matrix, resources, numerics, wall clock.

Run:  python test/qualcomm_t2_board.py [--out report.json]

Target: QCS8550 Hexagon v73 DSP/HVX.

T1 removed four of the five adb invocations per warm call. The fifth was the
packed weight push, and T2 removes it by uploading the blob once over the
resident pipe and keeping it in rpcmem for the life of the session.

The interesting failures of a cache are not "it is slow" but "it returns the
wrong bytes fast", so the state matrix below is the point of this file and the
timing is the smaller half. Two claims are kept apart throughout:

  host_packed_cache_hit       this PROCESS has seen the handle
  device_weight_resident_hit  this SESSION still holds its bytes

Killing the runner makes the first true and the second false. A single flag
would report a hit while a megabyte goes back over the wire.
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
BASELINE_US = 173038.0   # pre-T1 baseline, same board, same shape
T1_WALL_US = 67851.0     # T1 measured median
T1_INVOKE_US = 2534.0    # T1 measured device invoke median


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


def run(runner, act, asc, h, path="fast"):
    return api.hexagon_quantized_matmul(act, asc, h, execution="device",
                                        path=path, _device_runner=runner)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/t2_report.json")
    ap.add_argument("--iters", type=int, default=50)
    args = ap.parse_args()
    rep: dict[str, object] = {
        "target": "QCS8550 Hexagon v73 DSP/HVX",
        "protocol_version": hr.RUNNER_PROTOCOL_VERSION,
        "state_matrix": [], "negatives": [], "resources": {},
        "judge": [], "wallclock": {}, "adb": {},
    }
    ok = True
    print(f"== QCS8550 Hexagon v73 DSP/HVX, protocol v"
          f"{hr.RUNNER_PROTOCOL_VERSION} ==", flush=True)

    def record(section, label, got, want):
        nonlocal ok
        good = got == want
        ok &= good
        rep[section].append({"case": label, "got": got, "want": want,
                             "ok": bool(good)})
        print(f"   {label:34s} {'OK ' if good else 'FAIL'} {got}", flush=True)

    # ---------------- fresh device state --------------------------------
    # Everything below must be provable from a cold board, so the previous
    # run's directories go first: a resident cache that "works" only because a
    # predecessor left something behind is exactly the failure being excluded.
    from helion._compiler.qualcomm.hexagon_device import DeviceConfig
    cfg = DeviceConfig.from_env()
    wiped = hr._sh(hr._adb(cfg, "shell", f"rm -rf {cfg.remote_dir}; echo wiped"),
                   "wipe-device")
    print(f"== fresh start: {cfg.remote_dir} {wiped.strip()} ==", flush=True)
    rep["fresh_device_dir"] = cfg.remote_dir

    # ---------------- protocol handshake --------------------------------
    print("== protocol v3 handshake ==", flush=True)
    saved = hr.RUNNER_PROTOCOL_VERSION
    rr0 = dr.HexagonDeviceRunner()
    try:
        # a v3 host opens normally...
        w0, ws0, a0, s0 = _case(*PERF, api.LAYOUT_Q8)
        h0 = api.prepare_hexagon_weight(w0, ws0, layout=api.LAYOUT_Q8)
        o0 = run(rr0, a0, s0, h0)
        record("state_matrix", "v3 host opens a v3 runner",
               o0.helion_route_evidence["rpc_count"], 1)
        # ...and a v2 host must be REFUSED, not silently downgraded
        hr.RUNNER_PROTOCOL_VERSION = 2
        rr1 = dr.HexagonDeviceRunner()
        try:
            run(rr1, a0, s0, h0)
            got = "ACCEPTED"
        except Exception as e:
            got = "refused" if "protocol" in str(e).lower() else f"other: {e}"
        finally:
            hr.RUNNER_PROTOCOL_VERSION = saved
            rr1.close()
        record("state_matrix", "v2 host is refused by a v3 runner", got, "refused")
    finally:
        hr.RUNNER_PROTOCOL_VERSION = saved
        rr0.close()

    # ---------------- state matrix -------------------------------------
    print("== cache state matrix ==", flush=True)
    pm, pk, pn = PERF
    r = dr.HexagonDeviceRunner()
    try:
        w8, ws8, act8, asc8 = _case(pm, pk, pn, api.LAYOUT_Q8)
        h8 = api.prepare_hexagon_weight(w8, ws8, layout=api.LAYOUT_Q8)

        def ev(o):
            e = o.helion_route_evidence
            return (e["host_packed_cache_hit"], e["device_weight_resident_hit"],
                    e["device_weight_upload_bytes"])

        e1 = ev(run(r, act8, asc8, h8))
        record("state_matrix", "first handle: miss, full upload",
               e1, (False, False, len(h8.blob)))
        e2 = ev(run(r, act8, asc8, h8))
        record("state_matrix", "same handle again: hit, 0 B",
               e2, (True, True, 0))

        # only M changes -- the weight is untouched, so it must stay resident
        act_m = torch.from_numpy(np.random.default_rng(1).integers(
            0, 256, (2, pk)).astype(np.uint8))
        asc_m = torch.ones(2, dtype=torch.float32)
        e3 = ev(run(r, act_m, asc_m, h8))
        record("state_matrix", "only M changes: still hit, 0 B",
               e3, (True, True, 0))

        # different weight bytes -> different handle -> miss and swap
        w8b = w8.clone()
        w8b[0, 0] = (int(w8b[0, 0]) ^ 0x3F) - 128 if int(w8b[0, 0]) > 0 else 7
        h8b = api.prepare_hexagon_weight(w8b, ws8, layout=api.LAYOUT_Q8)
        assert h8b.cache_id != h8.cache_id, "changed weight kept its cache id"
        e4 = ev(run(r, act8, asc8, h8b))
        record("state_matrix", "weight changed: miss, re-upload",
               e4, (False, False, len(h8b.blob)))

        # different scale bytes -> also a different blob
        ws8b = ws8.clone()
        ws8b[0, 0] = float(ws8b[0, 0]) * 1.5 + 1e-7
        h8c = api.prepare_hexagon_weight(w8, ws8b, layout=api.LAYOUT_Q8)
        assert h8c.cache_id != h8.cache_id, "changed scale kept its cache id"
        e5 = ev(run(r, act8, asc8, h8c))
        record("state_matrix", "scale changed: miss, re-upload",
               e5, (False, False, len(h8c.blob)))

        # Q8 -> Q4 -> Q8 : one slot, so each switch evicts
        w4, ws4, act4, asc4 = _case(pm, pk, pn, api.LAYOUT_Q4)
        h4 = api.prepare_hexagon_weight(w4, ws4, layout=api.LAYOUT_Q4)
        o4 = run(r, act4, asc4, h4)
        o8 = run(r, act8, asc8, h8)
        record("state_matrix", "Q8->Q4: miss (layout switch)",
               ev(o4)[1:], (False, len(h4.blob)))
        record("state_matrix", "Q4->Q8: miss (layout switch back)",
               ev(o8)[1:], (False, len(h8.blob)))
        record("state_matrix", "Q4 ran under the Q4 mode",
               o4.helion_route_evidence["executed_mode"],
               o4.helion_route_evidence["compiled_mode"])
        record("state_matrix", "Q8 ran under the Q8 mode",
               o8.helion_route_evidence["executed_mode"],
               o8.helion_route_evidence["compiled_mode"])
        # Q4 and Q8 are different kernels => different builds => different
        # sessions, so each keeps its own slot. Evictions are counted per
        # session and reported from the device, not inferred here.
        record("state_matrix", "eviction count is device-reported",
               isinstance(o8.helion_route_evidence["device_weight_evictions"], int),
               True)
    finally:
        r.close()

    # ---------------- fail-loud negatives -------------------------------
    # Each corrupts the REAL weight_put payload in flight. Hand-rolled requests
    # get caught by whichever earlier guard they happen to miss, which looks
    # identical from the host and proves nothing -- so each case must fail at
    # the guard it names.
    print("== upload negatives (each must hit ITS OWN guard) ==", flush=True)
    real_request = hr.ResidentSession._request
    # ONE runner for all of them: each case either leaves the session alive (a
    # content rejection) or kills it (a transport abort), and a killed session is
    # replaced on the next call anyway. A fresh runner per case would recompile
    # the kernel six times for nothing.
    rrneg = dr.HexagonDeviceRunner()

    def neg(label, corrupt, expect, then_check_id=False):
        nonlocal ok
        armed = [False]
        detail, second = "", ""

        def patched(self, payload, timeout):
            if armed[0] and payload.get("op") == "weight_put":
                armed[0] = False
                payload = corrupt(self, dict(payload))
            return real_request(self, payload, timeout)

        w, ws, a, sc = _case(pm, pk, pn, api.LAYOUT_Q8)
        hh = api.prepare_hexagon_weight(w, ws, layout=api.LAYOUT_Q8)
        # a clean call first, so the corrupted upload is the ONLY novelty and
        # there is a resident weight that must not survive the rejection
        run(rrneg, a, sc, hh)
        sess = next(iter(rrneg._sessions.values()))
        try:
            hr.ResidentSession._request = patched
            armed[0] = True
            # force a re-upload of the same handle by dropping the host claim
            rrneg._device_ids.pop(hh.cache_id, None)
            sess.device_weight = None
            try:
                run(rrneg, a, sc, hh)
                caught, detail = False, "NO ERROR RAISED"
            except Exception as e:
                caught = True
                # A live runner's reason is in the reply it sent (and so in the
                # exception); only a dead one has anything on stderr.
                err = sess.stderr_text().strip()
                detail = err.splitlines()[-1][:120] if err else str(e)[-120:]
        finally:
            hr.ResidentSession._request = real_request
            armed[0] = False
        # After a rejected upload NOTHING may be resident. Two independent
        # checks, because either alone is weak: the host must not claim a
        # resident weight, and the DEVICE slot must really be empty -- which the
        # next successful upload proves by reporting that it evicted nothing.
        if then_check_id and caught:
            host_claims = sess.device_weight
            try:
                rrneg._device_ids.pop(hh.cache_id, None)
                run(rrneg, a, sc, hh)
                evicted = sess.last_put.get("evicted")
            except Exception as e2:
                evicted = f"reupload failed: {type(e2).__name__}"
            second = f"host_claim={host_claims!r} next_put_evicted={evicted}"
            if host_claims is not None or evicted != 0:
                second = "STALE: " + second
        right = (caught and expect in detail
                 and (not then_check_id or not second.startswith("STALE")))
        rep["negatives"].append({"case": label, "caught": caught,
                                 "reason": detail, "expected": expect,
                                 "after": second, "ok": bool(right)})
        ok &= right
        print(f"   {label:26s} right_guard={right}\n        {detail}"
              + (f"\n        after: {second}" if then_check_id else ""),
              flush=True)

    def _sha_lie(s, p):
        p["sha256"] = "0" * 64
        return p

    def _trunc(s, p):
        p["w_b64"] = p["w_b64"][:-8]
        return p

    def _short(s, p):
        p["w_bytes"] -= 1
        return p

    def _long(s, p):
        p["w_bytes"] += 1
        return p

    def _wrong_layout(s, p):
        p["layout"] = 2 if p["layout"] == 1 else 1
        return p

    def _wrong_shape(s, p):
        p["w_N"] = int(p["w_N"]) * 2
        return p

    neg("sha_mismatch", _sha_lie, "sha256 mismatch", then_check_id=True)
    neg("truncated_b64", _trunc, "base64 decoded")
    neg("length_short_by_1", _short, "base64 decoded")
    neg("length_long_by_1", _long, "base64 decoded")
    neg("wrong_layout_id", _wrong_layout, "validator", then_check_id=True)
    neg("wrong_declared_shape", _wrong_shape, "validator", then_check_id=True)

    rrneg.close()

    # killed session: host cache still hits, device must miss and re-upload
    rr = dr.HexagonDeviceRunner()
    try:
        w, ws, a, sc = _case(pm, pk, pn, api.LAYOUT_Q8)
        hh = api.prepare_hexagon_weight(w, ws, layout=api.LAYOUT_Q8)
        run(rr, a, sc, hh)
        next(iter(rr._sessions.values())).kill_runner()
        try:
            run(rr, a, sc, hh)          # discovers the death, fails loud
        except Exception:
            pass
        o = run(rr, a, sc, hh)          # new session, empty device cache
        e = o.helion_route_evidence
        record("negatives", "kill: host hit, device miss+reupload",
               (e["host_packed_cache_hit"], e["device_weight_resident_hit"],
                e["device_weight_upload_bytes"]),
               (True, False, len(hh.blob)))
    finally:
        rr.close()

    # ---------------- resources ------------------------------------------
    print("== resource gate ==", flush=True)
    rr = dr.HexagonDeviceRunner()
    try:
        w, ws, a, sc = _case(pm, pk, pn, api.LAYOUT_Q8)
        hA = api.prepare_hexagon_weight(w, ws, layout=api.LAYOUT_Q8)
        w2, ws2, _, _ = _case(pm, pk, pn, api.LAYOUT_Q8, seed=99)
        hB = api.prepare_hexagon_weight(w2, ws2, layout=api.LAYOUT_Q8)
        run(rr, a, sc, hA)
        sess = next(iter(rr._sessions.values()))

        def fd_now():
            return int(run(rr, a, sc, hA).helion_route_evidence["fd_count"])

        for _ in range(100):
            run(rr, a, sc, hA)
        fd_same = fd_now()
        for _ in range(20):
            run(rr, a, sc, hA)
            run(rr, a, sc, hB)
        fd_alt = fd_now()
        st = sess.close()
        leak = int(st["rpcmem_alloc"]) - int(st["rpcmem_free"])
        dom = int(st["domain_open"]) - int(st["domain_close"])
        rep["resources"] = {
            "fd_after_100_same": fd_same, "fd_after_20_alternations": fd_alt,
            "rpcmem_alloc": st["rpcmem_alloc"], "rpcmem_free": st["rpcmem_free"],
            "rpcmem_outstanding_at_close": leak,
            "domain_open": st["domain_open"], "domain_close": st["domain_close"],
            "slot_puts": st.get("slot_puts"), "slot_hits": st.get("slot_hits"),
            "slot_evictions": st.get("slot_evictions"),
        }
        good = fd_same == fd_alt and leak == 0 and dom == 0
        ok &= good
        print(f"   fd 100x same={fd_same} 20x alternating={fd_alt}  "
              f"rpcmem outstanding={leak}  domain={dom}  "
              f"{'OK' if good else 'FAIL'}", flush=True)
        print(f"   slot puts={st.get('slot_puts')} hits={st.get('slot_hits')} "
              f"evictions={st.get('slot_evictions')}", flush=True)
    finally:
        rr.close()

    # ---------------- numerics -------------------------------------------
    print("== judge-3 through the public API (Q8 + Q4) ==", flush=True)
    r = dr.HexagonDeviceRunner()
    try:
        for (m, k, n) in SHAPES:
            for layout, name in ((api.LAYOUT_Q8, "Q8"), (api.LAYOUT_Q4, "Q4")):
                w, ws, act, asc = _case(m, k, n, layout)
                h = api.prepare_hexagon_weight(w, ws, layout=layout)
                host = api.hexagon_quantized_matmul(act, asc, h, execution="host")
                slow = run(r, act, asc, h, path="slow")
                fast = run(r, act, asc, h, path="fast")
                e = fast.helion_route_evidence
                part = (q4m.reference_partial(act.numpy(), w.numpy())
                        if layout == api.LAYOUT_Q4
                        else q8m.reference_partial(act.numpy(), w.numpy()))
                v = qe.envelope_verdict(fast.numpy(), slow.numpy(), part,
                                        ws.numpy(), asc.numpy())
                bit = jd.mismatch_report_2d(slow.numpy(), host.numpy())
                good = (bit == "bit-exact" and v["passes"]
                        and e["fallback_lanes"] == 0
                        and e["partial_ddr_bytes"] == 0
                        and e["canary_ok"] is not False
                        and e["rpc_count"] == 1
                        and fast.is_contiguous() and fast.dtype == torch.float32)
                ok &= good
                rep["judge"].append({"shape": [m, k, n], "layout": name,
                                     "host_vs_scalar": bit,
                                     "envelope_max": v["max_ratio"],
                                     "ok": bool(good)})
                print(f"   M{m} K{k} N{n} {name}: bit={bit == 'bit-exact'} "
                      f"env={v['max_ratio']:.3e} rpc={e['rpc_count']} "
                      f"{'OK' if good else 'FAIL'}", flush=True)

        # Subnormal: the device's fallback count must match a prediction the
        # host makes independently, and those lanes must be bit-equal to scalar.
        # The corpus is the M5-G one -- sparse subnormal WEIGHT SCALES. An
        # earlier attempt here scaled every scale down instead, which makes the
        # host predict every lane while the device counts almost none: that
        # corpus is outside the regime the counter describes, so it measured the
        # test's construction rather than the kernel.
        m, k, n = 4, 512, 128
        w, ws, act, asc = _case(m, k, n, api.LAYOUT_Q8)
        ws_sub = ws.clone()
        ws_sub[0, ::7] = float(np.finfo(np.float32).tiny) / 4
        hs = api.prepare_hexagon_weight(w, ws_sub, layout=api.LAYOUT_Q8)
        slow = run(r, act, asc, hs, path="slow")
        fast = run(r, act, asc, hs, path="fast")
        pred = qe.predict_fallback_lanes(
            q8m.reference_partial(act.numpy(), w.numpy()), ws_sub.numpy(),
            asc.numpy(), slow.numpy())
        want_fb = int(pred["any"].sum())
        got_fb = fast.helion_route_evidence["fallback_lanes"]
        bits = np.array_equal(fast.numpy()[pred["any"]].view(np.uint32),
                              slow.numpy()[pred["any"]].view(np.uint32))
        good = got_fb == want_fb and want_fb > 0 and bits
        ok &= good
        rep["judge"].append({"case": "subnormal_fallback",
                             "predicted_lanes": want_fb, "device_lanes": got_fb,
                             "fallback_lanes_bit_equal_scalar": bool(bits),
                             "ok": bool(good)})
        print(f"   subnormal: predicted={want_fb} device={got_fb} "
              f"bit-equal-to-scalar={bits} {'OK' if good else 'FAIL'}", flush=True)

        # A reply LARGER than the runner's 1 MB stdout buffer. The buffer is a
        # performance change and must not have become a correctness premise, so
        # a shape whose encoded reply exceeds it has to come back whole and
        # correct rather than stalling at the buffer edge.
        lm, lk, ln = 512, 256, 512
        w, ws, act, asc = _case(lm, lk, ln, api.LAYOUT_Q8)
        hl_ = api.prepare_hexagon_weight(w, ws, layout=api.LAYOUT_Q8)
        enc = (lm * ln * 4 + 2) // 3 * 4
        t0 = time.perf_counter()
        big = run(r, act, asc, hl_, path="slow")
        big_us = (time.perf_counter() - t0) * 1e6
        big_host = api.hexagon_quantized_matmul(act, asc, hl_, execution="host")
        big_bit = jd.mismatch_report_2d(big.numpy(), big_host.numpy())
        good = (big_bit == "bit-exact" and enc > (1 << 20)
                and tuple(big.shape) == (lm, ln))
        ok &= good
        rep["judge"].append({"case": "reply_larger_than_stdout_buffer",
                             "shape": [lm, lk, ln], "encoded_reply_bytes": enc,
                             "stdout_buffer_bytes": 1 << 20,
                             "host_vs_device": big_bit, "us": big_us,
                             "ok": bool(good)})
        print(f"   big reply: {enc} B encoded (> 1 MB buffer) "
              f"host_vs_device={big_bit} {big_us:.0f} us "
              f"{'OK' if good else 'FAIL'}", flush=True)

        # ...and one past the DECLARED ceiling must fail loud, not find an edge
        try:
            sess = next(iter(r._sessions.values()))
            sess.invoke("toobig", [(b"", 0)], hr.MAX_REPLY_BYTES,
                        r.io / "toobig.bin", inline_out=True)
            cap = "ACCEPTED"
        except Exception as e:
            cap = "refused" if "reply limit" in str(e) else f"other: {e}"
        record("judge", "reply over the declared cap is refused", cap, "refused")
    finally:
        r.close()

    # ---------------- adb + wall clock ------------------------------------
    print("== adb processes per warm call ==", flush=True)
    r = dr.HexagonDeviceRunner()
    try:
        w, ws, act, asc = _case(pm, pk, pn, api.LAYOUT_Q8)
        h = api.prepare_hexagon_weight(w, ws, layout=api.LAYOUT_Q8)

        t_cold0 = time.perf_counter()
        first = run(r, act, asc, h)
        cold_us = (time.perf_counter() - t_cold0) * 1e6
        upload_us = None

        counts: dict[str, int] = defaultdict(int)
        real_sh = hr._sh

        def counting_sh(cmd, step):
            counts[step] += 1
            return real_sh(cmd, step)

        for _ in range(9):
            run(r, act, asc, h)
        hr._sh = counting_sh
        try:
            n_calls = 10
            upload_bytes = 0
            for _ in range(n_calls):
                o = run(r, act, asc, h)
                upload_bytes += o.helion_route_evidence["device_weight_upload_bytes"]
        finally:
            hr._sh = real_sh
        per_call = {kk: vv / n_calls for kk, vv in counts.items()}
        total = sum(per_call.values())
        rep["adb"] = {"per_call": per_call, "total_per_call": total,
                      "warm_upload_bytes_total": upload_bytes}
        good = total == 0 and upload_bytes == 0
        ok &= good
        print(f"   adb processes per warm call: {total:.1f} ({dict(per_call)})",
              flush=True)
        print(f"   warm blob upload bytes over {n_calls} calls: {upload_bytes}  "
              f"{'OK' if good else 'FAIL'}", flush=True)

        print("== wall clock ==", flush=True)
        wall, invoke = [], []
        for i in range(10 + args.iters):
            t0 = time.perf_counter()
            o = run(r, act, asc, h)
            if i >= 10:
                wall.append((time.perf_counter() - t0) * 1e6)
                invoke.append(o.helion_route_evidence["invoke_us"])
        hostt = []
        for _ in range(5):
            api.hexagon_quantized_matmul(act, asc, h, execution="host")
        for _ in range(args.iters):
            t0 = time.perf_counter()
            api.hexagon_quantized_matmul(act, asc, h, execution="host")
            hostt.append((time.perf_counter() - t0) * 1e6)
        ws_ = stats(wall)
        iv = stats(invoke)
        rep["wallclock"] = {
            "shape": list(PERF),
            "cold_first_call_us": cold_us,
            "warm_api_wall_us": ws_, "device_invoke_us": iv,
            "host_us": stats(hostt),
            "baseline_us": BASELINE_US, "t1_wall_us": T1_WALL_US,
            "t1_invoke_us": T1_INVOKE_US,
            "speedup_vs_baseline": BASELINE_US / ws_["median"],
            "speedup_vs_t1": T1_WALL_US / ws_["median"],
            "invoke_vs_t1_ratio": iv["median"] / T1_INVOKE_US,
        }
        print(f"   cold  first call        {cold_us:9.0f} us "
              f"(includes weight_put of {len(h.blob)} B)", flush=True)
        print(f"   warm  api wall  median={ws_['median']:9.0f} "
              f"p10={ws_['p10']:9.0f} p90={ws_['p90']:9.0f} us", flush=True)
        print(f"   warm  invoke    median={iv['median']:9.0f} "
              f"p10={iv['p10']:9.0f} p90={iv['p90']:9.0f} us", flush=True)
        print(f"   host            median={statistics.median(hostt):9.0f} us",
              flush=True)
        print(f"   vs 173.0 ms baseline: {BASELINE_US / ws_['median']:.2f}x   "
              f"vs T1: {T1_WALL_US / ws_['median']:.2f}x   "
              f"invoke vs T1: {iv['median'] / T1_INVOKE_US:.3f}x", flush=True)

        gates = {
            "warm_adb_spawns_zero": total == 0,
            "warm_upload_bytes_zero": upload_bytes == 0,
            "invoke_not_degraded_over_10pct": iv["median"] <= T1_INVOKE_US * 1.10,
            "at_least_4x_vs_baseline": ws_["median"] <= BASELINE_US / 4,
            "target_35ms_or_less": ws_["median"] <= 35000.0,
        }
        rep["gates"] = gates
        for kk, vv in gates.items():
            print(f"   gate {kk:34s} {'PASS' if vv else 'FAIL'}", flush=True)
        # the 35 ms target is a target; the others are exits
        ok &= all(v for kk, v in gates.items() if kk != "target_35ms_or_less")
    finally:
        r.close()

    rep["all_green"] = bool(ok)
    Path(args.out).write_text(json.dumps(rep, indent=2, default=str))
    print(f"\nreport -> {args.out}   all_green={ok}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
