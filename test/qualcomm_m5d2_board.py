"""M5-D2.2 board driver: the qf32 HVX epilogue, judged against the scalar gold.

Run:  python test/qualcomm_m5d2_board.py [--out report.json]

Three paths: D1 scalar (bit-judged, the gold), fast_fake, and true qf32 HVX
(envelope-judged under V73_QF32_EPILOGUE). Plus the fallback contract: lanes
outside the qf32 domain must be recomputed in the D1 order and come out
bit-identical, and the device's fallback tally must match an independent host
prediction -- a kernel that never fell back would otherwise report zero and look
compliant.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import uuid
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from helion._compiler.qualcomm import f32_epilogue as ep
from helion._compiler.qualcomm import numerics_status as ns
from helion._compiler.qualcomm import pack_format as pf
from helion._compiler.qualcomm import qf32_envelope as qe
from helion._compiler.qualcomm.device import hexagon_cross as hx
from helion._compiler.qualcomm.device import hexagon_runner as hr
from helion._compiler.qualcomm.hexagon_device import DeviceConfig

import qualcomm_m5b_board as m5b
import qualcomm_m5ba_guard as ba
import qualcomm_m5b_judge as j8
import qualcomm_m5d_board as m5d
import qualcomm_m5d_judge as jd
from qualcomm_pack_reference import coord_weight

SHAPES = m5d.SHAPES
SC_Q8 = ep.MODE_Q8_PARTIAL_EPILOGUE_F32_V1
HV_Q8 = ep.MODE_Q8_PARTIAL_EPILOGUE_F32_HVX_V1
HV_Q4 = ep.MODE_Q4_PARTIAL_EPILOGUE_F32_HVX_V1
PERF_SHAPE = (8, 2048, 512)


def build(mode, root, sdk, counters=False, mutate=None):
    hvx = mode in ep.HVX_MODES
    kernel = ep.kernel_c(hvx=hvx)
    if mutate is not None:
        before = kernel
        kernel = mutate(kernel)
        assert kernel != before, "negative control did not mutate the kernel"
    res = hx.cross_compile_skel(kernel, ep.adapter_c(mode, with_counters=counters),
                                root / f"sk_{mode}_{counters}_{uuid.uuid4().hex[:6]}")
    j8.entry_disassembly(res.so_path, sdk,
                         "f32_epilogue_hvx" if hvx else "f32_epilogue_scalar")
    return res.so_path, f"m5d2_{mode}_{res.build_id[:8]}"


def run(cfg, built, runner, partial, blob, ascale, m, k, n, tmp, mode, counters=False):
    so, bid = built
    rid = "x" + uuid.uuid4().hex[:10]
    extra = ep.FB_SLOTS * 4 if counters else 0
    ob = ep.out_bytes(m, n) + extra
    local = tmp / f"{rid}_o.bin"
    local.unlink(missing_ok=True)
    r = hr.run_on_device(
        cfg, so, runner, rid, bid,
        [(m5b._write(tmp / f"{rid}_p.bin", partial.astype(np.int32).tobytes()),
          partial.size * 4),
         (m5b._write(tmp / f"{rid}_b.bin", blob), len(blob)),
         (m5b._write(tmp / f"{rid}_a.bin", ascale.astype(np.float32).tobytes()),
          ascale.size * 4)],
        ob, local, mode=mode, M=m, N=n, K=k)
    if r.rpc_rc != 0:
        return r.rpc_rc, None, None
    raw = local.read_bytes()
    vals = np.frombuffer(raw[: m * n * 4], np.float32).reshape(m, n)
    cnt = (np.frombuffer(raw[m * n * 4:], np.int32).tolist() if counters else None)
    return 0, vals, cnt


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/m5d2_report.json")
    ap.add_argument("--perf-iters", type=int, default=50)
    args = ap.parse_args()
    cfg = DeviceConfig.from_env()
    sdk = Path(os.environ["HEXAGON_SDK_ROOT"])
    root = Path(tempfile.mkdtemp(prefix="helion_m5d2_"))
    tmp = root / "io"
    tmp.mkdir()
    runner = hr.build_runner(root / "runner").path
    rep: dict[str, object] = {"device": cfg.device, "envelope": {}, "real": [],
                              "synthetic": [], "fallback": [], "cross": [],
                              "negative_controls": [], "guards": [],
                              "evidence": {}, "perf": {}, "numerics": {}}
    ok = True

    print("== building ==", flush=True)
    sc8 = build(SC_Q8, root, sdk)
    hv8 = build(HV_Q8, root, sdk)
    hv8c = build(HV_Q8, root, sdk, counters=True)
    hv4c = build(HV_Q4, root, sdk, counters=True)
    body = j8.entry_disassembly(hv8[0], sdk, "f32_epilogue_hvx").lower()
    ev = {"qf32": body.count("qf32"), "conv_w2sf": body.count("=vw") + body.count("w2sf"),
          "vmemu": body.count("vmemu"), "sfadd_fallback": body.count("sfadd"),
          "sfmpy_fallback": body.count("sfmpy"),
          "fma": body.count("sffma") + body.count("vmpyacc")}
    viol = []
    if not ev["qf32"]:
        viol.append("no qf32 vector arithmetic -- the fast path degenerated")
    if not ev["vmemu"]:
        viol.append("no vector load/store")
    if ev["fma"]:
        viol.append("FMA present -- -ffp-contract=off defeated")
    if not ev["sfadd_fallback"]:
        viol.append("no scalar fallback branch present")
    rep["evidence"] = {"counts": ev, "violations": viol}
    ok &= not viol
    print(f"   hvx: {ev}" + (f"  VIOLATIONS={viol}" if viol else "  OK"), flush=True)

    # --- real shapes ---------------------------------------------------------
    print("== real shapes: scalar(gold) vs qf32 HVX under V73_QF32_EPILOGUE ==",
          flush=True)
    q8p = m5b.build_variant("hvx", root, sdk)
    ctx = {}
    for (m, k, n) in SHAPES:
        d = k // pf.K_BLOCK
        act, w, _ = m5b.make_case(m, k, n)
        ws, a = m5d.real_scales(d, n), m5d.act_scales(m)
        blob = pf.build_blob(torch.from_numpy(w), torch.from_numpy(ws))
        _, part = m5b.run_case(cfg, q8p[0], runner, q8p[1], act, blob, m, k, n, tmp)
        rc_s, gold, _ = run(cfg, sc8, runner, part, blob, a, m, k, n, tmp, SC_Q8)
        rc_h, got, _ = run(cfg, hv8, runner, part, blob, a, m, k, n, tmp, HV_Q8)
        _, _, cnt = run(cfg, hv8c, runner, part, blob, a, m, k, n, tmp, HV_Q8, True)
        v = qe.envelope_verdict(got, gold, part, ws, a)
        e = {"shape": [m, k, n], "D": d, "rc": [rc_s, rc_h], **v,
             "counters": dict(zip(ep.FB_NAMES, cnt)) if cnt else None,
             "scalar_bit_vs_host": jd.mismatch_report_2d(
                 gold, ep.reference_fp32_ops(part, ws, a))}
        fb = sum(cnt[2:]) if cnt else -1
        e["fallback_lanes"] = fb
        ok &= v["passes"] and e["scalar_bit_vs_host"] == "bit-exact" and fb == 0
        rep["real"].append(e)
        ctx[(m, k, n)] = (part, ws, a, blob, gold)
        print(f"   M{m} K{k} N{n}: max_ratio={v['max_ratio']:.4f} "
              f"p50={v['p50']:.2e} p90={v['p90']:.2e} p99={v['p99']:.2e} "
              f"fallback={fb} new_nan/inf={v['new_nan']}/{v['new_inf']}", flush=True)

    # --- synthetic incl. the fallback domain ---------------------------------
    print("== synthetic + fallback domain ==", flush=True)
    tiny = np.float32(np.finfo(np.float32).tiny)
    for label, m, d, n, p, ws, a in m5d_cases(tiny):
        k = d * pf.K_BLOCK
        blob = pf.build_blob(torch.from_numpy(coord_weight(k, n)), torch.from_numpy(ws))
        rc_s, gold, _ = run(cfg, sc8, runner, p, blob, a, m, k, n, tmp, SC_Q8)
        rc_h, got, cnt = run(cfg, hv8c, runner, p, blob, a, m, k, n, tmp, HV_Q8, True)
        if rc_s != 0 or rc_h != 0:
            rep["synthetic"].append({"case": label, "rc": [rc_s, rc_h]})
            ok = False
            print(f"   {label:26s} rc={rc_s}/{rc_h}", flush=True)
            continue
        pred = qe.predict_fallback_lanes(p, ws, a, gold)
        want_fb = int(pred["any"].sum())
        got_fb = sum(cnt[2:])
        v = qe.envelope_verdict(got, gold, p, ws, a)
        # lanes that fell back must be bit-identical to the scalar gold
        fb_bits_ok = bool(np.array_equal(got[pred["any"]].view(np.uint32),
                                         gold[pred["any"]].view(np.uint32)))
        e = {"case": label, "D": d, "max_ratio": v["max_ratio"],
             "fallback_predicted": want_fb, "fallback_device": got_fb,
             "fallback_bit_exact_vs_scalar": fb_bits_ok,
             "counters": dict(zip(ep.FB_NAMES, cnt))}
        good = v["passes"] and fb_bits_ok and got_fb == want_fb
        e["ok"] = good
        ok &= good
        rep["synthetic"].append(e)
        print(f"   {label:26s} max_ratio={v['max_ratio']:.4f} "
              f"fallback dev={got_fb} host={want_fb} bitexact={fb_bits_ok} "
              f"-> {'OK' if good else 'FAIL'}", flush=True)

    # --- Q4/Q8 equivalence through the HVX epilogue --------------------------
    print("== Q4/Q8 equivalence through HVX ==", flush=True)
    import qualcomm_m5c_board as m5c
    q4p = m5c.build_variant("hvx", root, sdk)
    for (m, k, n) in ((1, 256, 64), (4, 512, 128), (8, 2048, 512)):
        d = k // pf.K_BLOCK
        w = m5c.q4_weight(k, n)
        act, _, _ = m5c.make_case(m, k, n)
        ws, a = m5d.real_scales(d, n), m5d.act_scales(m)
        b8 = pf.build_blob(torch.from_numpy(w), torch.from_numpy(ws))
        b4 = pf.build_blob(torch.from_numpy(w), torch.from_numpy(ws),
                           layout_id=pf.LAYOUT_HELION_Q4X4X2_KBLOCK_V1)
        _, p8 = m5b.run_case(cfg, q8p[0], runner, q8p[1], act, b8, m, k, n, tmp)
        _, p4 = m5c.run_case(cfg, q4p[0], runner, q4p[1], act, b4, m, k, n, tmp)
        _, o8, _ = run(cfg, hv8c, runner, p8, b8, a, m, k, n, tmp, HV_Q8, True)
        _, o4, _ = run(cfg, hv4c, runner, p4, b4, a, m, k, n, tmp, HV_Q4, True)
        same = o8 is not None and o4 is not None and np.array_equal(
            o8.view(np.uint32), o4.view(np.uint32))
        rep["cross"].append({"shape": [m, k, n], "identical_bits": bool(same)})
        ok &= same
        print(f"   M{m} K{k} N{n}: identical={same}", flush=True)

    # --- negative controls ---------------------------------------------------
    print("== negative controls (must EXCEED the envelope) ==", flush=True)
    m, k, n = 4, 2048, 64
    part, ws, a, blob, gold = ctx[(m, k, n)]
    MUT = {
        "drop_one_d_term": lambda s: s.replace(
            "for (int d = 0; d < D; ++d) {              /* strictly ascending */",
            "for (int d = 0; d < D - (D > 1); ++d) {"),
        "wscale_index": lambda s: s.replace(
            "HVX_Vector vw = *(const HVX_UVector*)(wscale + (long)d * N + n0);",
            "HVX_Vector vw = *(const HVX_UVector*)(wscale + (long)((d + 1) % D) * N + n0);"),
        "ascale_missing": lambda s: s.replace(
            "HVX_Vector vo = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(acc, va));",
            "HVX_Vector vo = acc;"),
        "dblock_misindex": lambda s: s.replace(
            "*(const HVX_UVector*)(partial + (long)(m * D + d) * N + n0));",
            "*(const HVX_UVector*)(partial + (long)(m * D + (D - 1 - d)) * N + n0));"),
        "output_stride": lambda s: s.replace(
            "*(HVX_UVector*)(out + m * N + n0) = vo;",
            "*(HVX_UVector*)(out + ((m + 1) % M) * N + n0) = vo;"),
        # BOTH subnormal guards, not one: the kernel checks the accumulator AND
        # the final product independently, so disabling either alone is covered
        # by the other and the control reports "not caught" on a kernel that is
        # actually fine. Defence in depth defeats a half-measure control.
        "skip_subnormal_fallback": lambda s: s.replace(
            "if (hepi_is_tiny_nonzero(accbuf[j])) reason = 5;",
            "if (0) reason = 5;").replace(
            "else if (hepi_is_tiny_nonzero(out[m * N + n])) reason = 5;",
            "else if (0) reason = 5;"),
    }
    # The subnormal control needs a corpus that HAS subnormal lanes; on the real
    # shape it changes nothing and would report "not caught" while the kernel is
    # fine. Each control is paired with a corpus that can falsify it, and the
    # premise is asserted rather than assumed.
    sub_m, sub_d, sub_n = 4, 1, 64
    sub_k = sub_d * pf.K_BLOCK
    sub_p = np.ones((sub_m, sub_d, sub_n), np.int32)
    sub_ws = np.full((sub_d, sub_n), np.float32(1e-30), np.float32)
    sub_a = np.full(sub_m, np.float32(1e-8), np.float32)
    sub_blob = pf.build_blob(torch.from_numpy(coord_weight(sub_k, sub_n)),
                             torch.from_numpy(sub_ws))
    _, sub_gold, _ = run(cfg, sc8, runner, sub_p, sub_blob, sub_a,
                         sub_m, sub_k, sub_n, tmp, SC_Q8)
    sub_pred = int(qe.predict_fallback_lanes(sub_p, sub_ws, sub_a, sub_gold)["any"].sum())
    if sub_pred == 0:
        raise AssertionError(
            "the subnormal corpus triggers no fallback lanes, so "
            "skip_subnormal_fallback cannot fail -- running it would prove nothing")
    print(f"   (precondition: subnormal corpus has {sub_pred} fallback lanes)",
          flush=True)
    CORPUS = {"skip_subnormal_fallback":
              (sub_p, sub_ws, sub_a, sub_blob, sub_gold, sub_m, sub_k, sub_n)}

    for name, mut in MUT.items():
        cp, cws, ca, cblob, cgold, cm, ck, cn = CORPUS.get(
            name, (part, ws, a, blob, gold, m, k, n))
        so_b = build(HV_Q8, root, sdk, mutate=mut)
        rc, got, _ = run(cfg, so_b, runner, cp, cblob, ca, cm, ck, cn, tmp, HV_Q8)
        if rc != 0 or got is None:
            caught, detail = True, f"rc={rc}"
        else:
            v = qe.envelope_verdict(got, cgold, cp, cws, ca)
            # a fallback-domain control is caught by BIT inequality against the
            # scalar gold, not by the envelope -- the envelope does not apply
            # outside the qf32 domain in the first place
            bits_differ = not np.array_equal(got.view(np.uint32),
                                             cgold.view(np.uint32))
            caught = (not v["passes"]) or (name in CORPUS and bits_differ)
            detail = f"max_ratio={v['max_ratio']:.3e} bits_differ={bits_differ}"
        rep["negative_controls"].append({"name": name, "caught": bool(caught),
                                         "detail": detail})
        ok &= caught
        print(f"   {name:24s} caught={caught}  {detail}", flush=True)

    # judge self-test: gold + (B + 1 ULP) must be rejected
    b = qe.envelope_bound(part, ws, a, gold)
    poisoned = (gold.astype(np.float64) + b * 1.0000001).astype(np.float32)
    poisoned = np.nextafter(poisoned, np.float32(np.inf))
    vpo = qe.envelope_verdict(poisoned, gold, part, ws, a)
    rep["judge_self_test"] = {"rejects_bound_plus_ulp": bool(not vpo["passes"]),
                              "max_ratio": vpo["max_ratio"]}
    ok &= not vpo["passes"]
    print(f"   judge self-test: B+1ULP rejected={not vpo['passes']} "
          f"(ratio {vpo['max_ratio']:.3f})", flush=True)

    # --- guards --------------------------------------------------------------
    print("== memory guardrails ==", flush=True)
    pattern = ba.canary_pattern()
    for (m2, k2, n2) in SHAPES:
        part2, ws2, a2, blob2, _ = ctx[(m2, k2, n2)]
        dump = tmp / ("g" + uuid.uuid4().hex[:8])
        rid = "gd" + uuid.uuid4().hex[:8]
        pb = part2.astype(np.int32).tobytes()
        abz = a2.astype(np.float32).tobytes()
        r = hr.run_on_device(cfg, hv8[0], runner, rid, hv8[1],
                             [(m5b._write(tmp / f"{rid}p.bin", pb), len(pb)),
                              (m5b._write(tmp / f"{rid}b.bin", blob2), len(blob2)),
                              (m5b._write(tmp / f"{rid}a.bin", abz), len(abz))],
                             ep.out_bytes(m2, n2), tmp / f"{rid}o.bin",
                             mode=HV_Q8, M=m2, N=n2, K=k2, dump_io=dump)
        b0, c0 = ba.split_dump(dump / "in0.post", len(pb))
        b1, c1 = ba.split_dump(dump / "in1.post", len(blob2))
        b2, c2 = ba.split_dump(dump / "in2.post", len(abz))
        _bo, co = ba.split_dump(dump / "out0.post", ep.out_bytes(m2, n2))
        g = {"shape": [m2, k2, n2],
             "sha": [hashlib.sha256(b0).hexdigest() == hashlib.sha256(pb).hexdigest(),
                     hashlib.sha256(b1).hexdigest() == hashlib.sha256(blob2).hexdigest(),
                     hashlib.sha256(b2).hexdigest() == hashlib.sha256(abz).hexdigest()],
             "canaries": [c0 == pattern, c1 == pattern, c2 == pattern, co == pattern]}
        g["ok"] = all(g["sha"]) and all(g["canaries"]) and r.rpc_rc == 0
        ok &= g["ok"]
        rep["guards"].append(g)
        print(f"   M{m2} K{k2} N{n2}: sha={g['sha']} canaries={g['canaries']}", flush=True)

    # --- performance ---------------------------------------------------------
    print("== performance ==", flush=True)
    pm, pk, pn = PERF_SHAPE
    part, ws, a, blob, _ = ctx[PERF_SHAPE]
    pp = m5b._write(tmp / "pp.bin", part.astype(np.int32).tobytes())
    pb = m5b._write(tmp / "pb.bin", blob)
    pa = m5b._write(tmp / "pa.bin", a.astype(np.float32).tobytes())
    ob = ep.out_bytes(pm, pn)
    samples = {}
    for label, bt, md in (("scalar", sc8, SC_Q8), ("hvx", hv8, HV_Q8)):
        sess = hr.ResidentSession(cfg, bt[0], runner, bt[1])
        sess.open()
        try:
            s = []
            for i in range(10 + args.perf_iters):
                r = sess.invoke(f"p{i}", [(pp, part.size * 4), (pb, len(blob)),
                                          (pa, a.size * 4)], ob, tmp / "po.bin",
                                mode=md, M=pm, N=pn, K=pk, timeout=300.0)
                if i >= 10 and r.rpc_rc == 0:
                    s.append(hr.invoke_us(r.status))
            samples[label] = s
        finally:
            sess.close()
        print(f"   {label:7s} {j8.percentiles(samples[label])}", flush=True)
    st = {k2: j8.percentiles(v) for k2, v in samples.items()}
    speed = st["scalar"]["median"] / st["hvx"]["median"]
    rep["perf"] = {"shape": list(PERF_SHAPE), "raw": st, "speedup_raw_invoke": speed,
                   "gate_not_slower": bool(speed >= 1.0),
                   "gate_1p2x": bool(speed >= 1.2), "target_2x": bool(speed >= 2.0)}
    ok &= speed >= 1.0
    print(f"   raw invoke speedup = {speed:.2f}x "
          f"(>=1.0 required, >=1.2 for production, 2.0 target)", flush=True)

    status = (ns.QF32_EPILOGUE_VALIDATED_V73 if ok else ns.QF32_EPILOGUE_UNVALIDATED)
    rep["numerics"] = {
        "hvx_epilogue": status,
        "numerics_validated": bool(ok),
        "performance_production_ready": bool(speed >= 1.2),
        "production_ready": bool(ns.is_production_ready(status) and speed >= 1.2),
        "arch": "v73",
    }
    print(f"== numerics: {status}; perf_ready={speed >= 1.2}", flush=True)
    rep["all_green"] = bool(ok)
    Path(args.out).write_text(json.dumps(rep, indent=2))
    print(f"\nreport -> {args.out}   all_green={ok}")
    return 0 if ok else 1


def m5d_cases(tiny):
    """Synthetic cases, including ones that MUST trigger the scalar fallback."""
    rng = np.random.default_rng(41)
    out = []
    for d in (1, 2, 8):
        m, n = 4, 64
        p = rng.integers(-500_000, 500_000, (m, d, n)).astype(np.int32)
        if d > 1:
            p[:, 0, :] = 8_000_000
            p[:, 1:, :] = rng.integers(1, 40, (m, d - 1, n))
        ws = m5d.real_scales(d, n)
        out.append((f"D{d}_mixed", m, d, n, p, ws, m5d.act_scales(m)))
        pc = np.zeros((m, d, n), np.int32)
        pc[:, 0, :] = 500_000_000
        if d > 1:
            pc[:, 1, :] = -500_000_000 + 3
        out.append((f"D{d}_cancel", m, d, n, pc, m5d.real_scales(d, n, 9),
                    m5d.act_scales(m, 3)))
        # SUBNORMAL weight scale -> must fall back
        ws_sub = m5d.real_scales(d, n, 23).copy()
        ws_sub[0, ::7] = np.float32(tiny / 4)
        out.append((f"D{d}_subnormal_wscale", m, d, n, p, ws_sub, m5d.act_scales(m)))
        # final product driven into the subnormal range -> must fall back
        ws_small = np.full((d, n), np.float32(1e-30), np.float32)
        a_small = np.full(m, np.float32(1e-8), np.float32)
        p_small = np.ones((m, d, n), np.int32)
        out.append((f"D{d}_subnormal_product", m, d, n, p_small, ws_small, a_small))
    return out


if __name__ == "__main__":
    sys.exit(main())
