"""M5-E board driver: the fused Q8/Q4 matmul, judged against the staged chain.

Run:  python test/qualcomm_m5e_board.py [--out report.json]

The fused kernel must not be a new numerical animal. Its scalar form has to be
BIT-IDENTICAL to `partial slow + D1 scalar epilogue`, and its HVX form has to be
bit-identical to `partial HVX + D2 HVX epilogue` -- because fusing is supposed to
change only WHERE the partial lives, never what it means. Only against the D1
scalar gold is the qf32 envelope allowed, and it is the same
``V73_QF32_EPILOGUE`` bound, not a second copy.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import time
import uuid
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from helion._compiler.qualcomm import f32_epilogue as ep
from helion._compiler.qualcomm import fused as fu
from helion._compiler.qualcomm import numerics_status as ns
from helion._compiler.qualcomm import pack_format as pf
from helion._compiler.qualcomm import q4_partial as q4m
from helion._compiler.qualcomm import q8_partial as q8m
from helion._compiler.qualcomm import qf32_envelope as qe
from helion._compiler.qualcomm.device import hexagon_cross as hx
from helion._compiler.qualcomm.device import hexagon_runner as hr
from helion._compiler.qualcomm.hexagon_device import DeviceConfig

import qualcomm_m5b_board as m5b
import qualcomm_m5ba_guard as ba
import qualcomm_m5b_judge as j8
import qualcomm_m5c_board as m5c
import qualcomm_m5d_board as m5d
import qualcomm_m5d_judge as jd
import qualcomm_m5d2_board as m5d2

SHAPES = m5d.SHAPES
PERF_SHAPE = (8, 2048, 512)
FQ8 = fu.MODE_Q8_FUSED_U8_F32_V1
FQ4 = fu.MODE_Q4_FUSED_U8_F32_V1


def build_fused(mode, root, sdk, hvx=True, counters=False, mutate=None):
    src = fu.kernel_c()
    if mutate is not None:
        before = src
        src = mutate(src)
        assert src != before, "negative control did not mutate the kernel"
    res = hx.cross_compile_skel(
        src, fu.adapter_c(mode, hvx=hvx, with_counters=counters),
        root / f"fu_{mode}_{hvx}_{counters}_{uuid.uuid4().hex[:6]}")
    j8.entry_disassembly(res.so_path, sdk, "fused_hvx" if hvx else "fused_scalar")
    return res.so_path, f"m5e_{mode}_{res.build_id[:8]}", res


def run_fused(cfg, built, runner, act, blob, ascale, m, k, n, tmp, mode,
              counters=False, dump=None):
    so, bid = built[0], built[1]
    rid = "f" + uuid.uuid4().hex[:10]
    extra = fu.CN_SLOTS * 4 if counters else 0
    ob = fu.out_bytes(m, n) + extra
    local = tmp / f"{rid}_o.bin"
    local.unlink(missing_ok=True)
    r = hr.run_on_device(
        cfg, so, runner, rid, bid,
        [(m5b._write(tmp / f"{rid}_a.bin", act.tobytes()), act.size),
         (m5b._write(tmp / f"{rid}_b.bin", blob), len(blob)),
         (m5b._write(tmp / f"{rid}_s.bin", ascale.astype(np.float32).tobytes()),
          ascale.size * 4)],
        ob, local, mode=mode, M=m, N=n, K=k, dump_io=dump)
    if r.rpc_rc != 0:
        return r.rpc_rc, None, None, r
    raw = local.read_bytes()
    vals = np.frombuffer(raw[: m * n * 4], np.float32).reshape(m, n)
    cnt = np.frombuffer(raw[m * n * 4:], np.int32).tolist() if counters else None
    return 0, vals, cnt, r


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/m5e_report.json")
    ap.add_argument("--perf-iters", type=int, default=50)
    args = ap.parse_args()
    cfg = DeviceConfig.from_env()
    sdk = Path(os.environ["HEXAGON_SDK_ROOT"])
    root = Path(tempfile.mkdtemp(prefix="helion_m5e_"))
    tmp = root / "io"
    tmp.mkdir()
    runner = hr.build_runner(root / "runner").path
    rep: dict[str, object] = {"device": cfg.device, "e1_scalar": [], "e2_hvx": [],
                              "cross": [], "no_materialisation": {}, "counters": [],
                              "negative_controls": [], "guards": [], "evidence": {},
                              "perf": {}, "numerics": {}, "build": {}}
    ok = True

    print("== building ==", flush=True)
    t0 = time.time()
    f8s = build_fused(FQ8, root, sdk, hvx=False)
    f8h = build_fused(FQ8, root, sdk, hvx=True)
    f8hc = build_fused(FQ8, root, sdk, hvx=True, counters=True)
    f4s = build_fused(FQ4, root, sdk, hvx=False)
    f4h = build_fused(FQ4, root, sdk, hvx=True)
    f4hc = build_fused(FQ4, root, sdk, hvx=True, counters=True)
    gen_c = len(fu.kernel_c())
    rep["build"] = {"generated_c_bytes": gen_c,
                    "skel_bytes_q8_hvx": f8h[0].stat().st_size,
                    "skel_bytes_q4_hvx": f4h[0].stat().st_size,
                    "compile_s_total": round(time.time() - t0, 2)}
    print(f"   generated C {gen_c}B  skel q8={f8h[0].stat().st_size}B "
          f"q4={f4h[0].stat().st_size}B  {rep['build']['compile_s_total']}s", flush=True)

    # --- no-materialisation evidence -----------------------------------------
    src = fu.kernel_c()
    big_arrays = re.findall(r"\[\s*(\d{4,})\s*\]", src)
    body = j8.entry_disassembly(f8h[0], sdk, "fused_hvx").lower()
    ev8 = {"vrmpy": body.count("vrmpy"), "qf32": body.count("qf32"),
           "conv_sf": body.count("=vw") + body.count("w2sf"),
           "vmemu_store": sum(1 for l in body.splitlines()
                              if "vmemu(" in l and ") =" in l),
           "fma": body.count("sffma") + body.count("vmpyacc")}
    body4 = j8.entry_disassembly(f4h[0], sdk, "fused_hvx").lower()
    ev4 = {**{k: v for k, v in (("vrmpy", body4.count("vrmpy")),
                                ("qf32", body4.count("qf32")),
                                ("vand", body4.count("vand(")),
                                ("vlsr", body4.count("vlsr(")),
                                ("vsub", body4.count("vsub(")),
                                ("fma", body4.count("sffma") + body4.count("vmpyacc")))}}
    viol = []
    if ev8["fma"] or ev4["fma"]:
        viol.append("FMA present")
    for nm, e in (("q8", ev8), ("q4", ev4)):
        if not e["vrmpy"]:
            viol.append(f"{nm}: no vrmpy")
        if not e["qf32"]:
            viol.append(f"{nm}: no qf32")
    if not ev4["vand"] or not ev4["vlsr"]:
        viol.append("q4: nibble mask/shift missing")
    # the only large static arrays may be the colsafe masks, never M*D*N
    rep["no_materialisation"] = {
        "large_static_arrays": sorted(set(big_arrays)),
        "declares_M_D_N_array": bool(re.search(r"\[\s*M\s*\*\s*D\s*\*\s*N", src)),
        "q8_disasm": ev8, "q4_disasm": ev4,
    }
    if rep["no_materialisation"]["declares_M_D_N_array"]:
        viol.append("an M*D*N partial array is declared")
    rep["evidence"] = {"violations": viol}
    ok &= not viol
    print(f"   q8 {ev8}\n   q4 {ev4}\n   static arrays {sorted(set(big_arrays))} "
          f"MDN_array={rep['no_materialisation']['declares_M_D_N_array']}"
          + (f"  VIOLATIONS={viol}" if viol else "  OK"), flush=True)

    # --- E1 + E2 -------------------------------------------------------------
    print("== E1 fused scalar == staged scalar ; E2 fused HVX == staged HVX ==",
          flush=True)
    q8p = m5b.build_variant("hvx", root, sdk)
    q8ps = m5b.build_variant("slow", root, sdk)
    q4p = m5c.build_variant("hvx", root, sdk)
    ep_sc = m5d2.build(m5d2.SC_Q8, root, sdk)
    ep_hv = m5d2.build(m5d2.HV_Q8, root, sdk)
    ctx = {}
    for (m, k, n) in SHAPES:
        d = k // pf.K_BLOCK
        act, w, _ = m5b.make_case(m, k, n)
        ws, a = m5d.real_scales(d, n), m5d.act_scales(m)
        blob = pf.build_blob(torch.from_numpy(w), torch.from_numpy(ws))
        # staged scalar chain
        _, part_s = m5b.run_case(cfg, q8ps[0], runner, q8ps[1], act, blob, m, k, n, tmp)
        _, staged_sc, _ = m5d2.run(cfg, ep_sc, runner, part_s, blob, a, m, k, n,
                                   tmp, m5d2.SC_Q8)
        # staged HVX chain
        _, part_h = m5b.run_case(cfg, q8p[0], runner, q8p[1], act, blob, m, k, n, tmp)
        _, staged_hv, _ = m5d2.run(cfg, ep_hv, runner, part_h, blob, a, m, k, n,
                                   tmp, m5d2.HV_Q8)
        rc1, fus_sc, _, _ = run_fused(cfg, f8s, runner, act, blob, a, m, k, n, tmp, FQ8)
        rc2, fus_hv, _, _ = run_fused(cfg, f8h, runner, act, blob, a, m, k, n, tmp, FQ8)
        _, _, cnt, _ = run_fused(cfg, f8hc, runner, act, blob, a, m, k, n, tmp, FQ8, True)
        e1 = jd.mismatch_report_2d(fus_sc, staged_sc)
        e2 = jd.mismatch_report_2d(fus_hv, staged_hv)
        v = qe.envelope_verdict(fus_hv, staged_sc, part_s, ws, a)
        entry = {"shape": [m, k, n], "D": d, "rc": [rc1, rc2],
                 "fused_scalar_vs_staged_scalar": e1,
                 "fused_hvx_vs_staged_hvx": e2,
                 "fused_hvx_vs_scalar_gold": {kk: v[kk] for kk in
                                              ("max_ratio", "p50", "p90", "p99",
                                               "new_nan", "new_inf", "passes")},
                 "counters": dict(zip(fu.CN_NAMES, cnt)) if cnt else None}
        good = (rc1 == 0 and rc2 == 0 and e1 == "bit-exact" and e2 == "bit-exact"
                and v["passes"] and cnt[fu.CN_FB] == 0
                and cnt[fu.CN_PARTIAL_BYTES] == 0)
        entry["ok"] = good
        ok &= good
        rep["e2_hvx"].append(entry)
        ctx[(m, k, n)] = (act, w, ws, a, blob, staged_sc, part_h)
        print(f"   M{m} K{k} N{n}: fused_sc==staged_sc:{e1=='bit-exact'} "
              f"fused_hv==staged_hv:{e2=='bit-exact'} "
              f"env_max_ratio={v['max_ratio']:.3e} fb={cnt[fu.CN_FB]} "
              f"partial_ddr={cnt[fu.CN_PARTIAL_BYTES]}B -> {'OK' if good else 'FAIL'}",
              flush=True)

    # --- Q4 fused ------------------------------------------------------------
    print("== Q4 fused + Q4/Q8 equivalence ==", flush=True)
    for (m, k, n) in ((1, 256, 64), (4, 512, 128), (8, 2048, 512)):
        d = k // pf.K_BLOCK
        w = m5c.q4_weight(k, n)
        act, _, _ = m5c.make_case(m, k, n)
        ws, a = m5d.real_scales(d, n), m5d.act_scales(m)
        b8 = pf.build_blob(torch.from_numpy(w), torch.from_numpy(ws))
        b4 = pf.build_blob(torch.from_numpy(w), torch.from_numpy(ws),
                           layout_id=pf.LAYOUT_HELION_Q4X4X2_KBLOCK_V1)
        rc4s, f4sc, _, _ = run_fused(cfg, f4s, runner, act, b4, a, m, k, n, tmp, FQ4)
        rc4h, f4hv, _, _ = run_fused(cfg, f4h, runner, act, b4, a, m, k, n, tmp, FQ4)
        rc8h, f8hv, _, _ = run_fused(cfg, f8h, runner, act, b8, a, m, k, n, tmp, FQ8)
        # qf32 vs IEEE: these two are SUPPOSED to differ, within the envelope.
        # Bit-exactness is the right gate for fused-vs-staged (same arithmetic),
        # not for HVX-vs-scalar.
        p4ref = q4m.reference_partial(act, w)
        v4 = qe.envelope_verdict(f4hv, f4sc, p4ref, ws, a)
        same_impl = (f"envelope max_ratio={v4['max_ratio']:.3e} passes={v4['passes']}")
        cross = (f4hv is not None and f8hv is not None and
                 np.array_equal(f4hv.view(np.uint32), f8hv.view(np.uint32)))
        good = (rc4s == 0 and rc4h == 0 and rc8h == 0 and cross
                and v4['passes'])
        rep["cross"].append({"shape": [m, k, n], "q4_hvx_vs_q4_scalar_envelope": same_impl,
                             "q4_equals_q8_bits": bool(cross), "ok": bool(good)})
        ok &= good
        print(f"   M{m} K{k} N{n}: q4_hvx_vs_q4_scalar={same_impl} "
              f"q4==q8 bits={cross}", flush=True)

    # --- negative controls ---------------------------------------------------
    print("== negative controls ==", flush=True)
    m, k, n = 4, 2048, 64
    act, w, ws, a, blob, gold_sc, _ = ctx[(m, k, n)]
    MUT = {
        # HOIST the accumulator out of the d loop (so it is never re-zeroed),
        # rather than deleting its declaration -- deleting it does not compile,
        # and a control that cannot build tests nothing.
        "int_acc_not_cleared": lambda s: s.replace(
            "            for (int d = 0; d < D; ++d) {              /* strictly ascending */\n                const unsigned char* ar",
            "            HVX_Vector a0 = Q6_V_vzero(), a1 = Q6_V_vzero();\n"
            "            for (int d = 0; d < D; ++d) {\n                const unsigned char* ar"
        ).replace(
            "                HVX_Vector a0 = Q6_V_vzero(), a1 = Q6_V_vzero();\n                if (is_q4) {",
            "                if (is_q4) {", 1),
        "wscale_index": lambda s: s.replace(
            "                        wscale + (long)d * N + nt * 64 + i * 32);",
            "                        wscale + (long)((d + 1) % D) * N + nt * 64 + i * 32);"),
        "d_order_reversed": lambda s: s.replace(
            "            for (int d = 0; d < D; ++d) {              /* strictly ascending */\n                const unsigned char* ar",
            "            for (int d = D - 1; d >= 0; --d) {\n                const unsigned char* ar"),
        "ascale_missing": lambda s: s.replace(
            "                HVX_Vector vo = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(of[i], va_s));",
            "                HVX_Vector vo = of[i];"),
        "output_stride": lambda s: s.replace(
            "*(HVX_UVector*)(out + m * N + nt * 64 + i * 32) = vo;",
            "*(HVX_UVector*)(out + ((m + 1) % M) * N + nt * 64 + i * 32) = vo;"),
    }
    # the unmutated fused HVX result is the bit anchor for order-only mutations
    _, fused_ref, _, _ = run_fused(cfg, f8h, runner, act, blob, a, m, k, n, tmp, FQ8)
    for name, mut in MUT.items():
        b = build_fused(FQ8, root, sdk, hvx=True, mutate=mut)
        rc, got, _, _ = run_fused(cfg, b, runner, act, blob, a, m, k, n, tmp, FQ8)
        if rc != 0 or got is None:
            caught, detail = True, f"rc={rc}"
        else:
            v = qe.envelope_verdict(got, gold_sc, ctx[(m, k, n)][6], ws, a)
            # Reordering a float sum perturbs it by about the amount the
            # envelope legitimately permits, so D-order CANNOT be an envelope
            # control -- it is caught by the BIT anchor instead: fused HVX and
            # staged HVX run the same arithmetic in the same order, so they must
            # agree bit-for-bit, and reversing d breaks exactly that.
            bits_differ = not np.array_equal(got.view(np.uint32),
                                             fused_ref.view(np.uint32))
            caught = (not v["passes"]) or bits_differ
            detail = (f"max_ratio={v['max_ratio']:.3e} bits_differ={bits_differ}"
                      + (" (caught by the bit anchor, not the envelope)"
                         if v["passes"] and bits_differ else ""))
        rep["negative_controls"].append({"name": name, "caught": bool(caught),
                                         "detail": detail})
        ok &= caught
        print(f"   {name:22s} caught={caught}  {detail}", flush=True)
    # q4-specific: drop the -8*actsum correction
    m4, k4, n4 = 4, 512, 128
    w4 = m5c.q4_weight(k4, n4)
    act4, _, _ = m5c.make_case(m4, k4, n4)
    ws4, a4 = m5d.real_scales(k4 // pf.K_BLOCK, n4), m5d.act_scales(m4)
    b4 = pf.build_blob(torch.from_numpy(w4), torch.from_numpy(ws4),
                       layout_id=pf.LAYOUT_HELION_Q4X4X2_KBLOCK_V1)
    _, ref4, _, _ = run_fused(cfg, f4s, runner, act4, b4, a4, m4, k4, n4, tmp, FQ4)
    bq4 = build_fused(FQ4, root, sdk, hvx=True, mutate=lambda s: s.replace(
        "                    HVX_Vector corr = Q6_V_vsplat_R(8 * asum);\n"
        "                    a0 = Q6_Vw_vsub_VwVw(a0, corr);\n"
        "                    a1 = Q6_Vw_vsub_VwVw(a1, corr);", ""))
    rc, got4, _, _ = run_fused(cfg, bq4, runner, act4, b4, a4, m4, k4, n4, tmp, FQ4)
    caught4 = rc != 0 or not np.array_equal(got4.view(np.uint32), ref4.view(np.uint32))
    rep["negative_controls"].append({"name": "q4_correction_missing",
                                     "caught": bool(caught4)})
    ok &= caught4
    print(f"   {'q4_correction_missing':22s} caught={caught4}", flush=True)
    # wrong layout
    rc, _, _, _ = run_fused(cfg, f8h, runner, act4, b4, a4, m4, k4, n4, tmp, FQ8)
    lay_ok = rc == pf.HEX_KSTAT_BLOB_LAYOUT_UNSUPPORTED
    rep["negative_controls"].append({"name": "wrong_layout", "caught": bool(lay_ok),
                                     "detail": f"rc={rc}"})
    ok &= lay_ok
    print(f"   {'wrong_layout':22s} caught={lay_ok} rc={rc}", flush=True)

    # --- guards --------------------------------------------------------------
    print("== memory guardrails ==", flush=True)
    pattern = ba.canary_pattern()
    for (m2, k2, n2) in SHAPES:
        act2, _w2, _ws2, a2, blob2, _g, _p = ctx[(m2, k2, n2)]
        dump = tmp / ("g" + uuid.uuid4().hex[:8])
        rc, _v, _c, r = run_fused(cfg, f8h, runner, act2, blob2, a2, m2, k2, n2,
                                  tmp, FQ8, dump=dump)
        b0, c0 = ba.split_dump(dump / "in0.post", act2.size)
        b1, c1 = ba.split_dump(dump / "in1.post", len(blob2))
        b2, c2 = ba.split_dump(dump / "in2.post", a2.size * 4)
        _bo, co = ba.split_dump(dump / "out0.post", fu.out_bytes(m2, n2))
        g = {"shape": [m2, k2, n2],
             "sha": [hashlib.sha256(b0).hexdigest() == hashlib.sha256(act2.tobytes()).hexdigest(),
                     hashlib.sha256(b1).hexdigest() == hashlib.sha256(blob2).hexdigest(),
                     hashlib.sha256(b2).hexdigest() ==
                     hashlib.sha256(a2.astype(np.float32).tobytes()).hexdigest()],
             "canaries": [c0 == pattern, c1 == pattern, c2 == pattern, co == pattern]}
        g["ok"] = rc == 0 and all(g["sha"]) and all(g["canaries"])
        ok &= g["ok"]
        rep["guards"].append(g)
        print(f"   M{m2} K{k2} N{n2}: sha={g['sha']} canaries={g['canaries']}", flush=True)

    # --- performance: staged (2 RPC) vs fused (1 RPC) -------------------------
    print("== performance: staged 2-RPC vs fused 1-RPC ==", flush=True)
    pm, pk, pn = PERF_SHAPE
    act, w, ws, a, blob, _g, part = ctx[PERF_SHAPE]
    pa = m5b._write(tmp / "pa.bin", act.tobytes())
    pb = m5b._write(tmp / "pb.bin", blob)
    ps = m5b._write(tmp / "ps.bin", a.astype(np.float32).tobytes())
    pp = m5b._write(tmp / "pp.bin", part.astype(np.int32).tobytes())
    pbytes = q8m.partial_bytes(pm, pk, pn)
    samples = {"staged": [], "fused_q8": [], "fused_q4": []}
    # staged: partial invoke + epilogue invoke, same session pair
    s1 = hr.ResidentSession(cfg, q8p[0], runner, q8p[1]); s1.open()
    s2 = hr.ResidentSession(cfg, ep_hv[0], runner, ep_hv[1]); s2.open()
    try:
        for i in range(10 + args.perf_iters):
            r1 = s1.invoke(f"a{i}", [(pa, act.size), (pb, len(blob)), (None, 0)],
                           pbytes, tmp / "pp2.bin", mode=q8m.MODE_Q8_PARTIAL_U8_V1,
                           M=pm, N=pn, K=pk, timeout=300.0)
            r2 = s2.invoke(f"b{i}", [(pp, pbytes), (pb, len(blob)), (ps, a.size * 4)],
                           ep.out_bytes(pm, pn), tmp / "po.bin",
                           mode=m5d2.HV_Q8, M=pm, N=pn, K=pk, timeout=300.0)
            if i >= 10 and r1.rpc_rc == 0 and r2.rpc_rc == 0:
                samples["staged"].append(hr.invoke_us(r1.status) + hr.invoke_us(r2.status))
    finally:
        s1.close(); s2.close()
    for label, bt, md, bl in (("fused_q8", f8h, FQ8, blob),
                              ("fused_q4", f4h, FQ4, None)):
        if bl is None:
            w4 = m5c.q4_weight(pk, pn)
            bl = pf.build_blob(torch.from_numpy(w4), torch.from_numpy(ws),
                               layout_id=pf.LAYOUT_HELION_Q4X4X2_KBLOCK_V1)
        pbl = m5b._write(tmp / f"pb_{label}.bin", bl)
        sess = hr.ResidentSession(cfg, bt[0], runner, bt[1]); sess.open()
        try:
            for i in range(10 + args.perf_iters):
                r = sess.invoke(f"c{i}", [(pa, act.size), (pbl, len(bl)),
                                          (ps, a.size * 4)],
                                fu.out_bytes(pm, pn), tmp / "po2.bin",
                                mode=md, M=pm, N=pn, K=pk, timeout=300.0)
                if i >= 10 and r.rpc_rc == 0:
                    samples[label].append(hr.invoke_us(r.status))
        finally:
            sess.close()
    st = {kk: j8.percentiles(v) for kk, v in samples.items() if v}
    sp8 = st["staged"]["median"] / st["fused_q8"]["median"]
    sp4 = st["staged"]["median"] / st["fused_q4"]["median"]
    rep["perf"] = {"shape": list(PERF_SHAPE), "raw": st,
                   "speedup_fused_q8": sp8, "speedup_fused_q4": sp4,
                   "rpc_staged": 2, "rpc_fused": 1,
                   "partial_ddr_bytes_eliminated": pbytes,
                   "gate_not_slower": bool(sp8 >= 1.0),
                   "gate_1p20": bool(sp8 >= 1.20), "target_1p50": bool(sp8 >= 1.50)}
    for kk, v in st.items():
        print(f"   {kk:9s} median={v['median']:.0f} p10={v['p10']:.0f} "
              f"p90={v['p90']:.0f}", flush=True)
    print(f"   fused Q8 = {sp8:.2f}x staged | fused Q4 = {sp4:.2f}x | "
          f"RPC 2->1 | partial DDR eliminated = {pbytes}B", flush=True)
    ok &= sp8 >= 1.0

    status8 = ("q8_fused_qf32_validated_v73" if ok else ns.QF32_EPILOGUE_UNVALIDATED)
    rep["numerics"] = {"q8_fused": status8,
                       "q4_fused": ("q4_fused_qf32_validated_v73" if ok
                                    else ns.QF32_EPILOGUE_UNVALIDATED),
                       "numerics_validated": bool(ok),
                       "performance_production_ready": bool(sp8 >= 1.20),
                       "production_ready": bool(ok and sp8 >= 1.20), "arch": "v73"}
    print(f"== numerics: {rep['numerics']}", flush=True)
    rep["all_green"] = bool(ok)
    Path(args.out).write_text(json.dumps(rep, indent=2))
    print(f"\nreport -> {args.out}   all_green={ok}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
