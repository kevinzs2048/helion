"""M5-D1 board driver: the scalar float epilogue on real silicon.

Run:  python test/qualcomm_m5d_board.py [--out report.json]

Three references, deliberately independent:

1. host fp64 -- the ideal value, an accuracy yardstick, never a bit reference;
2. host per-OPERATION IEEE fp32 in the frozen order -- the BIT reference;
3. the board.

Board vs (2) must be bit-identical: scalar DSP float ops are true IEEE, so there
is no envelope to hide behind, and the M4 qf32 envelope explicitly does not apply
here. Board vs (1) is reported as an accuracy table, not as a gate.

Real partials are produced by actually running the M5-B / M5-C partial kernels on
the board and feeding their output in, rather than by substituting a host
reference -- the point is the chain.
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
from helion._compiler.qualcomm import q4_partial as q4
from helion._compiler.qualcomm import q8_partial as q8
from helion._compiler.qualcomm.device import hexagon_cross as hx
from helion._compiler.qualcomm.device import hexagon_runner as hr
from helion._compiler.qualcomm.hexagon_device import DeviceConfig

import qualcomm_m5b_board as m5b
import qualcomm_m5ba_guard as ba
import qualcomm_m5c_board as m5c
import qualcomm_m5d_judge as judge
from qualcomm_pack_reference import coord_weight

SHAPES = ((1, 256, 64), (1, 512, 128), (4, 2048, 64), (8, 2048, 512))
Q8_MODE = ep.MODE_Q8_PARTIAL_EPILOGUE_F32_V1
Q4_MODE = ep.MODE_Q4_PARTIAL_EPILOGUE_F32_V1


def real_scales(d: int, n: int, seed: int = 5) -> np.ndarray:
    """Plausible per-(K-block, column) weight scales: positive, small, varied."""
    rng = np.random.default_rng(seed)
    return (np.abs(rng.standard_normal((d, n))).astype(np.float32) * np.float32(3e-3)
            + np.float32(1e-6))


def act_scales(m: int, seed: int = 11) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (np.abs(rng.standard_normal(m)).astype(np.float32) + np.float32(0.25))


def build_epilogue(variant: str, mode: int, root: Path, sdk: Path):
    kernel_c, adapter = judge.variant_sources(variant, mode)
    res = hx.cross_compile_skel(kernel_c, adapter, root / f"skel_ep_{variant}_{mode}")
    judge.entry_disassembly(res.so_path, sdk, "f32_epilogue_scalar")
    return res.so_path, f"m5d_{variant}_{mode}_{res.build_id[:8]}"


def run_epilogue(cfg, so, runner, bid, partial, blob, ascale, m, k, n, tmp,
                 mode=Q8_MODE, in0_override=None, in2_override=None,
                 out_bytes=None, dump=None):
    rid = "e" + uuid.uuid4().hex[:10]
    p_bytes = partial.astype(np.int32).tobytes() if in0_override is None else in0_override
    a_bytes = ascale.astype(np.float32).tobytes() if in2_override is None else in2_override
    ob = ep.out_bytes(m, n) if out_bytes is None else out_bytes
    local_out = tmp / f"{rid}_out.bin"
    local_out.unlink(missing_ok=True)
    res = hr.run_on_device(
        cfg, so, runner, rid, bid,
        [(m5b._write(tmp / f"{rid}_p.bin", p_bytes), len(p_bytes)),
         (m5b._write(tmp / f"{rid}_b.bin", blob), len(blob)),
         (m5b._write(tmp / f"{rid}_a.bin", a_bytes), len(a_bytes))],
        ob, local_out, mode=mode, M=m, N=n, K=k, dump_io=dump,
    )
    if res.rpc_rc != 0:
        return res.rpc_rc, None, res
    arr = np.frombuffer(local_out.read_bytes(), dtype=np.float32).reshape(m, n)
    return 0, arr, res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/m5d_report.json")
    args = ap.parse_args()
    cfg = DeviceConfig.from_env()
    sdk = Path(os.environ["HEXAGON_SDK_ROOT"])
    root = Path(tempfile.mkdtemp(prefix="helion_m5d_"))
    tmp = root / "io"
    tmp.mkdir()
    runner = hr.build_runner(root / "runner").path
    report: dict[str, object] = {
        "device": cfg.device, "modes": {"q8": Q8_MODE, "q4": Q4_MODE},
        "synthetic": [], "real": [], "cross": [], "invariants": {},
        "scale_rules": [], "negative_controls": [], "rejections": [],
        "guards": [], "evidence": {}, "numerics": {},
    }
    ok = True

    print("== building epilogue ==", flush=True)
    ep_q8 = build_epilogue("scalar", Q8_MODE, root, sdk)
    ep_q4 = build_epilogue("scalar", Q4_MODE, root, sdk)
    ev = judge.scalar_float_evidence(ep_q8[0], sdk)
    bad = judge.assert_scalar_float_evidence(ev)
    report["evidence"]["scalar"] = {"counts": ev, "violations": bad}
    ok &= not bad
    print(f"   sfadd={ev['sfadd']} sfmpy={ev['sfmpy']} qf32={ev['qf32']} "
          f"sffma={ev['sffma']} vmpy={ev['vmpy']}"
          + (f"  VIOLATIONS={bad}" if bad else "  OK"), flush=True)

    # --- synthetic ------------------------------------------------------------
    print("== synthetic corpora (bit vs fp32-ops, accuracy vs fp64) ==", flush=True)
    rng = np.random.default_rng(21)
    cases = []
    for d, label in ((1, "D1"), (2, "D2"), (8, "D8")):
        m, n, k = 4, 64, d * pf.K_BLOCK
        p = rng.integers(-500_000, 500_000, (m, d, n)).astype(np.int32)
        if d > 1:  # one dominant term + tiny ones: order and placement matter
            p[:, 0, :] = 8_000_000
            p[:, 1:, :] = rng.integers(1, 40, (m, d - 1, n))
        cases.append((label + "_mixed", m, k, n, p, real_scales(d, n), act_scales(m)))
        # cancellation: paired terms that annihilate
        pc = np.zeros((m, d, n), np.int32)
        pc[:, 0, :] = 2_000_000_000 // 4
        if d > 1:
            pc[:, 1, :] = -(2_000_000_000 // 4) + 3
        cases.append((label + "_cancel", m, k, n, pc, real_scales(d, n, 9), act_scales(m, 3)))
        # near the int32 safety edge, and +0.0 scales in half the columns
        pe = np.full((m, d, n), 2_100_000_000 // max(d, 1), np.int32)
        pe[:, :, ::2] = -pe[:, :, ::2]
        ws = real_scales(d, n, 13)
        ws[:, ::3] = np.float32(0.0)  # +0.0 is legal and must participate
        cases.append((label + "_edge_zero_scale", m, k, n, pe, ws, act_scales(m, 7)))

    for label, m, k, n, p, ws, a in cases:
        d = k // pf.K_BLOCK
        blob = pf.build_blob(torch.from_numpy(coord_weight(k, n)), torch.from_numpy(ws))
        rc, got, _ = run_epilogue(cfg, ep_q8[0], runner, ep_q8[1], p, blob, a,
                                  m, k, n, tmp)
        want32 = ep.reference_fp32_ops(p, ws, a)
        ideal = ep.reference_fp64(p, ws, a)
        e = {"case": label, "shape": [m, k, n], "D": d, "rc": rc}
        if rc == 0:
            e["bit_vs_fp32_ops"] = judge.mismatch_report_2d(got, want32)
            e["accuracy_vs_fp64"] = ep.accuracy_table(got, ideal)
            ok &= e["bit_vs_fp32_ops"] == "bit-exact"
        else:
            ok = False
        report["synthetic"].append(e)
        print(f"   {label:22s} rc={rc} bit={e.get('bit_vs_fp32_ops')} "
              f"ulp_vs_fp64={e.get('accuracy_vs_fp64', {}).get('max_ulp')}", flush=True)

    # --- real partials, produced on the board --------------------------------
    print("== real partials (board Q8 partial -> board epilogue) ==", flush=True)
    q8_hvx = m5b.build_variant("hvx", root, sdk)
    q4_hvx = m5c.build_variant("hvx", root, sdk)
    real_ctx = {}
    for (m, k, n) in SHAPES:
        d = k // pf.K_BLOCK
        act, w, _ = m5b.make_case(m, k, n)
        ws = real_scales(d, n)
        a = act_scales(m)
        blob = pf.build_blob(torch.from_numpy(w), torch.from_numpy(ws))
        rcp, part = m5b.run_case(cfg, q8_hvx[0], runner, q8_hvx[1], act, blob, m, k, n, tmp)
        rc, got, res = run_epilogue(cfg, ep_q8[0], runner, ep_q8[1], part, blob, a, m, k, n, tmp)
        want32 = ep.reference_fp32_ops(part, ws, a)
        ideal = ep.reference_fp64(part, ws, a)
        e = {"shape": [m, k, n], "D": d, "partial_rc": rcp, "epilogue_rc": rc,
             "bit_vs_fp32_ops": judge.mismatch_report_2d(got, want32) if rc == 0 else "n/a",
             "accuracy_vs_fp64": ep.accuracy_table(got, ideal) if rc == 0 else {}}
        ok &= rcp == 0 and rc == 0 and e["bit_vs_fp32_ops"] == "bit-exact"
        report["real"].append(e)
        real_ctx[(m, k, n)] = (act, w, ws, a, blob, part, got)
        print(f"   M{m} K{k} N{n}: bit={e['bit_vs_fp32_ops']} "
              f"max_ulp_vs_fp64={e['accuracy_vs_fp64'].get('max_ulp')} "
              f"max_rel={e['accuracy_vs_fp64'].get('max_rel'):.3e}", flush=True)

    # --- Q4/Q8 equivalence AFTER the epilogue --------------------------------
    print("== Q4/Q8 equivalence after epilogue ==", flush=True)
    for (m, k, n) in ((1, 256, 64), (4, 512, 128), (8, 2048, 512)):
        d = k // pf.K_BLOCK
        w = m5c.q4_weight(k, n)
        act, _, _ = m5c.make_case(m, k, n)
        ws, a = real_scales(d, n), act_scales(m)
        b8 = pf.build_blob(torch.from_numpy(w), torch.from_numpy(ws))
        b4 = pf.build_blob(torch.from_numpy(w), torch.from_numpy(ws),
                           layout_id=pf.LAYOUT_HELION_Q4X4X2_KBLOCK_V1)
        _, p8 = m5b.run_case(cfg, q8_hvx[0], runner, q8_hvx[1], act, b8, m, k, n, tmp)
        _, p4 = m5c.run_case(cfg, q4_hvx[0], runner, q4_hvx[1], act, b4, m, k, n, tmp)
        _, o8, _ = run_epilogue(cfg, ep_q8[0], runner, ep_q8[1], p8, b8, a, m, k, n, tmp)
        _, o4, _ = run_epilogue(cfg, ep_q4[0], runner, ep_q4[1], p4, b4, a, m, k, n,
                                tmp, mode=Q4_MODE)
        same = o8 is not None and o4 is not None and np.array_equal(
            o8.view(np.uint32), o4.view(np.uint32))
        report["cross"].append({"shape": [m, k, n], "identical_bits": bool(same)})
        ok &= same
        print(f"   M{m} K{k} N{n}: identical fp32 bit patterns = {same}", flush=True)

    # --- invariants -----------------------------------------------------------
    print("== invariants ==", flush=True)
    m, k, n = 4, 2048, 64
    act, w, ws, a, blob, part, base = real_ctx[(m, k, n)]
    geo = pf.blob_geometry(pf.LAYOUT_HELION_Q8X4X2_KBLOCK_V1, k, n)
    inv = {}
    for sec, off, nb in (("packed_body", geo.packed_off, geo.packed_bytes),
                         ("sumw", geo.sumw_off, geo.sumw_bytes)):
        b = bytearray(blob)
        b[off:off + nb] = np.full(nb // 4, 0x51F3A27B, np.uint32).tobytes()[:nb]
        rc, got, _ = run_epilogue(cfg, ep_q8[0], runner, ep_q8[1], part, bytes(b), a, m, k, n, tmp)
        inv[sec + "_ignored"] = bool(rc == 0 and np.array_equal(
            got.view(np.uint32), base.view(np.uint32)))
        ok &= inv[sec + "_ignored"]
    ws2 = ws * np.float32(2.0)
    blob2 = pf.build_blob(torch.from_numpy(w), torch.from_numpy(ws2))
    rc, got, _ = run_epilogue(cfg, ep_q8[0], runner, ep_q8[1], part, blob2, a, m, k, n, tmp)
    inv["wscale_tracks_reference"] = bool(rc == 0 and np.array_equal(
        got.view(np.uint32), ep.reference_fp32_ops(part, ws2, a).view(np.uint32)))
    ok &= inv["wscale_tracks_reference"]
    a2 = a * np.float32(0.5)
    rc, got, _ = run_epilogue(cfg, ep_q8[0], runner, ep_q8[1], part, blob, a2, m, k, n, tmp)
    inv["ascale_tracks_reference"] = bool(rc == 0 and np.array_equal(
        got.view(np.uint32), ep.reference_fp32_ops(part, ws, a2).view(np.uint32)))
    ok &= inv["ascale_tracks_reference"]
    report["invariants"] = inv
    print(f"   {inv}", flush=True)

    # --- scale rules ----------------------------------------------------------
    print("== scale rules ==", flush=True)

    def scale_case(label, ws_bad=None, a_bad=None, want_rc=0):
        nonlocal ok
        bl = blob if ws_bad is None else pf.build_blob(
            torch.from_numpy(w), torch.from_numpy(ws_bad))
        aa = a if a_bad is None else a_bad
        rc, _g, _r = run_epilogue(cfg, ep_q8[0], runner, ep_q8[1], part, bl, aa, m, k, n, tmp)
        good = rc == want_rc
        report["scale_rules"].append({"case": label, "want_rc": want_rc,
                                      "got_rc": rc, "ok": good})
        print(f"   {label:28s} want={want_rc:4d} got={rc:4d} "
              f"{'OK' if good else 'FAIL'}", flush=True)
        ok &= good

    for name, val, code in (("nan", np.float32(np.nan), ep.HEX_KSTAT_SCALE_NOT_FINITE),
                            ("inf", np.float32(np.inf), ep.HEX_KSTAT_SCALE_NOT_FINITE),
                            ("neg_inf", np.float32(-np.inf), ep.HEX_KSTAT_SCALE_NOT_FINITE),
                            ("negative", np.float32(-1.5), ep.HEX_KSTAT_SCALE_NEGATIVE),
                            ("neg_zero", np.float32(-0.0), ep.HEX_KSTAT_SCALE_NEGATIVE)):
        bad_ws = ws.copy(); bad_ws[0, 0] = val
        scale_case(f"wscale_{name}", ws_bad=bad_ws, want_rc=code)
        bad_a = a.copy(); bad_a[0] = val
        scale_case(f"ascale_{name}", a_bad=bad_a, want_rc=code)
    pos_zero_ws = ws.copy(); pos_zero_ws[:] = np.float32(0.0)
    scale_case("wscale_plus_zero_is_legal", ws_bad=pos_zero_ws, want_rc=0)
    # finite in, non-finite out
    huge_ws = np.full_like(ws, np.float32(3.0e38))
    big_part = np.full_like(part, 2_000_000_000)
    rcov, _g, _r = run_epilogue(cfg, ep_q8[0], runner, ep_q8[1], big_part,
                                pf.build_blob(torch.from_numpy(w), torch.from_numpy(huge_ws)),
                                a, m, k, n, tmp)
    good = rcov == ep.HEX_KSTAT_NUMERIC_OVERFLOW
    report["scale_rules"].append({"case": "finite_in_nonfinite_out",
                                  "want_rc": ep.HEX_KSTAT_NUMERIC_OVERFLOW,
                                  "got_rc": rcov, "ok": good})
    print(f"   {'finite_in_nonfinite_out':28s} want={ep.HEX_KSTAT_NUMERIC_OVERFLOW} "
          f"got={rcov} {'OK' if good else 'FAIL'}", flush=True)
    ok &= good

    # --- rejections -----------------------------------------------------------
    print("== rejections ==", flush=True)

    def reject(label, want_rc, **kw):
        nonlocal ok
        rc, _g, _r = run_epilogue(cfg, ep_q8[0], runner, ep_q8[1], part,
                                  kw.pop("blob", blob), a, m, k, n, tmp, **kw)
        good = rc == want_rc
        report["rejections"].append({"case": label, "want_rc": want_rc,
                                     "got_rc": rc, "ok": good})
        print(f"   {label:28s} want={want_rc:4d} got={rc:4d} "
              f"{'OK' if good else 'FAIL'}", flush=True)
        ok &= good

    b4_wrong = pf.build_blob(torch.from_numpy(m5c.q4_weight(k, n)),
                             torch.from_numpy(ws),
                             layout_id=pf.LAYOUT_HELION_Q4X4X2_KBLOCK_V1)
    reject("q4_blob_into_q8_mode", pf.HEX_KSTAT_BLOB_LAYOUT_UNSUPPORTED, blob=b4_wrong)
    reject("partial_len_wrong", ep.HEX_KSTAT_PARTIAL_LEN,
           in0_override=part.astype(np.int32).tobytes()[:-4])
    reject("act_scale_len_wrong", ep.HEX_KSTAT_ACT_SCALE_LEN,
           in2_override=a.astype(np.float32).tobytes()[:-4])
    reject("out_len_wrong", ep.HEX_KSTAT_EPILOGUE_OUT_LEN,
           out_bytes=ep.out_bytes(m, n) - 4)

    # --- negative controls ----------------------------------------------------
    print("== negative controls ==", flush=True)
    nc_p, nc_ws, nc_a = None, None, None
    for label, mm, kk, nn, pp, wws, aa in cases:
        if label.startswith("D8_mixed"):
            nc_p, nc_ws, nc_a, nc_m, nc_k, nc_n = pp, wws, aa, mm, kk, nn
    falsifiable = judge.assert_controls_are_falsifiable(nc_p, nc_ws, nc_a)
    report["controls_falsifiable"] = falsifiable
    print(f"   (precondition: each control diverges host-side: {falsifiable})", flush=True)
    nc_blob = pf.build_blob(torch.from_numpy(coord_weight(nc_k, nc_n)),
                            torch.from_numpy(nc_ws))
    nc_want = ep.reference_fp32_ops(nc_p, nc_ws, nc_a)
    for name, why, _src in judge.NEGATIVE_CONTROLS:
        so, bid = build_epilogue(f"nc_{name}", Q8_MODE, root, sdk)
        rc, got, _ = run_epilogue(cfg, so, runner, bid, nc_p, nc_blob, nc_a,
                                  nc_m, nc_k, nc_n, tmp)
        detail = judge.mismatch_report_2d(got, nc_want) if got is not None else f"rc={rc}"
        caught = rc != 0 or detail != "bit-exact"
        report["negative_controls"].append({"name": name, "why": why,
                                            "caught": bool(caught), "detail": detail})
        print(f"   {name:16s} caught={caught}  {detail}", flush=True)
        ok &= caught

    # --- memory guardrails ----------------------------------------------------
    print("== memory guardrails ==", flush=True)
    pattern = ba.canary_pattern()
    for (m2, k2, n2) in SHAPES:
        act2, w2, ws2b, a2b, blob2b, part2, _ = real_ctx[(m2, k2, n2)]
        dump = tmp / ("gd" + uuid.uuid4().hex[:8])
        p_b = part2.astype(np.int32).tobytes()
        a_b = a2b.astype(np.float32).tobytes()
        rc, got, res = run_epilogue(cfg, ep_q8[0], runner, ep_q8[1], part2, blob2b,
                                    a2b, m2, k2, n2, tmp, dump=dump)
        b0, c0 = ba.split_dump(dump / "in0.post", len(p_b))
        b1, c1 = ba.split_dump(dump / "in1.post", len(blob2b))
        b2, c2 = ba.split_dump(dump / "in2.post", len(a_b))
        bo, co = ba.split_dump(dump / "out0.post", ep.out_bytes(m2, n2))
        g = {"shape": [m2, k2, n2], "rc": rc,
             "in0_sha_unchanged": hashlib.sha256(b0).hexdigest() == hashlib.sha256(p_b).hexdigest(),
             "in1_sha_unchanged": hashlib.sha256(b1).hexdigest() == hashlib.sha256(blob2b).hexdigest(),
             "in2_sha_unchanged": hashlib.sha256(b2).hexdigest() == hashlib.sha256(a_b).hexdigest(),
             "canaries": [c0 == pattern, c1 == pattern, c2 == pattern, co == pattern],
             "runner_canary_ok": hr.canary_ok(res.status)}
        g["ok"] = bool(rc == 0 and g["in0_sha_unchanged"] and g["in1_sha_unchanged"]
                       and g["in2_sha_unchanged"] and all(g["canaries"])
                       and g["runner_canary_ok"])
        ok &= g["ok"]
        report["guards"].append(g)
        print(f"   M{m2} K{k2} N{n2}: sha={g['in0_sha_unchanged']}/"
              f"{g['in1_sha_unchanged']}/{g['in2_sha_unchanged']} "
              f"canaries={g['canaries']} -> {'OK' if g['ok'] else 'FAIL'}", flush=True)

    # --- numerics status gate -------------------------------------------------
    status = ns.SCALAR_IEEE_VALIDATED if ok else ns.UNKNOWN
    report["numerics"] = {
        "scalar_epilogue": status,
        "scalar_production_ready": ns.is_production_ready(status),
        "hvx_dequant_epilogue": ns.QF32_EPILOGUE_UNVALIDATED,
        "hvx_production_ready": ns.is_production_ready(ns.QF32_EPILOGUE_UNVALIDATED),
    }
    print(f"== numerics: scalar={status} (production_ready="
          f"{report['numerics']['scalar_production_ready']}), "
          f"hvx_dequant={ns.QF32_EPILOGUE_UNVALIDATED} (production_ready="
          f"{report['numerics']['hvx_production_ready']})", flush=True)

    report["all_green"] = bool(ok)
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(f"\nreport -> {args.out}   all_green={ok}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
