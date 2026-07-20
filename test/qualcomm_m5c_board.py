"""M5-C board driver: build, run and judge ``Q4_PARTIAL_U8_V1`` on real silicon.

Run:  python test/qualcomm_m5c_board.py [--out report.json]

Three board paths (scalar slow, fake-fast, true HVX) against an independent host
golden written from the SIGNED logical values, so the kernel's
encoded-minus-correction route has to arrive at the same number by a different
road. Plus a third anchor the host golden cannot provide: the same logical weight
packed BOTH ways must give identical int32 partials through two different
formats and two different kernels.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
import uuid
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from helion._compiler.qualcomm import pack_format as pf
from helion._compiler.qualcomm import q4_partial as q4
from helion._compiler.qualcomm import q8_partial as q8
from helion._compiler.qualcomm.device import hexagon_cross as hx
from helion._compiler.qualcomm.device import hexagon_runner as hr
from helion._compiler.qualcomm.hexagon_device import DeviceConfig

import qualcomm_m5b_board as m5b
import qualcomm_m5ba_guard as guard
import qualcomm_m5c_judge as judge
from qualcomm_pack_reference import coord_weight

SHAPES = ((1, 256, 64), (1, 512, 128), (4, 2048, 64), (8, 2048, 512))
PERF_SHAPE = (8, 2048, 512)
CROSS_SHAPES = ((1, 256, 64), (4, 512, 128), (8, 2048, 512))
Q4_LAYOUT = pf.LAYOUT_HELION_Q4X4X2_KBLOCK_V1
ACT_EXTREMES = (0, 1, 127, 128, 255)


def q4_weight(k: int, n: int, exhaustive: bool = False) -> np.ndarray:
    """Logical int4 weight in [-8, 7].

    ``exhaustive`` walks all 256 (low, high) nibble PAIRS: consecutive K-chunks
    share a byte, so pairing value A at even chunks with value B at odd ones and
    sweeping both is what pins the half order.
    """
    if exhaustive:
        kc_parity = ((np.arange(k) % 256) // 4) % 2
        idx = (np.arange(k) // 8 + np.arange(n)[:, None] * 3).T % 16
        lo = (idx % 16) - 8
        hi = ((idx * 7 + 5) % 16) - 8
        return np.where(kc_parity[:, None] == 0, lo, hi).astype(np.int8)
    return np.clip(coord_weight(k, n).astype(np.int16), -8, 7).astype(np.int8)


def make_case(m: int, k: int, n: int, mode: str = "coord"):
    if mode == "extremes":
        w = q4_weight(k, n, exhaustive=True)
        act = np.tile(np.array(ACT_EXTREMES, dtype=np.uint8),
                      (m, k // len(ACT_EXTREMES) + 1))[:, :k].copy()
    else:
        w = q4_weight(k, n)
        ki = np.arange(k, dtype=np.int64)[None, :]
        mi = np.arange(m, dtype=np.int64)[:, None]
        base = ((mi * 131 + ki * 17) ^ (ki >> 3)) % 256
        # The K-block index must CHANGE the activation sum. Without this term
        # (m*131 + k*17) mod 256 is a permutation of 0..255 over every 256-run,
        # so every block sums to exactly 32640 -- and a kernel that leaked one
        # block's actsum into the next would produce bit-exact output. The
        # actsum_leak control was silently unfalsifiable until this was fixed.
        act = (base >> ((ki // pf.K_BLOCK) % 4)).astype(np.uint8)
    scales = np.zeros((k // pf.K_BLOCK, n), dtype=np.float32)
    blob = pf.build_blob(torch.from_numpy(w), torch.from_numpy(scales),
                         layout_id=Q4_LAYOUT)
    return act, w, blob


def build_variant(variant: str, root: Path, sdk: Path | None = None):
    kernel_c, adapter = judge.variant_sources(variant)
    res = hx.cross_compile_skel(kernel_c, adapter, root / f"skel_q4_{variant}")
    if sdk is not None:
        judge.entry_disassembly(res.so_path, sdk, judge.bound_kernel_symbol(variant))
    return res.so_path, f"m5c_{variant}_{res.build_id[:10]}"


def run_case(cfg, so, runner, bid, act, blob, m, k, n, tmp: Path,
             out_bytes=None, in0_override=None, in2_bytes=0,
             call_k=None, call_n=None, mode=None):
    rid = "c" + uuid.uuid4().hex[:10]
    a = in0_override if in0_override is not None else act.tobytes()
    inputs = [(m5b._write(tmp / f"{rid}_act.bin", a), len(a)),
              (m5b._write(tmp / f"{rid}_blob.bin", blob), len(blob)),
              (None, in2_bytes)]
    if in2_bytes:
        inputs[2] = (m5b._write(tmp / f"{rid}_in2.bin", b"\0" * in2_bytes), in2_bytes)
    ob = q4.partial_bytes(m, k, n) if out_bytes is None else out_bytes
    local_out = tmp / f"{rid}_out.bin"
    local_out.unlink(missing_ok=True)
    res = hr.run_on_device(
        cfg, so, runner, rid, bid, inputs, ob, local_out,
        mode=q4.MODE_Q4_PARTIAL_U8_V1 if mode is None else mode,
        M=m, N=n if call_n is None else call_n, K=k if call_k is None else call_k,
    )
    if res.rpc_rc != 0:
        return res.rpc_rc, None
    arr = np.frombuffer(local_out.read_bytes(), dtype=np.int32).reshape(
        q4.partial_shape(m, k, n))
    return 0, arr


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/m5c_report.json")
    ap.add_argument("--perf-iters", type=int, default=50)
    args = ap.parse_args()

    cfg = DeviceConfig.from_env()
    sdk = Path(os.environ["HEXAGON_SDK_ROOT"])
    root = Path(tempfile.mkdtemp(prefix="helion_m5c_"))
    tmp = root / "io"
    tmp.mkdir()
    report: dict[str, object] = {
        "device": cfg.device, "mode": q4.MODE_Q4_PARTIAL_U8_V1,
        "shapes": [], "negative_controls": [], "rejections": [],
        "cross_anchor": [], "evidence": {}, "perf": {}, "build": {},
    }
    runner = hr.build_runner(root / "runner").path
    variants = ["slow", "fast_fake", "hvx"]
    built = {}
    print("== building ==", flush=True)
    for v in variants:
        t0 = time.time()
        built[v] = build_variant(v, root, sdk)
        report["build"][v] = {
            "skel_bytes": built[v][0].stat().st_size,
            "kernel_c_bytes": len(judge.variant_sources(v)[0]),
            "compile_s": round(time.time() - t0, 2),
        }
        print(f"   {v:10s} skel={built[v][0].stat().st_size}B "
              f"C={report['build'][v]['kernel_c_bytes']}B "
              f"{report['build'][v]['compile_s']}s", flush=True)

    print("== disassembly evidence ==", flush=True)
    ok = True
    for v in variants:
        fn = q4.KERNELS[v][0]
        ev = judge.q4_evidence(built[v][0], sdk, fn)
        bad = judge.assert_q4_evidence(v, ev)
        report["evidence"][v] = {"symbol": fn, "counts": ev, "violations": bad}
        ok &= not bad
        print(f"   {v:10s} vrmpy={ev['vrmpy']} vand={ev['vand']} vlsr={ev['vlsr']} "
              f"vasr={ev['vasr']} vsub={ev['vsub']} vld={ev['vmemu_loads']} "
              f"vst={ev['vmemu_stores']} qf32={ev['qf32']}"
              + (f"  VIOLATIONS={bad}" if bad else "  OK"), flush=True)

    print("== correctness: 4 shapes x 2 corpora x 3 paths ==", flush=True)
    for (m, k, n) in SHAPES:
        for corpus in ("coord", "extremes"):
            act, w, blob = make_case(m, k, n, corpus)
            want = q4.reference_partial(act, w)
            e = {"shape": [m, k, n], "corpus": corpus,
                 "counts": judge.expected_counts(m, k, n),
                 "host_range": [int(want.min()), int(want.max())],
                 "distinct_q4_values": int(np.unique(w).size),
                 "blob_bytes": len(blob)}
            got = {}
            for v in variants:
                rc, arr = run_case(cfg, built[v][0], runner, built[v][1], act, blob, m, k, n, tmp)
                if rc or arr is None:
                    e[v] = f"rc={rc}"
                    ok = False
                    continue
                got[v] = arr
                e[v] = judge.mismatch_report(arr, want)
                ok &= e[v] == "bit-exact"
            if "slow" in got and "fast_fake" in got:
                e["slow_vs_fast_fake"] = judge.mismatch_report(got["fast_fake"], got["slow"])
                ok &= e["slow_vs_fast_fake"] == "bit-exact"
            if "slow" in got and "hvx" in got:
                e["slow_vs_hvx"] = judge.mismatch_report(got["hvx"], got["slow"])
                ok &= e["slow_vs_hvx"] == "bit-exact"
            report["shapes"].append(e)
            print(f"   M{m} K{k} N{n} {corpus:9s} host={e['hvx']} "
                  f"fake={e.get('slow_vs_fast_fake')} hvx={e.get('slow_vs_hvx')}",
                  flush=True)

    # --- cross anchor: same logical weight, two formats, two kernels ---------
    print("== Q4/Q8 cross anchor ==", flush=True)
    q8_built = {v: m5b.build_variant(v, root, sdk) for v in ("hvx",)}
    for (m, k, n) in CROSS_SHAPES:
        w = q4_weight(k, n)  # in [-8,7], so BOTH formats can carry it exactly
        ki = np.arange(k, dtype=np.int64)[None, :]
        mi = np.arange(m, dtype=np.int64)[:, None]
        act = (((mi * 97 + ki * 29) ^ (ki >> 2)) % 256).astype(np.uint8)
        sc = torch.zeros(k // pf.K_BLOCK, n)
        b4 = pf.build_blob(torch.from_numpy(w), sc, layout_id=Q4_LAYOUT)
        b8 = pf.build_blob(torch.from_numpy(w), sc)
        rc4, a4 = run_case(cfg, built["hvx"][0], runner, built["hvx"][1], act, b4, m, k, n, tmp)
        rc8, a8 = m5b.run_case(cfg, q8_built["hvx"][0], runner, q8_built["hvx"][1], act, b8, m, k, n, tmp)
        same = rc4 == 0 and rc8 == 0 and np.array_equal(a4, a8)
        report["cross_anchor"].append({
            "shape": [m, k, n], "q4_blob_bytes": len(b4), "q8_blob_bytes": len(b8),
            "identical": bool(same),
            "detail": judge.mismatch_report(a4, a8) if a4 is not None and a8 is not None else f"rc4={rc4} rc8={rc8}",
        })
        print(f"   M{m} K{k} N{n}: q4={len(b4)}B q8={len(b8)}B identical={same}", flush=True)
        ok &= same

    # --- negative controls ---------------------------------------------------
    print("== negative controls (7) ==", flush=True)
    m, k, n = 4, 512, 128
    act, w, blob = make_case(m, k, n)
    want = q4.reference_partial(act, w)
    # PRECONDITION for actsum_leak: the corpus must be able to tell the bug from
    # correct behaviour. A control whose data cannot distinguish it reports
    # "caught=False" and looks like a kernel that is fine.
    _asum = q4.reference_actsum(act)
    if bool(np.all(_asum == _asum[:, :1])):
        raise AssertionError(
            "actsum is constant across K-blocks in this corpus, so the "
            f"actsum_leak control cannot fail: {_asum.tolist()}"
        )
    report["actsum_varies_across_k_blocks"] = True
    print(f"   (precondition: actsum per (m,d) varies, e.g. {_asum[0].tolist()})",
          flush=True)
    for name, why, _src in judge.NEGATIVE_CONTROLS:
        so, bid = build_variant(f"nc_{name}", root, sdk)
        rc, arr = run_case(cfg, so, runner, bid, act, blob, m, k, n, tmp)
        caught = rc != 0 or arr is None or judge.first_mismatch(arr, want) is not None
        detail = "rc!=0" if arr is None else judge.mismatch_report(arr, want)
        report["negative_controls"].append(
            {"name": name, "why": why, "caught": bool(caught), "detail": detail})
        print(f"   {name:18s} caught={caught}  {detail}", flush=True)
        ok &= caught
    bad_blob = bytearray(blob)
    geo = pf.blob_geometry(Q4_LAYOUT, k, n)
    bad_blob[geo.packed_off] ^= 0x01  # one packed NIBBLE
    rc, arr = run_case(cfg, built["hvx"][0], runner, built["hvx"][1], act, bytes(bad_blob), m, k, n, tmp)
    moved = arr is not None and judge.first_mismatch(arr, want) is not None
    report["negative_controls"].append(
        {"name": "packed_nibble", "why": "one packed nibble flipped",
         "caught": bool(moved),
         "detail": judge.mismatch_report(arr, want) if arr is not None else "rc!=0"})
    print(f"   {'packed_nibble':18s} caught={moved}", flush=True)
    ok &= moved

    # --- rejections ----------------------------------------------------------
    print("== rejections ==", flush=True)
    so, bid = built["hvx"]

    def expect(label, want_rc, **kw):
        nonlocal ok
        rc, _ = run_case(cfg, so, runner, bid, act, kw.pop("blob", blob), m, k, n, tmp, **kw)
        good = rc == want_rc
        report["rejections"].append({"case": label, "want_rc": want_rc,
                                     "got_rc": rc, "ok": good})
        print(f"   {label:26s} want={want_rc:4d} got={rc:4d} {'OK' if good else 'FAIL'}",
              flush=True)
        ok &= good

    def poke(field, value, b=None):
        bb = bytearray(blob if b is None else b)
        i = pf.FIELD_INDEX[field] * 4
        bb[i:i + 4] = int(value).to_bytes(4, "little")
        return bytes(bb)

    q8_blob = pf.build_blob(torch.from_numpy(w), torch.zeros(k // pf.K_BLOCK, n))
    expect("q8_blob_into_q4_mode", pf.HEX_KSTAT_BLOB_LAYOUT_UNSUPPORTED, blob=q8_blob)
    expect("proto_layout", pf.HEX_KSTAT_BLOB_LAYOUT_UNSUPPORTED,
           blob=poke("layout_id", pf.LAYOUT_PROTO_Q8X4X2_NBLOCK_V1))
    expect("unknown_layout", pf.HEX_KSTAT_BLOB_LAYOUT_UNKNOWN, blob=poke("layout_id", 0xBEEF))
    expect("wrong_dtype", pf.HEX_KSTAT_BLOB_BAD_DTYPE, blob=poke("dtype_id", pf.DT_INT8))
    expect("illegal_k_not_256", pf.HEX_KSTAT_BLOB_SHAPE_MISMATCH, call_k=k + 1)
    expect("illegal_n_not_tile", pf.HEX_KSTAT_BLOB_SHAPE_MISMATCH, call_n=n + 1)
    expect("header_shape_mismatch", pf.HEX_KSTAT_BLOB_SHAPE_MISMATCH, call_k=k + 256)
    expect("truncated_packed", pf.HEX_KSTAT_BLOB_TRUNCATED, blob=blob[:len(blob) - 128])
    expect("in2_not_empty", pf.HEX_KSTAT_IN2_NOT_EMPTY, in2_bytes=16)
    expect("out_too_short", pf.HEX_KSTAT_OUT_LEN, out_bytes=q4.partial_bytes(m, k, n) - 4)
    expect("act_len_wrong", pf.HEX_KSTAT_ACT_LEN, in0_override=act.tobytes()[:-1])
    expect("canonical_offset_moved", pf.HEX_KSTAT_BLOB_BAD_SECTION,
           blob=bytes(guard.insert_gap(blob, k, n, layout=Q4_LAYOUT)))
    reserved = bytearray(blob)
    reserved[26 * 4 : 26 * 4 + 4] = (1).to_bytes(4, "little")
    expect("reserved_word_nonzero", pf.HEX_KSTAT_BLOB_RESERVED_NONZERO,
           blob=bytes(reserved))

    # --- scale/sumw invariance ----------------------------------------------
    rc0, base = run_case(cfg, built["hvx"][0], runner, built["hvx"][1], act, blob, m, k, n, tmp)
    inv = {}
    for sec, off, nb in (("scale", geo.scale_off, geo.scale_bytes),
                         ("sumw", geo.sumw_off, geo.sumw_bytes)):
        b = bytearray(blob)
        b[off:off + nb] = np.full(nb // 4, 0x6E1D4477, dtype=np.uint32).tobytes()
        rc, arr = run_case(cfg, built["hvx"][0], runner, built["hvx"][1], act, bytes(b), m, k, n, tmp)
        inv[sec] = bool(rc == 0 and arr is not None and np.array_equal(arr, base))
        ok &= inv[sec]
    report["scale_sumw_invariance"] = inv
    print(f"== scale/sumw invariance: {inv}", flush=True)

    # --- performance ---------------------------------------------------------
    print("== performance (resident) ==", flush=True)
    pm, pk, pn = PERF_SHAPE
    act, w, blob = make_case(pm, pk, pn)
    q8_blob = pf.build_blob(torch.from_numpy(w), torch.zeros(pk // pf.K_BLOCK, pn))
    p_act = m5b._write(tmp / "perf_act.bin", act.tobytes())
    p_b4 = m5b._write(tmp / "perf_b4.bin", blob)
    p_b8 = m5b._write(tmp / "perf_b8.bin", q8_blob)
    ob = q4.partial_bytes(pm, pk, pn)
    runs = [("q4_slow", built["slow"], p_b4, len(blob), q4.MODE_Q4_PARTIAL_U8_V1),
            ("q4_hvx", built["hvx"], p_b4, len(blob), q4.MODE_Q4_PARTIAL_U8_V1),
            ("q4_null", build_variant("null", root, sdk), p_b4, len(blob), q4.MODE_Q4_PARTIAL_U8_V1),
            ("q8_hvx", q8_built["hvx"], p_b8, len(q8_blob), q8.MODE_Q8_PARTIAL_U8_V1)]
    samples = {}
    for label, (vso, vbid), pblob, blen, vmode in runs:
        sess = hr.ResidentSession(cfg, vso, runner, vbid)
        sess.open()
        try:
            s = []
            for i in range(10 + args.perf_iters):
                r = sess.invoke(f"p{i}", [(p_act, act.size), (pblob, blen), (None, 0)],
                                ob, tmp / "perf_out.bin", mode=vmode,
                                M=pm, N=pn, K=pk, timeout=300.0)
                if i >= 10 and r.rpc_rc == 0:
                    s.append(hr.invoke_us(r.status))
            samples[label] = s
        finally:
            sess.close()
        print(f"   {label:8s} {judge.percentiles(samples[label])}", flush=True)
    stats = {k2: judge.percentiles(v) for k2, v in samples.items() if v}
    report["perf"] = {
        "shape": list(PERF_SHAPE), "warmup": 10, "iters": args.perf_iters,
        "unit": "us, device-side around the FastRPC invoke only",
        "raw": stats,
        "q4_speedup_raw_invoke": stats["q4_slow"]["median"] / stats["q4_hvx"]["median"],
        "q4_speedup_compute_diagnostic":
            (stats["q4_slow"]["median"] - stats["q4_null"]["median"]) /
            max(stats["q4_hvx"]["median"] - stats["q4_null"]["median"], 1e-9),
        "q4_blob_bytes": len(blob), "q8_blob_bytes": len(q8_blob),
        "counts": judge.expected_counts(pm, pk, pn), "partial_bytes": ob,
    }
    p = report["perf"]
    print(f"   Q4 HVX vs Q4 slow (raw invoke) = {p['q4_speedup_raw_invoke']:.2f}x "
          f"| diagnostic {p['q4_speedup_compute_diagnostic']:.2f}x", flush=True)
    print(f"   blob: q4={len(blob)}B q8={len(q8_blob)}B ; "
          f"invoke q4_hvx={stats['q4_hvx']['median']:.0f}us "
          f"q8_hvx={stats['q8_hvx']['median']:.0f}us", flush=True)

    report["all_green"] = bool(ok)
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(f"\nreport -> {args.out}   all_green={ok}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
