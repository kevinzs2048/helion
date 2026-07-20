"""M5-B board driver: build, run and judge ``Q8_PARTIAL_U8_V1`` on real silicon.

Run:  python test/qualcomm_m5b_board.py [--out report.json]

Needs ``HEXAGON_SDK_ROOT``, ``HELION_HEXAGON_NDK``, ``HELION_HEXAGON_ADB`` and
``HELION_HEXAGON_DEVICE``. Writes a JSON report; every claim in the milestone
report is meant to be traceable to a field in it.

Ordering is deliberate: fake-fast is judged before true HVX, so the loop-nest /
tile / K-block-boundary arithmetic is settled at bitwise-zero residual BEFORE any
vector instruction exists. A divergence found afterwards is then attributable to
an instruction rather than to the iteration structure.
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

# repo root first (so `helion` imports when run as a script), then test/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from helion._compiler.qualcomm import pack_format as pf
from helion._compiler.qualcomm import q8_partial as qp
from helion._compiler.qualcomm.device import hexagon_cross as hx
from helion._compiler.qualcomm.device import hexagon_runner as hr
from helion._compiler.qualcomm.hexagon_device import DeviceConfig

import qualcomm_m5b_judge as judge
from qualcomm_pack_reference import coord_weight

# (M, K, N) -- the ordered shape matrix. The last is the production
# representative and the one the performance gate is stated on.
SHAPES = (
    (1, 256, 64),
    (1, 512, 128),
    (4, 2048, 64),
    (8, 2048, 512),
)
PERF_SHAPE = (8, 2048, 512)
Q8_EXTREMES = (-128, -127, -1, 0, 1, 126, 127)


def make_case(m: int, k: int, n: int, extremes: bool = False):
    """Activation + weight + blob for one shape.

    Weights are coordinate-encoded (a misplaced element lands on a different
    value); activations sweep the full uint8 range including both endpoints,
    since 0 and 255 are where a sign or width mistake shows.
    """
    if extremes:
        w = np.array(Q8_EXTREMES, dtype=np.int8)[
            (np.arange(k)[:, None] * n + np.arange(n)[None, :]) % len(Q8_EXTREMES)
        ].astype(np.int8)
        act = np.tile(
            np.array([0, 1, 127, 128, 254, 255], dtype=np.uint8), (m, k // 6 + 1)
        )[:, :k].copy()
    else:
        w = coord_weight(k, n)
        ki = np.arange(k, dtype=np.int64)[None, :]
        mi = np.arange(m, dtype=np.int64)[:, None]
        act = (((mi * 131 + ki * 17) ^ (ki >> 3)) % 256).astype(np.uint8)
    scales = np.zeros((k // pf.K_BLOCK, n), dtype=np.float32)
    blob = pf.build_blob(torch.from_numpy(w), torch.from_numpy(scales))
    return act, w, blob


def bound_kernel_symbol(variant: str) -> str:
    """The compute symbol this variant's adapter calls."""
    if variant == "null":
        return "q8_partial_null"
    if variant.startswith("nc_"):
        return "q8_partial_hvx"
    return qp.KERNELS[variant][0]


def build_variant(variant: str, root: Path, sdk: Path | None = None):
    kernel_c, adapter = judge.variant_sources(variant)
    wd = root / f"skel_{variant}"
    res = hx.cross_compile_skel(kernel_c, adapter, wd)
    if sdk is not None:
        # The adapter forward-declares its kernel, so a definition that ends up
        # with the wrong linkage links "fine" and leaves the symbol undefined --
        # which surfaces only as the runner dying mid-session, with nothing to
        # point at. Refuse the build here instead.
        judge.entry_disassembly(res.so_path, sdk, bound_kernel_symbol(variant))
    return res.so_path, f"m5b_{variant}_{res.build_id[:10]}"


def _write(p: Path, data: bytes) -> Path:
    p.write_bytes(data)
    return p


def run_case(cfg, so, runner, build_id, act, blob, m, k, n, tmp: Path,
             out_bytes: int | None = None, in0_override: bytes | None = None,
             in2_bytes: int = 0, call_k: int | None = None,
             call_n: int | None = None):
    """One board invocation; returns (rc, partial array or None)."""
    rid = "r" + uuid.uuid4().hex[:10]
    a = in0_override if in0_override is not None else act.tobytes()
    p_act = _write(tmp / f"{rid}_act.bin", a)
    p_blob = _write(tmp / f"{rid}_blob.bin", blob)
    ob = qp.partial_bytes(m, k, n) if out_bytes is None else out_bytes
    inputs = [(p_act, len(a)), (p_blob, len(blob)), (None, in2_bytes)]
    if in2_bytes:
        inputs[2] = (_write(tmp / f"{rid}_in2.bin", b"\x00" * in2_bytes), in2_bytes)
    local_out = tmp / f"{rid}_out.bin"
    local_out.unlink(missing_ok=True)
    res = hr.run_on_device(
        cfg, so, runner, rid, build_id, inputs, ob, local_out,
        mode=qp.MODE_Q8_PARTIAL_U8_V1, M=m,
        N=n if call_n is None else call_n,
        K=k if call_k is None else call_k,
    )
    if res.rpc_rc != 0:
        return res.rpc_rc, None
    raw = local_out.read_bytes()
    arr = np.frombuffer(raw, dtype=np.int32).reshape(qp.partial_shape(m, k, n))
    return 0, arr


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/m5b_report.json")
    ap.add_argument("--perf-iters", type=int, default=50)
    args = ap.parse_args()

    cfg = DeviceConfig.from_env()
    sdk = Path(os.environ["HEXAGON_SDK_ROOT"])
    root = Path(tempfile.mkdtemp(prefix="helion_m5b_"))
    tmp = root / "io"
    tmp.mkdir()
    report: dict[str, object] = {
        "device": cfg.device,
        "mode": qp.MODE_Q8_PARTIAL_U8_V1,
        "shapes": [],
        "negative_controls": [],
        "rejections": [],
        "evidence": {},
        "perf": {},
        "build": {},
    }

    print("== building runner ==", flush=True)
    rb = hr.build_runner(root / "runner")
    runner = rb.path

    variants = ["slow", "fast_fake", "hvx"]
    built = {}
    for v in variants:
        t0 = time.time()
        so, bid = build_variant(v, root, sdk)
        built[v] = (so, bid)
        report["build"][v] = {
            "skel_bytes": so.stat().st_size,
            "compile_s": round(time.time() - t0, 2),
            "kernel_c_bytes": len(judge.variant_sources(v)[0]),
            "build_id": bid,
        }
        print(f"   {v:10s} skel={so.stat().st_size:8d}B  {time.time()-t0:.1f}s", flush=True)

    # --- instruction-level evidence -----------------------------------------
    print("== disassembly evidence ==", flush=True)
    ev_ok = True
    for v in variants:
        fn = qp.KERNELS[v][0]
        # the COMPUTE symbol, not the entry: the kernels are not inlined
        ev = judge.vrmpy_evidence(built[v][0], sdk, fn)
        entry_ev = judge.vrmpy_evidence(built[v][0], sdk, "helion_kernel_entry")
        bad = judge.assert_evidence(v, ev)
        report["evidence"][v] = {"kernel_symbol": fn, "kernel": ev,
                                 "entry": entry_ev, "violations": bad}
        ev_ok &= not bad
        print(f"   {v:10s} {fn}: vrmpy={ev['vrmpy']} vld={ev['vmemu_loads']} "
              f"vst={ev['vmemu_stores']} splat={ev['vsplat']} qf32={ev['qf32']} "
              f"instrs={ev['instructions']}"
              + (f"  VIOLATIONS={bad}" if bad else "  OK"), flush=True)

    # --- correctness: three paths x shape matrix ----------------------------
    ok = ev_ok
    for (m, k, n) in SHAPES:
        for extremes in (False, True):
            tag = f"M{m}_K{k}_N{n}{'_extremes' if extremes else ''}"
            act, w, blob = make_case(m, k, n, extremes)
            want = qp.reference_partial(act, w)
            entry: dict[str, object] = {
                "shape": [m, k, n], "extremes": extremes,
                "counts": judge.expected_counts(m, k, n),
                "host_range": [int(want.min()), int(want.max())],
            }
            got = {}
            for v in variants:
                so, bid = built[v]
                rc, arr = run_case(cfg, so, runner, bid, act, blob, m, k, n, tmp)
                if rc != 0 or arr is None:
                    entry[v] = {"rc": rc, "bit_exact_vs_host": False}
                    ok = False
                    continue
                got[v] = arr
                res = judge.mismatch_report(arr, want)
                entry[v] = {"rc": 0, "vs_host": res}
                if res != "bit-exact":
                    ok = False
            if "slow" in got and "fast_fake" in got:
                entry["slow_vs_fast_fake"] = judge.mismatch_report(
                    got["fast_fake"], got["slow"]
                )
                ok &= entry["slow_vs_fast_fake"] == "bit-exact"
            if "slow" in got and "hvx" in got:
                entry["slow_vs_hvx"] = judge.mismatch_report(got["hvx"], got["slow"])
                ok &= entry["slow_vs_hvx"] == "bit-exact"
            report["shapes"].append(entry)
            print(f"   {tag:26s} host={entry.get('hvx')} "
                  f"fake={entry.get('slow_vs_fast_fake')} hvx={entry.get('slow_vs_hvx')}",
                  flush=True)

    # --- negative controls ---------------------------------------------------
    print("== negative controls (must all be REJECTED) ==", flush=True)
    m, k, n = 4, 512, 128
    act, w, blob = make_case(m, k, n)
    want = qp.reference_partial(act, w)
    for name, why, _src in judge.NEGATIVE_CONTROLS:
        so, bid = build_variant(f"nc_{name}", root, sdk)
        rc, arr = run_case(cfg, so, runner, bid, act, blob, m, k, n, tmp)
        caught = rc != 0 or arr is None or judge.first_mismatch(arr, want) is not None
        rep = "rc!=0" if arr is None else judge.mismatch_report(arr, want)
        report["negative_controls"].append(
            {"name": name, "why": why, "caught": bool(caught), "detail": rep}
        )
        print(f"   {name:14s} caught={caught}  {rep}", flush=True)
        ok &= caught
    # data-side control: flip ONE packed byte, require the predicted partial to move
    so, bid = built["hvx"]
    geo = pf.blob_geometry(pf.LAYOUT_HELION_Q8X4X2_KBLOCK_V1, k, n)
    bad = bytearray(blob)
    bad[geo.packed_off] = (bad[geo.packed_off] + 1) & 0xFF
    rc, arr = run_case(cfg, so, runner, bid, act, bytes(bad), m, k, n, tmp)
    moved = arr is not None and judge.first_mismatch(arr, want) is not None
    report["negative_controls"].append(
        {"name": "packed_byte", "why": "one packed weight byte incremented",
         "caught": bool(moved),
         "detail": judge.mismatch_report(arr, want) if arr is not None else "rc!=0"}
    )
    print(f"   packed_byte    caught={moved}", flush=True)
    ok &= moved

    # --- rejection matrix ----------------------------------------------------
    print("== rejections (each must return its own status) ==", flush=True)
    so, bid = built["hvx"]

    def expect(label: str, want_rc: int, **kw):
        nonlocal ok
        rc, _ = run_case(cfg, so, runner, bid, act, kw.pop("blob", blob),
                         m, k, n, tmp, **kw)
        good = rc == want_rc
        report["rejections"].append(
            {"case": label, "want_rc": want_rc, "got_rc": rc, "ok": good}
        )
        print(f"   {label:24s} want={want_rc:5d} got={rc:5d} {'OK' if good else 'FAIL'}",
              flush=True)
        ok &= good

    def poke(field: str, value: int) -> bytes:
        b = bytearray(blob)
        i = pf.FIELD_INDEX[field] * 4
        b[i:i + 4] = int(value).to_bytes(4, "little")
        return bytes(b)

    expect("in2_not_empty", qp.HEX_KSTAT_IN2_NOT_EMPTY, in2_bytes=16)
    expect("act_len_wrong", qp.HEX_KSTAT_ACT_LEN,
           in0_override=act.tobytes()[:-1])
    expect("out_too_short", qp.HEX_KSTAT_OUT_LEN,
           out_bytes=qp.partial_bytes(m, k, n) - 4)
    expect("blob_bad_magic", pf.HEX_KSTAT_BLOB_BAD_MAGIC, blob=poke("magic", 0))
    expect("blob_bad_version", pf.HEX_KSTAT_BLOB_BAD_VERSION,
           blob=poke("format_version", 99))
    expect("proto_layout", pf.HEX_KSTAT_BLOB_LAYOUT_UNSUPPORTED,
           blob=poke("layout_id", pf.LAYOUT_PROTO_Q8X4X2_NBLOCK_V1))
    expect("unknown_layout", pf.HEX_KSTAT_BLOB_LAYOUT_UNKNOWN,
           blob=poke("layout_id", 0xDEAD))
    expect("shape_mismatch_k", pf.HEX_KSTAT_BLOB_SHAPE_MISMATCH, call_k=k + 256)
    expect("illegal_k_not_256", pf.HEX_KSTAT_BLOB_SHAPE_MISMATCH, call_k=k + 1)
    expect("illegal_n_not_tile", pf.HEX_KSTAT_BLOB_SHAPE_MISMATCH, call_n=n + 1)
    expect("bad_geometry_kblock", pf.HEX_KSTAT_BLOB_BAD_GEOMETRY,
           blob=poke("k_block", 32))
    expect("bad_elems", pf.HEX_KSTAT_BLOB_BAD_ELEMS, blob=poke("scale_elems", 1))
    expect("truncated_blob", pf.HEX_KSTAT_BLOB_TRUNCATED, blob=blob[:len(blob) - 128])

    # --- scale / sumw invariance --------------------------------------------
    print("== scale/sumw must not affect the integer partial ==", flush=True)
    rc0, base = run_case(cfg, so, runner, bid, act, blob, m, k, n, tmp)
    inv = {}
    for sec, off, nb in (("scale", geo.scale_off, geo.scale_bytes),
                         ("sumw", geo.sumw_off, geo.sumw_bytes)):
        b = bytearray(blob)
        b[off:off + nb] = np.full(nb // 4, 0x7F3C1122, dtype=np.uint32).tobytes()
        rc, arr = run_case(cfg, so, runner, bid, act, bytes(b), m, k, n, tmp)
        same = rc == 0 and arr is not None and np.array_equal(arr, base)
        inv[sec] = bool(same)
        print(f"   {sec:6s} rewritten -> partial unchanged: {same}", flush=True)
        ok &= same
    report["scale_sumw_invariance"] = inv

    # --- performance ---------------------------------------------------------
    print("== performance (resident session) ==", flush=True)
    pm, pk, pn = PERF_SHAPE
    act, w, blob = make_case(pm, pk, pn)
    p_act = _write(tmp / "perf_act.bin", act.tobytes())
    p_blob = _write(tmp / "perf_blob.bin", blob)
    ob = qp.partial_bytes(pm, pk, pn)
    null_so, null_bid = build_variant("null", root, sdk)
    samples: dict[str, list[float]] = {"slow": [], "hvx": [], "null": []}
    order = [("slow", built["slow"]), ("hvx", built["hvx"]),
             ("null", (null_so, null_bid))]
    for label, (vso, vbid) in order:
        sess = hr.ResidentSession(cfg, vso, runner, vbid)
        sess.open()
        try:
            for i in range(10 + args.perf_iters):
                r = sess.invoke(
                    f"p{i}", [(p_act, act.size), (p_blob, len(blob)), (None, 0)],
                    ob, tmp / "perf_out.bin",
                    mode=qp.MODE_Q8_PARTIAL_U8_V1, M=pm, N=pn, K=pk, timeout=300.0,
                )
                if i >= 10 and r.rpc_rc == 0:  # first 10 are warmup
                    samples[label].append(float(r.status["invoke_us"]))
        finally:
            sess.close()
        print(f"   {label:6s} {judge.percentiles(samples[label])}", flush=True)

    stats = {k2: judge.percentiles(v) for k2, v in samples.items() if v}
    floor = stats["null"]["median"]
    comp_slow = stats["slow"]["median"] - floor
    comp_hvx = stats["hvx"]["median"] - floor
    report["perf"] = {
        "shape": list(PERF_SHAPE),
        "warmup": 10,
        "iters": args.perf_iters,
        "unit": "us, device-side around the FastRPC invoke only",
        "raw": stats,
        "transport_floor_us": floor,
        "compute_slow_us": comp_slow,
        "compute_hvx_us": comp_hvx,
        "speedup_compute": (comp_slow / comp_hvx) if comp_hvx > 0 else None,
        "speedup_raw_invoke": stats["slow"]["median"] / stats["hvx"]["median"],
        "counts": judge.expected_counts(pm, pk, pn),
        "partial_bytes": ob,
    }
    print(f"   transport floor {floor:.0f}us | compute slow {comp_slow:.0f}us "
          f"hvx {comp_hvx:.0f}us | speedup {report['perf']['speedup_compute']:.2f}x",
          flush=True)

    report["all_green"] = bool(ok)
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(f"\nreport -> {args.out}   all_green={ok}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
