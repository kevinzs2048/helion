"""D2.1: mode 18 as a production build, on Hexagon v73.

Run:  python test/qualcomm_d21_board.py [--out /tmp/d21_report.json]

D1a-2 proved the kernel as a diagnostic. D2.1 proves the PRODUCTION artifact: the
.so that ``HexagonDeviceRunner.build_for(18)`` produces, from
``fused.kernel_c(18)``, with the shared VTCM helper compiled in and fingerprinted.
Moving a kernel into the production path does not carry its evidence across, so
every gate is re-run against the mode-18 build.

What this run does NOT do: route anything. Mode 18's numerics status is not
production-ready, so AUTO refuses it and FORCE raises -- both asserted on the
host. The board work here drives the build directly, which is how a candidate is
measured before it is allowed to be selected.

Comparisons, all inside one session per build:

    mode 18   the Q4 fidelity kernel (VTCM scratch + scalar IEEE epilogue)
    mode 17   the shipped Q4 kernel, for the envelope and for the C/A ratio
    mode 16   one representative Q8 shape, as a regression
    SLOW      each mode's own scalar path -- the device's IEEE gold

Sizes are reported three ways and never conflated: the partial the algorithm
touches (768/3072 B), the request including alignment and canaries, and the
262144 B lease the hardware actually charges. The per-RPC acquire/release is
inside every mode-18 timing; nothing is cached across calls and nothing is
subtracted.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import uuid
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from helion._compiler.qualcomm import device_runner as dr
from helion._compiler.qualcomm import f32_epilogue as ep
from helion._compiler.qualcomm import fused
from helion._compiler.qualcomm import numerics_status as ns
from helion._compiler.qualcomm import pack_format as pf
from helion._compiler.qualcomm import q4_partial as q4m
from helion._compiler.qualcomm import qf32_envelope as qe
from helion._compiler.qualcomm import quantized_api as api
from helion._compiler.qualcomm import routing as rt
from helion._compiler.qualcomm.device import hexagon_cross as hx
from helion._compiler.qualcomm.device import hexagon_runner as hr

import qualcomm_m5b_judge as judge
import qualcomm_m5c_board as m5c
import qualcomm_m5d_board as m5d

Q4 = pf.LAYOUT_HELION_Q4X4X2_KBLOCK_V1
Q8 = pf.LAYOUT_HELION_Q8X4X2_KBLOCK_V1
M16, M17, M18 = 16, 17, fused.MODE_Q4_FUSED_U8_F32_SCALAR_EPILOGUE_V1
SHAPES = [("K768_N2304", 768, 2304), ("K768_N768", 768, 768),
          ("K768_N3072", 768, 3072), ("K3072_N768", 3072, 768)]
Q8_REGRESSION_SHAPE = ("K768_N768", 768, 768)
MS = (1, 28)
WARMUP, TIMED = 10, 50
FAULT_0x8000040D = 0x8000040D
PROJECTIONS_EACH = 12          # GPT-2 has 12 of each of the four projections
DECODE_STEPS = 15
HEX_KSTAT_BLOB_LAYOUT_UNSUPPORTED = 212
HEX_KSTAT_EPILOGUE_OUT_LEN = 245
HEX_KSTAT_PARTIAL_LEN = 244
HEX_ERR_BAD_MODE = 1003


def fixture(layout: int, m: int, k: int, n: int):
    d = k // pf.K_BLOCK
    rng = np.random.default_rng(97)
    w = m5c.q4_weight(k, n)
    ws = m5d.real_scales(d, n, seed=d)
    asc = m5d.act_scales(m, seed=m)
    blob = pf.build_blob(torch.from_numpy(w), torch.from_numpy(ws),
                         layout_id=layout)
    act = rng.integers(0, 256, size=(m, k)).astype(np.uint8)
    part = q4m.reference_partial(act, w).reshape(m, d, n).astype(np.int32)
    return blob, act, asc, ws, part, ep.reference_fp32_ops(part, ws, asc)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/d21_report.json")
    ap.add_argument("--warmup", type=int, default=WARMUP)
    ap.add_argument("--timed", type=int, default=TIMED)
    args = ap.parse_args()

    sdk = Path(os.environ["HEXAGON_SDK_ROOT"])
    runner = dr.HexagonDeviceRunner()          # counters build: what D4 would use
    tmp = runner.root / "d21io"
    tmp.mkdir(parents=True, exist_ok=True)

    rep: dict = {
        "stage": "D2.1: mode 18 as a production build",
        "target": "QCS8550 Hexagon v73 DSP/HVX",
        "kernel": "M5 hand-written C, NOT Helion-compiled",
        "mode_18": "Q4_FUSED_U8_F32_SCALAR_EPILOGUE_V1 -- Q4 FIDELITY CANDIDATE, "
                   "not the default; mode 17 remains the default Q4 kernel",
        "d1a_baselines_carried_forward": {
            "M1_weighted_C_over_A": 1.553,
            "M28_weighted_C_over_A": 2.152,
            "prefill_plus_15_decodes_C_over_A": 1.783,
            "partial_vtcm_peak_bytes": "768 (D=3) / 3072 (D=12)",
            "vtcm_granted_bytes": 262144,
            "note": ("the lease the scheduler sees is 256 KiB on every call; "
                     "the 768/3072 B is only what the algorithm touches"),
        },
        "warmup": args.warmup, "timed": args.timed,
        "checks": [], "rows": [], "disasm": {}, "negative_controls": [],
    }
    try:
        rep["head"] = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True,
            cwd=str(Path(__file__).resolve().parent.parent)).stdout.strip()
    except Exception:                                    # pragma: no cover
        pass

    ok = True

    def check(label, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        rep["checks"].append({"case": label, "ok": bool(cond), "detail": str(detail)})
        print(f"   {label:66s} {'OK ' if cond else 'FAIL'} {detail}", flush=True)
        return bool(cond)

    # ---- host-side gates that must hold before the board is touched -------
    print("== routing and status gates (host) ==", flush=True)
    auto = rt.decide(rt.RouteConfig(execution="device", mode=rt.Mode.AUTO),
                     act_dtype="uint8", k=768, n=768, layout_id=Q4, mode=M18)
    check("AUTO refuses mode 18 (numerics not production-ready)",
          auto.selected_path is rt.Path.LEGACY,
          str(auto.unsupported_reasons))
    default = rt.decide(rt.RouteConfig(execution="device", mode=rt.Mode.AUTO),
                        act_dtype="uint8", k=768, n=768, layout_id=Q4)
    check("default Q4 still routes to mode 17",
          default.mode == M17 and default.selected_path is rt.Path.FAST,
          f"mode={default.mode}")
    check("mode 18's numerics status is not production-ready",
          not ns.is_production_ready(rt.NUMERICS_FOR_MODE[M18]),
          rt.NUMERICS_FOR_MODE[M18])

    # ---- fresh builds, old remote directories removed ---------------------
    print("== fresh production builds ==", flush=True)
    builds = {}
    for mode in (M16, M17, M18):
        b = runner.build_for(mode, hvx=True)
        builds[mode] = b
        key = api.kernel_build_key(mode)
        rep.setdefault("builds", {})[str(mode)] = {
            "build_id": b.build_id, "cache_id": b.cache_id,
            "numerics_contract": key.numerics_contract,
            "deps": fused.dependency_headers(mode),
            "support_sources": fused.support_sources(mode),
        }
        print(f"   mode {mode}: build {b.build_id} cache {b.cache_id[:12]}",
              flush=True)
    check("mode 17 and mode 18 have different build ids",
          builds[M17].build_id != builds[M18].build_id,
          f"{builds[M17].build_id} vs {builds[M18].build_id}")
    check("mode 18 compiled the shared VTCM helper",
          fused.support_sources(M18) == ["helion_vtcm.c"])

    # ---- disassembly, on the production artifact --------------------------
    def ev(so, sym):
        body = judge.entry_disassembly(so, sdk, sym)
        lines = [ln for ln in body.splitlines() if ln.strip()]
        low = body.lower()
        stores = [ln.strip() for ln in lines
                  if "vmemu(" in ln and ln.index("vmemu(") < ln.rindex("=")]
        return {"symbol": sym, "instructions": len(lines),
                "vrmpy": low.count("vrmpy"), "sfmpy": low.count("sfmpy"),
                "sfadd": low.count("sfadd"), "qf32": low.count("qf32"),
                "sffma": low.count("sffma"),
                "allocframe": [ln.split("allocframe(")[1].split(")")[0]
                               for ln in lines if "allocframe(" in ln],
                "vector_stores": len(stores),
                "vector_stores_on_sp_or_fp": [
                    s for s in stores if "vmemu(r29" in s or "vmemu(r30" in s],
                "vtcm_acquire_calls": low.count("<helion_vtcm_acquire@plt>"),
                "vtcm_release_calls": low.count("<helion_vtcm_release@plt>")}

    e18 = ev(builds[M18].so_path, "fused_q4_scalar_epi_vtcm")
    e17 = ev(builds[M17].so_path, "fused_hvx")
    rep["disasm"] = {"18": e18, "17": e17}
    check("mode 18: vrmpy present, sfmpy/sfadd present, qf32=0, FMA=0",
          e18["vrmpy"] > 0 and e18["sfmpy"] > 0 and e18["sfadd"] > 0
          and e18["qf32"] == 0 and e18["sffma"] == 0,
          f"vrmpy={e18['vrmpy']} sfmpy={e18['sfmpy']} sfadd={e18['sfadd']} "
          f"qf32={e18['qf32']} sffma={e18['sffma']}")
    check("mode 18: same vrmpy structure as mode 17",
          e18["vrmpy"] == e17["vrmpy"], f"{e18['vrmpy']} vs {e17['vrmpy']}")
    check("mode 17: still the qf32 kernel (unchanged)", e17["qf32"] > 0,
          f"qf32={e17['qf32']}")
    check("mode 18: no partial vector store on SP/FP",
          not e18["vector_stores_on_sp_or_fp"] and e18["vector_stores"] > 0,
          f"{e18['vector_stores']} stores")
    check("mode 18: one acquire site, a release on each of the three exits",
          e18["vtcm_acquire_calls"] == 1 and e18["vtcm_release_calls"] == 3,
          f"acq={e18['vtcm_acquire_calls']} rel={e18['vtcm_release_calls']}")

    sess = {m: runner._session(b) for m, b in builds.items()}
    faults: list = []

    def call(mode, blob, act, asc, m, k, n, *, out_extra=None, mode_override=None,
             hvx=True):
        rid = "d21" + uuid.uuid4().hex[:10]
        lo = tmp / f"{rid}.bin"
        slots = fused.counter_slots(mode)
        ob = m * n * 4 + slots * 4 if out_extra is None else out_extra
        r = sess[mode].invoke(
            rid, [(act.tobytes(), act.size), (blob, len(blob)),
                  (asc.astype(np.float32).tobytes(), m * 4)], ob, lo,
            mode=mode if mode_override is None else mode_override,
            M=m, N=n, K=k)
        if r.rpc_rc == FAULT_0x8000040D:
            faults.append((mode, m, n, k))
        out = cnt = None
        if r.rpc_rc == 0:
            raw = lo.read_bytes()
            out = np.frombuffer(raw[:m * n * 4], dtype=np.float32).reshape(m, n)
            cnt = dict(zip(fused.counter_names(mode),
                           (int(x) for x in
                            np.frombuffer(raw[m * n * 4:], dtype=np.int32))))
            out = out.copy()
        lo.unlink(missing_ok=True)
        return r.rpc_rc, out, cnt

    try:
        # ---- correctness matrix -------------------------------------------
        print("== correctness: mode 18 vs the device scalar gold ==", flush=True)
        for shape, K, N in SHAPES:
            D = K // pf.K_BLOCK
            for M in MS:
                blob, act, asc, ws, part, ref32 = fixture(Q4, M, K, N)
                row = {"shape": shape, "K": K, "N": N, "D": D, "M": M}
                blob_before = bytes(blob)

                # the device's own scalar gold, from the mode-18 build
                sb = runner.build_for(M18, hvx=False)
                s_sess = runner._session(sb)
                rid = "gold" + uuid.uuid4().hex[:8]
                lo = tmp / f"{rid}.bin"
                rs = s_sess.invoke(
                    rid, [(act.tobytes(), act.size), (blob, len(blob)),
                          (asc.astype(np.float32).tobytes(), M * 4)],
                    M * N * 4 + fused.counter_slots(M18) * 4, lo,
                    mode=M18, M=M, N=N, K=K)
                gold = np.frombuffer(lo.read_bytes()[:M * N * 4],
                                     dtype=np.float32).reshape(M, N).copy()
                lo.unlink(missing_ok=True)
                if rs.rpc_rc != 0:
                    raise RuntimeError(f"scalar gold rpc_rc={rs.rpc_rc}")

                rc18, out18, cnt18 = call(M18, blob, act, asc, M, K, N)
                rc17, out17, _ = call(M17, blob, act, asc, M, K, N)
                if rc18 or rc17:
                    raise RuntimeError(f"{shape} M={M} rc18={rc18} rc17={rc17}")

                row["mode18_vs_device_scalar_mismatch"] = int((out18 != gold).sum())
                row["mode18_vs_device_scalar_max_ulp"] = int(
                    ep.ulp_diff(out18, gold).max())
                row["device_scalar_vs_host_frozen_mismatch"] = int(
                    (gold != ref32).sum())
                v = qe.envelope_verdict(out17.astype(np.float64),
                                        gold.astype(np.float64), part, ws, asc)
                row["mode17_envelope"] = {"passes": bool(v["passes"]),
                                          "max_ratio": float(v["max_ratio"])}
                row["counters_18"] = cnt18
                row["blob_unchanged"] = bytes(blob) == blob_before

                if not check(f"[{shape} M={M}] mode 18 is bit-identical to the "
                             f"device scalar IEEE gold",
                             row["mode18_vs_device_scalar_mismatch"] == 0
                             and row["mode18_vs_device_scalar_max_ulp"] == 0,
                             f"mismatch={row['mode18_vs_device_scalar_mismatch']}"
                             f"/{out18.size}"):
                    rep["rows"].append(row)
                    raise SystemExit(_finish(rep, args.out, False))
                check(f"[{shape} M={M}] device scalar == host frozen fp32 order",
                      row["device_scalar_vs_host_frozen_mismatch"] == 0,
                      str(row["device_scalar_vs_host_frozen_mismatch"]))
                check(f"[{shape} M={M}] mode 17 still inside V73_QF32_EPILOGUE",
                      row["mode17_envelope"]["passes"],
                      f"max_ratio={row['mode17_envelope']['max_ratio']:.3e}")

                peak = D * 64 * 4
                requested = ((peak + 127) & ~127) + 2 * fused.CANARY_BYTES + 128
                base = cnt18["vtcm_base_addr"] & 0xFFFFFFFF
                scr = cnt18["scratch_addr"] & 0xFFFFFFFF
                row["vtcm"] = {
                    "partial_vtcm_peak_bytes": cnt18["partial_vtcm_peak_bytes"],
                    "vtcm_requested_bytes": cnt18["vtcm_requested_bytes"],
                    "vtcm_granted_bytes": cnt18["vtcm_granted_bytes"],
                    "base_addr": f"0x{base:08X}", "scratch_addr": f"0x{scr:08X}"}
                check(f"[{shape} M={M}] partial address comes from the VTCM "
                      f"lease, 128B-aligned",
                      scr == (((base + 127) & ~127) + fused.CANARY_BYTES)
                      and scr % 128 == 0
                      and scr + peak <= base + cnt18["vtcm_granted_bytes"],
                      f"base=0x{base:08X} scratch=0x{scr:08X}")
                check(f"[{shape} M={M}] three sizes: peak {peak} / requested "
                      f"{requested} / granted 262144",
                      cnt18["partial_vtcm_peak_bytes"] == peak
                      and cnt18["vtcm_requested_bytes"] == requested
                      and cnt18["vtcm_granted_bytes"] == 262144,
                      f"{cnt18['partial_vtcm_peak_bytes']}/"
                      f"{cnt18['vtcm_requested_bytes']}/"
                      f"{cnt18['vtcm_granted_bytes']}")
                check(f"[{shape} M={M}] acquire/release 1/1, canaries checked "
                      f"every tile, partial_ddr_bytes 0",
                      cnt18["vtcm_acquires"] == 1 and cnt18["vtcm_releases"] == 1
                      and cnt18["canary_checks"] == M * (N // 64)
                      and cnt18["partial_ddr_bytes"] == 0,
                      f"acq={cnt18['vtcm_acquires']} rel={cnt18['vtcm_releases']} "
                      f"canary={cnt18['canary_checks']} "
                      f"ddr={cnt18['partial_ddr_bytes']}")
                check(f"[{shape} M={M}] the input blob was not modified",
                      row["blob_unchanged"])

                # ---- performance, 17 and 18 alternating ------------------
                times = {M17: [], M18: []}
                for i in range(args.warmup + args.timed):
                    for mode in (M17, M18):
                        rid = "t" + uuid.uuid4().hex[:10]
                        lo = tmp / f"{rid}.bin"
                        r = sess[mode].invoke(
                            rid, [(act.tobytes(), act.size), (blob, len(blob)),
                                  (asc.astype(np.float32).tobytes(), M * 4)],
                            M * N * 4 + fused.counter_slots(mode) * 4, lo,
                            mode=mode, M=M, N=N, K=K)
                        if r.rpc_rc != 0:
                            raise RuntimeError(f"perf rpc_rc={r.rpc_rc}")
                        if i >= args.warmup:
                            t = hr.invoke_us(r.status)
                            if t is not None:
                                times[mode].append(float(t))
                        lo.unlink(missing_ok=True)
                for name, mode in (("mode17", M17), ("mode18", M18)):
                    t = times[mode]
                    row[name] = {"n": len(t),
                                 "invoke_us_median": statistics.median(t),
                                 "p10": float(np.percentile(t, 10)),
                                 "p90": float(np.percentile(t, 90))}
                row["m18_over_m17"] = (row["mode18"]["invoke_us_median"]
                                       / row["mode17"]["invoke_us_median"])
                rep["rows"].append(row)
                print(f"   {shape} M={M:2d}: 17 "
                      f"{row['mode17']['invoke_us_median']:8.0f}us  18 "
                      f"{row['mode18']['invoke_us_median']:8.0f}us  "
                      f"18/17={row['m18_over_m17']:.2f}", flush=True)
                Path(args.out).write_text(json.dumps(rep, indent=2, default=str))

        # ---- Q8 regression on mode 16 -------------------------------------
        print("== Q8 regression (mode 16) ==", flush=True)
        shape, K, N = Q8_REGRESSION_SHAPE
        for M in MS:
            blob8, act8, asc8, ws8, part8, ref8 = fixture(Q8, M, K, N)
            rc16, out16, _ = call(M16, blob8, act8, asc8, M, K, N)
            sb8 = runner.build_for(M16, hvx=False)
            s8 = runner._session(sb8)
            rid = "g8" + uuid.uuid4().hex[:8]
            lo = tmp / f"{rid}.bin"
            r8 = s8.invoke(rid, [(act8.tobytes(), act8.size), (blob8, len(blob8)),
                                 (asc8.astype(np.float32).tobytes(), M * 4)],
                           M * N * 4 + fused.counter_slots(M16) * 4, lo,
                           mode=M16, M=M, N=N, K=K)
            gold8 = np.frombuffer(lo.read_bytes()[:M * N * 4],
                                  dtype=np.float32).reshape(M, N).copy()
            lo.unlink(missing_ok=True)
            v8 = qe.envelope_verdict(out16.astype(np.float64),
                                     gold8.astype(np.float64), part8, ws8, asc8)
            check(f"[Q8 {shape} M={M}] mode 16 unchanged: gold matches host, "
                  f"envelope passes",
                  rc16 == 0 and r8.rpc_rc == 0 and int((gold8 != ref8).sum()) == 0
                  and bool(v8["passes"]),
                  f"max_ratio={v8['max_ratio']:.3e}")

        check(f"zero 0x{FAULT_0x8000040D:08X} across every call", not faults,
              str(faults[:4]))

        # ---- negative controls --------------------------------------------
        print("== negative controls ==", flush=True)
        blob, act, asc, _, _, _ = fixture(Q4, 1, 768, 768)
        blob8, act8, asc8, _, _, _ = fixture(Q8, 1, 768, 768)

        def control(label, expect, fn):
            rc = fn()
            rep["negative_controls"].append(
                {"case": label, "expected": expect, "got": rc})
            check(f"negative control: {label} -> {expect}", rc == expect,
                  f"got {rc}")

        control("a Q8 blob handed to mode 18",
                HEX_KSTAT_BLOB_LAYOUT_UNSUPPORTED,
                lambda: call(M18, blob8, act8, asc8, 1, 768, 768)[0])
        control("mode 18 called with mode 17's selector", HEX_ERR_BAD_MODE,
                lambda: call(M18, blob, act, asc, 1, 768, 768,
                             mode_override=M17)[0])
        control("wrong out0 length", HEX_KSTAT_EPILOGUE_OUT_LEN,
                lambda: call(M18, blob, act, asc, 1, 768, 768,
                             out_extra=1 * 768 * 4)[0])
        big_k = pf.K_BLOCK * (fused.SCALAR_EPI_MAX_D + 1)
        blob_big, act_big, asc_big, _, _, _ = fixture(Q4, 1, big_k, 64)
        control(f"D={big_k // pf.K_BLOCK} beyond the VTCM scratch",
                HEX_KSTAT_PARTIAL_LEN,
                lambda: call(M18, blob_big, act_big, asc_big, 1, big_k, 64)[0])
        rc_after, out_after, _ = call(M18, blob, act, asc, 1, 768, 768)
        check("the session still serves mode 18 after every refusal",
              rc_after == 0 and out_after is not None, f"rc={rc_after}")

        # ---- the decision table -------------------------------------------
        def weighted(m, key):
            return PROJECTIONS_EACH * sum(
                r[key]["invoke_us_median"] for r in rep["rows"] if r["M"] == m)

        a1, c1 = weighted(1, "mode17"), weighted(1, "mode18")
        a28, c28 = weighted(28, "mode17"), weighted(28, "mode18")
        rep["decision"] = {
            "M1_48_projection_us": {"mode17": a1, "mode18": c1,
                                    "m18_over_m17": c1 / a1},
            "M28_48_projection_us": {"mode17": a28, "mode18": c28,
                                     "m18_over_m17": c28 / a28},
            "prefill_plus_15_decodes_us": {
                "mode17": a28 + DECODE_STEPS * a1,
                "mode18": c28 + DECODE_STEPS * c1,
                "m18_over_m17": ((c28 + DECODE_STEPS * c1)
                                 / (a28 + DECODE_STEPS * a1))},
            "acquire_release_included": True,
            "lease_cost_subtracted": False,
        }
        print(f"\n   M=1  48-projection: 17 {a1/1e3:.1f} ms  18 {c1/1e3:.1f} ms "
              f"18/17={c1/a1:.3f}", flush=True)
        print(f"   M=28 48-projection: 17 {a28/1e3:.1f} ms  18 {c28/1e3:.1f} ms "
              f"18/17={c28/a28:.3f}", flush=True)
        check("M=1 weighted mode18/mode17 <= 2.0", c1 / a1 <= 2.0,
              f"{c1 / a1:.3f}")
    finally:
        try:
            for s in set(sess.values()):
                s.close()
        except Exception as e:                           # pragma: no cover
            rep["close_error"] = f"{type(e).__name__}: {e}"

    return _finish(rep, args.out, ok)


def _finish(rep: dict, out: str, ok: bool) -> int:
    rep["all_green"] = bool(ok)
    Path(out).write_text(json.dumps(rep, indent=2, default=str))
    print(f"\nreport -> {out}   all_green={rep['all_green']}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
