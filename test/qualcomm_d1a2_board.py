"""D1a-2: the C diagnostic kernel with its partial physically in VTCM.

Run:  python test/qualcomm_d1a2_board.py [--out /tmp/d1a2_report.json]

D1.5 said ``partial_ddr_bytes = 0`` on the strength of the C source. That was an
argument, not a measurement: a tile-local array is free to live on the stack, and
the stack is DDR. D1a-2 puts the partial in a lease taken through the shared
per-RPC helper and then earns the claim three ways at once --

* **physically**: the device reports the lease base and the scratch address it
  derived, and the host checks that the scratch is inside the lease, 128-byte
  aligned, and one canary block past the base;
* **structurally**: the disassembly shows the partial's vector stores based on a
  register that is not SP or FP, one acquire and one release per call, and a
  stack frame that no longer carries a scratch array at all;
* **behaviourally**: canaries on both sides of the scratch are checked after
  every N tile, so a stray store is caught where it happened.

A and C are the SAME BUILD and the SAME SESSION: one object defines both
``fused_hvx`` (the mode-17 algorithm, untouched) and ``fused_hvx_vtcm``, and
``eps`` picks one per call. A comparison between them is therefore not a
comparison between two compilations. ``eps=2`` runs the device's own
``fused_scalar``, which is what C is required to match bit for bit.

Three sizes are reported and never conflated:

    partial_vtcm_peak_bytes   what the algorithm actually touches (768 / 3072)
    vtcm_requested_bytes      that plus 128B alignment slack and two canaries
    vtcm_granted_bytes        what the hardware charged (262144) -- the number
                              the resource scheduler sees

The cost of acquiring and releasing a lease on every RPC is inside every C
timing here. Nothing is cached across calls and nothing is subtracted.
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

from helion._compiler.qualcomm import f32_epilogue as ep
from helion._compiler.qualcomm import pack_format as pf
from helion._compiler.qualcomm import q4_partial as q4m
from helion._compiler.qualcomm import qf32_envelope as qe
from helion._compiler.qualcomm.device import hexagon_cross as hx
from helion._compiler.qualcomm.device import hexagon_runner as hr
from helion._compiler.qualcomm.hexagon_device import DeviceConfig

import qualcomm_d1_fused_c as d15
import qualcomm_d1a_fused_c as d1a
import qualcomm_m5b_judge as judge
import qualcomm_m5c_board as m5c
import qualcomm_m5d_board as m5d

Q4 = pf.LAYOUT_HELION_Q4X4X2_KBLOCK_V1
SHAPES = [("K768_N2304", 768, 2304), ("K768_N768", 768, 768),
          ("K768_N3072", 768, 3072), ("K3072_N768", 3072, 768)]
MS = (1, 28)
WARMUP, TIMED = 10, 50
FAULT_0x8000040D = 0x8000040D
# GPT-2 has 12 of each of the four projections, so the weights are equal.
PROJECTIONS_EACH = 12
DECODE_STEPS = 15          # one M=28 prefill + 15 M=1 decodes


def fixture(m: int, k: int, n: int):
    d = k // pf.K_BLOCK
    rng = np.random.default_rng(97)
    w = m5c.q4_weight(k, n)
    ws = m5d.real_scales(d, n, seed=d)
    asc = m5d.act_scales(m, seed=m)
    blob = pf.build_blob(torch.from_numpy(w), torch.from_numpy(ws), layout_id=Q4)
    act = rng.integers(0, 256, size=(m, k)).astype(np.uint8)
    part = q4m.reference_partial(act, w).reshape(m, d, n).astype(np.int32)
    return blob, act, asc, ws, part, ep.reference_fp32_ops(part, ws, asc)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/d1a2_report.json")
    ap.add_argument("--warmup", type=int, default=WARMUP)
    ap.add_argument("--timed", type=int, default=TIMED)
    args = ap.parse_args()

    cfg = DeviceConfig.from_env()
    sdk = Path(os.environ["HEXAGON_SDK_ROOT"])
    d = hx.device_dir()
    root = Path("/tmp/d1a2_board")
    root.mkdir(parents=True, exist_ok=True)
    tmp = root / "io"
    tmp.mkdir(exist_ok=True)

    rep: dict = {
        "stage": "D1a-2: physical VTCM partial, correctness and fresh-build perf",
        "target": "QCS8550 Hexagon v73 DSP/HVX",
        "kernel": "M5 hand-written C, NOT Helion-compiled",
        "variants": {"A": "fused_hvx (mode-17 qf32 algorithm, untouched)",
                     "C": "fused_hvx_vtcm (VTCM scratch + scalar IEEE epilogue)",
                     "S": "fused_scalar (the device's own scalar IEEE gold)"},
        "one_build_one_session": True,
        "warmup": args.warmup, "timed": args.timed,
        "checks": [], "rows": [], "disasm": {},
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
        print(f"   {label:64s} {'OK ' if cond else 'FAIL'} {detail}", flush=True)
        return bool(cond)

    # ---- fresh build, and the old remote artifacts removed ----------------
    print("== fresh build (helper in the fingerprint) ==", flush=True)
    k_src, a_src = d1a.sources()
    res = hx.cross_compile_skel(
        k_src, a_src, root / "build",
        dependencies=[d / "helion_vtcm.h", d / "helion_f32_epilogue.h"],
        support_sources=[d / "helion_vtcm.c"])
    rep["build"] = {"build_id": res.build_id,
                    "elf": hx.assert_hexagon_elf(res.so_path),
                    "dependencies": res.fingerprint.get("dependencies"),
                    "support_sources": res.fingerprint.get("support_sources")}
    print(f"   build {res.build_id}", flush=True)

    # ---- disassembly gates, before anything runs -------------------------
    def ev(sym: str) -> dict:
        body = judge.entry_disassembly(res.so_path, sdk, sym)
        lines = [ln for ln in body.splitlines() if ln.strip()]
        low = body.lower()
        stores = [ln.strip() for ln in lines
                  if "vmemu(" in ln and ln.index("vmemu(") < ln.rindex("=")]
        return {
            "symbol": sym, "instructions": len(lines),
            "vrmpy": low.count("vrmpy"), "sfmpy": low.count("sfmpy"),
            "sfadd": low.count("sfadd"), "qf32": low.count("qf32"),
            "sffma": low.count("sffma"),
            "allocframe": [ln.split("allocframe(")[1].split(")")[0]
                           for ln in lines if "allocframe(" in ln],
            "vector_stores": len(stores),
            "vector_stores_on_sp_or_fp": [s for s in stores
                                          if "vmemu(r29" in s or "vmemu(r30" in s],
            "vtcm_acquire_calls": low.count("<helion_vtcm_acquire@plt>"),
            "vtcm_release_calls": low.count("<helion_vtcm_release@plt>"),
            "align128_mask": low.count("and(") and ("#-0x80" in low),
        }

    eva, evc = ev("fused_hvx"), ev("fused_hvx_vtcm")
    rep["disasm"] = {"A": eva, "C": evc}
    check("C: HVX dot kept, scalar IEEE epilogue, no qf32, no FMA",
          not d1a.assert_shape(evc),
          f"vrmpy={evc['vrmpy']} sfmpy={evc['sfmpy']} sfadd={evc['sfadd']} "
          f"qf32={evc['qf32']} sffma={evc['sffma']}")
    check("C: vrmpy structure identical to A (same integer dot)",
          evc["vrmpy"] == eva["vrmpy"], f"{evc['vrmpy']} vs {eva['vrmpy']}")
    check("A: still the qf32 kernel (contrast)", eva["qf32"] > 0,
          f"qf32={eva['qf32']}")
    check("C: no partial vector store based on SP or FP",
          not evc["vector_stores_on_sp_or_fp"] and evc["vector_stores"] > 0,
          f"{evc['vector_stores']} vector stores, "
          f"{len(evc['vector_stores_on_sp_or_fp'])} on SP/FP")
    check("C: exactly one VTCM acquire call site",
          evc["vtcm_acquire_calls"] == 1, str(evc["vtcm_acquire_calls"]))
    check("C: a release call site on every exit (overflow, canary, success)",
          evc["vtcm_release_calls"] == 3, str(evc["vtcm_release_calls"]))
    check("C: the scratch address is 128-byte aligned in code",
          bool(evc["align128_mask"]), "and(...,#-0x80) present")

    # the stack frame the D1.5 kernel needed for the same scratch
    d15_res = hx.cross_compile_skel(d15.kernel_c(), d15.sources()[1],
                                    root / "build_d15")
    d15_body = judge.entry_disassembly(d15_res.so_path, sdk, "fused_hvx")
    d15_frames = [ln.split("allocframe(")[1].split(")")[0]
                  for ln in d15_body.splitlines() if "allocframe(" in ln]
    rep["stack_frame"] = {
        "d1a2_vtcm": evc["allocframe"], "d15_stack_scratch": d15_frames,
        "note": ("the D1.5 kernel reserved HFU_MAX_D x 64 int32 on the stack "
                 "(4096 B) whatever D was; the VTCM kernel reserves none, so "
                 "the frame cannot grow with D -- the 2304 B a D=3->12 stack "
                 "scratch would have added does not exist to be measured"),
    }
    frame_c = int(evc["allocframe"][0].replace("#", ""), 16)
    frame_15 = max(int(f.replace("#", ""), 16) for f in d15_frames)
    check("C: stack frame carries no scratch array (and cannot grow with D)",
          frame_c < 1024 and frame_15 - frame_c > 4000,
          f"D1a-2 {frame_c} B vs D1.5 stack version {frame_15} B")

    # ---- session ----------------------------------------------------------
    runner = hr.build_runner(root / "runner").path
    # the 4th argument IS the build id: it names the remote directory, so
    # passing the real one is what makes "fresh build" checkable
    sess = hr.ResidentSession(cfg, res.so_path, runner, res.build_id)
    subprocess.run([cfg.adb, "-s", cfg.device, "shell",
                    f"rm -rf {sess.remote_dir}"], capture_output=True)
    rep["remote_dir_cleaned"] = sess.remote_dir
    ready = sess.open()
    rep["session"] = {"id": sess.session_id, "build_id": res.build_id,
                      "ready_build_id": ready.get("build_id")}
    check("the session runs THIS build (no stale remote artifact)",
          ready.get("build_id") == res.build_id,
          f"{ready.get('build_id')} vs {res.build_id}")

    faults: list = []
    try:
        for shape, K, N in SHAPES:
            D = K // pf.K_BLOCK
            for M in MS:
                blob, act, asc, ws, part, ref32 = fixture(M, K, N)
                did = sess.put_weight(f"{shape}_M{M}", blob, Q4, K, N)
                weight = hr.ResidentWeight(cache_id=did)
                ab_, sb = act.tobytes(), asc.astype(np.float32).tobytes()
                ob = M * N * 4 + d1a.CN_SLOTS * 4
                row = {"shape": shape, "K": K, "N": N, "D": D, "M": M}

                def run(variant: int) -> tuple[np.ndarray, dict, dict]:
                    rid = "d1a2" + uuid.uuid4().hex[:10]
                    lo = tmp / f"{rid}.bin"
                    r = sess.invoke(rid, [(ab_, len(ab_)), (weight, len(blob)),
                                          (sb, len(sb))], ob, lo,
                                    mode=d1a.MODE, M=M, N=N, K=K, eps=variant)
                    if r.rpc_rc == FAULT_0x8000040D:
                        faults.append((shape, M, variant))
                    if r.rpc_rc != 0:
                        raise RuntimeError(
                            f"{shape} M={M} variant={variant} rpc_rc={r.rpc_rc}")
                    raw = lo.read_bytes()
                    out = np.frombuffer(raw[:M * N * 4],
                                        dtype=np.float32).reshape(M, N)
                    cnt = dict(zip(d1a.CN_NAMES,
                                   (int(x) for x in
                                    np.frombuffer(raw[M * N * 4:], dtype=np.int32))))
                    lo.unlink(missing_ok=True)
                    return out.copy(), cnt, r.status

                out_s, cnt_s, st_s = run(d1a.VARIANT_S)
                out_a, cnt_a, st_a = run(d1a.VARIANT_A)
                out_c, cnt_c, st_c = run(d1a.VARIANT_C)
                row["counters_C"] = cnt_c
                row["rpc_per_call"] = 1

                # -- correctness ---------------------------------------------
                row["C_vs_device_scalar_mismatch"] = int((out_c != out_s).sum())
                row["C_vs_device_scalar_max_ulp"] = int(
                    ep.ulp_diff(out_c, out_s).max())
                row["S_vs_host_reference_mismatch"] = int((out_s != ref32).sum())
                row["A_vs_device_scalar_mismatch"] = int((out_a != out_s).sum())
                v = qe.envelope_verdict(out_a.astype(np.float64),
                                        out_s.astype(np.float64), part, ws, asc)
                row["A_envelope"] = {"passes": bool(v["passes"]),
                                     "max_ratio": float(v["max_ratio"])}
                if not check(f"[{shape} M={M}] C is bit-identical to the DEVICE "
                             f"scalar IEEE gold",
                             row["C_vs_device_scalar_mismatch"] == 0
                             and row["C_vs_device_scalar_max_ulp"] == 0,
                             f"mismatch={row['C_vs_device_scalar_mismatch']}/"
                             f"{out_c.size} ulp={row['C_vs_device_scalar_max_ulp']}"):
                    rep["rows"].append(row)
                    rep["stopped"] = f"C mismatch at {shape} M={M}"
                    raise SystemExit(_finish(rep, args.out, False))
                check(f"[{shape} M={M}] the device scalar gold matches the host "
                      f"frozen order", row["S_vs_host_reference_mismatch"] == 0,
                      str(row["S_vs_host_reference_mismatch"]))
                check(f"[{shape} M={M}] A stays inside V73_QF32_EPILOGUE",
                      row["A_envelope"]["passes"],
                      f"max_ratio={row['A_envelope']['max_ratio']:.3e}")

                # -- the physical evidence -----------------------------------
                base, scr = cnt_c["vtcm_base_addr"] & 0xFFFFFFFF, \
                    cnt_c["scratch_addr"] & 0xFFFFFFFF
                want_scratch = (((base + 127) & ~127) + d1a.CANARY_BYTES) & 0xFFFFFFFF
                peak = D * 64 * 4
                requested = ((peak + 127) & ~127) + 2 * d1a.CANARY_BYTES + 128
                row["vtcm"] = {
                    "partial_vtcm_peak_bytes": cnt_c["partial_vtcm_peak_bytes"],
                    "vtcm_requested_bytes": cnt_c["vtcm_requested_bytes"],
                    "vtcm_granted_bytes": cnt_c["vtcm_granted_bytes"],
                    "base_addr": f"0x{base:08X}", "scratch_addr": f"0x{scr:08X}",
                }
                check(f"[{shape} M={M}] the scratch is inside the lease, "
                      f"128B-aligned, past the canary",
                      scr == want_scratch and scr % 128 == 0
                      and scr + peak <= base + cnt_c["vtcm_granted_bytes"],
                      f"base=0x{base:08X} scratch=0x{scr:08X} "
                      f"want=0x{want_scratch:08X}")
                check(f"[{shape} M={M}] three sizes as specified "
                      f"(peak/requested/granted)",
                      cnt_c["partial_vtcm_peak_bytes"] == peak
                      and cnt_c["vtcm_requested_bytes"] == requested
                      and cnt_c["vtcm_granted_bytes"] == 262144,
                      f"peak={cnt_c['partial_vtcm_peak_bytes']} "
                      f"requested={cnt_c['vtcm_requested_bytes']} "
                      f"granted={cnt_c['vtcm_granted_bytes']}")
                check(f"[{shape} M={M}] one acquire, one release, canaries "
                      f"checked every tile",
                      cnt_c["vtcm_acquires"] == 1 and cnt_c["vtcm_releases"] == 1
                      and cnt_c["canary_checks"] == M * (N // 64),
                      f"acq={cnt_c['vtcm_acquires']} rel={cnt_c['vtcm_releases']} "
                      f"canary_checks={cnt_c['canary_checks']} "
                      f"(expected {M * (N // 64)})")
                check(f"[{shape} M={M}] partial_ddr_bytes = 0",
                      cnt_c["partial_ddr_bytes"] == 0,
                      str(cnt_c["partial_ddr_bytes"]))

                # -- performance, A and C alternating in this session ---------
                times = {d1a.VARIANT_A: [], d1a.VARIANT_C: []}
                for i in range(args.warmup + args.timed):
                    for variant in (d1a.VARIANT_A, d1a.VARIANT_C):
                        rid = "p" + uuid.uuid4().hex[:10]
                        lo = tmp / f"{rid}.bin"
                        r = sess.invoke(rid, [(ab_, len(ab_)),
                                              (weight, len(blob)), (sb, len(sb))],
                                        ob, lo, mode=d1a.MODE, M=M, N=N, K=K,
                                        eps=variant)
                        if r.rpc_rc != 0:
                            raise RuntimeError(f"perf rpc_rc={r.rpc_rc}")
                        if i >= args.warmup:
                            t = hr.invoke_us(r.status)
                            if t is not None:
                                times[variant].append(float(t))
                        lo.unlink(missing_ok=True)
                for name, variant in (("A", d1a.VARIANT_A), ("C", d1a.VARIANT_C)):
                    t = times[variant]
                    row[name] = {"n": len(t), "invoke_us_median": statistics.median(t),
                                 "p10": float(np.percentile(t, 10)),
                                 "p90": float(np.percentile(t, 90))}
                row["C_over_A"] = (row["C"]["invoke_us_median"]
                                   / row["A"]["invoke_us_median"])
                row["weight_upload_bytes_warm"] = int(
                    st_c.get("weight_upload_bytes") or 0)
                rep["rows"].append(row)
                print(f"   {shape} M={M:2d}: A {row['A']['invoke_us_median']:8.0f}us "
                      f"C {row['C']['invoke_us_median']:8.0f}us  "
                      f"C/A={row['C_over_A']:.2f}  peak={peak}B "
                      f"granted={cnt_c['vtcm_granted_bytes']}B", flush=True)
                Path(args.out).write_text(json.dumps(rep, indent=2, default=str))

        check("zero 0x8000040D across every call", not faults, str(faults[:4]))

        # ---- the decision table ------------------------------------------
        def weighted(m: int, key: str) -> float:
            return PROJECTIONS_EACH * sum(
                r[key]["invoke_us_median"] for r in rep["rows"] if r["M"] == m)

        a1, c1 = weighted(1, "A"), weighted(1, "C")
        a28, c28 = weighted(28, "A"), weighted(28, "C")
        rep["decision"] = {
            "weights": "GPT-2 has 12 of each of the four projections",
            "M1_48_projection_us": {"A": a1, "C": c1, "C_over_A": c1 / a1},
            "M28_48_projection_us": {"A": a28, "C": c28, "C_over_A": c28 / a28},
            "prefill_plus_15_decodes_us": {
                "A": a28 + DECODE_STEPS * a1, "C": c28 + DECODE_STEPS * c1,
                "C_over_A": (c28 + DECODE_STEPS * c1) / (a28 + DECODE_STEPS * a1)},
            "acquire_release_included": True,
            "lease_cost_subtracted": False,
        }
        print(f"\n   M=1  48-projection: A {a1/1e3:.1f} ms  C {c1/1e3:.1f} ms  "
              f"C/A={c1/a1:.3f}", flush=True)
        print(f"   M=28 48-projection: A {a28/1e3:.1f} ms  C {c28/1e3:.1f} ms  "
              f"C/A={c28/a28:.3f}", flush=True)
        check("M=1 weighted C/A <= 2.0 (production-candidate rule)",
              c1 / a1 <= 2.0, f"C/A={c1 / a1:.3f}")
    finally:
        try:
            rep["close"] = sess.close()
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
