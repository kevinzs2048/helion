"""Gap-B1.1: the first Helion-generated kernel on Hexagon v73 silicon.

Run:  python test/qualcomm_b11_board.py [--out /tmp/b11_report.json]

Every silicon result this project has produced so far belongs to a hand-written
M5 C kernel invoked through the quantized API. This driver is the first time the
COMPILER's own output crosses to the device: a @helion.kernel fp32 add, lowered
by c_ast_walker at PATH_SLOW, cross-compiled by the Hexagon toolchain, and run
through a resident FastRPC session.

The chain, with nothing skipped and nothing hand-written in the middle:

    @helion.kernel(backend="qualcomm")
      -> Helion codegen -> @hexagon_jit launcher
      -> emit_for_path(PATH_SLOW)            the C++ under test
      -> LaunchSpec read off that C++
      -> generated adapter (marshalling only)
      -> hexagon-clang++ compile, hexagon-clang link
      -> ResidentSession.invoke, ONE RPC for the whole array
      -> torch.float32 out

Scope, stated so the result is not over-read: one kernel, PATH_SLOW, fp32
elementwise add, six sizes. No HVX, no reduction, no 2D, no matmul. Passing this
says the bridge exists, not that the backend is finished.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from helion import exc as helion_exc
from helion._compiler.qualcomm import device_jit as dj
from helion._compiler.qualcomm import hexagon_jit as hj
from helion._compiler.qualcomm.device import hexagon_cross as hx

import test_qualcomm_gap_b1_contract as contract

SIZES = (31, 32, 33, 127, 128, 129)
ROTATIONS = 4                      # 6 sizes x 4 = 24 calls, >= the required 20
MODE = dj.MODE_HELION_JIT_SINGLE_KERNEL_V1


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def tensor_sha(t: torch.Tensor) -> str:
    return sha(t.detach().cpu().numpy().tobytes())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/b11_report.json")
    args = ap.parse_args()

    rep: dict = {
        "stage": "Gap-B1.1: compiler-generated PATH_SLOW add on Hexagon v73",
        "target": "QCS8550 Hexagon v73 DSP/HVX",
        "claim_scope": ("ONE @helion.kernel fp32 elementwise add, PATH_SLOW, "
                        "six sizes. NOT a claim about the Hexagon backend as a "
                        "whole: PATH_FAST, reductions, 2D and matmul are "
                        "untouched and unproven."),
        "mode": MODE,
        "chain": ["@helion.kernel", "helion codegen", "@hexagon_jit",
                  "emit_for_path(PATH_SLOW)", "LaunchSpec", "generated adapter",
                  "hexagon-clang++ compile", "hexagon-clang link",
                  "ResidentSession.invoke (1 RPC)", "torch.float32"],
        "checks": [], "sizes": {}, "negative_controls": [], "perf_us": {},
    }
    try:
        rep["head"] = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True,
            cwd=str(Path(__file__).resolve().parent.parent)).stdout.strip()
    except Exception:                                     # pragma: no cover
        pass

    ok = True

    def check(label, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        rep["checks"].append({"case": label, "ok": bool(cond), "detail": str(detail)})
        print(f"   {label:64s} {'OK ' if cond else 'FAIL'} {detail}", flush=True)
        return bool(cond)

    # ---- host references first, on the untouched default path -------------
    print("== host PATH_SLOW references (default execution) ==", flush=True)
    host_ref = {}
    for n in SIZES:
        x, y = contract.deterministic_inputs(n)
        host_ref[n] = (x, y, contract.gap_b1_add(x, y).clone())
    check("host path still produces torch-identical results",
          all(torch.equal(host_ref[n][2], host_ref[n][0] + host_ref[n][1])
              for n in SIZES))

    device_scope = hj.execution_scope("device")
    device_scope.__enter__()
    runner = dj.device_jit_runner()
    try:
        # ---- the correctness matrix ---------------------------------------
        print("== device PATH_SLOW ==", flush=True)
        specs = {}
        for n in SIZES:
            x, y, href = host_ref[n]
            xs, ys = tensor_sha(x), tensor_sha(y)
            t0 = time.perf_counter()
            got = contract.gap_b1_add(x, y)
            wall = (time.perf_counter() - t0) * 1e6
            ev = dict(runner.last_evidence or {})
            specs[n] = ev
            rep["sizes"][str(n)] = {
                "evidence": ev, "wall_us": wall,
                "input_x_sha256": xs, "input_y_sha256": ys}
            check(f"[n={n}] device == torch, bit for bit",
                  torch.equal(got, x + y),
                  f"max|d|={float((got - (x + y)).abs().max()):.3e}")
            check(f"[n={n}] device == host PATH_SLOW, bit for bit",
                  torch.equal(got, href))
            check(f"[n={n}] one RPC, mode {MODE} compiled and executed",
                  ev.get("rpc_count") == 1 and ev.get("mode") == MODE
                  and ev.get("executed_mode") == MODE,
                  f"rpc={ev.get('rpc_count')} mode={ev.get('mode')}/"
                  f"{ev.get('executed_mode')}")
            check(f"[n={n}] evidence says the source came from Helion codegen",
                  ev.get("source_origin") == "helion_codegen"
                  and ev.get("path") == "slow"
                  and ev.get("symbol") == "_helion_gap_b1_add",
                  f"{ev.get('source_origin')}/{ev.get('path')}")
            check(f"[n={n}] inputs unchanged, output canary intact",
                  tensor_sha(x) == xs and tensor_sha(y) == ys
                  and ev.get("canary_ok") is not False,
                  f"canary={ev.get('canary_ok')}")
            check(f"[n={n}] grid {ev.get('grid')} = ceil({n}/32) run on device",
                  ev.get("grid") == (n + 31) // 32)

        # ---- the generated source hashes match B1.0's audit ---------------
        b10 = {31: "bd2a0dd30c3982a586da2c87b0bc9e7a0cb5965ab76595c31a69d7fc2e864a0b",
               32: "f9ca2cfda44f3d2dcbe5c5c23184392447dd4c403c9ae0cfcbbb74b57d927df3",
               33: "1c1f184d5ac4ca21d1e11a12d585b2d3ddf4a71ca66a0b256ec783a6462072db",
               127: "114ab15e93bca7edb9451c7bca2d1695eebe6107ba19a4fee302edc14944da7e",
               128: "f9ca2cfda44f3d2dcbe5c5c23184392447dd4c403c9ae0cfcbbb74b57d927df3",
               129: "d06e160ab6e3c1a185154b6e8e0c2164486954e2883f5c59aad64345c291865b"}
        check("the generated source hashes are B1.0's, unchanged",
              all(specs[n].get("generated_source_sha256") == b10[n]
                  for n in SIZES),
              str({n: specs[n].get("generated_source_sha256", "")[:8]
                   for n in SIZES}))

        # ---- the cache contract -------------------------------------------
        print("== build cache ==", flush=True)
        b32, b128 = specs[32], specs[128]
        check("32 and 128 share generated source, LaunchSpec and build id",
              b32["generated_source_sha256"] == b128["generated_source_sha256"]
              and b32["launch_spec_sha256"] == b128["launch_spec_sha256"]
              and b32["build_id"] == b128["build_id"],
              f"{b32['build_id']} vs {b128['build_id']}")
        check("128 hit the cache that 32 populated",
              b32.get("build_cache") == "miss"
              and b128.get("build_cache") == "hit",
              f"32={b32.get('build_cache')} 128={b128.get('build_cache')}")
        tails = {n: specs[n]["build_id"] for n in (31, 33, 127, 129)}
        check("each tail size produced its own artifact",
              len(set(tails.values())) == 4, str(tails))
        rep["build_ids"] = {str(n): specs[n]["build_id"] for n in SIZES}

        # ---- ELF and manifest evidence -------------------------------------
        build = runner.build_of(specs[129]["build_cache_id"])
        machine = hx.assert_hexagon_elf(build.so_path)
        fp = build.fingerprint
        rep["artifact"] = {
            "build_id": build.build_id, "elf": machine,
            "cpp_compiler": fp.get("cpp_compiler"),
            "cpp_language": fp.get("cpp_language"),
            "link_driver": fp.get("link_driver"),
            "cpp_sources": fp.get("cpp_sources"),
            "dependencies": fp.get("dependencies"),
            "so_sha256": fp.get("so_sha256"),
        }
        check("the artifact is a Qualcomm DSP6 ELF", "DSP6" in machine, machine)
        check("the manifest records the C++ language, compiler and link driver",
              fp.get("cpp_language") == "c++"
              and "clang++" in str(fp.get("cpp_compiler"))
              and str(fp.get("link_driver")).endswith("hexagon-clang"),
              f"{fp.get('cpp_compiler')} / {fp.get('link_driver')}")
        elf = subprocess.run(["readelf", "-h", str(build.so_path)],
                             capture_output=True, text=True).stdout
        check("ELF32, DYN, no x86 object anywhere in the artifact",
              "ELF32" in elf and "DYN" in elf and "Intel" not in elf)

        # ---- lifecycle -----------------------------------------------------
        print(f"== lifecycle: {len(SIZES)}x{ROTATIONS} rotations ==", flush=True)
        per_session: dict = {}
        calls = 0
        fds = set()
        for _ in range(ROTATIONS):
            for n in SIZES:
                x, y, href = host_ref[n]
                got = contract.gap_b1_add(x, y)
                ev = dict(runner.last_evidence or {})
                if not torch.equal(got, href):
                    check(f"rotation n={n} stayed bit-identical", False)
                per_session.setdefault(ev.get("session_id"), []).append(
                    ev.get("request_id"))
                fds.add(ev.get("fd_count"))
                calls += 1
        rep["lifecycle"] = {
            "calls": calls,
            "sessions": {str(k): v for k, v in per_session.items()},
            "fd_counts": sorted(f for f in fds if f is not None)}
        # One session per ARTIFACT -- five here, because the tails do not share
        # a build. Request ids are a per-session counter, so monotonicity is a
        # per-session property; asserting it globally would be asserting that
        # five independent counters interleave, which is not a contract anyone
        # offered.
        bad_seq = {k: v for k, v in per_session.items()
                   if any(a >= b for a, b in zip(v, v[1:]))}
        check(f"{calls} rotations over {len(per_session)} sessions, request "
              f"ids strictly increasing WITHIN each session",
              not bad_seq, str(bad_seq))
        check("fd count did not grow across the rotations",
              len([f for f in fds if f is not None]) <= 1,
              str(sorted(f for f in fds if f is not None)))
        check("build and session caches were reused, not rebuilt",
              runner.stats["build_cache_hits"] > 0
              and runner.stats["session_reuses"] > 0,
              str(runner.stats))

        # ---- negative controls ---------------------------------------------
        print("== negative controls ==", flush=True)

        def control(label, fn, expect):
            try:
                fn()
                got = "no exception"
            except Exception as e:
                got = type(e).__name__
            rep["negative_controls"].append(
                {"case": label, "expected": expect, "got": got})
            check(f"negative control: {label}", got == expect, f"got {got}")

        src129 = runner.source_of(specs[129]["build_cache_id"])
        src128 = runner.source_of(specs[128]["build_cache_id"])

        control("a tail artifact asked for the wrong M",
                lambda: runner.run(src129, *contract.deterministic_inputs(128)),
                "DeviceJitError")
        control("a full-tile artifact asked for a non-multiple M",
                lambda: runner.run(src128, *contract.deterministic_inputs(33)),
                "DeviceJitError")
        control("a non-contiguous input",
                lambda: runner.run(src128, torch.randn(64)[::2],
                                   torch.randn(32)),
                "DeviceJitError")
        control("a float64 input",
                lambda: runner.run(src128, torch.zeros(32, dtype=torch.float64),
                                   torch.zeros(32)),
                "DeviceJitError")
        control("mismatched input lengths",
                lambda: runner.run(src128, torch.zeros(32), torch.zeros(64)),
                "DeviceJitError")
        control("n=1 is still refused at codegen, not silently reimplemented",
                lambda: contract.gap_b1_add(*contract.deterministic_inputs(1)),
                "BackendUnsupported")

        # the judge itself must be able to fail
        x, y, href = host_ref[33]
        tampered = href.clone()
        tampered[7] = torch.nextafter(tampered[7], torch.tensor(float("inf")))
        check("a one-bit tamper of the expected output is caught",
              not torch.equal(tampered, href),
              "the judge distinguishes a single ULP")
        x2 = x.clone()
        x2[0] = torch.nextafter(x2[0], torch.tensor(float("inf")))
        got2 = contract.gap_b1_add(x2, y)
        check("changing one input bit changes the output",
              not torch.equal(got2, href))

        # ---- performance, reported only -------------------------------------
        rep["perf_us"]["device_wall_by_size"] = {
            str(n): rep["sizes"][str(n)]["wall_us"] for n in SIZES}
        rep["perf_us"]["device_invoke_by_size"] = {
            str(n): specs[n].get("invoke_us") for n in SIZES}
        device_scope.__exit__(None, None, None)
        device_scope = None
        t0 = time.perf_counter()
        contract.gap_b1_add(*contract.deterministic_inputs(129))
        rep["perf_us"]["host_slow_129"] = (time.perf_counter() - t0) * 1e6
        rep["perf_us"]["note"] = ("no speed gate in B1: the point is that the "
                                  "chain is real, not that an add is worth "
                                  "offloading")
    finally:
        if device_scope is not None:
            device_scope.__exit__(None, None, None)
        dj.close_device_jit_runner()

    rep["all_green"] = bool(ok)
    Path(args.out).write_text(json.dumps(rep, indent=2, default=str))
    print(f"\nreport -> {args.out}   all_green={rep['all_green']}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
