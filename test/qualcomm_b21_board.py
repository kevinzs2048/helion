"""Gap-B2.1: the compiler's PATH_FAST_FAKE lowering on Hexagon v73 silicon.

Run:  python test/qualcomm_b21_board.py [--out /tmp/b21_report.json]

FAST_FAKE is the tile/index/tail skeleton of the fast lowering with a scalar
body. Running it on the device BEFORE any HVX instruction exists is what makes a
later PATH_FAST divergence attributable to an instruction rather than to the
harness -- the same ordering M4.4 used for the hand-written kernels, applied now
to the compiler's own output.

Four results per size, all required to be bit-identical:

    1  torch
    2  host PATH_SLOW
    3  device PATH_SLOW
    4  device PATH_FAST_FAKE

Both device columns go through the PUBLIC path: ``gap_b1_add(x, y)`` inside an
``execution_scope("device")``, launcher included. Nothing here calls the runner
behind the compiler's back except the negative controls, which have to.

For this 1-D add the slow and fast_fake emitters produce byte-identical C++
(B2.0 measured it; this driver re-measures it rather than trusting it). That is
by design -- fake IS the slow body routed through the fast selection -- and it is
why the lowering path lives in the build key: two artifacts, two evidences, so a
result can never wear a path it did not run.

PATH_FAST is NOT run. B2.0 compiled and disassembled it; its numerics contract is
the next checkpoint's ruling. No HVX result exists after this driver either.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from helion._compiler.qualcomm import device_jit as dj
from helion._compiler.qualcomm import hexagon_jit as hj
from helion._compiler.qualcomm.c_ast_walker import PATH_FAST
from helion._compiler.qualcomm.c_ast_walker import PATH_FAST_FAKE
from helion._compiler.qualcomm.c_ast_walker import PATH_SLOW
from helion._compiler.qualcomm.device import hexagon_cross as hx

import qualcomm_m5b_judge as judge
import test_qualcomm_gap_b1_contract as contract

SIZES = (31, 32, 33, 127, 128, 129)
ROTATIONS = 17                     # 6 x 17 = 102 calls, >= the required 100
MODE = dj.MODE_HELION_JIT_SINGLE_KERNEL_V1
SYMBOL = "_helion_gap_b1_add"


def tensor_sha(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().numpy().tobytes()).hexdigest()


class PathSelection:
    """Choose the lowering path for every @hexagon_jit kernel in the process.

    Helion specialises per shape, so there is one ``_HexagonKernel`` per size,
    not one per kernel -- setting ``path`` on a single captured instance would
    silently leave the other five sizes on the default. This registers every
    instance (existing and future) and moves them together, so "the run was on
    fast_fake" is a statement about all six sizes rather than one of them.

    It is a TEST-DRIVER affordance, not an API: the production selection of a
    lowering path is not this and is not in scope for B2.
    """

    def __init__(self) -> None:
        self.path = PATH_SLOW
        self._instances: list = []
        original = hj._HexagonKernel.__init__

        def patched(inner, fn):
            original(inner, fn)
            inner.path = self.path
            self._instances.append(inner)

        hj._HexagonKernel.__init__ = patched
        self._restore = original

    def select(self, path: str) -> None:
        self.path = path
        for inst in self._instances:
            inst.path = path

    def close(self) -> None:
        self.select(PATH_SLOW)
        hj._HexagonKernel.__init__ = self._restore


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/b21_report.json")
    args = ap.parse_args()

    rep: dict = {
        "stage": "Gap-B2.1: compiler PATH_FAST_FAKE on Hexagon v73",
        "target": "QCS8550 Hexagon v73 DSP/HVX",
        "claim_scope": (
            "ONE @helion.kernel fp32 elementwise add, lowered at PATH_FAST_FAKE, "
            "six sizes, bit-identical to torch and to PATH_SLOW on the same "
            "silicon. FAST_FAKE has a SCALAR body: NO HVX instruction has been "
            "executed by this or any earlier stage. PATH_FAST was compiled and "
            "disassembled in B2.0 and is deliberately not run here. Reductions, "
            "2D and matmul remain untouched."),
        "mode": MODE,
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
        rep["checks"].append({"case": label, "ok": bool(cond),
                              "detail": str(detail)})
        print(f"   {label:70s} {'OK ' if cond else 'FAIL'} {detail}", flush=True)
        return bool(cond)

    # Installed BEFORE the host pass: that pass is what makes Helion codegen a
    # kernel object per size, and an instance created before the registry
    # exists would stay on the default path unnoticed.
    sel = PathSelection()

    # ---- columns 1 and 2: torch and host PATH_SLOW ------------------------
    print("== columns 1+2: torch and host PATH_SLOW ==", flush=True)
    ref = {}
    for n in SIZES:
        x, y = contract.deterministic_inputs(n)
        ref[n] = (x, y, contract.gap_b1_add(x, y).clone())
    check("host PATH_SLOW == torch at every size",
          all(torch.equal(ref[n][2], ref[n][0] + ref[n][1]) for n in SIZES))
    check("the host pass registered one kernel object per size",
          len(sel._instances) >= len(SIZES), f"{len(sel._instances)} instances")

    runner = dj.device_jit_runner()
    ev_by: dict = {}
    scope = None
    try:
        # ---- columns 3 and 4: the device, through the public API ----------
        for path in (PATH_SLOW, PATH_FAST_FAKE):
            print(f"== device {path} (public API, execution_scope) ==",
                  flush=True)
            sel.select(path)
            for n in SIZES:
                x, y, href = ref[n]
                xs, ys = tensor_sha(x), tensor_sha(y)
                with hj.execution_scope("device"):
                    t0 = time.perf_counter()
                    got = contract.gap_b1_add(x, y)
                    wall = (time.perf_counter() - t0) * 1e6
                ev = dict(runner.last_evidence or {})
                ev_by[(path, n)] = ev
                rep["sizes"].setdefault(str(n), {})[path] = {
                    "evidence": ev, "wall_us": wall,
                    "input_x_sha256": xs, "input_y_sha256": ys}

                check(f"[{path} n={n}] device == torch == host PATH_SLOW, bit "
                      f"for bit",
                      torch.equal(got, x + y) and torch.equal(got, href),
                      f"max|d|={float((got - href).abs().max()):.3e}")
                check(f"[{path} n={n}] compiled path == executed path == {path}",
                      ev.get("path") == path
                      and ev.get("launch_spec", {}).get("lowering_path") == path
                      and ev.get("execution") == "device",
                      f"{ev.get('path')}/"
                      f"{ev.get('launch_spec', {}).get('lowering_path')}/"
                      f"{ev.get('execution')}")
                check(f"[{path} n={n}] one RPC, mode {MODE} compiled and "
                      f"executed, source from Helion codegen",
                      ev.get("rpc_count") == 1 and ev.get("mode") == MODE
                      and ev.get("executed_mode") == MODE
                      and ev.get("source_origin") == "helion_codegen"
                      and ev.get("symbol") == SYMBOL,
                      f"rpc={ev.get('rpc_count')} mode={ev.get('mode')}/"
                      f"{ev.get('executed_mode')}")
                check(f"[{path} n={n}] inputs unchanged, output canary intact",
                      tensor_sha(x) == xs and tensor_sha(y) == ys
                      and ev.get("canary_ok") is not False,
                      f"canary={ev.get('canary_ok')}")
                check(f"[{path} n={n}] grid {ev.get('grid')} and tail policy "
                      f"match the LaunchSpec",
                      ev.get("grid") == (n + 31) // 32
                      and ev.get("host_grid") == (n + 31) // 32
                      and ev["launch_spec"]["shape_policy"] == (
                          "multiple_of_block" if n % 32 == 0
                          else "exact_numel")
                      and ev["launch_spec"]["exact_numel"] == (
                          None if n % 32 == 0 else n),
                      f"grid={ev.get('grid')} "
                      f"policy={ev['launch_spec']['shape_policy']}")

        # ---- the two paths are separate artifacts, not one relabelled -----
        print("== artifacts, cache, and the identical-text finding ==",
              flush=True)
        for n in SIZES:
            s, f = ev_by[(PATH_SLOW, n)], ev_by[(PATH_FAST_FAKE, n)]
            check(f"[n={n}] identical generated text, DIFFERENT build and "
                  f"LaunchSpec",
                  s["generated_source_sha256"] == f["generated_source_sha256"]
                  and s["launch_spec_sha256"] != f["launch_spec_sha256"]
                  and s["build_id"] != f["build_id"]
                  and s["build_cache_id"] != f["build_cache_id"],
                  f"src {s['generated_source_sha256'][:8]} builds "
                  f"{s['build_id'][:8]}/{f['build_id'][:8]}")
        for path in (PATH_SLOW, PATH_FAST_FAKE):
            b32, b128 = ev_by[(path, 32)], ev_by[(path, 128)]
            check(f"[{path}] 32 and 128 still share one artifact, 128 hit the "
                  f"cache",
                  b32["build_id"] == b128["build_id"]
                  and b128["build_cache"] == "hit",
                  f"{b32['build_id']} / {b128.get('build_cache')}")
            tails = {n: ev_by[(path, n)]["build_id"] for n in (31, 33, 127, 129)}
            check(f"[{path}] each tail size produced its own artifact",
                  len(set(tails.values())) == 4, str(tails))
        rep["build_ids"] = {f"{p}_{n}": ev_by[(p, n)]["build_id"]
                            for p in (PATH_SLOW, PATH_FAST_FAKE) for n in SIZES}

        # ---- what the fast_fake object actually contains ------------------
        sdk = Path(os.environ["HEXAGON_SDK_ROOT"])
        ff = runner.build_of(ev_by[(PATH_FAST_FAKE, 128)]["build_cache_id"])
        machine = hx.assert_hexagon_elf(ff.so_path)
        body = judge.entry_disassembly(ff.so_path, sdk, SYMBOL)
        low = body.lower()
        rep["fast_fake_artifact"] = {
            "build_id": ff.build_id, "elf": machine,
            "so_sha256": ff.fingerprint.get("so_sha256"),
            "cpp_compiler": ff.fingerprint.get("cpp_compiler"),
            "link_driver": ff.fingerprint.get("link_driver")}
        rep["fast_fake_disassembly"] = body
        rep["fast_fake_mnemonics"] = {
            "lines": len([ln for ln in body.splitlines() if ln.strip()]),
            "vmem": low.count("vmem"), "qf32": low.count("qf32"),
            "vadd": low.count("vadd"), "sfadd": low.count("sfadd"),
            "call": low.count("call")}
        check("the fast_fake artifact is a Qualcomm DSP6 ELF",
              "DSP6" in machine, machine)
        check("fast_fake's object contains NO HVX vector or qf32 instruction",
              low.count("vmem") == 0 and low.count("qf32") == 0
              and low.count("vadd") == 0,
              str(rep["fast_fake_mnemonics"]))
        check(f"{SYMBOL} carries the computation itself -- it does not call out "
              f"to a slow symbol",
              low.count("call") == 0 and low.count("sfadd") > 0,
              f"call={low.count('call')} sfadd={low.count('sfadd')}")

        # ---- lifecycle -----------------------------------------------------
        print(f"== lifecycle: {len(SIZES)}x{ROTATIONS} fast_fake rotations ==",
              flush=True)
        sel.select(PATH_FAST_FAKE)
        before = dict(runner.stats)
        per_session: dict = {}
        fds = set()
        calls = 0
        scope = hj.execution_scope("device")
        scope.__enter__()
        for _ in range(ROTATIONS):
            for n in SIZES:
                x, y, href = ref[n]
                got = contract.gap_b1_add(x, y)
                ev = dict(runner.last_evidence or {})
                if not torch.equal(got, href):
                    check(f"rotation n={n} stayed bit-identical to host", False)
                if ev.get("path") != PATH_FAST_FAKE:
                    check(f"rotation n={n} stayed on fast_fake", False,
                          str(ev.get("path")))
                per_session.setdefault(ev["session_id"], []).append(
                    ev["request_id"])
                fds.add(ev.get("fd_count"))
                calls += 1
        scope.__exit__(None, None, None)
        scope = None
        rep["lifecycle"] = {
            "calls": calls,
            "sessions": {str(kk): len(v) for kk, v in per_session.items()},
            "fd_counts": sorted(f for f in fds if f is not None),
            "stats_before": before, "stats_after": dict(runner.stats)}
        bad = {kk: v for kk, v in per_session.items()
               if any(a >= b for a, b in zip(v, v[1:]))}
        check(f"{calls} rotations over {len(per_session)} sessions, request ids "
              f"strictly increasing WITHIN each session",
              not bad and calls >= 100, f"{calls} calls, bad={bad}")
        check("fd count did not grow across the rotations",
              len([f for f in fds if f is not None]) <= 1,
              str(sorted(f for f in fds if f is not None)))
        check("the rotations reused builds and sessions, opening neither",
              runner.stats["builds"] == before["builds"]
              and runner.stats["sessions_opened"] == before["sessions_opened"]
              and runner.stats["build_cache_hits"] > before["build_cache_hits"]
              and runner.stats["session_reuses"] > before["session_reuses"],
              str(runner.stats))
        check("rpcmem allocations balance their frees",
              all(ev_by[(p, n)].get("rpcmem_alloc")
                  == ev_by[(p, n)].get("rpcmem_free")
                  for p in (PATH_SLOW, PATH_FAST_FAKE) for n in SIZES),
              str({f"ff_{n}": (ev_by[(PATH_FAST_FAKE, n)].get("rpcmem_alloc"),
                               ev_by[(PATH_FAST_FAKE, n)].get("rpcmem_free"))
                   for n in SIZES}))

        # ---- a killed session fails loud, and does not resurrect ----------
        print("== session death ==", flush=True)
        cid = ev_by[(PATH_FAST_FAKE, 33)]["build_cache_id"]
        dead = runner._sessions[cid]
        dead_id = dead.session_id
        dead.kill_runner()      # mid-life death; the session is NOT told
        killed_raised = None
        try:
            with hj.execution_scope("device"):
                contract.gap_b1_add(*ref[33][:2])
        except Exception as e:
            killed_raised = type(e).__name__
        check("a call into a killed session fails LOUD, with no host result",
              killed_raised is not None, f"raised {killed_raised}")
        check("the dead session is marked INVALIDATED, not quietly reopened "
              "under the same identity",
              runner._sessions[cid].state.value == "invalidated"
              and runner._sessions[cid].session_id == dead_id,
              f"{runner._sessions[cid].state.value}")
        got_after = contract.gap_b1_add(*ref[33][:2])   # host, outside the scope
        check("the host path is unaffected by the dead device session",
              torch.equal(got_after, ref[33][2]))
        with hj.execution_scope("device"):
            got_new = contract.gap_b1_add(*ref[33][:2])
        ev_new = dict(runner.last_evidence or {})
        check("the NEXT independent device call opens a NEW session and is "
              "bit-identical again",
              ev_new["session_id"] != dead_id
              and ev_new["request_id"] == 1
              and ev_new["path"] == PATH_FAST_FAKE
              and torch.equal(got_new, ref[33][2]),
              f"{dead_id} -> {ev_new['session_id']} rid={ev_new['request_id']}")
        rep["session_death"] = {
            "killed_session": dead_id, "raised": killed_raised,
            "new_session": ev_new["session_id"],
            "new_request_id": ev_new["request_id"]}

        # ---- negative controls ---------------------------------------------
        print("== negative controls ==", flush=True)

        def control(label, fn, expect):
            try:
                r = fn()
                got = f"no exception (returned {type(r).__name__})"
            except Exception as e:
                got = type(e).__name__
            rep["negative_controls"].append(
                {"case": label, "expected": expect, "got": got})
            check(f"negative control: {label}", got == expect, f"got {got}")

        ff_src = {n: runner.source_of(
            ev_by[(PATH_FAST_FAKE, n)]["build_cache_id"]) for n in SIZES}

        control("a fast_fake build handed the wrong tail size",
                lambda: runner.run(ff_src[129],
                                   *contract.deterministic_inputs(127),
                                   PATH_FAST_FAKE),
                "DeviceJitError")
        control("a full-tile fast_fake build handed a non-multiple",
                lambda: runner.run(ff_src[128],
                                   *contract.deterministic_inputs(33),
                                   PATH_FAST_FAKE),
                "DeviceJitError")
        control("PATH_FAST is refused on the device in B2",
                lambda: _run_path(sel, PATH_FAST, 32), "BackendUnsupported")
        control("a refused device path does NOT silently return a host result",
                lambda: _run_path(sel, PATH_FAST, 128), "BackendUnsupported")

        # a slow ARTIFACT cannot be relabelled fast_fake: the evidence carries
        # the build's own path, not the caller's wish
        _, ev_slow = runner.run(ff_src[128], *ref[128][:2], PATH_SLOW)
        check("negative control: the same text run as slow reports slow, and "
              "lands on the slow build",
              ev_slow["path"] == PATH_SLOW
              and ev_slow["build_id"] == ev_by[(PATH_SLOW, 128)]["build_id"]
              and ev_slow["build_id"]
              != ev_by[(PATH_FAST_FAKE, 128)]["build_id"],
              f"{ev_slow['path']} {ev_slow['build_id'][:8]}")
        rep["negative_controls"].append(
            {"case": "the same source run as slow reports slow, not fast_fake",
             "expected": "path=slow, the slow build id",
             "got": f"path={ev_slow['path']} build={ev_slow['build_id']}"})

        # the judge itself must be able to fail
        x, y, href = ref[33]
        tampered = href.clone()
        tampered[7] = torch.nextafter(tampered[7], torch.tensor(float("inf")))
        check("negative control: a one-bit tamper of the expected output is "
              "caught",
              not torch.equal(tampered, href), "one ULP is visible")
        x2 = x.clone()
        x2[0] = torch.nextafter(x2[0], torch.tensor(float("inf")))
        got2, _ = runner.run(ff_src[33], x2, y, PATH_FAST_FAKE)
        check("negative control: changing one input bit changes the output",
              not torch.equal(got2, href))

        # concurrent contexts must not cross
        crossed: list = []

        def host_thread():
            for _ in range(500):
                if hj.execution() != "host":
                    crossed.append(hj.execution())

        with hj.execution_scope("device"):
            t = threading.Thread(target=host_thread)
            t.start()
            t.join()
            inner = hj.execution()
        check("negative control: a concurrent host context is not rerouted by "
              "a device scope",
              not crossed and inner == "device" and hj.execution() == "host",
              str(crossed[:3]))

        # ---- performance, reported only -------------------------------------
        rep["perf_us"]["wall_by_path_and_size"] = {
            f"{p}_{n}": rep["sizes"][str(n)][p]["wall_us"]
            for p in (PATH_SLOW, PATH_FAST_FAKE) for n in SIZES}
        rep["perf_us"]["invoke_by_path_and_size"] = {
            f"{p}_{n}": ev_by[(p, n)].get("invoke_us")
            for p in (PATH_SLOW, PATH_FAST_FAKE) for n in SIZES}
        rep["perf_us"]["compile_s"] = {
            f"{p}_{n}": runner.build_of(
                ev_by[(p, n)]["build_cache_id"]).compile_s
            for p in (PATH_SLOW, PATH_FAST_FAKE) for n in SIZES}
        sel.select(PATH_SLOW)
        t0 = time.perf_counter()
        contract.gap_b1_add(*contract.deterministic_inputs(129))
        rep["perf_us"]["host_slow_129"] = (time.perf_counter() - t0) * 1e6
        rep["perf_us"]["note"] = (
            "no speed gate in B2.1. fast_fake has a SCALAR body, so these "
            "numbers say nothing whatever about HVX performance and must not be "
            "quoted as if they did.")
    finally:
        if scope is not None:
            scope.__exit__(None, None, None)
        sel.select(PATH_SLOW)
        dj.close_device_jit_runner()

    rep["all_green"] = bool(ok)
    Path(args.out).write_text(json.dumps(rep, indent=2, default=str))
    print(f"\nreport -> {args.out}   all_green={rep['all_green']}")
    return 0 if ok else 1


def _run_path(sel: PathSelection, path: str, n: int):
    """Run the public kernel on the device with the lowering path forced."""
    saved = sel.path
    sel.select(path)
    try:
        with hj.execution_scope("device"):
            return contract.gap_b1_add(*contract.deterministic_inputs(n))
    finally:
        sel.select(saved)


if __name__ == "__main__":
    sys.exit(main())
