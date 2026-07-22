"""Gap-B2.2b: PATH_FAST (real HVX qf32 add) on Hexagon v73, 32 and 128.

Run:  python test/qualcomm_b22b_board.py [--out /tmp/b22b_report.json]

The first HVX arithmetic this project runs on silicon through the COMPILER. B1.1
was scalar PATH_SLOW; B2.1 was scalar PATH_FAST_FAKE; here the compiler's
PATH_FAST lowers ``x + y`` to ``Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(...))``
and it runs on the DSP.

Scope, per the Tech Lead's ruling (option A): PATH_FAST is exercised only at the
two tail-free sizes 32 and 128 -- the 1-D HVX emitter refuses a masked vector
access, so 31/33/127/129 have no PATH_FAST object and are run as REFUSALS, while
still getting the full slow/fast_fake/torch four-way equality. No tail emitter is
written; no reduction, 2-D or matmul is touched.

Numerics: qf32 has fewer mantissa bits than IEEE fp32, so PATH_FAST is NOT
bit-identical to slow. It is judged against the FIXED ``fp32_v73_qf32`` envelope
that M4.4 declared for exactly this instruction sequence (max 64 ULP, abs
5e-7 + 5e-6*|slow|, no new non-finite), and the permanent 128-element anchor --
the worst qf32 sample ever observed, stored verbatim -- must reproduce its 32 ULP
and stay inside the envelope. The envelope is never widened here.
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

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from helion import exc as helion_exc
from helion._compiler.qualcomm import device_jit as dj
from helion._compiler.qualcomm import hexagon_jit as hj
from helion._compiler.qualcomm.c_ast_walker import PATH_FAST
from helion._compiler.qualcomm.c_ast_walker import PATH_FAST_FAKE
from helion._compiler.qualcomm.c_ast_walker import PATH_SLOW
from helion._compiler.qualcomm.device import hexagon_cross as hx

import qualcomm_m44_judge as m44
import qualcomm_m5b_judge as judge
import test_qualcomm_gap_b1_contract as contract

FAST_SIZES = (32, 128)
TAIL_SIZES = (31, 33, 127, 129)
ALL_SIZES = (31, 32, 33, 127, 128, 129)
ROTATIONS = 51                     # 2 x 51 = 102 fast calls, >= the required 100
MODE = dj.MODE_HELION_JIT_SINGLE_KERNEL_V1
SYMBOL = "_helion_gap_b1_add"


def tensor_sha(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().numpy().tobytes()).hexdigest()


def kernels(sizes):
    insts = {}
    original = hj._HexagonKernel.__call__

    def spy(self, *a):
        insts[a[0].numel()] = self
        return original(self, *a)

    hj._HexagonKernel.__call__ = spy
    try:
        for n in sizes:
            contract.gap_b1_add(*contract.deterministic_inputs(n))
    finally:
        hj._HexagonKernel.__call__ = original
    return insts


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/b22b_report.json")
    args = ap.parse_args()

    rep: dict = {
        "stage": "Gap-B2.2b: PATH_FAST HVX qf32 add on Hexagon v73 (32, 128)",
        "target": "QCS8550 Hexagon v73 DSP/HVX",
        "claim_scope": (
            "the compiler's PATH_FAST fp32 add runs on silicon at 32 and 128, "
            "inside the fixed fp32_v73_qf32 envelope; the permanent 32-ULP anchor "
            "reproduces. Tail sizes 31/33/127/129 REFUSE PATH_FAST at codegen and "
            "run slow/fast_fake/torch only. No tail emitter, reduction, 2D or "
            "matmul is touched."),
        "envelope": {"policy": m44.FP32_V73_QF32, "max_ulp": m44.FP32_MAX_ULP,
                     "abs_term": m44.FP32_ABS_TERM, "rel_term": m44.FP32_REL_TERM,
                     "anchor_numel": m44.ANCHOR_NUMEL,
                     "anchor_max_ulp": m44.ANCHOR_MAX_ULP_OBSERVED},
        "mode": MODE, "checks": [], "sizes": {}, "negative": [], "perf": {},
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
        print(f"   {label:68s} {'OK ' if cond else 'FAIL'} {detail}", flush=True)
        return bool(cond)

    insts = kernels(ALL_SIZES)
    runner = dj.device_jit_runner()

    def device(n, path, x, y):
        """Public-path device run: returns (tensor, evidence)."""
        with hj.execution_scope("device"), hj.path_scope(path):
            got = contract.gap_b1_add(x, y)
        return got, dict(insts[n].last_device_evidence or {})

    def retire(ev):
        """Close a one-shot session so resident sessions do not accumulate.

        The board tops out around ten concurrent FastRPC sessions; the tail
        sizes each get a throwaway slow/fast_fake artifact that is never reused,
        so its session is closed right after use. The runner reopens on the next
        call if one is ever needed again -- the resident-per-artifact contract is
        unchanged, only this driver's peak session count drops."""
        cid = ev.get("build_cache_id")
        s = runner._sessions.pop(cid, None) if cid else None
        if s is not None:
            try:
                s.close()
            except Exception:
                pass

    try:
        # ================= 1. the normal PATH_FAST matrix ==================
        print("== 1. five-way matrix at 32 and 128 ==", flush=True)
        fast_ev = {}
        for n in FAST_SIZES:
            x, y = contract.deterministic_inputs(n)
            href = (x + y).clone()
            xs, ys = tensor_sha(x), tensor_sha(y)
            t_host = time.perf_counter()
            host_slow = contract.gap_b1_add(x, y)
            host_us = (time.perf_counter() - t_host) * 1e6
            dev_slow, ev_slow = device(n, PATH_SLOW, x, y)
            dev_fake, ev_fake = device(n, PATH_FAST_FAKE, x, y)
            t0 = time.perf_counter()
            dev_fast, ev_fast = device(n, PATH_FAST, x, y)
            fast_wall = (time.perf_counter() - t0) * 1e6
            fast_ev[n] = ev_fast

            check(f"[n={n}] torch==host_slow==dev_slow==dev_fast_fake bit for bit",
                  torch.equal(host_slow, href) and torch.equal(dev_slow, href)
                  and torch.equal(dev_fake, href))

            r = m44.compare(dev_slow.numpy().tobytes(),
                            dev_fast.numpy().tobytes(), n, "fp32",
                            m44.FP32_V73_QF32, "slow", "fast",
                            ev_fast["build_id"], "corpus", 0, 0)
            check(f"[n={n}] dev_fast within the fixed fp32_v73_qf32 envelope",
                  r.ok, f"ulp={r.max_ulp} abs={r.max_abs:.2e} rel={r.max_rel:.2e}")
            check(f"[n={n}] dev_fast is NOT bit-identical to slow (it is real "
                  f"HVX qf32, not scalar in disguise)",
                  not torch.equal(dev_fast, dev_slow),
                  f"mismatches={r.mismatches}")

            check(f"[n={n}] requested==compiled==executed==fast",
                  ev_fast.get("requested_path") == PATH_FAST
                  and ev_fast.get("path") == PATH_FAST
                  and ev_fast.get("launch_spec", {}).get("lowering_path")
                  == PATH_FAST and ev_fast.get("execution") == "device",
                  f"{ev_fast.get('requested_path')}/{ev_fast.get('path')}")
            check(f"[n={n}] mode {MODE}, RPC=1, inputs immutable, canary intact",
                  ev_fast.get("mode") == MODE
                  and ev_fast.get("executed_mode") == MODE
                  and ev_fast.get("rpc_count") == 1
                  and tensor_sha(x) == xs and tensor_sha(y) == ys
                  and ev_fast.get("canary_ok") is not False)
            check(f"[n={n}] fast build/source distinct from slow and fast_fake",
                  ev_fast["build_id"] not in
                  (ev_slow["build_id"], ev_fake["build_id"])
                  and ev_fast["generated_source_sha256"]
                  != ev_slow["generated_source_sha256"],
                  f"fast {ev_fast['build_id'][:8]} slow {ev_slow['build_id'][:8]}")

            rep["sizes"][str(n)] = {
                "fast_evidence": ev_fast,
                "envelope": {"max_ulp": r.max_ulp, "max_abs": r.max_abs,
                             "max_rel": r.max_rel, "mismatches": r.mismatches,
                             "ok": r.ok},
                "wall_us": {"host_slow": host_us, "dev_fast": fast_wall}}

        # ---- the permanent anchor -----------------------------------------
        print("== permanent 128-element 32-ULP anchor ==", flush=True)
        ab, bb = m44.fp32_anchor()
        ax = torch.from_numpy(np.frombuffer(ab, dtype=np.float32).copy())
        ay = torch.from_numpy(np.frombuffer(bb, dtype=np.float32).copy())
        a_slow, _ = device(128, PATH_SLOW, ax, ay)
        a_fast, a_ev = device(128, PATH_FAST, ax, ay)
        check("anchor: device slow is bit-identical to torch",
              torch.equal(a_slow, ax + ay))
        ra = m44.compare(a_slow.numpy().tobytes(), a_fast.numpy().tobytes(),
                         m44.ANCHOR_NUMEL, "fp32", m44.FP32_V73_QF32,
                         "slow", "fast", a_ev["build_id"], "anchor", 0, 0)
        check("anchor: reproduces its recorded 32 ULP exactly",
              ra.max_ulp == m44.ANCHOR_MAX_ULP_OBSERVED,
              f"ulp={ra.max_ulp} (recorded {m44.ANCHOR_MAX_ULP_OBSERVED})")
        check("anchor: the worst qf32 sample still passes the envelope",
              ra.ok, f"ulp={ra.max_ulp}<= {m44.FP32_MAX_ULP}, rel={ra.max_rel:.3e}")
        rep["anchor"] = {"max_ulp": ra.max_ulp, "max_abs": ra.max_abs,
                         "max_rel": ra.max_rel, "mismatches": ra.mismatches,
                         "ok": ra.ok}

        # ---- disassembly of the fast object -------------------------------
        print("== fast object disassembly ==", flush=True)
        sdk = Path(os.environ["HEXAGON_SDK_ROOT"])
        fb = runner.build_of(fast_ev[128]["build_cache_id"])
        machine = hx.assert_hexagon_elf(fb.so_path)
        body = judge.entry_disassembly(fb.so_path, sdk, SYMBOL)
        low = body.lower()
        mnem = {"vmemu": low.count("vmemu"), "qf32": low.count("qf32"),
                "vadd": low.count("vadd"), "sfadd": low.count("sfadd"),
                "call": low.count("call"), "fma": low.count("fma"),
                "vmpy": low.count("vmpy"), "mpy": low.count("mpy")}
        rep["fast_disassembly"] = body
        rep["fast_mnemonics"] = mnem
        check("fast object is a Qualcomm DSP6 ELF", "DSP6" in machine, machine)
        check("fast keeps vmemu vector load/store and a qf32 vector add",
              mnem["vmemu"] >= 3 and mnem["vadd"] >= 1 and mnem["qf32"] >= 2,
              str(mnem))
        check("fast has ZERO scalar-tail add (sfadd) and ZERO FMA",
              mnem["sfadd"] == 0 and mnem["fma"] == 0 and mnem["vmpy"] == 0,
              str(mnem))
        check("fast calls no slow/fast_fake symbol -- computes in its own body",
              mnem["call"] == 0)

        # ================= 2. the tail-refusal matrix ======================
        print("== 2. tail refusal (31, 33, 127, 129) ==", flush=True)
        for n in TAIL_SIZES:
            x, y = contract.deterministic_inputs(n)
            href = (x + y).clone()
            ev_before = dict(insts[n].last_device_evidence or {})
            raised = None
            try:
                device(n, PATH_FAST, x, y)
            except Exception as e:
                raised = e
            ev_after = dict(insts[n].last_device_evidence or {})
            check(f"[n={n}] PATH_FAST raises BackendUnsupported",
                  isinstance(raised, helion_exc.BackendUnsupported),
                  type(raised).__name__ if raised else "no exception")
            check(f"[n={n}] the error names the masked-vector-tail limit",
                  raised is not None and "masked vector access" in str(raised),
                  str(raised)[:70] if raised else "")
            check(f"[n={n}] no route evidence claims PATH_FAST executed",
                  ev_after == ev_before
                  and ev_after.get("path") != PATH_FAST,
                  "evidence unchanged by the refusal")
            # the four-way equality still holds at the tail sizes
            dev_slow, ev_ts = device(n, PATH_SLOW, x, y)
            dev_fake, ev_tf = device(n, PATH_FAST_FAKE, x, y)
            check(f"[n={n}] slow/fast_fake/torch still four-way bit-identical",
                  torch.equal(dev_slow, href) and torch.equal(dev_fake, href)
                  and torch.equal(contract.gap_b1_add(x, y), href))
            # these tail artifacts are one-shot -- free their sessions now
            retire(ev_ts)
            retire(ev_tf)

        # n=1 uses B1.0's existing refusal, not a new emitter path
        raised1 = None
        try:
            contract.gap_b1_add(*contract.deterministic_inputs(1))
        except Exception as e:
            raised1 = e
        check("n=1 still refused by the frozen B1.0 contract (one block size)",
              isinstance(raised1, helion_exc.BackendUnsupported)
              and "block size" in str(raised1), str(raised1)[:60])

        # ================= 3. lifecycle & cache ============================
        print(f"== 3. lifecycle: {len(FAST_SIZES)}x{ROTATIONS} fast rotations ==",
              flush=True)
        before = dict(runner.stats)
        per_session: dict = {}
        fds, allocs = set(), set()
        calls = 0
        inputs = {n: contract.deterministic_inputs(n) for n in FAST_SIZES}
        refs = {n: (inputs[n][0] + inputs[n][1]) for n in FAST_SIZES}
        with hj.execution_scope("device"), hj.path_scope(PATH_FAST):
            for _ in range(ROTATIONS):
                for n in FAST_SIZES:
                    x, y = inputs[n]
                    got = contract.gap_b1_add(x, y)
                    ev = dict(insts[n].last_device_evidence or {})
                    r = m44.compare(refs[n].numpy().tobytes(),
                                    got.numpy().tobytes(), n, "fp32",
                                    m44.FP32_V73_QF32, "slow", "fast",
                                    ev["build_id"], "rot", 0, 0)
                    if not r.ok or ev.get("path") != PATH_FAST:
                        check(f"rotation n={n} stayed fast & in-envelope", False,
                              f"ok={r.ok} path={ev.get('path')}")
                    per_session.setdefault(ev["session_id"], []).append(
                        ev["request_id"])
                    fds.add(ev.get("fd_count"))
                    allocs.add((ev.get("rpcmem_alloc"), ev.get("rpcmem_free")))
                    calls += 1
        rep["lifecycle"] = {
            "calls": calls,
            "sessions": {str(k): len(v) for k, v in per_session.items()},
            "fd_counts": sorted(f for f in fds if f is not None),
            "stats_before": before, "stats_after": dict(runner.stats)}
        bad = {k: v for k, v in per_session.items()
               if any(a >= b for a, b in zip(v, v[1:]))}
        check(f"{calls} fast rotations, request ids increasing within session",
              not bad and calls >= 100, f"{calls} calls, bad={bad}")
        fid32 = fast_ev[32]["build_id"]
        fid128 = fast_ev[128]["build_id"]
        check("32 and 128 hit the SAME PATH_FAST build/cache id",
              fid32 == fid128
              and fast_ev[32]["build_cache_id"]
              == fast_ev[128]["build_cache_id"], f"{fid32} / {fid128}")
        check("fd count flat, rpcmem balanced across the rotations",
              len([f for f in fds if f is not None]) <= 1
              and all(a == fr for a, fr in allocs if a is not None),
              f"fds={sorted(f for f in fds if f is not None)}")
        check("rotations reused the fast build/session, opened neither",
              runner.stats["builds"] == before["builds"]
              and runner.stats["sessions_opened"] == before["sessions_opened"]
              and runner.stats["session_reuses"] > before["session_reuses"],
              str(runner.stats))

        # session death
        print("== session death ==", flush=True)
        cid = fast_ev[128]["build_cache_id"]
        dead = runner._sessions[cid]
        dead_id = dead.session_id
        dead.kill_runner()
        raised = None
        try:
            with hj.execution_scope("device"), hj.path_scope(PATH_FAST):
                contract.gap_b1_add(*inputs[128])
        except Exception as e:
            raised = type(e).__name__
        check("a killed fast session fails loud, no transparent restart",
              raised == "SessionInvalidatedError", f"raised {raised}")
        check("the dead session stays INVALIDATED under its own id",
              runner._sessions[cid].state.value == "invalidated"
              and runner._sessions[cid].session_id == dead_id)
        with hj.execution_scope("device"), hj.path_scope(PATH_FAST):
            got_new = contract.gap_b1_add(*inputs[128])
        ev_new = dict(insts[128].last_device_evidence or {})
        rn = m44.compare(refs[128].numpy().tobytes(), got_new.numpy().tobytes(),
                         128, "fp32", m44.FP32_V73_QF32, "slow", "fast",
                         ev_new["build_id"], "revive", 0, 0)
        check("the next independent call opens a NEW session, still in envelope",
              ev_new["session_id"] != dead_id and ev_new["request_id"] == 1
              and rn.ok, f"{dead_id}->{ev_new['session_id']} ulp={rn.max_ulp}")

        # ================= 4. negative controls ============================
        print("== 4. negative controls ==", flush=True)

        def control(label, cond, detail=""):
            rep["negative"].append({"case": label, "ok": bool(cond),
                                    "detail": str(detail)})
            check(f"negative control: {label}", cond, detail)

        x, y = contract.deterministic_inputs(128)
        dev_slow, _ = device(128, PATH_SLOW, x, y)
        dev_fake, _ = device(128, PATH_FAST_FAKE, x, y)
        dev_fast, _ = device(128, PATH_FAST, x, y)
        # fast substituted by slow / fast_fake is detectable: fast diverges
        control("a fast result equal to slow would mean slow ran under a fast "
                "label -- fast provably diverges",
                not torch.equal(dev_fast, dev_slow))
        control("a fast result equal to fast_fake would mean fast_fake ran -- "
                "fast provably diverges from the scalar body",
                not torch.equal(dev_fast, dev_fake))

        # a 'fast'-labelled build made from the SCALAR source: its disassembly
        # has no vector op, so the disasm gate catches the mislabel
        with hj.path_scope(PATH_SLOW):
            scalar_src = insts[128].generate_source(x, y, torch.empty_like(x))
        mislabel = runner.build_for(scalar_src, PATH_FAST)
        mbody = judge.entry_disassembly(mislabel.so_path, sdk, SYMBOL).lower()
        control("a fast build bound to scalar source has NO vmemu -- disasm "
                "gate rejects it",
                mbody.count("vmemu") == 0 and mbody.count("sfadd") >= 1,
                f"vmemu={mbody.count('vmemu')} sfadd={mbody.count('sfadd')}")

        # judge must reject a flipped vector-region output bit
        tampered = dev_fast.clone()
        tampered[10] = torch.nextafter(tampered[10], torch.tensor(float("inf")))
        rt = m44.compare(dev_slow.numpy().tobytes(), tampered.numpy().tobytes(),
                         128, "fp32", m44.FP32_V73_QF32, "slow", "fast",
                         "bid", "tamper", 0, 0)
        # one nextafter is inside the envelope; push it hard instead to prove the
        # judge's teeth: inject B+1 ULP on one lane
        gross = dev_slow.clone().numpy()
        iv = gross.view(np.int32)
        iv[20] += (m44.FP32_MAX_ULP + 1)     # 65 ULP away -> outside envelope
        rg = m44.compare(dev_slow.numpy().tobytes(), gross.tobytes(), 128,
                         "fp32", m44.FP32_V73_QF32, "slow", "fast",
                         "bid", "gross", 0, 0)
        control(f"judge REJECTS a lane pushed to {m44.FP32_MAX_ULP + 1} ULP "
                f"(outside the envelope)",
                not rg.ok, f"ulp={rg.max_ulp}")
        control("judge ACCEPTS a single-ULP wobble (inside the envelope) -- it "
                "is not merely bit-exact in disguise",
                rt.ok, f"ulp={rt.max_ulp}")

        # tail PATH_FAST must not fall back to host
        tail_fell_back = False
        try:
            device(33, PATH_FAST, *contract.deterministic_inputs(33))
            tail_fell_back = True
        except helion_exc.BackendUnsupported:
            pass
        control("a tail PATH_FAST request does not fall back to host",
                not tail_fell_back)

        # concurrent path_scope isolation
        crossed: list = []

        def worker():
            for _ in range(400):
                if hj.path_override() not in (None,):
                    crossed.append(hj.path_override())

        with hj.path_scope(PATH_FAST):
            t = threading.Thread(target=worker)
            t.start()
            t.join()
            inner = hj.path_override()
        control("a concurrent context is not rerouted by a fast path_scope",
                not crossed and inner == PATH_FAST and hj.path_override() is None,
                str(crossed[:3]))

        # ================= 5. performance (reported only) ==================
        print("== 5. performance (reported, no gate) ==", flush=True)
        rep["perf"]["invoke_us"] = {
            f"{p}_{n}": (device(n, p, *contract.deterministic_inputs(n))[1]
                        ).get("invoke_us")
            for p in (PATH_SLOW, PATH_FAST_FAKE, PATH_FAST) for n in FAST_SIZES}
        rep["perf"]["compile_s"] = {
            f"fast_{n}": runner.build_of(
                fast_ev[n]["build_cache_id"]).compile_s for n in FAST_SIZES}
        rep["perf"]["note"] = (
            "no speed gate. fast is a single 32-lane HVX op vs a 32-iteration "
            "scalar loop; at this size the FastRPC and marshalling costs dominate "
            "and the arithmetic is not what is being timed.")
    finally:
        dj.close_device_jit_runner()

    rep["all_green"] = bool(ok)
    Path(args.out).write_text(json.dumps(rep, indent=2, default=str))
    print(f"\nreport -> {args.out}   all_green={rep['all_green']}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
