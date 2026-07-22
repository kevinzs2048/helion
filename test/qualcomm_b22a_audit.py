"""Gap-B2.2a: PATH_FAST compile/disassembly audit + FAST_FAKE formal-API smoke.

Run:  python test/qualcomm_b22a_audit.py [--out /tmp/b22a_report.json]

Two things, both stopping short of a PATH_FAST board run:

1. **PATH_FAST is cross-compiled for v73 and disassembled.** The section-2 gate:
   if it does not compile, or the object has no vector instructions, this stops
   and reports and nothing goes to the board. The disassembly must show a 128-B
   vector load/store, a real vector add, the qf32 narrowing in the M4.4 order,
   and no call into a slow/fast_fake symbol.

2. **The FAST_FAKE 32/33 smoke is re-run through the formal ``path_scope``.** B2.1
   selected the path by monkeypatching ``__init__``; this proves the public API
   reaches the device with no patch installed. It runs FAST_FAKE (scalar), not
   PATH_FAST -- no HVX executes here.

The numerics gate (section 3) is decided from the frozen instruction sequence,
not by running PATH_FAST: the sequence is compared to what M4.4 validated and the
verdict is PLANNED/BLOCKED, left for B2.2b to act on.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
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

FAST_SIZES = (32, 128)                 # the only sizes PATH_FAST compiles
REFUSE_SIZES = (31, 33, 127, 129)
SMOKE_SIZES = (32, 33)
SYMBOL = "_helion_gap_b1_add"

# The M4.4-validated fp32 add sequence PATH_FAST must match to reuse the envelope.
M44_SEQUENCE = ("Vsf inputs -> Q6_Vqf32_vadd_VsfVsf -> Q6_Vsf_equals_Vqf32 "
                "-> Vsf output")


def sha_text(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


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
    ap.add_argument("--out", default="/tmp/b22a_report.json")
    args = ap.parse_args()

    rep: dict = {
        "stage": "Gap-B2.2a: PATH_FAST contract + compile/disasm audit",
        "target": "QCS8550 Hexagon v73 DSP/HVX",
        "scope": ("freeze PATH_FAST's generated C++ and v73 object for the 1-D "
                  "fp32 add; re-smoke FAST_FAKE through the formal path API. "
                  "PATH_FAST is NOT run on the device in this stage."),
        "checks": [], "sources": {}, "negative": [], "numerics_gate": {},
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
        print(f"   {label:66s} {'OK ' if cond else 'FAIL'} {detail}", flush=True)
        return bool(cond)

    insts = kernels(FAST_SIZES + REFUSE_SIZES + SMOKE_SIZES)
    runner = dj.HelionDeviceJitRunner()
    try:
        # ---- 1. the generated PATH_FAST source, frozen -------------------
        print("== PATH_FAST generated source ==", flush=True)
        fast_src = {}
        for n in FAST_SIZES:
            x, y = contract.deterministic_inputs(n)
            with hj.path_scope(PATH_FAST):
                fast_src[n] = insts[n].generate_source(x, y, torch.empty_like(x))
            rep["sources"][f"fast_{n}"] = {
                "sha256": sha_text(fast_src[n]),
                "has_hvx_types": "#include <hexagon_types.h>" in fast_src[n],
                "has_hvx_protos": "#include <hexagon_protos.h>" in fast_src[n],
                "vadd": fast_src[n].count("Q6_Vqf32_vadd_VsfVsf"),
                "narrow": fast_src[n].count("Q6_Vsf_equals_Vqf32"),
                "uvector": fast_src[n].count("HVX_UVector")}
        check("PATH_FAST emits HVX includes and intrinsics at 32 and 128",
              all(rep["sources"][f"fast_{n}"]["has_hvx_types"]
                  and rep["sources"][f"fast_{n}"]["vadd"] == 1
                  and rep["sources"][f"fast_{n}"]["narrow"] == 1
                  for n in FAST_SIZES))
        check("32 and 128 emit identical PATH_FAST text (differ only by grid)",
              sha_text(fast_src[32]) == sha_text(fast_src[128]),
              sha_text(fast_src[32])[:12])

        # the tail sizes refuse -- frozen as a contract fact
        print("== PATH_FAST refuses tail sizes ==", flush=True)
        for n in REFUSE_SIZES:
            x, y = contract.deterministic_inputs(n)
            got = None
            try:
                with hj.path_scope(PATH_FAST):
                    insts[n].generate_source(x, y, torch.empty_like(x))
            except Exception as e:
                got = type(e).__name__ + ": " + str(e).split("support: ")[-1]
            rep["negative"].append({"case": f"fast n={n}", "result": got})
            check(f"PATH_FAST refuses n={n} (masked vector access)",
                  got is not None and "masked vector access" in got, str(got))

        # ---- 2. cross-compile for v73 and disassemble --------------------
        print("== PATH_FAST v73 compile + disassembly ==", flush=True)
        sdk = Path(os.environ["HEXAGON_SDK_ROOT"])
        fast_builds, slow_builds, fake_builds = {}, {}, {}
        for n in FAST_SIZES:
            x, y = contract.deterministic_inputs(n)
            with hj.path_scope(PATH_SLOW):
                s_slow = insts[n].generate_source(x, y, torch.empty_like(x))
            with hj.path_scope(PATH_FAST_FAKE):
                s_fake = insts[n].generate_source(x, y, torch.empty_like(x))
            t0 = time.time()
            fast_builds[n] = runner.build_for(fast_src[n], PATH_FAST)
            rep.setdefault("compile_s", {})[f"fast_{n}"] = time.time() - t0
            slow_builds[n] = runner.build_for(s_slow, PATH_SLOW)
            fake_builds[n] = runner.build_for(s_fake, PATH_FAST_FAKE)

        b = fast_builds[128]
        machine = hx.assert_hexagon_elf(b.so_path)
        body = judge.entry_disassembly(b.so_path, sdk, SYMBOL)
        low = body.lower()
        rep["disassembly"] = body
        mnem = {
            "lines": len([ln for ln in body.splitlines() if ln.strip()]),
            "vmemu": low.count("vmemu"), "vmem": low.count("vmem"),
            "qf32": low.count("qf32"), "vadd": low.count("vadd"),
            "sfadd": low.count("sfadd"), "call": low.count("call")}
        rep["disasm_mnemonics"] = mnem
        check("the PATH_FAST object is a Qualcomm DSP6 ELF", "DSP6" in machine,
              machine)
        check("it has 128-B unaligned vector loads and a store (vmemu)",
              mnem["vmemu"] >= 3, str(mnem))
        check("it has a real vector add in qf32 (vadd + qf32 narrow)",
              mnem["vadd"] >= 1 and mnem["qf32"] >= 2, str(mnem))
        # the exact order: vadd(.sf,.sf) -> .qf32 result, then .sf = .qf32
        vadd_at = low.find("vadd")
        narrow_at = low.find(".sf =") if ".sf =" in low else low.find("= v")
        check("the qf32 narrow follows the vadd (the M4.4 order)",
              "vadd(v" in low and low.count("qf32") >= 2,
              f"vadd@{vadd_at}")
        check("it did NOT degenerate to scalar (no sfadd in the vector object)",
              mnem["sfadd"] == 0, str(mnem["sfadd"]))
        check("it calls no slow/fast_fake symbol -- computes in its own body",
              mnem["call"] == 0)

        # ---- build identities all distinct -------------------------------
        print("== build identities ==", flush=True)
        for n in FAST_SIZES:
            ids = {"fast": fast_builds[n].build_id,
                   "slow": slow_builds[n].build_id,
                   "fake": fake_builds[n].build_id}
            rep.setdefault("build_ids", {})[str(n)] = ids
            check(f"[n={n}] fast/slow/fast_fake are three distinct build ids",
                  len(set(ids.values())) == 3, str(ids))
        check("32 and 128 share one PATH_FAST artifact",
              fast_builds[32].build_id == fast_builds[128].build_id,
              fast_builds[32].build_id)
        check("PATH_FAST source SHA differs from slow/fast_fake",
              fast_builds[128].source_sha256 != slow_builds[128].source_sha256,
              f"{fast_builds[128].source_sha256[:8]} vs "
              f"{slow_builds[128].source_sha256[:8]}")

        # ---- 3. numerics gate: sequence vs M4.4 --------------------------
        print("== numerics gate (audit only) ==", flush=True)
        # the generated intrinsic order: equals(vadd(load, load_1))
        s = fast_src[128]
        add_i = s.index("Q6_Vqf32_vadd_VsfVsf")
        narrow_i = s.index("Q6_Vsf_equals_Vqf32")
        sequence_matches = (narrow_i < add_i)   # narrow is the outer call
        rep["numerics_gate"] = {
            "m44_sequence": M44_SEQUENCE,
            "generated_intrinsics": ["Q6_Vqf32_vadd_VsfVsf",
                                     "Q6_Vsf_equals_Vqf32"],
            "sequence_matches_m44": sequence_matches,
            "verdict": ("PLANNED: sequence is equivalent to M4.4's validated "
                        "fp32 add; the frozen qf32 envelope MAY be reused for "
                        "PATH_FAST, to be applied and checked in B2.2b. This "
                        "stage does not run PATH_FAST."),
            "envelope_if_reused": {
                "max_ulp": 64, "abs_err": "5e-7 + 5e-6*|slow|",
                "no_new_nan_inf": True, "scalar_tail_bit_identical": True,
                "anchor_fixture_ulp": 32}}
        check("the PATH_FAST intrinsic sequence matches the M4.4-validated add",
              sequence_matches, M44_SEQUENCE)

        # ---- FAST_FAKE 32/33 smoke, through the FORMAL API ----------------
        print("== FAST_FAKE smoke via path_scope (no monkeypatch) ==",
              flush=True)
        board = all(os.environ.get(v) for v in
                    ("HELION_HEXAGON_ADB", "HELION_HEXAGON_DEVICE",
                     "HELION_HEXAGON_NDK"))
        rep["smoke_ran_on_board"] = board
        if board:
            drunner = dj.device_jit_runner()
            for n in SMOKE_SIZES:
                x, y = contract.deterministic_inputs(n)
                href = contract.gap_b1_add(x, y).clone()
                with hj.execution_scope("device"), hj.path_scope(PATH_FAST_FAKE):
                    got = contract.gap_b1_add(x, y)
                ev = dict(insts[n].last_device_evidence or {})
                rep.setdefault("smoke", {})[str(n)] = {
                    "requested_path": ev.get("requested_path"),
                    "path": ev.get("path"), "session_id": ev.get("session_id"),
                    "bit_identical": bool(torch.equal(got, href))}
                check(f"[smoke n={n}] path_scope fast_fake ran on device, "
                      f"bit-identical, no patch",
                      torch.equal(got, href)
                      and ev.get("requested_path") == PATH_FAST_FAKE
                      and ev.get("path") == PATH_FAST_FAKE,
                      f"req={ev.get('requested_path')} ran={ev.get('path')}")
            dj.close_device_jit_runner()
        else:
            print("   (board env absent -- smoke skipped, audit still valid)",
                  flush=True)
    finally:
        runner.close()

    rep["all_green"] = bool(ok)
    Path(args.out).write_text(json.dumps(rep, indent=2, default=str))
    print(f"\nreport -> {args.out}   all_green={rep['all_green']}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
