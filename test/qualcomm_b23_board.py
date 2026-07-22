"""Gap-B2.3: the bounded session pool against real FastRPC sessions on v73.

Run:  python test/qualcomm_b23_board.py [--out /tmp/b23_report.json]

B2.2b needed a manual per-artifact session close to stay under the board's ~10
FastRPC-domain ceiling. This proves the pool makes that automatic: >=12 distinct
artifacts (slow / fast_fake / fast over several tail and full shapes) driven
through a capacity-4 pool, with the live runner count on the DEVICE never
exceeding 4, deterministic LRU eviction, build cache surviving eviction, and
every output still meeting its own numerical contract.

The manual close from B2.2b is gone; nothing here reaches into the session map.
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

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from helion import exc as helion_exc
from helion._compiler.qualcomm import device_jit as dj
from helion._compiler.qualcomm import hexagon_jit as hj
from helion._compiler.qualcomm import session_pool as sp
from helion._compiler.qualcomm.c_ast_walker import PATH_FAST
from helion._compiler.qualcomm.c_ast_walker import PATH_FAST_FAKE
from helion._compiler.qualcomm.c_ast_walker import PATH_SLOW

import qualcomm_m44_judge as m44
import test_qualcomm_gap_b1_contract as contract

CAP = 4
RUNNER_NAME = "helion_runner"

# >=12 distinct artifacts. Tails each bake their own numel (distinct source);
# the full-tile size 32 is a distinct artifact PER PATH. Accessed once each in
# this order, every first touch is a miss, so LRU == access order and eviction
# is fully predictable.
ARTIFACTS = [
    (PATH_SLOW, 31), (PATH_SLOW, 33), (PATH_SLOW, 127), (PATH_SLOW, 129),
    (PATH_SLOW, 32),
    (PATH_FAST_FAKE, 31), (PATH_FAST_FAKE, 33), (PATH_FAST_FAKE, 127),
    (PATH_FAST_FAKE, 129), (PATH_FAST_FAKE, 32),
    (PATH_FAST, 32),
    (PATH_FAST_FAKE, 63),
]
ALL_SIZES = sorted({n for _, n in ARTIFACTS})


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


def device_runner_count(cfg) -> int:
    """How many helion_runner processes are alive on the DEVICE right now."""
    out = subprocess.run(
        [cfg.adb, "-s", cfg.device, "shell",
         f"ps -A 2>/dev/null | grep {RUNNER_NAME} | grep -v grep | wc -l"],
        capture_output=True, text=True)
    try:
        return int(out.stdout.strip().split()[-1])
    except (ValueError, IndexError):
        return -1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/b23_report.json")
    args = ap.parse_args()

    rep: dict = {
        "stage": "Gap-B2.3: bounded LRU session pool on Hexagon v73",
        "target": "QCS8550 Hexagon v73 DSP/HVX",
        "capacity": CAP,
        "claim_scope": (
            f"a capacity-{CAP} LRU session pool serves >=12 distinct compiler "
            f"artifacts with <= {CAP} live FastRPC runners on the device at any "
            f"time, deterministic eviction, build cache surviving eviction, no "
            f"manual session close, and every output still meeting its contract."),
        "checks": [], "trace": [], "negative": [], "perf": {},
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
    runner = dj.HelionDeviceJitRunner(session_capacity=CAP)
    cfg = runner.cfg

    def source(path, n):
        x, y = contract.deterministic_inputs(n)
        with hj.path_scope(path):
            return insts[n].generate_source(x, y, torch.empty_like(x))

    def run(path, n):
        x, y = contract.deterministic_inputs(n)
        out, ev = runner.run(source(path, n), x, y, path)
        return x, y, out, ev

    def contract_ok(path, n, x, y, out):
        if path in (PATH_SLOW, PATH_FAST_FAKE):
            return torch.equal(out, x + y)
        r = m44.compare((x + y).numpy().tobytes(), out.numpy().tobytes(), n,
                        "fp32", m44.FP32_V73_QF32, "slow", "fast", "b", "r", 0, 0)
        return r.ok

    try:
        base_runners = device_runner_count(cfg)
        check("baseline: zero helion_runner processes on the device",
              base_runners == 0, f"{base_runners} runners")

        # ============ 1. drive >=12 distinct artifacts, cap 4 ==============
        print(f"== driving {len(ARTIFACTS)} distinct artifacts, cap {CAP} ==",
              flush=True)
        seen_build = {}          # (path,n) -> build_id
        order_ids = []           # build id in access order
        max_live_dev = 0
        all_contracts = True
        for i, (path, n) in enumerate(ARTIFACTS):
            x, y, out, ev = run(path, n)
            dev_live = device_runner_count(cfg)
            max_live_dev = max(max_live_dev, dev_live)
            key = (path, n)
            seen_build[key] = ev["build_id"]
            order_ids.append(ev["build_id"])
            cok = contract_ok(path, n, x, y, out)
            all_contracts &= cok
            rep["trace"].append({
                "step": i, "path": path, "n": n,
                "build_id": ev["build_id"], "session_id": ev["session_id"],
                "session_hit": ev["session_cache_hit"],
                "build_cache_hit": ev["build_cache_hit"],
                "evicted": ev["session_evicted_build_id"],
                "live_sessions": ev["live_sessions"],
                "device_runners": dev_live, "contract_ok": cok,
                "request_id": ev["request_id"]})
            # every first touch is a miss; predicted eviction is 4 steps back
            expect_evict = order_ids[i - CAP] if i >= CAP else None
            check(f"[{i:>2} {path:<9} n={n:<3}] live<= {CAP}, dev<= {CAP}, "
                  f"evict={'-' if expect_evict is None else expect_evict[:8]}, "
                  f"contract ok",
                  ev["live_sessions"] <= CAP and 0 <= dev_live <= CAP
                  and ev["session_cache_hit"] is False
                  and ev["session_evicted_build_id"] == expect_evict and cok,
                  f"live={ev['live_sessions']} dev={dev_live} "
                  f"evicted={ev['session_evicted_build_id']}")
        check("the device never held more than the capacity in live runners",
              0 <= max_live_dev <= CAP, f"peak {max_live_dev}")
        check("no 11th-session EOF: all 12 artifacts ran to completion",
              len(rep["trace"]) == len(ARTIFACTS))
        check("every output met its own numerical contract",
              all_contracts)
        builds_after_drive = runner.stats["builds"]

        # ============ 2. revisit an evicted artifact =======================
        print("== revisit an evicted artifact ==", flush=True)
        # ARTIFACTS[0] (slow,31) was evicted at step 4; its build is still cached
        x, y, out, ev = run(*ARTIFACTS[0])
        check("revisit: build cache HIT (no recompile), session cache MISS",
              ev["build_cache_hit"] is True
              and ev["session_cache_miss"] is True,
              f"bcache={ev['build_cache_hit']} scache_miss="
              f"{ev['session_cache_miss']}")
        check("revisit: a NEW session, request id restarts at 1",
              ev["request_id"] == 1 and ev["build_id"] == order_ids[0],
              f"rid={ev['request_id']}")
        check("revisit did NOT cross-compile (build count unchanged)",
              runner.stats["builds"] == builds_after_drive,
              f"{runner.stats['builds']} vs {builds_after_drive}")
        check("revisit still met the slow contract bit for bit",
              torch.equal(out, x + y))

        # ============ 3. kill one session, others survive ==================
        print("== kill one session ==", flush=True)
        # two builds currently live: pick full-tile fast (32) and a live tail
        live_ids = runner.pool.build_ids()
        rep["live_after_revisit"] = live_ids
        # run fast(32) and fast_fake(63) so both are certainly live & MRU-ish
        _, _, _, ev_fast = run(PATH_FAST, 32)
        _, _, _, ev_keep = run(PATH_FAST_FAKE, 63)
        # kill the fast(32) session's underlying runner behind the pool's back
        killed_bid = ev_fast["build_id"]
        entry = next(e for e in runner.pool._entries.values()
                     if e.build_id == killed_bid)
        entry.session.kill_runner()
        # a DIFFERENT live build still works
        _, _, keep_out, ev_keep2 = run(PATH_FAST_FAKE, 63)
        check("a different session is unaffected by the kill",
              torch.equal(keep_out, contract.deterministic_inputs(63)[0]
                          + contract.deterministic_inputs(63)[1])
              and ev_keep2["session_cache_hit"] is True)
        # the killed build fails loud on next use, no transparent retry
        raised = None
        try:
            run(PATH_FAST, 32)
        except Exception as e:
            raised = type(e).__name__
        check("the killed session fails loud (SessionInvalidatedError)",
              raised == "SessionInvalidatedError", f"raised {raised}")
        check("the dead entry was removed from the pool by the failure",
              all(e.build_id != killed_bid
                  for e in runner.pool._entries.values()))
        # a fresh call rebuilds a session for it, build still cached
        _, _, refast, ev_re = run(PATH_FAST, 32)
        rr = m44.compare(
            (contract.deterministic_inputs(32)[0]
             + contract.deterministic_inputs(32)[1]).numpy().tobytes(),
            refast.numpy().tobytes(), 32, "fp32", m44.FP32_V73_QF32,
            "slow", "fast", "b", "r", 0, 0)
        check("the killed build reopens: build hit, new session, still in "
              "envelope",
              ev_re["build_cache_hit"] is True
              and ev_re["session_cache_miss"] is True
              and ev_re["request_id"] == 1 and rr.ok,
              f"rid={ev_re['request_id']} ulp={rr.max_ulp}")

        # ============ 4. capacity error when all active ====================
        print("== capacity error (host-observable via the pool) ==", flush=True)
        # This is exercised host-side in the unit tests; here we assert the pool
        # the runner built is the bounded kind with the declared capacity.
        check("the runner owns exactly one bounded pool at the declared cap",
              isinstance(runner.pool, sp.SessionPool)
              and runner.pool.capacity == CAP)

        # ============ 5. request-id monotonic within each session ==========
        by_session: dict = {}
        for t in rep["trace"]:
            by_session.setdefault(t["session_id"], []).append(t["request_id"])
        bad = {k: v for k, v in by_session.items()
               if any(a >= b for a, b in zip(v, v[1:]))}
        check("request ids strictly increase within each session",
              not bad, str(bad))

        # ============ 6. close_all -> baseline =============================
        print("== close_all returns to baseline ==", flush=True)
        runner.close()
        time.sleep(0.5)
        after = device_runner_count(cfg)
        check("close_all() drained every device runner back to zero",
              after == 0, f"{after} runners after close")
        live_after = runner.pool.live_sessions()
        check("the pool is empty after close_all", live_after == 0)
        # idempotent
        runner.close()
        check("close_all() is idempotent (second call opens no handle)",
              runner.pool.live_sessions() == 0
              and device_runner_count(cfg) == 0)

        # ============ 7. performance (reported) ============================
        rep["perf"]["pool_stats"] = dict(runner.pool.stats)
        rep["perf"]["runner_stats"] = dict(runner.stats)
        rep["perf"]["note"] = (
            "hit = warm reuse (no open); miss = open (+ maybe an eviction close); "
            "build_cache_hit with session miss = reopen without cross-compile. "
            "No speed gate; the point is bounded live sessions, not latency.")
    finally:
        try:
            runner.close()
        except Exception:
            pass

    rep["all_green"] = bool(ok)
    Path(args.out).write_text(json.dumps(rep, indent=2, default=str))
    print(f"\nreport -> {args.out}   all_green={rep['all_green']}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
