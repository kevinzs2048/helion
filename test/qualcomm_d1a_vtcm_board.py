"""D1a-1: the shared per-RPC VTCM helper, on Hexagon v73 silicon.

Run:  python test/qualcomm_d1a_vtcm_board.py [--out /tmp/d1a_vtcm_report.json]

M4.5 proved this lifecycle once, with the sequence written inline in a probe.
D1a moves that sequence into ONE shared device helper (``device/helion_vtcm.c``)
because the D1a C kernel needs the same thing, and two copies drift. Moving code
does not preserve its evidence, so the acceptance is re-run against the helper:

* **100 consecutive calls**, each acquiring and releasing its own lease, each
  writing and verifying a pattern keyed on its own request id. A call that read
  an earlier call's data would fail its own checksum.
* **requested vs granted** are reported separately. VTCM comes at hardware
  granularity (M4.5 saw 262144 B for a 4096 B ask); a host that models the
  checksum from the request is modelling a number it invented.
* **each failure stage lands on its own status**: no acquire (201), data verify
  (202), canary (207), bad request (206). "VTCM failed" is not an answer.
* **after every failure the next call succeeds** -- which is the observable
  consequence of the failure path having released what it held.
* **counters return to baseline**: fd_count, rpcmem alloc/free, domain
  open/close, read from the runner's own replies rather than inferred.
* **zero 0x8000040D** anywhere, and the session is still usable at the end.

On address reuse, stated plainly: the probe reports the VTCM base it was given
each call, and on a single-window device the same address recurring is EXPECTED
and is not evidence of a leak. What rules out a pointer surviving an RPC is that
the helper has no file-scope state to survive in (asserted in
test_qualcomm_vtcm_helper.py), that every call re-acquires, and that every call
verifies its own request id's pattern. The addresses are reported, not gated,
and this note is here so nobody later reads the column as a proof it is not.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import subprocess
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from helion._compiler.qualcomm.device import hexagon_cross as hx
from helion._compiler.qualcomm.device import hexagon_runner as hr
from helion._compiler.qualcomm.hexagon_device import DeviceConfig

import qualcomm_m44_judge as judge

CALLS = 100
FAULT_0x8000040D = 0x8000040D

# (fail_inject, expected status, what it proves)
INJECTIONS = [
    (1, judge.HEX_KSTAT_VTCM_ACQUIRE_FAILED, "no acquire attempted"),
    (2, judge.HEX_KSTAT_VTCM_VERIFY_FAILED, "data verify failed after acquiring"),
    (3, judge.HEX_KSTAT_VTCM_CANARY_FAILED, "canary failed after acquiring"),
    (4, judge.HEX_KSTAT_VTCM_BAD_REQUEST, "helper refused a 0-byte request"),
]


def probe(sess, tmp: Path, request_id: int, fail_inject: int = 0) -> dict:
    """One probe call. Returns the kernel status and the three reported words."""
    rid = "d1a" + uuid.uuid4().hex[:10]
    lo = tmp / f"{rid}.bin"
    r = sess.invoke(rid, [(None, 0), (None, 0), (None, 0)], 16, lo,
                    mode=0, M=request_id, N=fail_inject, K=0)
    raw = lo.read_bytes()
    st, cks, nbytes, addr = struct.unpack("<4I", raw[:16])
    lo.unlink(missing_ok=True)
    return {"rpc_rc": r.rpc_rc, "status": int(st), "checksum": int(cks),
            "granted_bytes": int(nbytes), "base_addr": int(addr),
            "reply": r.status}


def counters(reply: dict) -> dict:
    return {k: reply.get(k) for k in
            ("fd_count", "rpcmem_alloc", "rpcmem_free", "domain_open",
             "domain_close")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/d1a_vtcm_report.json")
    ap.add_argument("--calls", type=int, default=CALLS)
    args = ap.parse_args()

    cfg = DeviceConfig.from_env()
    d = hx.device_dir()
    root = Path("/tmp/d1a_vtcm")
    root.mkdir(parents=True, exist_ok=True)
    tmp = root / "io"
    tmp.mkdir(exist_ok=True)

    rep: dict = {
        "stage": "D1a-1: shared per-RPC VTCM helper on silicon",
        "target": "QCS8550 Hexagon v73 DSP/HVX",
        "requested_bytes": judge.VTCM_PROBE_BYTES,
        "calls": args.calls,
        "gates": {
            "consecutive_calls": args.calls,
            "each_call": "acquire -> get pointer -> acquire_cached -> use -> "
                         "release_cached -> release, inside the one RPC",
            "checksum": "computed from the GRANTED size, keyed on request_id",
            "injections": {str(i): s for i, s, _ in INJECTIONS},
            "counters": "fd_count / rpcmem alloc-free / domain open-close back "
                        "to baseline",
            "faults": f"zero 0x{FAULT_0x8000040D:08X}",
        },
        "checks": [], "calls_log": [], "injection_log": [],
        "address_reuse_reported_not_gated": {},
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
        print(f"   {label:58s} {'OK ' if cond else 'FAIL'} {detail}", flush=True)
        return bool(cond)

    print("== D1a-1: build the probe against the SHARED helper ==", flush=True)
    res = hx.cross_compile_skel(
        judge.VTCM_KERNEL, judge.VTCM_ADAPTER, root / "build",
        dependencies=[d / "helion_vtcm.h"],
        support_sources=[d / "helion_vtcm.c"])
    rep["build"] = {
        "build_id": res.build_id,
        "elf": hx.assert_hexagon_elf(res.so_path),
        "dependencies": res.fingerprint.get("dependencies"),
        "support_sources": res.fingerprint.get("support_sources"),
    }
    check("helper .c and .h are both in the build manifest",
          [x["name"] for x in res.fingerprint.get("support_sources", [])]
          == ["helion_vtcm.c"]
          and [x["name"] for x in res.fingerprint.get("dependencies", [])]
          == ["helion_vtcm.h"], rep["build"]["build_id"])
    check("the probe compiled to a Hexagon DSP6 object", "DSP6" in rep["build"]["elf"],
          rep["build"]["elf"])

    runner = hr.build_runner(root / "runner").path
    sess = hr.ResidentSession(cfg, res.so_path, runner, f"d1a_{res.build_id[:8]}")
    ready = sess.open()
    rep["ready"] = ready
    rep["ready_counters_before_any_call"] = counters(ready)

    try:
        # The baseline is the STEADY STATE after one call, not the READY line.
        # Opening the FastRPC domain and allocating the first buffers moves
        # fd_count once, by construction; the question that matters is whether
        # anything drifts PER CALL after that, and comparing against READY would
        # charge every run for a cost it pays once and call it a leak.
        warm = probe(sess, tmp, request_id=0)
        base_counters = counters(warm["reply"])
        rep["baseline_counters"] = base_counters
        # rpcmem_alloc/free are CUMULATIVE totals, not gauges: they climb by a
        # fixed number of buffers on every invoke. The rate is measured from one
        # extra call rather than assumed, and the exit check then demands the
        # exact arithmetic -- "it grew" is not a leak, "it grew faster than one
        # call's worth per call" is.
        rate_probe = probe(sess, tmp, request_id=0)
        alloc_rate = (counters(rate_probe["reply"])["rpcmem_alloc"]
                      - base_counters["rpcmem_alloc"])
        calls_since_baseline = 1                          # the rate probe itself
        rep["rpcmem_alloc_per_call"] = alloc_rate
        rep["baseline_note"] = ("taken after one warm call: the domain open and "
                                "the first rpcmem allocation are one-time, and "
                                "the invariant under test is per-call conservation")
        print(f"   session {sess.session_id} baseline {base_counters} "
              f"(READY was {rep['ready_counters_before_any_call']})", flush=True)
        # ---- 1. the 100 consecutive calls --------------------------------
        print(f"== {args.calls} consecutive calls ==", flush=True)
        bad_status, bad_checksum, addrs, grants, faults = [], [], [], set(), []
        for i in range(args.calls):
            r = probe(sess, tmp, request_id=i + 1)
            want = judge.vtcm_expected_checksum(i + 1, r["granted_bytes"])
            if r["status"] != 0 or r["rpc_rc"] != 0:
                bad_status.append((i + 1, r["status"], r["rpc_rc"]))
            if r["checksum"] != want:
                bad_checksum.append((i + 1, r["checksum"], want))
            if r["rpc_rc"] == FAULT_0x8000040D:
                faults.append(i + 1)
            addrs.append(r["base_addr"])
            grants.add(r["granted_bytes"])
            rep["calls_log"].append({k: r[k] for k in
                                     ("status", "rpc_rc", "checksum",
                                      "granted_bytes", "base_addr")})
            calls_since_baseline += 1
        check(f"{args.calls} consecutive calls all returned HEX_OK",
              not bad_status, str(bad_status[:3]))
        check(f"{args.calls} checksums match the host model of THIS call's id",
              not bad_checksum, str(bad_checksum[:3]))
        check("granted size is consistent and reported separately from the "
              "request", len(grants) == 1,
              f"requested={judge.VTCM_PROBE_BYTES} granted={sorted(grants)}")
        rep["granted_bytes"] = sorted(grants)
        rep["address_reuse_reported_not_gated"] = {
            "distinct_addresses": len(set(addrs)),
            "first": addrs[0] if addrs else None,
            "note": ("a single VTCM window returns the same base every call; "
                     "that is expected and is NOT a leak. No pointer survives a "
                     "call because the helper has no file-scope state and every "
                     "call re-acquires and re-verifies its own pattern."),
        }

        # ---- 2. each failure stage, and recovery after it -----------------
        print("== failure injection, and the call after it ==", flush=True)
        for inject, want, what in INJECTIONS:
            r = probe(sess, tmp, request_id=900 + inject, fail_inject=inject)
            nxt = probe(sess, tmp, request_id=1000 + inject)
            calls_since_baseline += 2
            nxt_want = judge.vtcm_expected_checksum(1000 + inject,
                                                    nxt["granted_bytes"])
            rec = {"fail_inject": inject, "expected_status": want,
                   "got_status": r["status"], "rpc_rc": r["rpc_rc"],
                   "proves": what,
                   "next_call_status": nxt["status"],
                   "next_call_checksum_ok": nxt["checksum"] == nxt_want}
            rep["injection_log"].append(rec)
            if r["rpc_rc"] == FAULT_0x8000040D:
                faults.append(f"inject{inject}")
            check(f"fail_inject={inject} lands on status {want} ({what})",
                  r["status"] == want, f"got {r['status']}")
            check(f"the call after fail_inject={inject} succeeds (release "
                  f"completed)",
                  nxt["status"] == 0 and rec["next_call_checksum_ok"],
                  f"status={nxt['status']} checksum_ok={rec['next_call_checksum_ok']}")

        # ---- 3. faults, counters, session ---------------------------------
        check(f"zero 0x{FAULT_0x8000040D:08X} across every call",
              not faults, str(faults[:5]))
        last = probe(sess, tmp, request_id=12345)
        calls_since_baseline += 1
        rep["final_counters"] = counters(last["reply"])
        rep["calls_since_baseline"] = calls_since_baseline
        # gauges must be unchanged; a leaked fd or an extra domain shows here
        gauges = ("fd_count", "domain_open", "domain_close")
        drift = {k: (base_counters.get(k), rep["final_counters"].get(k))
                 for k in gauges
                 if base_counters.get(k) != rep["final_counters"].get(k)}
        check("fd and domain counters unchanged across every call",
              not drift, str(drift))
        alloc = rep["final_counters"].get("rpcmem_alloc")
        free = rep["final_counters"].get("rpcmem_free")
        check("every rpcmem allocation was freed", alloc == free,
              f"alloc={alloc} free={free}")
        want_alloc = base_counters["rpcmem_alloc"] + alloc_rate * calls_since_baseline
        check("rpcmem grew by exactly one call's worth per call",
              alloc == want_alloc,
              f"alloc={alloc} want={want_alloc} "
              f"({alloc_rate}/call x {calls_since_baseline} calls)")
        check("the session is still usable after all of it",
              last["status"] == 0 and sess.state is hr.SessionState.OPEN,
              f"status={last['status']} state={sess.state.value}")
    finally:
        try:
            rep["close"] = sess.close()
        except Exception as e:                           # pragma: no cover
            rep["close_error"] = f"{type(e).__name__}: {e}"

    # The domain counters are only reported when the session closes, so they are
    # checked here rather than mid-run: one open, one close, for the whole life
    # of a session that served 100+ VTCM leases.
    closed = rep.get("close") or {}
    check("exactly one FastRPC domain opened and closed for the session",
          closed.get("domain_open") == 1 and closed.get("domain_close") == 1,
          f"open={closed.get('domain_open')} close={closed.get('domain_close')}")
    check("rpcmem alloc == free at close",
          closed.get("rpcmem_alloc") == closed.get("rpcmem_free"),
          f"alloc={closed.get('rpcmem_alloc')} free={closed.get('rpcmem_free')}")
    # The runner counts a non-OK kernel return as an invoke failure, so the
    # count must be EXACTLY the injected ones -- zero would mean the injections
    # never reached the kernel, and more would mean something else broke.
    check("the runner's failure count is exactly the injected failures",
          (closed.get("invoke_fail") or 0) == len(INJECTIONS),
          f"ok={closed.get('invoke_ok')} fail={closed.get('invoke_fail')} "
          f"injected={len(INJECTIONS)}")

    rep["all_green"] = bool(ok)
    Path(args.out).write_text(json.dumps(rep, indent=2, default=str))
    print(f"\nreport -> {args.out}   all_green={rep['all_green']}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
