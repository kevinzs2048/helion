"""M5-Ca: the M5-Ba buffer guardrails, applied to ``Q4_PARTIAL_U8_V1``.

Run:  python test/qualcomm_m5ca_guard.py [--out report.json]

M5-Ba proved the Q8 kernel stays inside its buffers. That says nothing about Q4:
it reads a differently-sized packed section (half the bytes) through different
addressing, so "the sibling was clean" is not evidence about this one. Same
checks, same instruments, run against the Q4 mode: input hashes taken by the HOST
from bytes pulled back off the device, and a 64-byte position-dependent guard
after every allocation while the RPC still receives the exact logical length.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import uuid
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from helion._compiler.qualcomm import q4_partial as q4
from helion._compiler.qualcomm.device import hexagon_runner as hr
from helion._compiler.qualcomm.hexagon_device import DeviceConfig

import qualcomm_m5b_board as m5b
import qualcomm_m5ba_guard as ba
import qualcomm_m5c_board as m5c
import qualcomm_m5c_judge as judge


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/m5ca_report.json")
    args = ap.parse_args()

    cfg = DeviceConfig.from_env()
    sdk = Path(os.environ["HEXAGON_SDK_ROOT"])
    root = Path(tempfile.mkdtemp(prefix="helion_m5ca_"))
    tmp = root / "io"
    tmp.mkdir()
    pattern = ba.canary_pattern()
    runner = hr.build_runner(root / "runner").path
    built = {v: m5c.build_variant(v, root, sdk)
             for v in ("slow", "fast_fake", "hvx")}
    report: dict[str, object] = {
        "device": cfg.device, "mode": "Q4_PARTIAL_U8_V1",
        "canary_bytes": ba.CANARY, "guards": [],
    }
    ok = True
    print("== Q4 buffer guardrails: 4 shapes x 3 paths ==", flush=True)
    for (m, k, n) in m5c.SHAPES:
        act, w, blob = m5c.make_case(m, k, n)
        want = q4.reference_partial(act, w)
        act_b = act.tobytes()
        sent = {"in0": hashlib.sha256(act_b).hexdigest(),
                "in1": hashlib.sha256(blob).hexdigest()}
        ob = q4.partial_bytes(m, k, n)
        for v, (so_path, bid) in built.items():
            rid = "g" + uuid.uuid4().hex[:10]
            dump = tmp / rid
            local_out = tmp / f"{rid}_out.bin"
            res = hr.run_on_device(
                cfg, so_path, runner, rid, bid,
                [(m5b._write(tmp / f"{rid}_a.bin", act_b), len(act_b)),
                 (m5b._write(tmp / f"{rid}_b.bin", blob), len(blob)),
                 (None, 0)],
                ob, local_out, mode=q4.MODE_Q4_PARTIAL_U8_V1, M=m, N=n, K=k,
                dump_io=dump,
            )
            got = np.frombuffer(local_out.read_bytes(), dtype=np.int32).reshape(
                q4.partial_shape(m, k, n))
            in0_body, in0_can = ba.split_dump(dump / "in0.post", len(act_b))
            in1_body, in1_can = ba.split_dump(dump / "in1.post", len(blob))
            in2_body, in2_can = ba.split_dump(dump / "in2.post", 0)
            out_body, out_can = ba.split_dump(dump / "out0.post", ob)
            e = {
                "shape": [m, k, n], "path": v, "rpc_rc": res.rpc_rc,
                "declared_out0_bytes": ob, "alloc_bytes": ob + ba.CANARY,
                "blob_bytes": len(blob),
                "in0_sha_unchanged": hashlib.sha256(in0_body).hexdigest() == sent["in0"],
                "in1_sha_unchanged": hashlib.sha256(in1_body).hexdigest() == sent["in1"],
                "in2_logical_len": len(in2_body),
                "in0_canary_intact": in0_can == pattern,
                "in1_canary_intact": in1_can == pattern,
                "in2_canary_intact": in2_can == pattern,
                "out0_canary_intact": out_can == pattern,
                "runner_canary_ok": hr.canary_ok(res.status),
                "partial_bit_exact": judge.first_mismatch(got, want) is None,
            }
            good = (e["rpc_rc"] == 0 and e["in0_sha_unchanged"]
                    and e["in1_sha_unchanged"] and e["in2_logical_len"] == 0
                    and e["in0_canary_intact"] and e["in1_canary_intact"]
                    and e["in2_canary_intact"] and e["out0_canary_intact"]
                    and e["runner_canary_ok"] and e["partial_bit_exact"])
            e["ok"] = bool(good)
            ok &= good
            report["guards"].append(e)
            print(f"   M{m} K{k} N{n} {v:10s} in0={e['in0_sha_unchanged']} "
                  f"in1={e['in1_sha_unchanged']} in2len={e['in2_logical_len']} "
                  f"canaries={e['in0_canary_intact']}/{e['in1_canary_intact']}/"
                  f"{e['in2_canary_intact']}/{e['out0_canary_intact']} "
                  f"partial={e['partial_bit_exact']} -> {'OK' if good else 'FAIL'}",
                  flush=True)

    report["all_green"] = bool(ok)
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(f"\nreport -> {args.out}   all_green={ok}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
