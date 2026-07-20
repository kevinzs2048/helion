"""M5-Ba: memory guardrails for ``Q8_PARTIAL_U8_V1``, verified on the board.

Run:  python test/qualcomm_m5ba_guard.py [--out report.json]

Bit-exact output proves the kernel computed the right numbers. It does not prove
the kernel stayed inside its buffers: a write one element past the output, or a
scribble on an input, corrupts whatever the allocator put next and leaves the
compared bytes perfectly correct. So this checks the things a correctness run
cannot see:

* every rpcmem allocation carries a 64-byte guard suffix with a
  position-dependent pattern (a block copy cannot restore it by luck), and the
  RPC still receives the EXACT logical length -- the guard is beyond it;
* the pointer handed over is the allocation BASE, never an offset sub-range;
* inputs are hashed before and after by the HOST, against bytes pulled back from
  the device, rather than trusting a boolean the runner computed about itself;
* ``in2`` stays logically empty.

Plus the two contract rules a correctness run also cannot reach: a reserved
header word carrying data, and a non-zero alignment gap.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
import tempfile
import uuid
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from helion._compiler.qualcomm import pack_format as pf
from helion._compiler.qualcomm import q8_partial as qp
from helion._compiler.qualcomm.device import hexagon_runner as hr
from helion._compiler.qualcomm.hexagon_device import DeviceConfig

import qualcomm_m5b_board as board
import qualcomm_m5b_judge as judge

CANARY = hr.RUNNER_CANARY_BYTES


def canary_pattern() -> bytes:
    """Must match the runner's ``canary_byte`` exactly."""
    return bytes((0xC5 ^ (i * 31)) & 0xFF for i in range(CANARY))


def split_dump(path: Path, logical: int) -> tuple[bytes, bytes]:
    """A dumped buffer is ``logical || guard``; a zero-length one still has one
    real byte in front of the guard."""
    raw = path.read_bytes()
    off = logical if logical > 0 else 1
    expect = off + CANARY
    if len(raw) != expect:
        raise AssertionError(f"{path.name}: dumped {len(raw)}B, expected {expect}B")
    return raw[:logical], raw[off:]


def insert_gap(blob: bytes, k: int, n: int, gap: int = 128,
               layout: int = pf.LAYOUT_HELION_Q8X4X2_KBLOCK_V1) -> bytearray:
    """Rebuild the blob with a real ``gap``-byte alignment hole after the header.

    Every consistency rule still holds -- offsets stay 128-aligned, sections stay
    disjoint and in range, ``total_bytes`` still equals the end of the last
    section -- so this reaches the gap rule instead of tripping an earlier check.
    """
    geo = pf.blob_geometry(layout, k, n)
    out = bytearray(blob[: pf.HEADER_BYTES])
    out += b"\x00" * gap
    out += blob[geo.packed_off : geo.packed_off + geo.packed_bytes]
    out += blob[geo.scale_off : geo.scale_off + geo.scale_bytes]
    out += blob[geo.sumw_off : geo.sumw_off + geo.sumw_bytes]
    po = pf.HEADER_BYTES + gap
    so = po + geo.packed_bytes
    uo = so + geo.scale_bytes
    for field, value in (
        ("packed_off", po), ("scale_off", so), ("sumw_off", uo),
        ("total_bytes", uo + geo.sumw_bytes),
    ):
        i = pf.FIELD_INDEX[field] * 4
        out[i : i + 4] = int(value).to_bytes(4, "little")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/m5ba_report.json")
    args = ap.parse_args()

    cfg = DeviceConfig.from_env()
    sdk = Path(os.environ["HEXAGON_SDK_ROOT"])
    root = Path(tempfile.mkdtemp(prefix="helion_m5ba_"))
    tmp = root / "io"
    tmp.mkdir()
    report: dict[str, object] = {"device": cfg.device, "canary_bytes": CANARY,
                                 "guards": [], "contract_rules": []}
    ok = True
    pattern = canary_pattern()

    runner = hr.build_runner(root / "runner").path
    built = {v: board.build_variant(v, root, sdk) for v in ("slow", "fast_fake", "hvx")}
    print("== buffer guardrails: 4 shapes x 3 paths ==", flush=True)

    for (m, k, n) in board.SHAPES:
        act, w, blob = board.make_case(m, k, n)
        want = qp.reference_partial(act, w)
        act_b = act.tobytes()
        sent = {"in0": hashlib.sha256(act_b).hexdigest(),
                "in1": hashlib.sha256(blob).hexdigest()}
        ob = qp.partial_bytes(m, k, n)
        for v, (so_path, bid) in built.items():
            rid = "g" + uuid.uuid4().hex[:10]
            dump = tmp / rid
            p_act = board._write(tmp / f"{rid}_act.bin", act_b)
            p_blob = board._write(tmp / f"{rid}_blob.bin", blob)
            local_out = tmp / f"{rid}_out.bin"
            res = hr.run_on_device(
                cfg, so_path, runner, rid, bid,
                [(p_act, len(act_b)), (p_blob, len(blob)), (None, 0)],
                ob, local_out, mode=qp.MODE_Q8_PARTIAL_U8_V1,
                M=m, N=n, K=k, dump_io=dump,
            )
            got = np.frombuffer(local_out.read_bytes(), dtype=np.int32).reshape(
                qp.partial_shape(m, k, n)
            )
            in0_body, in0_can = split_dump(dump / "in0.post", len(act_b))
            in1_body, in1_can = split_dump(dump / "in1.post", len(blob))
            in2_body, in2_can = split_dump(dump / "in2.post", 0)
            out_body, out_can = split_dump(dump / "out0.post", ob)
            e = {
                "shape": [m, k, n], "path": v,
                "rpc_rc": res.rpc_rc,
                "declared_out0_bytes": ob,
                "alloc_bytes": ob + CANARY,
                "in0_sha_unchanged": hashlib.sha256(in0_body).hexdigest() == sent["in0"],
                "in1_sha_unchanged": hashlib.sha256(in1_body).hexdigest() == sent["in1"],
                "in2_logical_len": len(in2_body),
                "in0_canary_intact": in0_can == pattern,
                "in1_canary_intact": in1_can == pattern,
                "in2_canary_intact": in2_can == pattern,
                "out0_canary_intact": out_can == pattern,
                "runner_canary_ok": hr.canary_ok(res.status),
                "out_matches_pulled": out_body == local_out.read_bytes(),
                "partial_bit_exact": judge.first_mismatch(got, want) is None,
            }
            good = (
                e["rpc_rc"] == 0 and e["in0_sha_unchanged"] and e["in1_sha_unchanged"]
                and e["in2_logical_len"] == 0 and e["in0_canary_intact"]
                and e["in1_canary_intact"] and e["in2_canary_intact"]
                and e["out0_canary_intact"] and e["runner_canary_ok"]
                and e["out_matches_pulled"] and e["partial_bit_exact"]
            )
            e["ok"] = bool(good)
            ok &= good
            report["guards"].append(e)
            print(f"   M{m} K{k} N{n} {v:10s} in0={e['in0_sha_unchanged']} "
                  f"in1={e['in1_sha_unchanged']} in2len={e['in2_logical_len']} "
                  f"canaries={e['in0_canary_intact']}/{e['in1_canary_intact']}/"
                  f"{e['in2_canary_intact']}/{e['out0_canary_intact']} "
                  f"partial={e['partial_bit_exact']} -> {'OK' if good else 'FAIL'}",
                  flush=True)

    # --- contract rules a correctness run cannot reach ------------------------
    print("== contract rules ==", flush=True)
    m, k, n = 4, 512, 128
    act, w, blob = board.make_case(m, k, n)
    want = qp.reference_partial(act, w)
    so_path, bid = built["hvx"]

    def check(label: str, blob_bytes: bytes, want_rc: int, expect_partial: bool = False):
        nonlocal ok
        rc, arr = board.run_case(cfg, so_path, runner, bid, act, blob_bytes, m, k, n, tmp)
        good = rc == want_rc
        if expect_partial and rc == 0:
            good &= judge.first_mismatch(arr, want) is None
        report["contract_rules"].append(
            {"case": label, "want_rc": want_rc, "got_rc": rc, "ok": bool(good)}
        )
        print(f"   {label:34s} want={want_rc:4d} got={rc:4d} {'OK' if good else 'FAIL'}",
              flush=True)
        ok &= good

    b = bytearray(blob)
    b[26 * 4 : 26 * 4 + 4] = (1).to_bytes(4, "little")
    check("reserved_header_word_nonzero", bytes(b), pf.HEX_KSTAT_BLOB_RESERVED_NONZERO)

    # This format has NO padding region: section offsets are the canonical ones
    # from the length formula, so a blob that introduces an aligned hole is
    # refused whether or not the hole is zero-filled. That is the "contract
    # requires no padding -> the validator must reject it outright" branch, and
    # it is checked here rather than asserted, because the two validators
    # (host Python, device C) disagreed about exactly this and one of them was
    # accepting a layout the contract does not describe.
    gapped = insert_gap(blob, k, n)
    check("introduced_gap_zero_filled", bytes(gapped), pf.HEX_KSTAT_BLOB_BAD_SECTION)
    gapped[pf.HEADER_BYTES + 7] = 0x01
    check("introduced_gap_nonzero", bytes(gapped), pf.HEX_KSTAT_BLOB_BAD_SECTION)

    report["natural_gap_bytes"] = {
        f"M{mm}_K{kk}_N{nn}": pf.blob_geometry(
            pf.LAYOUT_HELION_Q8X4X2_KBLOCK_V1, kk, nn
        ).scale_off
        - (pf.HEADER_BYTES + pf.blob_geometry(
            pf.LAYOUT_HELION_Q8X4X2_KBLOCK_V1, kk, nn).packed_bytes)
        for (mm, kk, nn) in board.SHAPES
    }
    report["all_green"] = bool(ok)
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(f"\nnatural alignment gaps: {report['natural_gap_bytes']}")
    print(f"report -> {args.out}   all_green={ok}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
