"""M5-D2.0: convict the v73 qf32 primitives, one operation at a time.

Run:  python test/qualcomm_m5d2_probe.py [--out report.json]

Before any envelope can be written down, the primitives it is built from have to
be measured -- separately, on the board, against scalar IEEE. A whole-epilogue
number cannot tell a lossy multiply from a lossy add, and an envelope fitted to
the composite would be a curve fit rather than a model.

Three primitives, each its own skel so the disassembly is unambiguous:

    int32 -> fp32   Q6_Vsf_equals_Vw
    qf32 multiply   Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(a, b))
    qf32 add        Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(a, b))

Subnormals and NaN/Inf are measured as SEPARATE groups and are never folded into
the headline numbers. If qf32 mishandles them, the answer is to declare that
domain unsupported and route it to the scalar path -- not to widen the envelope
until the misbehaviour fits inside it.

These probes are INSTRUMENTS and live only in this fixture.
"""

from __future__ import annotations

import argparse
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

from helion._compiler.qualcomm import f32_epilogue as ep
from helion._compiler.qualcomm.device import hexagon_cross as hx
from helion._compiler.qualcomm.device import hexagon_runner as hr
from helion._compiler.qualcomm.hexagon_device import DeviceConfig

import qualcomm_m5b_board as m5b
import qualcomm_m5b_judge as j8

MODE_CONV = 20
MODE_QMUL = 21
MODE_QADD = 22

PROBE_KERNEL_C = """
#include <hexagon_types.h>
#include <hexagon_protos.h>
#include "helion_hexagon_abi.h"

/* INSTRUMENT (fixture only). One primitive per function, 32 fp32 lanes per
 * vector, scalar tail -- so a difference is attributable to the instruction and
 * not to the loop. */
int probe_conv(const int* a, const float* b, float* out, int n) {
    (void)b;
    int nv = n / 32, i;
    for (i = 0; i < nv; ++i) {
        HVX_Vector va = *(const HVX_UVector*)(a + i * 32);
        *(HVX_UVector*)(out + i * 32) = Q6_Vsf_equals_Vw(va);
    }
    for (i = nv * 32; i < n; ++i) out[i] = (float)a[i];
    return HEX_OK;
}

int probe_qmul(const int* ai, const float* b, float* out, int n) {
    const float* a = (const float*)(const void*)ai;
    int nv = n / 32, i;
    for (i = 0; i < nv; ++i) {
        HVX_Vector va = *(const HVX_UVector*)(a + i * 32);
        HVX_Vector vb = *(const HVX_UVector*)(b + i * 32);
        *(HVX_UVector*)(out + i * 32) =
            Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(va, vb));
    }
    for (i = nv * 32; i < n; ++i) out[i] = a[i] * b[i];
    return HEX_OK;
}

int probe_qadd(const int* ai, const float* b, float* out, int n) {
    const float* a = (const float*)(const void*)ai;
    int nv = n / 32, i;
    for (i = 0; i < nv; ++i) {
        HVX_Vector va = *(const HVX_UVector*)(a + i * 32);
        HVX_Vector vb = *(const HVX_UVector*)(b + i * 32);
        *(HVX_UVector*)(out + i * 32) =
            Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(va, vb));
    }
    for (i = nv * 32; i < n; ++i) out[i] = a[i] + b[i];
    return HEX_OK;
}
"""


def probe_adapter(fn: str, mode: int) -> str:
    return f"""#include "helion_hexagon_abi.h"
int {fn}(const int*, const float*, float*, int);
int helion_kernel_entry(int mode, int M, int N, int K, float eps,
    const unsigned char* in0, int in0Len, const unsigned char* in1, int in1Len,
    const unsigned char* in2, int in2Len, unsigned char* out0, int out0Len) {{
    (void)eps; (void)N; (void)K; (void)in1; (void)in1Len;
    if (mode != {mode}) return HEX_ERR_BAD_MODE;
    if (in0Len != M * 4 || out0Len != M * 4) return HEX_ERR_IN_TOO_SHORT;
    if (in2Len != 0 && in2Len != M * 4) return HEX_ERR_IN_TOO_SHORT;
    return {fn}((const int*)(const void*)in0,
                (const float*)(const void*)in2,
                (float*)(void*)out0, M);
}}
"""


PROBES = {
    "conv_i32_to_f32": ("probe_conv", MODE_CONV),
    "qf32_multiply": ("probe_qmul", MODE_QMUL),
    "qf32_add": ("probe_qadd", MODE_QADD),
}


def f32(x) -> np.ndarray:
    return np.asarray(x, dtype=np.float32)


def input_groups() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """(a, b) pairs per named group. Kept separate so nothing gets averaged."""
    rng = np.random.default_rng(31)
    g: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    # broad exponent sweep, both signs
    e = rng.integers(-30, 30, 4096)
    a = (rng.standard_normal(4096) * (2.0 ** e)).astype(np.float32)
    e2 = rng.integers(-30, 30, 4096)
    b = (rng.standard_normal(4096) * (2.0 ** e2)).astype(np.float32)
    g["normal_wide_exponent"] = (a, b)

    # big + small: the classic absorbing add
    big = f32(rng.standard_normal(2048) * 1e6)
    small = f32(rng.standard_normal(2048) * 1e-6)
    g["big_plus_small"] = (big, small)

    # near-cancellation
    x = f32(rng.standard_normal(2048) * 1e3)
    g["cancellation"] = (x, (-x + f32(rng.standard_normal(2048) * 1e-3)).astype(np.float32))

    # +0 and signed zeros
    z = np.zeros(512, np.float32)
    g["plus_zero"] = (z.copy(), f32(rng.standard_normal(512)))

    # normal range boundaries
    edge = np.array([np.finfo(np.float32).tiny, np.finfo(np.float32).max,
                     np.float32(1.0), np.float32(2.0) ** -126,
                     np.float32(2.0) ** 127, np.float32(1.5)] * 100, np.float32)[:512]
    g["normal_boundary"] = (edge, f32(np.full(512, 1.0000001)))

    # SUBNORMALS -- their own group, never folded into the headline
    # raw bit patterns 1..512 ARE subnormals: exponent field zero, mantissa set
    sub = np.frombuffer(np.arange(1, 513, dtype=np.uint32).tobytes(),
                        np.float32).copy()
    g["subnormal"] = (sub, f32(np.full(512, 1.0)))
    g["subnormal_times_two"] = (sub, f32(np.full(512, 2.0)))

    # NaN / Inf -- their own group
    spec = np.array([np.nan, np.inf, -np.inf, 1.0] * 128, np.float32)
    g["nan_inf"] = (spec, f32(np.full(512, 1.0)))
    return g


def int_groups() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(17)
    return {
        "small": rng.integers(-1000, 1000, 4096).astype(np.int32),
        "wide": rng.integers(-2_000_000_000, 2_000_000_000, 4096).astype(np.int32),
        "exact24": rng.integers(-(1 << 23), 1 << 23, 4096).astype(np.int32),
        "beyond24": (rng.integers(1 << 24, 1 << 30, 4096) *
                     rng.choice([-1, 1], 4096)).astype(np.int32),
        "zero_and_edges": np.array([0, 1, -1, 1 << 23, -(1 << 23),
                                    2147483647, -2147483648] * 600, np.int32)[:4096],
    }


def compare(board: np.ndarray, ref: np.ndarray) -> dict[str, object]:
    bn, rn = np.isnan(board), np.isnan(ref)
    bi, ri = np.isinf(board), np.isinf(ref)
    finite = ~(bn | rn | bi | ri)
    out: dict[str, object] = {
        "n": int(board.size),
        "nan_board": int(bn.sum()), "nan_ref": int(rn.sum()),
        "inf_board": int(bi.sum()), "inf_ref": int(ri.sum()),
        "nan_agrees": bool(np.array_equal(bn, rn)),
        "inf_agrees": bool(np.array_equal(bi, ri)),
    }
    if finite.any():
        b, r = board[finite], ref[finite]
        err = np.abs(b.astype(np.float64) - r.astype(np.float64))
        den = np.maximum(np.abs(r.astype(np.float64)), np.finfo(np.float64).tiny)
        out.update({
            "max_ulp": int(ep.ulp_diff(b, r).max()),
            "max_abs": float(err.max()),
            "max_rel": float((err / den).max()),
            "bit_exact": bool(np.array_equal(b.view(np.uint32), r.view(np.uint32))),
        })
    # subnormal behaviour: did a subnormal input/result survive?
    sub_ref = (np.abs(ref) > 0) & (np.abs(ref) < np.finfo(np.float32).tiny)
    if sub_ref.any():
        out["subnormal_ref_count"] = int(sub_ref.sum())
        out["subnormal_flushed_to_zero"] = int((board[sub_ref] == 0).sum())
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/m5d2_probe.json")
    args = ap.parse_args()
    cfg = DeviceConfig.from_env()
    sdk = Path(os.environ["HEXAGON_SDK_ROOT"])
    root = Path(tempfile.mkdtemp(prefix="helion_m5d2p_"))
    tmp = root / "io"
    tmp.mkdir()
    runner = hr.build_runner(root / "runner").path
    report: dict[str, object] = {"device": cfg.device, "primitives": {}}

    built = {}
    for name, (fn, mode) in PROBES.items():
        res = hx.cross_compile_skel(PROBE_KERNEL_C, probe_adapter(fn, mode),
                                    root / f"skel_{name}")
        j8.entry_disassembly(res.so_path, sdk, fn)
        built[name] = (res.so_path, f"m5d2p_{name}_{res.build_id[:8]}", mode)
        body = j8.entry_disassembly(res.so_path, sdk, fn).lower()
        report["primitives"][name] = {
            "disasm": {"qf32": body.count("qf32"), "sf": body.count(".sf"),
                       "vmemu": body.count("vmemu")},
            "groups": {},
        }
        print(f"   built {name:18s} qf32={body.count('qf32')}", flush=True)

    def run(name, a_bytes, b_bytes, n):
        so, bid, mode = built[name]
        rid = "p" + uuid.uuid4().hex[:10]
        inputs = [(m5b._write(tmp / f"{rid}_a.bin", a_bytes), len(a_bytes)),
                  (None, 0),
                  (m5b._write(tmp / f"{rid}_b.bin", b_bytes), len(b_bytes))
                  if b_bytes else (None, 0)]
        local = tmp / f"{rid}_o.bin"
        r = hr.run_on_device(cfg, so, runner, rid, bid, inputs, n * 4, local,
                             mode=mode, M=n, N=0, K=0)
        if r.rpc_rc != 0:
            return None
        return np.frombuffer(local.read_bytes(), np.float32).copy()

    print("== int32 -> fp32 ==", flush=True)
    for gname, ints in int_groups().items():
        board = run("conv_i32_to_f32", ints.tobytes(), b"", ints.size)
        ref = ints.astype(np.float32)
        c = compare(board, ref)
        report["primitives"]["conv_i32_to_f32"]["groups"][gname] = c
        print(f"   {gname:18s} bit_exact={c.get('bit_exact')} "
              f"max_ulp={c.get('max_ulp')} max_rel={c.get('max_rel'):.3e}", flush=True)

    groups = input_groups()
    for pname, op in (("qf32_multiply", np.multiply), ("qf32_add", np.add)):
        print(f"== {pname} ==", flush=True)
        for gname, (a, b) in groups.items():
            n = min(a.size, b.size)
            a, b = a[:n].astype(np.float32), b[:n].astype(np.float32)
            board = run(pname, a.tobytes(), b.tobytes(), n)
            ref = op(a, b, dtype=np.float32)
            c = compare(board, ref)
            report["primitives"][pname]["groups"][gname] = c
            print(f"   {gname:20s} bit_exact={c.get('bit_exact')} "
                  f"max_ulp={c.get('max_ulp')} max_rel={c.get('max_rel')} "
                  f"nan_ok={c['nan_agrees']} inf_ok={c['inf_agrees']}"
                  + (f" subnormal_flushed={c.get('subnormal_flushed_to_zero')}"
                     f"/{c.get('subnormal_ref_count')}"
                     if "subnormal_ref_count" in c else ""), flush=True)

    Path(args.out).write_text(json.dumps(report, indent=2))
    print(f"\nreport -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
