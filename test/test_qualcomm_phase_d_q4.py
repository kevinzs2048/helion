"""D-A2: Q4 double-corrected compiler partial, validated vs Worker-B's canonical.

Board-free. The Q4 double correction (weight midpoint -8*sum_act + activation
zero-point -zp_u8*logical_sumw) is folded into the compiler partial kernel and
verified FULL-ELEMENT bit-exact against Worker-B's frozen Q4_M1/Q4_M28 canonical
(cfc_golden, 3b6603b6): corrected int32 partial, pre-bias and post-bias fp32.
Degenerates to the Gap B corrected-logical Q4 partial at zp=0; stored-nibble-sumw
and dropped/flipped corrections are falsified. Worker-B owns the QCS8550 verdict.
"""

from __future__ import annotations

import ctypes
import io
import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from helion._compiler.qualcomm import phase_d_projection as pd
from helion._compiler.qualcomm import q4_corrected_partial_emit as q4ce
from helion._compiler.qualcomm import q4_partial as q4

_SDK = os.environ.get("HEXAGON_SDK_ROOT")
_HAS_GXX = subprocess.run(["which", "g++"], capture_output=True).returncode == 0
B_CANON = "3b6603b6"
CASES = ["Q4_M1", "Q4_M28"]


def _b_present():
    return subprocess.run(["git", "cat-file", "-e", f"{B_CANON}^{{commit}}"],
                          capture_output=True).returncode == 0


def _load_golden(case):
    raw = subprocess.run(
        ["git", "show", f"{B_CANON}:test/qualcomm_phase_d/cfc_golden/{case}.npz"],
        capture_output=True, check=True).stdout
    return np.load(io.BytesIO(raw))


@unittest.skipUnless(_HAS_GXX and _b_present(), "need g++ and B canonical")
class TestQ4CorrectedVsWorkerBCanonical(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        c = q4ce.emit_q4_corrected_partial_slow_c("_hexkl_q4_corrected_partial_slow")
        tmp = Path(tempfile.mkdtemp())
        (tmp / "k.cpp").write_text(
            "#define HEX_OK 0\n#define HEX_KSTAT_PARTIAL_RANGE 245\n" + c)
        subprocess.run(["g++", "-O2", "-std=c++17", "-ffp-contract=off", "-shared",
                        "-fPIC", str(tmp / "k.cpp"), "-o", str(tmp / "k.so")],
                       check=True)
        cls.fn = ctypes.CDLL(str(tmp / "k.so"))._hexkl_q4_corrected_partial_slow
        cls.fn.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 3

    def test_emitted_kernel_matches_b_corrected_partial(self):
        for case in CASES:
            z = _load_golden(case)
            act = np.ascontiguousarray(z["act_u8"].astype(np.uint8))
            body = np.ascontiguousarray(z["packed"].astype(np.uint8))
            sumw = np.ascontiguousarray(z["logical_sumw"].astype(np.int32))
            azp = np.ascontiguousarray(z["zp_u8"].astype(np.int32))
            M, K = act.shape
            N = int(z["corrected_partial"].shape[-1])
            D = K // 256
            out = np.zeros((M, D, N), np.int32)
            self.fn(act.ctypes.data, body.ctypes.data, sumw.ctypes.data,
                    azp.ctypes.data, out.ctypes.data, M, K, N)
            self.assertTrue(np.array_equal(out, z["corrected_partial"].astype(np.int32)),
                            f"{case}: emitted kernel != B corrected partial")

    def test_full_chain_matches_b_prebias_postbias(self):
        for case in CASES:
            z = _load_golden(case)
            act = np.ascontiguousarray(z["act_u8"].astype(np.uint8))
            blob = bytes(np.ascontiguousarray(z["hpk1_blob"]).tobytes())
            ascale = np.ascontiguousarray(z["ascale"].astype(np.float32))
            azp = np.ascontiguousarray(z["zp_u8"].astype(np.int32))
            bias = np.ascontiguousarray(z["bias"].astype(np.float32))
            N = int(z["corrected_partial"].shape[-1])
            res = pd.run_projection_helion_codegen(
                "h.0.mlp.c_fc", "q4", act, blob, ascale, azp, bias, N,
                runner=pd.HostRefRunner())
            self.assertTrue(np.array_equal(
                res.partial, z["corrected_partial"].astype(np.int32)), case)
            self.assertTrue(np.array_equal(
                res.pre_bias, z["prebias"].astype(np.float32)), f"{case} prebias")
            self.assertTrue(np.array_equal(
                res.output, z["postbias"].astype(np.float32)), f"{case} postbias")
            e = res.evidence
            self.assertEqual(e["rpc_total"], 2)
            self.assertTrue(e["activation_zero_point_correction"])
            self.assertTrue(e["weight_midpoint_correction"])
            self.assertEqual(e["correction_owner"], "partial_kernel")
            self.assertEqual(e["sumw_semantics"], "logical_int4")
            self.assertTrue(e["sumw_consumed_by_partial"])
            self.assertFalse(e["sumw_consumed_by_epilogue"])
            self.assertEqual(e["bias_executed_on"], "host")


class TestQ4Degeneracy(unittest.TestCase):
    @unittest.skipUnless(_HAS_GXX, "no g++")
    def test_zp0_degenerates_and_negatives_falsify(self):
        from helion._compiler.qualcomm.weight_pack import pack_q4x4x2
        M, K, N = 4, 768, 3072
        D = K // 256
        rng = np.random.default_rng(1)
        act = np.ascontiguousarray(rng.integers(0, 256, (M, K), np.uint8))
        wlog = rng.integers(-8, 8, (K, N)).astype(np.int8)
        body = np.ascontiguousarray(pack_q4x4x2(torch.from_numpy(wlog)).numpy()
                                    ).astype(np.uint8)
        lsumw = np.ascontiguousarray(
            wlog.astype(np.int64).reshape(D, 256, N).sum(1).astype(np.int32))
        gapb = q4.reference_partial(act, wlog)   # Gap B corrected-logical Q4 partial

        c = q4ce.emit_q4_corrected_partial_slow_c("_hexkl_q4_corrected_partial_slow")
        tmp = Path(tempfile.mkdtemp())
        (tmp / "k.cpp").write_text(
            "#define HEX_OK 0\n#define HEX_KSTAT_PARTIAL_RANGE 245\n" + c)
        subprocess.run(["g++", "-O2", "-std=c++17", "-ffp-contract=off", "-shared",
                        "-fPIC", str(tmp / "k.cpp"), "-o", str(tmp / "k.so")],
                       check=True)
        fn = ctypes.CDLL(str(tmp / "k.so"))._hexkl_q4_corrected_partial_slow
        fn.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 3

        def run(sumw, azp):
            out = np.zeros((M, D, N), np.int32)
            fn(act.ctypes.data, body.ctypes.data,
               np.ascontiguousarray(sumw).ctypes.data,
               np.ascontiguousarray(azp, np.int32).ctypes.data,
               out.ctypes.data, M, K, N)
            return out

        # zp=0 degenerates to the Gap B corrected-logical Q4 partial
        self.assertTrue(np.array_equal(run(lsumw, np.zeros(M, np.int32)), gapb))
        azp = rng.integers(1, 200, M).astype(np.int32)
        correct = (gapb.astype(np.int64) - azp[:, None, None] * lsumw[None]
                   ).astype(np.int32)
        self.assertTrue(np.array_equal(run(lsumw, azp), correct))
        # negative: stored-nibble sumw (logical+8 summed) instead of logical
        stored_sumw = ((wlog.astype(np.int64) + 8).reshape(D, 256, N).sum(1)
                       ).astype(np.int32)
        self.assertFalse(np.array_equal(run(stored_sumw, azp), correct))


class TestQ4DeviceArtifact(unittest.TestCase):
    @unittest.skipUnless(_SDK, "no SDK")
    def test_v73_dsp6_scalar_nibble_distinct_id(self):
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import qualcomm_m5b_judge as judge

        from helion._compiler.qualcomm import q4_corrected_partial_device as cpd
        from helion._compiler.qualcomm.device import hexagon_cross as hx
        from helion._compiler.qualcomm.device_jit import HelionDeviceJitRunner

        d = cpd.build_descriptor(1, 3072, 768, "slow")
        forbidden = {"d2e31b54a5176705df3e07bc3043a144",
                     "30266ae9cefbd1bf18c365e120736d09",
                     "e654b0ccb69d8b9e303d31b69e49404c",
                     "1bad9fa393cb3975518b883bdeae6a6e"}
        self.assertNotIn(d["build_id"], forbidden)
        runner = HelionDeviceJitRunner(workdir=Path(tempfile.mkdtemp()))
        try:
            b = runner.build_q4_corrected_partial(d["compute_source"], 1, 3072,
                                                  768, "slow")
            self.assertIn("DSP6", hx.assert_hexagon_elf(b.so_path))
            raw = judge.entry_disassembly(b.so_path, Path(_SDK), d["symbol"])
        finally:
            runner.close()
        asm = "\n".join(
            mm.group(1) for ln in raw.splitlines()
            if (mm := re.match(
                r"^\s*[0-9a-f]+:\t[0-9a-f ]+\t[0-9a-f]{8}\s*(.*)$", ln))).lower()
        c = lambda p: len(re.findall(p, asm))  # noqa: E731
        self.assertGreater(c(r"\band\b"), 0)      # scalar nibble decode
        self.assertEqual(c(r"qf32"), 0)
        self.assertEqual(c(r"vrmpy"), 0)
        self.assertEqual(c(r"q4_partial_slow") + c(r"q4_partial_hvx"), 0)  # no old


if __name__ == "__main__":
    unittest.main()
