"""A-Q8.2: no-golden audit of the existing slow/fast artifacts at the S3 stress
shape (M=8, K=2048, N=512, D=8).

Proves the delivered artifacts are TRULY shape-agnostic -- S3 reuses the S0-S2
build ids, source, adapter and mode with no new kernel -- and that the S3 runtime
geometry has no hidden D<=2 / N<=128 / M<=4 cap and no integer overflow. The host
slow self-check (this file) shows every (m,d,n) is covered; the on-silicon verdict
is Worker-B's. No board, no numerics status, no S3 manifests here (those wait on
B's S3 golden).
"""

from __future__ import annotations

import ctypes
import json
import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from helion._compiler.qualcomm import pack_format as pf
from helion._compiler.qualcomm import q8_partial
from helion._compiler.qualcomm import q8_partial_device as qpd
from helion._compiler.qualcomm import q8_partial_jit as jit

HERE = Path(__file__).resolve().parent
SLOW_MD = HERE / "qualcomm_aq81_manifests"
FAST_MD = HERE / "qualcomm_aq81b_manifests"
SLOW_ID = "72575b673d1b6eb6888b62ef4152e108"
FAST_ID = "8c440af7518f8956b9afe19b1e16c7dd"
S3 = dict(M=8, N=512, K=2048, D=8)
_SDK = os.environ.get("HEXAGON_SDK_ROOT")


def _skip_no_sdk(t):
    if not _SDK:
        t.skipTest("HEXAGON_SDK_ROOT not set")


class TestS3ShapeAgnostic(unittest.TestCase):
    def test_s3_reuses_the_accepted_build_ids(self):
        _skip_no_sdk(self)
        self.assertEqual(jit.build_descriptor(8, 512, 2048, "slow")["build_id"],
                         SLOW_ID)
        self.assertEqual(jit.build_descriptor(8, 512, 2048, "fast")["build_id"],
                         FAST_ID)

    def test_s3_source_and_hashes_identical_to_s1(self):
        _skip_no_sdk(self)
        for path in ("slow", "fast"):
            s3 = jit.build_descriptor(8, 512, 2048, path)
            s1 = jit.build_descriptor(1, 128, 512, path)
            self.assertEqual(s3["compute_source"], s1["compute_source"], path)
            self.assertEqual(s3["hashes"], s1["hashes"], path)
            self.assertEqual(s3["symbol"], s1["symbol"], path)

    def test_shape_absent_from_the_spec_build_key(self):
        bc = json.loads(qpd.q8_partial_spec("s", 8, 512, 2048, "slow")
                        .build_canonical())
        for k in ("m", "n", "k", "d", "M", "N", "K", "D"):
            self.assertNotIn(k, bc)


class TestS3Geometry(unittest.TestCase):
    def test_byte_counts(self):
        M, N, K, D = S3["M"], S3["N"], S3["K"], S3["D"]
        self.assertEqual(M * K, 16384)                 # activation
        geo = pf.blob_geometry(1, K, N)
        self.assertEqual(geo.packed_bytes, K * N)      # 1,048,576
        self.assertEqual(geo.packed_bytes, 1048576)
        self.assertEqual(M * D * N * 4, 131072)        # output
        self.assertEqual(K // 256, 8)                  # D
        self.assertEqual(N // 64, 8)                   # N tiles
        self.assertEqual(geo.packed_off, 128)

    def test_no_overflow_and_last_element_reachable(self):
        M, N, K, D = S3["M"], S3["N"], S3["K"], S3["D"]
        geo = pf.blob_geometry(1, K, N)
        # max packed-body flat index (slow closed-form addressing)
        nt, d, nb, kc, lane, j = N // 64 - 1, D - 1, 1, 63, 31, 3
        flat = ((((nt * D + d) * 2 + nb) * 64 + kc) * 32 + lane) * 4 + j
        self.assertEqual(flat, geo.packed_bytes - 1)
        self.assertLess(flat, geo.packed_bytes)
        # last output element (m=7,d=7,n=511)
        last = ((M - 1) * D + (D - 1)) * N + (N - 1)
        self.assertEqual(last, M * D * N - 1)
        self.assertLess(last, M * D * N)

    def test_adapter_exact_length_checks_are_present(self):
        spec = qpd.q8_partial_spec("_hexkl_q8_partial_x", 8, 512, 2048, "slow")
        ad = qpd.adapter_cpp(spec)
        self.assertIn("in0Len != M * K", ad)
        self.assertIn("out0Len != M * mp.d * N * 4", ad)
        self.assertIn("in2Len != 0", ad)

    def test_slow_and_fast_share_the_hpk_body_abi(self):
        s = qpd.q8_partial_spec("_hexkl_q8_partial_x", 8, 512, 2048, "slow")
        f = qpd.q8_partial_spec("_hexkl_q8_partial_x", 8, 512, 2048, "fast")
        self.assertEqual(qpd.adapter_cpp(s), qpd.adapter_cpp(f))


class TestS3CoverageHostSelfCheck(unittest.TestCase):
    """Host slow C at S3 vs an independent int64 reference: every (m,d,n) covered.

    A-side self-check (host g++, A's own random corpus). NOT a T4 result -- the
    silicon bit-exact verdict at S3 is Worker-B's, against B's frozen golden.
    """

    def test_slow_c_is_bit_exact_and_covers_every_row_block_tile(self):
        _skip_no_sdk(self)
        M, N, K, D = S3["M"], S3["N"], S3["K"], S3["D"]
        compute = jit.build_descriptor(M, N, K, "slow")["compute_source"]
        sym = re.search(r"int (_hexkl_q8_partial_\w+)\(", compute).group(1)
        tmp = Path(tempfile.mkdtemp())
        src = tmp / "k.cpp"
        src.write_text('#define HEX_OK 0\n#define HEX_KSTAT_PARTIAL_RANGE 234\n'
                       'extern "C" {\n' + compute + '\n}\n')
        so = tmp / "k.so"
        subprocess.run(["g++", "-O2", "-shared", "-fPIC", "-std=c++17",
                        str(src), "-o", str(so)], check=True)
        fn = getattr(ctypes.CDLL(str(so)), sym)
        fn.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_void_p,
                       ctypes.c_int, ctypes.c_int, ctypes.c_int]
        g = np.random.default_rng(2048512)
        act = g.integers(0, 256, (M, K), dtype=np.uint8)
        w = torch.randint(-128, 128, (K, N), dtype=torch.int8)
        geo = pf.blob_geometry(1, K, N)
        blob = pf.build_blob(w, torch.ones((D, N), dtype=torch.float32))
        body = blob[geo.packed_off:geo.packed_off + geo.packed_bytes]
        out = np.zeros((M, D, N), np.int32)
        fn(act.tobytes(), bytes(body), out.ctypes.data, M, K, N)
        ref = q8_partial.reference_partial(act, w.numpy())
        self.assertTrue(np.array_equal(out, ref), "S3 slow != int64 reference")
        self.assertEqual(out.shape, (8, 8, 512))
        self.assertTrue(all(ref[m].any() for m in range(M)), "a row is dead")
        self.assertTrue(all(ref[:, d, :].any() for d in range(D)),
                        "a D block is dead")
        self.assertTrue(all(ref[:, :, t * 64:(t + 1) * 64].any()
                            for t in range(N // 64)), "an N tile is dead")


class TestS3FastDisasmUnchanged(unittest.TestCase):
    def test_fast_object_at_s3_has_the_frozen_counts(self):
        _skip_no_sdk(self)
        # S3 fast is byte-identical to the accepted object (same build id), so
        # the frozen disassembly counts hold by construction; recompute to be sure.
        counts, symbol, _ = jit.fresh_fast_disasm_counts()
        self.assertEqual(counts, {"vrmpy": 4, "vmem": 6, "qf32": 0, "sfadd": 0,
                                  "sfmpy": 0, "fma": 0, "call": 0,
                                  "scalar_mac": 0})
        self.assertEqual(jit.build_descriptor(8, 512, 2048, "fast")["build_id"],
                         FAST_ID)


class TestExistingAssetsUntouched(unittest.TestCase):
    def test_s0_s2_manifests_unchanged(self):
        for c in ("S0_coord", "S0_extreme", "S1_coord", "S1_extreme",
                  "S2_coord", "S2_extreme"):
            slow = json.loads((SLOW_MD / f"{c}.json").read_text())
            self.assertEqual(slow["build_id"], SLOW_ID, c)
            fast = json.loads((FAST_MD / f"{c}.json").read_text())
            self.assertEqual(fast["fast_build_id"], FAST_ID, c)


if __name__ == "__main__":
    unittest.main()
