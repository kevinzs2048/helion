"""A-Q4.2 Part 1: int4 S3 (M=8,K=2048,N=512,D=8) shape-agnostic artifact audit.

No golden, no S3 manifests: this proves the ACCEPTED slow/fast artifacts serve the
S3 production shape unchanged, that the runtime geometry and address bounds are
reachable and overflow-free, that the in-kernel correction contract holds, and
that short buffers fail loud -- all from A's own corpus (Worker-B owns the S3
golden + silicon verdict, delivered separately in Part 2).

S3 facts: act 16,384 B, packed body 524,288 B (K*N/2), out int32 [8,8,512]
131,072 B, 8 N-tiles of 64 columns, D=8 K-blocks.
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
from helion._compiler.qualcomm import q4_partial as q4
from helion._compiler.qualcomm import q4_partial_device as qpd
from helion._compiler.qualcomm import q4_partial_jit as jit
from helion._compiler.qualcomm.weight_pack import pack_q4x4x2

M, K, N = 8, 2048, 512
D = K // 256
SLOW_ID = "d2e31b54a5176705df3e07bc3043a144"
FAST_ID = "30266ae9cefbd1bf18c365e120736d09"
FROZEN_FAST_COUNTS = {"vrmpy": 12, "vand": 6, "vlsr": 6, "vsub": 2, "vmem": 8,
                      "qf32": 0, "sfadd": 0, "sfmpy": 0, "fma": 0, "call": 0,
                      "scalar_kdot": 0}
_SDK = os.environ.get("HEXAGON_SDK_ROOT")
_HAS_GXX = subprocess.run(["which", "g++"], capture_output=True).returncode == 0


class TestS3ReusesAcceptedArtifacts(unittest.TestCase):
    """S3 is the SAME build as S0-S2: shape is runtime, absent from the key."""

    def test_build_ids_unchanged(self):
        self.assertEqual(jit.build_descriptor(M, N, K, "slow")["build_id"], SLOW_ID)
        self.assertEqual(jit.build_descriptor(M, N, K, "fast")["build_id"], FAST_ID)

    def test_hashes_symbol_identical_to_s1(self):
        for path in ("slow", "fast"):
            s3 = jit.build_descriptor(M, N, K, path)
            s1 = jit.build_descriptor(1, 128, 512, path)
            self.assertEqual(s3["hashes"], s1["hashes"], path)
            self.assertEqual(s3["symbol"], s1["symbol"], path)
            self.assertEqual(s3["symbol"],
                             "_hexkl_q4_partial_helion_matmul_u8_i4")

    def test_shape_absent_from_build_key(self):
        bc = json.loads(qpd.q4_partial_spec("s", M, N, K, "slow").build_canonical())
        for k in ("m", "n", "k", "d", "M", "N", "K", "D"):
            self.assertNotIn(k, bc)


class TestS3Geometry(unittest.TestCase):
    def test_geometry_and_no_32bit_overflow(self):
        self.assertEqual(D, 8)
        self.assertEqual(N // 64, 8)              # 8 N-tiles
        self.assertEqual(M * K, 16_384)           # act bytes
        self.assertEqual(pf.body_bytes_for(2, K, N), 524_288)  # K*N/2
        self.assertEqual(M * D * N * 4, 131_072)  # out bytes
        self.assertEqual(qpd.body_offset_length(K, N), (128, 524_288))
        # last packed body byte and last out coord (7,7,511) are addressable and
        # every index stays well within int32
        last_body = 524_287
        last_out_flat = (7 * D + 7) * N + 511      # 32767
        self.assertLess(last_body, 2**31)
        self.assertLess(last_out_flat * 4, 2**31)
        self.assertEqual(last_out_flat, 32_767)
        # max signed partial magnitude fits int32 (256*255*15 and 8*256*255)
        self.assertLess(256 * 255 * 15, 2**31)
        self.assertLess(8 * 256 * 255, 2**31)

    def test_no_hidden_shape_limit(self):
        # M=8 (>4), D=8 (>2), N=512 (>128) must all be accepted, not clamped
        qpd.q4_partial_spec("s", M, N, K, "slow")   # no raise
        qpd.q4_partial_spec("s", M, N, K, "fast")
        from helion._compiler.qualcomm.c_ast_walker import _emit_q4_partial_region_c
        self.assertIn("_hexkl_q4_partial_x",
                      _emit_q4_partial_region_c("_x", M, N, K, "slow"))


@unittest.skipUnless(_HAS_GXX, "no g++")
class TestS3HostBehavioral(unittest.TestCase):
    """Host-compile the real mode-256 adapter + slow kernel and exercise S3."""

    @classmethod
    def setUpClass(cls):
        from helion._compiler.qualcomm.device import hexagon_cross as hx

        compute = jit.capture_partial_source(M, K, N, path="slow")
        cls.sym = re.search(r"int (_hexkl_q4_partial_\w+)\(", compute).group(1)
        spec = qpd.q4_partial_spec(cls.sym, M, N, K, "slow")
        tmp = Path(tempfile.mkdtemp())
        (tmp / "k.cpp").write_text(qpd.kernel_cpp(compute))
        (tmp / "a.cpp").write_text(qpd.adapter_cpp(spec))
        subprocess.run(
            ["g++", "-O2", "-std=c++17", "-ffp-contract=off", "-shared", "-fPIC",
             f"-I{hx.device_dir()}", str(tmp / "k.cpp"), str(tmp / "a.cpp"),
             "-o", str(tmp / "e.so")], check=True)
        ke = ctypes.CDLL(str(tmp / "e.so")).helion_kernel_entry
        ke.restype = ctypes.c_int
        ke.argtypes = ([ctypes.c_int] * 4 + [ctypes.c_float]
                       + [ctypes.c_void_p, ctypes.c_int] * 3
                       + [ctypes.c_void_p, ctypes.c_int])
        cls.ke = ke
        # A-corpus S3 inputs + a real Q4 blob
        rng = np.random.default_rng(2048)
        cls.act = np.ascontiguousarray(rng.integers(0, 256, (M, K), np.uint8))
        cls.wlog = rng.integers(-8, 8, (K, N)).astype(np.int8)
        cls.full = bytes(pf.build_blob(
            torch.from_numpy(cls.wlog), torch.ones((D, N), dtype=torch.float32),
            layout_id=pf.LAYOUT_HELION_Q4X4X2_KBLOCK_V1))
        cls.ref = q4.reference_partial(cls.act, cls.wlog)

    def _run(self, al, bl, ol, in2l=0):
        out = np.zeros((M, D, N), np.int32)
        rc = self.ke(256, M, N, K, 0.0, self.act.ctypes.data, al,
                     self.full, bl, None, in2l, out.ctypes.data, ol)
        return rc, out

    def test_positive_run_is_bit_exact_and_corner_reachable(self):
        rc, out = self._run(M * K, len(self.full), M * D * N * 4)
        self.assertEqual(rc, 0)
        self.assertTrue(np.array_equal(out, self.ref))
        # the last coordinate (7,7,511) is written and correct
        self.assertEqual(out[7, 7, 511], self.ref[7, 7, 511])
        # all 8 D-blocks and all 8 M-rows carry judged-live data
        self.assertTrue(all(np.ptp(out[m, d]) > 0 for m in range(M)
                            for d in range(D)))

    def test_correction_contract_holds_at_s3(self):
        _, out = self._run(M * K, len(self.full), M * D * N * 4)
        a64 = self.act.astype(np.int64).reshape(M, D, 256)
        nib = (self.wlog.astype(np.int64) + 8).reshape(D, 256, N)
        raw = np.einsum("mdk,dkn->mdn", a64, nib)
        sum_act = a64.sum(2)                       # per (m,d)
        expect = (raw - 8 * sum_act[:, :, None]).astype(np.int32)
        self.assertTrue(np.array_equal(out, expect))   # nibble_dot - 8*Sigma_act

    def test_last_body_byte_participates_but_sumw_does_not(self):
        _, base = self._run(M * K, len(self.full), M * D * N * 4)
        po, pb = qpd.body_offset_length(K, N)

        def run_blob(blob):
            out = np.zeros((M, D, N), np.int32)
            self.ke(256, M, N, K, 0.0, self.act.ctypes.data, M * K, bytes(blob),
                    len(blob), None, 0, out.ctypes.data, M * D * N * 4)
            return out

        # flip the LAST packed nibble body byte -> output must change
        b_body = bytearray(self.full)
        b_body[po + pb - 1] ^= 0xFF
        self.assertFalse(np.array_equal(base, run_blob(b_body)),
                         "last body byte does not reach the output")
        # flip the LAST sumw byte (end of the full blob) -> output must NOT change
        # (the partial does not consume the HPK1 sumw section)
        b_sumw = bytearray(self.full)
        b_sumw[-1] ^= 0xFF
        self.assertTrue(np.array_equal(base, run_blob(b_sumw)),
                        "sumw byte changed the partial -- sumw must not be consumed")

    def test_short_buffers_fail_loud(self):
        full = len(self.full)
        self.assertNotEqual(self._run(M * K - 1, full, M * D * N * 4)[0], 0)  # act
        self.assertNotEqual(self._run(M * K, full - 1, M * D * N * 4)[0], 0)  # body
        self.assertNotEqual(self._run(M * K, full, M * D * N * 4 - 1)[0], 0)  # out
        self.assertNotEqual(self._run(M * K, full, M * D * N * 4, in2l=4)[0], 0)  # in2


class TestS3CorrectionOwnershipStructural(unittest.TestCase):
    """The correction is IN the kernel and the blob sumw is never consumed."""

    def test_kernel_signature_takes_no_sumw(self):
        compute = q4.KERNEL_SLOW_C
        # (act, wp, out, M, K, N) -- packed body only; no sumw operand
        self.assertRegex(
            compute, r"q4_partial_slow\(const unsigned char\* act,\s*"
                     r"const unsigned char\* wp,\s*int\* out")
        self.assertNotIn("sumw", compute)

    def test_adapter_passes_only_packed_body_not_sumw(self):
        ad = qpd.adapter_cpp(qpd.q4_partial_spec("_x", M, N, K, "slow"))
        self.assertIn("in1 + mp.packed_off", ad)   # packed body pointer
        self.assertNotIn("sumw", ad)


class TestS3FastStructureUnchanged(unittest.TestCase):
    @unittest.skipUnless(_SDK, "no SDK")
    def test_fresh_s3_fast_build_reproduces_frozen_structure(self):
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import qualcomm_m5b_judge as judge

        from helion._compiler.qualcomm.device import hexagon_cross as hx
        from helion._compiler.qualcomm.device_jit import HelionDeviceJitRunner

        d = jit.build_descriptor(M, N, K, "fast")
        self.assertEqual(d["build_id"], FAST_ID)
        runner = HelionDeviceJitRunner(workdir=Path(tempfile.mkdtemp()))
        try:
            b = runner.build_q4_partial(d["compute_source"], M, N, K, "fast")
            self.assertIn("DSP6", hx.assert_hexagon_elf(b.so_path))
            raw = judge.entry_disassembly(b.so_path, Path(_SDK), d["symbol"])
        finally:
            runner.close()
        asm = "\n".join(
            mm.group(1) for ln in raw.splitlines()
            if (mm := re.match(
                r"^\s*[0-9a-f]+:\t[0-9a-f ]+\t[0-9a-f]{8}\s*(.*)$", ln))).lower()
        c = lambda p: len(re.findall(p, asm))  # noqa: E731
        counts = {"vrmpy": c(r"\bvrmpy\b"), "vand": c(r"\bvand\b"),
                  "vlsr": c(r"\bvlsr\b"), "vsub": c(r"\bvsub\b"),
                  "vmem": c(r"\bvmemu?\b"), "qf32": c(r"\bv?qf32\b"),
                  "sfadd": c(r"\bsfadd\b"), "sfmpy": c(r"\bsfmpy\b"),
                  "fma": c(r"\b\w*fma\w*\b"), "call": c(r"\bcallr?\b"),
                  "scalar_kdot": c(r"\+=\s*mpyi?\b") + c(r"\bmpyi?acc\b")}
        self.assertEqual(counts, FROZEN_FAST_COUNTS)


if __name__ == "__main__":
    unittest.main()
