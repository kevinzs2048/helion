"""A-Q4.3 Part 1: the accepted scalar fp32 epilogue is layout-agnostic (Q4 reuse).

Audit only -- no manifests, no board. Proves the ACCEPTED int8 scalar fp32
epilogue artifact (compiler commit 8a7a957b, build id
1bad9fa393cb3975518b883bdeae6a6e) is reusable UNCHANGED for the Q4 pipeline: its
ABI consumes only an int32 partial + fp32 wscale + fp32 ascale, it reads no HPK
header/body/sumw and has no Q8/Q4 layout branch or nibble correction, and a REAL
Q4 (corrected logical int32) partial run through it is bit-exact vs the frozen
per-op fp32 reference. Nothing in the epilogue is modified.

Historical-naming note: the public entry is ``run_q8_scalar_epilogue`` and the
symbol prefix is ``_hexkl_q8_epilogue_`` -- the ``q8`` is HISTORICAL. The contract
is layout-agnostic (int32 partial in, fp32 out); per the work order the API is NOT
renamed just for naming, and this discrepancy is recorded here.
"""

from __future__ import annotations

import ctypes
import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from helion._compiler.qualcomm import f32_epilogue as fe
from helion._compiler.qualcomm import q4_partial as q4
from helion._compiler.qualcomm import q4_partial_jit as q4jit
from helion._compiler.qualcomm import q8_epilogue_device as qed
from helion._compiler.qualcomm import q8_epilogue_emit as qee
from helion._compiler.qualcomm import q8_epilogue_jit as ej
from helion._compiler.qualcomm.weight_pack import pack_q4x4x2

EPILOGUE_ID = "1bad9fa393cb3975518b883bdeae6a6e"
Q4_SLOW_ID = "d2e31b54a5176705df3e07bc3043a144"
Q4_FAST_ID = "30266ae9cefbd1bf18c365e120736d09"
_SDK = os.environ.get("HEXAGON_SDK_ROOT")
_HAS_GXX = subprocess.run(["which", "g++"], capture_output=True).returncode == 0


class TestEpilogueAbiIsLayoutAgnostic(unittest.TestCase):
    """Structural (no SDK): the ABI never sees a weight, blob, layout or nibble."""

    def setUp(self):
        self.kernel = qee.emit_q8_scalar_epilogue_c("_hexkl_q8_epilogue_x")
        spec = qed.epilogue_spec("_hexkl_q8_epilogue_x", 8, 512, 2048)
        self.adapter = qed.adapter_cpp(spec)
        self.spec = spec

    def test_abi_takes_only_int32_partial_and_fp32_scales(self):
        roles = [(b.role, b.dtype) for b in self.spec.buffers]
        self.assertEqual(roles, [("partial", "int32"), ("wscale", "float32"),
                                 ("ascale", "float32"), ("output", "float32")])
        self.assertRegex(
            self.kernel,
            r"const int\* partial, const float\* wscale, const float\* ascale,")

    def test_no_hpk_layout_nibble_sumw_or_vrmpy(self):
        for tok in ("hpk", "sumw", "nibble", "layout", "packed_off",
                    "Q4X4X2", "Q8X4X2", "vrmpy", "0x0F"):
            self.assertNotIn(tok, self.adapter, f"adapter mentions {tok!r}")
            self.assertNotIn(tok, self.kernel, f"kernel mentions {tok!r}")

    def test_arithmetic_contract_frozen(self):
        self.assertIn("float acc = 0.0f;", self.kernel)         # +0.0
        self.assertIn("for (int d = 0; d < D; ++d)", self.kernel)  # D ascending
        self.assertIn("* wscale[d * N + n]", self.kernel)        # separate multiply
        self.assertIn("acc = acc + term;", self.kernel)          # separate add
        self.assertIn("acc * ascale[m]", self.kernel)            # ascale last
        for bad in ("qf32", "Q6_", "double", "fma"):
            self.assertNotIn(bad, self.kernel)


class TestPublicApiSignature(unittest.TestCase):
    def test_signature_is_partial_wscale_ascale(self):
        import inspect
        sig = inspect.signature(ej.run_q8_scalar_epilogue)
        self.assertEqual(list(sig.parameters)[:3], ["partial", "wscale", "ascale"])
        # historical q8 naming, layout-agnostic contract (not renamed this phase)
        self.assertTrue(ej.run_q8_scalar_epilogue.__name__.startswith("run_q8"))


class TestEpilogueIdentityUnchanged(unittest.TestCase):
    @unittest.skipUnless(_SDK, "no SDK")
    def test_build_id_unchanged_and_distinct_from_q4_partials(self):
        bid = ej.build_descriptor(1, 128, 512)["build_id"]
        self.assertEqual(bid, EPILOGUE_ID)
        self.assertNotIn(bid, (Q4_SLOW_ID, Q4_FAST_ID))


@unittest.skipUnless(_HAS_GXX, "no g++")
class TestRealQ4PartialThroughEpilogue(unittest.TestCase):
    """A real corrected-logical Q4 partial run through the epilogue is bit-exact
    vs the frozen per-op fp32 reference -- the epilogue is layout-agnostic."""

    def _q4_partial(self, tmp, M, K, N):
        comp = q4jit.capture_partial_source(M, K, N, path="slow")
        sym = re.search(r"int (_hexkl_q4_partial_\w+)\(", comp).group(1)
        (tmp / "p.cpp").write_text(
            "#define HEX_OK 0\n#define HEX_KSTAT_PARTIAL_RANGE 245\n"
            'extern "C" {\n' + comp + "\n}\n")
        subprocess.run(["g++", "-O2", "-std=c++17", "-ffp-contract=off", "-shared",
                        "-fPIC", str(tmp / "p.cpp"), "-o", str(tmp / "p.so")],
                       check=True)
        fn = getattr(ctypes.CDLL(str(tmp / "p.so")), sym)
        fn.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3
        return fn

    def test_q4_partial_epilogue_bit_exact(self):
        tmp = Path(tempfile.mkdtemp())
        compute = qee.emit_q8_scalar_epilogue_c("_hexkl_q8_epilogue_reuse")
        (tmp / "e.cpp").write_text(compute)
        subprocess.run(["g++", "-O2", "-std=c++17", "-ffp-contract=off", "-shared",
                        "-fPIC", str(tmp / "e.cpp"), "-o", str(tmp / "e.so")],
                       check=True)
        ef = ctypes.CDLL(str(tmp / "e.so"))._hexkl_q8_epilogue_reuse
        ef.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3
        for M, K, N in ((1, 512, 128), (4, 512, 128), (8, 2048, 512)):
            D = K // 256
            pfn = self._q4_partial(tmp, M, K, N)
            rng = np.random.default_rng(M * 31 + K + N)
            act = np.ascontiguousarray(rng.integers(0, 256, (M, K), np.uint8))
            wlog = rng.integers(-8, 8, (K, N)).astype(np.int8)
            body = np.ascontiguousarray(
                pack_q4x4x2(torch.from_numpy(wlog)).numpy()).astype(np.uint8)
            partial = np.zeros((M, D, N), np.int32)
            pfn(act.ctypes.data, body.ctypes.data, partial.ctypes.data, M, K, N)
            self.assertTrue(np.array_equal(partial, q4.reference_partial(act, wlog)))
            wscale = rng.random((D, N)).astype(np.float32) * 0.05 + 2**-10
            ascale = rng.random(M).astype(np.float32) * 0.05 + 2**-10
            out = np.zeros((M, N), np.float32)
            ef(partial.ctypes.data, wscale.ctypes.data, ascale.ctypes.data,
               out.ctypes.data, M, N, D)
            ref = fe.reference_fp32_ops(partial, wscale, ascale)
            self.assertTrue(np.array_equal(out, ref),
                            f"M{M}K{K}N{N}: Q4 partial->epilogue not bit-exact")


class TestEpilogueV73Disasm(unittest.TestCase):
    @unittest.skipUnless(_SDK, "no SDK")
    def test_fresh_build_is_scalar_float_no_qf32_fma_vrmpy(self):
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import qualcomm_m5b_judge as judge

        from helion._compiler.qualcomm.device import hexagon_cross as hx
        from helion._compiler.qualcomm.device_jit import HelionDeviceJitRunner

        d = ej.build_descriptor(1, 128, 512)
        sym = re.search(r"void (_hexkl_q8_epilogue_\w+)\(",
                        d["compute_source"]).group(1)
        runner = HelionDeviceJitRunner(workdir=Path(tempfile.mkdtemp()))
        try:
            b = runner.build_q8_epilogue(d["compute_source"], 1, 128, 512)
            self.assertIn("DSP6", hx.assert_hexagon_elf(b.so_path))
            raw = judge.entry_disassembly(b.so_path, Path(_SDK), sym)
        finally:
            runner.close()
        asm = "\n".join(
            mm.group(1) for ln in raw.splitlines()
            if (mm := re.match(
                r"^\s*[0-9a-f]+:\t[0-9a-f ]+\t[0-9a-f]{8}\s*(.*)$", ln))).lower()
        c = lambda p: len(re.findall(p, asm))  # noqa: E731
        self.assertGreater(c(r"convert_\w*sf"), 0)          # int32 -> sf
        self.assertGreater(c(r"sfmpy"), 0)                  # scalar float multiply
        self.assertGreater(c(r"sfadd"), 0)                  # scalar float add
        for k in (r"qf32", r"\w*fma\w*", r"vrmpy", r"callr?"):
            self.assertEqual(c(k), 0, f"epilogue must not contain {k}")
        # no hand-written mode-10/11/18 epilogue symbol
        self.assertEqual(c(r"mode1[018]") + c(r"f32_epilogue"), 0)


if __name__ == "__main__":
    unittest.main()
