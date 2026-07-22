"""A-Q8.3a host guards for the scalar fp32 epilogue + eight manifests.

Host-only. B owns the authoritative bit-exact silicon judge; these check A's
emitter, adapter, scale contract, build identity and the eight manifests locally.
No board; the host bit-exact self-check is A-side, NOT the silicon authority.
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

from helion._compiler.qualcomm import f32_epilogue as fe
from helion._compiler.qualcomm import q8_epilogue_device as qed
from helion._compiler.qualcomm import q8_epilogue_emit as qee
from helion._compiler.qualcomm import q8_epilogue_jit as ej

HERE = Path(__file__).resolve().parent
MD = HERE / "qualcomm_aq83_manifests"
CANON = json.loads((MD / "epilogue_canonical.json").read_text())["cases"]
EPI_ID = "1bad9fa393cb3975518b883bdeae6a6e"
SLOW_ID = "72575b673d1b6eb6888b62ef4152e108"
FAST_ID = "8c440af7518f8956b9afe19b1e16c7dd"
SHAPES = {"S0": (1, 64, 256), "S1": (1, 128, 512), "S2": (4, 128, 512),
          "S3": (8, 512, 2048)}
CASES = ["S0_coord", "S0_extreme", "S1_coord", "S1_extreme", "S2_coord",
         "S2_extreme", "S3_coord", "S3_extreme"]
_SDK = os.environ.get("HEXAGON_SDK_ROOT")


class TestEmitterAndAdapter(unittest.TestCase):
    def test_whole_region_emitter_is_the_frozen_contract(self):
        c = qee.emit_q8_scalar_epilogue_c("_hexkl_q8_epilogue_x")
        self.assertIn("float acc = 0.0f;", c)          # +0.0 init
        self.assertIn("for (int d = 0; d < D; ++d)", c)  # D ascending
        self.assertIn("acc = acc + term;", c)           # separate add
        self.assertIn("* wscale[d * N + n]", c)         # separate multiply
        self.assertIn("acc * ascale[m]", c)             # ascale at the end
        for bad in ("qf32", "Q6_", "double", "fma"):
            self.assertNotIn(bad, c)

    def test_adapter_has_no_epilogue_arithmetic(self):
        spec = qed.epilogue_spec("_hexkl_q8_epilogue_x", 8, 512, 2048)
        ad = re.sub(r"/\*.*?\*/", "", qed.adapter_cpp(spec), flags=re.S)
        self.assertNotIn("for (int d", ad)
        self.assertNotIn("acc", ad)
        self.assertIn("_helion_check_scales", ad)       # scale validation
        self.assertIn("HEX_KSTAT_SCALE_NEGATIVE", ad)
        self.assertIn("_hexkl_q8_epilogue_x(", ad)      # calls the kernel

    def test_recognizer_rejects_a_non_epilogue_body(self):
        from helion import exc as he
        import ast as _ast
        # a body that is not float(partial)*wscale summed -- must fail loud
        params = [("int*", "partial"), ("float*", "wscale"),
                  ("float*", "ascale"), ("float*", "out")]
        stmts = _ast.parse("x = 1").body
        with self.assertRaises(he.BackendUnsupported):
            qee.recognize_scalar_epilogue(params, stmts)


class TestScaleContract(unittest.TestCase):
    def _run(self, w, a):
        ej.validate_scales(w, a, 1, 1, 64)

    def test_plus_zero_is_legal(self):
        self._run(np.zeros((1, 64), np.float32), np.ones((1,), np.float32))

    def test_minus_zero_negative_naninf_refused(self):
        base_a = np.ones((1,), np.float32)
        for w in (np.full((1, 64), -0.0, np.float32),
                  np.full((1, 64), -1.0, np.float32),
                  np.full((1, 64), np.nan, np.float32),
                  np.full((1, 64), np.inf, np.float32)):
            with self.assertRaises(ej.ScaleContractError):
                self._run(w, base_a)
        with self.assertRaises(ej.ScaleContractError):
            self._run(np.ones((1, 64), np.float32),
                      np.full((1,), -0.0, np.float32))


class TestBuildIdentity(unittest.TestCase):
    def test_shape_agnostic_distinct_from_partials(self):
        if not _SDK:
            self.skipTest("no SDK")
        ids = {s: ej.build_descriptor(*SHAPES[s])["build_id"] for s in SHAPES}
        self.assertEqual(set(ids.values()), {EPI_ID})
        self.assertNotIn(SLOW_ID, ids.values())
        self.assertNotIn(FAST_ID, ids.values())

    def test_six_distinct_hashes(self):
        if not _SDK:
            self.skipTest("no SDK")
        h = ej.build_descriptor(1, 64, 256)["hashes"]
        self.assertEqual(len(set(h.values())), 6)


class TestEightManifests(unittest.TestCase):
    def _load(self, c):
        return json.loads((MD / f"{c}.json").read_text())

    def test_exactly_eight(self):
        self.assertEqual(sorted(p.stem for p in MD.glob("S*.json")),
                         sorted(CASES))

    def test_identity_and_forbidden(self):
        for c in CASES:
            m = self._load(c)
            self.assertEqual(m["schema"], "gapb.q8_scalar_epilogue_artifact.v1")
            self.assertEqual(m["path"], "slow")
            self.assertEqual(m["mode"], 256)
            self.assertEqual(m["build_id"], EPI_ID)
            self.assertNotIn(m["build_id"], (SLOW_ID, FAST_ID))
            self.assertEqual(m["ffp_contract"], "off")
            self.assertEqual(m["forbidden"], {"qf32": 0, "fma": 0})
            self.assertEqual(m["silicon_numerics"], "not_tested")

    def test_shape_and_io_binding(self):
        for c in CASES:
            m = self._load(c)
            shp = SHAPES[c.split("_")[0]]
            self.assertEqual((m["M"], m["N"], m["K"]), shp)
            self.assertEqual(m["D"], shp[2] // 256)
            self.assertEqual(m["output_shape"], [m["M"], m["N"]])
            self.assertEqual(m["input_shapes"],
                             {"partial": [m["M"], m["D"], m["N"]],
                              "wscale": [m["D"], m["N"]], "ascale": [m["M"]]})

    def test_binds_worker_b_canonical_io_hashes(self):
        for c in CASES:
            m = self._load(c)
            for k in ("partial_sha256", "wscale_sha256", "ascale_sha256",
                      "output_sha256"):
                self.assertEqual(m[k], CANON[c][k], f"{c}.{k}")

    def test_all_share_one_build_id(self):
        self.assertEqual({self._load(c)["build_id"] for c in CASES}, {EPI_ID})


class TestHostBitExactSelfCheck(unittest.TestCase):
    """A-side host self-check (NOT the silicon authority): the emitted whole-
    region kernel matches the frozen per-op fp32 reference for all shapes."""

    def test_bit_exact_vs_frozen_reference(self):
        if not _SDK:
            self.skipTest("no SDK")
        compute = ej.build_descriptor(1, 64, 256)["compute_source"]
        sym = re.search(r"void (_hexkl_q8_epilogue_\w+)\(", compute).group(1)
        tmp = Path(tempfile.mkdtemp())
        (tmp / "e.cpp").write_text(compute)
        subprocess.run(["g++", "-O2", "-std=c++17", "-ffp-contract=off",
                        "-shared", "-fPIC", str(tmp / "e.cpp"),
                        "-o", str(tmp / "e.so")], check=True)
        fn = getattr(ctypes.CDLL(str(tmp / "e.so")), sym)
        fn.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3
        for tag, (M, N, K) in SHAPES.items():
            D = K // 256
            for corpus in ("coord", "extreme"):
                g = np.random.default_rng(M * 100 + D * 10 + N
                                          + (0 if corpus == "coord" else 7))
                partial = g.integers(-8_000_000, 8_000_000, (M, D, N),
                                     dtype=np.int32)
                wscale = (g.random((D, N)).astype(np.float32) * 0.06 + 2**-12)
                ascale = (g.random(M).astype(np.float32) * 0.06 + 2**-12)
                out = np.zeros((M, N), np.float32)
                fn(partial.ctypes.data, wscale.ctypes.data, ascale.ctypes.data,
                   out.ctypes.data, M, N, D)
                ref = fe.reference_fp32_ops(partial, wscale, ascale)
                self.assertTrue(np.array_equal(out, ref),
                                f"{tag}_{corpus} not bit-exact")


if __name__ == "__main__":
    unittest.main()
