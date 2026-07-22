"""A-Q4.1a host structural tests + v73 audits for the int4 PATH_SLOW bridge.

Host-only: no board, no numeric silicon judgement (Worker-B's authority). What is
proved here is that the compiler-device artifact A ships is the RIGHT artifact:

* the device adapter validates + marshals only -- no nibble decode / correction /
  dot / vrmpy of its own -- and hpk_checks the Q4 layout (id 2);
* the structured spec fails loud on every illegal shape / layout / length;
* the build identity is content-derived, shape-agnostic, one Q4-slow id for all
  three shapes, and DISTINCT from the two q8 partial ids and the epilogue id;
* the correction is applied IN the kernel: the emitted slow kernel is
  full-element bit-exact vs Worker-B's canonical golden partial (A binds B's
  inputs, does not self-build) -- so out0 is the corrected LOGICAL int32 partial;
* a fresh v73 build is a real DSP6 ELF, PATH_SLOW is pure integer (qf32/fp32/FMA
  = 0), and it calls no hand-written mode-11 symbol;
* the FAST precompile audit shows the in-register nibble unpack (vand/vlsr) + the
  vsub correction, still pure integer (this is an AUDIT; B freezes the counts).
"""

from __future__ import annotations

import ctypes
import io
import json
import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from helion._compiler.qualcomm import q4_partial_device as qpd
from helion._compiler.qualcomm import q4_partial_jit as jit

HERE = Path(__file__).resolve().parent
MD = HERE / "qualcomm_aq41a_manifests"
SHAPES = {"S0": (1, 64, 256), "S1": (1, 128, 512), "S2": (4, 128, 512)}
CASES = ["S0_coord", "S0_extreme", "S1_coord", "S1_extreme",
         "S2_coord", "S2_extreme"]
CASE_SHAPE = {"S0_coord": (1, 64, 256), "S0_extreme": (1, 64, 256),
              "S1_coord": (1, 128, 512), "S1_extreme": (1, 128, 512),
              "S2_coord": (4, 128, 512), "S2_extreme": (4, 128, 512)}
_SDK = os.environ.get("HEXAGON_SDK_ROOT")
B_COMMIT = "dfd5156a"  # Worker-B's frozen int4 ruler (read-only)

Q4_SLOW_BUILD_ID = "d2e31b54a5176705df3e07bc3043a144"


def _b_golden_available() -> bool:
    r = subprocess.run(["git", "cat-file", "-e", f"{B_COMMIT}^{{commit}}"],
                       cwd=HERE, capture_output=True)
    return r.returncode == 0


def _load_b_golden(case: str):
    raw = subprocess.run(
        ["git", "show",
         f"{B_COMMIT}:test/gapb_groundtruth/q4_golden/{case}.npz"],
        cwd=HERE, capture_output=True, check=True).stdout
    return np.load(io.BytesIO(raw))


class TestAdapterHasNoArithmetic(unittest.TestCase):
    def test_adapter_is_marshalling_only(self):
        spec = qpd.q4_partial_spec("_hexkl_q4_partial_x", 1, 128, 512, "slow")
        code = re.sub(r"/\*.*?\*/", "", qpd.adapter_cpp(spec), flags=re.S)
        for tok in ("vrmpy", "vand", "vlsr", "vsub", " += ", "acc", "Q6_",
                    "0x0F", "for ("):
            self.assertNotIn(tok, code, f"adapter contains compute token {tok!r}")
        self.assertIn("hpk_check(", code)
        self.assertIn("_hexkl_q4_partial_x(in0", code)

    def test_adapter_uses_q4_layout_and_unsigned_weight(self):
        spec = qpd.q4_partial_spec("_hexkl_q4_partial_x", 1, 128, 512, "slow")
        ad = qpd.adapter_cpp(spec)
        self.assertIn("HPK_LAYOUT_HELION_Q4X4X2_KBLOCK_V1", ad)
        # the int4 divergence: unsigned nibble weight operand
        self.assertIn("const unsigned char*", ad)
        self.assertEqual(spec.layout_id, 2)


class TestSpecRejectionMatrix(unittest.TestCase):
    def test_k_not_multiple_of_256_is_refused(self):
        with self.assertRaises(ValueError):
            qpd.q4_partial_spec("s", 1, 64, 300, "slow")

    def test_n_not_multiple_of_64_is_refused(self):
        with self.assertRaises(ValueError):
            qpd.q4_partial_spec("s", 1, 96, 256, "slow")

    def test_nonpositive_dims_refused(self):
        for m, n, k in ((0, 64, 256), (1, 0, 256), (1, 64, 0)):
            with self.assertRaises(ValueError):
                qpd.q4_partial_spec("s", m, n, k, "slow")

    def test_emitter_refuses_illegal_shapes_at_lowering(self):
        from helion import exc as he
        from helion._compiler.qualcomm.c_ast_walker import _emit_q4_partial_region_c
        with self.assertRaises(he.BackendUnsupported):
            _emit_q4_partial_region_c("_x", 1, 64, 300, "slow")
        with self.assertRaises(he.BackendUnsupported):
            _emit_q4_partial_region_c("_x", 1, 96, 256, "slow")


class TestSpecShapeBinding(unittest.TestCase):
    def test_build_canonical_excludes_shape(self):
        s = qpd.q4_partial_spec("s", 4, 128, 512, "slow")
        bc = json.loads(s.build_canonical())
        for k in ("m", "n", "k", "d", "M", "N", "K", "D"):
            self.assertNotIn(k, bc)
        self.assertEqual(bc["shape_binding"], "runtime")
        self.assertEqual(bc["layout_id"], 2)

    def test_shapes_share_a_build_hash_but_full_differs(self):
        s0 = qpd.q4_partial_spec("s", 1, 64, 256, "slow")
        s2 = qpd.q4_partial_spec("s", 4, 128, 512, "slow")
        self.assertEqual(s0.build_sha256(), s2.build_sha256())
        self.assertNotEqual(s0.full_canonical(), s2.full_canonical())

    def test_lowering_path_is_in_the_key(self):
        s = qpd.q4_partial_spec("s", 1, 128, 512, "slow")
        f = qpd.q4_partial_spec("s", 1, 128, 512, "fast")
        self.assertIn("lowering_path", json.loads(s.build_canonical()))
        self.assertNotEqual(s.build_sha256(), f.build_sha256())


class TestBuildIdentity(unittest.TestCase):
    def test_ir_canonical_states_the_correction_contract(self):
        ir = json.loads(jit._ir_canonical("_hexkl_q4_partial_x"))
        self.assertEqual(ir["correction"], "minus_8_times_actsum_per_m_d")
        self.assertEqual(ir["correction_owner"], "partial_kernel")
        self.assertTrue(ir["partial_is_logical_int32"])
        self.assertFalse(ir["blob_sumw_consumed"])
        self.assertFalse(ir["float"])

    @unittest.skipUnless(_SDK, "no SDK")
    def test_six_hashes_present_and_distinct(self):
        d = jit.build_descriptor(1, 128, 512, "slow")
        self.assertEqual(sorted(d["hashes"]),
                         ["adapter", "artifact", "generated_source", "ir",
                          "kernel", "spec"])
        self.assertEqual(len(set(d["hashes"].values())), 6)

    @unittest.skipUnless(_SDK, "no SDK")
    def test_shape_agnostic_one_slow_id(self):
        ids = {s: jit.build_descriptor(*SHAPES[s], "slow")["build_id"]
               for s in SHAPES}
        self.assertEqual(set(ids.values()), {Q4_SLOW_BUILD_ID})

    @unittest.skipUnless(_SDK, "no SDK")
    def test_distinct_from_q8_and_epilogue_ids(self):
        bid = jit.build_descriptor(1, 128, 512, "slow")["build_id"]
        self.assertNotIn(bid, (jit.Q8_PARTIAL_SLOW_BUILD_ID,
                               jit.Q8_PARTIAL_FAST_BUILD_ID,
                               jit.EPILOGUE_BUILD_ID))

    @unittest.skipUnless(_SDK, "no SDK")
    def test_build_id_is_deterministic(self):
        a = jit.build_descriptor(1, 128, 512, "slow")["build_id"]
        b = jit.build_descriptor(1, 128, 512, "slow")["build_id"]
        self.assertEqual(a, b)


class TestHostBitExactVsWorkerBCanonical(unittest.TestCase):
    """A-side host self-check (NOT the silicon authority): the emitted slow kernel
    reproduces Worker-B's canonical golden int32 [M,D,N] partial for all six cases
    -- proving the in-kernel nibble decode + -8*actsum correction is exact. A binds
    B's canonical inputs (read-only from the pinned commit); it self-builds none."""

    @unittest.skipUnless(_SDK, "no SDK")
    def test_bit_exact_all_six_cases(self):
        if not _b_golden_available():
            self.skipTest(f"Worker-B commit {B_COMMIT} not in the object store")
        compute = jit.capture_partial_source(1, 512, 128, path="slow")
        sym = re.search(r"int (_hexkl_q4_partial_\w+)\(", compute).group(1)
        tmp = Path(tempfile.mkdtemp())
        (tmp / "k.cpp").write_text(
            "#define HEX_OK 0\n#define HEX_KSTAT_PARTIAL_RANGE 245\n"
            'extern "C" {\n' + compute + "\n}\n")
        subprocess.run(["g++", "-O2", "-std=c++17", "-ffp-contract=off",
                        "-shared", "-fPIC", str(tmp / "k.cpp"),
                        "-o", str(tmp / "k.so")], check=True)
        fn = getattr(ctypes.CDLL(str(tmp / "k.so")), sym)
        fn.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3
        for case in CASES:
            m, n, k = CASE_SHAPE[case]
            d = k // 256
            z = _load_b_golden(case)
            act = np.ascontiguousarray(z["act"].astype(np.uint8))
            body = np.ascontiguousarray(z["w_packed"].astype(np.uint8))
            golden = z["partial"].astype(np.int32)
            out = np.zeros((m, d, n), np.int32)
            fn(act.ctypes.data, body.ctypes.data, out.ctypes.data, m, k, n)
            self.assertTrue(np.array_equal(out, golden),
                            f"{case}: emitted slow kernel != B canonical partial")


class TestV73SlowCrossCompileAudit(unittest.TestCase):
    """A real fresh v73 build of PATH_SLOW: DSP6 ELF, pure integer, no mode-11."""

    def _fresh_disasm(self, path: str):
        import sys
        sys.path.insert(0, str(HERE))
        import qualcomm_m5b_judge as judge

        from helion._compiler.qualcomm.device import hexagon_cross as hx
        from helion._compiler.qualcomm.device_jit import HelionDeviceJitRunner

        d = jit.build_descriptor(1, 128, 512, path)
        runner = HelionDeviceJitRunner(workdir=Path(tempfile.mkdtemp()))
        try:
            b = runner.build_q4_partial(d["compute_source"], 1, 128, 512, path)
            machine = hx.assert_hexagon_elf(b.so_path)
            text = judge.entry_disassembly(b.so_path, Path(_SDK), d["symbol"])
        finally:
            runner.close()
        asm = "\n".join(
            mm.group(1) for ln in text.splitlines()
            if (mm := re.match(
                r"^\s*[0-9a-f]+:\t[0-9a-f ]+\t[0-9a-f]{8}\s*(.*)$", ln))).lower()
        c = lambda p: len(re.findall(p, asm))  # noqa: E731
        counts = {"vrmpy": c(r"vrmpy"), "vand": c(r"vand"), "vlsr": c(r"vlsr"),
                  "vsub": c(r"vsub"), "vmem": c(r"vmemu?"),
                  "qf32": c(r"qf32"), "sfmpy": c(r"sfmpy"), "fma": c(r"\w*fma\w*"),
                  "call": c(r"callr?"),
                  "handwritten": c(r"q4_partial_slow") + c(r"q4_partial_hvx")}
        return machine, counts, d["build_id"]

    @unittest.skipUnless(_SDK, "no SDK")
    def test_slow_is_dsp6_pure_integer_no_mode11(self):
        machine, counts, bid = self._fresh_disasm("slow")
        self.assertIn("DSP6", machine)
        self.assertEqual(bid, Q4_SLOW_BUILD_ID)
        for k in ("vrmpy", "vand", "vlsr", "vsub", "vmem", "qf32", "sfmpy",
                  "fma", "handwritten"):
            self.assertEqual(counts[k], 0, f"slow should have no {k}, got {counts}")
        # matches the committed audit
        want = json.loads((MD / "q4_slow_disasm.json").read_text())["counts"]
        for k, v in want.items():
            if k in counts:
                self.assertEqual(counts[k], v, f"slow {k} drifted from audit")

    @unittest.skipUnless(_SDK, "no SDK")
    def test_fast_precompile_audit_nibble_unpack_and_correction(self):
        machine, counts, _ = self._fresh_disasm("fast")
        self.assertIn("DSP6", machine)
        for k in ("vrmpy", "vand", "vlsr", "vsub", "vmem"):
            self.assertGreater(counts[k], 0, f"fast should show {k}, got {counts}")
        for k in ("qf32", "sfmpy", "fma", "call", "handwritten"):
            self.assertEqual(counts[k], 0, f"fast should have no {k}, got {counts}")


if __name__ == "__main__":
    unittest.main()
