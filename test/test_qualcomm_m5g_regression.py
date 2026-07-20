"""M5-G final regression: the defaults, and what must NOT happen by default.

Target: QCS8550 Hexagon v73 DSP/HVX. The device parts live in
``test/qualcomm_m5g_board.py``; this file holds the claims that must hold with no
board attached, because "it works on my board" is not the property being
defended here -- "it does nothing surprising without one" is.
"""

from __future__ import annotations

import os
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

from helion._compiler.qualcomm import numerics_status as ns
from helion._compiler.qualcomm import pack_format as pf
from helion._compiler.qualcomm import quantized_api as api
from helion._compiler.qualcomm import routing as rt

sys.path.insert(0, str(Path(__file__).parent))

from qualcomm_pack_reference import coord_weight  # noqa: E402

REPO = Path(__file__).resolve().parent.parent


class TestFeatureOffTouchesNothing(unittest.TestCase):
    """Importing or defaulting must not reach the SDK, ADB or the packer."""

    def test_import_does_not_read_device_env(self):
        code = (
            "import os, sys\n"
            "seen = []\n"
            "real = os.environ.__getitem__\n"
            "class Spy(dict):\n"
            "    def __getitem__(self, k):\n"
            "        if 'HEXAGON' in k or 'ADB' in k: seen.append(k)\n"
            "        return real(k)\n"
            "os.environ = Spy(os.environ)\n"
            "import helion._compiler.qualcomm.quantized_api\n"
            "import helion._compiler.qualcomm.routing\n"
            "print('SEEN=' + ','.join(seen))\n"
        )
        r = subprocess.run([sys.executable, "-c", code], capture_output=True,
                           text=True, cwd=REPO)
        self.assertEqual(r.returncode, 0, r.stderr[-500:])
        self.assertIn("SEEN=\n", r.stdout.replace("SEEN=", "SEEN=\n", 1)
                      if "SEEN=" in r.stdout else "")
        seen = r.stdout.split("SEEN=")[1].strip()
        self.assertEqual(seen, "", f"import read device env vars: {seen}")

    def test_default_route_is_legacy_and_needs_no_device(self):
        saved = {k: os.environ.pop(k, None) for k in
                 ("HEXAGON_SDK_ROOT", "HELION_HEXAGON_ADB",
                  "HELION_HEXAGON_DEVICE", "HELION_HEXAGON_NDK")}
        try:
            d = rt.decide(rt.RouteConfig(), act_dtype="uint8", k=512, n=128,
                          layout_id=api.LAYOUT_Q8)
            self.assertIs(d.selected_path, rt.Path.LEGACY)
        finally:
            for k, v in saved.items():
                if v is not None:
                    os.environ[k] = v

    def test_host_execution_needs_no_sdk_adb_or_board(self):
        saved = {k: os.environ.pop(k, None) for k in
                 ("HEXAGON_SDK_ROOT", "HELION_HEXAGON_ADB",
                  "HELION_HEXAGON_DEVICE", "HELION_HEXAGON_NDK")}
        try:
            k, n, m = 512, 128, 2
            w = torch.from_numpy(coord_weight(k, n))
            ws = torch.ones(k // pf.K_BLOCK, n, dtype=torch.float32)
            h = api.prepare_hexagon_weight(w, ws, layout=api.LAYOUT_Q8)
            act = torch.from_numpy(
                np.random.default_rng(0).integers(0, 256, (m, k)).astype(np.uint8))
            out = api.hexagon_quantized_matmul(
                act, torch.ones(m, dtype=torch.float32), h, execution="host")
            self.assertEqual(out.dtype, torch.float32)
            self.assertTrue(out.is_contiguous())
            self.assertEqual(tuple(out.shape), (m, n))
        finally:
            for k2, v in saved.items():
                if v is not None:
                    os.environ[k2] = v


class TestReturnContract(unittest.TestCase):
    def test_contiguous_float32_m_by_n(self):
        for m, k, n in ((1, 256, 64), (4, 512, 128), (8, 2048, 512)):
            with self.subTest(shape=(m, k, n)):
                w = torch.from_numpy(coord_weight(k, n))
                ws = torch.ones(k // pf.K_BLOCK, n, dtype=torch.float32)
                h = api.prepare_hexagon_weight(w, ws, layout=api.LAYOUT_Q8)
                act = torch.from_numpy(np.random.default_rng(m).integers(
                    0, 256, (m, k)).astype(np.uint8))
                out = api.hexagon_quantized_matmul(
                    act, torch.ones(m, dtype=torch.float32), h, execution="host")
                self.assertEqual(out.dtype, torch.float32)
                self.assertTrue(out.is_contiguous())
                self.assertEqual(tuple(out.shape), (m, n))


class TestNoDeviceSkipBehaviour(unittest.TestCase):
    def test_device_tests_skip_rather_than_fail_without_the_toolchain(self):
        """The suite must degrade to skips, never to failures or an install."""
        r = subprocess.run(
            [sys.executable, "-m", "pytest", "test/test_qualcomm_large_n.py",
             "-q", "-ra"],
            capture_output=True, text=True, cwd=REPO,
            env={**os.environ, "HEXAGON_SDK_ROOT": ""})
        self.assertIn("skipped", r.stdout + r.stderr)
        self.assertNotIn("failed", (r.stdout + r.stderr).split("=====")[-1])


class TestNumericsWording(unittest.TestCase):
    def test_docs_name_the_target_precisely(self):
        """'v73' is load-bearing: the envelope does not transfer off it."""
        for doc in ("QUANTIZED_API.md",):
            p = Path(api.__file__).parent / doc
            text = p.read_text()
            self.assertIn("v73", text)
            self.assertNotIn("real NPU", text)

    def test_the_kernel_ratio_is_labelled_as_such(self):
        text = (Path(api.__file__).parent / "QUANTIZED_API.md").read_text()
        self.assertIn("device invoke kernel ratio", text)
        # and the wall clock is reported next to it, not replaced by it
        self.assertIn("wall clock", text.lower())

    def test_validated_statuses_are_v73_scoped(self):
        for s in (ns.QF32_EPILOGUE_VALIDATED_V73,
                  ns.Q8_FUSED_QF32_VALIDATED_V73,
                  ns.Q4_FUSED_QF32_VALIDATED_V73):
            self.assertIn("v73", s)
            self.assertTrue(ns.is_production_ready(s))


if __name__ == "__main__":
    unittest.main()
