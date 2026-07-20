"""M5-F1.3 host-side tests: the parts of the device runner that need no board."""

from __future__ import annotations

import unittest
from pathlib import Path

from helion._compiler.qualcomm import device_runner as dr
from helion._compiler.qualcomm import fused
from helion._compiler.qualcomm import quantized_api as api
from helion._compiler.qualcomm import routing as rt

Q8 = fused.MODE_Q8_FUSED_U8_F32_V1
Q4 = fused.MODE_Q4_FUSED_U8_F32_V1


class TestBuildKeySeparatesPaths(unittest.TestCase):
    """Each board path is a different artifact and must not share a cache slot."""

    def test_slow_fast_fake_and_fast_are_three_builds(self):
        ids = {
            api.kernel_build_key(Q8, hvx=False, fast_fake=False).cache_id,
            api.kernel_build_key(Q8, hvx=False, fast_fake=True).cache_id,
            api.kernel_build_key(Q8, hvx=True, fast_fake=False).cache_id,
        }
        self.assertEqual(len(ids), 3)

    def test_q8_and_q4_never_share_any_of_them(self):
        for hvx, ff in ((False, False), (False, True), (True, False)):
            with self.subTest(hvx=hvx, fast_fake=ff):
                self.assertNotEqual(
                    api.kernel_build_key(Q8, hvx=hvx, fast_fake=ff).cache_id,
                    api.kernel_build_key(Q4, hvx=hvx, fast_fake=ff).cache_id)

    def test_key_still_carries_no_shape(self):
        f = api.kernel_build_key(Q8).__dataclass_fields__
        for banned in ("m", "n", "k", "shape"):
            self.assertNotIn(banned, f)


class TestFusedFastFakeSource(unittest.TestCase):
    def test_fast_fake_has_the_hvx_nest_and_a_scalar_body(self):
        src = fused.KERNEL_C
        self.assertIn("int fused_fast_fake", src)
        body = src.split("int fused_fast_fake", 1)[1].split("\nint ", 1)[0]
        self.assertIn("n_tiles", body)  # the HVX tile nest
        self.assertIn("for (int d = 0; d < D; ++d)", body)  # ascending d
        for vec in ("HVX_Vector", "vrmpy", "qf32"):
            self.assertNotIn(vec, body, f"fast_fake must be scalar, found {vec}")

    def test_fast_fake_applies_the_activation_scale_once(self):
        body = fused.KERNEL_C.split("int fused_fast_fake", 1)[1].split("\nint ", 1)[0]
        self.assertEqual(body.count("* ascale[m]"), 1)

    def test_adapter_binds_the_requested_variant(self):
        for hvx, ff, want in ((False, False, "fused_scalar"),
                              (True, False, "fused_hvx"),
                              (False, True, "fused_fast_fake")):
            a = fused.adapter_c(Q8, hvx=hvx, fast_fake=ff)
            self.assertIn(f"return {want}(", a)


class TestRunnerRefusesRatherThanFallingBack(unittest.TestCase):
    def test_legacy_decision_is_refused(self):
        """A route that did not select a device path must not be executed."""
        runner = dr.HexagonDeviceRunner.__new__(dr.HexagonDeviceRunner)
        d = rt.decide(rt.RouteConfig(mode=rt.Mode.AUTO), act_dtype="int8",
                      k=256, n=64, layout_id=api.LAYOUT_Q8)
        self.assertIs(d.selected_path, rt.Path.LEGACY)
        with self.assertRaises(dr.DeviceRunnerError):
            dr.HexagonDeviceRunner.__call__(runner, None, None, None, d)

    def test_no_host_fallback_anywhere_in_the_runner(self):
        src = Path(dr.__file__).read_text()
        code = src.split('"""', 2)[2]  # skip the module docstring
        for banned in ("_host_reference", "execution=\"host\"", "fallback to host"):
            self.assertNotIn(banned, code)


class TestPathToVariantMapping(unittest.TestCase):
    def test_each_pinned_path_maps_to_its_own_variant(self):
        src = Path(dr.__file__).read_text()
        self.assertIn("fast_fake = decision.selected_path is rt.Path.FAST_FAKE", src)
        self.assertIn("hvx = decision.selected_path is rt.Path.FAST", src)


if __name__ == "__main__":
    unittest.main()
