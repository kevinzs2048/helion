"""M5-F0: the routing contract, including the ways it must refuse."""

from __future__ import annotations

import unittest

from helion._compiler.qualcomm import fused
from helion._compiler.qualcomm import numerics_status as ns
from helion._compiler.qualcomm import pack_format as pf
from helion._compiler.qualcomm import routing as rt

Q8 = pf.LAYOUT_HELION_Q8X4X2_KBLOCK_V1
Q4 = pf.LAYOUT_HELION_Q4X4X2_KBLOCK_V1
OK_ARGS = dict(act_dtype="uint8", k=2048, n=512, layout_id=Q8)


class TestDefaultIsUnchanged(unittest.TestCase):
    def test_default_config_routes_legacy(self):
        """A backend that silently adopts a new kernel misattributes every
        later regression."""
        d = rt.decide(rt.RouteConfig(), **OK_ARGS)
        self.assertIs(d.selected_path, rt.Path.LEGACY)
        self.assertFalse(d.is_fast)
        self.assertIn("off by default", d.reason)

    def test_default_mode_is_off_and_execution_is_host(self):
        c = rt.RouteConfig()
        self.assertIs(c.mode, rt.Mode.OFF)
        self.assertEqual(c.execution, "host")

    def test_execution_value_is_validated(self):
        with self.assertRaises(ValueError):
            rt.RouteConfig(execution="gpu")


class TestSupportedRouting(unittest.TestCase):
    def test_q8_and_q4_reach_their_own_modes(self):
        for layout, mode in ((Q8, fused.MODE_Q8_FUSED_U8_F32_V1),
                             (Q4, fused.MODE_Q4_FUSED_U8_F32_V1)):
            with self.subTest(layout=layout):
                d = rt.decide(rt.RouteConfig(mode=rt.Mode.AUTO),
                              **{**OK_ARGS, "layout_id": layout})
                self.assertIs(d.selected_path, rt.Path.FAST)
                self.assertEqual(d.mode, mode)
                self.assertEqual(d.layout_id, layout)

    def test_evidence_is_complete_enough_to_assert_on(self):
        d = rt.decide(rt.RouteConfig(mode=rt.Mode.AUTO), **OK_ARGS)
        e = d.as_evidence()
        for key in ("selected_path", "reason", "mode", "layout_id", "layout_name",
                    "numerics_status", "production_ready", "unsupported_reasons"):
            self.assertIn(key, e)
        self.assertEqual(e["layout_name"], "HELION_Q8X4X2_KBLOCK_V1")
        self.assertTrue(e["production_ready"])

    def test_all_four_shapes_route_fast(self):
        for m, k, n in ((1, 256, 64), (1, 512, 128), (4, 2048, 64), (8, 2048, 512)):
            with self.subTest(shape=(m, k, n)):
                d = rt.decide(rt.RouteConfig(mode=rt.Mode.AUTO),
                              act_dtype="uint8", k=k, n=n, layout_id=Q8)
                self.assertIs(d.selected_path, rt.Path.FAST)


class TestUnsupportedFallsBackAndSaysWhy(unittest.TestCase):
    def _auto(self, **over):
        return rt.decide(rt.RouteConfig(mode=rt.Mode.AUTO), **{**OK_ARGS, **over})

    def test_signed_activation(self):
        d = self._auto(act_dtype="int8")
        self.assertIs(d.selected_path, rt.Path.LEGACY)
        self.assertTrue(any("not uint8" in r for r in d.unsupported_reasons))

    def test_illegal_k_and_n(self):
        self.assertTrue(any("K=" in r for r in self._auto(k=384).unsupported_reasons))
        self.assertTrue(any("N=" in r for r in self._auto(n=96).unsupported_reasons))

    def test_wrong_arch(self):
        d = self._auto(arch="v75")
        self.assertTrue(any("v73" in r for r in d.unsupported_reasons))

    def test_foreign_layout(self):
        d = self._auto(layout_id=pf.LAYOUT_PROTO_Q8X4X2_NBLOCK_V1)
        self.assertTrue(any("no fused kernel" in r for r in d.unsupported_reasons))

    def test_missing_activation_scale(self):
        d = self._auto(has_activation_scale=False)
        self.assertTrue(any("activation scale" in r for r in d.unsupported_reasons))

    def test_wrong_blob_version(self):
        d = self._auto(blob_format_version=pf.PACK_FORMAT_VERSION + 1)
        self.assertTrue(any("format version" in r for r in d.unsupported_reasons))

    def test_all_reasons_are_collected_not_just_the_first(self):
        """'It fell back' is far less useful than the full list."""
        d = self._auto(act_dtype="int8", k=384, arch="v75")
        self.assertGreaterEqual(len(d.unsupported_reasons), 3)


class TestNumericsGateBlocksFast(unittest.TestCase):
    def test_unvalidated_numerics_cannot_be_selected(self):
        """However fast it is."""
        d = rt.decide(rt.RouteConfig(mode=rt.Mode.AUTO), **OK_ARGS,
                      numerics=ns.QF32_EPILOGUE_UNVALIDATED)
        self.assertIs(d.selected_path, rt.Path.LEGACY)
        self.assertTrue(any("not production-ready" in r
                            for r in d.unsupported_reasons))

    def test_unknown_numerics_cannot_be_selected(self):
        d = rt.decide(rt.RouteConfig(mode=rt.Mode.AUTO), **OK_ARGS,
                      numerics=ns.UNKNOWN)
        self.assertIs(d.selected_path, rt.Path.LEGACY)

    def test_force_fast_on_unvalidated_numerics_raises(self):
        with self.assertRaises(rt.RoutingUnsupported):
            rt.decide(rt.RouteConfig(mode=rt.Mode.FORCE_FAST), **OK_ARGS,
                      numerics=ns.QF32_EPILOGUE_UNVALIDATED)


class TestForceFastFailsLoud(unittest.TestCase):
    def test_force_fast_unsupported_raises_in_domain_unsupported(self):
        with self.assertRaises(rt.RoutingUnsupported) as cm:
            rt.decide(rt.RouteConfig(mode=rt.Mode.FORCE_FAST),
                      **{**OK_ARGS, "act_dtype": "int8"})
        self.assertIn("IN_DOMAIN_UNSUPPORTED", str(cm.exception))

    def test_force_fast_never_silently_falls_back(self):
        """Silently substituting a different kernel is how a benchmark ends up
        measuring something nobody asked for."""
        for over in ({"k": 384}, {"n": 96}, {"arch": "v75"},
                     {"layout_id": pf.LAYOUT_PROTO_Q8X4X2_NBLOCK_V1}):
            with self.subTest(over=over), self.assertRaises(rt.RoutingUnsupported):
                rt.decide(rt.RouteConfig(mode=rt.Mode.FORCE_FAST),
                          **{**OK_ARGS, **over})

    def test_force_fast_supported_gives_fast(self):
        d = rt.decide(rt.RouteConfig(mode=rt.Mode.FORCE_FAST), **OK_ARGS)
        self.assertIs(d.selected_path, rt.Path.FAST)


class TestPinnedJudgePaths(unittest.TestCase):
    def test_slow_and_fast_fake_can_be_pinned(self):
        for p in (rt.Path.SLOW, rt.Path.FAST_FAKE):
            d = rt.decide(rt.RouteConfig(path=p), **OK_ARGS)
            self.assertIs(d.selected_path, p)

    def test_pinning_still_requires_a_routable_shape(self):
        with self.assertRaises(rt.RoutingUnsupported):
            rt.decide(rt.RouteConfig(path=rt.Path.SLOW), **{**OK_ARGS, "k": 384})

    def test_pinned_paths_do_not_require_validated_numerics(self):
        """They are reference paths -- being able to run them is the point."""
        d = rt.decide(rt.RouteConfig(path=rt.Path.SLOW), **OK_ARGS,
                      numerics=ns.QF32_EPILOGUE_UNVALIDATED)
        self.assertIs(d.selected_path, rt.Path.SLOW)


class TestRoutingNegativeControls(unittest.TestCase):
    """The judge must be able to catch a lie about routing."""

    def test_fast_claimed_but_legacy_selected_is_visible(self):
        d = rt.decide(rt.RouteConfig(mode=rt.Mode.AUTO),
                      **{**OK_ARGS, "act_dtype": "int8"})
        self.assertNotEqual(d.as_evidence()["selected_path"], "fast")

    def test_evidence_never_reports_fast_without_a_mode(self):
        for cfg in (rt.RouteConfig(), rt.RouteConfig(mode=rt.Mode.AUTO)):
            for over in ({}, {"act_dtype": "int8"}):
                d = rt.decide(cfg, **{**OK_ARGS, **over})
                if d.selected_path is rt.Path.FAST:
                    self.assertIsNotNone(d.mode)
                    self.assertIsNotNone(d.layout_id)

    def test_a_path_marked_ready_without_being_ready_is_caught(self):
        """Mislabelling an unvalidated status must not open the gate."""
        with self.assertRaises(KeyError):
            ns.is_production_ready("totally_fine_trust_me")


if __name__ == "__main__":
    unittest.main()
