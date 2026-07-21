"""Mode 18: the Q4 fidelity kernel as a production mode.

Three claims are pinned here.

**Modes 16/17 did not move.** Their generated C is asserted against literals
recorded before mode 18 existed. M5/M6/S3 acceptance is attached to those texts;
a refactor that regenerates them -- even to identical instructions -- would
detach the evidence from its subject. (Their BUILD KEY does move, because the
headers they read are now in the fingerprint. That is the D1a-1 fix, and it is
asserted too, so the change is deliberate rather than noticed later.)

**The kernel is the one D1a accepted.** Production and the D1a diagnostic come
from one generator, and the dot is the shipped mode-17 text reached by rewriting
one region.

**Mode 18 is a candidate, not a default.** Its numerics status is not
production-ready, so AUTO must never select it and FORCE must refuse it. Q4 still
routes to mode 17. Those are the gates that keep an unproven kernel from becoming
the thing that runs, and each is asserted separately -- a single "it's not
selected" test would pass for the wrong reason if the mode simply did not exist.
"""

from __future__ import annotations

import hashlib
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from helion._compiler.qualcomm import fused
from helion._compiler.qualcomm import numerics_status as ns
from helion._compiler.qualcomm import pack_format as pf
from helion._compiler.qualcomm import quantized_api as api
from helion._compiler.qualcomm import routing as rt
from helion._compiler.qualcomm.device import hexagon_cross as hx

Q8 = pf.LAYOUT_HELION_Q8X4X2_KBLOCK_V1
Q4 = pf.LAYOUT_HELION_Q4X4X2_KBLOCK_V1
M18 = fused.MODE_Q4_FUSED_U8_F32_SCALAR_EPILOGUE_V1

# Recorded at 8f5ede08, before mode 18 existed.
GOLD_KERNEL_C = "b15de7e9e930bbab97ac08706491c525352250ffb09dc4f42da6ae7055fc4039"
GOLD_SOURCE = {
    (16, "hvx"): "d99e228dbb6081fc104a83007928c6f6a2851ee01e0d75faeea498bd541f6f1a",
    (16, "scalar"): "5edfebfe81cc6e4fedbd2a79d8df2c1b802bcabf4a32fc364eed646eefc25df1",
    (16, "fake"): "dbe63dcde316f073815455dcc2b545a5c256d9f5df1cf32c6c8de85dc0145098",
    (17, "hvx"): "f32fc99a23e3917622aa3967423c0518ae5b69e0a89430f9bb540bf3648f9c80",
    (17, "scalar"): "e8ebd0cd4d491644479c867dcaa7eea4667ac8011918e39430d039a25f6ceafc",
    (17, "fake"): "9ba01f5bca619f940a61bc7da31356ad37f82fdecd553c9931dcdc0c3fe506ec",
}
VARIANTS = {"hvx": {}, "scalar": {"hvx": False}, "fake": {"fast_fake": True}}


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _strip_comments(src: str) -> str:
    return re.sub(r"/\*.*?\*/", "", src, flags=re.S)


class TestAcceptedModesDidNotMove(unittest.TestCase):
    def test_generated_c_for_16_17_is_byte_identical(self):
        self.assertEqual(_sha(fused.kernel_c()), GOLD_KERNEL_C)
        for mode in (16, 17):
            for name, kw in VARIANTS.items():
                src = fused.kernel_c(mode) + fused.adapter_c(mode, **kw)
                self.assertEqual(_sha(src), GOLD_SOURCE[(mode, name)],
                                 f"mode {mode} {name} generated C moved")

    def test_mode_18s_kernel_is_absent_from_16_17(self):
        for mode in (16, 17):
            self.assertNotIn("fused_q4_scalar_epi_vtcm", fused.kernel_c(mode))
            self.assertNotIn("helion_vtcm.h", fused.kernel_c(mode))

    def test_16_17_declare_only_the_epilogue_header(self):
        for mode in (16, 17):
            self.assertEqual(fused.support_sources(mode), [])
            self.assertEqual(fused.dependency_headers(mode),
                             ["helion_f32_epilogue.h"])


class TestBuildContract(unittest.TestCase):
    def test_the_key_carries_everything_the_order_requires(self):
        k = api.kernel_build_key(M18)
        self.assertEqual(k.mode, M18)
        self.assertEqual(k.arch, "v73")
        self.assertEqual(k.layout_id, Q4)
        # D4.1 promoted the status; the contract in the key moved with it,
        # which is what gives mode 18 a new build id for the same generated C.
        self.assertEqual(k.numerics_contract,
                         ns.Q4_FUSED_SCALAR_IEEE_VTCM_V73)
        self.assertTrue(k.flags_sha256)
        self.assertTrue(k.source_sha256)
        self.assertNotEqual(k.deps_sha256, _sha(""))

    def test_mode_17_and_18_have_different_build_ids(self):
        self.assertNotEqual(api.kernel_build_key(17).cache_id,
                            api.kernel_build_key(M18).cache_id)

    def test_editing_a_helper_file_changes_mode_18s_key(self):
        """The 'old artifact refuses to load' rule, at the key level."""
        dev = hx.device_dir()
        for name in ("helion_vtcm.c", "helion_vtcm.h", "helion_f32_epilogue.h"):
            path = dev / name
            before = api.kernel_build_key(M18).cache_id
            original = path.read_bytes()
            try:
                path.write_bytes(original + b"\n/* touched */\n")
                self.assertNotEqual(api.kernel_build_key(M18).cache_id, before,
                                    f"editing {name} did not change the key")
            finally:
                path.write_bytes(original)
            self.assertEqual(api.kernel_build_key(M18).cache_id, before)

    def test_mode_18_compiles_the_vtcm_helper(self):
        self.assertEqual(fused.support_sources(M18), ["helion_vtcm.c"])
        self.assertIn("helion_vtcm.h", fused.dependency_headers(M18))

    def test_the_packed_weight_cache_ignores_the_epilogue_choice(self):
        """Packing is keyed on blob CONTENT: choosing mode 18 must not repack."""
        import torch

        w = torch.zeros((256, 64), dtype=torch.int8)
        s = torch.ones((1, 64), dtype=torch.float32)
        h1 = api.prepare_hexagon_weight(w, s, layout=Q4)
        h2 = api.prepare_hexagon_weight(w, s, layout=Q4)
        self.assertEqual(h1.cache_id, h2.cache_id)
        # content decides, and only content: changing a weight byte repacks,
        # and nothing in the key mentions a mode or an epilogue
        w[0, 0] = 1
        self.assertNotEqual(api.prepare_hexagon_weight(w, s, layout=Q4).cache_id,
                            h1.cache_id)
        import inspect

        src = inspect.getsource(api.prepare_hexagon_weight)
        key_line = src[src.index("cache_id = _sha("):src.index(")[:32]")]
        for forbidden in ("mode", "epilogue", "MODE"):
            self.assertNotIn(forbidden, key_line)


class TestKernelShape(unittest.TestCase):
    def setUp(self):
        self.fn = _strip_comments(fused.scalar_epi_kernel_fn())

    def test_the_integer_dot_is_mode_17s_verbatim(self):
        shipped = fused.KERNEL_C[fused.KERNEL_C.index("int fused_hvx("):]
        dot = shipped[shipped.index("                const unsigned char* ar ="):
                      shipped.index("                /* convert + scale")]
        self.assertIn(dot, fused.scalar_epi_kernel_fn())

    def test_exactly_one_acquire_and_a_release_on_every_exit(self):
        self.assertEqual(self.fn.count("helion_vtcm_acquire("), 1)
        body = self.fn[self.fn.index("helion_vtcm_acquire("):]
        self.assertEqual(body.count("helion_vtcm_release(&lease);"), 3)
        for m in re.finditer(r"return [^;]+;", body):
            if m.group(0) in ("return vrc;",):
                continue  # the acquire's own failure: the helper unwound itself
            if "helion_vtcm_acquire" in m.group(0):
                continue
            self.assertIn("helion_vtcm_release(&lease);",
                          body[:m.start()][-200:],
                          f"exit without release: {m.group(0)}")

    def test_no_fallback_to_qf32_stack_or_ddr(self):
        # a VTCM failure returns the status; it does not run another kernel
        self.assertIn("if (vrc != HEX_OK) return vrc;", self.fn)
        self.assertNotIn("int scr[", self.fn)          # no stack scratch
        self.assertNotIn("fused_hvx(", self.fn)        # no qf32 kernel call
        # the N bound is a refusal, not a detour into fused_scalar
        self.assertIn("if (N > HFU_MAX_N) return HEX_KSTAT_BLOB_SHAPE_MISMATCH;",
                      self.fn)
        self.assertNotIn("return fused_scalar(", self.fn)

    def test_the_acquire_happens_after_the_scale_validation(self):
        self.assertLess(self.fn.index("hepi_scale_ok("),
                        self.fn.index("helion_vtcm_acquire("))

    def test_the_three_sizes_stay_distinct(self):
        self.assertIn("partial_bytes = (unsigned int)D * 64u * 4u;", self.fn)
        self.assertIn("scratch_bytes = (partial_bytes + 127u) & ~127u;", self.fn)
        self.assertIn("scratch_bytes + 2u * HFU_CANARY_BYTES + 128u", self.fn)
        self.assertIn("counters[8] = (int)partial_bytes;", self.fn)

    def test_epilogue_is_scalar_ieee(self):
        epi = self.fn[self.fn.index("for (int j = 0; j < 64; ++j) {"):]
        self.assertNotIn("qf32", epi)
        self.assertNotIn("fma", epi)
        self.assertIn("float term = p * wscale[(long)d * N + n];", epi)
        self.assertIn("acc = acc + term;", epi)

    def test_the_adapter_is_q4_only_and_sized_for_14_counters(self):
        a = fused.adapter_c(M18, with_counters=True)
        self.assertIn("HPK_LAYOUT_HELION_Q4X4X2_KBLOCK_V1", a)
        self.assertNotIn("HPK_LAYOUT_HELION_Q8X4X2_KBLOCK_V1", a)
        self.assertIn(f"out0Len != M * N * 4 + {14 * 4}", a)
        self.assertIn("return fused_q4_scalar_epi_vtcm(", a)
        self.assertEqual(fused.counter_slots(M18), 14)


class TestNegativeControls(unittest.TestCase):
    """Each gate must fire on its OWN reason, not be masked by an earlier one."""

    def _decide(self, **kw):
        cfg = rt.RouteConfig(execution="device",
                             mode=kw.pop("route_mode", rt.Mode.AUTO))
        return rt.decide(cfg, act_dtype="uint8", k=kw.pop("k", 768),
                         n=kw.pop("n", 768), layout_id=kw.pop("layout_id", Q4),
                         **kw)

    def test_auto_never_selects_mode_18(self):
        """The invariant that survived promotion: AUTO does not choose it.

        Before D4.1 mode 18 was unreachable because its numerics were pending.
        Now it is production-ready and an explicit request gets it -- so the
        thing keeping it off the default path is no longer the status but the
        routing table itself, and that is what this asserts.
        """
        self.assertEqual(self._decide().mode, 17)
        self.assertEqual(self._decide(layout_id=Q8).mode, 16)
        self.assertEqual(rt.MODE_FOR_LAYOUT_EPILOGUE[(Q4, rt.Epilogue.DEFAULT)],
                         17)

    def test_default_q4_still_routes_to_mode_17(self):
        d = self._decide()
        self.assertIs(d.selected_path, rt.Path.FAST)
        self.assertEqual(d.mode, 17)

    def test_force_fast_on_mode_18_is_honoured_since_d4_1(self):
        """It used to raise on the pending status. The status is what changed."""
        d = self._decide(mode=M18, route_mode=rt.Mode.FORCE_FAST)
        self.assertIs(d.selected_path, rt.Path.FAST)
        self.assertEqual(d.mode, M18)
        self.assertTrue(d.as_evidence()["production_ready"])

    def test_a_q8_layout_is_refused_by_mode_18(self):
        with self.assertRaises(rt.RoutingUnsupported):
            self._decide(mode=M18, layout_id=Q8)
        self.assertFalse(rt.mode_accepts_layout(M18, Q8))
        self.assertTrue(rt.mode_accepts_layout(M18, Q4))

    def test_the_pending_status_stays_unusable_and_unproduced(self):
        """Kept for parsing the D2.1/D2.2/D4 reports; reachable by nothing."""
        old = ns.Q4_FUSED_SCALAR_IEEE_VTCM_V73_PENDING_MODEL
        self.assertIn(old, ns.ALL_STATUSES)
        self.assertNotIn(old, ns.PRODUCTION_READY_STATUSES)
        self.assertFalse(ns.is_production_ready(old))
        with self.assertRaises(ns.NumericsNotValidated):
            ns.assert_production_ready(old, "the historical status")
        self.assertNotIn(old, rt.NUMERICS_FOR_MODE.values())

    def test_k_beyond_the_scratch_is_refused_for_mode_18_only(self):
        big = pf.K_BLOCK * (fused.SCALAR_EPI_MAX_D + 1)
        reasons = rt.unsupported_reasons(
            act_dtype="uint8", k=big, n=768, layout_id=Q4,
            blob_format_version=pf.PACK_FORMAT_VERSION, arch="v73",
            has_activation_scale=True, numerics=ns.SCALAR_IEEE_VALIDATED,
            mode=M18)
        self.assertTrue(any("VTCM scratch rows" in r for r in reasons), reasons)
        self.assertEqual(rt.unsupported_reasons(
            act_dtype="uint8", k=big, n=768, layout_id=Q4,
            blob_format_version=pf.PACK_FORMAT_VERSION, arch="v73",
            has_activation_scale=True, mode=17), ())

    def test_n_beyond_the_column_array_is_refused_for_mode_18(self):
        reasons = rt.unsupported_reasons(
            act_dtype="uint8", k=768, n=fused.SCALAR_EPI_MAX_N + 64,
            layout_id=Q4, blob_format_version=pf.PACK_FORMAT_VERSION,
            arch="v73", has_activation_scale=True,
            numerics=ns.SCALAR_IEEE_VALIDATED, mode=M18)
        self.assertTrue(any(f"N={fused.SCALAR_EPI_MAX_N + 64}" in r
                            for r in reasons), reasons)

    def test_there_is_no_mode_19(self):
        self.assertNotIn(19, fused.MODE_LAYOUT)
        self.assertEqual(sorted(fused.MODE_LAYOUT), [16, 17, 18])


if __name__ == "__main__":
    unittest.main()
