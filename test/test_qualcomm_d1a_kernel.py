"""The D1a-2 diagnostic twin: only what makes it DIFFER from production.

Since D2.1 the body comes from ``fused.scalar_epi_kernel_fn``, the generator
production mode 18 uses; the lease discipline is therefore asserted once, in
test_qualcomm_mode18.py, against the production emission. What is left here is
the delta: the fault-injection parameter, the three injection sites, and the
fact that injecting them changes nothing inside the dot, the scratch derivation
or the epilogue.

The diagnostic registers no mode. It rides mode 17's selector and picks the
kernel per call from ``eps``, so A, C and the device scalar gold share one build
and one session. Mode 17's text is read, never modified.
"""

from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from helion._compiler.qualcomm import fused

import qualcomm_d1a_fused_c as d1a


def _strip_comments(src: str) -> str:
    return re.sub(r"/\*.*?\*/", "", src, flags=re.S)


class TestDerivation(unittest.TestCase):
    def test_the_integer_dot_is_mode_17s_verbatim(self):
        shipped = fused.KERNEL_C[fused.KERNEL_C.index("int fused_hvx("):]
        dot = shipped[shipped.index("                const unsigned char* ar ="):
                      shipped.index("                /* convert + scale")]
        self.assertIn(dot, d1a.vtcm_kernel_fn())

    def test_both_kernels_live_in_one_translation_unit(self):
        src = d1a.kernel_c()
        self.assertIn("int fused_hvx(", src)
        self.assertIn("int fused_hvx_vtcm(", src)
        # A's text is fused.KERNEL_C, included whole and unmodified
        self.assertIn(fused.KERNEL_C, src)

    def test_the_adapter_selects_the_variant_per_call(self):
        a = d1a.adapter_c()
        # >= : eps == VARIANT_C runs clean, VARIANT_C + f injects fault f
        self.assertIn(f"if ((int)eps >= {d1a.VARIANT_C})", a)
        self.assertIn(f"if ((int)eps == {d1a.VARIANT_S})", a)
        self.assertIn("return fused_hvx(", a)
        self.assertIn("return fused_hvx_vtcm(", a)
        self.assertIn("return fused_scalar(", a)

    def test_mode_17_source_is_not_modified(self):
        """The diagnostic reads the shipped text; it must not rewrite it."""
        before = fused.KERNEL_C
        d1a.kernel_c()
        self.assertEqual(fused.KERNEL_C, before)
        self.assertEqual(d1a.MODE, fused.MODE_Q4_FUSED_U8_F32_V1)


class TestDiagnosticDelta(unittest.TestCase):
    """The injection is additive, and confined to where it is declared to be."""

    def setUp(self):
        self.prod = _strip_comments(fused.scalar_epi_kernel_fn())
        self.diag = _strip_comments(d1a.vtcm_kernel_fn())

    def test_production_has_no_fault_parameter_or_injection(self):
        self.assertNotIn("int fault", self.prod)
        self.assertNotIn("fault ==", self.prod)

    def test_the_diagnostic_adds_exactly_the_three_injection_sites(self):
        self.assertIn("int* counters, int fault)", self.diag)
        for f in (d1a.FAULT_RELEASE_AND_FAIL, d1a.FAULT_CANARY_LO,
                  d1a.FAULT_CANARY_HI):
            self.assertIn(f"fault == {f}", self.diag)

    def test_the_dot_is_identical_in_both(self):
        a = self.prod[self.prod.index("const unsigned char* ar ="):
                      self.prod.index("*(HVX_UVector*)(scr")]
        b = self.diag[self.diag.index("const unsigned char* ar ="):
                      self.diag.index("*(HVX_UVector*)(scr")]
        self.assertEqual(a, b)

    def test_the_scratch_derivation_is_identical_in_both(self):
        key = "unsigned char* a128 = (unsigned char*)"
        a = self.prod[self.prod.index(key):self.prod.index("if (counters) {")]
        b = self.diag[self.diag.index(key):self.diag.index("if (counters) {")]
        self.assertEqual(a, b)

    def test_the_epilogue_is_identical_in_both(self):
        key = "for (int j = 0; j < 64; ++j) {"
        a = self.prod[self.prod.index(key):]
        b = self.diag[self.diag.index(key):]
        self.assertEqual(a, b)

    def test_the_injected_failure_path_still_releases(self):
        inject = self.diag[self.diag.index("if (fault == 1)"):]
        self.assertIn("helion_vtcm_release(&lease);",
                      inject[:inject.index("return")])


if __name__ == "__main__":
    unittest.main()
