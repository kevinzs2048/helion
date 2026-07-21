"""The D1a-2 diagnostic kernel: what it must be before any board sees it.

The kernel is derived from ``fused.KERNEL_C`` by rewriting one region, so the
integer dot cannot drift from mode 17's -- asserted here rather than intended.
The rest is lifetime discipline that a board run can only observe indirectly:
one acquire, a release on every exit, and no scratch array left on the stack.

Diagnostic build only: no mode is registered and mode 17's own text is untouched
(``fused.KERNEL_C`` is read, never modified), which is also checked.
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
        self.assertIn(f"if ((int)eps == {d1a.VARIANT_C})", a)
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


class TestLeaseDiscipline(unittest.TestCase):
    def setUp(self):
        self.fn = _strip_comments(d1a.vtcm_kernel_fn())

    def test_exactly_one_acquire(self):
        self.assertEqual(self.fn.count("helion_vtcm_acquire("), 1)

    def test_every_exit_after_the_acquire_releases_exactly_once(self):
        body = self.fn[self.fn.index("helion_vtcm_acquire("):]
        for m in re.finditer(r"return [^;]+;", body):
            stmt = m.group(0)
            if "helion_vtcm_acquire" in stmt:
                continue
            if stmt == "return vrc;":
                # the acquire's OWN failure: the helper unwinds its own stages
                # before returning, so there is nothing here left to release
                continue
            before = body[:m.start()]
            self.assertIn("helion_vtcm_release(&lease);", before[-200:],
                          f"exit without release: {stmt}")
        # three exits: numeric overflow, canary, success
        self.assertEqual(body.count("helion_vtcm_release(&lease);"), 3)

    def test_the_acquire_happens_after_the_scale_validation(self):
        """An invalid blob must never take a lease it then has to release."""
        self.assertLess(self.fn.index("hepi_scale_ok("),
                        self.fn.index("helion_vtcm_acquire("))

    def test_no_scratch_array_on_the_stack(self):
        self.assertNotIn("int scr[", self.fn)
        self.assertIn("int* scr;", self.fn)
        self.assertIn("(((unsigned long)lease.base + 127ul) & ~127ul)", self.fn)

    def test_the_lease_is_a_local(self):
        self.assertIn("    helion_vtcm_lease lease;", self.fn)
        # `static` is allowed on the canary helper FUNCTIONS (linkage), never on
        # an object: the kernel body must not declare any file-scope state.
        kernel = self.fn[self.fn.index("int fused_hvx_vtcm("):]
        self.assertNotIn("static", kernel)
        for ln in self.fn[:self.fn.index("int fused_hvx_vtcm(")].splitlines():
            if ln.startswith("static"):
                self.assertTrue(ln.rstrip().endswith("{"), f"static object: {ln!r}")

    def test_canaries_bracket_the_scratch_and_are_checked_per_tile(self):
        self.assertIn("canary_lo = (unsigned int*)a128;", self.fn)
        self.assertIn("canary_hi = (unsigned int*)((unsigned char*)scr", self.fn)
        # the check sits after the lane loop, inside the tile loop
        tile_end = self.fn.index("if (!hfu_canary_ok(canary_lo)")
        lane_loop = self.fn.index("for (int j = 0; j < 64; ++j) {\n"
                                  "                const int n = nt * 64 + j;")
        self.assertLess(lane_loop, tile_end)

    def test_the_three_sizes_are_distinct_quantities(self):
        self.assertIn("partial_bytes = (unsigned int)D * 64u * 4u;", self.fn)
        self.assertIn("scratch_bytes = (partial_bytes + 127u) & ~127u;", self.fn)
        self.assertIn("scratch_bytes + 2u * HFU_CANARY_BYTES + 128u", self.fn)
        # the peak counter carries the partial ONLY -- not alignment, not canaries
        self.assertIn("counters[8] = (int)partial_bytes;", self.fn)

    def test_counter_names_cover_every_slot(self):
        self.assertEqual(len(d1a.CN_NAMES), d1a.CN_SLOTS)
        for name in ("partial_vtcm_peak_bytes", "vtcm_requested_bytes",
                     "vtcm_granted_bytes", "vtcm_acquires", "vtcm_releases",
                     "canary_checks", "vtcm_base_addr", "scratch_addr"):
            self.assertIn(name, d1a.CN_NAMES)

    def test_epilogue_has_no_qf32_and_no_fma(self):
        epi = self.fn[self.fn.index("for (int j = 0; j < 64; ++j) {"):]
        self.assertNotIn("qf32", epi)
        self.assertNotIn("fma", epi)
        self.assertIn("float term = p * wscale[(long)d * N + n];", epi)
        self.assertIn("acc = acc + term;", epi)


if __name__ == "__main__":
    unittest.main()
