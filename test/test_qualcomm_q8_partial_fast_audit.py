"""A-Q8.1b Step 0: host guard tests pinning the PATH_FAST partial gap.

Read-only audit guards. They pin the CURRENT state so a later change cannot
silently (a) start emitting a region-lowered fast partial without the real
lowering, (b) drift the mode-10 HVX reference the future generator must match, or
(c) reintroduce the #include / extern "C" hazard. No board, no numerics, no
change to the PATH_SLOW assets.
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from helion import exc as helion_exc
from helion._compiler.qualcomm import matmul_region_codegen as mrc
from helion._compiler.qualcomm import q8_partial
from helion._compiler.qualcomm import q8_partial_device as qpd
from helion._compiler.qualcomm.c_ast_walker import PATH_FAST
from helion._compiler.qualcomm.c_ast_walker import _emit_q8_partial_region_c

AUDIT = Path(__file__).resolve().parent / "qualcomm_aq81b_audit"


class TestFastPartialIsAGap(unittest.TestCase):
    def test_region_lowered_fast_partial_is_not_wired(self):
        with self.assertRaises(helion_exc.BackendUnsupported) as cm:
            _emit_q8_partial_region_c("_helion_x", 1, 128, 512, PATH_FAST)
        self.assertIn("not wired", str(cm.exception))
        self.assertIn("fast", str(cm.exception))

    def test_mode_10_hvx_literal_is_not_region_lowered(self):
        # the mode-10 kernel is a fixed literal on the quantized path; it is NOT
        # produced by matmul-region lowering and must not impersonate it.
        self.assertIn("q8_partial_hvx", q8_partial.KERNEL_HVX_C)
        self.assertNotIn("_hexkl_q8_partial_", q8_partial.KERNEL_HVX_C)

    def test_region_microkernel_is_merged_mn_not_partial(self):
        mk = mrc.emit_microkernel_matmul_region_c("_hexkl_region_x", 1, 128, 512)
        # writes the merged [M,N] result, not the [M,D,N] partial
        self.assertIn("out+mm*", mk.replace(" ", ""))
        self.assertNotIn("(m * D + d) * N", mk)


class TestModeTenHvxReferenceIntact(unittest.TestCase):
    """The reference the future shared generator must be byte-identical to."""

    def test_reference_uses_vrmpy_and_is_integer(self):
        import re
        src = q8_partial.KERNEL_HVX_C
        self.assertIn("Q6_Vw_vrmpyacc_VwVubVb", src)
        # strip /* ... */ comments (which legitimately say "no float, no qf32")
        code = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
        for float_tok in ("qf32", "Q6_Vqf32", "float", ".sf"):
            self.assertNotIn(float_tok, code, f"HVX code contains {float_tok!r}")
        # int32 [M,D,N] out-gate addressing, K-blocks kept apart
        self.assertIn("(m * D + d) * N", src)

    def test_reference_reads_packed_body_by_closed_form(self):
        # same layout as slow: reads wp (packed q8x4x2 body), K-block of 256
        self.assertIn("const int D = K / 256;", q8_partial.KERNEL_HVX_C)


class TestIncludeExternCHazard(unittest.TestCase):
    """point 7: the HVX source begins with #include; the future fast kernel_cpp
    must hoist those ABOVE the extern "C" block, never wrap them inside it."""

    def test_hvx_source_has_top_level_includes(self):
        head = q8_partial.KERNEL_HVX_C.lstrip()
        self.assertTrue(head.startswith("#include"),
                        "the HVX reference leads with #include -- the hazard")
        self.assertIn("#include <hexagon_types.h>", q8_partial.KERNEL_HVX_C)

    def test_slow_kernel_cpp_wraps_in_extern_c(self):
        # slow's compute has NO includes, so wrapping it is safe today; this
        # documents WHY fast cannot reuse the same wrapping unchanged.
        slow_kernel = qpd.kernel_cpp("int _hexkl_q8_partial_x(){return 0;}")
        self.assertIn('extern "C" {', slow_kernel)

    def test_naive_wrap_would_enclose_hvx_includes(self):
        # demonstrate the defect the future emitter must avoid: wrapping the HVX
        # source directly puts <hexagon_types.h> inside extern "C".
        wrapped = qpd.kernel_cpp(q8_partial.KERNEL_HVX_C)
        externc_at = wrapped.index('extern "C" {')
        include_at = wrapped.index("#include <hexagon_types.h>",
                                   externc_at) if "#include <hexagon_types.h>" \
            in wrapped[externc_at:] else -1
        self.assertNotEqual(include_at, -1,
                            "this naive wrap encloses the HVX include -- the "
                            "future fast kernel_cpp must hoist includes out")


class TestFrozenPrecompileEvidence(unittest.TestCase):
    def test_reference_precompile_evidence_present_and_passes_gate(self):
        ev = json.loads((AUDIT / "hvx_reference_precompile.json").read_text())
        self.assertIn("REFERENCE", ev["note"])
        c = ev["disasm_counts"]
        self.assertGreater(c["vrmpy"], 0)
        self.assertEqual(c["qf32"], 0)
        self.assertEqual(c["sfadd"], 0)
        self.assertEqual(c["sfmpy"], 0)
        self.assertGreater(c["vmem"], 0)
        self.assertTrue(ev["hard_gate"]["vrmpy_gt_0"])
        self.assertTrue(ev["hard_gate"]["qf32_fp32_zero"])

    def test_reference_source_sha_matches_the_literal(self):
        import hashlib
        ev = json.loads((AUDIT / "hvx_reference_precompile.json").read_text())
        self.assertEqual(
            ev["reference_source_sha256"],
            hashlib.sha256(q8_partial.KERNEL_HVX_C.encode()).hexdigest(),
            "the frozen evidence is for a different HVX source than the current "
            "reference -- regenerate the precompile")


if __name__ == "__main__":
    unittest.main()
