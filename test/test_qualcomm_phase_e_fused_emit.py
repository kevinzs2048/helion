"""Phase E-A0: guard the Q8 fused projection emitter + device descriptor.

Smoke tests for the new emitter/device modules. Confirms:
- emit returns valid C (no syntax placeholder left)
- descriptor builds without error and produces distinct build ID
- build ID differs from Phase D partial `e654b0cc…` and epilogue `1bad9fa3…`
- adapter slices in2 into zp and ascale correctly (text inspection)
- kernel signature matches emit (6 ptr args: act, wp, sumw, zp, wscale, ascale, out + 3 ints)

Does NOT run on-device (that's E-B0's executor after schema handoff). This test is
torch-free and board-free, checking the emitter contract only.
"""

from __future__ import annotations

import unittest

from helion._compiler.qualcomm import q8_fused_projection_device as fd
from helion._compiler.qualcomm import q8_fused_projection_emit as fe


class TestQ8FusedProjectionEmit(unittest.TestCase):
    def test_emit_returns_valid_c_identifier_symbol(self):
        src = fe.emit_q8_fused_projection_slow_c("_hexkl_q8_fused_projection_slow")
        self.assertIn("extern \"C\" int _hexkl_q8_fused_projection_slow(", src)
        self.assertIn("const unsigned char* act", src)
        self.assertIn("const signed char* wp", src)
        self.assertIn("const int* sumw", src)
        self.assertIn("const int* zp", src)
        self.assertIn("const float* wscale", src)
        self.assertIn("const float* ascale", src)
        self.assertIn("float* out", src)
        self.assertIn("int M, int K, int N", src)

    def test_emit_preserves_phase_d_frozen_semantics(self):
        src = fe.emit_q8_fused_projection_slow_c("test_sym")
        # +0.0f init, D ascending, separate mul/add, ascale once
        self.assertIn("float acc = 0.0f;", src)
        self.assertIn("for (int d = 0; d < D; ++d)", src)
        self.assertIn("float term = partial_f32 * wscale", src)
        self.assertIn("acc = acc + term;", src)
        self.assertIn("out[m * N + n] = acc * ascale[m];", src)
        # zp correction present
        self.assertIn("partial_i64 -= z * (long long)sumw", src)
        # range check before int32 narrow
        self.assertIn("if (partial_i64 > 2147483647LL", src)
        self.assertIn("return HEX_KSTAT_PARTIAL_RANGE;", src)

    def test_descriptor_builds_without_error(self):
        desc = fd.build_descriptor(m=1, n=3072, k=768)
        self.assertEqual(desc["M"], 1)
        self.assertEqual(desc["N"], 3072)
        self.assertEqual(desc["K"], 768)
        self.assertEqual(desc["D"], 3)
        self.assertEqual(desc["path"], "slow")
        self.assertIn("build_id", desc)
        self.assertIn("symbol", desc)
        self.assertEqual(desc["symbol"], "_hexkl_q8_fused_projection_slow")

    def test_build_id_distinct_from_phase_d_partial_and_epilogue(self):
        desc = fd.build_descriptor(m=1, n=3072, k=768)
        build_id = desc["build_id"]
        # Phase D partial build ID (D-A1)
        self.assertNotEqual(build_id, "807eb63c631baf2ca3ab32ebc3daa2e4")
        # Phase D epilogue build ID (Gap B)
        self.assertNotEqual(build_id, "1bad9fa393cb3975518b883bdeae6a6e")
        # must be 32 hex chars
        self.assertEqual(len(build_id), 32)
        self.assertTrue(all(c in "0123456789abcdef" for c in build_id))

    def test_adapter_slices_in2_into_zp_and_ascale(self):
        spec = fd.q8_fused_projection_spec("test_fused", m=2, n=64, k=256)
        adapter = fd.adapter_cpp(spec)
        # in2Len check: M*8 (M int32s + M float32s)
        self.assertIn("if (in2Len != M * 8)", adapter)
        self.assertIn("return HEX_KSTAT_ZP_ASCALE_LEN;", adapter)
        # slice in2
        self.assertIn("const int* zp = (const int*)(const void*)in2;", adapter)
        self.assertIn("const float* ascale = (const float*)(const void*)(in2 + M * 4);",
                      adapter)
        # validate both wscale and ascale
        self.assertIn("_helion_check_scales((const float*)(const void*)(in1 + mp.scale_off)",
                      adapter)
        self.assertIn("_helion_check_scales(ascale, M);", adapter)

    def test_spec_canonical_includes_arithmetic_order(self):
        spec = fd.q8_fused_projection_spec("test_fused", m=1, n=768, k=768)
        canonical = spec.build_canonical()
        self.assertIn('"arithmetic_order"', canonical)
        self.assertIn('"ascale_m * sum_d_ascending', canonical)
        self.assertIn('"correction"', canonical)
        self.assertIn('"minus_zp_u8_times_sumw', canonical)
        self.assertIn('"ffp_contract": "off"', canonical)
        self.assertIn('"mode": 512', canonical)

    def test_kernel_cpp_includes_both_partial_and_epilogue_headers(self):
        src = fe.emit_q8_fused_projection_slow_c("test_sym")
        kcpp = fd.kernel_cpp(src)
        self.assertIn('#include "helion_q8_partial.h"', kcpp)
        self.assertIn('#include "helion_f32_epilogue.h"', kcpp)
        self.assertIn('extern "C" {', kcpp)

    def test_m28_prefill_shape_accepted(self):
        desc = fd.build_descriptor(m=28, n=3072, k=768)
        self.assertEqual(desc["M"], 28)
        self.assertEqual(desc["N"], 3072)
        self.assertEqual(desc["K"], 768)
        self.assertIn("build_id", desc)


if __name__ == "__main__":
    unittest.main()
