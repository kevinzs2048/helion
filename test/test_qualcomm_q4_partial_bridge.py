"""int4 nibble-partial -- STEP 1 host structural tests (matmul-region + emit).

Host-only: no board, no numeric silicon judgement (Worker-B's authority), and no
build_id / manifest yet (those await the formal int4 work order + the A/B
convergence on nibble layout / signed decode / correction). What is proved here:

* the shared generator is byte-identical to the frozen mode-11 golden (so it can
  never drift, and so re-emitting it commits to no NEW nibble/decode/correction);
* the int4 partial compute kernel is emitted by the REAL matmul-region lowering
  under the q4_partial_i32 target, not a hand-written substitute;
* the out-gate is the int32 [M,D,N] gate (no D-merge), the weight operand is the
  UNSIGNED nibble pointer, and the fast path carries the in-register nibble
  unpack + correction witnesses while staying pure integer;
* the emitter fails loud on every illegal shape / path;
* the ordinary matmul still means the merged [M,N] result (target stays default).
"""

from __future__ import annotations

import inspect
import unittest

from helion._compiler.qualcomm import matmul_target as mt
from helion._compiler.qualcomm import q4_partial
from helion._compiler.qualcomm import q4_partial_emit as qpe
from helion._compiler.qualcomm import q4_partial_jit as jit


class TestSharedGeneratorMatchesModeEleven(unittest.TestCase):
    def test_slow_is_byte_identical_to_mode_11_golden(self):
        gen = qpe.partial_slow_compute_c("q4_partial_slow")
        self.assertEqual(gen, q4_partial.KERNEL_SLOW_C,
                         "the shared generator drifted from the mode-11 literal")

    def test_hvx_is_byte_identical_to_mode_11_golden(self):
        gen = qpe.partial_hvx_compute_c("q4_partial_hvx")
        self.assertEqual(gen, q4_partial.KERNEL_HVX_C,
                         "the shared generator drifted from the mode-11 literal")

    def test_a_renamed_symbol_only_changes_the_symbol(self):
        for fn, old in ((qpe.partial_slow_compute_c, "q4_partial_slow"),
                        (qpe.partial_hvx_compute_c, "q4_partial_hvx")):
            a = fn(old)
            b = fn("_hexkl_q4_partial_x")
            self.assertEqual(a.replace(old, "_hexkl_q4_partial_x"), b)

    def test_mode_11_kernel_is_unchanged(self):
        self.assertEqual(q4_partial.MODE_Q4_PARTIAL_U8_V1, 11)
        self.assertIn("q4_partial_slow", q4_partial.kernel_c("slow"))

    def test_non_identifier_symbol_is_refused(self):
        for fn in (qpe.partial_slow_compute_c, qpe.partial_hvx_compute_c):
            with self.assertRaises(ValueError):
                fn("has space")

    def test_weight_operand_is_the_unsigned_nibble_pointer(self):
        # the int4 divergence from int8 (signed char* wp) lives in the signature
        slow = qpe.partial_slow_compute_c("q4_partial_slow")
        self.assertIn("const unsigned char* wp", slow)
        self.assertEqual(qpe.PARTIAL_SLOW_SIGNATURE[1],
                         ("const unsigned char*", "wp"))


class TestRegionLoweringProvenance(unittest.TestCase):
    """The compute kernel comes from the real matmul-region lowering."""

    def test_the_carrier_is_a_real_top_level_helion_kernel(self):
        text = inspect.getsource(jit.matmul_u8_i4.fn)
        self.assertIn("torch.addmm", text)
        self.assertIn("hl.tile", text)

    def test_source_traces_to_region_lowering_symbol(self):
        for path in ("slow", "fast"):
            src = jit.capture_partial_source(1, 512, 128, path=path)
            self.assertIn("_hexkl_q4_partial_helion_matmul_u8_i4", src)
            self.assertRegex(
                src, r"int _hexkl_q4_partial_\w+\(const unsigned char\* act")

    def test_the_partial_does_not_merge_d(self):
        src = jit.capture_partial_source(1, 512, 128, path="slow")
        self.assertIn("out[(m * D + d) * N + n]", src)  # the [M,D,N] gate
        self.assertNotIn("out[mm *", src)

    def test_slow_is_pure_integer_with_nibble_decode(self):
        src = jit.capture_partial_source(1, 512, 128, path="slow")
        for float_tok in ("float", "qf32", "Q6_Vqf32", ".sf"):
            self.assertNotIn(float_tok, src)
        # scalar nibble decode, both halves
        self.assertIn(">> 4", src)
        self.assertIn("& 0x0F", src)

    def test_fast_carries_nibble_unpack_and_correction_witnesses(self):
        src = jit.capture_partial_source(1, 512, 128, path="fast")
        self.assertIn("Q6_Vw_vrmpyacc_VwVubVb", src)  # integer u8xu4 dot
        self.assertIn("Q6_V_vand_VV", src)            # low nibble, in-register
        self.assertIn("Q6_Vub_vlsr_VubR", src)        # high nibble, in-register
        self.assertIn("Q6_Vw_vsub_VwVw", src)         # -8*actsum correction
        for float_tok in ("float", "qf32", "Q6_Vqf32", ".sf"):
            self.assertNotIn(float_tok, src)


class TestEmitterRejectionMatrix(unittest.TestCase):
    def test_illegal_shapes_fail_loud_at_lowering(self):
        from helion import exc as helion_exc
        from helion._compiler.qualcomm.c_ast_walker import _emit_q4_partial_region_c
        with self.assertRaises(helion_exc.BackendUnsupported):
            _emit_q4_partial_region_c("_helion_x", 1, 64, 300, "slow")  # K%256
        with self.assertRaises(helion_exc.BackendUnsupported):
            _emit_q4_partial_region_c("_helion_x", 1, 96, 256, "slow")  # N%64

    def test_fast_fake_is_not_a_q4_partial_target(self):
        from helion import exc as helion_exc
        from helion._compiler.qualcomm.c_ast_walker import _emit_q4_partial_region_c
        with self.assertRaises(helion_exc.BackendUnsupported):
            _emit_q4_partial_region_c("_helion_x", 1, 128, 512, "fast_fake")


class TestOrdinaryMatmulSemanticsUnchanged(unittest.TestCase):
    def test_default_target_is_merged_mn(self):
        self.assertEqual(mt.matmul_target(), mt.TARGET_MERGED_MN)

    def test_q4_target_is_registered_and_scopes(self):
        self.assertIn(mt.TARGET_Q4_PARTIAL_I32, mt.VALID_TARGETS)
        with mt.matmul_target_scope(mt.TARGET_Q4_PARTIAL_I32):
            self.assertEqual(mt.matmul_target(), mt.TARGET_Q4_PARTIAL_I32)
        self.assertEqual(mt.matmul_target(), mt.TARGET_MERGED_MN)


if __name__ == "__main__":
    unittest.main()
