"""M5-D1 host-side tests for the scalar float epilogue and the numerics gate."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

from helion._compiler.qualcomm import f32_epilogue as ep
from helion._compiler.qualcomm import numerics_status as ns
from helion._compiler.qualcomm import pack_format as pf
from helion._compiler.qualcomm.device import abi

sys.path.insert(0, str(Path(__file__).parent))

import qualcomm_m5d_judge as judge  # noqa: E402
from test_qualcomm_q8_partial import _strip_c_comments  # noqa: E402


def _corpus(m=4, d=8, n=64, seed=7):
    rng = np.random.default_rng(seed)
    p = rng.integers(-500_000, 500_000, (m, d, n)).astype(np.int32)
    p[:, 0, :] = 8_000_000
    p[:, 1:, :] = rng.integers(1, 40, (m, d - 1, n))
    ws = (np.abs(rng.standard_normal((d, n))).astype(np.float32) * np.float32(1e-3)
          + np.float32(1e-7))
    a = np.abs(rng.standard_normal(m).astype(np.float32)) + np.float32(0.5)
    return p, ws, a


class TestOperationOrder(unittest.TestCase):
    def test_reference_matches_a_literal_scalar_loop(self):
        p, ws, a = _corpus(m=2, d=4, n=8)
        got = ep.reference_fp32_ops(p, ws, a)
        for mm in range(2):
            for nn in (0, 7):
                acc = np.float32(0.0)
                for dd in range(4):
                    term = np.float32(p[mm, dd, nn]) * np.float32(ws[dd, nn])
                    acc = np.float32(acc + term)
                self.assertEqual(np.float32(got[mm, nn]).view(np.uint32),
                                 np.float32(acc * a[mm]).view(np.uint32))

    def test_activation_scale_applied_once_after_the_sum(self):
        """Applying it per term is a DIFFERENT function -- more roundings."""
        p, ws, a = _corpus()
        self.assertFalse(np.array_equal(ep.reference_fp32_ops(p, ws, a),
                                        judge.wrong_ascale_in_loop(p, ws, a)))

    def test_d_order_is_part_of_the_contract(self):
        p, ws, a = _corpus()
        self.assertFalse(np.array_equal(ep.reference_fp32_ops(p, ws, a),
                                        judge.wrong_d_reverse(p, ws, a)))

    def test_kernel_source_matches_the_frozen_order(self):
        code = _strip_c_comments(ep.KERNEL_SCALAR_C)
        self.assertIn("for (int d = 0; d < D; ++d)", code)  # ascending
        self.assertIn("float p = (float)partial[(m * D + d) * N + n];", code)
        self.assertIn("float term = p * wscale[d * N + n];", code)
        self.assertIn("acc = acc + term;", code)
        self.assertIn("float o = acc * ascale[m];", code)
        # the multiply and add are separate statements, so -ffp-contract=off has
        # something to preserve; an FMA would be one rounding, not two
        self.assertNotIn("acc += p *", code)
        self.assertNotIn("fma", code.lower())

    def test_kernel_reads_only_the_scale_section(self):
        adapter = ep.adapter_c(ep.MODE_Q8_PARTIAL_EPILOGUE_F32_V1)
        self.assertIn("mp.scale_off", adapter)
        self.assertNotIn("mp.packed_off", adapter)
        self.assertNotIn("mp.sumw_off", adapter)


class TestScaleContract(unittest.TestCase):
    def test_plus_zero_is_legal(self):
        self.assertIsNone(ep.scale_violation(np.array([0.0], np.float32)))

    def test_minus_zero_is_refused(self):
        """``-0.0 < 0`` is FALSE, so a comparison would admit it and silently
        negate a column. The check must look at the sign BIT."""
        neg_zero = np.array([-0.0], np.float32)
        self.assertFalse(bool((neg_zero < 0).any()))  # the trap, made explicit
        self.assertEqual(ep.scale_violation(neg_zero), ep.HEX_KSTAT_SCALE_NEGATIVE)

    def test_negative_nan_inf_refused(self):
        for v, code in ((-1.5, ep.HEX_KSTAT_SCALE_NEGATIVE),
                        (np.nan, ep.HEX_KSTAT_SCALE_NOT_FINITE),
                        (np.inf, ep.HEX_KSTAT_SCALE_NOT_FINITE),
                        (-np.inf, ep.HEX_KSTAT_SCALE_NOT_FINITE)):
            self.assertEqual(ep.scale_violation(np.array([v], np.float32)), code)

    def test_device_check_uses_the_sign_bit_too(self):
        code = _strip_c_comments(ep.KERNEL_SCALAR_C)
        self.assertIn("u & 0x80000000u", code)
        self.assertIn("0x7F800000u", code)
        self.assertNotIn("f < 0.0f", code)

    def test_scales_are_validated_before_any_arithmetic(self):
        code = _strip_c_comments(ep.KERNEL_SCALAR_C)
        body = code.split("int f32_epilogue_scalar", 1)[1]
        self.assertLess(body.index("hepi_scale_ok"), body.index("float acc = 0.0f;"))


class TestStatusCodes(unittest.TestCase):
    def test_in_kernel_band_and_disjoint(self):
        for rc in ep.EPILOGUE_STATUS_NAMES:
            self.assertEqual(abi.rc_band(rc), "kernel_status")
        self.assertFalse(set(ep.EPILOGUE_STATUS_NAMES) & set(pf.BLOB_STATUS_NAMES))
        self.assertFalse(set(ep.EPILOGUE_STATUS_NAMES) & set(pf.MODE_STATUS_NAMES))

    def test_modes_are_distinct_and_each_binds_one_layout(self):
        self.assertNotEqual(ep.MODE_Q8_PARTIAL_EPILOGUE_F32_V1,
                            ep.MODE_Q4_PARTIAL_EPILOGUE_F32_V1)
        self.assertIn("HPK_LAYOUT_HELION_Q8X4X2_KBLOCK_V1",
                      ep.adapter_c(ep.MODE_Q8_PARTIAL_EPILOGUE_F32_V1))
        self.assertIn("HPK_LAYOUT_HELION_Q4X4X2_KBLOCK_V1",
                      ep.adapter_c(ep.MODE_Q4_PARTIAL_EPILOGUE_F32_V1))

    def test_generated_header_has_not_drifted(self):
        p = Path(ep.__file__).parent / "device/helion_f32_epilogue.h"
        self.assertEqual(p.read_text(), ep.render_c_header())


class TestNumericsGate(unittest.TestCase):
    def test_qf32_epilogue_is_not_production_ready(self):
        self.assertFalse(ns.is_production_ready(ns.QF32_EPILOGUE_UNVALIDATED))
        with self.assertRaises(ns.NumericsNotValidated):
            ns.assert_production_ready(ns.QF32_EPILOGUE_UNVALIDATED, "hvx dequant")

    def test_scalar_ieee_validated_is(self):
        self.assertTrue(ns.is_production_ready(ns.SCALAR_IEEE_VALIDATED))
        ns.assert_production_ready(ns.SCALAR_IEEE_VALIDATED)

    def test_integer_paths_are(self):
        self.assertTrue(ns.is_production_ready(ns.INTEGER_EXACT))

    def test_unknown_is_not(self):
        self.assertFalse(ns.is_production_ready(ns.UNKNOWN))

    def test_unknown_status_string_fails_loud(self):
        with self.assertRaises(KeyError):
            ns.is_production_ready("probably_fine")

    def test_allow_list_not_deny_list(self):
        """A status added later must not be production-ready by default."""
        self.assertTrue(ns.PRODUCTION_READY_STATUSES <= set(ns.ALL_STATUSES))
        self.assertNotIn(ns.QF32_EPILOGUE_UNVALIDATED, ns.PRODUCTION_READY_STATUSES)

    def test_the_contradiction_is_recorded(self):
        doc = (Path(ep.__file__).parent / "device/NUMERICS.md").read_text()
        self.assertIn("qf32_epilogue_unvalidated", doc)
        self.assertIn("2^-24", doc)
        self.assertIn("matmul_region_codegen.py", doc)

    def test_build_manifest_can_carry_the_status(self):
        from helion._compiler.qualcomm.device import hexagon_cross as hx
        import inspect
        self.assertIn("numerics_status",
                      inspect.signature(hx.cross_compile_skel).parameters)


class TestControlsAreFalsifiable(unittest.TestCase):
    def test_precondition_passes_on_the_designed_corpus(self):
        p, ws, a = _corpus()
        counts = judge.assert_controls_are_falsifiable(p, ws, a)
        self.assertEqual(set(counts), {"d_reverse", "ascale_in_loop", "wscale_index"})
        for name, c in counts.items():
            self.assertGreater(c, 0, name)

    def test_precondition_FAILS_on_a_degenerate_corpus(self):
        """D=1 makes d_reverse a no-op -- the check must say so, not pass."""
        p, ws, a = _corpus(d=1)
        with self.assertRaises(AssertionError):
            judge.assert_controls_are_falsifiable(p, ws, a)

    def test_every_control_actually_mutated_the_source(self):
        for name, _why, src in judge.NEGATIVE_CONTROLS:
            self.assertNotEqual(src, ep.KERNEL_SCALAR_C, name)


class TestAccuracyHelpers(unittest.TestCase):
    def test_ulp_diff_basics(self):
        a = np.array([1.0], np.float32)
        b = np.nextafter(a, np.float32(2.0))
        self.assertEqual(int(ep.ulp_diff(a, b)[0]), 1)
        self.assertEqual(int(ep.ulp_diff(a, a)[0]), 0)

    def test_ulp_diff_across_zero(self):
        a = np.array([-0.0], np.float32)
        b = np.array([0.0], np.float32)
        self.assertEqual(int(ep.ulp_diff(a, b)[0]), 0)

    def test_fp32_reference_is_close_to_fp64(self):
        p, ws, a = _corpus()
        t = ep.accuracy_table(ep.reference_fp32_ops(p, ws, a),
                              ep.reference_fp64(p, ws, a))
        self.assertLess(t["max_rel"], 1e-5)
        self.assertEqual(t["nan"] + t["inf"], 0)


if __name__ == "__main__":
    unittest.main()
