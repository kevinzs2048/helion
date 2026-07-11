from __future__ import annotations

import unittest

import numpy as np

from helion._compiler.qualcomm.tolerance import FP32_UNIT_ROUNDOFF
from helion._compiler.qualcomm.tolerance import dot_product_envelope
from helion._compiler.qualcomm.tolerance import within_budget
from helion._compiler.qualcomm.tolerance import within_envelope


class TestDotProductEnvelope(unittest.TestCase):
    """Per-element numerical envelope for a tiled/multithreaded quantized
    reduction: the only non-associativity is the inter-block float sum, so the
    bound is c * u * D * sum_b |s_b * P_b| (see design decision E)."""

    def test_envelope_is_c_times_u_times_depth_times_abs_partial_sum(self) -> None:
        bound = dot_product_envelope(abs_partial_sum=8.0, depth=4, c=2.0)
        self.assertAlmostEqual(bound, 2.0 * FP32_UNIT_ROUNDOFF * 4 * 8.0)

    def test_fp32_unit_roundoff_is_two_pow_minus_24(self) -> None:
        self.assertEqual(FP32_UNIT_ROUNDOFF, 2.0**-24)

    def test_zero_partial_sum_gives_zero_tolerance(self) -> None:
        # single-block / exactly-associative inputs must be bitwise (zero slack)
        self.assertEqual(dot_product_envelope(abs_partial_sum=0.0, depth=1), 0.0)


class TestHvxInstructionU(unittest.TestCase):
    """u attaches to the emitted HVX instruction (single source of truth); the
    budget assembler reads this table, so swapping an instruction moves its u
    automatically. Unknown instructions fail loudly -- no silent default u."""

    def test_qf32_add_worst_case_u_is_two_pow_minus_13(self) -> None:
        from helion._compiler.qualcomm.tolerance import hvx_instruction_u

        # v73 qf32 vector add is non-IEEE (~2^-13, magnitude-mismatch driven).
        self.assertEqual(hvx_instruction_u("Q6_Vqf32_vadd_VsfVsf"), 2.0**-13)

    def test_qf32_mul_u_is_ieee(self) -> None:
        from helion._compiler.qualcomm.tolerance import FP32_UNIT_ROUNDOFF
        from helion._compiler.qualcomm.tolerance import hvx_instruction_u

        # v73 qf32 vector multiply is IEEE-clean.
        self.assertEqual(
            hvx_instruction_u("Q6_Vqf32_vmpy_VsfVsf"), FP32_UNIT_ROUNDOFF
        )

    def test_unregistered_instruction_fails_loudly(self) -> None:
        from helion import exc
        from helion._compiler.qualcomm.tolerance import hvx_instruction_u

        with self.assertRaises(exc.BackendUnsupported):
            hvx_instruction_u("Q6_Vsf_vadd_VsfVsf")  # not on v73 / no u registered


class TestTypedInstructionError(unittest.TestCase):
    """Per-instruction error is stored TYPED (rounding vs approx) so the
    assembler sums but the attributor can say which type is tight. Folding them
    into one number reintroduces the 'points the wrong way' failure."""

    def test_total_is_sum_of_types_scaled_by_margin(self) -> None:
        from helion._compiler.qualcomm.tolerance import InstrError

        e = InstrError(rounding=1e-7, approx=3e-7, margin=2.0)
        self.assertEqual(e.total, (1e-7 + 3e-7) * 2.0)

    def test_primitive_add_is_pure_rounding_no_approx(self) -> None:
        from helion._compiler.qualcomm.tolerance import instruction_error

        e = instruction_error("Q6_Vqf32_vadd_VsfVsf")
        self.assertEqual(e.approx, 0.0)  # a rounding-only instruction
        self.assertEqual(e.rounding, 2.0**-13)

    def test_transcendental_carries_both_types_and_survives_margin(self) -> None:
        # exp poly: approximation error (poly) AND rounding (qf32 eval), stored
        # separately; the attributor can read each; total is the margined sum.
        from helion._compiler.qualcomm.tolerance import instruction_error

        e = instruction_error("HEXKL_EXP_POLY_DEG5")
        self.assertGreater(e.approx, 0.0)
        self.assertGreater(e.rounding, 0.0)
        self.assertEqual(e.margin, 2.0)  # measured-max x safety factor
        self.assertAlmostEqual(e.total, (2.28e-7 + 2.83e-7) * 2.0)

    def test_newton_refinements_are_approx_dominated_with_provenance(self) -> None:
        # Newton reciprocal / reciprocal-sqrt are approximation-refinement
        # instructions: the residual is an approx term, not rounding, and the
        # note records what the constant hangs on (step count).
        from helion._compiler.qualcomm.tolerance import instruction_error

        for name, steps in [
            ("HEXKL_RSQRT_NEWTON", "3-step"),
            ("HEXKL_RECIP_NEWTON", "3-step"),
        ]:
            e = instruction_error(name)
            self.assertEqual(e.rounding, 0.0)
            self.assertGreater(e.approx, 0.0)
            self.assertIn("Newton", e.note)
            self.assertIn(steps, e.note)


class TestEmissionRecordBudget(unittest.TestCase):
    """The budget follows the *actually emitted* instructions (scanned from the
    generated C), not an op's assumed default -- so a future instruction swap
    moves the budget with it."""

    def test_emitted_instructions_are_read_from_generated_c(self) -> None:
        from helion._compiler.qualcomm.tolerance import emitted_hvx_instructions

        csrc = (
            "HVX_Vector v = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(a, b));\n"
            "HVX_Vector w = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(a, b));\n"
        )
        self.assertEqual(
            emitted_hvx_instructions(csrc),
            ["Q6_Vqf32_vadd_VsfVsf", "Q6_Vqf32_vmpy_VsfVsf"],
        )

    def test_worst_u_is_the_dominant_emitted_instruction(self) -> None:
        from helion._compiler.qualcomm.tolerance import kernel_worst_u

        add_c = "x = Q6_Vqf32_vadd_VsfVsf(a, b);"
        mul_c = "x = Q6_Vqf32_vmpy_VsfVsf(a, b);"
        self.assertEqual(kernel_worst_u(add_c), 2.0**-13)  # add dominates
        self.assertEqual(kernel_worst_u(mul_c), 2.0**-24)  # mul is IEEE-clean


class TestWithinBudget(unittest.TestCase):
    """The raw per-element check (mechanism): |impl - oracle| <= budget. The
    budget itself is assembled by the caller per stage (strategy), so multi-term
    budgets (reduction-propagated + downstream own residual) compose here."""

    def test_within_budget_is_elementwise_absolute_bound(self) -> None:
        oracle = np.array([1.0, -2.0, 3.0])
        budget = np.array([0.5, 0.5, 0.5])
        self.assertTrue(within_budget(oracle + 0.4, oracle, budget))
        impl = oracle.copy()
        impl[1] -= 0.6
        self.assertFalse(within_budget(impl, oracle, budget))


class TestWithinEnvelope(unittest.TestCase):
    """Element-wise check that an implementation matches an fp32 oracle within
    the per-element envelope. ``abs_partial_sums`` carries sum_b |s_b*P_b| per
    element (from the oracle); the bound is per-element, data-dependent."""

    def test_small_perturbation_inside_bound_passes(self) -> None:
        oracle = np.array([1.0, -2.0, 3.0], dtype=np.float64)
        abs_partial_sums = np.array([4.0, 8.0, 16.0], dtype=np.float64)
        depth = 4
        # perturb each element by half its per-element bound -> must pass
        bound = FP32_UNIT_ROUNDOFF * depth * abs_partial_sums
        impl = oracle + 0.5 * bound
        self.assertTrue(within_envelope(impl, oracle, abs_partial_sums, depth))

    def test_one_element_over_bound_fails(self) -> None:
        oracle = np.array([1.0, -2.0, 3.0], dtype=np.float64)
        abs_partial_sums = np.array([4.0, 8.0, 16.0], dtype=np.float64)
        depth = 4
        bound = FP32_UNIT_ROUNDOFF * depth * abs_partial_sums
        impl = oracle.copy()
        impl[1] += 2.0 * bound[1]  # exceed on one element only
        self.assertFalse(within_envelope(impl, oracle, abs_partial_sums, depth))

    def test_zero_partial_sum_requires_bitwise_equality(self) -> None:
        # exactly-associative element: any nonzero deviation must fail
        oracle = np.array([5.0], dtype=np.float64)
        impl = np.array([np.nextafter(5.0, 6.0)], dtype=np.float64)
        self.assertFalse(
            within_envelope(impl, oracle, np.array([0.0]), depth=1)
        )
        self.assertTrue(
            within_envelope(oracle.copy(), oracle, np.array([0.0]), depth=1)
        )


if __name__ == "__main__":
    unittest.main()
