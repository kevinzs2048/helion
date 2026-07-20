"""M4.4: the judge's comparison policies, unit-testable without a device.

The board runs live in ``qualcomm_m44_judge`` and are exercised by the M4.4
harness; what is pinned here is the DECISION LOGIC -- that ``bit_exact`` really
rejects a single differing byte, that the fp32 v73 envelope accepts qf32-sized
error but still rejects a real mistake, and that the envelope constants cannot
be widened silently.
"""

from __future__ import annotations

import struct
import sys
import unittest
from pathlib import Path

# The judge harness is a TEST FIXTURE and deliberately does not live in the
# helion package -- its buggy kernels must never be importable by production
# code. Adding this directory to the path is what makes it importable here.
sys.path.insert(0, str(Path(__file__).parent))

from qualcomm_m44_judge import BIT_EXACT
from qualcomm_m44_judge import FP32_ABS_TERM
from qualcomm_m44_judge import FP32_MAX_ULP
from qualcomm_m44_judge import FP32_REL_TERM
from qualcomm_m44_judge import FP32_V73_QF32
from qualcomm_m44_judge import ANCHOR_MAX_ULP_OBSERVED
from qualcomm_m44_judge import ANCHOR_NUMEL
from qualcomm_m44_judge import compare
from qualcomm_m44_judge import fp32_anchor
from qualcomm_m44_judge import fp32_corpus
from qualcomm_m44_judge import u8_corpus
from qualcomm_m44_judge import vector_split


def _f32(vals):
    return struct.pack(f"<{len(vals)}f", *vals)


def _cmp(a, b, dtype, policy, n):
    return compare(a, b, n, dtype, policy, "slow", "fast", "bid", "rid", 0, 0)


class TestPolicyConstants(unittest.TestCase):
    def test_envelope_is_the_declared_one(self):
        # pinned so a rerun cannot quietly widen the bound it failed against
        self.assertEqual(FP32_MAX_ULP, 64)
        self.assertEqual(FP32_ABS_TERM, 5e-7)
        self.assertEqual(FP32_REL_TERM, 5e-6)


class TestBitExact(unittest.TestCase):
    def test_identical_passes(self):
        a, b = u8_corpus(256)
        self.assertTrue(_cmp(a, a, "uint8", BIT_EXACT, 256).ok)
        self.assertFalse(_cmp(a, b, "uint8", BIT_EXACT, 256).ok)

    def test_single_byte_flip_is_located(self):
        a, _ = u8_corpus(256)
        b = bytearray(a)
        b[128] ^= 0x01
        r = _cmp(a, bytes(b), "uint8", BIT_EXACT, 256)
        self.assertFalse(r.ok)
        self.assertEqual(r.first_fail, 128)
        self.assertEqual(r.mismatches, 1)
        self.assertEqual(r.a_bits, a[128:129].hex())

    def test_fp32_one_ulp_fails_bit_exact(self):
        # under bit_exact even 1 ULP is a failure -- that is the point of the
        # separate fp32 policy existing at all
        a = _f32([1.0])
        b = struct.pack("<i", struct.unpack("<i", a)[0] + 1)
        self.assertFalse(_cmp(a, b, "fp32", BIT_EXACT, 1).ok)


class TestFp32Envelope(unittest.TestCase):
    def test_one_ulp_passes_envelope(self):
        a = _f32([1.0])
        b = struct.pack("<i", struct.unpack("<i", a)[0] + 1)
        r = _cmp(a, b, "fp32", FP32_V73_QF32, 1)
        self.assertTrue(r.ok)
        self.assertEqual(r.max_ulp, 1)
        self.assertEqual(r.mismatches, 1)  # bit-level difference IS reported

    def test_beyond_ulp_bound_fails(self):
        a = _f32([1.0])
        b = struct.pack("<i", struct.unpack("<i", a)[0] + FP32_MAX_ULP + 1)
        self.assertFalse(_cmp(a, b, "fp32", FP32_V73_QF32, 1).ok)

    def test_gross_error_fails_even_within_ulp_count(self):
        # skipping an add is not a rounding difference; the abs/rel term catches
        # it even where a ULP count alone might look tolerable
        r = _cmp(_f32([3.0]), _f32([1.0]), "fp32", FP32_V73_QF32, 1)
        self.assertFalse(r.ok)
        self.assertEqual(r.first_fail, 0)

    def test_new_nonfinite_fails(self):
        r = _cmp(_f32([1.0]), _f32([float("inf")]), "fp32", FP32_V73_QF32, 1)
        self.assertFalse(r.ok)
        self.assertEqual(r.new_nonfinite, 1)

    def test_report_states_its_policy(self):
        a, _ = u8_corpus(4)
        self.assertEqual(_cmp(a, a, "uint8", BIT_EXACT, 4).policy, BIT_EXACT)
        z = _f32([0.0])
        self.assertEqual(_cmp(z, z, "fp32", FP32_V73_QF32, 1).policy, FP32_V73_QF32)


class TestAnchor(unittest.TestCase):
    """The worst qf32 sample is stored verbatim, not regenerated from a seed."""

    def test_anchor_is_stored_not_regenerated(self):
        a, b = fp32_anchor()
        self.assertEqual(len(a), ANCHOR_NUMEL * 4)
        self.assertEqual(len(b), ANCHOR_NUMEL * 4)

    def test_anchor_worst_case_is_inside_the_envelope(self):
        # 32 ULP observed, envelope 64: the anchor exists so a library or RNG
        # change cannot silently swap the worst case for an easier one.
        self.assertLessEqual(ANCHOR_MAX_ULP_OBSERVED, FP32_MAX_ULP)
        self.assertEqual(ANCHOR_MAX_ULP_OBSERVED, 32)


class TestCorpusAndSplit(unittest.TestCase):
    def test_corpus_is_finite_and_in_scope(self):
        import math

        a, b = fp32_corpus(129)
        for x, y in zip(a, b, strict=True):
            for v in (x, y, x + y):
                self.assertTrue(math.isfinite(v))
                # subnormals are out of scope this round
                self.assertTrue(v == 0.0 or abs(v) >= 1.1754944e-38)

    def test_corpus_reaches_the_declared_exponent_extremes(self):
        # the envelope is declared over 2^-20..2^20, so the corpus must actually
        # visit both ends -- even at small sizes
        import math

        a, b = fp32_corpus(8)
        seen = {math.floor(math.log2(abs(v))) for v in a + b if v}
        self.assertIn(20, seen)
        self.assertIn(-20, seen)

    def test_vector_split_matches_lane_counts(self):
        self.assertEqual(vector_split(129, 32), (4, 1))
        self.assertEqual(vector_split(31, 32), (0, 31))
        self.assertEqual(vector_split(257, 128), (2, 1))
        self.assertEqual(vector_split(127, 128), (0, 127))


if __name__ == "__main__":
    unittest.main()
