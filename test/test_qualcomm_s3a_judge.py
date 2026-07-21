"""Guards on the S3-A judge itself. Host only, no board.

The judge was wrong twice in a way the board could not reveal, so the contract
is asserted here instead of in a comment:

* it compared each projection's HVX output from an all-HVX forward against its
  scalar output from an all-scalar forward -- different inputs, because the
  residual stream diverges from layer 1 -- and convicted every projection of an
  error its input carried (max_ratio ~3e2 where a common input gives ~1e-3);
* the patch that was supposed to fix it silently did not apply, and was believed
  because the patch script printed "fixed" unconditionally. Two board runs then
  produced byte-identical numbers, which should have been read as "the code did
  not change" and was not.
"""

from __future__ import annotations

import inspect
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


class TestJudgeTakesOneInput(unittest.TestCase):
    def setUp(self):
        try:
            import qualcomm_s3a_board as s3a
        except ImportError as e:                      # pragma: no cover
            self.skipTest(f"driver not importable: {e}")
        self.s3a = s3a

    def test_local_envelope_takes_a_single_common_input(self):
        sig = inspect.signature(self.s3a.local_envelope)
        params = list(sig.parameters)
        self.assertIn("common_input", params,
                      "the judge must name its one input explicitly")
        for banned in ("io_scalar", "io_hvx", "io_h"):
            self.assertNotIn(banned, params,
                             f"{banned} would let two different inputs back in")

    def test_two_capture_dicts_cannot_be_passed(self):
        """The old shape must not even be callable."""
        sig = inspect.signature(self.s3a.local_envelope)
        with self.assertRaises(TypeError):
            sig.bind({"a": 1}, {"b": 2}, 1, 2)

    def test_the_source_no_longer_mentions_the_old_signature(self):
        src = Path(self.s3a.__file__).read_text()
        self.assertNotIn("local_envelope(mods, io_scalar, io_hvx", src)
        self.assertNotIn("io_h ", src)

    def test_the_judge_asserts_input_identity_and_route(self):
        src = inspect.getsource(self.s3a.local_envelope)
        self.assertIn("sha256", src, "inputs must be hashed and compared")
        self.assertIn("did not receive the same input", src)
        self.assertIn("selected_path", src, "route must be asserted, not assumed")
        self.assertIn("handle_id", src)
        self.assertIn("correction_sha256", src)

    def test_the_batch_wrapper_feeds_one_input_per_projection(self):
        src = inspect.getsource(self.s3a.local_envelope_all)
        self.assertIn("io_scalar[name][0]", src)
        self.assertNotIn("io_hvx", src)


class TestGateClassesStayDistinct(unittest.TestCase):
    def setUp(self):
        try:
            import qualcomm_s3a_board as s3a
        except ImportError as e:                      # pragma: no cover
            self.skipTest(f"driver not importable: {e}")
        self.s3a = s3a

    def test_raw_residual_and_normalized_do_not_overlap(self):
        raw = set(self.s3a.RAW_RESIDUAL)
        norm = set(self.s3a.NORMALIZED)
        self.assertTrue(raw and norm)
        self.assertFalse(raw & norm)

    def test_the_original_rel_rms_gate_is_unchanged_for_normalized(self):
        """2e-2 was fixed before the first run and must not drift."""
        self.assertEqual(self.s3a.GATE_REL_RMS, 2e-2)
        self.assertEqual(self.s3a.GATE_CORR, 0.995)
        self.assertEqual(self.s3a.GATE_MAX_ABS_RTOL, 5e-2)
        self.assertEqual(self.s3a.GATE_MAX_ABS_ATOL, 1e-4)

    def test_no_rel_rms_threshold_was_invented_for_raw_residuals(self):
        src = Path(self.s3a.__file__).read_text()
        body = src.split("RAW_RESIDUAL", 1)[1]
        for suspicious in ("3.4e-2", "3.5e-2", "4e-2", "0.04", "5e-2 rel"):
            self.assertNotIn(suspicious, body,
                             "a raw-residual rel_RMS threshold would be the "
                             "relaxation this deliberately is not")


if __name__ == "__main__":
    unittest.main()
