"""Guards on the S3-B B2 judge. Host only, no board, no model download.

B2's first work order and this driver disagreed about what "16 decode tokens"
counts, and the ambiguity landed exactly on a token where B0 had measured the
two CPU references parting company. An off-by-one there would have moved a
model-level verdict, so the counting is pinned here rather than in prose:

    model.generate(max_new_tokens=16) -> token indices 0..15
    index 0 comes from the prefill logits, the other 15 from M=1 decodes

and one further forward is run for diagnosis only. These tests fail if the
gated window drifts, if the diagnostic token is ever gated, or if the
diagnostic-after-failure mode can turn a red verdict green.
"""

from __future__ import annotations

import ast
import inspect
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def _load():
    import qualcomm_s3b_b2_board as b2
    return b2


class TestTheCountIsPinned(unittest.TestCase):
    def setUp(self):
        try:
            self.b2 = _load()
        except ImportError as e:                      # pragma: no cover
            self.skipTest(f"driver not importable: {e}")

    def test_generated_tokens_and_decode_steps_agree(self):
        self.assertEqual(self.b2.GENERATED_TOKENS, 16)
        self.assertEqual(self.b2.M1_DECODE_STEPS, 15)
        self.assertEqual(self.b2.GENERATED_TOKENS,
                         self.b2.M1_DECODE_STEPS + 1)

    def test_the_window_is_b0s_pre_registered_one(self):
        import qualcomm_s3b_host as s3b
        self.assertEqual(self.b2.GENERATED_TOKENS, s3b.GATE_FIRST_N)

    def test_one_forward_beyond_the_gate_is_run_and_is_diagnostic(self):
        self.assertEqual(self.b2.DIAGNOSTIC_EXTRA_FORWARDS, 1)
        self.assertEqual(self.b2.N_FORWARDS,
                         self.b2.GENERATED_TOKENS
                         + self.b2.DIAGNOSTIC_EXTRA_FORWARDS)
        src = inspect.getsource(self.b2.main)
        self.assertIn("index16_diagnostic_only", src)
        self.assertIn("never enters a verdict", src)

    def test_the_hf_call_uses_exactly_the_gated_count(self):
        src = inspect.getsource(self.b2.main)
        self.assertIn("max_new_tokens=GENERATED_TOKENS", src,
                      "model.generate must ask for the gated constant, never a "
                      "literal that can drift from it")
        self.assertIn("new == hv[\"res\"].tokens[:GENERATED_TOKENS]", src,
                      "and its output must be compared over the same window")
        self.assertIn("do_sample=False", src)
        self.assertIn("use_cache=True", src)


class TestNoOffByOneInTheReportedSlices(unittest.TestCase):
    """The slice that decides the verdict must be the same length everywhere."""

    def setUp(self):
        try:
            self.b2 = _load()
        except ImportError as e:                      # pragma: no cover
            self.skipTest(f"driver not importable: {e}")
        self.src = inspect.getsource(self.b2.main)

    def test_every_gated_slice_is_the_same_expression(self):
        tree = ast.parse(self.src.lstrip())
        found = 0
        for node in ast.walk(tree):
            # only slices taken OF a token list: x.tokens[:N]
            if not (isinstance(node, ast.Subscript)
                    and isinstance(node.slice, ast.Slice)
                    and node.slice.upper is not None
                    and isinstance(node.value, ast.Attribute)
                    and node.value.attr == "tokens"):
                continue
            found += 1
            self.assertIn("GENERATED_TOKENS", ast.dump(node.slice.upper),
                          "a gated token slice must name the constant, never a "
                          "literal that can drift from it")
        self.assertGreaterEqual(found, 3, "the three witnesses must be sliced")

    def test_the_three_token_lists_are_compared_over_one_window(self):
        self.assertIn("dev16 = hv[\"res\"].tokens[:GENERATED_TOKENS]", self.src)
        self.assertIn("host16 = host[\"res\"].tokens[:GENERATED_TOKENS]",
                      self.src)
        self.assertIn("ao16 = ao_run.tokens[:GENERATED_TOKENS]", self.src)
        self.assertIn("dev16 == host16", self.src)
        self.assertIn("dev16 == ao16", self.src)

    def test_slicing_behaviour_is_what_the_names_claim(self):
        """A concrete off-by-one check, not a source grep."""
        n = self.b2.GENERATED_TOKENS
        toks = list(range(self.b2.N_FORWARDS))
        self.assertEqual(len(toks[:n]), 16)
        self.assertEqual(toks[:n][0], 0)
        self.assertEqual(toks[:n][-1], 15)
        self.assertEqual(toks[n], 16, "index 16 must be outside the window")

    def test_divergence_lists_cover_only_the_gated_window(self):
        self.assertIn("for i in range(GENERATED_TOKENS)", self.src)


class TestDiagnosticModeCannotFlipAVerdict(unittest.TestCase):
    def setUp(self):
        try:
            self.b2 = _load()
        except ImportError as e:                      # pragma: no cover
            self.skipTest(f"driver not importable: {e}")
        self.src = inspect.getsource(self.b2.main)

    def test_failures_are_still_recorded_as_failures(self):
        """`ok` is only ever ANDed; no branch clears it."""
        tree = ast.parse(self.src.lstrip())
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for t in node.targets:
                    if isinstance(t, ast.Name) and t.id == "ok":
                        self.assertTrue(
                            isinstance(node.value, ast.Constant)
                            and node.value.value is True,
                            "ok may only be initialised, never reassigned")
            if isinstance(node, ast.AugAssign):
                if isinstance(node.target, ast.Name) and node.target.id == "ok":
                    self.assertIsInstance(node.op, ast.BitAnd)

    def test_the_mode_is_recorded_in_the_report(self):
        self.assertIn("diagnostic_after_q4_failure", self.src)
        self.assertIn("cannot flip the", self.src)

    def test_the_mode_only_suppresses_the_early_stop(self):
        """It may skip the `break`, and nothing else."""
        self.assertIn("if stopped and not diagnostic:", self.src)
        self.assertNotIn("if diagnostic:\n                    ok = True",
                         self.src)
        self.assertNotIn("stopped = None", self.src.split("stopped = None", 1)[1]
                         if self.src.count("stopped = None") > 1 else "")

    def test_all_green_requires_no_stop(self):
        self.assertIn('rep["all_green"] = bool(ok and not stopped)', self.src)


class TestSamplingStaysPreRegistered(unittest.TestCase):
    def setUp(self):
        try:
            self.b2 = _load()
        except ImportError as e:                      # pragma: no cover
            self.skipTest(f"driver not importable: {e}")

    def test_the_fixed_set_is_unchanged(self):
        self.assertEqual(self.b2.FIXED_SAMPLE_STEPS, (1, 2, 8, 16))

    def test_the_extra_sample_comes_from_the_cpu_reference_only(self):
        fn = self.b2.sample_steps
        tree = ast.parse(inspect.getsource(fn).lstrip())
        ast.get_docstring(tree.body[0])           # present, and excluded below
        tree.body[0].body = tree.body[0].body[1:]
        src = ast.unparse(tree)
        self.assertIn("torchao_run.margins", src)
        for banned in ("hv", "device", "sh["):
            self.assertNotIn(banned, src,
                             "the audit schedule must not be able to see the "
                             "device's answers")

    def test_sampling_is_deterministic_and_deduplicated(self):
        class R:
            margins = [9.0] + [1.0] * 16

        R.margins[8] = 0.01                       # tightest already in fixed set
        s = self.b2.sample_steps(R)
        self.assertEqual(s["tightest_margin_step"], 8)
        self.assertTrue(s["already_in_fixed_set"])
        self.assertEqual(s["steps"], [1, 2, 8, 16])

        R2 = type("R2", (), {"margins": [9.0] + [1.0] * 16})
        R2.margins[5] = 0.02
        s2 = self.b2.sample_steps(R2)
        self.assertEqual(s2["steps"], [1, 2, 5, 8, 16])
        self.assertFalse(s2["already_in_fixed_set"])


class TestEveryGroupIsAccountedFor(unittest.TestCase):
    def setUp(self):
        try:
            self.b2 = _load()
        except ImportError as e:                      # pragma: no cover
            self.skipTest(f"driver not importable: {e}")
        self.src = inspect.getsource(self.b2.main)

    def test_the_report_lists_expected_and_run_groups(self):
        self.assertIn('rep["groups_expected"]', self.src)
        self.assertIn('rep["groups_run"]', self.src)

    def test_rounds_carry_session_and_request_id_bounds(self):
        for key in ("req_id_start", "req_id_end", "session", "preload"):
            self.assertIn(key, self.src)

    def test_audit_rpcs_are_never_generation_cost(self):
        self.assertIn("audit RPCs are never counted as generation cost",
                      self.src)


if __name__ == "__main__":
    unittest.main()
