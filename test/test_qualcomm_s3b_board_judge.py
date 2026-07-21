"""Guards on the S3-B board judge. Host only, no board, no model download.

B1's first run failed a numeric gate that compared two recursive states which
had legitimately parted at the prefill. The fix was to split the question in
two, and the danger in a split is that one half quietly disappears: a token gate
with no numeric gate cannot see a step computed wrongly whose argmax survives,
and a numeric gate with no token gate cannot see a trajectory that drifts into a
different sentence. These tests fail if either half goes missing, and if the
shadow audit is ever allowed to feed the real trajectory.
"""

from __future__ import annotations

import ast
import inspect
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def _load():
    import qualcomm_s3b_board as b
    return b


class TestBothHalvesOfJ2bExist(unittest.TestCase):
    def setUp(self):
        try:
            self.b = _load()
        except ImportError as e:                      # pragma: no cover
            self.skipTest(f"driver not importable: {e}")
        self.src = inspect.getsource(self.b.main)

    def test_the_trajectory_token_gate_is_present_and_checks_both_references(self):
        self.assertIn("J2b-trajectory", self.src)
        self.assertIn('hv["res"].tokens[i] == host["res"].tokens[i]', self.src)
        self.assertIn("== ao_run.tokens[i]", self.src,
                      "the torchao reference must be in the same conjunction")

    def test_the_shadow_top1_gate_cannot_be_deleted(self):
        self.assertIn("J2b-shadow top-1 == host", self.src)
        self.assertIn('int(sh["logits"].argmax()) == host["res"].tokens[i]',
                      self.src)

    def test_the_shadow_envelope_covers_all_48_and_counts_them(self):
        """A sampled envelope would let 36 projections go unjudged."""
        self.assertIn("exactly 48/48 HVX projection envelopes", self.src)
        self.assertIn("len(env) == 48", self.src)
        self.assertIn('len({e["name"] for e in env}) == 48', self.src,
                      "48 results from 12 modules must not count as 48")
        self.assertIn("watch = [n for n, _ in mods]", self.src,
                      "the watch list must be every projection, not a sample")
        self.assertIn("s3a.local_envelope(", self.src,
                      "the envelope must go through S3-A's one-input judge")

    def test_a_missing_envelope_result_fails_the_check(self):
        """The 48/48 conjunction is exercised, not merely present."""
        env = [{"name": f"p{i}", "passes": True, "max_ratio": 1e-4}
               for i in range(48)]

        def verdict(e):
            return (len(e) == 48 and len({x["name"] for x in e}) == 48
                    and all(x["passes"] for x in e))

        self.assertTrue(verdict(env))
        self.assertFalse(verdict(env[:47]))
        dup = env[:47] + [dict(env[0])]
        self.assertFalse(verdict(dup))
        bad = [dict(x) for x in env]
        bad[13]["passes"] = False
        self.assertFalse(verdict(bad))

    def test_no_whole_model_m1_number_is_ever_a_boolean(self):
        """The rule that cost three board rounds to establish.

        Every ``check(...)`` in the run is scanned: none of them may take its
        verdict from a whole-model M=1 ``normalized_verdict`` result. Those
        results have to reach the report through a ``*_reported_not_gated`` key.
        """
        tree = ast.parse(inspect.getsource(self.b.main).lstrip())
        gated_names = set()
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == "check"):
                continue
            for arg in node.args[2:3]:
                for sub in ast.walk(arg):
                    if isinstance(sub, ast.Subscript) and isinstance(
                            sub.slice, ast.Constant):
                        gated_names.add(str(sub.slice.value))
        for banned in ("rel_rms", "corr", "max_abs"):
            self.assertNotIn(
                banned, gated_names,
                f"a decode-step gate read {banned!r} from a whole-model "
                f"verdict; that comparison cannot distinguish a wrong "
                f"projection from a quantization boundary crossing")

    def test_the_decode_numbers_are_carried_as_reported_keys(self):
        self.assertIn("shadow_final_hidden_reported_not_gated"
                      .replace("final_hidden", "{what}"),
                      self.src.replace('f"shadow_{what}_reported_not_gated"',
                                       "shadow_{what}_reported_not_gated"))
        self.assertIn("J2b-shadow diag", self.src)

    def test_the_prefill_aggregate_gate_is_untouched(self):
        self.assertIn("B1.0 HVX {what} normalized gate", self.src)
        self.assertIn("_per_row", self.src)
        self.assertIn("rows_over_gate", self.src)

    def test_the_diagnostic_is_not_gated(self):
        self.assertIn("J2b_diagnostic_not_gated", self.src)
        self.assertIn('v["gated"] = False', self.src)
        self.assertIn("reported, not a gate", self.src)

    def test_the_failed_numbers_are_kept_in_the_source(self):
        """Both red numbers are why the contract changed. They stay visible."""
        full = Path(self.b.__file__).read_text()
        self.assertIn("6.511e-02", full)
        self.assertIn("8.544e-02", full)
        self.assertIn("2.257e-02", full, "the Q8 per-row outlier stays too")

    def test_the_amplification_is_not_called_random(self):
        full = Path(self.b.__file__).read_text().lower()
        self.assertIn("deterministic", full)
        for word in ("at random", "randomly", "by luck", "coin flip"):
            self.assertNotIn(word, full,
                             "input-sensitive boundary crossing is "
                             "deterministic, and calling it random would "
                             "misdescribe a reproducible effect")


class TestTheShadowCannotFeedTheTrajectory(unittest.TestCase):
    def setUp(self):
        try:
            self.b = _load()
        except ImportError as e:                      # pragma: no cover
            self.skipTest(f"driver not importable: {e}")

    def test_the_audit_call_deep_copies_the_cache_it_is_given(self):
        src = inspect.getsource(self.b.shadow_step)
        self.assertIn("copy.deepcopy(host_cache)", src)

    def test_the_audit_call_returns_no_cache(self):
        """What it does not return, a later step cannot consume."""
        src = inspect.getsource(self.b.shadow_step)
        tree = ast.parse(src.lstrip())
        returns = [n for n in ast.walk(tree) if isinstance(n, ast.Return)]
        self.assertTrue(returns)
        for r in returns:
            self.assertNotIn("past_key_values", ast.dump(r))
            self.assertNotIn("cache", ast.dump(r).lower())

    def test_the_run_asserts_host_state_was_not_disturbed(self):
        self.assertIn("shadow audit did not disturb host's cache",
                      inspect.getsource(self.b.main))

    def test_the_trajectory_never_receives_an_injected_cache(self):
        src = inspect.getsource(self.b.run_capturing)
        self.assertNotIn("past_key_values=", src,
                         "the real trajectory must build its own cache")


class TestRpcAccountingStaysSeparate(unittest.TestCase):
    def setUp(self):
        try:
            self.b = _load()
        except ImportError as e:                      # pragma: no cover
            self.skipTest(f"driver not importable: {e}")
        self.src = inspect.getsource(self.b.main)

    def test_generation_and_audit_rpcs_are_counted_apart(self):
        self.assertIn("real generation: 48 RPC", self.src)
        self.assertIn("shadow audit is its own 48 RPC", self.src)
        self.assertIn("shadow_rpc_total", self.src)
        self.assertIn("real_generation_total", self.src)

    def test_the_report_says_audit_traffic_is_not_generation_cost(self):
        flat = " ".join(self.src.split())
        self.assertIn("audit traffic and are never", flat)
        self.assertIn("counted as generation cost", flat)


class TestBitExactnessIsBitExact(unittest.TestCase):
    def setUp(self):
        try:
            self.b = _load()
        except ImportError as e:                      # pragma: no cover
            self.skipTest(f"driver not importable: {e}")

    def test_no_tolerance_creeps_into_a_bitwise_check(self):
        src = Path(self.b.__file__).read_text()
        for banned in ("allclose", "atol=", "rtol=", "isclose"):
            self.assertNotIn(banned, src,
                             "scalar/fast_fake identity is bit-exact or it is "
                             "not identity")

    def test_kv_equality_uses_torch_equal(self):
        src = inspect.getsource(self.b.kv_equal)
        self.assertIn("torch.equal", src)

    def test_kv_shape_check_is_exact(self):
        import torch
        kv = [(torch.zeros(1, 12, 5, 64), torch.zeros(1, 12, 5, 64))
              for _ in range(12)]
        self.assertTrue(self.b.kv_shapes_ok(kv, 5))
        self.assertFalse(self.b.kv_shapes_ok(kv, 6))
        self.assertFalse(self.b.kv_shapes_ok(kv[:11], 5))
        self.assertTrue(self.b.kv_finite(kv))
        bad = [(torch.full((1, 12, 5, 64), float("nan")), kv[0][1])] + kv[1:]
        self.assertFalse(self.b.kv_finite(bad))

    def test_kv_equal_detects_a_single_changed_element(self):
        import torch
        a = [(torch.zeros(1, 12, 2, 64), torch.zeros(1, 12, 2, 64))
             for _ in range(12)]
        b = [(k.clone(), v.clone()) for k, v in a]
        self.assertTrue(self.b.kv_equal(a, b))
        b[7][0][0, 3, 1, 5] = 1e-9
        self.assertFalse(self.b.kv_equal(a, b))


class TestNoNewNumericConstants(unittest.TestCase):
    def setUp(self):
        try:
            self.b = _load()
        except ImportError as e:                      # pragma: no cover
            self.skipTest(f"driver not importable: {e}")

    def test_every_gate_is_imported_from_the_host_driver(self):
        import qualcomm_s3b_host as s3b
        self.assertEqual(self.b.GATE_REL_RMS, s3b.GATE_REL_RMS)
        self.assertEqual(self.b.GATE_CORR, s3b.GATE_CORR)
        self.assertEqual(self.b.GATE_MAX_ABS_RTOL, s3b.GATE_MAX_ABS_RTOL)
        self.assertEqual(self.b.GATE_MAX_ABS_ATOL, s3b.GATE_MAX_ABS_ATOL)
        self.assertEqual(self.b.GATE_REL_RMS, 2e-2)

    def test_the_source_defines_no_threshold_of_its_own(self):
        src = Path(self.b.__file__).read_text()
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Assign):
                continue
            if not isinstance(node.value, ast.Constant):
                continue
            if isinstance(node.value.value, float):
                names = [t.id for t in node.targets if isinstance(t, ast.Name)]
                self.assertFalse(
                    names,
                    f"a float constant {names} in the board driver is a "
                    f"threshold that did not come from S3-A")

    def test_the_gate_helper_uses_all_four_clauses(self):
        src = inspect.getsource(self.b.normalized_verdict)
        for clause in ("GATE_REL_RMS", "GATE_CORR", "GATE_MAX_ABS_RTOL",
                       "GATE_MAX_ABS_ATOL", "isfinite"):
            self.assertIn(clause, src)


class TestAcceptanceScopeIsBounded(unittest.TestCase):
    def setUp(self):
        try:
            self.b = _load()
        except ImportError as e:                      # pragma: no cover
            self.skipTest(f"driver not importable: {e}")

    def test_b1_declares_what_each_gate_proves(self):
        """The three claims, verbatim, where the report and the reader see them."""
        full = Path(self.b.__file__).read_text()
        flat = " ".join(full.split())
        self.assertIn("meets the v73 numerical contract under the same input",
                      flat)
        self.assertIn("functionally identical to both CPU references", full)
        self.assertIn("quantization-boundary sensitivity", full)
        rep = inspect.getsource(self.b.main)
        self.assertIn("what_each_proves", rep)
        self.assertIn("local envelope proves the HVX projection", rep)

    def test_the_board_estimate_never_moves_t(self):
        src = inspect.getsource(self.b.main)
        self.assertIn("T fixed at 16", src)
        self.assertIn("NOT adjusted by this estimate", src)


if __name__ == "__main__":
    unittest.main()
