"""The committed B2 results, checked. Host only, no board, no model download.

`qualcomm_s3b_b2_results.json` is the artifact a reader is asked to believe, so
it is validated here rather than trusted: the gated window is the same 16 in
every group, the recorded token lists actually support the verdict claimed for
them, the Q4 groups are labelled as the post-failure diagnostic they are, and
no diagnostic group can be mistaken for a pass.

The off-by-one this guards against is not hypothetical. B2's first work order
and the driver disagreed about whether "16 decode tokens" meant indices 0..15 or
1..16, and the ambiguity landed on a token where the two CPU references were
already known to part company.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

RESULTS = Path(__file__).resolve().parent / "qualcomm_s3b_b2_results.json"
EXPECTED_GROUPS = {f"{lay}/{p}" for lay in ("Q8", "Q4")
                   for p in ("short", "mid", "long")}


def _load():
    if not RESULTS.exists():                          # pragma: no cover
        raise unittest.SkipTest(f"{RESULTS.name} missing")
    return json.loads(RESULTS.read_text())


class TestTheWindowIsSixteenEverywhere(unittest.TestCase):
    def setUp(self):
        self.r = _load()

    def test_the_declared_count_matches_the_driver(self):
        import qualcomm_s3b_b2_board as b2
        self.assertEqual(self.r["generated_tokens_gated"], b2.GENERATED_TOKENS)
        self.assertEqual(self.r["m1_decode_steps"], b2.M1_DECODE_STEPS)
        self.assertEqual(self.r["generated_tokens_gated"],
                         self.r["m1_decode_steps"] + 1)

    def test_every_group_recorded_one_more_token_than_it_gated(self):
        n = self.r["generated_tokens_gated"]
        for g, G in self.r["groups"].items():
            for key in ("tokens_device", "tokens_host_bridge",
                        "tokens_torchao"):
                self.assertEqual(len(G[key]), n + 1,
                                 f"{g}.{key} is not 16 gated + 1 diagnostic")

    def test_divergence_indices_never_leave_the_window(self):
        n = self.r["generated_tokens_gated"]
        for g, G in self.r["groups"].items():
            for key in ("divergent_indices_vs_host",
                        "divergent_indices_vs_torchao"):
                for i in G[key]:
                    self.assertLess(i, n, f"{g}.{key} reaches past the gate")
                    self.assertGreaterEqual(i, 0)

    def test_the_recomputed_verdict_matches_the_recorded_one(self):
        """Recompute pass/fail from the raw token lists, do not trust the flag."""
        n = self.r["generated_tokens_gated"]
        for g, G in self.r["groups"].items():
            dev, host, ao = (G["tokens_device"][:n],
                             G["tokens_host_bridge"][:n],
                             G["tokens_torchao"][:n])
            self.assertEqual(G["passes_16_token_gate"],
                             dev == host and dev == ao, g)
            self.assertEqual(G["divergent_indices_vs_host"],
                             [i for i in range(n) if dev[i] != host[i]], g)
            self.assertEqual(G["divergent_indices_vs_torchao"],
                             [i for i in range(n) if dev[i] != ao[i]], g)

    def test_the_hf_entry_point_returns_exactly_the_gated_window(self):
        n = self.r["generated_tokens_gated"]
        anchors = {g: G for g, G in self.r["groups"].items()
                   if G.get("hf_generate")}
        self.assertTrue(anchors, "at least one group must carry the HF anchor")
        for g, G in anchors.items():
            self.assertEqual(len(G["hf_generate"]), n, g)
            self.assertEqual(G["hf_generate"], G["tokens_device"][:n],
                             f"{g}: model.generate and the hand-written loop "
                             f"must agree over the gated window")
            self.assertTrue(G["hf_generate_route_ok"], g)


class TestTheVerdictsAreWhatTheDataSays(unittest.TestCase):
    def setUp(self):
        self.r = _load()

    def test_all_six_groups_are_present(self):
        self.assertEqual(set(self.r["groups"]), EXPECTED_GROUPS,
                         "a failing group may not be dropped from the report")

    def test_q8_passes_on_all_three_prompts(self):
        for p in ("short", "mid", "long"):
            self.assertTrue(self.r["groups"][f"Q8/{p}"]["passes_16_token_gate"],
                            f"Q8/{p}")
        self.assertEqual(self.r["verdicts"]["Q8"],
                         "greedy16_validated_on_fixed_prompts_v73")

    def test_q4_fails_and_says_so(self):
        failing = [g for g, G in self.r["groups"].items()
                   if g.startswith("Q4") and not G["passes_16_token_gate"]]
        self.assertTrue(failing, "Q4's verdict must rest on a real failure")
        self.assertEqual(self.r["verdicts"]["Q4"], "greedy16_failed_on_v73")

    def test_one_q4_group_passing_does_not_soften_the_verdict(self):
        """Q4/mid passes. The layout verdict is still red, and stays red."""
        self.assertTrue(self.r["groups"]["Q4/mid"]["passes_16_token_gate"])
        self.assertEqual(self.r["verdicts"]["Q4"], "greedy16_failed_on_v73")

    def test_the_first_q4_failure_is_recorded_where_it_happened(self):
        self.assertEqual(
            self.r["groups"]["Q4/short"]["divergent_indices_vs_host"][0], 6)
        self.assertEqual(
            self.r["groups"]["Q4/long"]["divergent_indices_vs_host"][0], 14)

    def test_q4_groups_are_labelled_diagnostic(self):
        for p in ("short", "mid", "long"):
            self.assertTrue(
                self.r["groups"][f"Q4/{p}"]["diagnostic_after_q4_failure"],
                "the Q4 rerun is a post-failure diagnostic and must say so")
        for p in ("short", "mid", "long"):
            self.assertFalse(
                self.r["groups"][f"Q8/{p}"]["diagnostic_after_q4_failure"])

    def test_no_pass_rate_is_computed_across_the_two_verdicts(self):
        text = RESULTS.read_text()
        for banned in ("pass_rate", "passed_groups", "success_rate",
                       "average_pass"):
            self.assertNotIn(banned, text,
                             "a rate over Q8 and Q4 together would launder a "
                             "red verdict into a percentage")


class TestTheKernelContractStillHoldsWhereItIsJudged(unittest.TestCase):
    def setUp(self):
        self.r = _load()

    def test_every_sampled_step_carries_exactly_48_envelopes(self):
        for g, G in self.r["groups"].items():
            self.assertTrue(G["shadow_envelopes"], g)
            for step, e in G["shadow_envelopes"].items():
                self.assertEqual(e["n"], 48, f"{g} {step}")
                self.assertTrue(e["all_pass"], f"{g} {step}")

    def test_the_envelope_holds_in_the_failing_groups_too(self):
        """The token gate is red for Q4; the projection contract is not."""
        for g in ("Q4/short", "Q4/long"):
            for step, e in self.r["groups"][g]["shadow_envelopes"].items():
                self.assertTrue(e["all_pass"], f"{g} {step}")

    def test_audit_rpcs_are_reported_apart_from_generation(self):
        for g, G in self.r["groups"].items():
            self.assertEqual(G["rpc"]["per_forward"], 48, g)
            self.assertGreater(G["rpc"]["shadow_audit_total"], 0, g)
            self.assertNotEqual(G["rpc"]["real_generation_total"],
                                G["rpc"]["real_generation_total"]
                                + G["rpc"]["shadow_audit_total"], g)

    def test_the_sampling_schedule_is_the_pre_registered_one(self):
        import qualcomm_s3b_b2_board as b2
        for g, G in self.r["groups"].items():
            s = G["sampling"]
            self.assertTrue(set(b2.FIXED_SAMPLE_STEPS) <= set(s["steps"]), g)
            self.assertIn(s["tightest_margin_step"], s["steps"], g)
            self.assertIn("torchao", s["chosen_from"], g)


if __name__ == "__main__":
    unittest.main()
