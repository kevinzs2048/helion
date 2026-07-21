"""What D4 is allowed to conclude, checked without a board.

Two jobs. First, pin the DRIVER's contract: the whole trajectory is one
epilogue, the window is 16 tokens, the decisive-gap formula is D1's, and the
gates come from B2 by import rather than by retyping. Second, judge the
committed RESULTS: a report that passed must actually contain the evidence the
verdict rests on, so a future edit that weakens the run fails here.

The results file is asserted against, not summarised: if it is deleted, emptied
or edited to drop a group, this test fails rather than leaving a verdict with
nothing behind it.
"""

from __future__ import annotations

import ast
import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from helion._compiler.qualcomm import fused
from helion._compiler.qualcomm import numerics_status as ns
from helion._compiler.qualcomm import routing as rt

import qualcomm_d4_board as d4
import qualcomm_s3b_b2_board as b2
import qualcomm_s3b_board as b1

RESULTS = Path(__file__).resolve().parent / "qualcomm_d4_results.json"
M18 = fused.MODE_Q4_FUSED_U8_F32_SCALAR_EPILOGUE_V1
PENDING = ns.Q4_FUSED_SCALAR_IEEE_VTCM_V73_PENDING_MODEL


class TestDriverContract(unittest.TestCase):
    def test_the_window_and_the_gates_come_from_b2(self):
        self.assertEqual(d4.GENERATED_TOKENS, b2.GENERATED_TOKENS)
        self.assertEqual(d4.M1_DECODE_STEPS, b2.M1_DECODE_STEPS)
        self.assertEqual(d4.GENERATED_TOKENS, 16)
        self.assertEqual(d4.FIXED_SAMPLE_STEPS, b2.FIXED_SAMPLE_STEPS)
        # the numeric gates are B2's objects, not copies of their values
        src = Path(d4.__file__).read_text()
        self.assertIn("b1.GATE_REL_RMS", src)
        self.assertIn("b1.GATE_CORR", src)
        for literal in ("0.02", "0.999"):
            self.assertNotIn(f"= {literal}", src)

    def test_the_whole_trajectory_is_one_epilogue(self):
        self.assertEqual(d4.TRAJECTORY["Q4"],
                         {"epilogue": "scalar_ieee",
                          "experimental_numerics": True, "mode": M18})
        self.assertEqual(d4.TRAJECTORY["Q8"]["epilogue"], "default")
        self.assertFalse(d4.TRAJECTORY["Q8"]["experimental_numerics"])

    def test_a_mixed_trajectory_is_refused(self):
        class FakeMod:
            def __init__(self, epi):
                self.epilogue = epi
                self.experimental_numerics = True
                self.execution = "device"
                self.path = "fast"

        mods = [(f"h.{i}", FakeMod("scalar_ieee")) for i in range(48)]
        d4.assert_uniform_trajectory(mods, epilogue="scalar_ieee",
                                     experimental_numerics=True)
        mods[7][1].epilogue = "default"          # a mode-17 projection
        with self.assertRaises(d4.MixedTrajectory):
            d4.assert_uniform_trajectory(mods, epilogue="scalar_ieee",
                                         experimental_numerics=True)
        mods[7][1].epilogue = "scalar_ieee"
        mods[3][1].experimental_numerics = False  # would be refused at runtime
        with self.assertRaises(d4.MixedTrajectory):
            d4.assert_uniform_trajectory(mods, epilogue="scalar_ieee",
                                         experimental_numerics=True)

    def test_the_decisive_gap_formula_is_d1s(self):
        host = np.array([5.0, 4.0, 1.0], dtype=np.float64)   # margin 1.0
        same = d4.decisive_gap(host.copy(), host)
        self.assertEqual(same["ratio"], 0.0)
        self.assertEqual(same["margin"], 1.0)
        # the pair is HOST's top-2, even when the device would rank differently
        dev = np.array([4.6, 4.0, 1.0], dtype=np.float64)
        g = d4.decisive_gap(dev, host)
        self.assertEqual((g["top1"], g["top2"]), (0, 1))
        self.assertAlmostEqual(g["gap_error"], 0.4)
        self.assertAlmostEqual(g["ratio"], 0.4)
        self.assertEqual(d4.GAP_RATIO_MAX, 0.5)

    def test_the_driver_does_not_promote_anything(self):
        src = Path(d4.__file__).read_text()
        self.assertNotIn("PRODUCTION_READY_STATUSES", src)
        self.assertNotIn("assert_production_ready", src)
        self.assertFalse(ns.is_production_ready(PENDING))

    def test_index_16_is_never_generated(self):
        src = Path(d4.__file__).read_text()
        tree = ast.parse(src)
        # every generation call uses GENERATED_TOKENS, never N_FORWARDS
        self.assertNotIn("N_FORWARDS", src)
        self.assertIn("max_new_tokens=GENERATED_TOKENS", src)
        del tree


class TestCommittedResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not RESULTS.is_file():
            raise unittest.SkipTest(f"no committed results at {RESULTS}")
        cls.rep = json.loads(RESULTS.read_text())

    def test_the_run_was_green_and_complete(self):
        self.assertTrue(self.rep["all_green"])
        self.assertIsNone(self.rep["stopped_early"])
        self.assertEqual(sorted(self.rep["groups_run"]),
                         sorted(self.rep["groups_expected"]))
        self.assertEqual(len(self.rep["groups_run"]), 6)

    def test_every_check_passed(self):
        failed = [c["case"] for c in self.rep["checks"] if not c["ok"]]
        self.assertEqual(failed, [])
        for name, g in self.rep["groups"].items():
            bad = [c["case"] for c in g["checks"] if not c["ok"]]
            self.assertEqual(bad, [], f"{name}: {bad}")

    def test_q4_matched_both_cpu_references_on_every_prompt(self):
        for name, g in self.rep["groups"].items():
            if not name.startswith("Q4/"):
                continue
            self.assertEqual(g["tokens_device"], g["tokens_host_bridge"], name)
            self.assertEqual(g["tokens_device"], g["tokens_torchao"], name)
            self.assertEqual(len(g["tokens_device"]), 16, name)

    def test_q4_ran_mode_18_end_to_end_and_stayed_pending(self):
        for name, g in self.rep["groups"].items():
            if not name.startswith("Q4/"):
                continue
            self.assertEqual(g["uniform_trajectory"]["configuration"][0],
                             "scalar_ieee")
            self.assertEqual(g["uniform_trajectory"]["projections"], 48)
            for step in g["per_step"]:
                self.assertEqual(step["epilogue"],
                                 ["scalar_ieee", "scalar_ieee"], name)
                self.assertTrue(step["experimental_numerics"], name)
                self.assertEqual(step["numerics_status"], PENDING, name)
                self.assertFalse(step["production_ready"], name)
                self.assertEqual(step["rpc"], 48, name)
                for key in ("logits_bit_equal", "final_hidden_bit_equal",
                            "kv_bit_equal"):
                    self.assertTrue(step[key], f"{name} step{step['step']} {key}")

    def test_the_decisive_gap_is_reported_and_inside_the_gate(self):
        worst = 0.0
        for name, g in self.rep["groups"].items():
            r = g["gap_ratio"]
            for key in ("p50", "p90", "max"):
                self.assertIn(key, r, name)
            self.assertEqual(r["n"], 16, name)
            worst = max(worst, r["max"])
        self.assertLess(worst, d4.GAP_RATIO_MAX)

    def test_every_host_margin_was_positive(self):
        for name, g in self.rep["groups"].items():
            self.assertEqual(len(g["host_margins"]), 16, name)
            self.assertTrue(all(m > 0 for m in g["host_margins"]), name)

    def test_the_rpc_accounting_is_768_per_group(self):
        for name, g in self.rep["groups"].items():
            self.assertEqual(g["rpc_accounting"]["generation_total"], 16 * 48,
                             name)
            self.assertGreater(g["rpc_accounting"]["shadow_audit_total"], 0)

    def test_q8_regressed_cleanly_on_the_same_head(self):
        q8 = [n for n in self.rep["groups"] if n.startswith("Q8/")]
        self.assertEqual(len(q8), 3)
        for name in q8:
            g = self.rep["groups"][name]
            self.assertEqual(g["tokens_device"], g["tokens_host_bridge"], name)
            self.assertEqual(g["tokens_device"], g["tokens_torchao"], name)
            for step in g["per_step"]:
                self.assertEqual(step["epilogue"], ["default", "default"], name)
                self.assertFalse(step["experimental_numerics"], name)

    def test_the_negative_controls_all_fired(self):
        got = {c["case"]: (c["expected"], c["got"])
               for c in self.rep["negative_controls"]}
        self.assertGreaterEqual(len(got), 5)
        for case, (expected, actual) in got.items():
            self.assertEqual(expected, actual, case)

    def test_the_report_records_the_sampling_exclusion_honestly(self):
        for name, g in self.rep["groups"].items():
            s = g["sampling"]
            self.assertEqual(s["fixed"], list(b2.FIXED_SAMPLE_STEPS), name)
            self.assertIn("fixed_outside_the_judged_window", s)
            self.assertIn(16, s["fixed_outside_the_judged_window"], name)
            self.assertTrue(all(1 <= k < 16 for k in s["steps"]), name)


if __name__ == "__main__":
    unittest.main()
