"""D-A3.3: guard the frozen Q4 numeric contract audit conclusion.

Torch-free structural checks over phase_d_q4_numeric_audit.json: the audit must
record the infeasible verdict, Q4_long=blocked, zero bit-exact variants, torchao's
traced arithmetic (algebraically equal to the device epilogue), and the token-gate
fact that every portable candidate fails -- on DIFFERENT prompts. This keeps the
"Q4_long stays blocked" decision from silently rotting into a false pass.
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from helion._compiler.qualcomm import phase_d_model_manifest as mm

_AUDIT = (Path(mm.__file__).parent / "phase_d_q4_numeric_audit.json")


class TestQ4NumericAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a = json.loads(_AUDIT.read_text())

    def test_verdict_infeasible_and_blocked(self):
        self.assertEqual(self.a["schema"], "phase_d.q4_numeric_audit.v1")
        self.assertEqual(self.a["verdict"], "infeasible_no_portable_contract")
        self.assertEqual(self.a["q4_long_acceptance"], "blocked")
        self.assertTrue(self.a["host_replay_only"])
        self.assertFalse(self.a["board_used"])

    def test_probe_weight_hashes_match_divergence_packet(self):
        h = self.a["probe_reproduction"]["weight_hashes_bit_identical_to_packet"]
        # bit-identical to q4_long_divergence_packet.controlled_layer0_c_attn
        self.assertEqual(h["w_logical"], "98ec0e41e4808cee")
        self.assertEqual(h["wscale"], "5120ae6e4edb3f94")
        self.assertEqual(h["bias"], "ef36c6f4fcc7f15f")
        q = self.a["probe_reproduction"]["qparams_reproduced"]
        self.assertTrue(q["azp_u8_109_present"])
        self.assertTrue(q["ascale_0005302_present"])

    def test_torchao_arithmetic_is_algebraically_equal_full_k(self):
        t = self.a["torchao_arithmetic"]
        self.assertTrue(t["algebraically_equal_to_device_epilogue"])
        self.assertIn("single full-K", t["k_reduction"])
        self.assertEqual(t["accumulation_dtype"], "fp32 (BLAS sgemm)")
        self.assertGreaterEqual(len(t["citations"]), 3)

    def test_no_variant_is_bit_exact(self):
        sweep = self.a["variant_sweep_layer0_c_attn"]
        self.assertEqual(sweep["bit_exact_variant_count"], 0)
        self.assertGreaterEqual(len(sweep["variants"]), 6)
        self.assertFalse(any(v["bit_exact"] for v in sweep["variants"]))

    def test_token_gate_every_portable_candidate_fails(self):
        cands = self.a["token_gate"]["candidates"]
        self.assertFalse(cands["device_exact_int"]["passes_gate"])
        self.assertFalse(cands["portable_fullK_dequant"]["passes_gate"])
        # they fail on DIFFERENT prompts (the crux of infeasibility)
        self.assertEqual(cands["device_exact_int"]["long"], "FLIP@step5")
        self.assertEqual(cands["device_exact_int"]["short"], "match")
        self.assertEqual(cands["portable_fullK_dequant"]["short"], "FLIP@step6")
        self.assertEqual(cands["portable_fullK_dequant"]["long"], "match")

    def test_long_divergence_reproduces_packet_near_tie(self):
        d = self.a["token_gate"]["long_divergence"]
        self.assertEqual((d["step"], d["torchao_token"], d["device_token"]),
                         (5, 318, 287))
        # 0.0142-logit near-tie, matching the divergence packet
        self.assertLess(d["device_ordering_margin"], 0.05)

    def test_decision_no_overfit_no_new_target(self):
        d = self.a["decision"]
        self.assertFalse(d["portable_contract_found"])
        self.assertIsNone(d["new_q4_target_or_build_id"])
        self.assertEqual(d["q4_long_remains"], "blocked")
        self.assertTrue(d["did_not_hand_tune_constants"])
        self.assertTrue(d["did_not_overfit_single_prompt"])
        self.assertTrue(d["did_not_modify_existing_artifacts"])
        self.assertTrue(d["b_host_bridge_intact"])

    def test_manifest_and_audit_agree_q4_long_blocked(self):
        # the D-A3.2 Q4 manifest and this audit must not contradict each other
        q4 = json.loads((Path(mm.__file__).parent / "phase_d_model_manifests"
                         / "Q4_model_manifest.json").read_text())
        self.assertEqual(q4["acceptance"]["Q4_long"], "blocked")
        self.assertEqual(self.a["q4_long_acceptance"], "blocked")


if __name__ == "__main__":
    unittest.main()
