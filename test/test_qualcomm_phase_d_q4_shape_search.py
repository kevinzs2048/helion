"""D-A3.4: guard the frozen Q4 shape-class epilogue search conclusion.

Torch-free structural checks over phase_d_q4_shape_search/result.json. The search
enumerated the full 4^4 = 256 fixed {(K,N) -> fp32 epilogue} mappings and found
no mapping that aligns the Q4 device path with torchao on BOTH the 3 formal and 5
held-out prompts. This test keeps that `no_portable_shape_contract` verdict --
and the "Q4_long stays blocked, no new target" decision -- from silently rotting
into a false pass: it re-checks the hard gates (256 unique configs, per-prompt
first-error, winner completeness, pairwise redundancy, round consistency, raw
shard SHAs) directly against the committed artifacts.
"""

from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path

from helion._compiler.qualcomm import phase_d_model_manifest as mm

_DIR = Path(mm.__file__).parent / "phase_d_q4_shape_search"
_RESULT = _DIR / "result.json"
_PAIRWISE = _DIR / "pairwise_audit.json"

# the single formal-gate passer that must remain overfit-rejected
_OVERFIT_CFG = {"768x2304": "ascale_term", "768x768": "fp64",
                "768x3072": "ascending", "3072x768": "fp64"}
_SHAPES = ["768x2304", "768x768", "768x3072", "3072x768"]
_EPILOGUES = ["ascending", "descending", "fp64", "ascale_term"]


class TestQ4ShapeSearch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = json.loads(_RESULT.read_text())

    def test_schema_and_verdict(self):
        self.assertEqual(self.r["schema"],
                         "phase_d.q4_shape_strategy_search.v1")
        self.assertEqual(self.r["verdict"], "no_portable_shape_contract")
        self.assertEqual(self.r["n_portable_winners"], 0)
        self.assertEqual(len(self.r["winners"]), 0)

    def test_full_256_space_unique_and_complete(self):
        self.assertEqual(self.r["n_configs"], 256)
        self.assertEqual(self.r["n_shards"], 8)
        idxs = [e["idx"] for e in self.r["matrix"]]
        self.assertEqual(len(idxs), 256)
        self.assertEqual(sorted(idxs), list(range(256)))  # unique + contiguous
        self.assertEqual(self.r["shapes"], _SHAPES)
        self.assertEqual(self.r["epilogues"], _EPILOGUES)

    def test_every_config_has_per_prompt_first_error(self):
        for e in self.r["matrix"]:
            for k in ("short", "mid", "long"):
                self.assertIn(k, e["gate"])
                g = e["gate"][k]
                self.assertIn("pass", g)
                self.assertIn("first_div", g)
                # passing prompt -> no divergence; failing -> a real first-error
                if g["pass"]:
                    self.assertEqual(g["first_div"], -1)
                else:
                    self.assertGreaterEqual(g["first_div"], 0)
                    self.assertIsNotNone(g["at"])

    def test_all_four_shapes_live(self):
        # each shape's single-swap changed at least one prompt trajectory
        self.assertEqual(sorted(self.r["live_shapes"]), sorted(_SHAPES))
        for s in _SHAPES:
            self.assertTrue(self.r["per_shape_strategy_status"][s]["any_live"])

    def test_sole_gate_passer_is_overfit_rejected(self):
        self.assertEqual(self.r["n_gate_pass"], 1)
        self.assertEqual(self.r["n_overfit_rejected"], 1)
        o = self.r["overfit_rejected"][0]
        self.assertEqual(o["cfg"], _OVERFIT_CFG)
        self.assertEqual(o["verdict"], "overfit_rejected")
        # all 3 formal prompts pass...
        for k in ("short", "mid", "long"):
            self.assertTrue(o["gate"][k]["pass"])
        # ...but a held-out prompt fails with a recorded first-error step
        self.assertFalse(o["heldout_pass"])
        fails = [h for h in o["heldout"] if not h["pass"]]
        self.assertTrue(fails)
        self.assertTrue(all(h["first_div"] >= 0 for h in fails))

    def test_no_winner_counted_on_missing_heldout(self):
        # invariant the merge enforces: any config marked portable must have run
        # all 5 held-out prompts and passed each. (Zero winners here, so the set
        # is empty -- assert the guard rather than trust the count.)
        n_held = len(self.r["heldout_prompts"])
        for w in self.r["winners"]:
            self.assertEqual(len(w["heldout"]), n_held)
            self.assertTrue(all(h["pass"] for h in w["heldout"]))

    def test_baseline_fails_only_long_near_tie(self):
        base = next(e for e in self.r["matrix"] if e["note"] == "baseline")
        self.assertTrue(base["gate"]["short"]["pass"])
        self.assertTrue(base["gate"]["mid"]["pass"])
        self.assertFalse(base["gate"]["long"]["pass"])
        self.assertEqual(base["gate"]["long"]["first_div"], 5)
        self.assertLess(base["gate"]["long"]["at"]["top2_margin"], 0.05)

    def test_pairwise_pruning_bit_identical(self):
        pw = json.loads(_PAIRWISE.read_text())
        self.assertEqual(pw["verdict"], "redundant_bit_identical")
        self.assertEqual(pw["stats"]["mismatched_elements"], 0)
        self.assertEqual(pw["stats"]["max_ulp"], 0)
        self.assertGreater(pw["stats"]["elements"], 20_000_000)
        # result embeds the same audit summary
        emb = self.r["pairwise_pruning_audit"]
        self.assertEqual(emb["verdict"], "redundant_bit_identical")
        self.assertEqual(emb["mismatched_elements"], 0)

    def test_round_consistency(self):
        rc = self.r["round_consistency"]
        self.assertTrue(rc["consistent"])
        self.assertEqual(rc["round1_verdict"], "no_portable_shape_contract")
        self.assertEqual(rc["round2_verdict"], "no_portable_shape_contract")
        self.assertEqual(rc["sole_gate_passer_overfit"], _OVERFIT_CFG)

    def test_reproducibility_fingerprints(self):
        rep = self.r["reproducibility"]
        self.assertEqual(rep["candidate_set_size"], 256)
        # model fingerprint agrees with the D-A3.2 frozen manifest fingerprint
        q4 = json.loads((_DIR.parent / "phase_d_model_manifests"
                         / "Q4_model_manifest.json").read_text())
        self.assertEqual(rep["model_state_sha256"], q4["model_state_sha256"])
        self.assertEqual(rep["blas_threads"]["torch_num_threads"], 1)

    def test_raw_shard_shas_match_committed_files(self):
        # result embeds SHAs keyed by the original run filenames (d_a34_shardN);
        # the committed copies are shardN.json with byte-identical content.
        emb = self.r["raw_shard_sha256"]
        self.assertEqual(len(emb), 8)
        for i in range(8):
            actual = hashlib.sha256((_DIR / f"shard{i}.json").read_bytes()).hexdigest()
            self.assertEqual(emb[f"d_a34_shard{i}.json"], actual,
                             f"shard{i}.json sha mismatch -- shard file altered")

    def test_q4_long_stays_blocked_no_new_target(self):
        # the shape search must not have created a Q4 target/build id; the Q4
        # manifest must still declare Q4_long blocked.
        q4 = json.loads((_DIR.parent / "phase_d_model_manifests"
                         / "Q4_model_manifest.json").read_text())
        self.assertEqual(q4["acceptance"]["Q4_long"], "blocked")
        # and the audit conclusion agrees with the numeric audit
        na = json.loads((_DIR.parent / "phase_d_q4_numeric_audit.json").read_text())
        self.assertEqual(na["q4_long_acceptance"], "blocked")


if __name__ == "__main__":
    unittest.main()
