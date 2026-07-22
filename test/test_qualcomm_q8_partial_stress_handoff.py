"""A-Q8.2 Part 2: host guards for the four S3 stress manifests.

Host-only. Four manifests (S3_coord/S3_extreme x slow/fast) in a SEPARATE stress
dir; they reuse the slow-v2 and fast-v1 schemas and bind Worker-B's canonical S3
blob (from 6dc0d0f7). The six-case S0-S2 preflight is NOT widened. No board.
"""

from __future__ import annotations

import json
import os
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
STRESS_MD = HERE / "qualcomm_aq82_stress_manifests"
SLOW_MD = HERE / "qualcomm_aq81_manifests"
FAST_MD = HERE / "qualcomm_aq81b_manifests"
CANON = json.loads((STRESS_MD / "s3_canonical_blobs.json").read_text())["cases"]

SLOW_ID = "72575b673d1b6eb6888b62ef4152e108"
FAST_ID = "8c440af7518f8956b9afe19b1e16c7dd"
SLOW_COMMIT = "a08b016871527ce030f0042bb084f2f65574e143"
FAST_COMMIT = "861f0966d395939a31b29a861ecf555838f49b66"
FROZEN = {"vrmpy": 4, "vmem": 6, "qf32": 0, "sfadd": 0, "sfmpy": 0, "fma": 0,
          "call": 0, "scalar_mac": 0}
FILES = ("S3_coord_slow", "S3_extreme_slow", "S3_coord_fast", "S3_extreme_fast")


def _load(name):
    return json.loads((STRESS_MD / f"{name}.json").read_text())


class TestFourStressManifests(unittest.TestCase):
    def test_exactly_four_present(self):
        present = sorted(p.stem for p in STRESS_MD.glob("S3_*.json"))
        self.assertEqual(present, sorted(FILES))

    def test_does_not_widen_the_six_case_dirs(self):
        # the S0-S2 slow/fast dirs still hold exactly six each; stress lives apart
        self.assertEqual(len(list(SLOW_MD.glob("S*_*.json"))), 6)
        self.assertEqual(len(list(FAST_MD.glob("S*_*.json"))), 6)
        for p in STRESS_MD.glob("S3_*.json"):
            self.assertNotIn(p.name, {q.name for q in SLOW_MD.glob("*.json")})

    def test_shape_and_geometry_binding(self):
        for name in FILES:
            m = _load(name)
            self.assertEqual((m["M"], m["N"], m["K"], m["D"]), (8, 512, 2048, 8))
            self.assertEqual(m["output_shape"], [8, 8, 512])
            self.assertEqual(m["output_order"], "[m][d][n]")
            self.assertEqual(m["blob"]["body_offset"], 128)
            self.assertEqual(m["blob"]["body_length"], 1048576)
            self.assertEqual(m["K"] * m["N"], 1048576)          # act/body geometry
            self.assertEqual(m["M"] * m["K"], 16384)            # act bytes
            self.assertEqual(m["M"] * m["D"] * m["N"] * 4, 131072)  # out bytes

    def test_slow_pair_identity(self):
        for name in ("S3_coord_slow", "S3_extreme_slow"):
            m = _load(name)
            self.assertEqual(m["schema"], "gapb.q8_partial_artifact.v2")
            self.assertEqual(m["path"], "slow")
            self.assertEqual(m["compiler_commit"], SLOW_COMMIT)
            self.assertEqual(m["build_id"], SLOW_ID)

    def test_fast_pair_identity(self):
        for name in ("S3_coord_fast", "S3_extreme_fast"):
            m = _load(name)
            self.assertEqual(m["schema"], "gapb.q8_partial_fast_artifact.v1")
            self.assertEqual(m["path"], "fast")
            self.assertEqual(m["compiler_commit"], FAST_COMMIT)
            self.assertEqual(m["fast_build_id"], FAST_ID)
            self.assertEqual(m["slow_build_id"], SLOW_ID)
            self.assertEqual(m["disasm_counts"], FROZEN)

    def test_build_ids_reused_not_new_and_fast_ne_slow(self):
        self.assertEqual({_load("S3_coord_slow")["build_id"],
                          _load("S3_extreme_slow")["build_id"]}, {SLOW_ID})
        self.assertEqual({_load("S3_coord_fast")["fast_build_id"],
                          _load("S3_extreme_fast")["fast_build_id"]}, {FAST_ID})
        self.assertNotEqual(SLOW_ID, FAST_ID)

    def test_blob_binds_worker_b_canonical_verbatim(self):
        for corpus in ("S3_coord", "S3_extreme"):
            want = CANON[corpus]
            for name in (f"{corpus}_slow", f"{corpus}_fast"):
                blob = _load(name)["blob"]
                for f in ("full_sha256", "body_sha256", "scale_meta_sha256",
                          "sumw_meta_sha256", "body_offset", "body_length"):
                    self.assertEqual(blob[f], want[f], f"{name}.blob.{f}")
                self.assertNotEqual(blob["full_sha256"], blob["body_sha256"])

    def test_coord_and_extreme_share_build_id_but_differ_by_blob(self):
        # same path, same build id; different corpus => different full/sumw hash
        self.assertNotEqual(_load("S3_coord_slow")["blob"]["full_sha256"],
                            _load("S3_extreme_slow")["blob"]["full_sha256"])
        self.assertNotEqual(_load("S3_coord_slow")["blob"]["sumw_meta_sha256"],
                            _load("S3_extreme_slow")["blob"]["sumw_meta_sha256"])


class TestStressRejectionMatrix(unittest.TestCase):
    def test_a_canonical_hash_drift_is_detectable(self):
        for name in FILES:
            m = _load(name)
            corpus = "_".join(name.split("_")[:2])
            self.assertEqual(m["blob"]["full_sha256"],
                             CANON[corpus]["full_sha256"], name)

    def test_s3_cannot_impersonate_an_s0_s2_case(self):
        # golden_case is S3_*, and the shape (M=8) differs from S0-S2
        for name in FILES:
            m = _load(name)
            self.assertTrue(m["golden_case"].startswith("S3_"))
            self.assertEqual(m["M"], 8)
            for six in ("S0_coord", "S1_coord", "S2_coord"):
                self.assertNotEqual(m["golden_case"], six)

    def test_manifests_match_a_fresh_descriptor(self):
        if not os.environ.get("HEXAGON_SDK_ROOT"):
            self.skipTest("HEXAGON_SDK_ROOT not set")
        from helion._compiler.qualcomm import q8_partial_jit as jit
        ds = jit.build_descriptor(8, 512, 2048, "slow")
        df = jit.build_descriptor(8, 512, 2048, "fast")
        self.assertEqual(_load("S3_coord_slow")["hashes"], ds["hashes"])
        self.assertEqual(_load("S3_coord_fast")["hashes"], df["hashes"])
        self.assertEqual(_load("S3_coord_slow")["build_id"], ds["build_id"])
        self.assertEqual(_load("S3_coord_fast")["fast_build_id"], df["build_id"])


if __name__ == "__main__":
    unittest.main()
