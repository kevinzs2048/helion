"""A-Q4.3 Part 2: the nine final Q4 epilogue manifests.

S0-S3 x coord/extreme (eight) plus ``S3_scale_probe`` (the ninth, a
wscale-observable case B added in 8e83a3c6). Every manifest reuses the accepted
layout-agnostic scalar fp32 epilogue UNCHANGED -- same build id
``1bad9fa393cb3975518b883bdeae6a6e`` -- and binds Worker-B's canonical
partial/wscale/ascale/output hashes verbatim. The authoritative gate is B's REAL
``validate_q4_epilogue_manifest`` (loaded read-only from 8e83a3c6).

The scale probe exists so silicon can PROVE it consumes wscale: its scale section
is non-uniform, so its canonical wscale hash and its final-fp32 output hash both
differ from the ``+1.0f`` S3 cases -- a device that ignores wscale would produce a
different output and fail B's numeric judge.
"""

from __future__ import annotations

import json
import subprocess
import sys
import types
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
MD = HERE / "qualcomm_aq43_epilogue_manifests"
CANON = json.loads((MD / "q4_epilogue_canonical_evidence.json").read_text())["cases"]
EIGHT = ["S0_coord", "S0_extreme", "S1_coord", "S1_extreme",
         "S2_coord", "S2_extreme", "S3_coord", "S3_extreme"]
CASES = EIGHT + ["S3_scale_probe"]
SCHEMA = "gapb.q4_scalar_epilogue_artifact.v1"
EPILOGUE_ID = "1bad9fa393cb3975518b883bdeae6a6e"
Q4_SLOW_ID = "d2e31b54a5176705df3e07bc3043a144"
Q4_FAST_ID = "30266ae9cefbd1bf18c365e120736d09"
Q8_SLOW_ID = "72575b673d1b6eb6888b62ef4152e108"
Q8_FAST_ID = "8c440af7518f8956b9afe19b1e16c7dd"
EPI_COMPILER_COMMIT = "8a7a957bda677dccc24439a6b616463dcfbe9f84"
CORRECTION = {"partial_is_corrected_logical_int32": True,
              "correction_owner": "partial_kernel",
              "blob_sumw_consumed_by_partial": False,
              "blob_sumw_consumed_by_epilogue": False}
B_COMMIT = "8e83a3c6"       # B's scale-probe closeout (nine cases)
B8_COMMIT = "9f1d792c"      # B's original eight-case ruler


def _load(case: str) -> dict:
    return json.loads((MD / f"{case}.json").read_text())


def _commit_present(sha: str) -> bool:
    return subprocess.run(["git", "cat-file", "-e", f"{sha}^{{commit}}"],
                          cwd=HERE, capture_output=True).returncode == 0


def _b_validator():
    src = subprocess.run(
        ["git", "show", f"{B_COMMIT}:test/gapb_groundtruth/q4_epilogue_schema.py"],
        cwd=HERE, capture_output=True, text=True, check=True).stdout
    mod = types.ModuleType("q4es")
    mod.__name__ = "q4es"
    sys.modules["q4es"] = mod
    exec(compile(src, "q4es", "exec"), mod.__dict__)
    return mod


class TestNineManifestsStructural(unittest.TestCase):
    def test_exactly_nine(self):
        self.assertEqual(sorted(p.stem for p in MD.glob("S*.json")),
                         sorted(CASES))

    def test_frozen_identity_fields(self):
        for c in CASES:
            m = _load(c)
            self.assertEqual(m["schema"], SCHEMA)
            self.assertEqual(m["path"], "slow")
            self.assertEqual(m["mode"], 256)
            self.assertEqual(m["layout_id"], 2)
            self.assertEqual(m["build_id"], EPILOGUE_ID)
            self.assertEqual(m["compiler_commit"], EPI_COMPILER_COMMIT)
            self.assertEqual(m["accepted_partial_build_ids"],
                             {"slow": Q4_SLOW_ID, "fast": Q4_FAST_ID})
            self.assertTrue(m["wscale_equals_canonical_scale"])
            self.assertEqual(m["correction"], CORRECTION)
            self.assertEqual(m["ffp_contract"], "off")
            self.assertEqual(m["forbidden"], {"qf32": 0, "fma": 0})
            self.assertEqual(m["silicon_numerics"], "not_tested")

    def test_epilogue_id_distinct_from_all_partials(self):
        self.assertNotIn(EPILOGUE_ID, (Q4_SLOW_ID, Q4_FAST_ID,
                                       Q8_SLOW_ID, Q8_FAST_ID))

    def test_shape_fields(self):
        for c in CASES:
            m, ce = _load(c), CANON[c]
            self.assertEqual((m["M"], m["N"], m["D"]),
                             (ce["M"], ce["N"], ce["D"]))
            self.assertEqual(m["output_shape"], [ce["M"], ce["N"]])
            self.assertEqual(m["input_shapes"],
                             {"partial": [ce["M"], ce["D"], ce["N"]],
                              "wscale": [ce["D"], ce["N"]], "ascale": [ce["M"]]})

    def test_binds_worker_b_canonical_hashes_verbatim(self):
        for c in CASES:
            m, ce = _load(c), CANON[c]
            for k in ("partial_sha256", "wscale_sha256", "ascale_sha256",
                      "output_sha256"):
                self.assertEqual(m[k], ce[k], f"{c}.{k}")

    def test_hashes_six_and_shared(self):
        ids = {_load(c)["build_id"] for c in CASES}
        self.assertEqual(ids, {EPILOGUE_ID})
        h0 = _load("S0_coord")["hashes"]
        self.assertEqual(sorted(h0), ["adapter", "artifact", "generated_source",
                                      "ir", "kernel", "spec"])
        for c in CASES:                       # one shared epilogue artifact
            self.assertEqual(_load(c)["hashes"], h0, c)

    def test_manifest_commit_shared_and_real(self):
        mcs = {_load(c)["manifest_commit"] for c in CASES}
        self.assertEqual(len(mcs), 1, "all nine must share one manifest_commit")
        mc = mcs.pop()
        self.assertRegex(mc, r"^[0-9a-f]{40}$")
        # after the identity closeout the manifest_commit is the real content
        # commit; a non-placeholder value must resolve to a real git commit.
        if set(mc) != {"0"}:
            self.assertTrue(_commit_present(mc),
                            f"manifest_commit {mc} is not a real commit")


class TestScaleProbeObservability(unittest.TestCase):
    def test_probe_scale_is_non_uniform_and_observable(self):
        probe = _load("S3_scale_probe")
        # non-uniform scale -> differs from the +1.0f S3 cases in wscale AND output
        self.assertNotEqual(probe["wscale_sha256"],
                            _load("S3_coord")["wscale_sha256"])
        self.assertNotEqual(probe["wscale_sha256"],
                            _load("S3_extreme")["wscale_sha256"])
        self.assertNotEqual(probe["output_sha256"],
                            _load("S3_coord")["output_sha256"])
        # reuses a frozen S3 corrected partial
        self.assertIn(probe["partial_sha256"],
                      (_load("S3_coord")["partial_sha256"],
                       _load("S3_extreme")["partial_sha256"]))
        self.assertEqual((probe["M"], probe["N"], probe["D"]), (8, 512, 8))


class TestOriginalEightUnchanged(unittest.TestCase):
    @unittest.skipUnless(_commit_present(B8_COMMIT), "no B 9f1d792c")
    def test_eight_hashes_match_frozen_ruler(self):
        c8 = json.loads(subprocess.run(
            ["git", "show",
             f"{B8_COMMIT}:test/gapb_groundtruth/q4_epilogue_canonical_evidence.json"],
            cwd=HERE, capture_output=True, text=True, check=True).stdout)["cases"]
        for c in EIGHT:
            for k in ("partial_sha256", "wscale_sha256", "ascale_sha256",
                      "output_sha256"):
                self.assertEqual(_load(c)[k], c8[c][k], f"{c}.{k} drifted")


class TestAgainstWorkerBRealValidator(unittest.TestCase):
    def setUp(self):
        if not _commit_present(B_COMMIT):
            self.skipTest(f"Worker-B commit {B_COMMIT} not in the object store")
        self.B = _b_validator()

    def test_all_nine_pass(self):
        self.assertEqual(self.B.SCHEMA_ID_Q4_EPILOGUE, SCHEMA)
        for c in CASES:
            self.assertEqual(self.B.validate_q4_epilogue_manifest(_load(c)), [], c)

    def test_epilogue_id_colliding_a_partial_rejected(self):
        m = {**_load("S0_coord"), "build_id": Q4_SLOW_ID}
        self.assertTrue(self.B.validate_q4_epilogue_manifest(m))

    def test_wrong_accepted_partial_ids_rejected(self):
        m = _load("S1_coord")
        m2 = {**m, "accepted_partial_build_ids": {"slow": Q4_FAST_ID,
                                                  "fast": Q4_SLOW_ID}}
        self.assertTrue(self.B.validate_q4_epilogue_manifest(m2))

    def test_correction_or_sumw_drift_rejected(self):
        m = _load("S2_coord")
        m2 = {**m, "correction": {**m["correction"],
                                  "blob_sumw_consumed_by_epilogue": True}}
        self.assertTrue(self.B.validate_q4_epilogue_manifest(m2))

    def test_wscale_not_canonical_rejected(self):
        m = {**_load("S3_extreme"), "wscale_equals_canonical_scale": False}
        self.assertTrue(self.B.validate_q4_epilogue_manifest(m))

    def test_probe_binding_all_ones_scale_is_a_hash_mismatch(self):
        # a probe manifest that binds the +1.0f wscale hash (all-ones) instead of
        # the non-uniform canonical is a binding error the harness catches: the
        # probe's canonical wscale hash is simply not the +1.0f one.
        self.assertNotEqual(_load("S3_scale_probe")["wscale_sha256"],
                            _load("S0_coord")["wscale_sha256"])


if __name__ == "__main__":
    unittest.main()
