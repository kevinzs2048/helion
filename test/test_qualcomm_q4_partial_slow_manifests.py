"""A-Q4.1a: the six int4 PATH_SLOW manifests conform to B's frozen v1 schema.

Host-only. The manifests declare A's compiler-generated Q4-slow artifact and bind
Worker-B's canonical Q4 blob identity verbatim; B's silicon judge is the numeric
authority. These check schema conformance, the canonical binding, the shared
shape-agnostic build id (distinct from the q8 + epilogue ids), and -- when B's
frozen commit is in the object store -- validation against B's REAL validator.
"""

from __future__ import annotations

import json
import subprocess
import types
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
MD = HERE / "qualcomm_aq41a_manifests"
CANON = json.loads((MD / "q4_canonical_evidence.json").read_text())["cases"]
CASES = ["S0_coord", "S0_extreme", "S1_coord", "S1_extreme",
         "S2_coord", "S2_extreme"]
CASE_SHAPE = {"S0_coord": (1, 64, 256), "S0_extreme": (1, 64, 256),
              "S1_coord": (1, 128, 512), "S1_extreme": (1, 128, 512),
              "S2_coord": (4, 128, 512), "S2_extreme": (4, 128, 512)}
SCHEMA_V1 = "gapb.q4_partial_artifact.v1"
Q4_SLOW_BUILD_ID = "d2e31b54a5176705df3e07bc3043a144"
Q8_SLOW_BUILD_ID = "72575b673d1b6eb6888b62ef4152e108"
Q8_FAST_BUILD_ID = "8c440af7518f8956b9afe19b1e16c7dd"
EPILOGUE_BUILD_ID = "1bad9fa393cb3975518b883bdeae6a6e"
B_COMMIT = "dfd5156a"

_REQ_HASHES = ("kernel", "ir", "generated_source", "adapter", "spec", "artifact")
_REQ_BLOB = ("full_sha256", "body_sha256", "body_offset", "body_length",
             "scale_meta_sha256", "sumw_meta_sha256")


def _load(case: str) -> dict:
    return json.loads((MD / f"{case}.json").read_text())


class TestSixManifestsConformToV1(unittest.TestCase):
    def test_exactly_six(self):
        self.assertEqual(sorted(p.stem for p in MD.glob("S*.json")),
                         sorted(CASES))

    def test_structural_v1(self):
        for c in CASES:
            m = _load(c)
            self.assertEqual(m["schema"], SCHEMA_V1)
            self.assertEqual(m["path"], "slow")
            self.assertEqual(m["mode"], 256)
            self.assertEqual(m["layout_id"], 2)
            self.assertEqual(m["layout_version"], 1)
            self.assertEqual(m["arch"], "v73")
            self.assertEqual(m["output_order"], "[m][d][n]")
            for h in _REQ_HASHES:
                self.assertRegex(m["hashes"][h], r"^[0-9a-f]{64}$", f"{c}.{h}")
            for b in _REQ_BLOB:
                self.assertIn(b, m["blob"], f"{c}.blob.{b}")

    def test_shape_fields_consistent(self):
        for c in CASES:
            m = _load(c)
            mm, nn, kk = CASE_SHAPE[c]
            self.assertEqual((m["M"], m["N"], m["K"]), (mm, nn, kk))
            self.assertEqual(m["D"], kk // 256)
            self.assertEqual(m["output_shape"], [mm, kk // 256, nn])
            self.assertEqual(kk % 256, 0)
            self.assertEqual(nn % 64, 0)
            self.assertEqual(m["blob"]["body_length"], kk * nn // 2)  # int4
            self.assertEqual(m["blob"]["body_offset"], 128)

    def test_build_id_shared_and_distinct(self):
        ids = {_load(c)["build_id"] for c in CASES}
        self.assertEqual(ids, {Q4_SLOW_BUILD_ID})
        self.assertNotIn(Q4_SLOW_BUILD_ID,
                         (Q8_SLOW_BUILD_ID, Q8_FAST_BUILD_ID, EPILOGUE_BUILD_ID))
        # distinct cases bound
        self.assertEqual(len({_load(c)["golden_case"] for c in CASES}), 6)

    def test_correction_contract_declared(self):
        for c in CASES:
            corr = _load(c)["correction"]
            self.assertEqual(corr["owner"], "partial_kernel")
            self.assertEqual(corr["formula"], "minus_8_times_actsum_per_m_d")
            self.assertTrue(corr["partial_is_logical_int32"])
            self.assertFalse(corr["blob_sumw_consumed"])
            self.assertEqual(corr["logical_range"], [-8, 7])

    def test_compiler_commit_is_a_git_sha(self):
        for c in CASES:
            self.assertRegex(str(_load(c)["compiler_commit"]),
                             r"^[0-9a-f]{40}$|^[0-9a-f]{64}$")

    def test_blob_binds_worker_b_canonical_verbatim(self):
        for c in CASES:
            b = _load(c)["blob"]
            ce = CANON[c]
            for k in ("full_sha256", "body_sha256", "scale_meta_sha256",
                      "sumw_meta_sha256"):
                self.assertEqual(b[k], ce[k], f"{c}.blob.{k}")
            self.assertEqual(b["body_offset"], ce["body_offset"])
            self.assertEqual(b["body_length"], ce["body_bytes"])
            # full-vs-body impersonation guard
            self.assertNotEqual(b["full_sha256"], b["body_sha256"])


class TestAgainstWorkerBRealValidator(unittest.TestCase):
    """The strongest gate: B's own frozen validator accepts every manifest."""

    def _b_validator(self):
        r = subprocess.run(["git", "cat-file", "-e", f"{B_COMMIT}^{{commit}}"],
                           cwd=HERE, capture_output=True)
        if r.returncode != 0:
            self.skipTest(f"Worker-B commit {B_COMMIT} not in the object store")
        src = subprocess.run(
            ["git", "show", f"{B_COMMIT}:test/gapb_groundtruth/q4_schema.py"],
            cwd=HERE, capture_output=True, text=True, check=True).stdout
        mod = types.ModuleType("q4_schema_b")
        exec(compile(src, "q4_schema_b", "exec"), mod.__dict__)
        return mod

    def test_b_validator_accepts_all_six(self):
        mod = self._b_validator()
        self.assertEqual(mod.SCHEMA_ID_Q4, SCHEMA_V1)
        for c in CASES:
            errs = mod.validate_q4_manifest(_load(c))
            self.assertEqual(errs, [], f"{c}: B validator rejected: {errs}")


class TestHashesMatchFreshDescriptor(unittest.TestCase):
    @unittest.skipUnless(__import__("os").environ.get("HEXAGON_SDK_ROOT"),
                         "no SDK")
    def test_manifest_hashes_match_a_fresh_build(self):
        from helion._compiler.qualcomm import q4_partial_jit as jit
        for c in CASES:
            m = _load(c)
            d = jit.build_descriptor(*CASE_SHAPE[c], "slow")
            self.assertEqual(m["hashes"], d["hashes"], c)
            self.assertEqual(m["build_id"], d["build_id"], c)
            self.assertEqual(m["generated_symbol"], d["symbol"], c)


if __name__ == "__main__":
    unittest.main()
