"""A-Q4.2 Part 2: the four int4 S3 stress manifests (M=8,K=2048,N=512,D=8).

Two slow (``gapb.q4_partial_artifact.v2``) and two fast
(``gapb.q4_partial_fast_artifact.v1``) manifests for the S3 production shape, in a
dedicated stress directory that does NOT touch the accepted six-case dirs. They
reuse the accepted build ids (slow ``d2e31b54…``, fast ``30266ae9…``) -- S3 is the
same artifact at a larger runtime shape -- and bind Worker-B's S3 canonical blob
(``f5949555``) verbatim; A builds no input. The authoritative gates are B's REAL
slow-v2 validator + T4 gate and the fast v1 validator + disassembly judge.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import types
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
MD = HERE / "qualcomm_aq42_stress_manifests"
V2_DIR = HERE / "qualcomm_aq41a_v2_manifests"      # accepted slow-v2 six-case dir
FAST_DIR = HERE / "qualcomm_aq41b_fast_manifests"  # accepted fast-v1 six-case dir
CANON = json.loads((MD / "q4_stress_canonical_evidence.json").read_text())["cases"]
RAW_DISASM = (MD / "q4_stress_fast_disasm.txt").read_text()
M, K, N, D = 8, 2048, 512, 8
SLOW_ID = "d2e31b54a5176705df3e07bc3043a144"
FAST_ID = "30266ae9cefbd1bf18c365e120736d09"
SLOW_SCHEMA = "gapb.q4_partial_artifact.v2"
FAST_SCHEMA = "gapb.q4_partial_fast_artifact.v1"
FROZEN_COUNTS = {"vrmpy": 12, "vand": 6, "vlsr": 6, "vsub": 2, "vmem": 8,
                 "qf32": 0, "sfadd": 0, "sfmpy": 0, "fma": 0, "call": 0,
                 "scalar_kdot": 0}
CASES = ["S3_coord", "S3_extreme"]
SLOW_FILES = ["S3_coord_slow", "S3_extreme_slow"]
FAST_FILES = ["S3_coord_fast", "S3_extreme_fast"]
B_SLOW_COMMIT = "14624d22"
B_FAST_COMMIT = "4491425f"


def _load(name: str, d: Path = MD) -> dict:
    return json.loads((d / f"{name}.json").read_text())


def _commit_present(sha: str) -> bool:
    return subprocess.run(["git", "cat-file", "-e", f"{sha}^{{commit}}"],
                          cwd=HERE, capture_output=True).returncode == 0


def _load_b_module(name: str, path: str, commit: str):
    src = subprocess.run(["git", "show", f"{commit}:test/gapb_groundtruth/{path}"],
                         cwd=HERE, capture_output=True, text=True, check=True).stdout
    mod = types.ModuleType(name)
    mod.__name__ = name
    sys.modules[name] = mod
    exec(compile(src, name, "exec"), mod.__dict__)
    return mod


class TestFourStressManifestsStructural(unittest.TestCase):
    def test_exactly_four_in_stress_dir(self):
        self.assertEqual(sorted(p.stem for p in MD.glob("S3_*.json")),
                         sorted(SLOW_FILES + FAST_FILES))

    def test_slow_manifests(self):
        for f, case in zip(SLOW_FILES, CASES):
            m = _load(f)
            self.assertEqual(m["schema"], SLOW_SCHEMA)
            self.assertEqual(m["path"], "slow")
            self.assertEqual(m["build_id"], SLOW_ID)
            self.assertEqual(m["golden_case"], case)
            self.assertEqual((m["M"], m["N"], m["K"], m["D"]), (M, N, K, D))
            self.assertEqual(m["output_shape"], [M, D, N])
            self.assertEqual(m["output_order"], "[m][d][n]")
            self.assertEqual(m["compiler_commit"],
                             "0296e7b223513641075fcd788c56edbc63057222")

    def test_fast_manifests(self):
        for f, case in zip(FAST_FILES, CASES):
            m = _load(f)
            self.assertEqual(m["schema"], FAST_SCHEMA)
            self.assertEqual(m["path"], "fast")
            self.assertEqual(m["fast_build_id"], FAST_ID)
            self.assertEqual(m["slow_build_id"], SLOW_ID)
            self.assertNotEqual(m["fast_build_id"], m["slow_build_id"])
            self.assertEqual(m["disasm_counts"], FROZEN_COUNTS)
            self.assertEqual(m["golden_case"], case)
            self.assertEqual(m["target_symbol"],
                             "_hexkl_q4_partial_helion_matmul_u8_i4")

    def test_geometry_and_body_length(self):
        for f in SLOW_FILES + FAST_FILES:
            b = _load(f)["blob"]
            self.assertEqual(b["body_offset"], 128)
            self.assertEqual(b["body_length"], K * N // 2)  # 524288

    def test_coord_extreme_share_build_id_but_differ_in_blob(self):
        for a, b in ((_load("S3_coord_slow"), _load("S3_extreme_slow")),
                     (_load("S3_coord_fast"), _load("S3_extreme_fast"))):
            aid = a.get("build_id", a.get("fast_build_id"))
            bid = b.get("build_id", b.get("fast_build_id"))
            self.assertEqual(aid, bid)                       # same path -> same id
            self.assertNotEqual(a["blob"]["full_sha256"],
                                b["blob"]["full_sha256"])    # different inputs

    def test_correction_block_seven_fields(self):
        want = {"logical_range": [-8, 7], "stored_nibble": "logical+8",
                "body_length": "K*N/2", "correction_owner": "partial_kernel",
                "correction": "-8*sum_act_per_m_d",
                "partial_is_logical_int32": True, "blob_sumw_consumed": False}
        for f in SLOW_FILES + FAST_FILES:
            self.assertEqual(_load(f)["correction"], want, f)

    def test_blob_binds_worker_b_stress_canonical_verbatim(self):
        for f, case in zip(SLOW_FILES + FAST_FILES, CASES + CASES):
            b, ce = _load(f)["blob"], CANON[case]["blob"]
            for k in ("full_sha256", "body_sha256", "scale_meta_sha256",
                      "sumw_meta_sha256", "body_offset", "body_length"):
                self.assertEqual(b[k], ce[k], f"{f}.blob.{k}")


class TestOriginalSixCaseDirsUntouched(unittest.TestCase):
    def test_slow_v2_dir_still_six_accepted(self):
        fs = list(V2_DIR.glob("S*.json"))
        self.assertEqual(len(fs), 6)
        for p in fs:
            m = json.loads(p.read_text())
            self.assertEqual(m["schema"], SLOW_SCHEMA)
            self.assertEqual(m["build_id"], SLOW_ID)
            self.assertNotIn("S3", p.stem)

    def test_fast_v1_dir_still_six_accepted(self):
        fs = list(FAST_DIR.glob("S*.json"))
        self.assertEqual(len(fs), 6)
        for p in fs:
            m = json.loads(p.read_text())
            self.assertEqual(m["schema"], FAST_SCHEMA)
            self.assertEqual(m["fast_build_id"], FAST_ID)
            self.assertNotIn("S3", p.stem)


class TestAgainstWorkerBRealValidators(unittest.TestCase):
    def setUp(self):
        if not (_commit_present(B_SLOW_COMMIT) and _commit_present(B_FAST_COMMIT)):
            self.skipTest("Worker-B commits not in the object store")
        self.q4s = _load_b_module("q4_schema", "q4_schema.py", B_SLOW_COMMIT)
        self.FJ = _load_b_module("q4_fast_disasm_judge",
                                 "q4_fast_disasm_judge.py", B_FAST_COMMIT)

    def test_slow_pass_v2_and_t4(self):
        for f in SLOW_FILES:
            m = _load(f)
            self.assertEqual(self.q4s.validate_q4_manifest_v2(m), [], f)
            self.assertEqual(self.q4s.validate_for_q4_t4(m), [], f)

    def test_fast_pass_validator_and_disasm_judge(self):
        for f in FAST_FILES:
            m = _load(f)
            self.assertEqual(self.FJ.validate_q4_fast_manifest(m), [], f)
            self.assertTrue(self.FJ.judge_q4_fast_disasm(RAW_DISASM, m).ok, f)

    def test_geometry_drift_rejected(self):
        m = {**_load("S3_coord_slow"), "M": 4}   # output_shape now inconsistent
        self.assertTrue(self.q4s.validate_q4_manifest_v2(m))

    def test_fast_id_slow_mismatch_rejected(self):
        m = {**_load("S3_coord_fast"), "fast_build_id": SLOW_ID}
        self.assertTrue(self.FJ.validate_q4_fast_manifest(m))
        m2 = {**_load("S3_coord_fast"), "slow_build_id": FAST_ID}
        self.assertTrue(self.FJ.validate_q4_fast_manifest(m2))

    def test_correction_and_blob_drift_rejected(self):
        m = _load("S3_extreme_slow")
        m2 = {**m, "correction": {**m["correction"],
                                  "correction_owner": "epilogue"}}
        self.assertTrue(self.q4s.validate_q4_manifest_v2(m2))
        f = _load("S3_extreme_fast")
        f2 = {**f, "blob": {**f["blob"], "body_length": 999}}
        self.assertTrue(self.FJ.validate_q4_fast_manifest(f2))


class TestHashesMatchFreshDescriptor(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("HEXAGON_SDK_ROOT"), "no SDK")
    def test_fresh_build_matches(self):
        from helion._compiler.qualcomm import q4_partial_jit as jit
        ds = jit.build_descriptor(M, N, K, "slow")
        df = jit.build_descriptor(M, N, K, "fast")
        for f in SLOW_FILES:
            self.assertEqual(_load(f)["hashes"], ds["hashes"], f)
            self.assertEqual(_load(f)["build_id"], ds["build_id"], f)
        for f in FAST_FILES:
            self.assertEqual(_load(f)["hashes"], df["hashes"], f)
            self.assertEqual(_load(f)["fast_build_id"], df["build_id"], f)


if __name__ == "__main__":
    unittest.main()
