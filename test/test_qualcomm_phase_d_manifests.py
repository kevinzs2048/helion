"""D-A1 Part 2: the two Q8 real-c_fc projection board manifests.

Q8_M1 / Q8_M28 for the real GPT-2 layer-0 mlp.c_fc, declared against Worker-B's
frozen schema (phase_d.gpt2_projection_codegen.v1, c57aba84) and canonical
(cfc_golden, 3b6603b6). Each binds B's eleven canonical hashes verbatim and the
real D-A1 corrected-partial + accepted epilogue identities. The authoritative
numeric board judgement is Worker-B's D-B1 on QCS8550.
"""

from __future__ import annotations

import json
import subprocess
import types
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
MD = HERE / "qualcomm_phase_d_manifests"
CASES = ["Q8_M1", "Q8_M28"]
SCHEMA = "phase_d.gpt2_projection_codegen.v1"
COMPILER_COMMIT = "9c529c67a1f2b2d80d77f41f0d83285dd2af529d"
PARTIAL_ID = "e654b0ccb69d8b9e303d31b69e49404c"
EPILOGUE_ID = "1bad9fa393cb3975518b883bdeae6a6e"
FORBIDDEN_IDS = {"72575b673d1b6eb6888b62ef4152e108",
                 "8c440af7518f8956b9afe19b1e16c7dd",
                 "d2e31b54a5176705df3e07bc3043a144",
                 "30266ae9cefbd1bf18c365e120736d09", EPILOGUE_ID}
B_SCHEMA_COMMIT = "c57aba84"
B_CANON_COMMIT = "3b6603b6"
_HASH_MAP = {"act_u8": "act_u8", "blob": "hpk1_blob", "body": "packed",
             "scale": "wscale", "sumw": "logical_sumw", "ascale": "ascale",
             "zp_u8": "zp_u8", "bias": "bias",
             "corrected_partial": "corrected_partial", "prebias": "prebias",
             "postbias": "postbias"}


def _load(case):
    return json.loads((MD / f"{case}.json").read_text())


def _present(sha):
    return subprocess.run(["git", "cat-file", "-e", f"{sha}^{{commit}}"],
                          cwd=HERE, capture_output=True).returncode == 0


def _b_schema():
    src = subprocess.run(
        ["git", "show",
         f"{B_SCHEMA_COMMIT}:test/qualcomm_phase_d/phase_d_projection_schema.py"],
        cwd=HERE, capture_output=True, text=True, check=True).stdout
    m = types.ModuleType("sch")
    exec(compile(src, "sch", "exec"), m.__dict__)
    return m


def _golden():
    return {e["name"]: e for e in json.loads(subprocess.run(
        ["git", "show",
         f"{B_CANON_COMMIT}:test/qualcomm_phase_d/cfc_golden/manifest.json"],
        cwd=HERE, capture_output=True, text=True, check=True).stdout)["cases"]}


class TestTwoManifestsStructural(unittest.TestCase):
    def test_exactly_two_q8(self):
        self.assertEqual(sorted(p.stem for p in MD.glob("Q8_*.json")), CASES)

    def test_frozen_identity(self):
        for c in CASES:
            m = _load(c)
            self.assertEqual(m["schema"], SCHEMA)
            self.assertEqual(m["backend"], "helion_codegen")
            self.assertEqual(m["source_origin"], "helion_codegen")
            self.assertEqual(m["module"], "transformer.h.0.mlp.c_fc")
            self.assertEqual(m["layout"], "Q8")
            self.assertEqual((m["N"], m["K"], m["D"]), (3072, 768, 3))
            self.assertEqual(m["compiler_commit"], COMPILER_COMMIT)
            self.assertEqual(m["activation_zero_point_domain"], "uint8")
            self.assertEqual(m["correction_owner"], "partial_kernel")
            self.assertEqual(m["partial_build_id"], PARTIAL_ID)
            self.assertTrue(m["partial_build_id"].startswith("e654b0cc"))
            self.assertNotIn(m["partial_build_id"], FORBIDDEN_IDS)
            self.assertEqual(m["epilogue_build_id"], EPILOGUE_ID)
            self.assertNotEqual(m["partial_symbol"], m["epilogue_symbol"])
            self.assertEqual(m["rpc_total"], 2)
            self.assertTrue(m["wscale_and_sumw_same_blob"])
            self.assertTrue(m["bias_on_host_after_epilogue"])
            self.assertEqual(m["silicon_numerics"], "not_tested")
            self.assertEqual(set(m["forbidden"].values()), {False})

    def test_M_values(self):
        self.assertEqual(_load("Q8_M1")["M"], 1)
        self.assertEqual(_load("Q8_M28")["M"], 28)


class TestCanonicalBinding(unittest.TestCase):
    @unittest.skipUnless(_present(B_CANON_COMMIT), "no B canonical")
    def test_eleven_hashes_bound_verbatim(self):
        g = _golden()
        for c in CASES:
            m, ge = _load(c), _golden()[c]
            for sk, gk in _HASH_MAP.items():
                self.assertEqual(m["hashes"][sk], ge["hashes"][gk], f"{c}.{sk}")
            for k in ("layout", "M", "N", "K", "D"):
                self.assertEqual(m[k], ge[k], f"{c}.{k}")


class TestAgainstWorkerBRealValidator(unittest.TestCase):
    def setUp(self):
        if not _present(B_SCHEMA_COMMIT):
            self.skipTest("no B schema commit")
        self.sch = _b_schema()

    def test_both_pass(self):
        self.assertEqual(self.sch.SCHEMA_ID, SCHEMA)
        for c in CASES:
            self.assertEqual(self.sch.validate_projection_manifest(_load(c)), [], c)

    def test_zp_s8_domain_rejected(self):
        m = {**_load("Q8_M1"), "activation_zero_point_domain": "int8"}
        self.assertTrue(self.sch.validate_projection_manifest(m))

    def test_old_partial_id_rejected(self):
        m = {**_load("Q8_M1"),
             "partial_build_id": "72575b673d1b6eb6888b62ef4152e108"}
        self.assertTrue(self.sch.validate_projection_manifest(m))

    def test_correction_owner_drift_rejected(self):
        for bad in ("host", "epilogue"):
            m = {**_load("Q8_M28"), "correction_owner": bad}
            self.assertTrue(self.sch.validate_projection_manifest(m))

    def test_rpc_not_two_rejected(self):
        for bad in (1, 3):
            m = {**_load("Q8_M1"), "rpc_total": bad}
            self.assertTrue(self.sch.validate_projection_manifest(m))

    def test_bias_order_and_sameblob_rejected(self):
        self.assertTrue(self.sch.validate_projection_manifest(
            {**_load("Q8_M1"), "bias_on_host_after_epilogue": False}))
        self.assertTrue(self.sch.validate_projection_manifest(
            {**_load("Q8_M1"), "wscale_and_sumw_same_blob": False}))

    def test_partial_equal_epilogue_id_rejected(self):
        m = {**_load("Q8_M1"), "partial_build_id": EPILOGUE_ID}
        self.assertTrue(self.sch.validate_projection_manifest(m))


if __name__ == "__main__":
    unittest.main()
