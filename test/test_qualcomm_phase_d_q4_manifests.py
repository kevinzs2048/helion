"""D-A2 Part 2: the two Q4 real-c_fc projection board manifests.

Q4_M1 / Q4_M28 for real GPT-2 layer-0 mlp.c_fc, declared against Worker-B's Q4
schema (phase_d.gpt2_projection_codegen_q4.v1, 04e65fb1) and canonical (3b6603b6).
Each binds B's eleven canonical hashes verbatim and the real D-A2 Q4 double-
corrected partial + accepted epilogue identities, with the full double-correction
contract in the correction block. Worker-B (D-B2) owns the QCS8550 verdict.
"""

from __future__ import annotations

import json
import subprocess
import types
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
MD = HERE / "qualcomm_phase_d_q4_manifests"
CASES = ["Q4_M1", "Q4_M28"]
SCHEMA = "phase_d.gpt2_projection_codegen_q4.v1"
COMPILER_COMMIT = "d0d0b846ab7f4b5ae1601ac50d8e7bf6b705981a"
PARTIAL_ID = "807eb63ccc5d9c3c2d25fa0a04bab0ad"
EPILOGUE_ID = "1bad9fa393cb3975518b883bdeae6a6e"
FORBIDDEN_IDS = {"d2e31b54a5176705df3e07bc3043a144",
                 "30266ae9cefbd1bf18c365e120736d09",
                 "e654b0ccb69d8b9e303d31b69e49404c",  # Phase-D Q8 corrected
                 "72575b673d1b6eb6888b62ef4152e108",
                 "8c440af7518f8956b9afe19b1e16c7dd", EPILOGUE_ID}
CORRECTION = {"stored_nibble": "logical+8", "logical_range": [-8, 7],
              "weight_midpoint_correction": "-8*sum_act_per_m_d",
              "activation_zero_point_correction": "-zp_u8*logical_sumw",
              "correction_owner": "partial_kernel", "sumw_semantics": "logical_int4",
              "sumw_consumed_by_partial": True, "sumw_consumed_by_epilogue": False}
B_SCHEMA_COMMIT = "04e65fb1"
B_CANON_COMMIT = "3b6603b6"
_HASH_MAP = {"act_u8": "act_u8", "blob": "hpk1_blob", "body": "packed",
             "scale": "wscale", "sumw": "logical_sumw", "ascale": "ascale",
             "zp_u8": "zp_u8", "bias": "bias",
             "corrected_partial": "corrected_partial", "prebias": "prebias",
             "postbias": "postbias"}


def _load(c):
    return json.loads((MD / f"{c}.json").read_text())


def _present(sha):
    return subprocess.run(["git", "cat-file", "-e", f"{sha}^{{commit}}"],
                          cwd=HERE, capture_output=True).returncode == 0


def _b_schema():
    src = subprocess.run(
        ["git", "show",
         f"{B_SCHEMA_COMMIT}:test/qualcomm_phase_d/phase_d_projection_schema_q4.py"],
        cwd=HERE, capture_output=True, text=True, check=True).stdout
    m = types.ModuleType("q4sch")
    exec(compile(src, "q4sch", "exec"), m.__dict__)
    return m


def _golden():
    return {e["name"]: e for e in json.loads(subprocess.run(
        ["git", "show",
         f"{B_CANON_COMMIT}:test/qualcomm_phase_d/cfc_golden/manifest.json"],
        cwd=HERE, capture_output=True, text=True, check=True).stdout)["cases"]}


class TestTwoQ4ManifestsStructural(unittest.TestCase):
    def test_exactly_two_q4_separate_dir(self):
        self.assertEqual(sorted(p.stem for p in MD.glob("Q4_*.json")), CASES)
        # not mixed with Q8
        self.assertFalse((MD / "Q8_M1.json").exists())

    def test_frozen_identity_and_correction(self):
        for c in CASES:
            m = _load(c)
            self.assertEqual(m["schema"], SCHEMA)
            self.assertEqual(m["layout"], "Q4")
            self.assertEqual(m["layout_id"], 2)
            self.assertEqual((m["N"], m["K"], m["D"]), (3072, 768, 3))
            self.assertEqual(m["body_length"], 768 * 3072 // 2)
            self.assertEqual(m["compiler_commit"], COMPILER_COMMIT)
            self.assertEqual(m["partial_build_id"], PARTIAL_ID)
            self.assertNotIn(m["partial_build_id"], FORBIDDEN_IDS)
            self.assertEqual(m["epilogue_build_id"], EPILOGUE_ID)
            self.assertNotEqual(m["partial_symbol"], m["epilogue_symbol"])
            self.assertEqual(m["correction"], CORRECTION)
            self.assertEqual(m["rpc_total"], 2)
            self.assertEqual(m["activation_zero_point_domain"], "uint8")
            self.assertEqual(set(m["forbidden"]),
                             {"mode16", "mode17", "mode18", "old_q4_partial",
                              "handwritten", "host_fallback"})
            self.assertEqual(set(m["forbidden"].values()), {False})
            self.assertEqual(m["silicon_numerics"], "not_tested")

    def test_M_values(self):
        self.assertEqual(_load("Q4_M1")["M"], 1)
        self.assertEqual(_load("Q4_M28")["M"], 28)


class TestCanonicalBinding(unittest.TestCase):
    @unittest.skipUnless(_present(B_CANON_COMMIT), "no B canonical")
    def test_eleven_hashes_bound_verbatim(self):
        for c in CASES:
            m, ge = _load(c), _golden()[c]
            for sk, gk in _HASH_MAP.items():
                self.assertEqual(m["hashes"][sk], ge["hashes"][gk], f"{c}.{sk}")


class TestAgainstWorkerBRealQ4Validator(unittest.TestCase):
    def setUp(self):
        if not _present(B_SCHEMA_COMMIT):
            self.skipTest("no B Q4 schema commit")
        self.sch = _b_schema()

    def test_both_pass(self):
        self.assertEqual(self.sch.SCHEMA_ID_Q4, SCHEMA)
        for c in CASES:
            self.assertEqual(self.sch.validate_q4_projection_manifest(_load(c)), [], c)

    def test_stored_nibble_sumw_rejected(self):
        m = _load("Q4_M1")
        m["correction"] = {**m["correction"], "sumw_semantics": "stored_nibble"}
        self.assertTrue(self.sch.validate_q4_projection_manifest(m))

    def test_missing_a_correction_rejected(self):
        m = _load("Q4_M1")
        m["correction"] = {**m["correction"],
                           "weight_midpoint_correction": "none"}
        self.assertTrue(self.sch.validate_q4_projection_manifest(m))

    def test_old_or_q8_partial_id_rejected(self):
        for bad in ("d2e31b54a5176705df3e07bc3043a144",   # Gap B Q4 slow
                    "e654b0ccb69d8b9e303d31b69e49404c"):   # Phase-D Q8
            m = {**_load("Q4_M1"), "partial_build_id": bad}
            self.assertTrue(self.sch.validate_q4_projection_manifest(m))

    def test_body_length_and_rpc_and_bias_rejected(self):
        self.assertTrue(self.sch.validate_q4_projection_manifest(
            {**_load("Q4_M1"), "body_length": 768 * 3072}))       # not K*N/2
        self.assertTrue(self.sch.validate_q4_projection_manifest(
            {**_load("Q4_M1"), "rpc_total": 1}))
        self.assertTrue(self.sch.validate_q4_projection_manifest(
            {**_load("Q4_M1"), "bias_on_host_after_epilogue": False}))

    def test_q8_schema_string_rejected(self):
        m = {**_load("Q4_M1"), "schema": "phase_d.gpt2_projection_codegen.v1"}
        self.assertTrue(self.sch.validate_q4_projection_manifest(m))


if __name__ == "__main__":
    unittest.main()
