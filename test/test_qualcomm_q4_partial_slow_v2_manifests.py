"""A-Q4.1a v2 re-issue: the six int4 PATH_SLOW manifests conform to B's v2 schema.

Worker-B versioned the frozen int4 correction contract into
``gapb.q4_partial_artifact.v2`` (``14624d22``): v2 = v1 fields + the REQUIRED
``correction`` block, and the T4 silicon gate accepts v2 ONLY. A re-issues the six
Q4-slow manifests as v2 in a NEW board-only directory; the historical v1 directory
is untouched (parseable history, refused at the silicon gate). Compiler source,
build id, canonical hashes and the public API are unchanged -- only the manifest
declaration is versioned.

Hard gates here: every v2 manifest passes B's REAL ``validate_q4_manifest_v2`` and
``validate_for_q4_t4``; the correction block equals B's frozen contract verbatim
(no aliases, no extras); a v1 cannot impersonate a v2; a missing/dropped/drifted/
extra correction field is refused; the board dir holds v2 only; and the build id /
hashes / symbol / canonical blob are identical to the historical v1 handoff.
"""

from __future__ import annotations

import json
import subprocess
import types
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
V2 = HERE / "qualcomm_aq41a_v2_manifests"      # the formal board directory (v2 only)
V1 = HERE / "qualcomm_aq41a_manifests"         # historical v1 handoff (untouched)
CANON = json.loads((V2 / "q4_canonical_evidence.json").read_text())["cases"]
CASES = ["S0_coord", "S0_extreme", "S1_coord", "S1_extreme",
         "S2_coord", "S2_extreme"]
CASE_SHAPE = {"S0_coord": (1, 64, 256), "S0_extreme": (1, 64, 256),
              "S1_coord": (1, 128, 512), "S1_extreme": (1, 128, 512),
              "S2_coord": (4, 128, 512), "S2_extreme": (4, 128, 512)}
SCHEMA_V2 = "gapb.q4_partial_artifact.v2"
Q4_SLOW_BUILD_ID = "d2e31b54a5176705df3e07bc3043a144"
Q8_SLOW_BUILD_ID = "72575b673d1b6eb6888b62ef4152e108"
Q8_FAST_BUILD_ID = "8c440af7518f8956b9afe19b1e16c7dd"
EPILOGUE_BUILD_ID = "1bad9fa393cb3975518b883bdeae6a6e"
COMPILER_COMMIT = "0296e7b223513641075fcd788c56edbc63057222"
B_COMMIT = "14624d22"  # Worker-B's frozen v2 schema closeout

# B's frozen correction contract, transcribed for the local field-drift controls;
# the AUTHORITATIVE check is against B's real validator (loaded below).
CORRECTION_CONTRACT = {
    "logical_range": [-8, 7],
    "stored_nibble": "logical+8",
    "body_length": "K*N/2",
    "correction_owner": "partial_kernel",
    "correction": "-8*sum_act_per_m_d",
    "partial_is_logical_int32": True,
    "blob_sumw_consumed": False,
}


def _load(case: str, d: Path = V2) -> dict:
    return json.loads((d / f"{case}.json").read_text())


def _b_schema_available() -> bool:
    r = subprocess.run(["git", "cat-file", "-e", f"{B_COMMIT}^{{commit}}"],
                       cwd=HERE, capture_output=True)
    return r.returncode == 0


def _b_validator():
    src = subprocess.run(
        ["git", "show", f"{B_COMMIT}:test/gapb_groundtruth/q4_schema.py"],
        cwd=HERE, capture_output=True, text=True, check=True).stdout
    mod = types.ModuleType("q4_schema_b_v2")
    exec(compile(src, "q4_schema_b_v2", "exec"), mod.__dict__)
    return mod


class TestSixV2ManifestsStructural(unittest.TestCase):
    def test_exactly_six_in_board_dir(self):
        self.assertEqual(sorted(p.stem for p in V2.glob("S*.json")),
                         sorted(CASES))

    def test_board_dir_is_v2_only(self):
        for p in V2.glob("S*.json"):
            self.assertEqual(json.loads(p.read_text())["schema"], SCHEMA_V2, p.name)

    def test_correction_block_is_verbatim_no_extras(self):
        for c in CASES:
            corr = _load(c)["correction"]
            self.assertEqual(corr, CORRECTION_CONTRACT,
                             f"{c}: correction != frozen contract (verbatim)")
            self.assertEqual(set(corr), set(CORRECTION_CONTRACT),
                             f"{c}: correction has alias/extra keys")

    def test_identity_fields_pinned(self):
        for c in CASES:
            m = _load(c)
            mm, nn, kk = CASE_SHAPE[c]
            self.assertEqual(m["compiler_commit"], COMPILER_COMMIT)
            self.assertEqual(m["build_id"], Q4_SLOW_BUILD_ID)
            self.assertEqual(m["layout_id"], 2)
            self.assertEqual(m["blob"]["body_length"], kk * nn // 2)
            self.assertEqual((m["M"], m["N"], m["K"]), (mm, nn, kk))
            self.assertEqual(m["output_shape"], [mm, kk // 256, nn])
            self.assertEqual(m["output_order"], "[m][d][n]")

    def test_build_id_distinct_from_q8_and_epilogue(self):
        self.assertNotIn(Q4_SLOW_BUILD_ID,
                         (Q8_SLOW_BUILD_ID, Q8_FAST_BUILD_ID, EPILOGUE_BUILD_ID))

    def test_blob_binds_worker_b_canonical_verbatim(self):
        for c in CASES:
            b, ce = _load(c)["blob"], CANON[c]
            for k in ("full_sha256", "body_sha256", "scale_meta_sha256",
                      "sumw_meta_sha256"):
                self.assertEqual(b[k], ce[k], f"{c}.blob.{k}")
            self.assertEqual(b["body_offset"], ce["body_offset"])
            self.assertEqual(b["body_length"], ce["body_bytes"])
            self.assertNotEqual(b["full_sha256"], b["body_sha256"])


class TestIdentityInvariantVsHistoricalV1(unittest.TestCase):
    """build id / hashes / symbol / blob / compiler_commit are unchanged from the
    historical v1 handoff -- only the schema string and the correction block move."""

    def test_only_schema_and_correction_differ(self):
        for c in CASES:
            a, b = _load(c, V1), _load(c, V2)
            self.assertEqual(a["build_id"], b["build_id"], c)
            self.assertEqual(a["hashes"], b["hashes"], c)
            self.assertEqual(a["generated_symbol"], b["generated_symbol"], c)
            self.assertEqual(a["blob"], b["blob"], c)
            self.assertEqual(a["compiler_commit"], b["compiler_commit"], c)
            self.assertEqual(a["schema"], "gapb.q4_partial_artifact.v1")
            self.assertEqual(b["schema"], SCHEMA_V2)


class TestAgainstWorkerBRealV2Validator(unittest.TestCase):
    """The authoritative gates: B's own frozen v2 validator + T4 silicon gate."""

    def setUp(self):
        if not _b_schema_available():
            self.skipTest(f"Worker-B commit {B_COMMIT} not in the object store")
        self.b = _b_validator()

    def test_v2_and_t4_accept_all_six(self):
        self.assertEqual(self.b.SCHEMA_ID_Q4_V2, SCHEMA_V2)
        for c in CASES:
            self.assertEqual(self.b.validate_q4_manifest_v2(_load(c)), [], c)
            self.assertEqual(self.b.validate_for_q4_t4(_load(c)), [], c)

    def test_v1_schema_is_refused_at_the_t4_gate(self):
        # the historical v1 manifest parses as v1 but is refused at silicon
        m = _load("S0_coord", V1)
        self.assertNotEqual(self.b.validate_for_q4_t4(m), [])

    def test_v1_impersonating_v2_is_rejected(self):
        # v1 body (no correction) with the schema string flipped to v2
        m = _load("S0_coord", V1)
        m = {**m, "schema": SCHEMA_V2}
        m.pop("correction", None)
        errs = self.b.validate_q4_manifest_v2(m)
        self.assertTrue(any("correction" in e for e in errs), errs)

    def test_missing_correction_block_rejected(self):
        m = {k: v for k, v in _load("S0_coord").items() if k != "correction"}
        self.assertTrue(self.b.validate_q4_manifest_v2(m))

    def test_any_correction_field_drift_rejected(self):
        for key, bad in (("correction_owner", "epilogue"),
                         ("correction", "+8*sum_act_per_m_d"),
                         ("blob_sumw_consumed", True),
                         ("partial_is_logical_int32", False),
                         ("stored_nibble", "logical-8"),
                         ("logical_range", [0, 15])):
            m = _load("S1_coord")
            m["correction"] = {**CORRECTION_CONTRACT, key: bad}
            self.assertTrue(self.b.validate_q4_manifest_v2(m),
                            f"drifted correction.{key}={bad!r} should be rejected")

    def test_extra_correction_key_rejected(self):
        m = _load("S1_coord")
        m["correction"] = {**CORRECTION_CONTRACT, "owner": "partial_kernel"}
        self.assertTrue(self.b.validate_q4_manifest_v2(m),
                        "unknown extra correction key should be rejected")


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
