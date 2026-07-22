"""A-Q8.1b.2: host guards for the six FAST manifests (gapb.q8_partial_fast_artifact.v1).

Host-only. B owns the authoritative judge (test/gapb_groundtruth/fast_disasm_judge.py,
commit 92b593e5) and re-measures the real object; these guards check A's shipped
manifests against the frozen fast contract locally so a drift is caught before B
sees it. No board, no numerics, no change to the slow assets.
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
FAST_MD = HERE / "qualcomm_aq81b_manifests"
CANON = json.loads(
    (HERE / "qualcomm_aq81_manifests" / "canonical_blobs.json").read_text())["cases"]

SCHEMA_FAST = "gapb.q8_partial_fast_artifact.v1"
SLOW_ID = "72575b673d1b6eb6888b62ef4152e108"
FAST_ID = "8c440af7518f8956b9afe19b1e16c7dd"
SYMBOL = "_hexkl_q8_partial_helion_matmul_u8_i8"
COMPILER_COMMIT = "861f0966d395939a31b29a861ecf555838f49b66"
FROZEN = {"vrmpy": 4, "vmem": 6, "qf32": 0, "sfadd": 0, "sfmpy": 0, "fma": 0,
          "call": 0, "scalar_mac": 0}
SHAPES = {"S0": (1, 64, 256), "S1": (1, 128, 512), "S2": (4, 128, 512)}
CASES = ["S0_coord", "S0_extreme", "S1_coord", "S1_extreme",
         "S2_coord", "S2_extreme"]
REQ = ("schema", "path", "compiler_commit", "manifest_commit", "fast_build_id",
       "slow_build_id", "target_symbol", "source_origin", "mode", "arch",
       "layout_id", "layout_version", "output_order", "hashes", "disasm_counts",
       "M", "N", "K", "D", "output_shape", "golden_case", "blob")
REQ_HASHES = ("generated_source", "kernel", "adapter", "spec", "ir", "artifact")
REQ_BLOB = ("full_sha256", "body_sha256", "body_offset", "body_length",
            "scale_meta_sha256", "sumw_meta_sha256")


def _local_validate(m: dict) -> list[str]:
    """A local mirror of B's frozen fast-contract invariants (structure only)."""
    e = []
    if m.get("schema") != SCHEMA_FAST:
        return [f"schema {m.get('schema')!r}"]
    for k in REQ:
        if k not in m:
            e.append(f"missing {k}")
    if e:
        return e
    if m["path"] != "fast":
        e.append("path!=fast")
    if m["fast_build_id"] == m["slow_build_id"]:
        e.append("fast==slow build id")
    if m["slow_build_id"] != SLOW_ID:
        e.append("slow id wrong")
    if m["target_symbol"] != SYMBOL or not m["target_symbol"].startswith(
            "_hexkl_q8_partial_helion_"):
        e.append("target_symbol wrong")
    if m["target_symbol"] == "q8_partial_hvx":
        e.append("mode-10 literal symbol")
    if m["source_origin"] != "helion_region_lowering":
        e.append("source_origin wrong")
    if m["mode"] != 256 or m["arch"] != "v73":
        e.append("mode/arch wrong")
    for h in REQ_HASHES:
        if h not in m["hashes"]:
            e.append(f"hashes.{h} missing")
    for b in REQ_BLOB:
        if b not in m["blob"]:
            e.append(f"blob.{b} missing")
    if m["blob"].get("full_sha256") == m["blob"].get("body_sha256"):
        e.append("full==body sha")
    for k, want in FROZEN.items():
        if m["disasm_counts"].get(k) != want:
            e.append(f"disasm_counts.{k}!={want}")
    if m["output_shape"] != [m["M"], m["D"], m["N"]]:
        e.append("output_shape")
    if m["D"] != m["K"] // 256:
        e.append("D")
    return e


def _load(case):
    return json.loads((FAST_MD / f"{case}.json").read_text())


class TestSixFastManifests(unittest.TestCase):
    def test_all_six_present_and_valid(self):
        for c in CASES:
            self.assertTrue((FAST_MD / f"{c}.json").exists(), c)
            self.assertEqual(_local_validate(_load(c)), [], c)

    def test_shape_and_case_binding(self):
        for c in CASES:
            m = _load(c)
            self.assertEqual((m["M"], m["N"], m["K"]), SHAPES[c.split("_")[0]])
            self.assertEqual(m["golden_case"], c)
            self.assertEqual(m["output_order"], "[m][d][n]")

    def test_blob_is_canonical_and_matches_slow_manifest_fields(self):
        for c in CASES:
            m = _load(c)
            for f in REQ_BLOB:
                self.assertEqual(m["blob"][f], CANON[c][f], f"{c}.blob.{f}")
            slow = json.loads(
                (HERE / "qualcomm_aq81_manifests" / f"{c}.json").read_text())
            self.assertEqual(m["blob"], slow["blob"],
                             f"{c}: fast blob must byte-match the slow blob")

    def test_six_share_fast_build_id_distinct_from_slow(self):
        ids = {_load(c)["fast_build_id"] for c in CASES}
        self.assertEqual(ids, {FAST_ID})
        self.assertNotIn(SLOW_ID, ids)

    def test_disasm_counts_are_the_frozen_set(self):
        for c in CASES:
            self.assertEqual(_load(c)["disasm_counts"], FROZEN, c)

    def test_compiler_commit_is_the_fast_source(self):
        for c in CASES:
            self.assertEqual(_load(c)["compiler_commit"], COMPILER_COMMIT, c)

    def test_manifests_match_a_fresh_descriptor(self):
        import os
        if not os.environ.get("HEXAGON_SDK_ROOT"):
            self.skipTest("HEXAGON_SDK_ROOT not set")
        from helion._compiler.qualcomm import q8_partial_jit as jit
        for c in CASES:
            m = _load(c)
            d = jit.build_descriptor(*SHAPES[c.split("_")[0]], "fast")
            self.assertEqual(m["hashes"], d["hashes"], c)
            self.assertEqual(m["fast_build_id"], d["build_id"], c)
            self.assertEqual(m["target_symbol"], d["symbol"], c)


class TestFastManifestRejectionMatrix(unittest.TestCase):
    """point 6: each corruption is caught by the frozen contract."""

    def _valid(self):
        return _load("S1_coord")

    def test_slow_schema_impersonating_fast(self):
        m = self._valid()
        m["schema"] = "gapb.q8_partial_artifact.v2"
        self.assertTrue(_local_validate(m))

    def test_fast_build_id_equal_to_slow(self):
        m = self._valid()
        m["fast_build_id"] = SLOW_ID
        self.assertIn("fast==slow build id", _local_validate(m))

    def test_missing_vrmpy(self):
        m = self._valid()
        m["disasm_counts"] = {**FROZEN, "vrmpy": 0}
        self.assertTrue(any("vrmpy" in e for e in _local_validate(m)))

    def test_float_or_qf32_or_call_nonzero(self):
        for k in ("qf32", "sfadd", "sfmpy", "fma", "call", "scalar_mac"):
            m = self._valid()
            m["disasm_counts"] = {**FROZEN, k: 1}
            self.assertTrue(any(k in e for e in _local_validate(m)), k)

    def test_wrong_symbol_path_or_source_origin(self):
        for key, bad in (("target_symbol", "q8_partial_hvx"),
                         ("path", "slow"),
                         ("source_origin", "handwritten")):
            m = self._valid()
            m[key] = bad
            self.assertTrue(_local_validate(m), key)

    def test_full_equals_body_impersonation(self):
        m = self._valid()
        m["blob"] = {**m["blob"], "full_sha256": m["blob"]["body_sha256"]}
        self.assertIn("full==body sha", _local_validate(m))

    def test_missing_required_field(self):
        for k in ("compiler_commit", "manifest_commit", "hashes", "blob",
                  "disasm_counts", "fast_build_id"):
            m = self._valid()
            del m[k]
            self.assertTrue(_local_validate(m), k)


if __name__ == "__main__":
    unittest.main()
