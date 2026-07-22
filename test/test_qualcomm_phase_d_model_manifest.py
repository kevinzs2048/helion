"""D-A3.2: validate the frozen 48-projection GPT-2 model manifests (Q8/Q4).

Torch-free structural checks over the committed manifest JSONs plus fail-loud
tests of the emitter. The cross-check against Worker-B's real schema validator
(assert_projection_evidence / assert_blob_identity / assert_forward_summary /
assert_counts) is run in the D-A3.2 handoff evidence, board-free; here we guard
the frozen artifacts so CI catches drift without B's worktree.
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from helion._compiler.qualcomm import phase_d_model as pdm
from helion._compiler.qualcomm import phase_d_model_manifest as mm

_DIR = (Path(mm.__file__).parent / "phase_d_model_manifests")
_FROZEN_PARTIAL = {"q8": "e654b0ccb69d8b9e303d31b69e49404c",
                   "q4": "807eb63ccc5d9c3c2d25fa0a04bab0ad"}
_EPILOGUE = "1bad9fa393cb3975518b883bdeae6a6e"


def _load(dtype):
    layout = "Q8" if dtype == "q8" else "Q4"
    return json.loads((_DIR / f"{layout}_model_manifest.json").read_text())


class TestFrozenModelManifests(unittest.TestCase):
    def test_48_distinct_modules_shapes_and_hashes(self):
        for dtype in ("q8", "q4"):
            man = _load(dtype)
            mods = man["modules"]
            self.assertEqual(len(mods), 48)
            # every full name present exactly once, keyed by transformer.h.L.module
            expected = {mm.full_module_name(li, m)
                        for li in range(pdm.N_LAYERS)
                        for m in pdm.PROJECTIONS_PER_LAYER}
            self.assertEqual(set(mods), expected)
            # 12 layers have DISTINCT weights -> 48 distinct packed bodies
            bodies = {m["packed_body_sha256"] for m in mods.values()}
            self.assertEqual(len(bodies), 48)
            for fn, m in mods.items():
                k, n = pdm.PROJECTION_SHAPE[m["module"]]
                self.assertEqual((m["K"], m["N"]), (k, n))
                self.assertEqual(m["D"], k // mm.K_BLOCK)
                for h in ("input_blob_sha256", "packed_body_sha256",
                          "wscale_sha256", "sumw_sha256", "bias_sha256"):
                    self.assertEqual(len(m[h]), 64)

    def test_frozen_artifact_identity(self):
        for dtype in ("q8", "q4"):
            man = _load(dtype)
            ai = man["artifact_identity"]
            self.assertEqual(ai["partial_build_id"], _FROZEN_PARTIAL[dtype])
            self.assertEqual(ai["epilogue_build_id"], _EPILOGUE)
            self.assertEqual(ai["weight_midpoint_correction"], dtype == "q4")
            self.assertEqual(ai["sumw_semantics"],
                             "logical_int4" if dtype == "q4" else "logical_int8")

    def test_counts_and_rpc_contract(self):
        for dtype in ("q8", "q4"):
            c = _load(dtype)["counts"]
            self.assertEqual(c["forwards_per_prompt"], 16)
            self.assertEqual(c["projections_per_forward"], 48)
            self.assertEqual(c["proj_calls_per_prompt"], 768)
            self.assertEqual(c["rpc_per_prompt_device"], 1536)
            self.assertEqual(c["kv_seqlen_formula"], "prompt_len + 15")

    def test_execution_contract_is_three_way_device(self):
        for dtype in ("q8", "q4"):
            ec = _load(dtype)["execution_contract"]
            self.assertEqual(ec["gate"], "device")
            self.assertEqual(set(ec["fields"]),
                             {"execution", "partial_execution",
                              "epilogue_execution"})

    def test_lm_head_is_host_tail_reference(self):
        for dtype in ("q8", "q4"):
            lm = _load(dtype)["lm_head"]
            self.assertEqual(lm["status"], "host_tail_reference")
            self.assertFalse(lm["compiler"])
            self.assertEqual(lm["N"], 50257)

    def test_q4_long_acceptance_blocked_never_passing(self):
        q4 = _load("q4")
        self.assertEqual(q4["acceptance"]["Q4_long"], "blocked")
        self.assertEqual(q4["acceptance"]["Q4_short"], "passing")
        self.assertEqual(q4["acceptance"]["Q4_mid"], "passing")
        q8 = _load("q8")
        self.assertTrue(all(v == "passing" for v in q8["acceptance"].values()))

    def test_model_fingerprint_and_schema(self):
        for dtype in ("q8", "q4"):
            man = _load(dtype)
            self.assertEqual(man["schema"], mm.SCHEMA_ID)
            self.assertEqual(man["model_id"], mm.MODEL_ID)
            self.assertEqual(len(man["model_state_sha256"]), 64)
        # both dtypes bind the SAME model fingerprint
        self.assertEqual(_load("q8")["model_state_sha256"],
                         _load("q4")["model_state_sha256"])


class TestEmitterFailLoud(unittest.TestCase):
    def _assets(self):
        # minimal well-formed 48-entry asset map (hashes are placeholders)
        a = {}
        for li in range(pdm.N_LAYERS):
            for m in pdm.PROJECTIONS_PER_LAYER:
                k, n = pdm.PROJECTION_SHAPE[m]
                a[mm.full_module_name(li, m)] = {
                    "K": k, "N": n, "D": k // mm.K_BLOCK,
                    "input_blob_sha256": "0" * 64, "packed_body_sha256": "1" * 64,
                    "wscale_sha256": "2" * 64, "sumw_sha256": "3" * 64,
                    "bias_sha256": "4" * 64, "blob_total_bytes": 1}
        return a

    def test_good_assets_emit(self):
        man = mm.emit_model_manifest("q8", self._assets(),
                                     model_state_sha256="a" * 64,
                                     compiler_commit="deadbeef")
        self.assertEqual(len(man["modules"]), 48)

    def test_missing_module_rejected(self):
        a = self._assets()
        a.pop(mm.full_module_name(0, "attn.c_attn"))
        with self.assertRaises(ValueError):
            mm.emit_model_manifest("q8", a, model_state_sha256="a" * 64,
                                   compiler_commit="x")

    def test_wrong_shape_rejected(self):
        a = self._assets()
        a[mm.full_module_name(0, "attn.c_attn")]["N"] = 9999
        with self.assertRaises(ValueError):
            mm.emit_model_manifest("q8", a, model_state_sha256="a" * 64,
                                   compiler_commit="x")

    def test_bad_dtype_rejected(self):
        with self.assertRaises(ValueError):
            mm.emit_model_manifest("int3", self._assets(),
                                   model_state_sha256="a" * 64, compiler_commit="x")


if __name__ == "__main__":
    unittest.main()
