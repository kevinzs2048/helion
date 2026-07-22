"""D-A3: the 48-projection GPT-2 compiler backend (board-free forward + counts).

Drives 12 layers x {attn.c_attn, attn.c_proj, mlp.c_fc, mlp.c_proj} = 48
projections through the model backend with a shared HostRefRunner, and verifies
the model-level contract: exactly 48 compiler projections, each 2 RPCs (96 total),
one shape-agnostic corrected-partial build id per dtype reused across all four
shapes, the shared epilogue, no host fallback / handwritten, and lm_head recorded
as host_tail_reference (not a compiler projection). Numeric correctness of the
projections is covered by the D-A1/D-A2 canonical tests; the full transformer
reference (attention/LN/GELU/KV) is Worker-B's D-B3.
"""

from __future__ import annotations

import unittest

import numpy as np
import torch

from helion._compiler.qualcomm import pack_format as pf
from helion._compiler.qualcomm import phase_d_model as pdm
from helion._compiler.qualcomm import phase_d_projection as pdp

_LAYOUT = {"q8": pf.LAYOUT_HELION_Q8X4X2_KBLOCK_V1,
           "q4": pf.LAYOUT_HELION_Q4X4X2_KBLOCK_V1}


def _blob_and_inputs(dtype, K, N, M, seed):
    rng = np.random.default_rng(seed)
    act = np.ascontiguousarray(rng.integers(0, 256, (M, K), np.uint8))
    if dtype == "q8":
        wlog = rng.integers(-40, 40, (K, N)).astype(np.int8)
    else:
        wlog = rng.integers(-8, 8, (K, N)).astype(np.int8)
    wscale = (rng.random((K // 256, N)).astype(np.float32) * 0.03 + 2**-10)
    blob = bytes(pf.build_blob(torch.from_numpy(wlog), torch.from_numpy(wscale),
                               layout_id=_LAYOUT[dtype]))
    ascale = (rng.random(M).astype(np.float32) * 0.03 + 2**-10)
    azp = rng.integers(0, 256, M).astype(np.int32)
    bias = (rng.random(N).astype(np.float32) - 0.5) * 0.1
    return act, blob, ascale, azp, bias


class TestArtifactIdentityTable(unittest.TestCase):
    def test_one_partial_id_reused_across_four_shapes(self):
        for dtype, pid in (("q8", "e654b0ccb69d8b9e303d31b69e49404c"),
                           ("q4", "807eb63ccc5d9c3c2d25fa0a04bab0ad")):
            t = pdm.artifact_identity_table(dtype)
            self.assertTrue(t["partial_build_id_reused_across_shapes"])
            self.assertEqual(t["distinct_partial_build_ids"], [pid])
            self.assertEqual(len(t["rows"]), 4)
            for row in t["rows"].values():
                self.assertEqual(row["partial_build_id"], pid)
                self.assertEqual(row["epilogue_build_id"],
                                 "1bad9fa393cb3975518b883bdeae6a6e")

    @unittest.skipUnless(__import__("os").environ.get("HEXAGON_SDK_ROOT"),
                         "no SDK")
    def test_identity_matches_a_fresh_rebuild(self):
        for dtype in ("q8", "q4"):
            self.assertTrue(pdm.verify_artifact_identity(dtype)["matches_frozen"])


class TestFortyEightProjectionForward(unittest.TestCase):
    def _forward(self, dtype, M=2):
        # one static blob per shape, reused across the 12 layers (contract test;
        # per-layer weights are the board run's concern)
        blobs = {mod: _blob_and_inputs(dtype, K, N, M, i)
                 for i, (mod, (K, N)) in enumerate(pdm.PROJECTION_SHAPE.items())}
        backend = pdm.GPT2CompilerBackend(pdp.HostRefRunner(), dtype)
        for layer in range(pdm.N_LAYERS):
            backend.record_host_boundary("layernorm", layer, "ln_1")
            for module in pdm.PROJECTIONS_PER_LAYER:
                act, blob, ascale, azp, bias = blobs[module]
                _K, N = pdm.PROJECTION_SHAPE[module]
                backend.run_projection(layer, module, act, blob, ascale, azp,
                                       bias, N)
                if module == "mlp.c_fc":
                    backend.record_host_boundary("gelu", layer)
            backend.record_host_boundary("attention_softmax", layer)
        backend.record_lm_head(M=M)
        return backend

    def test_q8_forward_contract(self):
        b = self._forward("q8")
        s = b.ev.summary()
        self.assertEqual(s["n_compiler_projections"], 48)
        self.assertEqual(s["total_rpc"], 96)                     # 48 x 2
        self.assertEqual(s["distinct_partial_build_ids"],
                         ["e654b0ccb69d8b9e303d31b69e49404c"])   # one reused id
        self.assertEqual(s["distinct_epilogue_build_ids"],
                         ["1bad9fa393cb3975518b883bdeae6a6e"])
        self.assertFalse(s["any_host_fallback"])
        self.assertFalse(s["any_handwritten"])

    def test_q4_forward_contract(self):
        b = self._forward("q4")
        s = b.ev.summary()
        self.assertEqual(s["n_compiler_projections"], 48)
        self.assertEqual(s["total_rpc"], 96)
        self.assertEqual(s["distinct_partial_build_ids"],
                         ["807eb63ccc5d9c3c2d25fa0a04bab0ad"])
        self.assertFalse(s["any_host_fallback"])

    def test_per_projection_evidence_complete(self):
        b = self._forward("q8")
        # 4 modules x 12 layers, each with its layer/module and 2 RPCs
        seen_modules = {(p["layer"], p["module"]) for p in b.ev.compiler_projections}
        self.assertEqual(len(seen_modules), 48)
        for p in b.ev.compiler_projections:
            self.assertIn(p["module"], pdm.PROJECTIONS_PER_LAYER)
            self.assertIn(p["layer"], range(12))
            self.assertEqual(p["dtype"], "q8")
            self.assertEqual(p["rpc_total"], 2)
            self.assertEqual(p["correction_owner"], "partial_kernel")
            self.assertFalse(p["host_fallback"])
            self.assertTrue(p["intermediate_partial_continuous"])
            for h in ("input_blob_sha256", "wscale_sha256", "sumw_sha256",
                      "ascale_sha256", "azp_sha256", "output_sha256"):
                self.assertIsNotNone(p[h])

    def test_lm_head_is_host_tail_reference_not_a_projection(self):
        b = self._forward("q8")
        self.assertEqual(b.ev.lm_head["status"], "host_tail_reference")
        self.assertFalse(b.ev.lm_head["compiler"])
        self.assertEqual(b.ev.lm_head["N"], 50257)
        # not counted among the 48
        self.assertEqual(b.ev.n_compiler_projections, 48)
        self.assertNotIn("lm_head",
                         {p["module"] for p in b.ev.compiler_projections})

    def test_host_boundaries_recorded_truthfully(self):
        b = self._forward("q8")
        kinds = {x["kind"] for x in b.ev.boundaries}
        self.assertEqual(kinds, {"layernorm", "gelu", "attention_softmax"})
        for x in b.ev.boundaries:
            self.assertEqual(x["execution"], "host")


class TestBackendSelectionExplicit(unittest.TestCase):
    def test_bad_dtype_and_module_rejected(self):
        with self.assertRaises(ValueError):
            pdm.GPT2CompilerBackend(pdp.HostRefRunner(), "int3")
        b = pdm.GPT2CompilerBackend(pdp.HostRefRunner(), "q8")
        with self.assertRaises(ValueError):
            b.run_projection(0, "lm_head", np.zeros((1, 768), np.uint8), b"",
                             np.ones(1, np.float32), np.zeros(1, np.int32),
                             np.zeros(50257, np.float32), 50257)


if __name__ == "__main__":
    unittest.main()
