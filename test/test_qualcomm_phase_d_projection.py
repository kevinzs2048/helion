"""D-A0: compiler-backed GPT-2 projection vertical slice (host + structural).

Board-free (Worker-B owns the QCS8550 run). Uses the injected ``HostRefRunner``
that computes the EXACT device references, so the orchestration is verifiable:
the staged chain on real layer-0 ``mlp.c_fc`` (K768,N3072), Q8/Q4 x M=1/M=28, is
bit-exact vs independent int32 partial + scalar epilogue references, bias is added
on the host after the epilogue, exactly two RPCs, and no handwritten/mode-16/17/18
path is taken. Unsupported shapes (lm_head tail) fail loud.
"""

from __future__ import annotations

import unittest

import numpy as np
import torch

from helion._compiler.qualcomm import f32_epilogue as fe
from helion._compiler.qualcomm import pack_format as pf
from helion._compiler.qualcomm import phase_d_projection as pd
from helion._compiler.qualcomm import q4_partial as q4
from helion._compiler.qualcomm import q8_partial as q8

CFC_K, CFC_N = 768, 3072            # real GPT-2 layer-0 mlp.c_fc
D = CFC_K // 256                    # 3


def _make_case(quant, m, seed=0):
    rng = np.random.default_rng(seed)
    act = np.ascontiguousarray(rng.integers(0, 256, (m, CFC_K), np.uint8))
    if quant == "q8":
        wlog = rng.integers(-40, 40, (CFC_K, CFC_N)).astype(np.int8)
        layout = pf.LAYOUT_HELION_Q8X4X2_KBLOCK_V1
        ref_partial = q8.reference_partial(act, wlog)
    else:
        wlog = rng.integers(-8, 8, (CFC_K, CFC_N)).astype(np.int8)
        layout = pf.LAYOUT_HELION_Q4X4X2_KBLOCK_V1
        ref_partial = q4.reference_partial(act, wlog)
    wscale = (rng.random((D, CFC_N)).astype(np.float32) * 0.03 + 2**-10)
    blob = bytes(pf.build_blob(torch.from_numpy(wlog),
                               torch.from_numpy(wscale), layout_id=layout))
    ascale = (rng.random(m).astype(np.float32) * 0.03 + 2**-10)
    bias = (rng.random(CFC_N).astype(np.float32) - 0.5) * 0.1
    return act, blob, wscale, ascale, bias, ref_partial


class TestSupportMatrix(unittest.TestCase):
    def test_first_four_supported_lm_head_not(self):
        m = pd.support_matrix()
        for name in ("attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj"):
            self.assertTrue(m[name]["supported"], name)
        self.assertFalse(m["lm_head"]["supported"])
        self.assertIn("not a multiple of 64", "; ".join(m["lm_head"]["reasons"]))
        # 48 supported projections per model + lm_head
        self.assertEqual(sum(m[n]["calls_per_model"] for n in
                             ("attn.c_attn", "attn.c_proj", "mlp.c_fc",
                              "mlp.c_proj")), 48)


class TestStagedChainBitExact(unittest.TestCase):
    """The compiler backend output matches the independent references, board-free."""

    def _run(self, quant, m):
        act, blob, wscale, ascale, bias, ref_partial = _make_case(quant, m,
                                                                  seed=m * 7 + 1)
        runner = pd.HostRefRunner()
        res = pd.run_projection_helion_codegen(
            "h.0.mlp.c_fc", quant, act, blob, ascale, bias, CFC_N, runner=runner)
        return res, runner, (act, wscale, ascale, bias, ref_partial)

    def test_q8_q4_m1_m28_bit_exact(self):
        for quant in ("q8", "q4"):
            for m in (1, 28):
                res, runner, (act, wscale, ascale, bias, ref_partial) = \
                    self._run(quant, m)
                # first-RPC partial == independent int32 reference
                self.assertTrue(np.array_equal(res.partial, ref_partial),
                                f"{quant} M{m}: partial != int32 ref")
                # pre-bias == independent scalar fp32 epilogue reference
                epi_ref = fe.reference_fp32_ops(ref_partial, wscale, ascale)
                self.assertTrue(np.array_equal(res.pre_bias, epi_ref),
                                f"{quant} M{m}: pre-bias != epilogue ref")
                # post-bias == pre-bias + bias (host GPT-2 semantics)
                self.assertTrue(np.array_equal(
                    res.output, (epi_ref + bias.astype(np.float32)).astype(np.float32)),
                    f"{quant} M{m}: post-bias mismatch")

    def test_exactly_two_rpcs_and_bias_host(self):
        for quant in ("q8", "q4"):
            res, runner, _ = self._run(quant, 1)
            # exactly two device ops: one partial + one epilogue
            self.assertEqual([c[0] for c in runner.calls], ["partial", "epilogue"])
            self.assertEqual(res.evidence["rpc_total"], 2)
            self.assertEqual(res.evidence["bias_executed_on"], "host")
            self.assertTrue(res.evidence["bias_after_epilogue"])

    def test_evidence_provenance(self):
        res, _, _ = self._run("q8", 1)
        e = res.evidence
        self.assertEqual(e["backend"], "helion_codegen")
        self.assertEqual(e["source_origin"], "helion_codegen")
        self.assertEqual(e["module"], "h.0.mlp.c_fc")
        self.assertEqual((e["K"], e["N"], e["D"]), (CFC_K, CFC_N, D))
        self.assertEqual(e["partial_path"], "fast")
        self.assertFalse(e["handwritten_mode_16_17_18_used"])
        self.assertFalse(e["host_fallback"])
        self.assertFalse(e["sumw_consumed"])
        self.assertTrue(e["intermediate_partial_continuous"])
        for k in ("partial_build_id", "epilogue_build_id", "output_sha256",
                  "wscale_sha256", "ascale_sha256"):
            self.assertIsNotNone(e[k], k)

    def test_intermediate_partial_hash_continuity(self):
        # the epilogue's in0 hash equals the partial's out hash (no swap)
        res, _, _ = self._run("q4", 28)
        import hashlib
        want = hashlib.sha256(np.ascontiguousarray(res.partial).tobytes()).hexdigest()
        self.assertEqual(res.evidence["intermediate_partial_sha256"], want)


class TestBackendSelection(unittest.TestCase):
    def test_default_is_handwritten_and_requires_explicit_fn(self):
        self.assertEqual(pd.PROJECTION_BACKEND_DEFAULT, "handwritten")
        act = np.zeros((1, 768), np.uint8)
        with self.assertRaises(pd.BackendSelectionError):   # no silent downgrade
            pd.run_projection("x", "q8", act, b"", np.ones(1, np.float32),
                              np.zeros(3072, np.float32), 3072)

    def test_unknown_backend_fails_loud(self):
        with self.assertRaises(pd.BackendSelectionError):
            pd.resolve_backend("cuda")

    def test_handwritten_routes_to_injected_existing_path(self):
        seen = {}

        def hw(name, quant, act, blob, ascale, bias, n):
            seen["called"] = (name, quant, n)
            return "handwritten-result"
        out = pd.run_projection("h.0.mlp.c_fc", "q8", np.zeros((1, 768), np.uint8),
                                b"", np.ones(1, np.float32),
                                np.zeros(3072, np.float32), 3072,
                                backend="handwritten", handwritten_fn=hw)
        self.assertEqual(out, "handwritten-result")
        self.assertEqual(seen["called"], ("h.0.mlp.c_fc", "q8", 3072))

    def test_helion_codegen_backend_routes_to_chain(self):
        act, blob, wscale, ascale, bias, ref = _make_case("q8", 1, seed=3)
        res = pd.run_projection("h.0.mlp.c_fc", "q8", act, blob, ascale, bias,
                                CFC_N, backend="helion_codegen",
                                runner=pd.HostRefRunner())
        self.assertEqual(res.evidence["backend"], "helion_codegen")
        self.assertEqual(res.evidence["rpc_total"], 2)


class TestFailLoud(unittest.TestCase):
    def test_lm_head_tail_unsupported(self):
        rng = np.random.default_rng(0)
        act = np.ascontiguousarray(rng.integers(0, 256, (1, 768), np.uint8))
        with self.assertRaises(pd.ProjectionUnsupported):
            pd.run_projection_helion_codegen(
                "lm_head", "q8", act, b"", np.ones(1, np.float32),
                np.zeros(50257, np.float32), 50257, runner=pd.HostRefRunner())

    def test_bad_quant_rejected(self):
        act = np.zeros((1, 768), np.uint8)
        with self.assertRaises(ValueError):
            pd.run_projection_helion_codegen(
                "x", "int3", act, b"", np.ones(1, np.float32),
                np.zeros(3072, np.float32), 3072, runner=pd.HostRefRunner())

    def test_supportability_reports_tail(self):
        self.assertFalse(pd.supportability(768, 50257)["supported"])
        self.assertTrue(pd.supportability(768, 3072)["supported"])
        self.assertFalse(pd.supportability(300, 64)["supported"])   # K tail


if __name__ == "__main__":
    unittest.main()
