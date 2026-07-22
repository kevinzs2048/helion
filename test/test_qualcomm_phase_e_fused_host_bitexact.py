"""E-A0.1: Q8 fused projection host bit-exact self-check (board-free).

Worker-A's responsibility (Tech-Lead E-A0.1 #1): prove the fused kernel's host
reference is bit-exact against Phase D staged (corrected partial → epilogue) on
real layer-0 mlp.c_fc (K768, N3072) for M=1 (decode) and M=28 (prefill), with
nonzero per-token zp承重 and error injection proving zp/sumw/wscale mistakes
are detectable. Phase D canonical from test_qualcomm_phase_d_projection is the
ground truth. This is A's host self-check BEFORE any SDK build or board run.
"""

from __future__ import annotations

import unittest

import numpy as np

from helion._compiler.qualcomm import f32_epilogue as fe
from helion._compiler.qualcomm import phase_d_projection as pd

# reuse Phase D canonical builder (mlp.c_fc K768 N3072)
from test.test_qualcomm_phase_d_projection import _make_case, CFC_K, CFC_N


class TestFusedHostBitExact(unittest.TestCase):
    """Host bit-exact: fused pre-bias == Phase D staged pre-bias (E-A0.1 #1)."""

    def test_fused_pre_bias_equals_staged_m1_m28_nonzero_zp(self):
        """M=1 decode + M=28 prefill, asymmetric quantization (nonzero zp)."""
        runner = pd.HostRefRunner()
        for m in (1, 28):
            with self.subTest(m=m):
                c = _make_case(m, symmetric=False, seed=m * 11 + 7)
                # Phase D staged 2-RPC: corrected partial, then epilogue
                partial_out, partial_ev = runner.run_q8_corrected_partial(
                    "test", c["act"], c["blob"], c["azp"], m, CFC_N, CFC_K)
                staged_pre_bias, epi_ev = runner.run_q8_epilogue(
                    "test", partial_out, c["wscale"], c["ascale"])
                # Phase E fused 1-RPC: corrected partial + epilogue, no [M,D,N]
                fused_pre_bias, fused_ev = runner.run_q8_fused_projection(
                    "test", c["act"], c["blob"], c["azp"], c["wscale"],
                    c["ascale"], m, CFC_N, CFC_K)
                # BIT-EXACT gate: every element must match
                self.assertTrue(np.array_equal(fused_pre_bias, staged_pre_bias),
                                f"M{m}: fused pre-bias != staged pre-bias")
                # also check against independent epilogue formula (Phase D golden)
                epi_golden = fe.reference_fp32_ops(c["corrected"], c["wscale"],
                                                   c["ascale"])
                self.assertTrue(np.array_equal(fused_pre_bias, epi_golden),
                                f"M{m}: fused pre-bias != epilogue golden")
                # evidence: 1 RPC (fused) vs 2 RPC (staged)
                self.assertEqual(fused_ev["rpc"], 1)
                self.assertEqual(partial_ev["rpc"] + epi_ev["rpc"], 2)
                # nonzero zp must be present (asymmetric activation)
                self.assertGreater(int(c["azp"].max()), 0, "zp must承重")

    def test_host_bias_after_fused_equals_post_bias_golden(self):
        """Host bias applied AFTER fused RPC == final output (E-A0.1 #1)."""
        runner = pd.HostRefRunner()
        for m in (1, 28):
            with self.subTest(m=m):
                c = _make_case(m, seed=m * 13 + 2)
                fused_pre_bias, _ = runner.run_q8_fused_projection(
                    "test", c["act"], c["blob"], c["azp"], c["wscale"],
                    c["ascale"], m, CFC_N, CFC_K)
                # host bias (still separate, per E-A0 work order #5)
                post_bias = (fused_pre_bias + c["bias"].astype(np.float32)
                             ).astype(np.float32)
                # post-bias golden from Phase D staged chain
                epi_golden = fe.reference_fp32_ops(c["corrected"], c["wscale"],
                                                   c["ascale"])
                golden_post = (epi_golden + c["bias"].astype(np.float32)
                               ).astype(np.float32)
                self.assertTrue(np.array_equal(post_bias, golden_post),
                                f"M{m}: fused+bias != staged+bias")

    def test_symmetric_zp_zero_still_bit_exact(self):
        """Symmetric quantization (zp=0) is a special case that must work."""
        runner = pd.HostRefRunner()
        c = _make_case(28, symmetric=True, seed=17)
        self.assertEqual(int(c["azp"].max()), 0, "symmetric → zp=0")
        partial_out, _ = runner.run_q8_corrected_partial(
            "test", c["act"], c["blob"], c["azp"], 28, CFC_N, CFC_K)
        staged, _ = runner.run_q8_epilogue("test", partial_out, c["wscale"],
                                           c["ascale"])
        fused, _ = runner.run_q8_fused_projection(
            "test", c["act"], c["blob"], c["azp"], c["wscale"], c["ascale"],
            28, CFC_N, CFC_K)
        self.assertTrue(np.array_equal(fused, staged), "zp=0 must match")


class TestErrorInjection(unittest.TestCase):
    """Prove zp/sumw/wscale mistakes are detectable (E-A0.1 #1 falsifiability)."""

    def test_wrong_zp_diverges(self):
        """Wrong zp → fused output must differ from golden."""
        runner = pd.HostRefRunner()
        c = _make_case(28, seed=19)
        golden, _ = runner.run_q8_fused_projection(
            "test", c["act"], c["blob"], c["azp"], c["wscale"], c["ascale"],
            28, CFC_N, CFC_K)
        # inject: flip one zp element
        bad_zp = c["azp"].copy()
        bad_zp[5] ^= 0x10
        wrong, _ = runner.run_q8_fused_projection(
            "test", c["act"], c["blob"], bad_zp, c["wscale"], c["ascale"],
            28, CFC_N, CFC_K)
        self.assertFalse(np.array_equal(wrong, golden), "wrong zp must diverge")
        mism = int((wrong != golden).sum())
        self.assertGreater(mism, 0)

    def test_wrong_sumw_diverges(self):
        """Wrong sumw in blob → fused output must differ."""
        import torch
        from helion._compiler.qualcomm import pack_format as pf
        runner = pd.HostRefRunner()
        c = _make_case(28, seed=23)
        golden, _ = runner.run_q8_fused_projection(
            "test", c["act"], c["blob"], c["azp"], c["wscale"], c["ascale"],
            28, CFC_N, CFC_K)
        # inject: corrupt sumw section in blob (flip one int32)
        geo = pf.blob_geometry(pf.LAYOUT_HELION_Q8X4X2_KBLOCK_V1, CFC_K, CFC_N)
        bad_blob = bytearray(c["blob"])
        sumw_off = geo.sumw_off
        original = int.from_bytes(bad_blob[sumw_off:sumw_off+4], 'little')
        bad_blob[sumw_off:sumw_off+4] = (original ^ 0x100).to_bytes(4, 'little')
        wrong, _ = runner.run_q8_fused_projection(
            "test", c["act"], bytes(bad_blob), c["azp"], c["wscale"], c["ascale"],
            28, CFC_N, CFC_K)
        self.assertFalse(np.array_equal(wrong, golden), "wrong sumw must diverge")
        mism = int((wrong != golden).sum())
        self.assertGreater(mism, 0)

    def test_wrong_wscale_diverges(self):
        """Wrong wscale → fused output must differ."""
        runner = pd.HostRefRunner()
        c = _make_case(28, seed=29)
        golden, _ = runner.run_q8_fused_projection(
            "test", c["act"], c["blob"], c["azp"], c["wscale"], c["ascale"],
            28, CFC_N, CFC_K)
        # inject: flip one wscale element's bits
        bad_wscale = c["wscale"].copy()
        bad_wscale[1, 500] *= 1.5
        wrong, _ = runner.run_q8_fused_projection(
            "test", c["act"], c["blob"], c["azp"], bad_wscale, c["ascale"],
            28, CFC_N, CFC_K)
        self.assertFalse(np.array_equal(wrong, golden), "wrong wscale must diverge")
        mism = int((wrong != golden).sum())
        self.assertGreater(mism, 0)


if __name__ == "__main__":
    unittest.main()
