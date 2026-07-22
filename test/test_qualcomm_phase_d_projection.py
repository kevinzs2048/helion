"""D-A1: Q8 zero-point-corrected compiler projection (host + structural).

Board-free (Worker-B owns QCS8550). The staged chain on real layer-0 mlp.c_fc
(K768,N3072), Q8 x M=1/M=28, with the per-token activation zero-point correction
folded INTO the compiler partial kernel:

    corrected[m,d,n] = SUM_k u8[m,k]*w_i8[k,n] - azp[m]*sumw[d,n]

Verified bit-exact vs the independent formula, degenerating to the Gap B raw
partial at azp=0. The old (uncorrected) path is proven NON-equivalent for nonzero
azp. Two RPCs, bias on host after the epilogue, no handwritten/mode-16/17/18.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from helion._compiler.qualcomm import f32_epilogue as fe
from helion._compiler.qualcomm import pack_format as pf
from helion._compiler.qualcomm import phase_d_projection as pd
from helion._compiler.qualcomm import q8_partial as q8

CFC_K, CFC_N = 768, 3072
D = CFC_K // 256
_SDK = os.environ.get("HEXAGON_SDK_ROOT")


def _make_case(m, *, symmetric=False, seed=0):
    rng = np.random.default_rng(seed)
    act = np.ascontiguousarray(rng.integers(0, 256, (m, CFC_K), np.uint8))
    wlog = rng.integers(-40, 40, (CFC_K, CFC_N)).astype(np.int8)
    wscale = (rng.random((D, CFC_N)).astype(np.float32) * 0.03 + 2**-10)
    blob = bytes(pf.build_blob(torch.from_numpy(wlog),
                               torch.from_numpy(wscale),
                               layout_id=pf.LAYOUT_HELION_Q8X4X2_KBLOCK_V1))
    ascale = (rng.random(m).astype(np.float32) * 0.03 + 2**-10)
    azp = (np.zeros(m, np.int32) if symmetric
           else rng.integers(0, 256, m).astype(np.int32))   # u8-domain zero point
    bias = (rng.random(CFC_N).astype(np.float32) - 0.5) * 0.1
    sumw = wlog.astype(np.int64).reshape(D, 256, CFC_N).sum(1)
    raw = q8.reference_partial(act, wlog)
    corrected = (raw.astype(np.int64) - azp[:, None, None].astype(np.int64)
                 * sumw[None, :, :]).astype(np.int32)
    return dict(act=act, blob=blob, wscale=wscale, ascale=ascale, azp=azp,
                bias=bias, sumw=sumw, raw=raw, corrected=corrected)


class TestSupportMatrix(unittest.TestCase):
    def test_first_four_supported_lm_head_not(self):
        m = pd.support_matrix()
        for name in ("attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj"):
            self.assertTrue(m[name]["supported"], name)
        self.assertFalse(m["lm_head"]["supported"])
        self.assertEqual(sum(m[n]["calls_per_model"] for n in
                             ("attn.c_attn", "attn.c_proj", "mlp.c_fc",
                              "mlp.c_proj")), 48)


class TestCorrectedChainBitExact(unittest.TestCase):
    def _run(self, c):
        runner = pd.HostRefRunner()
        res = pd.run_projection_helion_codegen(
            "h.0.mlp.c_fc", "q8", c["act"], c["blob"], c["ascale"], c["azp"],
            c["bias"], CFC_N, runner=runner)
        return res, runner

    def test_corrected_partial_matches_formula_m1_m28(self):
        for m in (1, 28):
            c = _make_case(m, seed=m * 7 + 3)
            res, _ = self._run(c)
            # first-RPC partial == corrected formula (raw - azp*sumw)
            self.assertTrue(np.array_equal(res.partial, c["corrected"]),
                            f"M{m}: partial != corrected formula")
            # pre-bias == epilogue(corrected); post-bias == +bias
            epi = fe.reference_fp32_ops(c["corrected"], c["wscale"], c["ascale"])
            self.assertTrue(np.array_equal(res.pre_bias, epi), f"M{m} pre-bias")
            self.assertTrue(np.array_equal(
                res.output, (epi + c["bias"].astype(np.float32)).astype(np.float32)))

    def test_azp_zero_degenerates_to_gap_b_raw_partial(self):
        c = _make_case(28, symmetric=True, seed=9)
        res, _ = self._run(c)
        self.assertTrue(np.array_equal(res.partial, c["raw"]),
                        "azp=0 must equal the Gap B raw partial")

    def test_old_uncorrected_path_is_not_equivalent(self):
        # nonzero azp: the uncorrected raw partial differs from the correct one
        c = _make_case(28, seed=5)
        self.assertGreater(int(c["azp"].max()), 0)
        self.assertFalse(np.array_equal(c["raw"], c["corrected"]),
                         "uncorrected path must differ for nonzero azp")
        mism = int((c["raw"] != c["corrected"]).sum())
        self.assertGreater(mism, 0)

    def test_two_rpcs_and_correction_provenance(self):
        c = _make_case(1, seed=2)
        res, runner = self._run(c)
        self.assertEqual([x[0] for x in runner.calls],
                         ["corrected_partial", "epilogue"])
        e = res.evidence
        self.assertEqual(e["rpc_total"], 2)
        self.assertTrue(e["activation_zero_point_correction"])
        self.assertEqual(e["correction_owner"], "partial_kernel")
        self.assertTrue(e["torchao_compatible"])
        self.assertTrue(e["sumw_consumed_by_partial"])
        self.assertFalse(e["sumw_consumed_by_epilogue"])
        self.assertEqual(e["bias_executed_on"], "host")
        self.assertTrue(e["bias_after_epilogue"])
        self.assertFalse(e["handwritten_mode_16_17_18_used"])
        self.assertEqual(e["azp_sha256"],
                         hashlib.sha256(c["azp"].tobytes()).hexdigest())
        self.assertIsNotNone(e["sumw_sha256"])
        self.assertTrue(e["intermediate_partial_continuous"])


class TestCorrectionNegativeControls(unittest.TestCase):
    """Reference-level falsification of the correction contract."""

    def setUp(self):
        self.c = _make_case(28, seed=11)

    def test_missing_correction_detected(self):
        self.assertFalse(np.array_equal(self.c["raw"], self.c["corrected"]))

    def test_sign_reversed_correction_detected(self):
        wrong = (self.c["raw"].astype(np.int64) + self.c["azp"][:, None, None]
                 * self.c["sumw"][None]).astype(np.int32)
        self.assertFalse(np.array_equal(wrong, self.c["corrected"]))

    def test_per_token_as_per_tensor_detected(self):
        # using azp[0] for every row instead of per-row azp
        flat = (self.c["raw"].astype(np.int64)
                - int(self.c["azp"][0]) * self.c["sumw"][None]).astype(np.int32)
        self.assertFalse(np.array_equal(flat, self.c["corrected"]))

    def test_wrong_sumw_group_detected(self):
        rolled = np.roll(self.c["sumw"], 1, axis=0)         # shifted D block
        wrong = (self.c["raw"].astype(np.int64) - self.c["azp"][:, None, None]
                 * rolled[None]).astype(np.int32)
        self.assertFalse(np.array_equal(wrong, self.c["corrected"]))


class TestBackendSelection(unittest.TestCase):
    def test_default_handwritten_requires_explicit_fn(self):
        self.assertEqual(pd.PROJECTION_BACKEND_DEFAULT, "handwritten")
        act = np.zeros((1, 768), np.uint8)
        with self.assertRaises(pd.BackendSelectionError):
            pd.run_projection("x", "q8", act, b"", np.ones(1, np.float32),
                              np.zeros(1, np.int32), np.zeros(3072, np.float32), 3072)

    def test_unknown_backend_fails_loud(self):
        with self.assertRaises(pd.BackendSelectionError):
            pd.resolve_backend("cuda")

    def test_q4_deferred_fails_loud(self):
        c = _make_case(1, seed=1)
        with self.assertRaises(pd.ProjectionUnsupported):
            pd.run_projection_helion_codegen(
                "x", "q4", c["act"], c["blob"], c["ascale"], c["azp"], c["bias"],
                CFC_N, runner=pd.HostRefRunner())


class TestFailLoud(unittest.TestCase):
    def test_lm_head_tail_unsupported(self):
        act = np.zeros((1, 768), np.uint8)
        with self.assertRaises(pd.ProjectionUnsupported):
            pd.run_projection_helion_codegen(
                "lm_head", "q8", act, b"x" * 200, np.ones(1, np.float32),
                np.zeros(1, np.int32), np.zeros(50257, np.float32), 50257,
                runner=pd.HostRefRunner())

    def test_supportability_reports_tail(self):
        self.assertFalse(pd.supportability(768, 50257)["supported"])
        self.assertTrue(pd.supportability(768, 3072)["supported"])


class TestDeviceArtifactV73(unittest.TestCase):
    @unittest.skipUnless(_SDK, "no SDK")
    def test_corrected_partial_builds_dsp6_scalar_distinct_id(self):
        import re
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import qualcomm_m5b_judge as judge

        from helion._compiler.qualcomm import q8_corrected_partial_device as cpd
        from helion._compiler.qualcomm.device import hexagon_cross as hx
        from helion._compiler.qualcomm.device_jit import HelionDeviceJitRunner

        d = cpd.build_descriptor(1, CFC_N, CFC_K, "slow")
        self.assertNotIn(d["build_id"],
                         {"72575b673d1b6eb6888b62ef4152e108",
                          "8c440af7518f8956b9afe19b1e16c7dd"})   # != Gap B q8
        runner = HelionDeviceJitRunner(workdir=Path(tempfile.mkdtemp()))
        try:
            b = runner.build_q8_corrected_partial(d["compute_source"], 1,
                                                  CFC_N, CFC_K, "slow")
            self.assertIn("DSP6", hx.assert_hexagon_elf(b.so_path))
            raw = judge.entry_disassembly(b.so_path, Path(_SDK), d["symbol"])
        finally:
            runner.close()
        asm = "\n".join(
            mm.group(1) for ln in raw.splitlines()
            if (mm := re.match(
                r"^\s*[0-9a-f]+:\t[0-9a-f ]+\t[0-9a-f]{8}\s*(.*)$", ln))).lower()
        c = lambda p: len(re.findall(p, asm))  # noqa: E731
        self.assertEqual(c(r"qf32"), 0)
        self.assertEqual(c(r"vrmpy"), 0)      # slow scalar path


if __name__ == "__main__":
    unittest.main()
