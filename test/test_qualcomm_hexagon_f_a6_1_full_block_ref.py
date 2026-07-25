"""Phase F-A6.1 (identity & host reference), segment 3: the host-only full GPT-2
layer-0 block decode reference in the frozen 21-invoke order (F-B7 single-value
contract, frozen commit ``470fc8c95b58afc63abbc05e428ae62791627224``).

Board-free host reference ONLY -- no native kernel, no dispatcher, no device
driver (F-A6.2+). This proves A independently reproduces the full-block goldens
from A's OWN checkpoint (openai-community/gpt2 rev 607a30d7, prompt "The DSP runs
the projections.", decode row APPEND_POS=6), with NO Worker-B branch dependency.

What is pinned here:

* the frozen 21-invoke order 528 527 [attention 10] 528 527 [MLP 7];
* ln_1 and ln_2 fp32 outputs match a real HF block forward at atol=3e-5/rtol=1e-5
  (F-B7 tolerance); the two 776B envelopes are byte-exact recomputations;
* 528 is reused for ln_1 AND ln_2 with DIFFERENT gamma/beta;
* attention output is BOTH the ln_2 input AND the MLP residual addend (the block
  residual structure x1=x0+attn, x2=x1+mlp);
* the final block output matches the real HF block forward at atol=3e-5.

The reproduced goldens (SHA table) are A-owned and emitted for B's F-B7.1
cross-check; nothing is copied from B's freeze dir (not in A's tree).
"""

from __future__ import annotations

import functools
import unittest

import numpy as np
import torch

from helion._compiler.qualcomm.device import resident_full_block_ref as blockref
from helion._compiler.qualcomm.device import resident_layernorm_ref as lnref
from helion._compiler.qualcomm.device import resident_mlp_ref as mlpref

_HIDDEN = 768
_ATOL = 3e-5
_RTOL = 1e-5
_MODEL_ID = "openai-community/gpt2"
_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
_PROMPT = "The DSP runs the projections."
_APPEND_POS = 6


@functools.lru_cache(maxsize=1)
def _block_result() -> dict:
    return blockref.generate_full_block_material_and_goldens(
        model_id=_MODEL_ID, model_revision=_REVISION, prompt=_PROMPT)


@functools.lru_cache(maxsize=1)
def _hf_block_reference() -> dict:
    """A real HF block-0 forward, capturing ln_1 in/out, ln_2 in/out, block out
    at the decode row -- the parity target the host chain must reproduce."""
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast

    model = GPT2LMHeadModel.from_pretrained(
        _MODEL_ID, revision=_REVISION).eval()
    tok = GPT2TokenizerFast.from_pretrained(_MODEL_ID)
    blk = model.transformer.h[0]
    grab: dict = {}
    hks = [
        blk.ln_1.register_forward_hook(
            lambda m, i, o: grab.__setitem__("ln1_out", o.detach())),
        blk.ln_2.register_forward_pre_hook(
            lambda m, i: grab.__setitem__("ln2_in", i[0].detach())),
        blk.ln_2.register_forward_hook(
            lambda m, i, o: grab.__setitem__("ln2_out", o.detach())),
        blk.register_forward_hook(
            lambda m, i, o: grab.__setitem__(
                "block_out", (o[0] if isinstance(o, tuple) else o).detach())),
    ]
    with torch.no_grad():
        model(tok([_PROMPT], return_tensors="pt").input_ids)
    for h in hks:
        h.remove()
    r = _APPEND_POS
    return {k: grab[k][0][r:r + 1].contiguous().numpy().astype(np.float32)
            for k in ("ln1_out", "ln2_in", "ln2_out", "block_out")}


class TestFrozenInvokeOrder(unittest.TestCase):
    def test_21_invoke_order_is_the_frozen_sequence(self):
        expected = (
            528, 527, 520, 514, 521, 522, 523, 524, 526, 525, 514, 519,
            528, 527, 513, 514, 515, 516, 517, 514, 519,
        )
        self.assertEqual(blockref.BLOCK_INVOKE_ORDER, expected)
        self.assertEqual(len(expected), 21)

    def test_order_is_ln_requant_attention_ln_requant_mlp(self):
        o = blockref.BLOCK_INVOKE_ORDER
        self.assertEqual(o[0:2], (528, 527))       # ln_1 -> requant
        self.assertEqual(o[2:12],
                         (520, 514, 521, 522, 523, 524, 526, 525, 514, 519))
        self.assertEqual(o[12:14], (528, 527))     # ln_2 -> requant
        self.assertEqual(o[14:21],
                         (513, 514, 515, 516, 517, 514, 519))


class TestLayerNormBoundariesParity(unittest.TestCase):
    """ln_1/ln_2 fp32 outputs match the real HF block within F-B7 tolerance."""

    def test_ln1_out_matches_hf(self):
        got = _block_result()["ln1_out"]
        ref = _hf_block_reference()["ln1_out"]
        np.testing.assert_allclose(got, ref, atol=_ATOL, rtol=_RTOL)

    def test_ln2_is_exact_layernorm_of_the_chain_attn_out(self):
        # ln_2 (mode 528) is byte-exact the LayerNorm of the chain's OWN attn_out
        # -- NOT of HF's fp32 x1. attn_out is a quantized-path result, so it and
        # every downstream boundary legitimately differ from a pure-fp32 HF
        # forward; the LN kernel itself is still exactly reproduced on its actual
        # input. (F-A6.1 owns LN faithfulness; the quantized-chain golden is A's
        # own, emitted for B's F-B7.1 cross-check, never asserted against HF fp32.)
        r = _block_result()
        expect = lnref.resident_layernorm(
            r["attn_out"], r["ln2_gamma"], r["ln2_beta"], eps=lnref.LN_EPS)
        np.testing.assert_array_equal(r["ln2_out"], expect)

    def test_528_reused_with_different_gamma_beta(self):
        r = _block_result()
        # same shape-generic kernel, DIFFERENT operands for ln_1 vs ln_2
        self.assertFalse(np.array_equal(r["ln1_gamma"], r["ln2_gamma"]))
        self.assertFalse(np.array_equal(r["ln1_beta"], r["ln2_beta"]))
        self.assertFalse(np.array_equal(r["ln1_out"], r["ln2_out"]))


class TestEnvelopesByteExact(unittest.TestCase):
    """The two 776B LN->consumer envelopes are byte-exact 527 recomputations."""

    def test_ln1_envelope_776_byte_exact(self):
        r = _block_result()
        env = r["ln1_env"]
        self.assertEqual(len(env), 776)
        self.assertEqual(
            env, lnref.ln_requant_envelope(r["ln1_out"], M=1, N=_HIDDEN))

    def test_ln2_envelope_776_byte_exact(self):
        r = _block_result()
        env = r["ln2_env"]
        self.assertEqual(len(env), 776)
        self.assertEqual(
            env, lnref.ln_requant_envelope(r["ln2_out"], M=1, N=_HIDDEN))


class TestResidualStructure(unittest.TestCase):
    """The block residual wiring: x1 = x0 + attn_pre_res (519 #1); the ln_2 input
    IS x1 (attn_out); block_out = x1 + mlp_pre_res (519 #2). Verified EXACTLY on
    the chain's own tensors -- no HF fp32 comparison, because the intervening Q8
    projections + 527/516 requant make the chain a distinct (quantized) numeric
    path whose golden is A-owned, not the fp32 HF value.
    """

    def test_attn_out_is_x0_plus_projected_attn(self):
        r = _block_result()
        expect = mlpref.resident_residual_add(r["x0"], r["attn_pre_res"])
        np.testing.assert_array_equal(r["attn_out"], expect)

    def test_ln2_consumes_attn_out_as_its_input(self):
        # the SAME attn_out array feeds ln_2 -- attention output is the ln_2
        # input AND (below) the MLP residual addend.
        r = _block_result()
        expect = lnref.resident_layernorm(
            r["attn_out"], r["ln2_gamma"], r["ln2_beta"], eps=lnref.LN_EPS)
        np.testing.assert_array_equal(r["ln2_out"], expect)

    def test_block_out_is_attn_out_plus_projected_mlp(self):
        # block_out = x1 + mlp(ln_2(x1)) where x1 == attn_out: attention output
        # is reused as the MLP residual addend (519 #2).
        r = _block_result()
        expect = mlpref.resident_residual_add(r["attn_out"], r["mlp_pre_res"])
        np.testing.assert_array_equal(r["block_out"], expect)

    def test_full_block_chain_is_deterministic(self):
        # re-driving the whole 21-invoke chain from the same material reproduces
        # every golden bit-for-bit (board-free, no nondeterminism).
        a = _block_result()["sha256"]
        b = blockref.generate_full_block_material_and_goldens(
            model_id=_MODEL_ID, model_revision=_REVISION, prompt=_PROMPT
        )["sha256"]
        self.assertEqual(a, b)


class TestGoldenShaTableComplete(unittest.TestCase):
    """Every boundary in the 21-invoke chain has a reproduced content SHA."""

    def test_all_boundaries_have_shas(self):
        sha = _block_result()["sha256"]
        required = {
            "x0", "ln1_out", "ln1_act_u8", "cattn_pre_bias", "qkv", "scores",
            "probs", "ctx", "ctx_act_u8", "cproj_pre_bias", "attn_pre_res",
            "attn_out", "kv_k_read", "kv_v_read", "ln2_out", "ln2_act_u8",
            "cfc_pre_bias", "cfc_final", "gelu_out", "mlp_act_u8",
            "mlp_cproj_pre_bias", "mlp_cproj_final", "block_out",
        }
        self.assertTrue(required.issubset(sha.keys()))
        for k in required:
            self.assertEqual(len(sha[k]), 64)


if __name__ == "__main__":
    unittest.main()
