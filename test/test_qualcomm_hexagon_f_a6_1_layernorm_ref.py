"""Phase F-A6.1 (identity & host reference), segment 2: the host LayerNorm
numeric reference for mode 528 (``f_a6_layernorm_f32``) and the LN->consumer
requant for mode 527 (``f_a6_ln_requant_u8``), F-B7 single-value contract
(frozen commit ``470fc8c95b58afc63abbc05e428ae62791627224``).

These are board-free host oracles ONLY -- no native kernel, no dispatcher, no
device driver (those are F-A6.2+, held). The two contracts:

* mode 528 LayerNorm (F-B7): last dim = 768; fp32 mean; **biased** variance
  (divide by N, not N-1); ``rsqrt(var + 1e-5)``; ``y = (x-mean)*rsqrt*gamma +
  beta``; gamma/beta are ordinary operands. Computed STRICTLY in fp32 (F-B7
  froze the fp32 compute order for LayerNorm; the F-A5 softmax fp64 discipline
  does NOT extrapolate). ONE shape-generic kernel reused for
  ln_1 and ln_2 with DIFFERENT gamma/beta.
* mode 527 requant: fp32[1,768] LN output -> 776B u8 envelope, forwarding to
  the frozen 516 numeric core (``resident_requant_u8``) -- byte-identical to
  what 516/526 would produce on the same input, but a distinct invoke identity.

The reference is validated against a torch ``F.layer_norm`` parity target at
atol=3e-5/rtol=1e-5 (F-B7 fp32 tolerance) and the envelope is byte-exact.
"""

from __future__ import annotations

import unittest

import numpy as np
import torch
import torch.nn.functional as F

from helion._compiler.qualcomm.device import resident_layernorm_ref as lnref
from helion._compiler.qualcomm.device import resident_mlp_ref as mlpref
from helion._compiler.qualcomm.device import resident_q8_ref as q8ref

_HIDDEN = 768
_EPS = 1e-5
_ATOL = 3e-5
_RTOL = 1e-5


def _rng_row(seed: int) -> np.ndarray:
    g = np.random.default_rng(seed)
    return g.standard_normal((1, _HIDDEN)).astype(np.float32) * 3.0 + 0.5


class TestLayerNormNumericContract(unittest.TestCase):
    """Mode 528: biased-variance fp32 LayerNorm, parity with torch."""

    def test_matches_torch_layer_norm_within_fb7_tolerance(self):
        x = _rng_row(1)
        gamma = _rng_row(2).reshape(_HIDDEN)
        beta = _rng_row(3).reshape(_HIDDEN)
        got = lnref.resident_layernorm(x, gamma, beta, eps=_EPS)
        ref = F.layer_norm(
            torch.from_numpy(x), (_HIDDEN,),
            weight=torch.from_numpy(gamma), bias=torch.from_numpy(beta),
            eps=_EPS).numpy()
        self.assertEqual(got.shape, (1, _HIDDEN))
        self.assertEqual(got.dtype, np.float32)
        np.testing.assert_allclose(got, ref, atol=_ATOL, rtol=_RTOL)

    def test_uses_biased_variance_not_unbiased(self):
        # A biased-var LN and an (N-1) unbiased-var LN differ measurably for
        # N=768; the reference must be the biased one (torch parity). This makes
        # the biased/unbiased choice a discriminable counterexample.
        x = _rng_row(7)
        gamma = np.ones(_HIDDEN, dtype=np.float32)
        beta = np.zeros(_HIDDEN, dtype=np.float32)
        got = lnref.resident_layernorm(x, gamma, beta, eps=_EPS)

        x64 = x.astype(np.float64)
        mean = x64.mean()
        unbiased_var = x64.var(ddof=1)  # divide by N-1
        wrong = ((x64 - mean) / np.sqrt(unbiased_var + _EPS)).astype(np.float32)
        # the two references must NOT be within tolerance of each other
        self.assertFalse(np.allclose(got, wrong, atol=_ATOL, rtol=_RTOL))

    def test_shape_generic_reused_with_different_gamma_beta(self):
        # ONE kernel invoked twice with DIFFERENT gamma/beta (ln_1 vs ln_2):
        # same code path, different operands -> different outputs.
        x = _rng_row(11)
        g1, b1 = _rng_row(12).reshape(_HIDDEN), _rng_row(13).reshape(_HIDDEN)
        g2, b2 = _rng_row(14).reshape(_HIDDEN), _rng_row(15).reshape(_HIDDEN)
        y1 = lnref.resident_layernorm(x, g1, b1, eps=_EPS)
        y2 = lnref.resident_layernorm(x, g2, b2, eps=_EPS)
        self.assertFalse(np.array_equal(y1, y2))
        # each still matches its own torch parity target
        for g, b, y in ((g1, b1, y1), (g2, b2, y2)):
            ref = F.layer_norm(
                torch.from_numpy(x), (_HIDDEN,),
                weight=torch.from_numpy(g), bias=torch.from_numpy(b),
                eps=_EPS).numpy()
            np.testing.assert_allclose(y, ref, atol=_ATOL, rtol=_RTOL)

    def test_gamma_beta_are_affine_operands(self):
        # gamma scales, beta shifts: with gamma=1,beta=0 the output is the pure
        # normalized row (mean 0, unit-ish scale); a constant beta shifts mean.
        x = _rng_row(21)
        g = np.ones(_HIDDEN, dtype=np.float32)
        b0 = np.zeros(_HIDDEN, dtype=np.float32)
        bC = np.full(_HIDDEN, 2.5, dtype=np.float32)
        y0 = lnref.resident_layernorm(x, g, b0, eps=_EPS)
        yC = lnref.resident_layernorm(x, g, bC, eps=_EPS)
        np.testing.assert_allclose(yC - y0, 2.5, atol=_ATOL, rtol=_RTOL)
        self.assertAlmostEqual(float(y0.mean()), 0.0, places=4)

    def test_refuses_on_board_path(self):
        x = _rng_row(31)
        g = np.ones(_HIDDEN, dtype=np.float32)
        b = np.zeros(_HIDDEN, dtype=np.float32)
        with q8ref.board_path_guard():
            with self.assertRaises(q8ref.ResidentOracleOnBoardPathError):
                lnref.resident_layernorm(x, g, b, eps=_EPS)


class TestLnRequantForwardsTo516(unittest.TestCase):
    """Mode 527: LN-out requant is byte-identical to the frozen 516 core."""

    def test_527_output_byte_identical_to_516_core(self):
        x = _rng_row(41)
        u8_527, azp_527, ascale_527 = lnref.resident_ln_requant_u8(
            x, M=1, N=_HIDDEN)
        u8_516, azp_516, ascale_516 = mlpref.resident_requant_u8(
            x, M=1, N=_HIDDEN)
        self.assertTrue(np.array_equal(u8_527, u8_516))
        self.assertEqual(azp_527, azp_516)
        self.assertEqual(np.float32(ascale_527), np.float32(ascale_516))

    def test_527_envelope_is_776_bytes_byte_exact(self):
        x = _rng_row(43)
        env = lnref.ln_requant_envelope(x, M=1, N=_HIDDEN)
        self.assertEqual(len(env), 776)
        # recompose from the 516 core and compare byte-for-byte
        u8, azp_s8, ascale = mlpref.resident_requant_u8(x, M=1, N=_HIDDEN)
        azp_u8 = int(azp_s8) + 128
        expect = (u8.tobytes()
                  + np.array([azp_u8], dtype=np.int32).tobytes()
                  + np.array([ascale], dtype=np.float32).tobytes())
        self.assertEqual(env, expect)

    def test_527_refuses_on_board_path(self):
        x = _rng_row(45)
        with q8ref.board_path_guard():
            with self.assertRaises(q8ref.ResidentOracleOnBoardPathError):
                lnref.resident_ln_requant_u8(x, M=1, N=_HIDDEN)


def _strict_fp32_layernorm(x, gamma, beta, eps):
    """Independent STRICT-fp32 LayerNorm reference: every reduction and op runs in
    fp32 with an explicit fp32 accumulator; NO fp64 intermediate anywhere. This is
    the F-B7-frozen dtype order (fp32 mean, biased fp32 variance, fp32 rsqrt)."""
    xf = np.ascontiguousarray(x, dtype=np.float32)
    gf = np.ascontiguousarray(gamma, dtype=np.float32).reshape(-1)
    bf = np.ascontiguousarray(beta, dtype=np.float32).reshape(-1)
    epsf = np.float32(eps)
    mean = xf.mean(axis=-1, dtype=np.float32, keepdims=True)
    centered = (xf - mean).astype(np.float32)
    var = np.mean((centered * centered).astype(np.float32),
                  axis=-1, dtype=np.float32, keepdims=True)
    inv = (np.float32(1.0) / np.sqrt((var + epsf).astype(np.float32))).astype(
        np.float32)
    return ((centered * inv) * gf + bf).astype(np.float32)


def _fp64_then_cast_layernorm(x, gamma, beta, eps):
    """The SUPERSEDED F-A6.1 recipe: fp64 statistics then cast fp32. Kept ONLY as a
    counterexample reference the strict-fp32 SUT must NOT reproduce byte-for-byte."""
    x64 = np.ascontiguousarray(x, dtype=np.float64)
    g64 = np.ascontiguousarray(gamma, dtype=np.float64).reshape(-1)
    b64 = np.ascontiguousarray(beta, dtype=np.float64).reshape(-1)
    mean = x64.mean(axis=-1, keepdims=True)
    centered = x64 - mean
    var = np.mean(centered * centered, axis=-1, keepdims=True)
    return ((centered / np.sqrt(var + eps)) * g64 + b64).astype(np.float32)


def _wide_row(seed):
    # large-magnitude, wide-dynamic-range row: fp32 vs fp64 accumulation diverges
    # measurably (all 768 lanes differ), making the dtype path discriminable.
    g = np.random.default_rng(seed)
    return (g.standard_normal((1, _HIDDEN)).astype(np.float32) * 1e3
            + 3e4).astype(np.float32)


class TestLayerNormStrictFp32Dtype(unittest.TestCase):
    """F-A6.1.1: the ONE production resident_layernorm path is STRICT fp32 -- every
    intermediate (mean, biased variance, rsqrt, normalize, gamma mul, beta add) is
    fp32, no silent fp64 upcast. F-B7 froze the fp32 dtype order; the F-A5 softmax
    fp64 oracle convention does NOT extrapolate to LayerNorm."""

    def test_matches_strict_fp32_reference_exactly(self):
        x = _wide_row(101)
        g = _rng_row(102).reshape(_HIDDEN)
        b = _rng_row(103).reshape(_HIDDEN)
        got = lnref.resident_layernorm(x, g, b, eps=_EPS)
        ref = _strict_fp32_layernorm(x, g, b, _EPS)
        np.testing.assert_array_equal(got, ref)

    def test_does_not_match_fp64_then_cast_on_wide_input(self):
        # discriminating counterexample: on a wide-magnitude row the strict-fp32
        # path and the fp64-then-cast path differ in EVERY lane, so a production
        # path that still computed fp64 stats would FAIL this test.
        x = _wide_row(104)
        g = np.ones(_HIDDEN, dtype=np.float32)
        b = np.zeros(_HIDDEN, dtype=np.float32)
        got = lnref.resident_layernorm(x, g, b, eps=_EPS)
        fp64 = _fp64_then_cast_layernorm(x, g, b, _EPS)
        # the two references must themselves diverge (guards the counterexample)
        self.assertFalse(np.array_equal(_strict_fp32_layernorm(x, g, b, _EPS),
                                        fp64))
        # and the SUT must be the strict-fp32 one, NOT the fp64-then-cast one
        self.assertFalse(np.array_equal(got, fp64))

    def test_intermediate_reductions_are_fp32(self):
        # instrument the same op sequence the SUT uses and assert each key
        # intermediate stays fp32 (documents the reduction dtype contract).
        x = _wide_row(105)
        xf = np.ascontiguousarray(x, dtype=np.float32)
        mean = xf.mean(axis=-1, dtype=np.float32, keepdims=True)
        centered = (xf - mean).astype(np.float32)
        var = np.mean((centered * centered).astype(np.float32),
                      axis=-1, dtype=np.float32, keepdims=True)
        inv = (np.float32(1.0) / np.sqrt(var + np.float32(_EPS))).astype(
            np.float32)
        self.assertEqual(mean.dtype, np.float32)
        self.assertEqual(var.dtype, np.float32)
        self.assertEqual(inv.dtype, np.float32)
        # the SUT output built from these fp32 intermediates equals the SUT
        got = lnref.resident_layernorm(
            x, np.ones(_HIDDEN, np.float32), np.zeros(_HIDDEN, np.float32),
            eps=_EPS)
        self.assertEqual(got.dtype, np.float32)
        np.testing.assert_array_equal(got, (centered * inv).astype(np.float32))

    def test_still_within_torch_tolerance_after_strict_fp32(self):
        # strict fp32 must STILL pass the F-B7 tolerance vs torch on normal inputs.
        x = _rng_row(106)
        g = _rng_row(107).reshape(_HIDDEN)
        b = _rng_row(108).reshape(_HIDDEN)
        got = lnref.resident_layernorm(x, g, b, eps=_EPS)
        ref = F.layer_norm(
            torch.from_numpy(x), (_HIDDEN,),
            weight=torch.from_numpy(g), bias=torch.from_numpy(b),
            eps=_EPS).numpy()
        np.testing.assert_allclose(got, ref, atol=_ATOL, rtol=_RTOL)


if __name__ == "__main__":
    unittest.main()
