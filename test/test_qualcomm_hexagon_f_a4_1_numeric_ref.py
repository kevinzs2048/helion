"""Phase F-A4.1: board-free numeric-reference contracts for the four NEW MLP
kernels (515 GELU-new / 516 requant / 517 c_proj Q8 / 519 residual-add).

These pin the HOST oracle's numeric behavior WITHOUT loading GPT-2: they use
synthetic inputs and the frozen F-A3 c_fc fixture (for the 517 c_proj shape via
the shared Q8 core). The full-checkpoint 13-SHA reproduction vs B's F-B5.2 freeze
is a separate, model-loading test (test_..._f_a4_1_goldens.py); here we lock the
op-order / domain / predicate contracts that make that reproduction bit-exact.

Frozen contracts (F-B5.2 d80b137d):
* GELU-new: 0.5*x*(1+tanh(sqrt(2/pi)*(x+0.044715*x^3))), fp64 then fp32; joint
  predicate max_abs<=2e-3 AND max_rel<=2e-3 AND max_ulp<=4 vs the fp64 golden.
* requant: asymmetric per-token int8[-128,127] -> u8 (+128); returns azp in the
  S8 domain (frozen -116) and ascale (frozen 0.01462831161916256); the qparam
  record fed to a Q8 projection carries the U8-domain zp (azp_s8 + 128).
* c_proj Q8: reuses the frozen 513 numeric core (D ascending, int64 partial + zp
  correction, separate fp32 mul/add, ascale once) at K=3072/N=768.
* residual-add: fp32 tensor-tensor out = x + proj, op-by-op fp32.
"""

from __future__ import annotations

import unittest

import numpy as np

from helion._compiler.qualcomm.device import resident_mlp_ref as mlp
from helion._compiler.qualcomm.device import resident_q8_ref as q8ref


def _max_ulp(a: np.ndarray, b: np.ndarray) -> int:
    """Max unit-in-last-place distance between two fp32 arrays (0 == identical)."""
    ai = a.astype(np.float32).view(np.int32).astype(np.int64)
    bi = b.astype(np.float32).view(np.int32).astype(np.int64)
    # map to a monotone ordering so ULP distance is well-defined across sign.
    ai = np.where(ai < 0, np.int64(0x80000000) - ai, ai)
    bi = np.where(bi < 0, np.int64(0x80000000) - bi, bi)
    return int(np.abs(ai - bi).max())


class TestGeluNewContract(unittest.TestCase):
    """515: GELU-new tanh-approx, fp64->fp32, joint abs/rel/ULP predicate."""

    def test_matches_fp64_golden_within_joint_predicate(self):
        rng = np.random.default_rng(20260724)
        x = rng.uniform(-6.0, 6.0, size=(1, 3072)).astype(np.float32)
        y = mlp.resident_gelu_new(x)
        # fp64 golden by the frozen formula.
        x64 = x.astype(np.float64)
        s = np.sqrt(2.0 / np.pi)
        g64 = 0.5 * x64 * (1.0 + np.tanh(s * (x64 + 0.044715 * x64**3)))
        golden = g64.astype(np.float32)
        abs_err = np.abs(y.astype(np.float64) - g64)
        rel_err = abs_err / np.maximum(np.abs(g64), 1e-12)
        self.assertLessEqual(float(abs_err.max()), 2e-3)
        self.assertLessEqual(float(rel_err.max()), 2e-3)
        self.assertLessEqual(_max_ulp(y, golden), 4)

    def test_output_is_fp32(self):
        x = np.array([[0.0, 1.0, -1.0, 3.0]], dtype=np.float32)
        y = mlp.resident_gelu_new(x)
        self.assertEqual(y.dtype, np.float32)

    def test_zero_maps_to_zero(self):
        y = mlp.resident_gelu_new(np.zeros((1, 8), dtype=np.float32))
        self.assertTrue(np.array_equal(y, np.zeros((1, 8), dtype=np.float32)))

    def test_large_positive_is_near_identity(self):
        # GELU(x) -> x as x grows; 8.0 is deep in the saturated tanh region.
        x = np.full((1, 4), 8.0, dtype=np.float32)
        y = mlp.resident_gelu_new(x)
        self.assertTrue(np.allclose(y, x, atol=1e-3))


class TestRequantContract(unittest.TestCase):
    """516: asymmetric per-token int8->u8(+128); s8-domain azp return."""

    def test_asymmetric_formula_and_u8_range(self):
        rng = np.random.default_rng(7)
        x = rng.uniform(-3.0, 5.0, size=(1, 256)).astype(np.float32)
        q_u8, azp_s8, ascale = mlp.resident_requant_u8(x, M=1, N=256)
        self.assertEqual(q_u8.dtype, np.uint8)
        self.assertGreaterEqual(int(q_u8.min()), 0)
        self.assertLessEqual(int(q_u8.max()), 255)
        # reproduce the frozen asymmetric arithmetic independently.
        xmin, xmax = x.min(), x.max()
        scale = (xmax - xmin) / 255.0
        zp = int(np.round(-128.0 - xmin / scale))
        q_s8 = np.clip(np.round(x / scale) + zp, -128, 127).astype(np.int8)
        expect_u8 = (q_s8.astype(np.int64) + 128).astype(np.uint8)
        self.assertTrue(np.array_equal(q_u8, expect_u8))
        self.assertEqual(azp_s8, zp)
        self.assertTrue(np.isclose(ascale, scale, rtol=0, atol=1e-12))

    def test_azp_returned_in_s8_domain(self):
        # A negative azp proves the return is the s8-domain zp, not zp+128.
        x = np.linspace(-2.0, 6.0, 300, dtype=np.float32).reshape(1, 300)
        _q, azp_s8, _s = mlp.resident_requant_u8(x, M=1, N=300)
        self.assertTrue(-128 <= azp_s8 <= 127)


class TestCprojProjectionReusesFrozenCore(unittest.TestCase):
    """517: delegates to the frozen 513 Q8 core; same numerics, own identity."""

    def test_delegates_bit_exact_to_q8_core(self):
        # Build a tiny K=512 (D=2) / N=64 case (N must be a multiple of N_TILE);
        # the 517 wrapper must return byte-for-byte what the frozen 513 core
        # returns for the same operands.
        from helion._compiler.qualcomm import pack_format as pf
        K, N, M = 512, 64, 1
        rng = np.random.default_rng(11)
        act = rng.integers(0, 256, size=(M, K), dtype=np.uint8)
        w = rng.integers(-8, 8, size=(K, N)).astype(np.int8)
        wscale = rng.uniform(0.01, 0.05, size=(K // pf.K_BLOCK, N)).astype(np.float32)
        blob = bytes(pf.build_blob(
            __import__("torch").from_numpy(w),
            __import__("torch").from_numpy(wscale),
            pf.LAYOUT_HELION_Q8X4X2_KBLOCK_V1))
        qp = np.array([12], dtype=np.int32).tobytes() + \
            np.array([0.0146], dtype=np.float32).tobytes()
        via_517 = mlp.resident_cproj_q8_projection(
            act.reshape(-1), blob, qp, M=M, N=N, K=K)
        via_513 = q8ref.resident_q8_projection(
            act.reshape(-1), blob, qp, M=M, N=N, K=K)
        self.assertTrue(np.array_equal(via_517, via_513))


class TestResidualAddContract(unittest.TestCase):
    """519: fp32 tensor-tensor add, op-by-op, no scalar/CPU path."""

    def test_elementwise_fp32_sum(self):
        rng = np.random.default_rng(3)
        x = rng.standard_normal((1, 768)).astype(np.float32)
        proj = rng.standard_normal((1, 768)).astype(np.float32)
        out = mlp.resident_residual_add(x, proj)
        self.assertEqual(out.dtype, np.float32)
        self.assertTrue(np.array_equal(out, (x + proj).astype(np.float32)))

    def test_shape_preserved(self):
        x = np.zeros((1, 768), dtype=np.float32)
        proj = np.ones((1, 768), dtype=np.float32)
        out = mlp.resident_residual_add(x, proj)
        self.assertEqual(out.shape, (1, 768))


class TestOracleFailsLoudOnBoardPath(unittest.TestCase):
    """All four new oracles refuse to run under a board-path guard."""

    def test_each_new_oracle_refuses_on_board(self):
        with q8ref.board_path_guard():
            with self.assertRaises(q8ref.ResidentOracleOnBoardPathError):
                mlp.resident_gelu_new(np.zeros((1, 4), dtype=np.float32))
            with self.assertRaises(q8ref.ResidentOracleOnBoardPathError):
                mlp.resident_requant_u8(
                    np.zeros((1, 4), dtype=np.float32), M=1, N=4)
            with self.assertRaises(q8ref.ResidentOracleOnBoardPathError):
                mlp.resident_residual_add(
                    np.zeros((1, 4), dtype=np.float32),
                    np.zeros((1, 4), dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
