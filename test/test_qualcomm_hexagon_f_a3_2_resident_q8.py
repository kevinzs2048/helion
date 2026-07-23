"""Phase F-A3.2: the resident Q8 projection (mode 513) + bias-add (mode 514).

F-A3.1 bound the kernel-ids and opened resident ABI v3. This segment lands the
numeric contract of the two real GPT-2 layer-0 ``mlp.c_fc`` resident kernels as a
single host-side source of truth (``resident_q8_ref``), so the off-board model,
the native DSP kernel, and the identity checks all read ONE definition:

* ``resident_q8_projection`` (mode 513): the Q8 fused projection K1, reading the
  activation (in0), the packed weight blob (in1), and the qparam record (in2),
  producing the pre-bias fp32 result -- bit-exact vs the frozen Phase-D HostRef
  recipe (corrected int32 partial, D ascending, separate fp32 multiply/add,
  ascale once at the end);
* ``resident_bias_add`` (mode 514): the elementwise fp32 per-column bias-add K2,
  reading the resident pre-bias (in0) and the per-column bias (in1), producing
  the final fp32 result op-by-op.

Correctness is pinned against an INDEPENDENT inline oracle here (not the module
under test), on small deterministic synthetic Q8 material. The real-model
bit-exact golden identity lands in F-A3.3.
"""

from __future__ import annotations

import unittest

import numpy as np
import torch

from helion._compiler.qualcomm import pack_format as pf
from helion._compiler.qualcomm.device import resident_q8_ref as rq8

_LAYOUT = pf.LAYOUT_HELION_Q8X4X2_KBLOCK_V1
_K_BLOCK = pf.K_BLOCK  # 256


def _synth_q8(seed: int, M: int, K: int, N: int):
    """Deterministic small Q8 case: activation u8 + qparam, packed blob, bias.

    Returns everything the two resident kernels consume plus the raw logical
    weight/scale so the test can build an INDEPENDENT oracle."""
    rng = np.random.RandomState(seed)
    D = K // _K_BLOCK
    w_logical = rng.randint(-127, 128, size=(K, N)).astype(np.int8)
    wscale = (rng.rand(D, N).astype(np.float32) * 0.03 + 0.001)
    blob = pf.build_blob(torch.from_numpy(w_logical), torch.from_numpy(wscale),
                         _LAYOUT)
    act_u8 = rng.randint(0, 256, size=(M, K)).astype(np.uint8)
    azp = rng.randint(-20, 20, size=(M,)).astype(np.int32)
    ascale = (rng.rand(M).astype(np.float32) * 0.02 + 0.001)
    bias = (rng.rand(N).astype(np.float32) * 2.0 - 1.0)
    return dict(w_logical=w_logical, wscale=wscale, blob=blob, act_u8=act_u8,
                azp=azp, ascale=ascale, bias=bias, M=M, N=N, K=K, D=D)


def _oracle_pre_bias(c) -> np.ndarray:
    """Independent inline pre-bias oracle (device-form corrected partial, D
    ascending, separate fp32 mul/add, ascale once at end)."""
    M, N, K, D = c["M"], c["N"], c["K"], c["D"]
    a = c["act_u8"].astype(np.int64)
    w = c["w_logical"].astype(np.int64)
    azp, ascale, wscale = c["azp"], c["ascale"], c["wscale"]
    out = np.zeros((M, N), dtype=np.float32)
    for mi in range(M):
        for ni in range(N):
            acc = np.float32(0.0)
            for di in range(D):
                sl = slice(di * _K_BLOCK, (di + 1) * _K_BLOCK)
                raw = int(a[mi, sl] @ w[sl, ni])
                sumw = int(w[sl, ni].sum())
                corr = raw - int(azp[mi]) * sumw
                acc = np.float32(acc + np.float32(float(corr) * wscale[di, ni]))
            out[mi, ni] = np.float32(acc * ascale[mi])
    return out


def _pack_qparam(azp: np.ndarray, ascale: np.ndarray) -> bytes:
    """in2 record: azp int32[M] followed by ascale fp32[M] (Phase-E layout)."""
    return (np.asarray(azp, dtype=np.int32).tobytes()
            + np.asarray(ascale, dtype=np.float32).tobytes())


class TestResidentQ8Projection(unittest.TestCase):
    """Mode 513 K1: pre_bias = ascale . Sum_d wscale . fp32(corrected)."""

    def test_projection_matches_inline_oracle(self):
        c = _synth_q8(2, M=1, K=768, N=64)
        in2 = _pack_qparam(c["azp"], c["ascale"])
        got = rq8.resident_q8_projection(
            c["act_u8"], c["blob"], in2, M=c["M"], N=c["N"], K=c["K"])
        self.assertTrue(np.array_equal(got, _oracle_pre_bias(c)))

    def test_projection_matches_phase_e_host_ref(self):
        # cross-check against the frozen Phase-E HostRef fused recipe: the
        # resident K1 must be bit-identical to the accepted single-RPC epilogue.
        from helion._compiler.qualcomm.phase_d_projection import HostRefRunner
        from helion._compiler.qualcomm.phase_e_projection import (
            _wscale_from_blob,
        )
        c = _synth_q8(3, M=1, K=512, N=128)
        in2 = _pack_qparam(c["azp"], c["ascale"])
        got = rq8.resident_q8_projection(
            c["act_u8"], c["blob"], in2, M=c["M"], N=c["N"], K=c["K"])
        wscale = _wscale_from_blob(c["blob"], c["K"], c["N"])
        want, _ev = HostRefRunner().run_q8_fused_projection(
            "src", c["act_u8"], c["blob"], c["azp"], wscale, c["ascale"],
            c["M"], c["N"], c["K"], "slow")
        self.assertTrue(np.array_equal(got, want))

    def test_projection_reads_weight_and_scale_from_blob(self):
        # single packed source: no separate weight/scale tensor is threaded; the
        # blob alone (+ qparam) determines the result.
        c = _synth_q8(4, M=1, K=256, N=64)
        in2 = _pack_qparam(c["azp"], c["ascale"])
        got = rq8.resident_q8_projection(
            c["act_u8"], c["blob"], in2, M=c["M"], N=c["N"], K=c["K"])
        self.assertEqual(got.shape, (c["M"], c["N"]))
        self.assertEqual(got.dtype, np.float32)

    def test_projection_multi_token_m_gt_1(self):
        c = _synth_q8(5, M=3, K=256, N=64)
        in2 = _pack_qparam(c["azp"], c["ascale"])
        got = rq8.resident_q8_projection(
            c["act_u8"], c["blob"], in2, M=c["M"], N=c["N"], K=c["K"])
        self.assertTrue(np.array_equal(got, _oracle_pre_bias(c)))


class TestResidentBiasAdd(unittest.TestCase):
    """Mode 514: final = pre_bias + bias, op-by-op fp32, per column."""

    def test_bias_add_matches_inline_oracle(self):
        c = _synth_q8(1, M=1, K=256, N=64)
        pre = _oracle_pre_bias(c)
        got = rq8.resident_bias_add(pre, c["bias"])
        want = (pre + c["bias"][None, :]).astype(np.float32)
        self.assertTrue(np.array_equal(got, want))

    def test_bias_add_is_per_column_broadcast(self):
        pre = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)
        bias = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float32)
        got = rq8.resident_bias_add(pre, bias)
        self.assertTrue(np.array_equal(
            got, np.array([[11.0, 22.0, 33.0, 44.0]], dtype=np.float32)))

    def test_bias_add_preserves_fp32_dtype_and_shape(self):
        pre = np.zeros((1, 64), dtype=np.float32)
        bias = np.ones((64,), dtype=np.float32)
        got = rq8.resident_bias_add(pre, bias)
        self.assertEqual(got.dtype, np.float32)
        self.assertEqual(got.shape, (1, 64))


if __name__ == "__main__":
    unittest.main()
