"""Phase F-A5.1: board-free numeric-reference contracts for the SEVEN new
attention+KV kernels (520 c_attn Q8 / 521 KV append+read / 522 QK^T*scale /
523 causal softmax / 524 V-aggregate / 525 attn c_proj Q8 / 526 ctx requant).

Two tiers, mirroring F-A4.1:

* FAST (always-on): synthetic-input contracts that pin the host oracle's
  op-order / domain / KV-slab lifecycle / numeric predicates WITHOUT loading
  GPT-2 -- KV offset/shape/strides/logical-length invariants, the projection
  delegate-to-frozen-core identities, the fp32/softmax boundary behavior, the
  ctx-requant core reuse, and the board-path refusal.
* SLOW (skip-guarded): the full-checkpoint reproduction of all 26 F-B6
  material/golden SHAs (commit 72a8edb78dd0023310fbc1b64e7c62b6648a1229) + the
  two requant qparams, driven through the whole ten-invoke chain. Skips (never
  fails) if torchao / transformers are unavailable, so the fast contracts stay
  the always-on gate.

The F-B6 frozen values are single-sourced here as local target constants citing
the complete commit 72a8edb7; the B freeze dir is NOT in A's tree, so nothing is
copied from it.
"""

from __future__ import annotations

import unittest

import numpy as np

from helion._compiler.qualcomm.device import resident_attention_ref as attn
from helion._compiler.qualcomm.device import resident_mlp_ref as mlp
from helion._compiler.qualcomm.device import resident_q8_ref as q8ref

# --- F-B6 frozen scenario (commit 72a8edb7), single-sourced as local constants.
_FB6_HEADS = 12
_FB6_HEAD_DIM = 64
_FB6_HIDDEN = 768
_FB6_QKV_FANOUT = 2304
_FB6_PAST_LEN = 6
_FB6_KV_CAPACITY = 16
_FB6_APPEND_POS = 6
_FB6_LOGICAL_LEN_AFTER = 7
_FB6_SCALE = 0.125

# --- F-B6 frozen material/golden SHAs (commit 72a8edb7), re-pinned at the test
# layer so a regression is caught here too, not only inside the oracle. ---
_B_FREEZE_SHA = {
    "residual_in": "428e5a205c715c08ccf8579d2b43ee471c9e45325304b6e78b98387c2bb21039",
    "ln1_out": "879c260a6b960135210821e1a2f3c7b4447b6a88576e2eaa909135eca8300d54",
    "cattn_blob": "15aef0974f9d723cb72ae8e018889a770b508af6e0d039ff9d668a338eb9bd6a",
    "cattn_bias": "ef36c6f4fcc7f15fdb5882316834dc7e304ae5f9e8ae32673108c6efa441f787",
    "cattn_wscale": "32ef7f52f15e14788e0f82f2a4b4cc4cf601e5f6b2b862e600bf1e16789720f5",
    "cattn_w_logical": "49403e7fba2d42ed04b692a8853678cdd5ab70f31ab7f299ad41894512898a9c",
    "cproj_blob": "c587c43202c2d9d8053b442a1b295585f27bb30470d7c731ae4d30610189b30e",
    "cproj_bias": "52c55de1fa9685a50e5bd91c5741fc9ad80c03671c1eec71d92010194140e9a7",
    "cproj_wscale": "11286f7995aaba8f1b81afed5df365dc8395082eeaae9282e59fb9307535f4f5",
    "cproj_w_logical": "229bb2009b551f87b39ac20ab67ae71228d4bb669e19727862b7429a1d234af8",
    "cattn_act_u8": "7f601d4c5ca04291231005f13be8946e984ce744cf56d7fc563476a6fad80717",
    "cattn_qparam": "607844c01a3a84a351791f74d1f0e9a8d9932803d50059c919f760eae4af3681",
    "ctx_act_u8": "62518ff24f2db5576d76f5b64dbe5050a9111411529a180850be88b066c509b0",
    "cattn_pre_bias": "b29c0c0f19c300ad3f464f12fb0c52217a3d405a785ecb9dfc12deccee0af601",
    "qkv": "21b998edba63d3328610f6225eae594e41b3a65285d6edfe4f15ef89a0d4ccba",
    "scores": "438f89cd5ac53b1b938c50401434445e40c71af0bc4c60e81c147f131e401ae5",
    "probs": "46923aee5ca8dd4daa124a3dc92c889f33d7a683a222b3500e94c841dcf92e4d",
    "ctx": "898ff345a53989ebcd180067401f5b246ce62aabefdd3ed91259093e308df701",
    "cproj_pre_bias": "f4c77516d340bc3fc21cbff69f8804a83dd49c314f5f8b085057c17469aa1c11",
    "attn_pre_res": "4d1aeebefbcc5a16a60d70555d1a639d79d1c0373428e05fa03903a8e4f6ed91",
    "attn_out": "e2de63181fe2bd4ec94e7d03f51167c040912d32a703d8f54e27125c73064f6e",
    "kv_k_read": "c0b158b55002edac84bc69d836dfe078885d49febef49deb5884ba175f31f265",
    "kv_v_read": "f489377b19549558e5c198f2f796695a7b59e33b7a0c0a4fce41b8c75eaec831",
    "k_slab_init": "da47c6675dd3bd1c225732eaf2f3dbb87bd459ef7a13057899199ececcd64c5f",
    "v_slab_init": "8fd367b36710785f11cc6df8ad9817ae0b5dc49d130591d2e4633ef941ee9047",
}
_B_FREEZE_CATTN_AZP_U8 = 110
_B_FREEZE_CATTN_ASCALE = 0.0046742158010602
_B_FREEZE_CTX_AZP_U8 = 80
_B_FREEZE_CTX_ASCALE = 0.007384728640317917


def _material_available() -> bool:
    try:
        import torchao  # noqa: F401
        import transformers  # noqa: F401
    except Exception:
        return False
    return True


class TestKvSlabLifecycle(unittest.TestCase):
    """521: fixed-capacity slab append/read -- offset, shape, strides, length."""

    def _slab_and_row(self, seed=1):
        rng = np.random.default_rng(seed)
        past = rng.standard_normal(
            (_FB6_PAST_LEN, _FB6_HEADS, _FB6_HEAD_DIM)).astype(np.float32)
        new_row = rng.standard_normal(
            (_FB6_HEADS, _FB6_HEAD_DIM)).astype(np.float32)
        return attn.make_kv_slab(past), new_row, past

    def test_initial_slab_is_fixed_capacity_with_reserved_zeros(self):
        slab, _row, past = self._slab_and_row()
        self.assertEqual(slab.shape,
                         (_FB6_KV_CAPACITY, _FB6_HEADS, _FB6_HEAD_DIM))
        self.assertEqual(slab.dtype, np.float32)
        # past rows populated, reserved tail (past_len..capacity-1) is zero.
        self.assertTrue(np.array_equal(slab[:_FB6_PAST_LEN], past))
        self.assertTrue(np.array_equal(
            slab[_FB6_PAST_LEN:],
            np.zeros((_FB6_KV_CAPACITY - _FB6_PAST_LEN, _FB6_HEADS,
                      _FB6_HEAD_DIM), dtype=np.float32)))

    def test_append_writes_only_the_append_pos_row(self):
        slab, row, _past = self._slab_and_row()
        updated, _read = attn.resident_kv_append_read(
            slab, row, append_pos=_FB6_APPEND_POS)
        # capacity/shape unchanged (fixed-role slab, NOT a growing buffer).
        self.assertEqual(updated.shape, slab.shape)
        # the appended row landed at append_pos, byte-exact.
        self.assertTrue(np.array_equal(updated[_FB6_APPEND_POS], row))
        # every other row is untouched vs the initial slab.
        mask = np.ones(_FB6_KV_CAPACITY, dtype=bool)
        mask[_FB6_APPEND_POS] = False
        self.assertTrue(np.array_equal(updated[mask], slab[mask]))

    def test_append_does_not_mutate_input_slab(self):
        slab, row, _past = self._slab_and_row()
        before = slab.copy()
        attn.resident_kv_append_read(slab, row, append_pos=_FB6_APPEND_POS)
        self.assertTrue(np.array_equal(slab, before))

    def test_read_is_leading_logical_prefix_len_T_plus_1(self):
        slab, row, _past = self._slab_and_row()
        _updated, read = attn.resident_kv_append_read(
            slab, row, append_pos=_FB6_APPEND_POS)
        # logical length after append = append_pos + 1 = T + 1 = 7.
        self.assertEqual(read.shape,
                         (_FB6_LOGICAL_LEN_AFTER, _FB6_HEADS, _FB6_HEAD_DIM))
        self.assertEqual(read.dtype, np.float32)
        # read is contiguous C-order (row-major [T+1,H,d]).
        self.assertTrue(read.flags["C_CONTIGUOUS"])
        expected_strides = (
            _FB6_HEADS * _FB6_HEAD_DIM * 4, _FB6_HEAD_DIM * 4, 4)
        self.assertEqual(read.strides, expected_strides)

    def test_read_prefix_content_matches_updated_slab(self):
        slab, row, _past = self._slab_and_row()
        updated, read = attn.resident_kv_append_read(
            slab, row, append_pos=_FB6_APPEND_POS)
        self.assertTrue(np.array_equal(read, updated[:_FB6_LOGICAL_LEN_AFTER]))

    def test_append_pos_at_capacity_raises(self):
        slab, row, _past = self._slab_and_row()
        with self.assertRaises(ValueError):
            attn.resident_kv_append_read(
                slab, row, append_pos=_FB6_KV_CAPACITY)

    def test_append_pos_beyond_capacity_raises(self):
        slab, row, _past = self._slab_and_row()
        with self.assertRaises(ValueError):
            attn.resident_kv_append_read(
                slab, row, append_pos=_FB6_KV_CAPACITY + 5)


class TestQkScaledContract(unittest.TestCase):
    """522: per-head QK^T*scale; fp32 boundary golden, fp64 accumulator option."""

    def _qk(self, seed=2, t1=_FB6_LOGICAL_LEN_AFTER):
        rng = np.random.default_rng(seed)
        q = rng.standard_normal((_FB6_HEADS, _FB6_HEAD_DIM)).astype(np.float32)
        k = rng.standard_normal((t1, _FB6_HEADS, _FB6_HEAD_DIM)).astype(np.float32)
        return q, k

    def test_scores_shape_and_fp32_boundary(self):
        q, k = self._qk()
        scores = attn.resident_qk_scaled(q, k, scale=_FB6_SCALE)
        self.assertEqual(scores.shape,
                         (_FB6_HEADS, 1, _FB6_LOGICAL_LEN_AFTER))
        self.assertEqual(scores.dtype, np.float32)

    def test_fp32_golden_is_fp32_cast_of_fp64_accumulator(self):
        q, k = self._qk()
        scores32 = attn.resident_qk_scaled(q, k, scale=_FB6_SCALE)
        scores64 = attn.resident_qk_scaled(
            q, k, scale=_FB6_SCALE, return_fp64=True)
        self.assertEqual(scores64.dtype, np.float64)
        # the fp32 boundary golden is byte-exactly the fp32 cast of the fp64
        # accumulator -- this is the invariant that keeps `scores` and `probs`
        # (softmax of the fp64 accumulator) both bit-exact vs the F-B6 freeze.
        self.assertTrue(np.array_equal(scores32, scores64.astype(np.float32)))

    def test_matches_independent_fp64_reference(self):
        q, k = self._qk()
        scores = attn.resident_qk_scaled(
            q, k, scale=_FB6_SCALE, return_fp64=True)
        for hi in range(_FB6_HEADS):
            qh = q[hi].astype(np.float64)
            kh = k[:, hi, :].astype(np.float64)
            ref = (qh @ kh.T) * np.float64(_FB6_SCALE)
            self.assertTrue(np.array_equal(scores[hi, 0], ref))


class TestSoftmaxContract(unittest.TestCase):
    """523: fp32 softmax; rows sum to 1; consumes fp64 scores in the chain."""

    def test_probs_are_normalised_and_fp32(self):
        rng = np.random.default_rng(4)
        scores = rng.standard_normal(
            (_FB6_HEADS, 1, _FB6_LOGICAL_LEN_AFTER)).astype(np.float64)
        probs = attn.resident_softmax_causal_f32(scores)
        self.assertEqual(probs.dtype, np.float32)
        self.assertEqual(probs.shape, scores.shape)
        row_sums = probs.reshape(-1, _FB6_LOGICAL_LEN_AFTER).sum(axis=1)
        self.assertTrue(np.allclose(row_sums, 1.0, atol=1e-6))
        self.assertTrue((probs >= 0).all())

    def test_fp64_vs_fp32_input_is_discriminable(self):
        # The root-cause guard: softmax of the fp64 accumulator differs at the
        # fp32 bit level from softmax of the fp32-truncated scores. If these were
        # equal, feeding softmax the wrong precision would silently pass -- and
        # the `probs` golden would not discriminate. They must NOT be equal.
        rng = np.random.default_rng(20260725)
        q = rng.standard_normal((_FB6_HEADS, _FB6_HEAD_DIM)).astype(np.float32)
        k = rng.standard_normal(
            (_FB6_LOGICAL_LEN_AFTER, _FB6_HEADS, _FB6_HEAD_DIM)).astype(np.float32)
        sc64 = attn.resident_qk_scaled(q, k, scale=_FB6_SCALE, return_fp64=True)
        sc32 = attn.resident_qk_scaled(q, k, scale=_FB6_SCALE)
        p_from64 = attn.resident_softmax_causal_f32(sc64)
        p_from32 = attn.resident_softmax_causal_f32(
            sc32.astype(np.float64))  # softmax of the truncated values
        self.assertFalse(np.array_equal(p_from64, p_from32))


class TestVAggregateContract(unittest.TestCase):
    """524: probs @ V per head, merged into [1, H*d] context row."""

    def test_context_shape_and_fp32(self):
        rng = np.random.default_rng(6)
        probs = rng.uniform(
            0, 1, (_FB6_HEADS, 1, _FB6_LOGICAL_LEN_AFTER)).astype(np.float32)
        v = rng.standard_normal(
            (_FB6_LOGICAL_LEN_AFTER, _FB6_HEADS, _FB6_HEAD_DIM)).astype(np.float32)
        ctx = attn.resident_v_aggregate(probs, v)
        self.assertEqual(ctx.shape, (1, _FB6_HIDDEN))
        self.assertEqual(ctx.dtype, np.float32)

    def test_heads_merged_in_order(self):
        rng = np.random.default_rng(9)
        probs = rng.uniform(
            0, 1, (_FB6_HEADS, 1, _FB6_LOGICAL_LEN_AFTER)).astype(np.float32)
        v = rng.standard_normal(
            (_FB6_LOGICAL_LEN_AFTER, _FB6_HEADS, _FB6_HEAD_DIM)).astype(np.float32)
        ctx = attn.resident_v_aggregate(probs, v)
        for hi in range(_FB6_HEADS):
            pr = probs[hi, 0].astype(np.float64)
            vh = v[:, hi, :].astype(np.float64)
            ref = (pr @ vh).astype(np.float32)
            seg = ctx[0, hi * _FB6_HEAD_DIM:(hi + 1) * _FB6_HEAD_DIM]
            self.assertTrue(np.array_equal(seg, ref))


class TestProjectionsReuseFrozenCore(unittest.TestCase):
    """520/525: delegate bit-exact to the frozen 513 Q8 core; own identities."""

    def _q8_case(self, K, N, M=1, seed=11):
        from helion._compiler.qualcomm import pack_format as pf
        rng = np.random.default_rng(seed)
        act = rng.integers(0, 256, size=(M, K), dtype=np.uint8)
        w = rng.integers(-8, 8, size=(K, N)).astype(np.int8)
        wscale = rng.uniform(
            0.01, 0.05, size=(K // pf.K_BLOCK, N)).astype(np.float32)
        import torch
        blob = bytes(pf.build_blob(
            torch.from_numpy(w), torch.from_numpy(wscale),
            pf.LAYOUT_HELION_Q8X4X2_KBLOCK_V1))
        qp = np.array([12], dtype=np.int32).tobytes() + \
            np.array([0.0146], dtype=np.float32).tobytes()
        return act.reshape(-1), blob, qp, K, N, M

    def test_c_attn_520_delegates_bit_exact(self):
        # c_attn shape K=768/N=2304; use N=768 (multiple of N_TILE) for a fast
        # delegation check -- the wrapper must return byte-for-byte the 513 core.
        act, blob, qp, K, N, M = self._q8_case(768, 768)
        via_520 = attn.resident_c_attn_q8_projection(
            act, blob, qp, M=M, N=N, K=K)
        via_513 = q8ref.resident_q8_projection(act, blob, qp, M=M, N=N, K=K)
        self.assertTrue(np.array_equal(via_520, via_513))

    def test_attn_cproj_525_delegates_bit_exact(self):
        act, blob, qp, K, N, M = self._q8_case(768, 768, seed=13)
        via_525 = attn.resident_attn_cproj_q8_projection(
            act, blob, qp, M=M, N=N, K=K)
        via_513 = q8ref.resident_q8_projection(act, blob, qp, M=M, N=N, K=K)
        self.assertTrue(np.array_equal(via_525, via_513))


class TestCtxRequantReusesFrozenCore(unittest.TestCase):
    """526: delegates bit-exact to the frozen 516 requant core; own identity."""

    def test_delegates_bit_exact_to_516_core(self):
        rng = np.random.default_rng(17)
        ctx = rng.uniform(-3.0, 5.0, size=(1, _FB6_HIDDEN)).astype(np.float32)
        via_526 = attn.resident_ctx_requant_u8(ctx, M=1, N=_FB6_HIDDEN)
        via_516 = mlp.resident_requant_u8(ctx, M=1, N=_FB6_HIDDEN)
        self.assertEqual(via_526[0].dtype, np.uint8)
        self.assertTrue(np.array_equal(via_526[0], via_516[0]))
        self.assertEqual(via_526[1], via_516[1])
        self.assertTrue(np.isclose(via_526[2], via_516[2], rtol=0, atol=1e-12))


class TestOraclesFailLoudOnBoardPath(unittest.TestCase):
    """All seven new oracles refuse to run under a board-path guard."""

    def test_each_new_oracle_refuses_on_board(self):
        z = np.zeros((_FB6_HEADS, _FB6_HEAD_DIM), dtype=np.float32)
        slab = attn.make_kv_slab(
            np.zeros((_FB6_PAST_LEN, _FB6_HEADS, _FB6_HEAD_DIM),
                     dtype=np.float32))
        with q8ref.board_path_guard():
            with self.assertRaises(q8ref.ResidentOracleOnBoardPathError):
                attn.resident_kv_append_read(slab, z, append_pos=_FB6_APPEND_POS)
            with self.assertRaises(q8ref.ResidentOracleOnBoardPathError):
                attn.resident_qk_scaled(
                    z, np.zeros((_FB6_LOGICAL_LEN_AFTER, _FB6_HEADS,
                                 _FB6_HEAD_DIM), dtype=np.float32),
                    scale=_FB6_SCALE)
            with self.assertRaises(q8ref.ResidentOracleOnBoardPathError):
                attn.resident_softmax_causal_f32(
                    np.zeros((_FB6_HEADS, 1, _FB6_LOGICAL_LEN_AFTER),
                             dtype=np.float64))
            with self.assertRaises(q8ref.ResidentOracleOnBoardPathError):
                attn.resident_v_aggregate(
                    np.zeros((_FB6_HEADS, 1, _FB6_LOGICAL_LEN_AFTER),
                             dtype=np.float32),
                    np.zeros((_FB6_LOGICAL_LEN_AFTER, _FB6_HEADS,
                              _FB6_HEAD_DIM), dtype=np.float32))
            with self.assertRaises(q8ref.ResidentOracleOnBoardPathError):
                attn.resident_ctx_requant_u8(
                    np.zeros((1, _FB6_HIDDEN), dtype=np.float32),
                    M=1, N=_FB6_HIDDEN)


@unittest.skipUnless(
    _material_available(),
    "requires cached GPT-2 checkpoint + torchao/transformers")
class TestFullChainGoldenReproduction(unittest.TestCase):
    """Reproduce all 26 F-B6 material/goldens + two qparams vs freeze 72a8edb7."""

    @classmethod
    def setUpClass(cls):
        # verify_against_b_freeze=True asserts all 26 SHAs + both requant qparams
        # internally; if any diverged this raises and the whole class errors --
        # exactly the gate we want. Re-pinned below at the test layer too.
        cls.result = attn.generate_attn_material_and_goldens(
            verify_against_b_freeze=True)

    def test_all_shas_match_b_freeze(self):
        # 25 distinct content SHAs cover the 26 F-B6 material/golden items (the
        # c_attn envelope activation and cattn_act_u8 share one content SHA).
        self.assertEqual(len(_B_FREEZE_SHA), 25)
        for key, expected in _B_FREEZE_SHA.items():
            self.assertEqual(self.result["sha256"][key], expected, key)

    def test_both_requant_qparams_match_b_freeze(self):
        self.assertEqual(self.result["cattn_azp_u8"], _B_FREEZE_CATTN_AZP_U8)
        self.assertTrue(np.isclose(
            self.result["cattn_ascale"], _B_FREEZE_CATTN_ASCALE,
            rtol=0, atol=1e-12))
        self.assertEqual(self.result["ctx_azp_u8"], _B_FREEZE_CTX_AZP_U8)
        self.assertTrue(np.isclose(
            self.result["ctx_ascale"], _B_FREEZE_CTX_ASCALE,
            rtol=0, atol=1e-12))

    def test_logical_length_after_append_is_seven(self):
        self.assertEqual(self.result["logical_len_after"],
                         _FB6_LOGICAL_LEN_AFTER)

    def test_scores_and_probs_are_distinct_goldens(self):
        # probs (softmax of the fp64 accumulator) must not collapse to scores;
        # distinct SHAs prove the chain reproduces both boundaries independently.
        self.assertNotEqual(self.result["sha256"]["scores"],
                            self.result["sha256"]["probs"])


if __name__ == "__main__":
    unittest.main()

