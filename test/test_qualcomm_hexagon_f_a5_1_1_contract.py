"""Phase F-A5.1.1: attention+KV host-reference CONTRACT补齐 (identity/host ground
truth only) -- field-by-field pinning of the structured contract the future
device path must satisfy, plus the re-anchor of the authoritative F-B6 freeze
citation from the abbreviated ``8cb53c7e`` to the complete commit SHA.

These are "contracts the future device path must satisfy" -- NOT claims of
observing a real fd or a real board lifecycle. The KV/head/range/operator-map
fields are derived from the frozen F-B6.1 contract and single-sourced here as
local target constants citing the complete commit. ``transfer_ledger`` is
explicitly a DEFERRED F-A5.2 runtime/pool verification item -- it must never be
faked as device evidence at this segment.
"""

from __future__ import annotations

import unittest

from helion._compiler.qualcomm.device import resident_attention_ref as attn

# --- Complete F-B6 freeze authority (re-anchored from abbreviated 8cb53c7e). ---
_FB6_FREEZE_COMMIT = "72a8edb78dd0023310fbc1b64e7c62b6648a1229"

# --- F-B6.1 frozen contract field values, single-sourced as local constants. ---
_FB6_KV_CAPACITY = 16
_FB6_HEADS = 12
_FB6_HEAD_DIM = 64
_FB6_HIDDEN = 768
_FB6_QKV_FANOUT = 2304
_FB6_APPEND_POS = 6
_FB6_LOGICAL_LEN_BEFORE = 6
_FB6_LOGICAL_LEN_AFTER = 7
_FB6_BYTES_PER_SLAB = 49152          # 16*12*64*4
_FB6_SLAB_SHAPE = (16, 12, 64)
_FB6_SLAB_BYTE_STRIDES = (3072, 256, 4)
_FB6_APPEND_BYTE_OFFSET = 18432      # append_pos(6) * dim0 stride(3072)

_FB6_INVOKE_ORDER = (520, 514, 521, 522, 523, 524, 526, 525, 514, 519)


class TestFreezeAuthorityReAnchored(unittest.TestCase):
    """The oracle cites the COMPLETE F-B6 commit, not the abbreviated form."""

    def test_module_exposes_complete_freeze_commit(self):
        self.assertEqual(attn.FB6_FREEZE_COMMIT, _FB6_FREEZE_COMMIT)

    def test_freeze_commit_is_full_40_hex(self):
        self.assertEqual(len(attn.FB6_FREEZE_COMMIT), 40)
        int(attn.FB6_FREEZE_COMMIT, 16)  # raises if not hex

    def test_contract_reports_the_same_authority(self):
        c = attn.attention_kv_host_contract()
        self.assertEqual(c["freeze_authority"], _FB6_FREEZE_COMMIT)


class TestKvSlabDescriptor(unittest.TestCase):
    """kv_slab_descriptor: K/V two independent storages, fixed-capacity slab."""

    def _desc(self):
        return attn.attention_kv_host_contract()["kv_slab_descriptor"]

    def test_k_and_v_are_two_independent_storages(self):
        d = self._desc()
        self.assertIs(d["separate_storage"], True)
        self.assertEqual(sorted(d["storages"]), ["k", "v"])

    def test_offset_shape_strides_dtype(self):
        d = self._desc()
        self.assertEqual(d["offset"], 0)
        self.assertEqual(tuple(d["shape"]), _FB6_SLAB_SHAPE)
        self.assertEqual(tuple(d["byte_strides"]), _FB6_SLAB_BYTE_STRIDES)
        self.assertEqual(d["dtype"], "float32")

    def test_bytes_per_slab_is_49152(self):
        self.assertEqual(self._desc()["bytes_per_slab"], _FB6_BYTES_PER_SLAB)

    def test_append_offset_is_18432(self):
        d = self._desc()
        self.assertEqual(d["append_byte_offset"], _FB6_APPEND_BYTE_OFFSET)
        self.assertEqual(d["append_pos"], _FB6_APPEND_POS)
        self.assertEqual(d["capacity"], _FB6_KV_CAPACITY)

    def test_bytes_and_strides_are_internally_consistent(self):
        d = self._desc()
        shape = tuple(d["shape"])
        strides = tuple(d["byte_strides"])
        itemsize = 4  # float32
        # C-contiguous byte strides derived from shape.
        self.assertEqual(strides,
                         (shape[1] * shape[2] * itemsize,
                          shape[2] * itemsize, itemsize))
        self.assertEqual(d["bytes_per_slab"],
                         shape[0] * shape[1] * shape[2] * itemsize)
        self.assertEqual(d["append_byte_offset"], d["append_pos"] * strides[0])


class TestHeadLayout(unittest.TestCase):
    """head_layout: frozen shape/dtype for QKV/Q/K/V/per-head/scores/probs/ctx."""

    def _hl(self):
        return attn.attention_kv_host_contract()["head_layout"]

    def test_qkv_and_split_shapes(self):
        hl = self._hl()
        self.assertEqual(tuple(hl["qkv"]["shape"]), (1, _FB6_QKV_FANOUT))
        for name in ("q", "k", "v"):
            self.assertEqual(tuple(hl[name]["shape"]),
                             (_FB6_HEADS, _FB6_HEAD_DIM))
            self.assertEqual(hl[name]["dtype"], "float32")

    def test_heads_and_head_dim(self):
        hl = self._hl()
        self.assertEqual(hl["heads"], _FB6_HEADS)
        self.assertEqual(hl["head_dim"], _FB6_HEAD_DIM)

    def test_scores_probs_ctx_shapes(self):
        hl = self._hl()
        self.assertEqual(tuple(hl["scores"]["shape"]),
                         (_FB6_HEADS, 1, _FB6_LOGICAL_LEN_AFTER))
        self.assertEqual(tuple(hl["probs"]["shape"]),
                         (_FB6_HEADS, 1, _FB6_LOGICAL_LEN_AFTER))
        self.assertEqual(tuple(hl["ctx"]["shape"]), (1, _FB6_HIDDEN))
        for name in ("scores", "probs", "ctx"):
            self.assertEqual(hl[name]["dtype"], "float32")


class TestAttentionRange(unittest.TestCase):
    """attention_range: query pos=6, valid keys [0,7), logical 6->7, causal no-op."""

    def _ar(self):
        return attn.attention_kv_host_contract()["attention_range"]

    def test_query_position(self):
        self.assertEqual(self._ar()["query_position"], _FB6_APPEND_POS)

    def test_valid_keys_half_open_zero_to_seven(self):
        ar = self._ar()
        self.assertEqual(ar["valid_keys_start"], 0)
        self.assertEqual(ar["valid_keys_end"], _FB6_LOGICAL_LEN_AFTER)

    def test_logical_length_grows_six_to_seven(self):
        ar = self._ar()
        self.assertEqual(ar["logical_len_before"], _FB6_LOGICAL_LEN_BEFORE)
        self.assertEqual(ar["logical_len_after"], _FB6_LOGICAL_LEN_AFTER)

    def test_causal_mask_is_noop_for_m1(self):
        self.assertIs(self._ar()["causal_mask_noop"], True)


class TestModeOperatorMap(unittest.TestCase):
    """mode_operator_map: ten invokes, unique input/output/golden-key mapping."""

    def _mm(self):
        return attn.attention_kv_host_contract()["mode_operator_map"]

    def test_has_ten_invokes_in_frozen_order(self):
        mm = self._mm()
        self.assertEqual(len(mm), 10)
        self.assertEqual(tuple(e["mode"] for e in mm), _FB6_INVOKE_ORDER)

    def test_invoke_indices_are_zero_to_nine(self):
        mm = self._mm()
        self.assertEqual([e["invoke_index"] for e in mm], list(range(10)))

    def test_each_invoke_carries_operator_input_output_golden(self):
        for e in self._mm():
            for field in ("operator", "input", "output", "golden_key"):
                self.assertIn(field, e)
                self.assertTrue(e[field])

    def test_two_bias_adds_share_mode_but_differ_in_io(self):
        # both bias-adds are mode 514 (reuse), but their invoke_index / input /
        # output / golden_key are distinct -- the map is keyed by invoke, not mode.
        mm = self._mm()
        bias = [e for e in mm if e["mode"] == 514]
        self.assertEqual(len(bias), 2)
        self.assertNotEqual(bias[0]["invoke_index"], bias[1]["invoke_index"])
        self.assertNotEqual(bias[0]["output"], bias[1]["output"])
        self.assertNotEqual(bias[0]["golden_key"], bias[1]["golden_key"])

    def test_golden_keys_reference_real_produced_goldens(self):
        # every golden_key must be a real key the oracle actually produces --
        # assert each is in the frozen SHA target key set (which mirrors the
        # oracle's `sha256` dict), so the map can't cite a nonexistent golden.
        target_keys = set(attn._B_FREEZE_SHA)  # noqa: SLF001
        for e in self._mm():
            gk = e["golden_key"]
            keys = gk if isinstance(gk, (list, tuple)) else [gk]
            for k in keys:
                self.assertIn(k, target_keys, f"{e['mode']} -> {k}")


class TestTransferLedgerDeferred(unittest.TestCase):
    """transfer_ledger is a DEFERRED F-A5.2 item, never faked as device evidence."""

    def _tl(self):
        return attn.attention_kv_host_contract()["transfer_ledger"]

    def test_status_is_deferred_to_f_a5_2(self):
        self.assertEqual(self._tl()["status"], "deferred_to_f_a5_2")

    def test_not_faked_as_device_evidence(self):
        tl = self._tl()
        self.assertIs(tl["faked_as_device_evidence"], False)
        self.assertIs(tl["observed_on_board"], False)


if __name__ == "__main__":
    unittest.main()
