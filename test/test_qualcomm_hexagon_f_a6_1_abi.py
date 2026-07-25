"""Phase F-A6.1 (identity & host reference), segment 1: the TWO new full-block
modes -- 527 (``f_a6_ln_requant_u8``) and 528 (``f_a6_layernorm_f32``) -- bound
1:1 to the F-B7 single-value contract (frozen commit
``470fc8c95b58afc63abbc05e428ae62791627224``).

F-A5 closed the GPT-2 layer-0 M=1 attention+KV thin-slice (520-526). F-A6 joins
the accepted attention (F-A5.4) and MLP (F-A4) slices into ONE full transformer
block decode, which needs LayerNorm on device (today ``ln_1`` is a host
precompute) and a requant at each LN->consumer boundary. The frozen 21-invoke
order (F-B7) is:

    528 ln_1 -> 527 requant -> [attention 10] -> 528 ln_2 -> 527 requant
      -> [MLP 7]

F-B7 single-value identity decisions this segment implements (NOT decides):

* mode 528 is ONE shape-generic LayerNorm reused for BOTH ln_1 and ln_2 (gamma
  and beta are ordinary descriptor operands; the kernel binds no ln_1/ln_2
  constant), so there is exactly ONE layernorm kernel-id;
* mode 527 ``f_a6_ln_requant_u8`` carries its OWN build identity and forwards to
  the frozen 516 requant numeric core -- it is NOT mode 526 (which keeps its
  attention-ctx identity) and NOT mode 516 itself;
* 526 is byte-identically untouched (attention ctx requant keeps its identity);
* mode 518 stays DELETED, 512-526 zero drift, ABI v3 unchanged.

This segment closes the *binding + identity* only; the host LayerNorm reference,
the two 776B envelopes, and the host-only full-block reproduction ride in the
companion ref test. The F-B7 mode meanings are single-sourced here as local
constants citing the frozen commit; the B freeze dir is NOT in A's tree.
"""

from __future__ import annotations

import unittest
from pathlib import Path

from helion._compiler.qualcomm.device import abi

_DEVICE_DIR = Path(__file__).resolve().parents[1] / \
    "helion/_compiler/qualcomm/device"

# --- F-B7 frozen contract (commit 470fc8c9), single-sourced as local constants.
# NOT imported from B's freeze dir (not in A's tree). ---
_FB7_FREEZE_COMMIT = "470fc8c95b58afc63abbc05e428ae62791627224"
_FB7_MODE_LN_REQUANT = 527  # f_a6_ln_requant_u8, own identity, forwards to 516
_FB7_MODE_LAYERNORM = 528  # f_a6_layernorm_f32, shape-generic, reused ln_1/ln_2
_FB7_NEW_MODES = frozenset({527, 528})
_FB7_FORBIDDEN_MODE = 518
_A6_ID_FOR_MODE = {
    527: "f_a6_ln_requant_u8",
    528: "f_a6_layernorm_f32",
}
# the frozen 21-invoke order (F-B7): 528 527 [attention 10] 528 527 [MLP 7].
_FB7_BLOCK_ORDER = (
    528, 527, 520, 514, 521, 522, 523, 524, 526, 525, 514, 519,
    528, 527, 513, 514, 515, 516, 517, 514, 519,
)


class TestNewFullBlockModeBindings(unittest.TestCase):
    """The two F-A6 kernel-ids bind to 527/528 one-to-one with F-B7."""

    def test_each_new_id_binds_to_its_frozen_mode(self):
        m = abi.RESIDENT_KERNEL_MODES
        for mode, kid in _A6_ID_FOR_MODE.items():
            self.assertEqual(m[kid], mode)
            self.assertEqual(abi.resident_mode_for(kid), mode)

    def test_new_ids_cover_exactly_the_frozen_full_block_modes(self):
        bound = {v for k, v in abi.RESIDENT_KERNEL_MODES.items()
                 if k.startswith("f_a6_")}
        self.assertEqual(bound, _FB7_NEW_MODES)

    def test_binding_is_still_one_to_one(self):
        modes = abi.RESIDENT_KERNEL_MODES
        self.assertEqual(len(set(modes.values())), len(modes))

    def test_new_modes_are_valid_selectors(self):
        for mode in _FB7_NEW_MODES:
            self.assertIn(mode, abi.RESIDENT_VALID_MODES)

    def test_layernorm_is_a_single_shape_generic_id(self):
        # 528 is ONE kernel-id reused for both ln_1 and ln_2 -- there is not a
        # separate ln_1 mode and ln_2 mode.
        ln_ids = [k for k, v in abi.RESIDENT_KERNEL_MODES.items()
                  if v == _FB7_MODE_LAYERNORM]
        self.assertEqual(ln_ids, ["f_a6_layernorm_f32"])


class TestLnRequantIdentityIsDistinct(unittest.TestCase):
    """527 forwards to the 516 core but is NEITHER 526 NOR 516 in identity."""

    def test_527_is_not_526(self):
        m = abi.RESIDENT_KERNEL_MODES
        self.assertNotEqual(m["f_a6_ln_requant_u8"], m["f_a5_ctx_requant_u8"])

    def test_527_is_not_516(self):
        m = abi.RESIDENT_KERNEL_MODES
        self.assertNotEqual(m["f_a6_ln_requant_u8"], m["f_a4_requant_u8"])

    def test_three_requant_ids_are_distinct_modes(self):
        # 516 (mlp gelu requant), 526 (attention ctx requant), 527 (ln requant):
        # three separate identities that all forward to the same numeric core.
        m = abi.RESIDENT_KERNEL_MODES
        modes = {m["f_a4_requant_u8"], m["f_a5_ctx_requant_u8"],
                 m["f_a6_ln_requant_u8"]}
        self.assertEqual(len(modes), 3)


class TestLegacyBindingsZeroDrift(unittest.TestCase):
    """512-526 are byte-identical; 518 stays deleted; ABI v3 unchanged."""

    def test_all_pre_a6_bindings_untouched(self):
        m = abi.RESIDENT_KERNEL_MODES
        expected = {
            "f_a1_k1_add_scalar": 1, "f_a1_k2_mul_scalar": 2,
            "f_a3_q8_projection_m1": 513, "f_a3_bias_add_f32": 514,
            "f_a4_gelu_new_f32": 515, "f_a4_requant_u8": 516,
            "f_a4_cproj_q8_projection_m1": 517, "f_a4_residual_add_f32": 519,
            "f_a5_c_attn_q8_projection_m1": 520, "f_a5_kv_append_read": 521,
            "f_a5_qk_scaled": 522, "f_a5_softmax_causal_f32": 523,
            "f_a5_v_aggregate": 524, "f_a5_attn_cproj_q8_projection_m1": 525,
            "f_a5_ctx_requant_u8": 526,
        }
        for kid, mode in expected.items():
            self.assertEqual(m[kid], mode)

    def test_mode_518_is_never_bound(self):
        self.assertNotIn(_FB7_FORBIDDEN_MODE, abi.RESIDENT_VALID_MODES)
        self.assertNotIn(_FB7_FORBIDDEN_MODE, abi.RESIDENT_KERNEL_MODES.values())

    def test_abi_versions_unchanged(self):
        self.assertEqual(abi.ABI_VERSION, 2)
        self.assertEqual(abi.RESIDENT_ENTRY_ABI_VERSION, 3)

    def test_every_block_order_mode_is_bound(self):
        for mode in _FB7_BLOCK_ORDER:
            self.assertIn(mode, abi.RESIDENT_VALID_MODES)


class TestHeaderRendersNewModes(unittest.TestCase):
    """The checked-in C header carries the new defines and stays drift-pinned."""

    def test_header_renders_the_new_mode_defines(self):
        h = abi.render_c_header()
        for kid in _A6_ID_FOR_MODE.values():
            self.assertIn(f"#define HELION_RESIDENT_MODE_{kid.upper()}", h)

    def test_header_still_does_not_render_mode_518(self):
        h = abi.render_c_header()
        self.assertNotIn("_518", h)

    def test_checked_in_header_matches_python_source(self):
        checked_in = (_DEVICE_DIR / "helion_hexagon_abi.h").read_text()
        self.assertEqual(checked_in, abi.render_c_header())

    def test_checked_in_header_binds_each_new_mode(self):
        checked_in = (_DEVICE_DIR / "helion_hexagon_abi.h").read_text()
        for mode, kid in _A6_ID_FOR_MODE.items():
            token = f"HELION_RESIDENT_MODE_{kid.upper()}"
            line = next(ln for ln in checked_in.splitlines() if token in ln)
            self.assertEqual(int(line.split()[-1]), mode)


if __name__ == "__main__":
    unittest.main()
