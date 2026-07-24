"""Phase F-A5.1 (identity & board-free ground truth), segment 1: resident ABI v3
-- the SEVEN new attention+KV modes (520-526) + the reused 514/519, bound 1:1 to
the F-B6 single-value contract (frozen commit
``72a8edb78dd0023310fbc1b64e7c62b6648a1229``).

F-A4 closed the full GPT-2 layer-0 MLP thin-slice (513/514/515/516/517/519).
F-A5 extends residency to the GPT-2 layer-0 M=1 attention + KV thin-slice. The
frozen F-B6 invoke order is exactly:

    520 c_attn Q8 proj -> 514 c_attn bias -> 521 KV append+read -> 522 QK^T*scale
      -> 523 causal fp32 softmax -> 524 V-aggregate -> 526 ctx->u8 requant
      -> 525 attn c_proj Q8 proj -> 514 c_proj bias (REUSED) -> 519 residual-add

This segment closes the *binding + identity* only; the host numeric reference and
the 26-SHA material reproduction ride in the companion ref test. It proves:

* ``RESIDENT_KERNEL_MODES`` binds the seven new kernel-ids to 520-526 and stays a
  1:1 table; every F-A1 (1/2), F-A3 (513/514), and F-A4 (515/516/517/519) binding
  is byte-identically untouched (512-519 zero drift);
* mode 518 remains DELETED -- never bound anywhere;
* 514 (bias-add) and 519 (residual-add) are SHAPE-GENERIC and are REUSED for the
  c_attn/c_proj bias and the residual add -- there are no new bias/residual ids;
* c_attn (520) and attn-c_proj (525) reuse the Q8 packed-blob framework but carry
  their OWN modes, distinct from the c_fc (513) and mlp-c_proj (517) identities;
* ``render_c_header`` emits the new mode defines and the checked-in header still
  matches the renderer byte-for-byte (Python<->C drift stays pinned).

The F-B6 mode meanings are single-sourced here as local constants citing the
frozen commit; the B freeze dir is NOT in A's tree, so nothing is copied from it.
"""

from __future__ import annotations

import unittest
from pathlib import Path

from helion._compiler.qualcomm.device import abi

_DEVICE_DIR = Path(__file__).resolve().parents[1] / \
    "helion/_compiler/qualcomm/device"

# --- F-B6 frozen mode contract (commit 72a8edb7), single-sourced as local
# constants. NOT imported from B's freeze dir (not in A's tree). ---
_FB6_MODE_C_ATTN_PROJ = 520
_FB6_MODE_KV_APPEND_READ = 521
_FB6_MODE_QK_SCALED = 522
_FB6_MODE_SOFTMAX = 523
_FB6_MODE_V_AGG = 524
_FB6_MODE_ATTN_CPROJ_PROJ = 525
_FB6_MODE_CTX_REQUANT = 526
_FB6_MODE_BIAS_ADD = 514  # reused, shape-generic
_FB6_MODE_RESIDUAL_ADD = 519  # reused, shape-generic
_FB6_NEW_ATTENTION_MODES = frozenset({520, 521, 522, 523, 524, 525, 526})
_FB6_REUSED_MODES = frozenset({514, 519})
_FB6_FORBIDDEN_MODE = 518
_FB6_MIN_NEW_MODE = 520
_FB6_INVOKE_ORDER = (520, 514, 521, 522, 523, 524, 526, 525, 514, 519)

# The A-side kernel-id for each new attention mode.
_A5_ID_FOR_MODE = {
    520: "f_a5_c_attn_q8_projection_m1",
    521: "f_a5_kv_append_read",
    522: "f_a5_qk_scaled",
    523: "f_a5_softmax_causal_f32",
    524: "f_a5_v_aggregate",
    525: "f_a5_attn_cproj_q8_projection_m1",
    526: "f_a5_ctx_requant_u8",
}


class TestNewAttentionModeBindings(unittest.TestCase):
    """The seven F-A5 kernel-ids bind to 520-526 one-to-one with F-B6."""

    def test_each_new_id_binds_to_its_frozen_mode(self):
        m = abi.RESIDENT_KERNEL_MODES
        for mode, kid in _A5_ID_FOR_MODE.items():
            self.assertEqual(m[kid], mode)
            self.assertEqual(abi.resident_mode_for(kid), mode)

    def test_new_ids_cover_exactly_the_frozen_attention_modes(self):
        bound = {v for k, v in abi.RESIDENT_KERNEL_MODES.items()
                 if k.startswith("f_a5_")}
        self.assertEqual(bound, _FB6_NEW_ATTENTION_MODES)

    def test_legacy_bindings_are_byte_identical_zero_drift(self):
        # 1/2/513/514/515/516/517/519 must be untouched by the F-A5 additions.
        m = abi.RESIDENT_KERNEL_MODES
        self.assertEqual(m["f_a1_k1_add_scalar"], 1)
        self.assertEqual(m["f_a1_k2_mul_scalar"], 2)
        self.assertEqual(m["f_a3_q8_projection_m1"], 513)
        self.assertEqual(m["f_a3_bias_add_f32"], 514)
        self.assertEqual(m["f_a4_gelu_new_f32"], 515)
        self.assertEqual(m["f_a4_requant_u8"], 516)
        self.assertEqual(m["f_a4_cproj_q8_projection_m1"], 517)
        self.assertEqual(m["f_a4_residual_add_f32"], 519)

    def test_binding_is_still_one_to_one(self):
        modes = abi.RESIDENT_KERNEL_MODES
        self.assertEqual(len(set(modes.values())), len(modes))

    def test_new_modes_are_valid_selectors(self):
        for mode in _FB6_NEW_ATTENTION_MODES:
            self.assertIn(mode, abi.RESIDENT_VALID_MODES)

    def test_mode_518_is_never_bound(self):
        self.assertNotIn(_FB6_FORBIDDEN_MODE, abi.RESIDENT_VALID_MODES)
        self.assertNotIn(_FB6_FORBIDDEN_MODE, abi.RESIDENT_KERNEL_MODES.values())

    def test_min_new_mode_is_520(self):
        # F-A5 introduces no mode below 520; 518 stays the only gap.
        new = {v for k, v in abi.RESIDENT_KERNEL_MODES.items()
               if k.startswith("f_a5_")}
        self.assertEqual(min(new), _FB6_MIN_NEW_MODE)

    def test_bias_add_514_reused_no_new_bias_id(self):
        # 514 is shape-generic; c_attn/c_proj bias-adds reuse it. Exactly ONE
        # bias kernel-id, the F-A3 514.
        bias_ids = [k for k, v in abi.RESIDENT_KERNEL_MODES.items()
                    if v == _FB6_MODE_BIAS_ADD]
        self.assertEqual(bias_ids, ["f_a3_bias_add_f32"])

    def test_residual_add_519_reused_no_new_residual_id(self):
        # 519 is shape-generic; the attention residual reuses it. Exactly ONE
        # residual kernel-id, the F-A4 519.
        res_ids = [k for k, v in abi.RESIDENT_KERNEL_MODES.items()
                   if v == _FB6_MODE_RESIDUAL_ADD]
        self.assertEqual(res_ids, ["f_a4_residual_add_f32"])

    def test_c_attn_projection_is_its_own_identity(self):
        # 520 reuses the Q8 framework but is distinct from the 513 c_fc and 517
        # mlp-c_proj projection identities.
        m = abi.RESIDENT_KERNEL_MODES
        self.assertNotEqual(m["f_a5_c_attn_q8_projection_m1"],
                            m["f_a3_q8_projection_m1"])
        self.assertNotEqual(m["f_a5_c_attn_q8_projection_m1"],
                            m["f_a4_cproj_q8_projection_m1"])

    def test_attn_cproj_projection_is_its_own_identity(self):
        m = abi.RESIDENT_KERNEL_MODES
        self.assertNotEqual(m["f_a5_attn_cproj_q8_projection_m1"],
                            m["f_a3_q8_projection_m1"])
        self.assertNotEqual(m["f_a5_attn_cproj_q8_projection_m1"],
                            m["f_a4_cproj_q8_projection_m1"])
        self.assertNotEqual(m["f_a5_attn_cproj_q8_projection_m1"],
                            m["f_a5_c_attn_q8_projection_m1"])

    def test_frozen_invoke_order_modes_all_bound(self):
        # Every mode in the frozen 10-invoke order resolves to a bound kernel-id.
        for mode in _FB6_INVOKE_ORDER:
            self.assertIn(mode, abi.RESIDENT_VALID_MODES)


class TestHeaderRendersNewModes(unittest.TestCase):
    """The checked-in C header carries the new defines and stays drift-pinned."""

    def test_header_renders_the_new_mode_defines(self):
        h = abi.render_c_header()
        for kid in _A5_ID_FOR_MODE.values():
            self.assertIn(f"#define HELION_RESIDENT_MODE_{kid.upper()}", h)

    def test_header_still_does_not_render_mode_518(self):
        h = abi.render_c_header()
        self.assertNotIn(" 518", h)
        self.assertNotIn("_518", h)

    def test_checked_in_header_matches_python_source(self):
        checked_in = (_DEVICE_DIR / "helion_hexagon_abi.h").read_text()
        self.assertEqual(checked_in, abi.render_c_header())

    def test_checked_in_header_binds_each_new_mode(self):
        checked_in = (_DEVICE_DIR / "helion_hexagon_abi.h").read_text()
        for mode, kid in _A5_ID_FOR_MODE.items():
            token = f"HELION_RESIDENT_MODE_{kid.upper()}"
            line = next(ln for ln in checked_in.splitlines() if token in ln)
            self.assertEqual(int(line.split()[-1]), mode)


if __name__ == "__main__":
    unittest.main()
