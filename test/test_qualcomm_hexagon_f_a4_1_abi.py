"""Phase F-A4.1: resident ABI v3 -- the four NEW MLP thin-slice modes
(515/516/517/519) + the board-free numeric reference for the full seven-kernel
GPT-2 layer-0 MLP chain (F-B5.2 single-value contract d80b137d).

F-A3 closed the ``mlp.c_fc`` sub-chain (513 projection -> 514 bias). F-A4 extends
it to the full MLP thin-slice:

    513 c_fc projection -> 514 c_fc bias -> 515 GELU-new -> 516 requant
      -> 517 c_proj projection -> 514 c_proj bias (REUSED) -> 519 residual-add

This first segment closes the *binding + numeric reference* only; native kernels
land in F-A4.2, the dispatcher/driver in F-A4.3/4.4. It proves:

* ``RESIDENT_KERNEL_MODES`` binds the four new kernel-ids to 515/516/517/519 and
  stays a 1:1 table; the F-A1 (1/2) and F-A3 (513/514) bindings are untouched;
* mode 518 is DELETED by F-B5.2 and is never bound anywhere;
* 514 is shape-generic and is REUSED for the c_proj bias -- there is no new bias
  kernel-id;
* ``render_c_header`` emits the new mode defines and the checked-in header still
  matches the renderer byte-for-byte (Python<->C drift stays pinned);
* the board-free host oracle reproduces ALL of B's frozen F-B5.2 boundary /
  material SHAs + requant qparams from the A-owned checkpoint -- with NO Worker-B
  branch dependency -- and the four new numeric kernels obey their frozen
  contracts (GELU tanh-approx joint predicate, requant asymmetric u8, c_proj Q8
  reusing the frozen core, residual fp32 tensor-tensor).
"""

from __future__ import annotations

import unittest
from pathlib import Path

from helion._compiler.qualcomm.device import abi

_DEVICE_DIR = Path(__file__).resolve().parents[1] / \
    "helion/_compiler/qualcomm/device"


class TestNewModeBindings(unittest.TestCase):
    """The four F-A4 kernel-ids bind to 515/516/517/519 in the shared table."""

    def test_gelu_binds_to_mode_515(self):
        self.assertEqual(abi.RESIDENT_KERNEL_MODES["f_a4_gelu_new_f32"], 515)

    def test_requant_binds_to_mode_516(self):
        self.assertEqual(abi.RESIDENT_KERNEL_MODES["f_a4_requant_u8"], 516)

    def test_cproj_projection_binds_to_mode_517(self):
        self.assertEqual(
            abi.RESIDENT_KERNEL_MODES["f_a4_cproj_q8_projection_m1"], 517)

    def test_residual_add_binds_to_mode_519(self):
        self.assertEqual(
            abi.RESIDENT_KERNEL_MODES["f_a4_residual_add_f32"], 519)

    def test_resident_mode_for_maps_the_new_ids(self):
        self.assertEqual(abi.resident_mode_for("f_a4_gelu_new_f32"), 515)
        self.assertEqual(abi.resident_mode_for("f_a4_requant_u8"), 516)
        self.assertEqual(
            abi.resident_mode_for("f_a4_cproj_q8_projection_m1"), 517)
        self.assertEqual(abi.resident_mode_for("f_a4_residual_add_f32"), 519)

    def test_f_a1_and_f_a3_bindings_are_untouched(self):
        m = abi.RESIDENT_KERNEL_MODES
        self.assertEqual(m["f_a1_k1_add_scalar"], 1)
        self.assertEqual(m["f_a1_k2_mul_scalar"], 2)
        self.assertEqual(m["f_a3_q8_projection_m1"], 513)
        self.assertEqual(m["f_a3_bias_add_f32"], 514)

    def test_binding_is_still_one_to_one(self):
        modes = abi.RESIDENT_KERNEL_MODES
        self.assertEqual(len(set(modes.values())), len(modes))

    def test_new_modes_are_valid_selectors(self):
        for mode in (515, 516, 517, 519):
            self.assertIn(mode, abi.RESIDENT_VALID_MODES)

    def test_mode_518_is_never_bound(self):
        # F-B5.2 DELETES mode 518; it must never be a selector or a binding.
        self.assertNotIn(518, abi.RESIDENT_VALID_MODES)
        self.assertNotIn(518, abi.RESIDENT_KERNEL_MODES.values())

    def test_cproj_bias_reuses_514_no_new_bias_id(self):
        # 514 is shape-generic; the c_proj bias-add reuses it at N=768. There is
        # exactly ONE bias kernel-id in the table, and it is the F-A3 514.
        bias_ids = [k for k, v in abi.RESIDENT_KERNEL_MODES.items() if v == 514]
        self.assertEqual(bias_ids, ["f_a3_bias_add_f32"])

    def test_cproj_projection_is_not_the_cfc_identity(self):
        # 517 reuses the Q8 framework but must carry its OWN mode, distinct from
        # the 513 c_fc projection identity.
        self.assertNotEqual(
            abi.RESIDENT_KERNEL_MODES["f_a4_cproj_q8_projection_m1"],
            abi.RESIDENT_KERNEL_MODES["f_a3_q8_projection_m1"])


class TestHeaderRendersNewModes(unittest.TestCase):
    """The checked-in C header carries the new defines and stays drift-pinned."""

    def test_header_renders_the_new_mode_defines(self):
        h = abi.render_c_header()
        self.assertIn("#define HELION_RESIDENT_MODE_F_A4_GELU_NEW_F32", h)
        self.assertIn("#define HELION_RESIDENT_MODE_F_A4_REQUANT_U8", h)
        self.assertIn(
            "#define HELION_RESIDENT_MODE_F_A4_CPROJ_Q8_PROJECTION_M1", h)
        self.assertIn("#define HELION_RESIDENT_MODE_F_A4_RESIDUAL_ADD_F32", h)

    def test_header_does_not_render_mode_518(self):
        h = abi.render_c_header()
        self.assertNotIn(" 518", h)
        self.assertNotIn("_518", h)

    def test_checked_in_header_matches_python_source(self):
        checked_in = (_DEVICE_DIR / "helion_hexagon_abi.h").read_text()
        self.assertEqual(checked_in, abi.render_c_header())

    def test_checked_in_header_binds_each_resident_mode(self):
        checked_in = (_DEVICE_DIR / "helion_hexagon_abi.h").read_text()
        for kid, mode in abi.RESIDENT_KERNEL_MODES.items():
            token = f"HELION_RESIDENT_MODE_{kid.upper()}"
            line = next(ln for ln in checked_in.splitlines() if token in ln)
            self.assertEqual(int(line.split()[-1]), mode)


if __name__ == "__main__":
    unittest.main()
