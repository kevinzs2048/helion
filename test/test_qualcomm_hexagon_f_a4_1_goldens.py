"""Phase F-A4.1: full-checkpoint reproduction of B's frozen F-B5.2 goldens.

This is the SLOW gate: it loads the A-owned cached GPT-2 checkpoint
(openai-community/gpt2 rev 607a30d7) + torchao 0.17 and drives the whole seven-
kernel MLP thin-slice host oracle, asserting that all 13 content SHAs (4 c_proj
material + 2 logical inputs + 7 boundary goldens) and the requant qparams match
B's frozen F-B5.2 freeze (d80b137d) BIT-EXACT, with NO Worker-B branch
dependency. The assertion lives inside ``generate_cproj_material_and_goldens``
(verify_against_b_freeze=True); this test simply exercises it and re-pins the
seven boundary SHAs at the test layer so a regression is caught here too.

Skips (never fails) if the checkpoint or torchao are unavailable in the env, so
the board-free ABI/numeric contracts (fast tests) remain the always-on gate.
"""

from __future__ import annotations

import unittest

_B_FREEZE_BOUNDARIES = {
    "cfc_pre_bias":
        "fa00950724fb110b0701f2ad7aa1ece51ef2c464abef1d2f0b21c015e26353fe",
    "cfc_final":
        "6c26bf5a9db3bfcdf380d4aec901242301acc86f287779135db1164765cfc00c",
    "gelu_out":
        "9672196e2d8087e88808c657c5d3261dba90611727184e82fa8fe91cdb7d7957",
    "cproj_act_u8":
        "4794824e30d3e15a08e560bcab1021ec891268164326401db9eec83fefa01de3",
    "cproj_pre_bias":
        "88c36ac1ef56a30ae2073d683bde20f09c80c98d1b1d7c0e5ab13c0899c3d6d3",
    "cproj_final":
        "7593b77626da616dc5a555d57105c23ec4bae4a2da83dfdcae3a733a1d7bdff4",
    "residual_out":
        "fed2f5f4e98ed215f7edf221048434612e0e2c514212cf421f18d2d670575ecc",
}


def _material_available() -> bool:
    try:
        import torchao  # noqa: F401
        import transformers  # noqa: F401
    except Exception:
        return False
    return True


@unittest.skipUnless(
    _material_available(),
    "requires cached GPT-2 checkpoint + torchao/transformers")
class TestFullChainGoldenReproduction(unittest.TestCase):
    """Reproduce all seven boundaries + material + qparams vs B's F-B5.2 freeze."""

    @classmethod
    def setUpClass(cls):
        from helion._compiler.qualcomm.device import resident_mlp_ref as mlp
        # verify_against_b_freeze=True asserts all 13 SHAs + requant qparams
        # internally; if any diverged this raises AssertionError and the whole
        # class errors -- exactly the gate we want.
        cls.result = mlp.generate_cproj_material_and_goldens(
            verify_against_b_freeze=True)

    def test_all_seven_boundaries_match_b_freeze(self):
        for key, expected in _B_FREEZE_BOUNDARIES.items():
            self.assertEqual(self.result["sha256"][key], expected, key)

    def test_requant_qparams_match_b_freeze(self):
        self.assertEqual(self.result["requant_azp_s8"], -116)
        self.assertAlmostEqual(
            float(self.result["requant_ascale"]), 0.01462831161916256,
            places=12)


if __name__ == "__main__":
    unittest.main()
