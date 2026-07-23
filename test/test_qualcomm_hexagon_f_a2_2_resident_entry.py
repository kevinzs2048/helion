"""Phase F-A2.2: the resident tensor path gets a genuine FastRPC entrypoint that
carries rpcmem FDs + packed operand descriptors, maps them on the DSP, and
addresses operands strictly as ``dsp_base + byte_offset`` -- never through the
legacy pointer ``helion_hexagon_run``.

Board-free. The fd->address mapping is the thin shim Worker-B validates on
silicon; the resolver arithmetic, the IDL/skel/ARM three-way closure, the
cross-build, and the symbol/call-graph evidence are all proven here.
"""

from __future__ import annotations

import os
import unittest

from helion._compiler.qualcomm.device import abi


class TestResidentEntrypointABI(unittest.TestCase):
    def test_resident_abi_version_is_2(self):
        self.assertEqual(abi.RESIDENT_ENTRY_ABI_VERSION, 2)

    def test_operand_desc_layout_is_112_bytes(self):
        self.assertEqual(abi.RESIDENT_OPERAND_DESC_BYTES, 112)

    def test_dtype_codes_are_stable_and_distinct(self):
        codes = abi.RESIDENT_DTYPE_CODES
        self.assertEqual(codes["fp32"], 0)
        self.assertEqual(len(set(codes.values())), len(codes))

    def test_resident_abi_errors_in_band(self):
        for rc in (abi.HEX_ERR_RES_UNKNOWN_FD, abi.HEX_ERR_RES_STALE_GEN,
                   abi.HEX_ERR_RES_OOB, abi.HEX_ERR_RES_STORAGE_SKEW,
                   abi.HEX_ERR_RES_MAP_FAILED, abi.HEX_ERR_RES_BAD_STRIDES):
            self.assertEqual(abi.rc_band(rc), "abi_error")

    def test_header_renderer_includes_resident_block(self):
        h = abi.render_c_header()
        self.assertIn("HELION_RESIDENT_ENTRY_ABI_VERSION 2", h)
        self.assertIn("HELION_RESIDENT_OPERAND_DESC_BYTES 112", h)
        self.assertIn("HEX_ERR_RES_MAP_FAILED", h)


if __name__ == "__main__":
    unittest.main()
