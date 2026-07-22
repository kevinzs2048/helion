"""D-A3.5: HostRefRunner must report the FULL accepted epilogue symbol.

Cosmetic host-ref serialization defect: HostRefRunner.run_q8_epilogue emitted a
truncated epilogue symbol ("_hexkl_q8_epilogue_helion") while the accepted device
/manifest identity is the full "_hexkl_q8_epilogue_helion_q8_scalar_epilogue".
This is a host-ref evidence-only bug -- the device path, generated source, build
ids and manifests are unaffected. These tests pin the full symbol and assert the
frozen identities are byte-unchanged.
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np

from helion._compiler.qualcomm import phase_d_projection as pp
from helion._compiler.qualcomm import phase_d_model_manifest as mm


class TestHostRefEpilogueSymbol(unittest.TestCase):
    def test_hostref_returns_full_epilogue_symbol(self):
        runner = pp.HostRefRunner()
        partial = np.zeros((2, 3, 8), dtype=np.int32)   # [M, D, N]
        wscale = np.ones((3, 8), dtype=np.float32)       # [D, N]
        ascale = np.ones((2, 1), dtype=np.float32)       # [M, 1]
        _out, ev = runner.run_q8_epilogue("src", partial, wscale, ascale)
        self.assertEqual(ev["symbol"], pp.SCALAR_EPILOGUE_SYMBOL)
        self.assertEqual(ev["symbol"],
                         "_hexkl_q8_epilogue_helion_q8_scalar_epilogue")
        # build id and execution provenance unchanged
        self.assertEqual(ev["build_id"], pp.SCALAR_EPILOGUE_BUILD_ID)
        self.assertEqual(ev["execution"], "host-ref")

    def test_accepted_epilogue_identities_byte_unchanged(self):
        # the fix must not perturb the frozen Gap-B epilogue identity anywhere
        self.assertEqual(pp.SCALAR_EPILOGUE_SYMBOL,
                         "_hexkl_q8_epilogue_helion_q8_scalar_epilogue")
        self.assertEqual(pp.SCALAR_EPILOGUE_BUILD_ID,
                         "1bad9fa393cb3975518b883bdeae6a6e")
        from helion._compiler.qualcomm import phase_d_model as pdm
        self.assertEqual(pdm.EPILOGUE_SYMBOL, pp.SCALAR_EPILOGUE_SYMBOL)

    def test_q8_manifest_epilogue_symbol_unchanged(self):
        q8 = json.loads((Path(mm.__file__).parent / "phase_d_model_manifests"
                         / "Q8_model_manifest.json").read_text())
        # the accepted manifest identity already carries the full symbol;
        # HostRefRunner must match it (this is the drift the fix closes)
        self.assertEqual(q8["artifact_identity"]["epilogue_symbol"],
                         "_hexkl_q8_epilogue_helion_q8_scalar_epilogue")
        self.assertEqual(q8["artifact_identity"]["epilogue_symbol"],
                         pp.SCALAR_EPILOGUE_SYMBOL)


if __name__ == "__main__":
    unittest.main()
