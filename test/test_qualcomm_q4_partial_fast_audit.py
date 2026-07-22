"""A-Q4.1b.0: the int4 PATH_FAST compiler-artifact contract (audit only).

Freezes the FAST compiler REALITY -- build identity + structural disassembly --
from a real ``@helion.kernel -> matmul-region -> q4_partial_i32 -> PATH_FAST``
fresh build. NO FAST manifests, NO schema, NO board here: Worker-B independently
freezes ``gapb.q4_partial_fast_artifact.v1`` from its OWN fresh-build/objdump and
does not trust A's JSON. The counts asserted here are recomputed from a fresh
build in this process, not transcribed from a report.

Hard structural gates (fresh disassembly):
* ``vrmpy > 0`` (the integer u8xu4 dot is vectorised -- no scalar K-dot fallback);
* ``vand > 0`` and ``vlsr > 0`` (the nibble is unpacked IN-REGISTER);
* ``vsub > 0`` (the -8*actsum midpoint correction is IN the kernel);
* ``qf32 = sfadd = sfmpy = fma = call = 0`` (raw integer; no float, no libcall);
* no scalar K-dot accumulate fallback; no call to the slow / mode-11 / any
  hand-written compute symbol;
* the FAST build id differs from the slow id and the q8 + epilogue ids.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
AD = HERE / "qualcomm_aq41b_fast_audit"
AUDIT = json.loads((AD / "fast_audit.json").read_text())
_SDK = os.environ.get("HEXAGON_SDK_ROOT")

FAST_BUILD_ID = "30266ae9cefbd1bf18c365e120736d09"
SLOW_BUILD_ID = "d2e31b54a5176705df3e07bc3043a144"
Q8_SLOW_BUILD_ID = "72575b673d1b6eb6888b62ef4152e108"
Q8_FAST_BUILD_ID = "8c440af7518f8956b9afe19b1e16c7dd"
EPILOGUE_BUILD_ID = "1bad9fa393cb3975518b883bdeae6a6e"
FAST_SYMBOL = "_hexkl_q4_partial_helion_matmul_u8_i4"


def _fresh_fast():
    import sys
    sys.path.insert(0, str(HERE))
    import qualcomm_m5b_judge as judge

    from helion._compiler.qualcomm import q4_partial_jit as jit
    from helion._compiler.qualcomm.device import hexagon_cross as hx
    from helion._compiler.qualcomm.device_jit import HelionDeviceJitRunner

    d = jit.build_descriptor(1, 128, 512, "fast")
    runner = HelionDeviceJitRunner(workdir=Path(tempfile.mkdtemp()))
    try:
        b = runner.build_q4_partial(d["compute_source"], 1, 128, 512, "fast")
        machine = hx.assert_hexagon_elf(b.so_path)
        raw = judge.entry_disassembly(b.so_path, Path(_SDK), d["symbol"])
    finally:
        runner.close()
    asm = "\n".join(
        mm.group(1) for ln in raw.splitlines()
        if (mm := re.match(
            r"^\s*[0-9a-f]+:\t[0-9a-f ]+\t[0-9a-f]{8}\s*(.*)$", ln))).lower()
    c = lambda p: len(re.findall(p, asm))  # noqa: E731
    counts = {"vrmpy": c(r"vrmpy"), "vand": c(r"vand"), "vlsr": c(r"vlsr"),
              "vsub": c(r"vsub"), "vmem": c(r"vmemu?"),
              "qf32": c(r"qf32") + c(r"\.qf32"), "sfadd": c(r"sfadd"),
              "sfmpy": c(r"sfmpy"), "fma": c(r"\w*fma\w*"), "call": c(r"callr?"),
              "scalar_kdot": c(r"\+=\s*mpyi?\b") + c(r"\bmpyi?acc\b"),
              "slow_or_mode11_call": (c(r"q4_partial_slow") + c(r"q4_partial_hvx")
                                      + c(r"q4_partial_fast_fake"))}
    return d, machine, counts


class TestFrozenAuditStructure(unittest.TestCase):
    """SDK-free checks on the committed audit record."""

    def test_identity_and_flags(self):
        self.assertEqual(AUDIT["target"], "PATH_FAST")
        self.assertEqual(AUDIT["compiler_commit"], "0296e7b2")
        self.assertEqual(AUDIT["fast_build_id"], FAST_BUILD_ID)
        self.assertEqual(AUDIT["slow_build_id"], SLOW_BUILD_ID)
        self.assertTrue(AUDIT["fast_ne_slow"])
        self.assertNotEqual(AUDIT["fast_build_id"], SLOW_BUILD_ID)
        self.assertEqual(AUDIT["source_origin"], "helion_codegen")
        self.assertEqual(AUDIT["target_symbol"], FAST_SYMBOL)
        self.assertEqual(AUDIT["silicon_numerics"], "not_tested")
        self.assertEqual(len(set(AUDIT["hashes"].values())), 6)
        # the real API keyword is lowering_path (not path)
        self.assertIn("lowering_path='fast'", AUDIT["public_api"])

    def test_frozen_counts_pass_the_structural_gates(self):
        c = AUDIT["counts"]
        self.assertGreater(c["vrmpy"], 0)
        self.assertGreater(c["vand"], 0)
        self.assertGreater(c["vlsr"], 0)
        self.assertGreater(c["vsub"], 0)
        for k in ("qf32", "sfadd", "sfmpy", "fma", "call", "scalar_kdot",
                  "slow_or_mode11_call"):
            self.assertEqual(c[k], 0, k)

    def test_raw_disasm_present(self):
        raw = (AD / "fast_disasm.txt").read_text()
        self.assertIn(FAST_SYMBOL, raw)
        self.assertRegex(raw, r"vrmpy")


class TestFreshBuildMatchesFrozen(unittest.TestCase):
    """Recompute from a fresh build -- the audit is not trusted as-is."""

    @unittest.skipUnless(_SDK, "no SDK")
    def test_fresh_fast_disasm_and_identity(self):
        d, machine, counts = _fresh_fast()
        self.assertIn("DSP6", machine)
        self.assertEqual(d["symbol"], FAST_SYMBOL)
        self.assertEqual(d["build_id"], FAST_BUILD_ID)
        # distinctness from slow + q8 + epilogue
        self.assertNotIn(d["build_id"], (SLOW_BUILD_ID, Q8_SLOW_BUILD_ID,
                                         Q8_FAST_BUILD_ID, EPILOGUE_BUILD_ID))
        self.assertEqual(len(set(d["hashes"].values())), 6)
        # structural hard gates on the FRESH disassembly
        self.assertGreater(counts["vrmpy"], 0)
        self.assertGreater(counts["vand"], 0)
        self.assertGreater(counts["vlsr"], 0)
        self.assertGreater(counts["vsub"], 0)
        self.assertGreater(counts["vmem"], 0)
        for k in ("qf32", "sfadd", "sfmpy", "fma", "call", "scalar_kdot",
                  "slow_or_mode11_call"):
            self.assertEqual(counts[k], 0, f"fast should have no {k}: {counts}")
        # fresh == frozen (the report can't drift from the build)
        self.assertEqual(counts, AUDIT["counts"])

    @unittest.skipUnless(_SDK, "no SDK")
    def test_hashes_match_frozen_descriptor(self):
        d, _, _ = _fresh_fast()
        self.assertEqual(d["hashes"], AUDIT["hashes"])


if __name__ == "__main__":
    unittest.main()
