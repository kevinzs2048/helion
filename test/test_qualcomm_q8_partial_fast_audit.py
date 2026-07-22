"""A-Q8.1b: host guards for the PATH_FAST (HVX vrmpy) partial.

Step 0 audited the gap; A-Q8.1b wired it. These pin the wired state: the region
lowers a fast partial that is byte-identical to the mode-10 HVX golden, the
#include / extern "C" hazard is fixed by hoisting, the fast artifact has a
distinct build id from slow, and the disassembly hard gate (vrmpy present, no
qf32/fp32, no slow/fast_fake call) holds on the compiler-generated object. No
board numerical judgement -- that is Worker-B's T4.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

from helion._compiler.qualcomm import matmul_region_codegen as mrc
from helion._compiler.qualcomm import q8_partial
from helion._compiler.qualcomm import q8_partial_device as qpd
from helion._compiler.qualcomm.c_ast_walker import PATH_FAST
from helion._compiler.qualcomm.c_ast_walker import _emit_q8_partial_region_c

AUDIT = Path(__file__).resolve().parent / "qualcomm_aq81b_audit"


class TestFastPartialIsNowWired(unittest.TestCase):
    """Step 0 found the fast partial was a gap; A-Q8.1b wires it. These pin the
    wired state."""

    def test_region_lowered_fast_partial_emits_hvx(self):
        from helion._compiler.qualcomm import q8_partial_emit as qpe
        src = _emit_q8_partial_region_c("_helion_x", 1, 128, 512, PATH_FAST)
        sym = "_hexkl_q8_partial_helion_x"
        self.assertIn(sym, src)
        self.assertIn("Q6_Vw_vrmpyacc_VwVubVb", src)
        # it is the shared generator, renamed
        self.assertEqual(src, qpe.partial_hvx_compute_c(sym))

    def test_hvx_generator_is_byte_identical_to_mode_10(self):
        from helion._compiler.qualcomm import q8_partial_emit as qpe
        self.assertEqual(qpe.partial_hvx_compute_c("q8_partial_hvx"),
                         q8_partial.KERNEL_HVX_C)

    def test_mode_10_hvx_literal_is_not_region_lowered(self):
        # the mode-10 kernel is a fixed literal on the quantized path; it is NOT
        # produced by matmul-region lowering and must not impersonate it.
        self.assertIn("q8_partial_hvx", q8_partial.KERNEL_HVX_C)
        self.assertNotIn("_hexkl_q8_partial_", q8_partial.KERNEL_HVX_C)

    def test_region_microkernel_is_merged_mn_not_partial(self):
        mk = mrc.emit_microkernel_matmul_region_c("_hexkl_region_x", 1, 128, 512)
        # writes the merged [M,N] result, not the [M,D,N] partial
        self.assertIn("out+mm*", mk.replace(" ", ""))
        self.assertNotIn("(m * D + d) * N", mk)


class TestModeTenHvxReferenceIntact(unittest.TestCase):
    """The reference the future shared generator must be byte-identical to."""

    def test_reference_uses_vrmpy_and_is_integer(self):
        import re
        src = q8_partial.KERNEL_HVX_C
        self.assertIn("Q6_Vw_vrmpyacc_VwVubVb", src)
        # strip /* ... */ comments (which legitimately say "no float, no qf32")
        code = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
        for float_tok in ("qf32", "Q6_Vqf32", "float", ".sf"):
            self.assertNotIn(float_tok, code, f"HVX code contains {float_tok!r}")
        # int32 [M,D,N] out-gate addressing, K-blocks kept apart
        self.assertIn("(m * D + d) * N", src)

    def test_reference_reads_packed_body_by_closed_form(self):
        # same layout as slow: reads wp (packed q8x4x2 body), K-block of 256
        self.assertIn("const int D = K / 256;", q8_partial.KERNEL_HVX_C)


class TestIncludeExternCHazardFixed(unittest.TestCase):
    """point 7: the HVX source begins with #include; kernel_cpp HOISTS those
    ABOVE the extern "C" block. These pin the fix."""

    def test_hvx_source_has_top_level_includes(self):
        head = q8_partial.KERNEL_HVX_C.lstrip()
        self.assertTrue(head.startswith("#include"),
                        "the HVX source leads with #include -- the hazard")
        self.assertIn("#include <hexagon_types.h>", q8_partial.KERNEL_HVX_C)

    def test_kernel_cpp_hoists_hvx_includes_above_extern_c(self):
        from helion._compiler.qualcomm import q8_partial_emit as qpe
        wrapped = qpd.kernel_cpp(qpe.partial_hvx_compute_c("_hexkl_q8_partial_x"))
        externc_at = wrapped.index('extern "C" {')
        include_at = wrapped.index("#include <hexagon_types.h>")
        self.assertLess(include_at, externc_at,
                        "the HVX include must be ABOVE the extern \"C\" block")
        # and NOT a second copy inside the block
        self.assertNotIn("#include <hexagon_types.h>", wrapped[externc_at:])

    def test_slow_kernel_cpp_output_is_unchanged_by_the_hoist(self):
        # slow's compute has NO includes, so hoisting is a no-op and its bytes
        # (hence its build id) do not move.
        slow = qpd.kernel_cpp("int _hexkl_q8_partial_x(){return 0;}")
        self.assertIn('extern "C" {', slow)
        self.assertNotIn("#include <hexagon_types.h>", slow)


_SDK = os.environ.get("HEXAGON_SDK_ROOT")


class TestFastArtifactIdentityAndCodegen(unittest.TestCase):
    """The compiler-generated fast artifact: distinct build id, real HVX object."""

    def test_fast_build_id_differs_from_slow_via_path_and_source(self):
        from helion._compiler.qualcomm import q8_partial_jit as jit
        if not _SDK:
            self.skipTest("HEXAGON_SDK_ROOT not set")
        slow = jit.build_descriptor(1, 128, 512, "slow")
        fast = jit.build_descriptor(1, 128, 512, "fast")
        self.assertNotEqual(fast["build_id"], slow["build_id"])
        self.assertNotEqual(fast["hashes"]["generated_source"],
                            slow["hashes"]["generated_source"])
        self.assertNotEqual(fast["hashes"]["spec"], slow["hashes"]["spec"])
        # slow id is the delivered A-Q8.1a id, unchanged
        self.assertEqual(slow["build_id"],
                         "72575b673d1b6eb6888b62ef4152e108")

    def test_fast_all_shapes_share_one_build_id(self):
        from helion._compiler.qualcomm import q8_partial_jit as jit
        if not _SDK:
            self.skipTest("HEXAGON_SDK_ROOT not set")
        ids = {s: jit.build_descriptor(*s, "fast")["build_id"]
               for s in ((1, 64, 256), (1, 128, 512), (4, 128, 512))}
        self.assertEqual(len(set(ids.values())), 1, ids)

    def test_fast_object_passes_the_disassembly_hard_gate(self):
        import sys
        if not _SDK:
            self.skipTest("HEXAGON_SDK_ROOT not set")
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import qualcomm_m5b_judge as judge

        from helion._compiler.qualcomm import q8_partial_jit as jit
        from helion._compiler.qualcomm.device import hexagon_cross as hx
        from helion._compiler.qualcomm.device_jit import HelionDeviceJitRunner

        d = jit.build_descriptor(1, 128, 512, "fast")
        r = HelionDeviceJitRunner(workdir=Path(tempfile.mkdtemp()))
        try:
            b = r.build_q8_partial(d["compute_source"], 1, 128, 512, "fast")
            self.assertIn("DSP6", hx.assert_hexagon_elf(b.so_path))
            body = judge.entry_disassembly(b.so_path, Path(_SDK),
                                           d["symbol"]).lower()
            self.assertGreater(body.count("vrmpy"), 0)     # vectorized K-dot
            self.assertGreater(body.count("vmem"), 0)      # vector load/store
            self.assertEqual(body.count("qf32"), 0)        # no qf32
            self.assertEqual(body.count("sfadd"), 0)       # no IEEE fp add
            self.assertEqual(body.count("sfmpy"), 0)       # no IEEE fp mul
            self.assertEqual(body.count(" call "), 0)      # no slow/fast_fake call
        finally:
            r.close()


class TestFrozenPrecompileEvidence(unittest.TestCase):
    def test_reference_precompile_evidence_present_and_passes_gate(self):
        ev = json.loads((AUDIT / "hvx_reference_precompile.json").read_text())
        self.assertIn("REFERENCE", ev["note"])
        c = ev["disasm_counts"]
        self.assertGreater(c["vrmpy"], 0)
        self.assertEqual(c["qf32"], 0)
        self.assertEqual(c["sfadd"], 0)
        self.assertEqual(c["sfmpy"], 0)
        self.assertGreater(c["vmem"], 0)
        self.assertTrue(ev["hard_gate"]["vrmpy_gt_0"])
        self.assertTrue(ev["hard_gate"]["qf32_fp32_zero"])

    def test_reference_source_sha_matches_the_literal(self):
        import hashlib
        ev = json.loads((AUDIT / "hvx_reference_precompile.json").read_text())
        self.assertEqual(
            ev["reference_source_sha256"],
            hashlib.sha256(q8_partial.KERNEL_HVX_C.encode()).hexdigest(),
            "the frozen evidence is for a different HVX source than the current "
            "reference -- regenerate the precompile")


class TestCompilerGeneratedFastEvidenceIdentity(unittest.TestCase):
    """A-Q8.1b.1: the augmented fast evidence carries the full identity."""

    def _ev(self):
        return json.loads(
            (AUDIT / "fast_compiler_generated.json").read_text())

    def test_evidence_has_identity_fields_and_marks_untested(self):
        ev = self._ev()
        for k in ("compiler_commit_fast", "sdk_frozen_for_t4",
                  "toolchain_version", "compiler_binary_sha256",
                  "target_symbol", "hashes", "fast_build_id", "slow_build_id",
                  "elf_sha256_this_build", "disasm_counts"):
            self.assertIn(k, ev, f"fast evidence missing {k}")
        self.assertEqual(ev["silicon_numerics"], "not_tested")
        self.assertEqual(ev["slow_build_id"],
                         "72575b673d1b6eb6888b62ef4152e108")
        self.assertTrue(ev["fast_ne_slow_build_id"])
        self.assertNotEqual(ev["fast_build_id"], ev["slow_build_id"])
        for h in ("kernel", "ir", "generated_source", "adapter", "spec",
                  "artifact"):
            self.assertRegex(ev["hashes"][h], r"^[0-9a-f]{64}$")

    def test_toolchain_identity_record(self):
        tid = json.loads((AUDIT / "toolchain_identity.json").read_text())
        self.assertEqual(tid["t4_frozen_sdk"], "6.5.0.0")
        self.assertTrue(tid["compiler_binary_identical_across_sdk"])
        self.assertTrue(tid["slow_build_id_identical_across_sdk"])
        self.assertFalse(tid["elf_reproducible"])
        self.assertTrue(tid["slow_build_id_unchanged"])


if __name__ == "__main__":
    unittest.main()
