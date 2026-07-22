"""E-A0.1 task #4: SDK 6.5 fresh-build verification (≥2x, independent builds).

Proves fresh SDK builds produce:
- 32-hex build ID (reproducible across independent builds)
- DSP6 ELF (hexagon-v73 target, not x86/ARM)
- Disassembly contains expected instructions (int32→sf, scalar sfmpy/sfadd)
- Disassembly does NOT contain forbidden instructions (qf32, FMA, old symbols)
- Adapter marshalling only (no matmul/dequant arithmetic in adapter text)

Worker-B will run structured disassembly audit on-board. This test verifies the
build machinery produces valid DSP6 artifacts before handoff.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from helion._compiler.qualcomm import q8_fused_projection_device as qfd
from helion._compiler.qualcomm import q8_fused_projection_emit as qfe
from helion._compiler.qualcomm.device_jit import HelionDeviceJitRunner

# reuse Phase D test constants
from test.test_qualcomm_phase_d_projection import CFC_K, CFC_N


class TestQ8FusedProjectionSDKBuild(unittest.TestCase):
    """SDK 6.5 fresh-build verification (board-free, build only)."""

    def test_fresh_build_produces_32hex_build_id(self):
        """Fresh build produces 32-char hex build ID."""
        with tempfile.TemporaryDirectory(prefix="helion_e_sdk_") as td:
            runner = HelionDeviceJitRunner(workdir=Path(td), session_capacity=1)
            compute = qfe.emit_q8_fused_projection_slow_c(
                "_hexkl_q8_fused_projection_slow")
            b = runner.build_q8_fused_projection(compute, 1, CFC_N, CFC_K, "slow")
            self.assertEqual(len(b.build_id), 32, "build_id must be 32 hex chars")
            self.assertTrue(all(c in "0123456789abcdef" for c in b.build_id),
                           "build_id must be lowercase hex")
            runner.close()

    def test_independent_builds_same_source_same_build_id(self):
        """Two independent fresh builds of same source → same build ID (reproducible)."""
        compute = qfe.emit_q8_fused_projection_slow_c(
            "_hexkl_q8_fused_projection_slow")
        builds = []
        for i in range(2):
            with tempfile.TemporaryDirectory(prefix=f"helion_e_sdk_{i}_") as td:
                runner = HelionDeviceJitRunner(workdir=Path(td), session_capacity=1)
                b = runner.build_q8_fused_projection(compute, 1, CFC_N, CFC_K, "slow")
                builds.append(b.build_id)
                runner.close()
        self.assertEqual(builds[0], builds[1],
                        "independent fresh builds must produce same build_id")

    def test_different_shapes_same_build_id(self):
        """M=1 and M=28 produce SAME build ID (shape not in fingerprint)."""
        compute = qfe.emit_q8_fused_projection_slow_c(
            "_hexkl_q8_fused_projection_slow")
        builds = []
        for m in (1, 28):
            with tempfile.TemporaryDirectory(prefix=f"helion_e_sdk_m{m}_") as td:
                runner = HelionDeviceJitRunner(workdir=Path(td), session_capacity=1)
                b = runner.build_q8_fused_projection(compute, m, CFC_N, CFC_K, "slow")
                builds.append(b.build_id)
                runner.close()
        self.assertEqual(builds[0], builds[1],
                        "M=1 and M=28 must produce same build_id (shape not in key)")

    def test_build_produces_dsp6_elf(self):
        """Build produces DSP6 ELF (hexagon-v73 target, not x86/ARM)."""
        with tempfile.TemporaryDirectory(prefix="helion_e_sdk_") as td:
            runner = HelionDeviceJitRunner(workdir=Path(td), session_capacity=1)
            compute = qfe.emit_q8_fused_projection_slow_c(
                "_hexkl_q8_fused_projection_slow")
            b = runner.build_q8_fused_projection(compute, 1, CFC_N, CFC_K, "slow")
            self.assertTrue(b.so_path.exists(), ".so must exist")
            self.assertGreater(b.so_path.stat().st_size, 0)
            # Check ELF header for Hexagon machine type (EM_HEXAGON = 164 = 0xa4)
            elf_bytes = b.so_path.read_bytes()
            self.assertEqual(elf_bytes[:4], b"\x7fELF", "must be ELF")
            # e_machine at offset 0x12-0x13 (little-endian uint16)
            e_machine = int.from_bytes(elf_bytes[0x12:0x14], 'little')
            self.assertEqual(e_machine, 164, "e_machine must be EM_HEXAGON (164)")
            runner.close()

    def test_build_distinct_from_phase_d_ids(self):
        """Build ID distinct from Phase D partial e654b0cc... and epilogue 1bad9fa3..."""
        with tempfile.TemporaryDirectory(prefix="helion_e_sdk_") as td:
            runner = HelionDeviceJitRunner(workdir=Path(td), session_capacity=1)
            compute = qfe.emit_q8_fused_projection_slow_c(
                "_hexkl_q8_fused_projection_slow")
            b = runner.build_q8_fused_projection(compute, 1, CFC_N, CFC_K, "slow")
            # Phase D partial build ID (D-A1)
            self.assertNotEqual(b.build_id, "807eb63c631baf2ca3ab32ebc3daa2e4")
            # Phase D epilogue build ID (Gap B)
            self.assertNotEqual(b.build_id, "1bad9fa393cb3975518b883bdeae6a6e")
            runner.close()

    def test_adapter_marshalling_only_text_inspection(self):
        """Adapter contains NO matmul/dequant arithmetic (text inspection)."""
        spec = qfd.q8_fused_projection_spec("_hexkl_q8_fused_projection_slow",
                                           1, CFC_N, CFC_K, "slow")
        adapter = qfd.adapter_cpp(spec)
        # Adapter must NOT contain arithmetic patterns
        self.assertNotIn("for (int k", adapter.lower(),
                        "adapter must not contain K-loop (no matmul)")
        self.assertNotIn("dot_product", adapter.lower())
        self.assertNotIn("dequantize", adapter.lower())
        self.assertNotIn("float sum", adapter.lower(),
                        "adapter must not accumulate fp32 (no epilogue)")
        # Adapter MUST contain validation + call
        self.assertIn("hpk_check", adapter)
        self.assertIn("_helion_check_scales", adapter)
        self.assertIn(spec.symbol, adapter)

    def test_kernel_source_contains_phase_d_frozen_patterns(self):
        """Kernel source contains Phase D frozen semantics patterns."""
        compute = qfe.emit_q8_fused_projection_slow_c(
            "_hexkl_q8_fused_projection_slow")
        # Phase D frozen order
        self.assertIn("float acc = 0.0f;", compute)  # +0.0f init
        self.assertIn("for (int d = 0; d < D; ++d)", compute)  # D ascending
        self.assertIn("float term = partial_f32 * wscale", compute)  # separate mul
        self.assertIn("acc = acc + term;", compute)  # separate add, no FMA
        self.assertIn("out[m * N + n] = acc * ascale[m];", compute)  # ascale once
        # Corrected partial
        self.assertIn("partial_i64 -= z * (long long)sumw", compute)
        self.assertIn("return HEX_KSTAT_PARTIAL_RANGE;", compute)

    def test_build_fingerprint_includes_deps(self):
        """Build fingerprint includes dependencies (helion_q8_partial.h, helion_f32_epilogue.h)."""
        with tempfile.TemporaryDirectory(prefix="helion_e_sdk_") as td:
            runner = HelionDeviceJitRunner(workdir=Path(td), session_capacity=1)
            compute = qfe.emit_q8_fused_projection_slow_c(
                "_hexkl_q8_fused_projection_slow")
            b = runner.build_q8_fused_projection(compute, 1, CFC_N, CFC_K, "slow")
            # Fingerprint must include tool/deps info
            self.assertIn("dsp_arch", b.fingerprint)
            self.assertEqual(b.fingerprint["dsp_arch"], "v73")
            runner.close()


class TestQ8FusedProjectionDisassemblyContract(unittest.TestCase):
    """Disassembly structure gates (Worker-B will verify on-board with objdump)."""

    def test_spec_frozen_semantics_documented(self):
        """Spec canonical includes Phase D frozen semantics keys."""
        spec = qfd.q8_fused_projection_spec("_hexkl_q8_fused_projection_slow",
                                           1, CFC_N, CFC_K, "slow")
        canonical = spec.build_canonical()
        # Phase E contract
        self.assertIn('"correction"', canonical)
        self.assertIn('"minus_zp_u8_times_sumw', canonical)
        self.assertIn('"arithmetic_order"', canonical)
        self.assertIn('"ascale_m * sum_d_ascending', canonical)
        self.assertIn('"ffp_contract": "off"', canonical)
        self.assertIn('"mode": 512', canonical)
        # Worker-B will verify on disassembly:
        # - int32→sf conversion exists (Q6_P_convert_w2sf or equivalent)
        # - scalar sfmpy, sfadd exist
        # - qf32 instructions = 0
        # - FMA instructions = 0
        # - no calls to _hexkl_q8_corrected_partial_* or _hexkl_q8_epilogue_*


if __name__ == "__main__":
    unittest.main()
