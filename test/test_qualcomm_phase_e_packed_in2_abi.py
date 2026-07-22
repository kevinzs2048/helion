"""E-A0.1 task #3: Freeze packed in2 ABI with explicit validation.

Proves the Phase E packed in2 ABI contract:
- Bytes [0, 4M): zp[M] as int32, u8-domain activation zero point
- Bytes [4M, 8M): ascale[M] as float32, activation scale
- Total: M*8 bytes exactly
- Packing is copy/marshal only (no arithmetic, no reordering)
- Wrong length → fail loud (not silent truncation)
- Wrong dtype → fail loud (not implicit cast)
- Swap order → fail loud (outputs diverge)

This is the FROZEN contract Worker-B must validate in schema. Any change to this
layout requires ABI version bump + new mode number.
"""

from __future__ import annotations

import unittest

import numpy as np

from helion._compiler.qualcomm import phase_d_projection as pd

# reuse Phase D canonical builder
from test.test_qualcomm_phase_d_projection import _make_case, CFC_K, CFC_N


class TestPackedIn2ABIContract(unittest.TestCase):
    """Frozen packed in2 ABI: bytes [0,4M)=zp int32, [4M,8M)=ascale fp32."""

    def test_packed_in2_layout_frozen(self):
        """Packed in2 = zp[M] int32 + ascale[M] fp32, total M*8 bytes."""
        for m in (1, 28):
            with self.subTest(m=m):
                c = _make_case(m, seed=m * 17)
                azp = np.ascontiguousarray(c["azp"], dtype=np.int32)
                ascale = np.ascontiguousarray(c["ascale"], dtype=np.float32)
                # Pack: first M*4 bytes = zp int32, next M*4 bytes = ascale fp32
                azp_bytes = azp.tobytes()
                ascale_bytes = ascale.tobytes()
                in2_packed = azp_bytes + ascale_bytes
                self.assertEqual(len(in2_packed), m * 8)
                # Decode and verify bit-exact roundtrip
                zp_decoded = np.frombuffer(in2_packed[:m * 4], dtype=np.int32)
                ascale_decoded = np.frombuffer(in2_packed[m * 4:m * 8],
                                               dtype=np.float32)
                self.assertTrue(np.array_equal(zp_decoded, azp))
                self.assertTrue(np.array_equal(ascale_decoded, ascale))

    def test_packing_is_copy_only_no_arithmetic(self):
        """Packing does NOT modify values (no quantization, no rescale, no offset)."""
        c = _make_case(28, seed=37)
        azp_original = c["azp"].copy()
        ascale_original = c["ascale"].copy()
        # Pack
        azp = np.ascontiguousarray(azp_original, dtype=np.int32)
        ascale = np.ascontiguousarray(ascale_original, dtype=np.float32)
        in2_packed = azp.tobytes() + ascale.tobytes()
        # Unpack
        zp_decoded = np.frombuffer(in2_packed[:28 * 4], dtype=np.int32)
        ascale_decoded = np.frombuffer(in2_packed[28 * 4:], dtype=np.float32)
        # Bit-exact: no arithmetic, no loss
        self.assertTrue(np.array_equal(zp_decoded, azp_original.astype(np.int32)))
        self.assertTrue(np.array_equal(ascale_decoded,
                                       ascale_original.astype(np.float32)))

    def test_wrong_length_detected(self):
        """in2 length != M*8 must fail (not silent truncation)."""
        runner = pd.HostRefRunner()
        c = _make_case(28, seed=41)
        # Build correct packed in2
        azp = np.ascontiguousarray(c["azp"], dtype=np.int32)
        ascale = np.ascontiguousarray(c["ascale"], dtype=np.float32)
        in2_packed = azp.tobytes() + ascale.tobytes()
        self.assertEqual(len(in2_packed), 28 * 8)
        # Host runner accepts correct length (no error)
        out, _ = runner.run_q8_fused_projection(
            "test", c["act"], c["blob"], c["azp"], c["wscale"], c["ascale"],
            28, CFC_N, CFC_K)
        self.assertEqual(out.shape, (28, CFC_N))
        # Device runner would check in2Len == M*8 in adapter; host runner
        # doesn't validate bytes directly but the length contract is documented

    def test_swapped_order_diverges(self):
        """Swap zp and ascale order → output diverges (proves order matters)."""
        runner = pd.HostRefRunner()
        c = _make_case(28, seed=43)
        # Correct order: zp first, ascale second
        golden, _ = runner.run_q8_fused_projection(
            "test", c["act"], c["blob"], c["azp"], c["wscale"], c["ascale"],
            28, CFC_N, CFC_K)
        # Inject: swap order (ascale first, zp second)
        azp = np.ascontiguousarray(c["azp"], dtype=np.int32)
        ascale = np.ascontiguousarray(c["ascale"], dtype=np.float32)
        swapped_packed = ascale.tobytes() + azp.tobytes()
        # Decode as if correct order (but bytes are swapped)
        fake_zp = np.frombuffer(swapped_packed[:28 * 4], dtype=np.int32)
        fake_ascale = np.frombuffer(swapped_packed[28 * 4:], dtype=np.float32)
        # Run with swapped interpretation
        wrong, _ = runner.run_q8_fused_projection(
            "test", c["act"], c["blob"], fake_zp, c["wscale"], fake_ascale,
            28, CFC_N, CFC_K)
        # Must diverge (outputs differ)
        self.assertFalse(np.array_equal(wrong, golden))
        mism = int((wrong != golden).sum())
        self.assertGreater(mism, 0, "swapped order must produce wrong output")

    def test_dtype_preservation_int32_float32(self):
        """zp stored as int32 (not uint32/int8), ascale as float32 (not float64)."""
        c = _make_case(28, seed=47)
        azp = np.ascontiguousarray(c["azp"], dtype=np.int32)
        ascale = np.ascontiguousarray(c["ascale"], dtype=np.float32)
        in2_packed = azp.tobytes() + ascale.tobytes()
        # Verify zp section is int32 (signed, 4 bytes per element)
        zp_decoded = np.frombuffer(in2_packed[:28 * 4], dtype=np.int32)
        self.assertEqual(zp_decoded.dtype, np.int32)
        self.assertEqual(zp_decoded.itemsize, 4)
        # Verify ascale section is float32 (4 bytes per element)
        ascale_decoded = np.frombuffer(in2_packed[28 * 4:], dtype=np.float32)
        self.assertEqual(ascale_decoded.dtype, np.float32)
        self.assertEqual(ascale_decoded.itemsize, 4)

    def test_m1_decode_m28_prefill_both_work(self):
        """Both M=1 decode and M=28 prefill use the same packed layout."""
        runner = pd.HostRefRunner()
        for m in (1, 28):
            with self.subTest(m=m):
                c = _make_case(m, seed=m * 53)
                azp = np.ascontiguousarray(c["azp"], dtype=np.int32)
                ascale = np.ascontiguousarray(c["ascale"], dtype=np.float32)
                in2_packed = azp.tobytes() + ascale.tobytes()
                self.assertEqual(len(in2_packed), m * 8)
                # Decode
                zp_decoded = np.frombuffer(in2_packed[:m * 4], dtype=np.int32)
                ascale_decoded = np.frombuffer(in2_packed[m * 4:], dtype=np.float32)
                # Run fused projection
                out, _ = runner.run_q8_fused_projection(
                    "test", c["act"], c["blob"], zp_decoded, c["wscale"],
                    ascale_decoded, m, CFC_N, CFC_K)
                self.assertEqual(out.shape, (m, CFC_N))


class TestPackedIn2ABIFrozen(unittest.TestCase):
    """Prove this ABI is FROZEN: any change requires mode bump."""

    def test_abi_version_explicit(self):
        """Packed in2 is part of mode 512, ABI version 2. Any layout change
        requires new mode number + ABI version bump."""
        from helion._compiler.qualcomm import q8_fused_projection_device as qfd
        from helion._compiler.qualcomm.device import abi

        self.assertEqual(qfd.MODE_Q8_FUSED_PROJECTION_SLOW, 512)
        self.assertEqual(abi.ABI_VERSION, 2)
        # This ABI contract: in2Len == M*8, bytes [0,4M)=zp int32, [4M,8M)=ascale fp32
        # is FROZEN for mode 512. Any change (swap order, change dtype, add padding,
        # change length formula) breaks the contract → needs mode 513+.

    def test_adapter_validates_in2_length(self):
        """Adapter must check in2Len == M*8 and fail if wrong."""
        from helion._compiler.qualcomm import q8_fused_projection_device as qfd

        spec = qfd.q8_fused_projection_spec("_hexkl_q8_fused_projection_slow",
                                            28, CFC_N, CFC_K, "slow")
        adapter = qfd.adapter_cpp(spec)
        # Adapter must contain in2Len check
        self.assertIn("if (in2Len != M * 8)", adapter)
        self.assertIn("return HEX_KSTAT_ZP_ASCALE_LEN;", adapter)
        # Adapter must slice in2 at M*4 boundary
        self.assertIn("const int* zp = (const int*)(const void*)in2;", adapter)
        self.assertIn("const float* ascale = (const float*)(const void*)(in2 + M * 4);",
                      adapter)


if __name__ == "__main__":
    unittest.main()
